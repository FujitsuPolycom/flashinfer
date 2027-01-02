"""SASS and CUDA regression guards for single-fence MLA split-KV arrival.

Verifies that ``_split_arrive_elect_last`` (``h24_decode.py``, shared with
``H24PrefillSplitKernel``) and ``_unified_split_arrive_elect_last``
(``kernel.py``) implement PTX ISA 9.5 §8.8 Release Pattern #3 + Acquire
Pattern #3:
- one GPU-scope release fence (``fence.release.gpu`` -> ``MEMBAR.ALL.GPU`` +
  single ``ERRBAR`` / ``CGAERRBAR``, zero ``CCTL.IVALL``) before
  ``atom.relaxed.gpu.global.add.u32`` (``ATOMG.E.ADD.STRONG.GPU``), and
- one GPU-scope acquire fence (``fence.acquire.gpu`` -> ``CCTL.IVALL``)
  executed strictly inside the winning last-CTA branch before reading peer
  split partials.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32
import pytest
import torch

from b12x._lib.intrinsics.memory import shared_ptr_to_u32
from b12x._lib.utils.device import current_cuda_stream
from b12x.attention._shared.mla.h24_decode import (
    FUSED_MERGE_ARRIVE_STRIDE,
    MATH_THREADS,
    _split_arrive_elect_last,
)
from b12x.attention._shared.mla.kernel import (
    _UNIFIED_FUSED_MERGE_ARRIVE_STRIDE,
    _unified_split_arrive_elect_last,
)

_INST_RE = re.compile(r"/\*\s*[0-9a-fA-F]+\s*\*/\s+(.+?)\s*;")
_STACK_RE = re.compile(r"STACK:(\d+)")
_LOCAL_RE = re.compile(r"LOCAL:(\d+)")


def _disassemble_cubin(cubin_path: Path) -> str:
    nvdisasm = shutil.which("nvdisasm")
    if nvdisasm is None:
        pytest.skip("nvdisasm is required for SASS verification")
    return subprocess.check_output(
        [nvdisasm, str(cubin_path)],
        text=True,
        stderr=subprocess.DEVNULL,
    )


def _dump_resource_usage(cubin_path: Path) -> tuple[int, int]:
    cuobjdump = shutil.which("cuobjdump")
    if cuobjdump is None:
        pytest.skip("cuobjdump is required for resource-usage verification")
    out = subprocess.check_output(
        [cuobjdump, "--dump-resource-usage", str(cubin_path)],
        text=True,
        stderr=subprocess.STDOUT,
    )
    stk = max((int(m.group(1)) for m in _STACK_RE.finditer(out)), default=0)
    loc = max((int(m.group(1)) for m in _LOCAL_RE.finditer(out)), default=0)
    return stk, loc


class _SplitArrivalProbe:
    """Minimal multi-CTA probe exercising _split_arrive_elect_last or _unified_split_arrive_elect_last."""

    def __init__(self, kind: str, num_splits: int):
        self.kind = kind
        self.num_splits = int(num_splits)

    @cute.kernel
    def kernel(
        self,
        split_arrive: cute.Tensor,
        partials: cute.Tensor,
        out_sum: cute.Tensor,
        winner_count: cute.Tensor,
        step_val: Int32,
        num_splits_rt: Int32,
    ) -> None:
        split_idx, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        smem = cutlass.utils.SmemAllocator()
        flag_smem = smem.allocate_tensor(Uint32, cute.make_layout(4), byte_alignment=16)
        is_last_smem_addr = shared_ptr_to_u32(flag_smem.iterator)

        # Pre-warm this CTA's L1D with stale data from every split slot before writing ours.
        stale_acc = Int32(0)
        for s in cutlass.range_constexpr(self.num_splits):
            p_ptr = cute.make_ptr(
                Int32,
                (partials.iterator + s * MATH_THREADS + tid).toint(),
                cute.AddressSpace.gmem,
                assumed_align=4,
            )
            stale_acc = stale_acc + cute.arch.load(p_ptr, Int32)

        # Write this CTA's fresh partial via weak global store (non-leader threads included).
        my_ptr = cute.make_ptr(
            Int32,
            (partials.iterator + split_idx * MATH_THREADS + tid).toint(),
            cute.AddressSpace.gmem,
            assumed_align=4,
        )
        fresh_val = step_val * Int32(1009) + split_idx * Int32(17) + tid
        cute.arch.store(my_ptr, fresh_val)

        if cutlass.const_expr(self.kind == "h24"):
            is_last = _split_arrive_elect_last(
                split_arrive,
                Int32(0),
                self.num_splits,
                is_last_smem_addr,
                tid,
            )
        else:
            is_last = _unified_split_arrive_elect_last(
                split_arrive,
                Int32(0),
                num_splits_rt,
                is_last_smem_addr,
                tid,
                math_threads=MATH_THREADS,
            )

        if is_last != Uint32(0):
            # Winning CTA reads ALL splits with weak (L1D-cached) loads across all 256 threads.
            total = Int32(0)
            for s in cutlass.range_constexpr(self.num_splits):
                p_ptr = cute.make_ptr(
                    Int32,
                    (partials.iterator + s * MATH_THREADS + tid).toint(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                )
                total = total + cute.arch.load(p_ptr, Int32)
            out_ptr = cute.make_ptr(
                Int32,
                (out_sum.iterator + tid).toint(),
                cute.AddressSpace.gmem,
                assumed_align=4,
            )
            cute.arch.store(out_ptr, total)
            if tid == Int32(0):
                # Record winner count (+ stale_acc side-effect anchor).
                wc_ptr = cute.make_ptr(
                    Int32,
                    winner_count.iterator.toint(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                )
                cute.arch.store(wc_ptr, Int32(1) + (stale_acc & Int32(0)))

    @cute.jit
    def __call__(
        self,
        split_arrive: cute.Tensor,
        partials: cute.Tensor,
        out_sum: cute.Tensor,
        winner_count: cute.Tensor,
        step_val: Int32,
        num_splits_rt: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            split_arrive,
            partials,
            out_sum,
            winner_count,
            step_val,
            num_splits_rt,
        ).launch(
            grid=(self.num_splits, 1, 1),
            block=(MATH_THREADS, 1, 1),
            stream=stream,
        )


def _compile_probe(
    kind: str, num_splits: int, *, arch: str | None = None, dump_dir: Path | None = None
):
    from cutlass.cute.runtime import make_fake_tensor

    stride = (
        FUSED_MERGE_ARRIVE_STRIDE
        if kind == "h24"
        else _UNIFIED_FUSED_MERGE_ARRIVE_STRIDE
    )
    fake_arrive = make_fake_tensor(Int32, (stride,), (1,), assumed_align=16)
    fake_partials = make_fake_tensor(
        Int32, (num_splits * MATH_THREADS,), (1,), assumed_align=16
    )
    fake_out = make_fake_tensor(Int32, (MATH_THREADS,), (1,), assumed_align=16)
    fake_wc = make_fake_tensor(Int32, (1,), (1,), assumed_align=16)
    opts = ""
    if arch is not None and dump_dir is not None:
        opts = f"--gpu-arch {arch} --keep-cubin --dump-dir {dump_dir}"
    return cute.compile(
        _SplitArrivalProbe(kind, num_splits),
        fake_arrive,
        fake_partials,
        fake_out,
        fake_wc,
        Int32(1),
        Int32(num_splits),
        cuda.CUstream(0),
        options=opts,
    )


@pytest.mark.parametrize("arch", ["sm_120a", "sm_121a", "sm_103a"])
@pytest.mark.parametrize("kind", ["h24", "unified"])
def test_mla_split_arrival_single_fence_sass(
    kind: str, arch: str, tmp_path: Path
) -> None:
    _compile_probe(kind, num_splits=4, arch=arch, dump_dir=tmp_path)
    cubins = list(tmp_path.glob("*.cubin"))
    assert cubins, f"Expected compiled cubin in {tmp_path}"
    disasm = _disassemble_cubin(cubins[0])
    stk, loc = _dump_resource_usage(cubins[0])
    assert stk == 0 and loc == 0, (
        f"Unexpected stack/local spill on {arch}: STK={stk}, LOC={loc}"
    )

    insts = [m.group(1) for line in disasm.splitlines() if (m := _INST_RE.search(line))]
    membar_gpu_idxs = [i for i, x in enumerate(insts) if "MEMBAR.ALL.GPU" in x]
    errbar_idxs = [i for i, x in enumerate(insts) if re.search(r"\bERRBAR\b", x)]
    atom_idxs = [i for i, x in enumerate(insts) if "ATOMG.E.ADD.STRONG.GPU" in x]
    ivall_idxs = [i for i, x in enumerate(insts) if "CCTL.IVALL" in x]

    assert len(atom_idxs) == 1, (
        f"Expected 1 ATOMG.E.ADD.STRONG.GPU on {arch}:\n{disasm}"
    )
    assert len(membar_gpu_idxs) == 1, (
        f"Expected single MEMBAR.ALL.GPU (fence.release.gpu) on {arch}, got {len(membar_gpu_idxs)}:\n{disasm}"
    )
    assert len(errbar_idxs) == 1, (
        f"Expected single ERRBAR (no redundant double fence) on {arch}, got {len(errbar_idxs)}:\n{disasm}"
    )
    assert len(ivall_idxs) == 1, (
        f"Expected single winner-only CCTL.IVALL on {arch}, got {len(ivall_idxs)}:\n{disasm}"
    )
    assert membar_gpu_idxs[0] < atom_idxs[0] < ivall_idxs[0], (
        f"Expected MEMBAR.ALL.GPU < ATOMG < CCTL.IVALL on {arch}, got "
        f"{membar_gpu_idxs[0]}, {atom_idxs[0]}, {ivall_idxs[0]}"
    )

    # Confirm CCTL.IVALL is guarded by the winner check after ATOMG (not executed on non-winning CTAs).
    between_atom_and_ivall = insts[atom_idxs[0] + 1 : ivall_idxs[0]]
    has_winner_branch = any("ISETP" in x for x in between_atom_and_ivall) and (
        any("BRA" in x for x in between_atom_and_ivall)
        or insts[ivall_idxs[0]].lstrip().startswith("@")
    )
    assert has_winner_branch, (
        f"Expected winner predicate/branch guarding CCTL.IVALL on {arch}:\n"
        + "\n".join(between_atom_and_ivall)
        + f"\n{insts[ivall_idxs[0]]}"
    )


@pytest.mark.parametrize("kind", ["h24", "unified"])
@pytest.mark.parametrize("num_splits", [2, 4, 8, 16])
def test_mla_split_arrival_stale_l1d_litmus_gpu(kind: str, num_splits: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from cutlass.cute.runtime import from_dlpack

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    stream = current_cuda_stream()
    stride = (
        FUSED_MERGE_ARRIVE_STRIDE
        if kind == "h24"
        else _UNIFIED_FUSED_MERGE_ARRIVE_STRIDE
    )

    split_arrive = torch.zeros(stride, dtype=torch.int32, device=device)
    partials = torch.zeros(num_splits * MATH_THREADS, dtype=torch.int32, device=device)
    out_sum = torch.zeros(MATH_THREADS, dtype=torch.int32, device=device)
    winner_count = torch.zeros(1, dtype=torch.int32, device=device)

    compiled = cute.compile(
        _SplitArrivalProbe(kind, num_splits),
        from_dlpack(split_arrive, assumed_align=16),
        from_dlpack(partials, assumed_align=16),
        from_dlpack(out_sum, assumed_align=16),
        from_dlpack(winner_count, assumed_align=16),
        Int32(1),
        Int32(num_splits),
        stream,
    )

    tid_vec = torch.arange(MATH_THREADS, dtype=torch.int32, device=device)
    split_sum = sum(s * 17 for s in range(num_splits))
    for step in range(1, 101):
        partials.fill_(-step * 31)
        out_sum.zero_()
        winner_count.zero_()
        compiled(
            from_dlpack(split_arrive, assumed_align=16),
            from_dlpack(partials, assumed_align=16),
            from_dlpack(out_sum, assumed_align=16),
            from_dlpack(winner_count, assumed_align=16),
            Int32(step),
            Int32(num_splits),
            stream,
        )
        torch.cuda.synchronize(device)
        expected = num_splits * (step * 1009 + tid_vec) + split_sum
        assert int(winner_count.item()) == 1, f"step {step}: expected 1 winner"
        assert int(split_arrive[0].item()) == 0, (
            f"step {step}: arrival counter not reset"
        )
        assert torch.equal(out_sum, expected), (
            f"step {step} ({kind}, S={num_splits}): stale-L1D or non-leader visibility mismatch"
        )
