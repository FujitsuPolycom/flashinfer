"""Multi-arch SASS and stale-L1D CUDA guards for split-K release arrival.

Verifies PTX ISA 9.5 §8.8 release-arrival + winner-only acquire across:
- ``red_add_global_release_i32`` (``red.release.gpu.global.add.s32``): single
  GPU release fence + ``REDG`` with zero ``CCTL.IVALL``.
- Split-K TC-GEMV kernels (``bf16_gemv``, ``dual_tc``, ``nvfp4``, ``mxfp8``,
  ``nrv2``, ``nrv3``, ``q8_0``): ``atom.release.gpu`` + winner-only
  ``fence.acquire.gpu`` (zero ``CCTL.IVALL`` on non-winning CTAs).
- ``FusedRouterTopKKernel`` (``split_k=1``, DSMEM, and two-level global split-K):
  single ``fence.release.gpu`` + ``atom.relaxed.gpu`` + winner-only
  ``fence.acquire.gpu`` (zero double GPU fences, zero non-winner ``CCTL.IVALL``).
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32
import pytest
import torch

from b12x._lib.intrinsics.atomics import (
    atom_add_release_gpu_u32,
    red_add_global_release_i32,
)
from b12x._lib.intrinsics.sync import (
    fence_acquire_gpu,
    fence_release_gpu,
    spin_wait_global_ge_i32,
)
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x.gemm.bf16_gemv._dual_tc import DualBf16TCGemvKernel
from b12x.gemm.bf16_gemv._tensor_core import TensorCoreGemvKernel
from b12x.gemm.blockscaled._mxfp8_tc_gemv import MXFP8MultiRowTCGemvKernel
from b12x.gemm.blockscaled._nrv2_tc_gemv import NRV2MultiRowTCGemvKernel
from b12x.gemm.blockscaled._nrv3_tc_gemv import NRV3MultiRowTCGemvKernel
from b12x.gemm.blockscaled._nvfp4_tc_gemv import NVFP4MultiRowTCGemvKernel
from b12x.gemm.blockscaled._q8_0_tc_gemv import Q8_0MultiRowTCGemvKernel
from b12x.moe._fused_router_topk import (
    FusedRouterTopKKernel,
    _atomic_add_relaxed_gpu_i32,
    _st_relaxed_gpu_i32,
)

_INST_RE = re.compile(r"/\*\s*[0-9a-fA-F]+\s*\*/\s+(.+?)\s*;")
_STACK_RE = re.compile(r"STACK:(\d+)")
_LOCAL_RE = re.compile(r"LOCAL:(\d+)")


def _require_sass_tools() -> tuple[str, str]:
    nvdisasm = shutil.which("nvdisasm")
    cuobjdump = shutil.which("cuobjdump")
    if nvdisasm is None or cuobjdump is None:
        pytest.skip("nvdisasm and cuobjdump are required for SASS verification")
    return nvdisasm, cuobjdump


def _disassemble_cubin(nvdisasm: str, cubin_path: Path) -> str:
    return subprocess.check_output(
        [nvdisasm, str(cubin_path)],
        text=True,
        stderr=subprocess.DEVNULL,
    )


def _dump_resource_usage(cuobjdump: str, cubin_path: Path) -> tuple[int, int]:
    out = subprocess.check_output(
        [cuobjdump, "--dump-resource-usage", str(cubin_path)],
        text=True,
        stderr=subprocess.STDOUT,
    )
    stk = max((int(m.group(1)) for m in _STACK_RE.finditer(out)), default=0)
    loc = max((int(m.group(1)) for m in _LOCAL_RE.finditer(out)), default=0)
    return stk, loc


def _assert_ivall_is_winner_guarded(
    insts: list[str], atom_idx: int, ivall_idx: int, context: str
) -> None:
    between = insts[atom_idx + 1 : ivall_idx]
    ivall_inst = insts[ivall_idx].lstrip()
    has_guard = ivall_inst.startswith("@") or (
        any("ISETP" in x for x in between) and any("BRA" in x for x in between)
    )
    assert has_guard, (
        f"Expected winner predicate or branch guarding CCTL.IVALL for {context}:\n"
        + "\n".join(between)
        + f"\n{ivall_inst}"
    )


class _RedReleaseProbe:
    @cute.kernel
    def kernel(self, payload_addr: Int64, flag_addr: Int64, val: Int32) -> None:
        ptr = cute.make_ptr(
            Int32, payload_addr, cute.AddressSpace.gmem, assumed_align=4
        )
        cute.arch.store(ptr, val)
        red_add_global_release_i32(flag_addr, Int32(1))

    @cute.jit
    def __call__(
        self, payload_addr: Int64, flag_addr: Int64, val: Int32, stream: cuda.CUstream
    ) -> None:
        self.kernel(payload_addr, flag_addr, val).launch(
            grid=(1, 1, 1), block=(32, 1, 1), stream=stream
        )


@pytest.mark.parametrize("arch", ["sm_120a", "sm_121a", "sm_103a"])
def test_red_add_global_release_i32_zero_ivall_sass(arch: str, tmp_path: Path) -> None:
    nvdisasm, cuobjdump = _require_sass_tools()
    cute.compile(
        _RedReleaseProbe(),
        Int64(16),
        Int64(32),
        Int32(7),
        cuda.CUstream(0),
        options=f"--gpu-arch {arch} --keep-cubin --dump-dir {tmp_path}",
    )
    cubins = list(tmp_path.glob("*.cubin"))
    assert cubins, f"Expected compiled cubin in {tmp_path}"
    stk, loc = _dump_resource_usage(cuobjdump, cubins[0])
    assert stk == 0 and loc == 0, f"Unexpected spill on {arch}: STK={stk}, LOC={loc}"

    disasm = _disassemble_cubin(nvdisasm, cubins[0])
    insts = [m.group(1) for line in disasm.splitlines() if (m := _INST_RE.search(line))]
    redg_idxs = [i for i, x in enumerate(insts) if "REDG.E.ADD" in x]
    membar_idxs = [i for i, x in enumerate(insts) if "MEMBAR.ALL.GPU" in x]
    ivall_idxs = [i for i, x in enumerate(insts) if "CCTL.IVALL" in x]
    assert len(redg_idxs) == 1, f"Expected 1 REDG.E.ADD on {arch}:\n{disasm}"
    assert len(membar_idxs) == 1 and membar_idxs[0] < redg_idxs[0], (
        f"Expected single release MEMBAR.ALL.GPU before REDG on {arch}:\n{disasm}"
    )
    assert not ivall_idxs, (
        f"red_add_global_release_i32 must emit 0 CCTL.IVALL on {arch}:\n{disasm}"
    )


def _compile_splitk_tc_gemv(kind: str, *, arch: str, dump_dir: Path) -> Path:
    opts = f"--gpu-arch {arch} --keep-cubin --dump-dir {dump_dir}"
    p_bf16 = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
    p_u8 = make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16)
    p_f32_16 = make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16)
    p_f32_4 = make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4)
    p_u32 = make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
    stream = cuda.CUstream(0)

    if kind == "bf16_tc_gemv":
        kernel = TensorCoreGemvKernel(
            256,
            1024,
            max_rows=8,
            split_k=4,
            has_alpha=False,
            use_pdl=False,
            use_dsmem=False,
            has_bias=False,
            w_aligned32=False,
        )
        cute.compile(
            kernel,
            p_bf16,
            p_bf16,
            p_bf16,
            p_bf16,
            p_f32_16,
            p_u32,
            Int32(1),
            Int64(1024),
            Int64(1024),
            Int64(256),
            Float32(1.0),
            stream,
            options=opts,
        )
    elif kind == "dual_bf16_tc_gemv":
        kernel = DualBf16TCGemvKernel(
            256,
            128,
            1024,
            max_rows=8,
            split_k=4,
            use_pdl=False,
            use_dsmem=False,
            out_a_fp32=False,
            w_aligned32=False,
        )
        cute.compile(
            kernel,
            p_bf16,
            p_bf16,
            p_bf16,
            p_bf16,
            p_f32_4,
            p_f32_16,
            p_u32,
            Int32(1),
            Int64(1024),
            Int64(1024),
            Int64(1024),
            Int64(256),
            Int64(128),
            stream,
            options=opts,
        )
    elif kind in ("nvfp4_tc_gemv_nwarp", "nvfp4_tc_gemv_kwarp"):
        n_per_cta = 64 if kind.endswith("nwarp") else 16
        warps = 4 if n_per_cta == 64 else 2
        kernel = NVFP4MultiRowTCGemvKernel(
            256,
            1024,
            1024,
            1,
            split_k=4,
            warps=warps,
            n_per_cta=n_per_cta,
            alpha_reciprocal=False,
            use_pdl=False,
            use_dsmem=False,
            recipe="nvfp4",
        )
        cute.compile(
            kernel,
            p_bf16,
            p_u8,
            p_u8,
            p_f32_4,
            p_bf16,
            p_f32_16,
            p_u32,
            Int32(1),
            Int64(1024),
            stream,
            options=opts,
        )
    elif kind == "mxfp8_tc_gemv":
        kernel = MXFP8MultiRowTCGemvKernel(
            256,
            1024,
            1024,
            1,
            split_k=4,
            warps=2,
            n_per_cta=16,
            use_pdl=False,
            rhs_prefetch_ready=False,
            use_dsmem=False,
        )
        cute.compile(
            kernel,
            p_bf16,
            p_u8,
            p_u8,
            p_bf16,
            p_f32_16,
            p_u32,
            Int32(1),
            Int64(1024),
            stream,
            options=opts,
        )
    elif kind == "nrv2_tc_gemv":
        kernel = NRV2MultiRowTCGemvKernel(
            256,
            1024,
            1,
            tile_n=16,
            split_k=4,
            warps_k=1,
            x_aligned32=False,
            source_contiguous=True,
            group_size=128,
            has_global_scale=False,
            use_dsmem=False,
        )
        cute.compile(
            kernel,
            p_bf16,
            p_u8,
            p_u8,
            p_bf16,
            p_f32_16,
            p_u32,
            p_f32_4,
            Int32(1),
            Int64(1024),
            stream,
            options=opts,
        )
    elif kind == "nrv3_tc_gemv":
        kernel = NRV3MultiRowTCGemvKernel(
            256,
            1024,
            1,
            tile_n=16,
            split_k=4,
            warps_k=1,
            x_aligned32=False,
            source_contiguous=True,
            group_size=128,
            has_global_scale=False,
            use_dsmem=False,
        )
        cute.compile(
            kernel,
            p_bf16,
            p_u8,
            p_u8,
            p_bf16,
            p_f32_16,
            p_u32,
            p_f32_4,
            Int32(1),
            Int64(1024),
            stream,
            options=opts,
        )
    elif kind == "q8_0_tc_gemv":
        kernel = Q8_0MultiRowTCGemvKernel(
            256,
            1024,
            1,
            split_k=4,
            warps=2,
        )
        cute.compile(
            kernel,
            p_bf16,
            p_u8,
            p_u8,
            p_bf16,
            p_f32_16,
            p_u32,
            Int32(1),
            Int64(1024),
            stream,
            options=opts,
        )
    else:
        raise ValueError(f"Unknown kind: {kind}")

    cubins = list(dump_dir.glob("*.cubin"))
    assert cubins, f"Expected compiled cubin for {kind} ({arch}) in {dump_dir}"
    return cubins[0]


@pytest.mark.parametrize("arch", ["sm_120a", "sm_121a", "sm_103a"])
@pytest.mark.parametrize(
    "kind",
    [
        "bf16_tc_gemv",
        "dual_bf16_tc_gemv",
        "nvfp4_tc_gemv_nwarp",
        "nvfp4_tc_gemv_kwarp",
        "mxfp8_tc_gemv",
        "nrv2_tc_gemv",
        "nrv3_tc_gemv",
        "q8_0_tc_gemv",
    ],
)
def test_splitk_tc_gemv_arrival_winner_only_ivall_sass(
    kind: str, arch: str, tmp_path: Path
) -> None:
    nvdisasm, cuobjdump = _require_sass_tools()
    cubin = _compile_splitk_tc_gemv(kind, arch=arch, dump_dir=tmp_path)
    stk, loc = _dump_resource_usage(cuobjdump, cubin)
    assert stk == 0 and loc == 0, (
        f"Unexpected spill for {kind} on {arch}: STK={stk}, LOC={loc}"
    )

    disasm = _disassemble_cubin(nvdisasm, cubin)
    insts = [m.group(1) for line in disasm.splitlines() if (m := _INST_RE.search(line))]
    atom_idxs = [i for i, x in enumerate(insts) if "ATOMG.E.ADD" in x]
    ivall_idxs = [i for i, x in enumerate(insts) if "CCTL.IVALL" in x]

    assert len(atom_idxs) == 1, f"Expected 1 ATOMG.E.ADD for {kind} on {arch}"
    assert len(ivall_idxs) == 1, (
        f"Expected 1 winner-only CCTL.IVALL for {kind} on {arch}, got {len(ivall_idxs)}"
    )
    assert atom_idxs[0] < ivall_idxs[0], (
        f"Unexpected CCTL.IVALL before ATOMG for {kind} on {arch}"
    )
    _assert_ivall_is_winner_guarded(
        insts, atom_idxs[0], ivall_idxs[0], f"{kind}/{arch}"
    )


@pytest.mark.parametrize("arch", ["sm_120a", "sm_121a", "sm_103a"])
@pytest.mark.parametrize(
    "mode,split_k,max_rows,use_dsmem,expected_atoms",
    [
        ("split1", 1, 8, False, 1),
        ("dsmem_single_cta", 4, 4, True, 1),
        ("dsmem_multi_cta", 4, 32, True, 1),
        ("two_level_global", 4, 8, False, 2),
    ],
)
def test_fused_router_topk_single_fence_arrival_sass(
    mode: str,
    split_k: int,
    max_rows: int,
    use_dsmem: bool,
    expected_atoms: int,
    arch: str,
    tmp_path: Path,
) -> None:
    nvdisasm, cuobjdump = _require_sass_tools()
    kernel = FusedRouterTopKKernel(
        hidden=1024,
        experts=128,
        top_k=8,
        max_rows=max_rows,
        split_k=split_k,
        warps=4,
        score_func="sigmoid",
        renormalize=True,
        has_correction_bias=False,
        has_image_bias=False,
        has_valid_tokens=False,
        bias_is_bf16=False,
        use_pdl=False,
        use_dsmem=use_dsmem,
        w_aligned32=False,
    )
    p_bf16 = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
    p_f32_16 = make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16)
    p_f32_4 = make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4)
    p_i32 = make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4)
    p_u8 = make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=1)
    cute.compile(
        kernel,
        p_bf16,
        p_bf16,
        p_f32_16,
        p_i32,
        p_f32_16,
        p_f32_4,
        p_i32,
        p_f32_4,
        p_f32_4,
        p_f32_4,
        p_u8,
        p_i32,
        Float32(1.0),
        Int32(1),
        cuda.CUstream(0),
        options=f"--gpu-arch {arch} --keep-cubin --dump-dir {tmp_path}",
    )
    cubins = list(tmp_path.glob("*.cubin"))
    assert cubins, f"Expected compiled cubin for {mode} ({arch})"
    stk, loc = _dump_resource_usage(cuobjdump, cubins[0])
    assert stk == 0 and loc == 0, (
        f"Unexpected spill for router {mode} on {arch}: STK={stk}, LOC={loc}"
    )

    disasm = _disassemble_cubin(nvdisasm, cubins[0])
    insts = [m.group(1) for line in disasm.splitlines() if (m := _INST_RE.search(line))]
    atom_idxs = [i for i, x in enumerate(insts) if "ATOMG.E.ADD" in x]
    assert len(atom_idxs) == expected_atoms, (
        f"Expected {expected_atoms} ATOMG.E.ADD in router {mode} on {arch}, got {len(atom_idxs)}"
    )

    for a_idx in atom_idxs:
        # Immediately preceding ATOMG must be a single release fence (no CCTL.IVALL, no double MEMBAR).
        win_before = insts[max(0, a_idx - 10) : a_idx]
        membars = [x for x in win_before if "MEMBAR.ALL.GPU" in x]
        assert len(membars) == 1, (
            f"Expected single MEMBAR.ALL.GPU before ATOMG in router {mode} on {arch}:\n"
            + "\n".join(win_before)
        )
        assert not any("CCTL.IVALL" in x for x in win_before), (
            f"Unexpected CCTL.IVALL before ATOMG in router {mode} on {arch}:\n"
            + "\n".join(win_before)
        )
        # First CCTL.IVALL after ATOMG must be winner-guarded (never executed on non-winners).
        ivalls_after = [
            i
            for i in range(a_idx + 1, min(len(insts), a_idx + 24))
            if "CCTL.IVALL" in insts[i]
        ]
        assert ivalls_after, (
            f"Expected winner-only CCTL.IVALL after ATOMG in router {mode} on {arch}"
        )
        _assert_ivall_is_winner_guarded(
            insts, a_idx, ivalls_after[0], f"router/{mode}/{arch}"
        )


_LITMUS_THREADS = 128


class _SplitKArrivalLitmusKernel:
    """Multi-CTA stale-L1D litmus test for release-arrival + winner-only acquire."""

    def __init__(self, kind: str, num_splits: int):
        self.kind = kind
        self.num_splits = int(num_splits)

    @cute.kernel
    def kernel(
        self,
        flag_addr: Int64,
        partials_addr: Int64,
        out_addr: Int64,
        winner_addr: Int64,
        step_val: Int32,
    ) -> None:
        split_idx, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        smem = cutlass.utils.SmemAllocator()
        last_smem = smem.allocate_tensor(Uint32, cute.make_layout(4), byte_alignment=16)

        # Pre-populate L1D on every CTA with stale values from all split slots.
        stale_acc = Int32(0)
        for s in cutlass.range_constexpr(self.num_splits):
            p_ptr = cute.make_ptr(
                Int32,
                partials_addr + Int64((s * _LITMUS_THREADS + tid) * 4),
                cute.AddressSpace.gmem,
                assumed_align=4,
            )
            stale_acc = stale_acc + cute.arch.load(p_ptr, Int32)

        # Publish this CTA's fresh partial via weak global store.
        my_ptr = cute.make_ptr(
            Int32,
            partials_addr + Int64((split_idx * _LITMUS_THREADS + tid) * 4),
            cute.AddressSpace.gmem,
            assumed_align=4,
        )
        cute.arch.store(my_ptr, step_val * Int32(1009) + split_idx * Int32(17) + tid)
        cute.arch.sync_threads()

        if Int32(tid) == Int32(0):
            if cutlass.const_expr(self.kind == "atom_release_u32"):
                old = atom_add_release_gpu_u32(flag_addr, Uint32(1))
                is_last = old == Uint32(self.num_splits - 1)
                if is_last:
                    fence_acquire_gpu()
                last_smem[Int32(0)] = Uint32(1) if is_last else Uint32(0)
            else:
                fence_release_gpu()
                old_i = _atomic_add_relaxed_gpu_i32(flag_addr, Int32(1))
                is_last = old_i == Int32(self.num_splits - 1)
                if is_last:
                    fence_acquire_gpu()
                    _st_relaxed_gpu_i32(flag_addr, Int32(0))
                last_smem[Int32(0)] = Uint32(1) if is_last else Uint32(0)
        cute.arch.sync_threads()

        if last_smem[Int32(0)] == Uint32(1):
            # Winning CTA reads ALL peers' partials via weak L1D-cached loads.
            total = Int32(0)
            for s in cutlass.range_constexpr(self.num_splits):
                p_ptr = cute.make_ptr(
                    Int32,
                    partials_addr + Int64((s * _LITMUS_THREADS + tid) * 4),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                )
                total = total + cute.arch.load(p_ptr, Int32)
            out_ptr = cute.make_ptr(
                Int32,
                out_addr + Int64(tid * 4),
                cute.AddressSpace.gmem,
                assumed_align=4,
            )
            cute.arch.store(out_ptr, total)
            cute.arch.sync_threads()
            if Int32(tid) == Int32(0):
                if cutlass.const_expr(self.kind == "atom_release_u32"):
                    _st_relaxed_gpu_i32(flag_addr, Int32(0))
                w_ptr = cute.make_ptr(
                    Int32, winner_addr, cute.AddressSpace.gmem, assumed_align=4
                )
                cute.arch.store(w_ptr, Int32(1) + (stale_acc & Int32(0)))

    @cute.jit
    def __call__(
        self,
        flag_addr: Int64,
        partials_addr: Int64,
        out_addr: Int64,
        winner_addr: Int64,
        step_val: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(flag_addr, partials_addr, out_addr, winner_addr, step_val).launch(
            grid=(self.num_splits, 1, 1),
            block=(_LITMUS_THREADS, 1, 1),
            stream=stream,
        )


@pytest.mark.parametrize("kind", ["atom_release_u32", "fence_release_atom_relaxed_i32"])
@pytest.mark.parametrize("num_splits", [2, 4, 8, 16])
def test_splitk_arrival_stale_l1d_litmus_gpu(kind: str, num_splits: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    stream = current_cuda_stream()

    flag = torch.zeros(1, dtype=torch.int32, device=device)
    partials = torch.zeros(
        num_splits * _LITMUS_THREADS, dtype=torch.int32, device=device
    )
    out = torch.zeros(_LITMUS_THREADS, dtype=torch.int32, device=device)
    winner = torch.zeros(1, dtype=torch.int32, device=device)

    compiled = cute.compile(
        _SplitKArrivalLitmusKernel(kind, num_splits),
        Int64(flag.data_ptr()),
        Int64(partials.data_ptr()),
        Int64(out.data_ptr()),
        Int64(winner.data_ptr()),
        Int32(1),
        stream,
    )

    tid_vec = torch.arange(_LITMUS_THREADS, dtype=torch.int32, device=device)
    split_sum = sum(s * 17 for s in range(num_splits))
    for step in range(1, 101):
        partials.fill_(-step * 31)
        out.zero_()
        winner.zero_()
        compiled(
            Int64(flag.data_ptr()),
            Int64(partials.data_ptr()),
            Int64(out.data_ptr()),
            Int64(winner.data_ptr()),
            Int32(step),
            stream,
        )
        torch.cuda.synchronize(device)
        expected = num_splits * (step * 1009 + tid_vec) + split_sum
        assert int(winner.item()) == 1, f"step {step}: expected single winner"
        assert int(flag.item()) == 0, f"step {step}: arrival flag not reset"
        assert torch.equal(out, expected), (
            f"step {step} ({kind}, S={num_splits}): stale-L1D visibility failure"
        )


class _RedReleaseBarrierLitmusKernel:
    """Multi-CTA stale-L1D litmus for red_add_global_release_i32 + spin_wait_global_ge_i32."""

    def __init__(self, num_ctas: int):
        self.num_ctas = int(num_ctas)

    @cute.kernel
    def kernel(
        self,
        arrival_addr: Int64,
        partials_addr: Int64,
        out_addr: Int64,
        step_val: Int32,
    ) -> None:
        cta, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()

        stale = Int32(0)
        for s in cutlass.range_constexpr(self.num_ctas):
            p = cute.make_ptr(
                Int32,
                partials_addr + Int64((s * _LITMUS_THREADS + tid) * 4),
                cute.AddressSpace.gmem,
                assumed_align=4,
            )
            stale = stale + cute.arch.load(p, Int32)

        my_p = cute.make_ptr(
            Int32,
            partials_addr + Int64((cta * _LITMUS_THREADS + tid) * 4),
            cute.AddressSpace.gmem,
            assumed_align=4,
        )
        cute.arch.store(my_p, step_val * Int32(503) + cta * Int32(13) + tid)
        cute.arch.sync_threads()
        if Int32(tid) == Int32(0):
            red_add_global_release_i32(arrival_addr, Int32(1))
            spin_wait_global_ge_i32(arrival_addr, step_val * Int32(self.num_ctas))
        cute.arch.sync_threads()

        if cta == Int32(0):
            total = Int32(0)
            for s in cutlass.range_constexpr(self.num_ctas):
                p = cute.make_ptr(
                    Int32,
                    partials_addr + Int64((s * _LITMUS_THREADS + tid) * 4),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                )
                total = total + cute.arch.load(p, Int32)
            out_p = cute.make_ptr(
                Int32,
                out_addr + Int64(tid * 4),
                cute.AddressSpace.gmem,
                assumed_align=4,
            )
            cute.arch.store(out_p, total + (stale & Int32(0)))

    @cute.jit
    def __call__(
        self,
        arrival_addr: Int64,
        partials_addr: Int64,
        out_addr: Int64,
        step_val: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(arrival_addr, partials_addr, out_addr, step_val).launch(
            grid=(self.num_ctas, 1, 1),
            block=(_LITMUS_THREADS, 1, 1),
            stream=stream,
        )


@pytest.mark.parametrize("num_ctas", [2, 4, 8])
def test_red_add_global_release_barrier_stale_l1d_litmus_gpu(num_ctas: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    stream = current_cuda_stream()

    arrival = torch.zeros(1, dtype=torch.int32, device=device)
    partials = torch.zeros(num_ctas * _LITMUS_THREADS, dtype=torch.int32, device=device)
    out = torch.zeros(_LITMUS_THREADS, dtype=torch.int32, device=device)

    compiled = cute.compile(
        _RedReleaseBarrierLitmusKernel(num_ctas),
        Int64(arrival.data_ptr()),
        Int64(partials.data_ptr()),
        Int64(out.data_ptr()),
        Int32(1),
        stream,
    )

    tid_vec = torch.arange(_LITMUS_THREADS, dtype=torch.int32, device=device)
    cta_sum = sum(c * 13 for c in range(num_ctas))
    for step in range(1, 101):
        partials.fill_(-step * 19)
        out.zero_()
        compiled(
            Int64(arrival.data_ptr()),
            Int64(partials.data_ptr()),
            Int64(out.data_ptr()),
            Int32(step),
            stream,
        )
        torch.cuda.synchronize(device)
        expected = num_ctas * (step * 503 + tid_vec) + cta_sum
        assert torch.equal(out, expected), (
            f"step {step} (num_ctas={num_ctas}): red.release + spin_wait stale-L1D failure"
        )
