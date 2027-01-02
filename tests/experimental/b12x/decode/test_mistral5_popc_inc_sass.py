"""Multi-arch SASS and CUDA parity guards for Mistral-5 MoE ATOMS.POPC.INC.32 histogram."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import cuda.bindings.driver as cuda
import cutlass.cute as cute
from cutlass import Int32
from cutlass.cute.runtime import make_ptr
import pytest
import torch

from b12x._lib.compiler import KernelCompileSpec, compile as compile_kernel
from b12x._lib.utils.device import current_cuda_stream
from b12x.decode._mistral5_routed import Mistral5MidDedupLptKernel
from b12x.decode._mistral5_routed_sparse import Mistral5MidDedupJaggedWorklistKernel

from ..conftest import require_b12x

_ATOMS_ADD_RZ_RE = re.compile(r"\bATOMS\.ADD\b[^;\n]*\bRZ\b")
_POPC_INC_RE = re.compile(r"\bATOMS\.POPC\.INC\.32\b")


def _ptr_i32(tensor: torch.Tensor):
    return make_ptr(Int32, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)


@pytest.mark.parametrize("arch", ["sm_120a", "sm_121a", "sm_103a"])
@pytest.mark.parametrize("max_tokens", [8, 64])
def test_mistral5_dedup_kernels_emit_atoms_popc_inc_32(
    arch: str, max_tokens: int, tmp_path: Path
) -> None:
    nvdisasm = shutil.which("nvdisasm")
    if nvdisasm is None:
        pytest.skip("nvdisasm is required for SASS verification")
    cuobjdump = shutil.which("cuobjdump")

    p0 = make_ptr(Int32, 0x1000, cute.AddressSpace.gmem, assumed_align=16)

    cases = [
        (
            "mid_dedup_lpt",
            Mistral5MidDedupLptKernel(
                experts=512, top_k=10, max_tokens=max_tokens, use_pdl=False
            ),
            (p0, p0, p0, p0, p0, p0, p0, Int32(max_tokens), cuda.CUstream(0)),
        ),
        (
            "mid_dedup_jagged",
            Mistral5MidDedupJaggedWorklistKernel(
                experts=512, top_k=10, max_tokens=max_tokens, use_pdl=False
            ),
            (p0, p0, p0, p0, p0, p0, p0, p0, p0, Int32(max_tokens), cuda.CUstream(0)),
        ),
    ]

    for name, kernel_obj, args in cases:
        sub = tmp_path / f"{arch}_{name}_m{max_tokens}"
        sub.mkdir()
        cute.compile(
            kernel_obj,
            *args,
            options=f"--gpu-arch {arch} --keep-cubin --dump-dir {sub}",
        )
        cubins = list(sub.glob("*.cubin"))
        assert cubins, f"Expected compiled cubin for {name} on {arch}"
        disasm = subprocess.check_output(
            [nvdisasm, str(cubins[0])], text=True, stderr=subprocess.DEVNULL
        )
        assert _POPC_INC_RE.search(disasm) is not None, (
            f"Expected ATOMS.POPC.INC.32 in {name} (max_tokens={max_tokens}) on {arch}"
        )
        assert _ATOMS_ADD_RZ_RE.search(disasm) is None, (
            f"Unexpected return-discarded ATOMS.ADD RZ in {name} on {arch}:\n{disasm}"
        )
        if cuobjdump is not None:
            res = subprocess.check_output(
                [cuobjdump, "--dump-resource-usage", str(cubins[0])],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            assert "STACK:0" in res, (
                f"Unexpected stack spill in {name} on {arch}:\n{res}"
            )


def _verify_dedup_output(
    topk_ids: torch.Tensor,
    group_expert: torch.Tensor,
    group_offset: torch.Tensor,
    group_count: torch.Tensor,
    pair_ids: torch.Tensor,
    tok_ids: torch.Tensor,
    route_meta: torch.Tensor,
    *,
    experts: int,
    top_k: int,
    max_group_rows: int,
) -> None:
    flat_ids = topk_ids.reshape(-1).cpu().tolist()
    num_groups = int(route_meta[0].item())
    ge = group_expert[:num_groups].cpu().tolist()
    go = group_offset[:num_groups].cpu().tolist()
    gc = group_count[:num_groups].cpu().tolist()

    # Reconstruct expected expert counts for valid [0, experts) ids.
    expected_counts: dict[int, int] = {}
    for eid in flat_ids:
        if 0 <= eid < experts:
            expected_counts[eid] = expected_counts.get(eid, 0) + 1

    total_valid = sum(expected_counts.values())
    assert sum(gc) == total_valid

    got_counts: dict[int, int] = {}
    seen_pairs: set[int] = set()
    p_list = pair_ids[:total_valid].cpu().tolist()
    t_list = tok_ids[:total_valid].cpu().tolist()

    expected_off = 0
    for e_g, o_g, c_g in zip(ge, go, gc):
        assert 1 <= c_g <= max_group_rows
        assert o_g == expected_off
        expected_off += c_g
        got_counts[e_g] = got_counts.get(e_g, 0) + c_g
        for pos in range(o_g, o_g + c_g):
            pair = p_list[pos]
            tok = t_list[pos]
            assert pair not in seen_pairs
            seen_pairs.add(pair)
            assert flat_ids[pair] == e_g
            assert tok == pair // top_k

    assert got_counts == expected_counts
    assert len(seen_pairs) == total_valid


@pytest.mark.parametrize(
    "pattern", ["uniform", "all_hot_single_expert", "skewed_with_oob"]
)
@pytest.mark.parametrize("rows", [1, 8, 64])
def test_mistral5_mid_dedup_lpt_gpu_parity_and_cudagraph(
    pattern: str, rows: int
) -> None:
    device = require_b12x()
    experts = 512
    top_k = 10
    max_tokens = 64
    kernel_obj = Mistral5MidDedupLptKernel(
        experts=experts, top_k=top_k, max_tokens=max_tokens, use_pdl=False
    )

    gen = torch.Generator(device=device).manual_seed(42 + rows)
    if pattern == "uniform":
        topk_ids = torch.randint(
            0, experts, (rows, top_k), dtype=torch.int32, device=device, generator=gen
        )
    elif pattern == "all_hot_single_expert":
        # Maximum warp collision: every lane hits the same SMEM counter.
        topk_ids = torch.full((rows, top_k), 17, dtype=torch.int32, device=device)
    else:
        # Heavy skew onto 3 experts plus out-of-range sentinel IDs (-1 and experts).
        hot = torch.randint(
            0, 3, (rows, top_k), dtype=torch.int32, device=device, generator=gen
        )
        topk_ids = hot * 111
        if rows >= 8:
            topk_ids[0, 0] = -1
            topk_ids[-1, -1] = experts

    max_pairs = max_tokens * top_k
    group_expert = torch.zeros(max_pairs, dtype=torch.int32, device=device)
    group_offset = torch.zeros(max_pairs, dtype=torch.int32, device=device)
    group_count = torch.zeros(max_pairs, dtype=torch.int32, device=device)
    pair_ids = torch.zeros(max_pairs, dtype=torch.int32, device=device)
    tok_ids = torch.zeros(max_pairs, dtype=torch.int32, device=device)
    route_meta = torch.zeros(8, dtype=torch.int32, device=device)

    stream = current_cuda_stream()
    compiled = compile_kernel(
        kernel_obj,
        _ptr_i32(topk_ids),
        _ptr_i32(group_expert),
        _ptr_i32(group_offset),
        _ptr_i32(group_count),
        _ptr_i32(pair_ids),
        _ptr_i32(tok_ids),
        _ptr_i32(route_meta),
        Int32(rows),
        stream,
        compile_spec=KernelCompileSpec.from_fields(
            "test.mistral5-mid-dedup-popc", 1, ("max_tokens", max_tokens)
        ),
    )

    compiled(
        _ptr_i32(topk_ids),
        _ptr_i32(group_expert),
        _ptr_i32(group_offset),
        _ptr_i32(group_count),
        _ptr_i32(pair_ids),
        _ptr_i32(tok_ids),
        _ptr_i32(route_meta),
        Int32(rows),
        stream,
    )
    torch.cuda.synchronize()
    _verify_dedup_output(
        topk_ids,
        group_expert,
        group_offset,
        group_count,
        pair_ids,
        tok_ids,
        route_meta,
        experts=experts,
        top_k=top_k,
        max_group_rows=kernel_obj.max_group_rows,
    )

    # CUDA-graph replay parity.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled(
            _ptr_i32(topk_ids),
            _ptr_i32(group_expert),
            _ptr_i32(group_offset),
            _ptr_i32(group_count),
            _ptr_i32(pair_ids),
            _ptr_i32(tok_ids),
            _ptr_i32(route_meta),
            Int32(rows),
            current_cuda_stream(),
        )
    group_expert.zero_()
    group_offset.zero_()
    group_count.zero_()
    pair_ids.zero_()
    tok_ids.zero_()
    route_meta.zero_()
    graph.replay()
    torch.cuda.synchronize()
    _verify_dedup_output(
        topk_ids,
        group_expert,
        group_offset,
        group_count,
        pair_ids,
        tok_ids,
        route_meta,
        experts=experts,
        top_k=top_k,
        max_group_rows=kernel_obj.max_group_rows,
    )
