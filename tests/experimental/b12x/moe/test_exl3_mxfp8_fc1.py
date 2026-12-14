"""Regression tests for Exl3MxFC1Kernel16W epilogue warp synchronization."""

from __future__ import annotations

import ast
import inspect
import textwrap

import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
import pytest
import torch

from b12x._lib.quant.lut_e4m3 import lut_e4m3_direct_table
from b12x._lib.utils.device import current_cuda_stream
from b12x.moe._shared.kernels.exl3_mxfp8_moe import Exl3MxFC1Kernel16W
from b12x.testing.reference.helpers import require_b12x

_SENTINEL_U32 = 0xDEADBEEF


def _call_name(node: ast.AST) -> str | None:
    if not isinstance(node, ast.Call):
        return None
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def test_exl3_mxfp8_fc1_epilogue_sync_warp_guards_inplace_smem_reuse() -> None:
    """Require direct sync_warp() barriers around in-place gate_smem reuse."""
    source = textwrap.dedent(inspect.getsource(Exl3MxFC1Kernel16W._run_task))
    tree = ast.parse(source)

    row_loops = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id == "r_it"
    ]
    assert len(row_loops) == 1, (
        f"Expected one epilogue r_it loop, found {len(row_loops)}"
    )
    guard_blocks = [
        stmt.body
        for stmt in row_loops[0].body
        if isinstance(stmt, ast.If) and ast.unparse(stmt.test) == "abs_row < valid_rows"
    ]
    assert len(guard_blocks) == 1, (
        f"Expected one `if abs_row < valid_rows:` block, found {len(guard_blocks)}"
    )

    calls: dict[str, list[int]] = {
        "pb_ld_v4": [],
        "sync_warp": [],
        "st_shared_v4_f32": [],
        "_ld_shared_v2_f32": [],
    }
    for idx, stmt in enumerate(guard_blocks[0]):
        if (
            isinstance(stmt, ast.For)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id == "_pb"
            and any(_call_name(n) == "ld_shared_v4_f32" for n in ast.walk(stmt))
        ):
            calls["pb_ld_v4"].append(idx)
        elif isinstance(stmt, (ast.Expr, ast.Assign)) and (
            name := _call_name(stmt.value)
        ) in ("sync_warp", "st_shared_v4_f32", "_ld_shared_v2_f32"):
            calls[name].append(idx)

    assert calls["pb_ld_v4"], (
        "Expected _pb loop with ld_shared_v4_f32 reads in epilogue"
    )
    assert calls["st_shared_v4_f32"], (
        "Expected direct st_shared_v4_f32 write in epilogue"
    )
    assert calls["_ld_shared_v2_f32"], (
        "Expected direct _ld_shared_v2_f32 loads in epilogue"
    )
    assert any(
        max(calls["pb_ld_v4"]) < idx < min(calls["st_shared_v4_f32"])
        for idx in calls["sync_warp"]
    ), (
        "Missing direct cute.arch.sync_warp() WAR barrier before in-place st_shared_v4_f32"
    )
    assert any(
        max(calls["st_shared_v4_f32"]) < idx < min(calls["_ld_shared_v2_f32"])
        for idx in calls["sync_warp"]
    ), "Missing direct cute.arch.sync_warp() RAW barrier after st_shared_v4_f32"


@pytest.mark.parametrize(
    ("activation", "stages", "packed_rot"),
    [
        ("situ", 3, 0),
        ("silu", 2, 1),
    ],
)
def test_exl3_mxfp8_fc1_epilogue_all_compute_m_tiers(
    activation: str, stages: int, packed_rot: int
) -> None:
    """Verify all compute_m tiers (16, 32, 64) produce finite, deterministic output."""
    device = require_b12x()
    hidden_size = 256
    intermediate_size = 128
    num_experts = 2
    top_k = 2
    bits = 2
    valid_counts = (10, 24, 48)
    grid_ctas = 2
    rows_capacity = len(valid_counts) * 64
    num_tokens = 64

    gen = torch.Generator(device=device)
    gen.manual_seed(17 if packed_rot == 0 else 29)

    packed_a_u32 = (
        torch.randn(
            (num_tokens, hidden_size),
            dtype=torch.float32,
            device=device,
            generator=gen,
        )
        .clamp(-4.0, 4.0)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .view(torch.uint32)
        .reshape(-1)
    )
    a_scales_u32 = torch.full(
        (num_tokens * (hidden_size // 128),),
        0x7F7F7F7F,
        dtype=torch.int32,
        device=device,
    ).view(torch.uint32)
    w13_u32 = torch.randint(
        0,
        2**31 - 1,
        (num_experts * 2 * (hidden_size // 16) * (intermediate_size // 16) * 8 * bits,),
        dtype=torch.int32,
        device=device,
        generator=gen,
    ).view(torch.uint32)

    words_per_row = (intermediate_size // 128) * 32
    sf_base = rows_capacity * words_per_row
    out_words = sf_base + (intermediate_size // 128) * rows_capacity

    packed_route_indices = torch.full(
        (rows_capacity,), -1, dtype=torch.int32, device=device
    )
    for tile_idx, valid in enumerate(valid_counts):
        packed_route_indices[tile_idx * 64 : tile_idx * 64 + valid] = torch.arange(
            valid, dtype=torch.int32, device=device
        )
    block_expert_ids = torch.tensor([0, 1, 0], dtype=torch.int32, device=device)
    packed_route_count = torch.tensor([rows_capacity], dtype=torch.int32, device=device)
    direct_lut = lut_e4m3_direct_table(device)

    rot_stride = 3 * intermediate_size
    if packed_rot:
        rot_stride = intermediate_size + (intermediate_size // 8) + 8
    rot_f16 = torch.ones(
        (num_experts * rot_stride,), dtype=torch.float16, device=device
    )
    rot_u16 = rot_f16.view(torch.uint16)
    sign_patterns = torch.zeros((num_experts,), dtype=torch.uint8, device=device)
    sign_table = torch.ones(
        (3 * intermediate_size,), dtype=torch.float16, device=device
    )

    kernel = Exl3MxFC1Kernel16W(
        top_k=top_k,
        trellis_bits=bits,
        activation=activation,
        stages=stages,
    )
    stream = current_cuda_stream()

    def _launch_args(out_buf: torch.Tensor) -> tuple[object, ...]:
        return (
            from_dlpack(packed_a_u32),
            from_dlpack(a_scales_u32),
            from_dlpack(w13_u32),
            from_dlpack(out_buf),
            from_dlpack(packed_route_indices),
            from_dlpack(block_expert_ids),
            from_dlpack(packed_route_count),
            from_dlpack(direct_lut),
            from_dlpack(rot_f16),
            from_dlpack(rot_u16),
            from_dlpack(sign_patterns),
            from_dlpack(sign_table),
            num_tokens * top_k,
            rows_capacity,
            hidden_size // 128,
            intermediate_size // 128,
            packed_rot,
            grid_ctas,
            stream,
        )

    out_first = torch.full(
        (out_words,), _SENTINEL_U32, dtype=torch.uint32, device=device
    )
    out_second = out_first.clone()
    compiled = cute.compile(kernel, *_launch_args(out_first))
    for out_buf in (out_first, out_second):
        compiled(*_launch_args(out_buf))
    torch.cuda.synchronize()

    assert torch.equal(out_first, out_second), "Repeated launches diverged"

    payload_view = out_first[:sf_base].view(rows_capacity, words_per_row)
    scale_view = out_first[sf_base:].view(intermediate_size // 128, rows_capacity)
    for tile_idx, valid in enumerate(valid_counts):
        base = tile_idx * 64
        active_payload = payload_view[base : base + valid]
        inactive_payload = payload_view[base + valid : base + 64]
        active_scales = scale_view[:, base : base + valid]
        inactive_scales = scale_view[:, base + valid : base + 64]

        assert bool((active_payload != _SENTINEL_U32).any(dim=1).all()), (
            f"Tile {tile_idx} active payload rows were not all written"
        )
        assert bool((active_scales != _SENTINEL_U32).all()), (
            f"Tile {tile_idx} active scale rows were not all written"
        )
        assert bool(((active_payload.view(torch.uint8) & 0x7F) != 0x7F).all()), (
            f"Tile {tile_idx} active payload contains FP8 E4M3FN NaN bytes"
        )
        assert bool((active_scales.contiguous().view(torch.uint8) != 0xFF).all()), (
            f"Tile {tile_idx} active scales contain UE8M0 NaN bytes"
        )
        assert bool((inactive_payload == _SENTINEL_U32).all()), (
            f"Tile {tile_idx} inactive payload rows were overwritten"
        )
        assert bool((inactive_scales == _SENTINEL_U32).all()), (
            f"Tile {tile_idx} inactive scale rows were overwritten"
        )
