# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for BVT33 Lane B (ungated is_m64 race fix, ws_fp16, BVT33_TUNING)."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch

from b12x.moe import fused_moe
from b12x.moe._shared.p8.bvt33.kernels_prefill import (
    WS_FC1_BASE_SMEM_U32,
    WS_FC2_BASE_SMEM_U32,
    Bvt33WsFc1M128SiluKernel,
    Bvt33WsFc2M128Kernel,
)
from b12x.moe._shared.p8.bvt33.lut import CODEC_CONTRACT_PAIR_E4M3_V1
from b12x.moe._shared.p8.bvt33.ops import P8K_RATE_SB_BYTES, b33_st_na_evict_v2_u32
from b12x.moe._shared.p8.bvt33.runtime import (
    Bvt33Pair8kNativeTPMoE,
    Bvt33ProgramSpec,
    _bvt33_bundle_key,
    _bvt33_scratch_layout,
    bvt33_capacity_scratch_nbytes,
    compile_bvt33_programs,
)
from b12x.moe._shared.p8.bvt33.tuning import (
    BVT33_BACKEND,
    BVT33_TUNING,
    Bvt33LaunchConfig,
    Bvt33Query,
    bvt33_launch_spec,
)
from b12x.moe.fused_moe.trellismx_p8 import prepare_trellismx_bvt32_experts


def _make_cpu_runtime(
    *,
    experts: int = 16,
    hidden: int = 1536,
    inter: int = 3584,
    topk: int = 10,
    gated: bool = False,
    activation: str = "clamped_relu2",
    swiglu_limit: float = 16.0,
    route_out_fp16: bool | None = True,
    deterministic_prefill: bool = False,
):
    w1_rows = 2 * inter if gated else inter
    tensors = {
        "w1_codes": torch.zeros((64,), dtype=torch.uint8),
        "w1_expert_offsets": torch.zeros((experts,), dtype=torch.int64),
        "w1_expert_rates": torch.full((experts,), 3, dtype=torch.uint8),
        "w1_row_scales": torch.ones((experts, w1_rows), dtype=torch.float16),
        "w2_codes": torch.zeros((64,), dtype=torch.uint8),
        "w2_expert_offsets": torch.zeros((experts,), dtype=torch.int64),
        "w2_expert_rates": torch.full((experts,), 3, dtype=torch.uint8),
        "w2_row_scales": torch.ones((experts, hidden), dtype=torch.float16),
    }
    meta = {
        "schema": "bvt33-pair8k-e4m3-tp2.v1",
        "codec_contract": CODEC_CONTRACT_PAIR_E4M3_V1,
        "activation": activation,
        "gated": "1" if gated else "0",
        "apply_h128_in": "1",
        "apply_h128_mid": "1",
        "num_experts": str(experts),
        "hidden_size": str(hidden),
        "local_intermediate_size": str(inter),
        "tp_size": "2",
        "rank": "0",
        "layer": "0",
    }
    rt = Bvt33Pair8kNativeTPMoE(
        tensors,
        meta,
        layer=0,
        tp_rank=0,
        world_size=2,
        device=torch.device("cpu"),
        topk=topk,
        hidden=hidden,
        intermediate=inter,
        gated=gated,
        activation=activation,
        swiglu_limit=swiglu_limit,
        route_out_fp16=route_out_fp16,
        deterministic_prefill=deterministic_prefill,
    )
    return rt, meta


def test_bvt33_ws_fc1_and_ws_fc2_smem_reg_and_race_contracts():
    """Verify WsFc1 ungated is_m64 race fix, 0-spill reg targets, and WsFc2 2-CTA/SM SMEM + streaming stores."""
    sm12x_max_smem = 99 * 1024
    lut_entries = 4096
    lut_u32 = lut_entries // 2

    fc1_bytes = (WS_FC1_BASE_SMEM_U32 + lut_u32) * 4
    fc2_bytes = (WS_FC2_BASE_SMEM_U32 + lut_u32) * 4

    # WsFc1 retains full 32 KiB s_a epilogue footprint (zero overlap with s_tok/s_eoff on M>64);
    # WsFc2 fits 2 CTAs/SM on both SM120 and SM121 (34,368 B * 2 <= 99 KiB).
    assert fc1_bytes <= sm12x_max_smem
    assert fc2_bytes * 2 <= sm12x_max_smem

    k_ungated = Bvt33WsFc1M128SiluKernel(
        hidden=1536, inter=3584, gated=False, activation="clamped_relu2", clamp_scale=16.0, max_rregcount=128
    )
    assert k_ungated.max_rregcount == 128
    assert k_ungated.gated is False

    # Gated kernel retains 168-reg default, gated-only 8P+4C M64 path, and active_cons ungated race guard.
    k_gated = Bvt33WsFc1M128SiluKernel(hidden=5120, inter=1152, gated=True)
    assert k_gated.max_rregcount == 168
    src_fc1 = inspect.getsource(Bvt33WsFc1M128SiluKernel.kernel)
    assert "active_cons" in src_fc1
    assert "if cutlass.const_expr(self.gated) and is_m64 != Int32(0):" in src_fc1
    assert "_p8k_fc1_prod_8p_m64_rate" in src_fc1

    # WsFc2 route_out_fp16 uses streaming L1::no_allocate.L2::cache_hint store.
    k_fc2 = Bvt33WsFc2M128Kernel(hidden=1536, inter=3584, topk=10, route_out_fp16=True)
    assert k_fc2.route_out_fp16 is True
    assert "st.global.L1::no_allocate.L2::cache_hint.v2.b32" in inspect.getsource(
        b33_st_na_evict_v2_u32
    )
    assert "b33_st_na_evict_v2_u32" in inspect.getsource(Bvt33WsFc2M128Kernel.kernel) or (
        "b33_st_na_evict_v2_u32"
        in inspect.getsource(
            __import__(
                "b12x.moe._shared.p8.bvt33.kernels_prefill",
                fromlist=["_p8k_fc2_drain_row"],
            )._p8k_fc2_drain_row
        )
    )


def test_bvt33_ws_fp16_scratch_and_bundle_key_contracts():
    """Verify ws_fp16 scratch layout, bundle key separation, and compile_bvt33_programs routing."""
    spec_f32 = Bvt33ProgramSpec(
        experts=512,
        hidden=1536,
        intermediate=3584,
        topk=10,
        gated=False,
        activation="clamped_relu2",
        clamp_scale=16.0,
        route_out_fp16=False,
    )
    spec_fp16 = bvt33_launch_spec(spec_f32, Bvt33LaunchConfig(arm="ws_fp16"))
    assert spec_fp16.route_out_fp16 is True
    assert spec_fp16.arm == "ws_fp16"
    assert _bvt33_bundle_key(spec_f32, 0) != _bvt33_bundle_key(spec_fp16, 0)

    offs_f32, nb_f32 = _bvt33_scratch_layout(
        512, 1536, 3584, 10, 4096, regime1_max_m=1024, route_out_fp16=False, arm="ws_f32"
    )
    offs_fp16, nb_fp16 = _bvt33_scratch_layout(
        512,
        1536,
        3584,
        10,
        4096,
        regime1_max_m=1024,
        route_out_fp16=True,
        arm="ws_fp16",
    )
    assert offs_f32["route_output"][1] == 1024 * 10 * 1536 * 2
    assert offs_fp16["route_output"][1] == 4096 * 10 * 1536 * 2
    assert nb_fp16 > nb_f32
    assert bvt33_capacity_scratch_nbytes(spec_fp16, 4096) == nb_fp16


def test_bvt33_tuning_ungated_and_gated_contracts():
    """BVT33_TUNING excludes gated-only m16_8w on gated=False and preserves gated=True DeepSeek space."""
    sm121 = SimpleNamespace(compute_capability=(12, 1), sm_count=48)
    sm120 = SimpleNamespace(compute_capability=(12, 0), sm_count=188)

    q_ungated_4k = Bvt33Query(
        backend=BVT33_BACKEND,
        package="bvt33",
        options="default",
        num_experts=512,
        hidden_size=1536,
        intermediate_size=3584,
        top_k=10,
        num_tokens=4096,
        gated=False,
        activation="clamped_relu2",
        swiglu_limit=16.0,
        route_out_fp16=True,
    )
    assert BVT33_TUNING.default_config(q_ungated_4k, sm121).arm == "ws_fp16"
    assert BVT33_TUNING.default_config(q_ungated_4k, sm120).arm == "ws_f32"

    q_ungated_16 = Bvt33Query(
        backend=BVT33_BACKEND,
        package="bvt33",
        options="default",
        num_experts=512,
        hidden_size=1536,
        intermediate_size=3584,
        top_k=10,
        num_tokens=16,
        gated=False,
        activation="clamped_relu2",
        swiglu_limit=16.0,
    )
    arms_ungated = {cfg.arm for _, cfg in BVT33_TUNING.choices(q_ungated_16, sm121)}
    assert "m16_4w" in arms_ungated
    assert "m16_8w" not in arms_ungated
    assert BVT33_TUNING.default_config(q_ungated_16, sm121).arm == "m16_4w"
    with pytest.raises(ValueError, match="m16_8w"):
        BVT33_TUNING.validate_config(
            q_ungated_16, Bvt33LaunchConfig(arm="m16_8w"), sm121
        )

    q_gated_16 = Bvt33Query(
        backend=BVT33_BACKEND,
        package="bvt33",
        options="default",
        num_experts=384,
        hidden_size=5120,
        intermediate_size=1152,
        top_k=6,
        num_tokens=16,
        gated=True,
        activation="silu",
        swiglu_limit=10.0,
    )
    arms_gated = {cfg.arm for _, cfg in BVT33_TUNING.choices(q_gated_16, sm120)}
    assert "m16_8w" in arms_gated and "m16_4w" in arms_gated
    assert BVT33_TUNING.default_config(q_gated_16, sm120).arm == "m16_8w"

    # End-to-end plan_execution wires BVT33_TUNING with gated=False and clamped_relu2.
    rt, meta = _make_cpu_runtime(
        experts=16, hidden=1536, inter=3584, topk=10, gated=False, activation="clamped_relu2", swiglu_limit=16.0
    )
    bundle = prepare_trellismx_bvt32_experts(rt, meta, top_k=10)
    plan = fused_moe.plan_execution(
        experts=bundle,
        capacity=fused_moe.ExecutionCapacity(max_tokens=4096, top_k=10),
    )
    assert plan.contract is BVT33_TUNING
    assert plan.query.gated is False
    assert plan.query.activation == "clamped_relu2"
    assert plan.query.swiglu_limit == 16.0


def test_bvt33_compile_bvt33_programs_dispatches_ws_fp16(monkeypatch):
    import b12x.moe._shared.p8.bvt33.runtime as bvt33_rt_mod

    seen: list[tuple[bool, bool, bool]] = []
    monkeypatch.setattr(
        bvt33_rt_mod,
        "_compile_bvt33_bundle",
        lambda *args, **kwargs: (
            seen.append(
                (
                    bool(args[6]),  # gated
                    bool(kwargs["need_prefill"]),
                    bool(kwargs["route_out_fp16"]),
                )
            ),
            object(),
        )[1],
    )
    spec = Bvt33ProgramSpec(
        experts=16,
        hidden=1536,
        intermediate=3584,
        topk=10,
        gated=False,
        activation="clamped_relu2",
        clamp_scale=16.0,
        route_out_fp16=True,
        arm="ws_fp16",
    )
    compile_bvt33_programs(spec, 512, ordinal=0)
    assert seen == [(False, True, True)]
    assert len(P8K_RATE_SB_BYTES) == 8
