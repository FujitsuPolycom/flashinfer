# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU and SM12x CUDA contract tests for BVT33 hyb_n32k64 ungated M96/M192 prefill and M16 spill fix."""

from __future__ import annotations

import inspect
import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from b12x.moe._shared.p8.bvt32.kernels_decode import Bvt32RouteGroupKernel
from b12x.moe._shared.p8.bvt33.kernels_prefill import (
    WS_FC1_UNGATED_M96_BASE_SMEM_U32,
    WS_FC1_UNGATED_M192_BASE_SMEM_U32,
    WS_FC2_M96_BASE_SMEM_U32,
    WS_FC2_M192_BASE_SMEM_U32,
    Bvt33WsFc1UngatedKernel,
    Bvt33WsFc2UngatedKernel,
)
from b12x.moe._shared.p8.bvt33.lut import CODEC_CONTRACT_PAIR_E4M3_V1
from b12x.moe._shared.p8.bvt33.ops import (
    N32K64_DEFAULT_SBITS_PACKED,
    P8K_RATE_SB_BYTES,
    b33_st_na_evict_u32,
    b33_st_na_evict_v2_u32,
)
from b12x.moe._shared.p8.bvt33.runtime import (
    BVT33_COMPILE_VERSION,
    Bvt33CompiledPrograms,
    Bvt33Pair8kNativeTPMoE,
    Bvt33ProgramSpec,
    _bvt33_scratch_layout,
    _compile_bvt33_bundle,
    _resolve_route_out_fp16,
    bvt33_capacity_scratch_nbytes,
    compile_bvt33_programs,
)

_RATES_CYCLE = (0, 1, 3, 5, 6, 7)


def _is_sm12x() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major == 12


def _make_runtime(
    *,
    device: torch.device,
    experts: int = 16,
    hidden: int = 512,
    inter: int = 512,
    topk: int = 10,
    gated: bool = False,
    activation: str = "clamped_relu2",
    swiglu_limit: float = 16.0,
    tile_layout: str = "hyb_n32k64",
    sign_xor_mode: str = "hash_msb_d2",
    route_out_fp16: bool | None = True,
    deterministic_prefill: bool = False,
    synthetic_weights: bool = False,
):
    w1_rows = 2 * inter if gated else inter
    if synthetic_weights:
        g = torch.Generator(device="cpu").manual_seed(4321)
        rates = [_RATES_CYCLE[e % len(_RATES_CYCLE)] for e in range(experts)]
        n_sb_w1 = (w1_rows // 16) * (hidden // 128)
        n_sb_w2 = (hidden // 16) * (inter // 128)
        w1_chunks, w2_chunks, w1_offs, w2_offs = [], [], [], []
        c1 = c2 = 0
        for r in rates:
            nb1 = n_sb_w1 * P8K_RATE_SB_BYTES[r]
            nb2 = n_sb_w2 * P8K_RATE_SB_BYTES[r]
            w1_offs.append(c1)
            w2_offs.append(c2)
            w1_chunks.append(
                torch.randint(0, 256, (nb1,), dtype=torch.uint8, generator=g)
            )
            w2_chunks.append(
                torch.randint(0, 256, (nb2,), dtype=torch.uint8, generator=g)
            )
            c1 += nb1
            c2 += nb2
        tensors = {
            "w1_codes": torch.cat(w1_chunks),
            "w1_expert_offsets": torch.tensor(w1_offs, dtype=torch.int64),
            "w1_expert_rates": torch.tensor(rates, dtype=torch.uint8),
            "w1_row_scales": torch.ones((experts, w1_rows), dtype=torch.float16) * 0.05,
            "w2_codes": torch.cat(w2_chunks),
            "w2_expert_offsets": torch.tensor(w2_offs, dtype=torch.int64),
            "w2_expert_rates": torch.tensor(rates, dtype=torch.uint8),
            "w2_row_scales": torch.ones((experts, hidden), dtype=torch.float16) * 0.05,
        }
    else:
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
        "tile_layout": tile_layout,
        "sign_xor_mode": sign_xor_mode,
        "num_experts": str(experts),
        "hidden_size": str(hidden),
        "local_intermediate_size": str(inter),
        "tp_size": "2",
        "rank": "0",
        "layer": "0",
    }
    if tile_layout == "hyb_n32k64":
        meta["rate_ids"] = json.dumps([0, 1, 3, 5, 6, 7])
        meta["rate_k_step"] = json.dumps([3, 4, 5, 6, 7, 8])
        meta["rate_s_bits"] = json.dumps([11, 11, 11, 10, 9, 8])
    rt = Bvt33Pair8kNativeTPMoE(
        tensors,
        meta,
        layer=0,
        tp_rank=0,
        world_size=2,
        device=device,
        topk=topk,
        hidden=hidden,
        intermediate=inter,
        gated=gated,
        activation=activation,
        swiglu_limit=swiglu_limit,
        sign_xor_mode=sign_xor_mode,
        tile_layout=tile_layout,
        route_out_fp16=route_out_fp16,
        deterministic_prefill=deterministic_prefill,
    )
    return rt, meta


def test_bvt32_route_group_non_pow2_and_validation():
    rg96 = Bvt32RouteGroupKernel(experts=512, topk=10, hidden=1536, tile_m=96)
    rg192 = Bvt32RouteGroupKernel(experts=512, topk=10, hidden=1536, tile_m=192)
    rg128 = Bvt32RouteGroupKernel(experts=512, topk=10, hidden=1536, tile_m_shift=7)
    rg64 = Bvt32RouteGroupKernel(experts=512, topk=10, hidden=1536, tile_m=64)
    rg128_exp = Bvt32RouteGroupKernel(experts=512, topk=10, hidden=1536, tile_m=128)
    assert rg96.tile_m == 96 and not rg96.tile_m_is_pow2
    assert rg192.tile_m == 192 and not rg192.tile_m_is_pow2
    assert rg128.tile_m == 128 and rg128.tile_m_is_pow2 and rg128.tile_m_shift == 7
    assert rg64.tile_m == 64 and rg64.tile_m_is_pow2 and rg64.tile_m_shift == 6
    assert (
        rg128_exp.tile_m == 128
        and rg128_exp.tile_m_is_pow2
        and rg128_exp.tile_m_shift == 7
    )
    with pytest.raises(ValueError, match="tile_m"):
        Bvt32RouteGroupKernel(experts=512, topk=10, hidden=1536, tile_m=-1)


def test_bvt33_hyb_ungated_m96_m192_smem_ptx_and_spill_fix_contracts():
    assert BVT33_COMPILE_VERSION >= 35
    sm12x_max_smem = 99 * 1024
    lut_u32 = 4096 // 2

    # M96 fits 2 CTAs/SM; M192 fits 1 CTA/SM with 1 KiB driver overhead margin.
    assert (
        (WS_FC1_UNGATED_M96_BASE_SMEM_U32 + lut_u32) * 4 + 1024
    ) * 2 <= sm12x_max_smem
    assert ((WS_FC2_M96_BASE_SMEM_U32 + lut_u32) * 4 + 1024) * 2 <= sm12x_max_smem
    assert (WS_FC1_UNGATED_M192_BASE_SMEM_U32 + lut_u32) * 4 + 1024 <= sm12x_max_smem
    assert (WS_FC2_M192_BASE_SMEM_U32 + lut_u32) * 4 + 1024 <= sm12x_max_smem

    for tile_m in (96, 192):
        k1 = Bvt33WsFc1UngatedKernel(
            tile_m=tile_m,
            tile_layout="hyb_n32k64",
            sign_xor_mode="hash_msb_d2",
            rate_s_bits_packed=N32K64_DEFAULT_SBITS_PACKED,
        )
        k2 = Bvt33WsFc2UngatedKernel(
            tile_m=tile_m,
            tile_layout="hyb_n32k64",
            sign_xor_mode="hash_msb_d2",
            rate_s_bits_packed=N32K64_DEFAULT_SBITS_PACKED,
            route_out_fp16=True,
        )
        assert (
            k1.max_rregcount == 128
            and k1.tile_m == tile_m
            and k1.tile_layout == "hyb_n32k64"
        )
        assert (
            k2.max_rregcount == 128
            and k2.tile_m == tile_m
            and k2.tile_layout == "hyb_n32k64"
        )

    with pytest.raises(ValueError, match="tile_m"):
        Bvt33WsFc1UngatedKernel(tile_m=128, tile_layout="hyb_n32k64")
    with pytest.raises(ValueError, match="tile_layout"):
        Bvt33WsFc1UngatedKernel(tile_m=96, tile_layout="hyb_4x32")
    with pytest.raises(ValueError, match="tile_layout"):
        Bvt33WsFc1UngatedKernel(tile_m=96, tile_layout="n16k128")
    with pytest.raises(ValueError, match="k_dim"):
        Bvt33WsFc1UngatedKernel(hidden=32, inter=256, tile_m=96)
    with pytest.raises(ValueError, match="out_dim"):
        Bvt33WsFc1UngatedKernel(hidden=128, inter=64, tile_m=96)

    assert "st.global.L1::no_allocate.L2::cache_hint.b32" in inspect.getsource(
        b33_st_na_evict_u32
    )
    assert "st.global.L1::no_allocate.L2::cache_hint.v2.b32" in inspect.getsource(
        b33_st_na_evict_v2_u32
    )
    assert "b3_pack_f32x2_to_h2_sat" in inspect.getsource(
        Bvt33WsFc1UngatedKernel._store_acc
    )

    bundle_src = inspect.getsource(_compile_bvt33_bundle)
    assert (
        'ptxas_extra=("-O2" if str(tile_layout) == "hyb_n32k64" else "")' in bundle_src
    )
    assert "use_noalloc=True" not in bundle_src


def test_bvt33_hyb_route_out_fp16_l2_defaults_and_scratch_sizing():
    mib = 1024 * 1024
    # Auto L2-size threshold: <= 32 MiB (GB10 24 MiB) -> True; > 32 MiB (RTX 5090 96 MiB) -> False.
    assert _resolve_route_out_fp16(False, "hyb_n32k64", 24 * mib, None) is True
    assert _resolve_route_out_fp16(False, "hyb_n32k64", 32 * mib, None) is True
    assert _resolve_route_out_fp16(False, "hyb_n32k64", 96 * mib, None) is False
    assert _resolve_route_out_fp16(False, "hyb_n32k64", 0, None) is False
    assert _resolve_route_out_fp16(False, "hyb_n32k64", 96 * mib, True) is True
    assert _resolve_route_out_fp16(False, "hyb_n32k64", 24 * mib, False) is False
    assert _resolve_route_out_fp16(True, "hyb_n32k64", 24 * mib, None) is False
    assert _resolve_route_out_fp16(True, "hyb_n32k64", 24 * mib, True) is False
    assert _resolve_route_out_fp16(False, "hyb_4x32", 24 * mib, True) is False
    assert _resolve_route_out_fp16(False, "n16k128", 24 * mib, None) is False
    assert _resolve_route_out_fp16(False, "n16k128", 24 * mib, True) is False

    cpu = torch.device("cpu")
    rt_g, _ = _make_runtime(
        device=cpu,
        hidden=1536,
        inter=3584,
        gated=True,
        activation="silu",
        swiglu_limit=10.0,
        route_out_fp16=True,
    )
    assert rt_g.route_out_fp16 is False
    assert rt_g.program_spec.route_out_fp16 is False

    rt_fp16, _ = _make_runtime(
        device=cpu, hidden=1536, inter=3584, gated=False, route_out_fp16=True
    )
    rt_f32, _ = _make_runtime(
        device=cpu, hidden=1536, inter=3584, gated=False, route_out_fp16=False
    )
    assert rt_fp16.route_out_fp16 is True
    assert rt_f32.route_out_fp16 is False

    offs_f32, nb_f32 = _bvt33_scratch_layout(
        512, 1536, 3584, 10, 4096, regime1_max_m=1024, route_out_fp16=False
    )
    offs_fp16, nb_fp16 = _bvt33_scratch_layout(
        512, 1536, 3584, 10, 4096, regime1_max_m=1024, route_out_fp16=True
    )
    assert offs_f32["route_output"][1] == 1024 * 10 * 1536 * 2
    assert offs_fp16["route_output"][1] == 4096 * 10 * 1536 * 2
    assert nb_fp16 > nb_f32
    spec_fp16 = Bvt33ProgramSpec(
        experts=512,
        hidden=1536,
        intermediate=3584,
        topk=10,
        gated=False,
        activation="clamped_relu2",
        clamp_scale=16.0,
        tile_layout="hyb_n32k64",
        sign_xor_mode="hash_msb_d2",
        route_out_fp16=True,
    )
    assert bvt33_capacity_scratch_nbytes(spec_fp16, 4096) == nb_fp16


def test_bvt33_hyb_m96_m192_dispatch_and_sm_portability(monkeypatch):
    import b12x.moe._shared.p8.bvt33.runtime as bvt33_rt_mod

    calls: list[tuple[str, int]] = []

    def _rec(name: str):
        def _fn(*args):
            grid = int(args[-2]) if name.startswith("ws_fc") else 0
            calls.append((name, grid))

        return _fn

    fake_progs = SimpleNamespace(
        prep_a=_rec("prep_a"),
        route_grp_128=_rec("route_grp_128"),
        route_grp_96=_rec("route_grp_96"),
        route_grp_192=_rec("route_grp_192"),
        ws_fc1=_rec("ws_fc1"),
        ws_fc2=_rec("ws_fc2"),
        ws_fc1_m96=_rec("ws_fc1_m96"),
        ws_fc2_m96=_rec("ws_fc2_m96"),
        ws_fc1_m192=_rec("ws_fc1_m192"),
        ws_fc2_m192=_rec("ws_fc2_m192"),
        zero_f32=_rec("zero_f32"),
        cast_f32=_rec("cast_f32"),
        cast_f32_accum=_rec("cast_f32_accum"),
        reduce_topk=_rec("reduce_topk"),
        reduce_topk_accum=_rec("reduce_topk_accum"),
    )

    class _NullCtx:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(torch.cuda, "device", lambda _d: _NullCtx())
    monkeypatch.setattr(bvt33_rt_mod, "current_cuda_stream", lambda: 0)
    cpu = torch.device("cpu")

    for sms in (40, 44, 48):
        monkeypatch.setattr(
            bvt33_rt_mod,
            "effective_cooperative_sms",
            lambda _d, _r, stream=None, _s=sms: _s,
        )
        for route_fp16 in (True, False):
            rt_u, _ = _make_runtime(
                device=cpu,
                experts=16,
                hidden=1536,
                inter=3584,
                topk=10,
                gated=False,
                route_out_fp16=route_fp16,
            )
            monkeypatch.setattr(rt_u, "_require_programs", lambda *a, **kw: fake_progs)
            for m, expected in (
                (
                    153,
                    [
                        ("route_grp_96", 0),
                        ("ws_fc1_m96", sms * 2),
                        ("ws_fc2_m96", sms * 2),
                    ],
                ),
                (
                    154,
                    [("route_grp_192", 0), ("ws_fc1_m192", sms), ("ws_fc2_m192", sms)],
                ),
            ):
                calls.clear()
                _, req = _bvt33_scratch_layout(
                    16, 1536, 3584, 10, m, regime1_max_m=1024, route_out_fp16=route_fp16
                )
                scr = torch.empty((req,), dtype=torch.uint8)
                rt_u(
                    torch.zeros((m, 1536), dtype=torch.bfloat16),
                    torch.ones((m, 10), dtype=torch.float32),
                    torch.zeros((m, 10), dtype=torch.int32),
                    scratch=scr,
                    force_regime=2,
                )
                ws_calls = [
                    c for c in calls if c[0].startswith(("route_grp_", "ws_fc"))
                ]
                assert ws_calls == expected
                if route_fp16:
                    assert any(c[0] == "reduce_topk" for c in calls)
                    assert not any(c[0] == "zero_f32" for c in calls)
                else:
                    assert any(c[0] == "zero_f32" for c in calls)
                    assert any(c[0] == "cast_f32" for c in calls)

    monkeypatch.setattr(
        bvt33_rt_mod, "effective_cooperative_sms", lambda _d, _r, stream=None: 48
    )
    rt_g, _ = _make_runtime(
        device=cpu,
        experts=16,
        hidden=1536,
        inter=1024,
        topk=10,
        gated=True,
        activation="silu",
        swiglu_limit=10.0,
        route_out_fp16=False,
    )
    monkeypatch.setattr(rt_g, "_require_programs", lambda *a, **kw: fake_progs)
    calls.clear()
    _, req = _bvt33_scratch_layout(16, 1536, 1024, 10, 200, regime1_max_m=1024)
    scr = torch.empty((req,), dtype=torch.uint8)
    rt_g(
        torch.zeros((200, 1536), dtype=torch.bfloat16),
        torch.ones((200, 10), dtype=torch.float32),
        torch.zeros((200, 10), dtype=torch.int32),
        scratch=scr,
        force_regime=2,
    )
    ws_calls = [c for c in calls if c[0].startswith(("route_grp_", "ws_fc"))]
    assert ws_calls == [("route_grp_128", 0), ("ws_fc1", 48), ("ws_fc2", 96)]

    # Legacy n16k128 ungated path remains strictly untouched on M128.
    rt_n16, _ = _make_runtime(
        device=cpu,
        experts=16,
        hidden=1536,
        inter=1024,
        topk=10,
        gated=False,
        activation="clamped_relu2",
        swiglu_limit=16.0,
        tile_layout="n16k128",
        sign_xor_mode="pair_msb",
        route_out_fp16=True,
    )
    assert rt_n16.route_out_fp16 is False
    assert rt_n16.program_spec.route_out_fp16 is False
    monkeypatch.setattr(rt_n16, "_require_programs", lambda *a, **kw: fake_progs)
    calls.clear()
    _, req = _bvt33_scratch_layout(16, 1536, 1024, 10, 200, regime1_max_m=1024)
    scr = torch.empty((req,), dtype=torch.uint8)
    rt_n16(
        torch.zeros((200, 1536), dtype=torch.bfloat16),
        torch.ones((200, 10), dtype=torch.float32),
        torch.zeros((200, 10), dtype=torch.int32),
        scratch=scr,
        force_regime=2,
    )
    ws_calls = [c for c in calls if c[0].startswith(("route_grp_", "ws_fc"))]
    assert ws_calls == [("route_grp_128", 0), ("ws_fc1", 48), ("ws_fc2", 96)]


def test_bvt33_hyb_ungated_has_prefill_cache_hit_and_no_clobber(monkeypatch):
    """Unmocked cache regression test: ungated prefill bundle hits & resists decode clobber."""
    import b12x.moe._shared.p8.bvt33.runtime as bvt33_rt_mod

    def _bundle(*, has_ungated_prefill: bool) -> Bvt33CompiledPrograms:
        sentinel = object() if has_ungated_prefill else None
        return Bvt33CompiledPrograms(
            prep_a=object(),
            route_grp_16=object(),
            route_grp_128=None,
            dec_w1_n8=object(),
            dec_w1_n16=object(),
            dec_w2_64=object(),
            dec_w2_32=object(),
            m16_w1_8w=object(),
            m16_w1_4w=object(),
            m16_w2=object(),
            ws_fc1=None,
            ws_fc2=None,
            zero_f32=None,
            cast_f32=None,
            cast_f32_accum=None,
            reduce_topk=object(),
            reduce_topk_accum=object(),
            route_grp_96=sentinel,
            route_grp_192=sentinel,
            ws_fc1_m96=sentinel,
            ws_fc2_m96=sentinel,
            ws_fc1_m192=sentinel,
            ws_fc2_m192=sentinel,
        )

    rt_u, _ = _make_runtime(
        device=torch.device("cpu"),
        experts=16,
        hidden=1536,
        inter=3584,
        topk=10,
        gated=False,
        route_out_fp16=True,
    )
    prefill_bundle = _bundle(has_ungated_prefill=True)
    decode_bundle = _bundle(has_ungated_prefill=False)
    assert prefill_bundle.has_prefill is True
    assert decode_bundle.has_prefill is False

    def _fail_compile(*args, **kwargs):
        raise AssertionError("compile_bvt33_programs must not be called on cache hit")

    monkeypatch.setattr(bvt33_rt_mod, "compile_bvt33_programs", _fail_compile)
    # Decode -> prefill upgrades cleanly, and prefill -> decode refuses to clobber.
    rt_u.install_compiled_programs(decode_bundle, tokens=16)
    rt_u.install_compiled_programs(prefill_bundle, tokens=4096)
    rt_u.install_compiled_programs(decode_bundle, tokens=16)
    got = rt_u._require_programs(4096, force_prefill=True)
    assert got is prefill_bundle


def test_bvt33_compile_programs_forwards_route_out_fp16_and_tile_layout(monkeypatch):
    import b12x.moe._shared.p8.bvt33.runtime as bvt33_rt_mod

    seen: list[tuple[bool, str, bool, bool]] = []
    monkeypatch.setattr(
        bvt33_rt_mod,
        "_compile_bvt33_bundle",
        lambda *args, **kwargs: (
            seen.append(
                (
                    bool(args[6]),  # gated
                    str(args[12]),  # tile_layout
                    bool(kwargs["need_prefill"]),
                    bool(kwargs["route_out_fp16"]),
                )
            ),
            object(),
        )[1],
    )
    spec = Bvt33ProgramSpec(
        experts=512,
        hidden=1536,
        intermediate=3584,
        topk=10,
        gated=False,
        activation="clamped_relu2",
        clamp_scale=16.0,
        tile_layout="hyb_n32k64",
        sign_xor_mode="hash_msb_d2",
        route_out_fp16=True,
    )
    compile_bvt33_programs(spec, 4096, ordinal=0)
    assert seen == [(False, "hyb_n32k64", True, True)]


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
def test_bvt33_hyb_ungated_m96_m192_edge_40sm_and_poisoned_graphs_cuda():
    """SM120/SM121 CUDA contract: M96/M192 edge parity, -1 routes, 40-SM cap, 3x poisoned graphs, and BVT4-008 high-RMS."""
    dev = torch.device("cuda:0")
    sms = int(torch.cuda.get_device_properties(dev).multi_processor_count)
    reserve_40 = max(0, sms - 40)

    rt_fp16, _ = _make_runtime(
        device=dev,
        experts=16,
        hidden=512,
        inter=512,
        topk=10,
        gated=False,
        route_out_fp16=True,
        synthetic_weights=True,
    )
    rt_f32, _ = _make_runtime(
        device=dev,
        experts=16,
        hidden=512,
        inter=512,
        topk=10,
        gated=False,
        route_out_fp16=False,
        synthetic_weights=True,
    )

    def _inputs(m: int, seed: int = 100, rms: float = 0.5):
        g = torch.Generator(device="cpu").manual_seed(seed + m)
        x = (torch.randn((m, 512), dtype=torch.bfloat16, generator=g) * rms).to(dev)
        ids = torch.topk(torch.randn((m, 16), generator=g), 10, dim=-1).indices.to(
            dtype=torch.int32, device=dev
        )
        wts = torch.softmax(torch.randn((m, 10), generator=g), dim=-1).to(dev)
        return x.contiguous(), wts.contiguous(), ids.contiguous()

    # 1. Edge-tile parity vs R1 across M96 (<= 153) and M192 (>= 154) boundaries.
    for m in (95, 96, 97, 153, 154, 191, 192, 193, 256):
        x, wts, ids = _inputs(m)
        scr_fp16 = torch.empty(
            (bvt33_capacity_scratch_nbytes(rt_fp16.program_spec, m),),
            dtype=torch.uint8,
            device=dev,
        )
        scr_f32 = torch.empty(
            (bvt33_capacity_scratch_nbytes(rt_f32.program_spec, m),),
            dtype=torch.uint8,
            device=dev,
        )
        ref = rt_fp16(x, wts, ids, scratch=scr_fp16, force_regime=1)
        out_fp16 = rt_fp16(x, wts, ids, scratch=scr_fp16, force_regime=2)
        out_f32 = rt_f32(x, wts, ids, scratch=scr_f32, force_regime=2)
        assert torch.equal(out_fp16, ref), f"ws_fp16 not bit-exact at M={m}"
        cos = F.cosine_similarity(
            out_f32.float().flatten(), ref.float().flatten(), dim=0
        ).item()
        assert cos >= 0.99999 and torch.isfinite(out_f32).all(), (
            f"ws_f32 mismatch at M={m}: cos={cos}"
        )

    # 2. All-invalid (-1) routes with 0xa5-poisoned scratch must yield exact zeros.
    for rt in (rt_fp16, rt_f32):
        for m in (96, 192):
            x, wts, _ = _inputs(m)
            ids_inv = torch.full((m, 10), -1, dtype=torch.int32, device=dev)
            scr = torch.full(
                (bvt33_capacity_scratch_nbytes(rt.program_spec, m),),
                0xA5,
                dtype=torch.uint8,
                device=dev,
            )
            out = rt(x, wts, ids_inv, scratch=scr, force_regime=2)
            assert torch.equal(out, torch.zeros_like(out))

    # 3. 40-SM cap portability (bit-exact match vs full SMs) for both M96 and M192.
    for m in (153, 192):
        x, wts, ids = _inputs(m)
        scr = torch.empty(
            (bvt33_capacity_scratch_nbytes(rt_fp16.program_spec, m),),
            dtype=torch.uint8,
            device=dev,
        )
        full = rt_fp16(x, wts, ids, scratch=scr, force_regime=2)
        cap40 = rt_fp16(
            x, wts, ids, scratch=scr, force_regime=2, reserve_sms=reserve_40
        )
        assert torch.equal(full, cap40), f"40-SM cap mismatch at M={m}"

    # 4. 3x poisoned CUDA graph replays (0xa5 / 0x5a / 0xff) bit-exact on ws_fp16.
    for m in (96, 192):
        x, wts, ids = _inputs(m)
        scr = torch.empty(
            (bvt33_capacity_scratch_nbytes(rt_fp16.program_spec, m),),
            dtype=torch.uint8,
            device=dev,
        )
        out_g = torch.empty((m, 512), dtype=torch.bfloat16, device=dev)
        ref = rt_fp16(x, wts, ids, scratch=scr, force_regime=2)
        # Warmup before capture
        rt_fp16(x, wts, ids, out_g, scratch=scr, force_regime=2)
        torch.cuda.synchronize()
        g_cuda = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_cuda):
            rt_fp16(x, wts, ids, out_g, scratch=scr, force_regime=2)
        for fill in (0xA5, 0x5A, 0xFF):
            scr.fill_(fill)
            out_g.view(torch.uint8).fill_(fill)
            g_cuda.replay()
            torch.cuda.synchronize()
            assert torch.equal(out_g, ref), f"Poison 0x{fill:x} leaked at M={m}"

    # 5. BVT4-008 Regime 0 & Regime 2 (ws_fp16 / ws_f32) high-RMS finiteness check (rms=1..100).
    for rms in (1.0, 20.0, 100.0):
        x, wts, ids = _inputs(1, seed=777, rms=rms)
        scr = torch.empty(
            (bvt33_capacity_scratch_nbytes(rt_fp16.program_spec, 1),),
            dtype=torch.uint8,
            device=dev,
        )
        out_r0 = rt_fp16(x, wts, ids, scratch=scr, force_regime=0)
        assert torch.isfinite(out_r0).all(), f"BVT4-008 R0 non-finite at rms={rms}"

        for m in (96, 192):
            x2, wts2, ids2 = _inputs(m, seed=888, rms=rms)
            for tag, rt in (("ws_fp16", rt_fp16), ("ws_f32", rt_f32)):
                scr2 = torch.empty(
                    (bvt33_capacity_scratch_nbytes(rt.program_spec, m),),
                    dtype=torch.uint8,
                    device=dev,
                )
                out_r2 = rt(x2, wts2, ids2, scratch=scr2, force_regime=2)
                assert torch.isfinite(out_r2).all(), (
                    f"BVT4-008 R2 {tag} non-finite at M={m} rms={rms}"
                )
