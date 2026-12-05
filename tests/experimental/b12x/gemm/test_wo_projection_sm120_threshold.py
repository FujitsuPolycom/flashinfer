"""SM120 WO projection MXFP8 crossover threshold, non-SM120 invariance, and CUDA parity."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x.gemm import wo_projection as wo
from b12x.gemm._shared.wo_mxfp8 import (
    quantize_wo_projection_weights_mxfp8_torch,
)
from b12x.gemm.wo_projection._tuning import (
    TUNING,
    WoProjectionConfig,
    WoProjectionQuery,
)
from b12x.preparation import (
    DeviceIdentity,
    PreparedCall,
    PreparationSession,
    detect_device,
)
from ..conftest import require_b12x

SM120_5090 = DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA GeForce RTX 5090")
SM120_PRO6000 = DeviceIdentity("nvidia", (12, 0), 188, "NVIDIA RTX PRO 6000 Blackwell")
SM121_GB10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
SM90_H100 = DeviceIdentity("nvidia", (9, 0), 132, "NVIDIA H100")
SM100_B200 = DeviceIdentity("nvidia", (10, 0), 160, "NVIDIA B200")
SM103_B300 = DeviceIdentity("nvidia", (10, 3), 160, "NVIDIA B300")


def _inv_rope_query(
    *,
    groups: int,
    group_width: int,
    rank: int,
    hidden: int,
    max_tokens: int,
    dynamic_tokens: bool = False,
) -> WoProjectionQuery:
    hpg = group_width // 512
    return WoProjectionQuery(
        dtype="bfloat16",
        max_tokens=max_tokens,
        dynamic_tokens=dynamic_tokens,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
        operation="inv_rope",
        heads_per_group=hpg,
        nope_dim=448,
        rope_dim=64,
        positions_dtype="int64",
        cos_sin_dtype="float32",
    )


@pytest.mark.parametrize(
    "groups,group_width,rank,hidden,max_tokens,expected_backend",
    [
        # DSV4.1 TP4 (groups=2, wo_b_k=2048): a16 through M=23, mxfp8 from M=24.
        (2, 4096, 1024, 5120, 1, "a16_tc_gemv"),
        (2, 4096, 1024, 5120, 8, "a16_tc_gemv"),
        (2, 4096, 1024, 5120, 16, "a16_tc_gemv"),
        (2, 4096, 1024, 5120, 20, "a16_tc_gemv"),
        (2, 4096, 1024, 5120, 23, "a16_tc_gemv"),
        (2, 4096, 1024, 5120, 24, "mxfp8"),
        (2, 4096, 1024, 5120, 25, "mxfp8"),
        (2, 4096, 1024, 5120, 28, "mxfp8"),
        (2, 4096, 1024, 5120, 32, "mxfp8"),
        (2, 4096, 1024, 5120, 48, "mxfp8"),
        # DSV4.1 TP8 (groups=1, wo_b_k=1024): a16 through M=24, mxfp8 from M=25.
        (1, 4096, 1024, 5120, 16, "a16_tc_gemv"),
        (1, 4096, 1024, 5120, 24, "a16_tc_gemv"),
        (1, 4096, 1024, 5120, 25, "mxfp8"),
        (1, 4096, 1024, 5120, 28, "mxfp8"),
        (1, 4096, 1024, 5120, 32, "mxfp8"),
        # DSV4.1 TP2 (groups=4, wo_b_k=4096): a16 through M=15, mxfp8 from M=16.
        (4, 4096, 1024, 5120, 12, "a16_tc_gemv"),
        (4, 4096, 1024, 5120, 15, "a16_tc_gemv"),
        (4, 4096, 1024, 5120, 16, "mxfp8"),
        (4, 4096, 1024, 5120, 24, "mxfp8"),
        (4, 4096, 1024, 5120, 32, "mxfp8"),
        # DSV4.1 TP1 (groups=8, wo_b_k=8192): a16 through M=15, mxfp8 from M=16.
        (8, 4096, 1024, 5120, 12, "a16_tc_gemv"),
        (8, 4096, 1024, 5120, 16, "mxfp8"),
        (8, 4096, 1024, 5120, 32, "mxfp8"),
        # Narrow sibling (groups=2, rank=512, wo_b_k=1024): a16 through M=24, mxfp8 from M=25.
        (2, 2048, 512, 4096, 20, "a16_tc_gemv"),
        (2, 2048, 512, 4096, 24, "a16_tc_gemv"),
        (2, 2048, 512, 4096, 25, "mxfp8"),
        (2, 2048, 512, 4096, 32, "mxfp8"),
    ],
)
def test_sm120_wo_mxfp8_crossover_and_space_membership(
    groups, group_width, rank, hidden, max_tokens, expected_backend
):
    q = _inv_rope_query(
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
        max_tokens=max_tokens,
    )
    for dev in (SM120_5090, SM120_PRO6000):
        cfg = TUNING.default_config(q, dev)
        assert cfg.backend == expected_backend
        TUNING.validate_config(q, cfg, dev)
        previous = {cfg}
        for effort in ("off", "default", "audit"):
            active = replace(q, autotune_effort=effort)
            space = TUNING.parameter_space(active, dev)
            assignment = TUNING.config_payload(cfg)
            space.validate(assignment)
            assert assignment in tuple(space.configurations())
            selected = {c for _, c in TUNING.choices(active, dev)}
            assert previous <= selected
            previous = selected


def test_wo_mxfp8_crossover_non_sm120_invariance():
    """SM121 (GB10), SM90, SM100, SM103, and None must remain strictly invariant."""
    shapes = (
        (1, 4096, 1024, 5120),
        (2, 4096, 1024, 5120),
        (4, 4096, 1024, 5120),
        (8, 4096, 1024, 5120),
        (2, 2048, 512, 4096),
    )
    for groups, gw, rank, hidden in shapes:
        for m in (1, 4, 8, 12, 16, 20, 24, 25, 28, 32, 48, 64):
            q = _inv_rope_query(
                groups=groups,
                group_width=gw,
                rank=rank,
                hidden=hidden,
                max_tokens=m,
            )
            # SM121 keeps a16_tc_gemv across all M <= 32 and mxfp8 for M > 32.
            cfg_121 = TUNING.default_config(q, SM121_GB10)
            if m <= 32:
                expected_warps = 8 if m <= 8 else 4
                expected_tn = 32 if m >= 25 else 16
                assert cfg_121 == WoProjectionConfig(
                    backend="a16_tc_gemv",
                    decode_tile_n=expected_tn,
                    wo_a_split_k=1,
                    wo_a_warps=expected_warps,
                    wo_b_warps=expected_warps,
                )
                sm121_choices = [c for _, c in TUNING.choices(q, SM121_GB10)]
                default_backends = {c.backend for c in sm121_choices}
                assert default_backends == {"a16_tc_gemv"}
                sm121_splits = {c.wo_a_split_k for c in sm121_choices}
                if groups * ((rank + 15) // 16) <= 192 and (gw // 64) % 4 == 0:
                    assert sm121_splits == {1, 2, 4}
                else:
                    assert sm121_splits == {1}
            else:
                assert cfg_121 == WoProjectionConfig(backend="mxfp8")
            TUNING.validate_config(q, cfg_121, SM121_GB10)

            # Non-SM12x devices and None always select mxfp8 with decode_tile_n rules.
            expected_non12x = WoProjectionConfig(
                backend="mxfp8",
                decode_tile_n=(
                    (64 if m == 1 else 128)
                    if (groups, gw, rank, hidden) == (2, 4096, 1024, 5120) and m <= 8
                    else 0
                ),
            )
            for other in (SM90_H100, SM100_B200, SM103_B300, None):
                assert TUNING.default_config(q, other) == expected_non12x


def test_sm120_explicit_a16_override_still_valid_above_crossover():
    q = _inv_rope_query(
        groups=2, group_width=4096, rank=1024, hidden=5120, max_tokens=32
    )
    override = WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=32,
        wo_a_split_k=1,
        wo_a_warps=4,
        wo_b_warps=4,
    )
    TUNING.validate_config(q, override, SM120_5090)


@pytest.mark.parametrize("max_tokens", [24, 28, 32])
@torch.no_grad()
def test_sm120_wo_mxfp8_crossover_cuda_and_cudagraph_parity(max_tokens):
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    dev_id = detect_device(device).identity

    groups, gw, rank, hidden = 2, 4096, 1024, 5120
    hpg, nope, rope = 8, 448, 64
    torch.manual_seed(7000 + max_tokens)

    source = (
        torch.randn(
            max_tokens, groups * hpg, nope + rope, device=device, dtype=torch.bfloat16
        )
        * 0.25
    ).contiguous()
    positions = torch.arange(max_tokens, device=device, dtype=torch.int64) % 64
    angles = torch.randn(64, rope // 2, device=device, dtype=torch.float32)
    cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1).contiguous()
    weights = quantize_wo_projection_weights_mxfp8_torch(
        torch.randn(groups, rank, gw, device=device, dtype=torch.bfloat16) / gw**0.5,
        torch.randn(hidden, groups * rank, device=device, dtype=torch.bfloat16)
        / (groups * rank) ** 0.5,
    )

    caps = wo.Caps(
        device=device,
        max_tokens=max_tokens,
        groups=groups,
        group_width=gw,
        rank=rank,
        hidden=hidden,
    )
    invocation = dict(
        operation="inv_rope",
        heads_per_group=hpg,
        nope_dim=nope,
        rope_dim=rope,
        positions_dtype="int64",
        cos_sin_dtype="float32",
    )
    decl_default = wo.plan(caps, invocation=invocation)
    cfg_default = TUNING.default_config(decl_default.query, dev_id)
    if dev_id.compute_capability == (12, 0):
        assert cfg_default.backend == "mxfp8"

    a16_cfg = WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=32 if max_tokens >= 25 else 16,
        wo_a_split_k=1,
        wo_a_warps=4,
        wo_b_warps=4,
    )
    decl_a16 = wo.plan(caps, invocation=invocation, override=a16_cfg)
    decl_mxfp8 = wo.plan(
        caps, invocation=invocation, override=WoProjectionConfig(backend="mxfp8")
    )

    def _prep(state):
        sc = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in state._scratch_state.scratch_specs()
        )
        b = state.bind_inv_rope(
            scratch=sc,
            o=source,
            positions=positions,
            cos_sin_cache=cos_sin,
            weights=weights,
            heads_per_group=hpg,
            nope_dim=nope,
            rope_dim=rope,
        )
        return PreparedCall(run=lambda: state.run_inv_rope(b))

    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        session.prepare(
            (
                decl_default.request(name="wo_default", prepare_call=_prep),
                decl_a16.request(name="wo_a16", prepare_call=_prep),
                decl_mxfp8.request(name="wo_mxfp8", prepare_call=_prep),
            )
        )
        # Poison caller scratch with 0xFF (uint8) / NaN (float) before execution.
        sc_def = tuple(
            torch.full(sp.shape, 255, dtype=torch.uint8, device=device).view(sp.dtype)
            if sp.dtype.itemsize == 1
            else torch.full(sp.shape, float("nan"), dtype=sp.dtype, device=device)
            for sp in decl_default.scratch_specs()
        )
        sc_a16 = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in decl_a16.scratch_specs()
        )
        sc_mxfp8 = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in decl_mxfp8.scratch_specs()
        )
        bind_def = decl_default.prepared.state.bind_inv_rope(
            scratch=sc_def,
            o=source,
            positions=positions,
            cos_sin_cache=cos_sin,
            weights=weights,
            heads_per_group=hpg,
            nope_dim=nope,
            rope_dim=rope,
        )
        bind_a16 = decl_a16.prepared.state.bind_inv_rope(
            scratch=sc_a16,
            o=source,
            positions=positions,
            cos_sin_cache=cos_sin,
            weights=weights,
            heads_per_group=hpg,
            nope_dim=nope,
            rope_dim=rope,
        )
        bind_mxfp8 = decl_mxfp8.prepared.state.bind_inv_rope(
            scratch=sc_mxfp8,
            o=source,
            positions=positions,
            cos_sin_cache=cos_sin,
            weights=weights,
            heads_per_group=hpg,
            nope_dim=nope,
            rope_dim=rope,
        )

        out_def = decl_default.prepared.state.run_inv_rope(bind_def).clone()
        out_a16 = decl_a16.prepared.state.run_inv_rope(bind_a16).clone()
        out_mxfp8 = decl_mxfp8.prepared.state.run_inv_rope(bind_mxfp8).clone()
        torch.cuda.synchronize(device)

        assert torch.isfinite(out_def).all() and torch.count_nonzero(out_def)
        if dev_id.compute_capability == (12, 0):
            assert torch.equal(out_def.view(torch.uint16), out_mxfp8.view(torch.uint16))
        rel_err = float(
            torch.linalg.vector_norm(out_def.float() - out_a16.float())
            / torch.linalg.vector_norm(out_a16.float()).clamp_min(1e-12)
        )
        cos_sim = float(
            torch.nn.functional.cosine_similarity(
                out_def.float().reshape(1, -1), out_a16.float().reshape(1, -1)
            )
        )
        assert rel_err < 0.05 and cos_sim > 0.998

        # CUDA graph capture & bit-exact replay against eager default output.
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_graph = decl_default.prepared.state.run_inv_rope(bind_def)
        out_graph.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize(device)
        assert torch.equal(out_graph.view(torch.uint16), out_def.view(torch.uint16))
        g.reset()
