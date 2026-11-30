"""Host-only WO projection search policy and lowering contracts."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from b12x.gemm import wo_projection as wo
from b12x.gemm.wo_projection._preparation import _compile_query_payload
from b12x.gemm.wo_projection._tuning import (
    TUNING,
    WoProjectionConfig,
    WoProjectionQuery,
)
from b12x.preparation import DeviceIdentity, FrozenMapping


DEVICE = DeviceIdentity("nvidia", (12, 0), 188, "Synthetic SM120")


def query(**changes):
    return replace(
        WoProjectionQuery(
            dtype="bfloat16",
            max_tokens=1,
            groups=2,
            group_width=4096,
            rank=1024,
            hidden=5120,
            autotune_effort="default",
        ),
        **changes,
    )


def choices(q):
    return {config for _, config in TUNING.choices(q, DEVICE)}


@pytest.mark.parametrize("groups", [1, 2, 4, 8])
@pytest.mark.parametrize("tokens", [1, 2, 8, 9])
@pytest.mark.parametrize("dynamic", [False, True])
def test_nested_efforts_and_natural_heuristic_membership(groups, tokens, dynamic):
    q = query(groups=groups, max_tokens=tokens, dynamic_tokens=dynamic)
    default = TUNING.default_config(q, DEVICE)
    previous = {default}
    for effort in ("off", "default", "audit"):
        active = replace(q, autotune_effort=effort)
        space = TUNING.parameter_space(active, DEVICE)
        assignment = TUNING.config_payload(default)
        space.validate(assignment)
        assert assignment in tuple(space.configurations())
        selected = choices(active)
        assert previous <= selected
        if effort == "off":
            assert selected == {default}
        previous = selected


@pytest.mark.parametrize("groups", [1, 2, 4, 8])
@pytest.mark.parametrize("tokens", [1, 8])
def test_default_search_races_tp_decode_tiles_and_lowering(groups, tokens):
    q = query(groups=groups, max_tokens=tokens)
    assert {config.decode_tile_n for config in choices(q)} == {0, 64, 128}
    assert choices(q) == choices(replace(q, autotune_effort="audit"))
    caps = wo.Caps(
        device="cuda:0",
        max_tokens=tokens,
        groups=groups,
        group_width=4096,
        rank=1024,
        hidden=5120,
    )
    declaration = wo.plan(caps)
    device = SimpleNamespace(identity=DEVICE, ordinal=0)
    for tile in (64, 128):
        config = WoProjectionConfig(decode_tile_n=tile)
        TUNING.validate_config(q, config, DEVICE)
        pinned = TUNING.configure(
            replace(q, autotune_effort="off"), device=DEVICE, override=config
        )
        assert pinned.pinned == pinned.default == config
        jobs = declaration._compile_jobs(config, device)
        fused = next(
            job.args[0]
            for job in jobs
            if job.factory.endswith(":_compile_dense_fused_quant_lowering")
        )
        assert fused["mma_tiler_mn"] == (16, tile)
        assert (fused["m"], fused["n"], fused["k"]) == (tokens, 5120, groups * 1024)


@pytest.mark.parametrize("tile", [64, 128])
def test_packed_weights_preserve_layout_and_selected_tile(tile):
    caps = wo.Caps(
        device="cuda:0",
        max_tokens=1,
        groups=4,
        group_width=4096,
        rank=1024,
        hidden=4096,
    )
    declaration = wo.plan(
        caps,
        invocation={
            "sfb_k_replicated": True,
            "wo_a_tiled": True,
            "wo_b_tiled": True,
        },
    )
    config = WoProjectionConfig(decode_tile_n=tile)
    TUNING.validate_config(declaration.query, config, DEVICE)
    jobs = declaration._compile_jobs(
        config, SimpleNamespace(identity=DEVICE, ordinal=0)
    )
    fused = next(
        job.args[0]
        for job in jobs
        if job.factory.endswith(":_compile_dense_fused_quant_lowering")
    )
    assert fused["b_tile_major"] and fused["sfb_k_replicated"]
    assert fused["mma_tiler_mn"] == (16, tile)


@pytest.mark.parametrize(
    "changes",
    [
        {"max_tokens": 9},
        {"dynamic_tokens": True},
        {"dtype": "float16"},
        {"groups": 1, "rank": 96},
        {"groups": 8, "rank": 48},
    ],
)
def test_audit_preserves_fused_quantization_legality(changes):
    q = query(autotune_effort="audit", **changes)
    assert choices(q) == {WoProjectionConfig()}
    with pytest.raises(ValueError, match="static BF16"):
        TUNING.validate_config(q, WoProjectionConfig(decode_tile_n=64), DEVICE)


@pytest.mark.parametrize(
    "changes",
    [
        {"wo_a_tiled": True},
        {"wo_b_tiled": True},
    ],
)
def test_audit_preserves_packed_weight_geometry(changes):
    with pytest.raises(ValueError, match="tiled WO"):
        TUNING.validate_query(query(autotune_effort="audit", **changes), DEVICE)


@pytest.mark.parametrize("tile", [64, 128])
def test_captured_tile_override_preserves_heuristic_and_conflict_checks(tile):
    q = query(codegen=FrozenMapping({"wo_b_fused_tile": f"16x{tile}"}))
    for effort in ("off", "default", "audit"):
        active = replace(q, autotune_effort=effort)
        default = TUNING.default_config(active, DEVICE)
        assert default in choices(active)
        TUNING.parameter_space(active, DEVICE).validate(TUNING.config_payload(default))
    assert {config.decode_tile_n for config in choices(q)} == {0, tile}
    with pytest.raises(ValueError, match="conflicts"):
        TUNING.validate_config(q, WoProjectionConfig(decode_tile_n=192 - tile), DEVICE)


def test_effort_selection_identity_excludes_compilation_payload(monkeypatch):
    caps = wo.Caps(
        device="cuda:0",
        max_tokens=1,
        groups=2,
        group_width=4096,
        rank=1024,
        hidden=5120,
    )
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "default")
    low_plan = wo.plan(caps)
    low = low_plan.query
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "audit")
    maximum_plan = wo.plan(caps)
    maximum = maximum_plan.query
    assert low.autotune_effort == "default"
    assert maximum.autotune_effort == "audit"
    assert TUNING.encode_query(low) != TUNING.encode_query(maximum)
    assert _compile_query_payload(low) == _compile_query_payload(maximum)
    assert "autotune_effort" not in _compile_query_payload(low)
    device = SimpleNamespace(identity=DEVICE, ordinal=0)
    config = WoProjectionConfig(decode_tile_n=64)
    assert low_plan._compile_jobs(config, device) == maximum_plan._compile_jobs(
        config, device
    )


def test_unset_effort_defaults_and_invalid_effort_is_rejected(monkeypatch):
    monkeypatch.delenv("B12X_AUTOTUNE_EFFORT", raising=False)
    q = WoProjectionQuery(
        dtype="bfloat16",
        max_tokens=1,
        groups=4,
        group_width=4096,
        rank=1024,
        hidden=5120,
    )
    assert q.autotune_effort == "default"
    assert {config.decode_tile_n for config in choices(q)} == {0, 64, 128}
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "invalid")
    with pytest.raises(ValueError, match="B12X_AUTOTUNE_EFFORT"):
        wo.plan(
            wo.Caps(
                device="cpu",
                max_tokens=1,
                groups=4,
                group_width=4096,
                rank=1024,
                hidden=5120,
            )
        )


@pytest.mark.parametrize("method", ["run", "run_inv_rope"])
def test_a16_split_k_flags_zeroed_on_current_stream_when_stream_none(
    monkeypatch, method
):
    import torch

    from b12x.gemm.wo_projection._preparation import _PreparedWO

    def fail_external_stream(*_args, **_kwargs):
        raise AssertionError("ExternalStream must not be constructed when stream=None")

    monkeypatch.setattr(torch.cuda, "ExternalStream", fail_external_stream)

    calls = []
    flags = torch.full((4,), 0xFFFFFFFF, dtype=torch.uint32)
    binding = SimpleNamespace(
        source_tgd=torch.empty((2, 1, 16), dtype=torch.bfloat16),
        o=torch.empty((2, 1, 16), dtype=torch.bfloat16),
        positions=torch.zeros((2,), dtype=torch.int64),
        cos_sin_cache=torch.zeros((4, 16), dtype=torch.float32),
        weights=SimpleNamespace(
            wo_a=SimpleNamespace(values=object(), scale_mma=object()),
            wo_b=SimpleNamespace(values=object(), scale_mma=object()),
        ),
        tmp=torch.empty((2, 16), dtype=torch.bfloat16),
        x_q=object(),
        tmp_q=flags,
        output=torch.empty((2, 16, 1), dtype=torch.bfloat16),
        return_3d=False,
    )
    state = _PreparedWO(
        None,
        None,
        None,
        None,
        None,
        None,
        a16_wo_a=lambda *args: calls.append(("a", flags.clone(), args[-1])),
        a16_wo_b=lambda *args: calls.append(("b", args[-1])),
        a16_split_k=2,
    )
    getattr(state, method)(binding)
    assert calls[0][0] == "a" and calls[0][2] is None
    assert torch.equal(calls[0][1], torch.zeros_like(flags))
    assert calls[1] == ("b", None)


@pytest.mark.parametrize(
    "groups,group_width,rank,hidden,max_tokens,expected_backend,expected_woa,expected_wob",
    [
        # M <= 8 unchanged (8, 8)
        (2, 4096, 1024, 5120, 1, "a16_tc_gemv", 8, 8),
        (2, 4096, 1024, 5120, 8, "a16_tc_gemv", 8, 8),
        # DSV4.1 TP4 (K_b=2048): decoupled (8, 4) across M=9..23, mxfp8 from M=24
        (2, 4096, 1024, 5120, 9, "a16_tc_gemv", 8, 4),
        (2, 4096, 1024, 5120, 16, "a16_tc_gemv", 8, 4),
        (2, 4096, 1024, 5120, 23, "a16_tc_gemv", 8, 4),
        (2, 4096, 1024, 5120, 24, "mxfp8", 4, 4),
        (2, 4096, 1024, 5120, 32, "mxfp8", 4, 4),
        # DSV4.1 TP8 (K_b=1024): decoupled (8, 4) across M=9..24
        (1, 4096, 1024, 5120, 10, "a16_tc_gemv", 8, 4),
        (1, 4096, 1024, 5120, 24, "a16_tc_gemv", 8, 4),
        # DSV4.1 TP2 (K_b=4096, wob_ctas=320 <= 2*SM): both (8, 8) across M=9..15, mxfp8 from M=16
        (4, 4096, 1024, 5120, 12, "a16_tc_gemv", 8, 8),
        (4, 4096, 1024, 5120, 15, "a16_tc_gemv", 8, 8),
        (4, 4096, 1024, 5120, 24, "mxfp8", 4, 4),
        # TP2 wide hidden (h=6144, wob_ctas=384 > 2*170): wo_a=8, wo_b=4 for M=9..15, mxfp8 from M=16
        (4, 4096, 1024, 6144, 15, "a16_tc_gemv", 8, 4),
        (4, 4096, 1024, 6144, 16, "mxfp8", 4, 4),
        # DSV4.1 TP1 (woa_ctas=512 > 2*170, K_b=8192): stays (4, 4) for M=9..15, mxfp8 from M=16
        (8, 4096, 1024, 5120, 15, "a16_tc_gemv", 4, 4),
        (8, 4096, 1024, 5120, 16, "mxfp8", 4, 4),
        # Narrow gw=2048 (64 CTAs <= 0.6*SM): wo_a=8 for M<=16, reverts to 4 at M=20
        (2, 2048, 512, 4096, 16, "a16_tc_gemv", 8, 4),
        (2, 2048, 512, 4096, 20, "a16_tc_gemv", 4, 4),
        # Wider gw=2048 (128 CTAs > 0.6*SM): stays (4, 4)
        (4, 2048, 512, 5120, 12, "a16_tc_gemv", 4, 4),
        # Non-8-divisible chunk count (gw=1280 -> 20 chunks): stays (4, 4)
        (2, 1280, 512, 4096, 12, "a16_tc_gemv", 4, 4),
    ],
)
def test_sm120_a16_wo_default_decoupled_warps_and_sm121_invariance(
    groups,
    group_width,
    rank,
    hidden,
    max_tokens,
    expected_backend,
    expected_woa,
    expected_wob,
):
    from b12x.preparation import DeviceIdentity

    sm120 = DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA GeForce RTX 5090")
    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    hpg = group_width // 512 if group_width % 512 == 0 else group_width // 256
    nope = (group_width // hpg) - 64
    q = WoProjectionQuery(
        dtype="bfloat16",
        max_tokens=max_tokens,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
        operation="inv_rope",
        heads_per_group=hpg,
        nope_dim=nope,
        rope_dim=64,
        cos_sin_dtype="float32",
    )
    cfg_120 = TUNING.default_config(q, sm120)
    assert cfg_120.backend == expected_backend
    assert cfg_120.wo_a_split_k == 1
    assert cfg_120.wo_a_warps == expected_woa
    assert cfg_120.wo_b_warps == expected_wob
    if expected_backend == "a16_tc_gemv":
        assert cfg_120.decode_tile_n == 16
    else:
        assert cfg_120 == WoProjectionConfig(backend="mxfp8")
    TUNING.validate_config(q, cfg_120, sm120)
    TUNING.parameter_space(q, sm120).validate(TUNING.config_payload(cfg_120))

    # SM121 (GB10) must remain 100% invariant (8, 8 for M<=8; 4, 4 for M>8)
    cfg_121 = TUNING.default_config(q, sm121)
    expected_121 = 8 if max_tokens <= 8 else 4
    assert cfg_121.backend == "a16_tc_gemv"
    assert cfg_121.decode_tile_n == (32 if max_tokens >= 25 else 16)
    assert cfg_121.wo_a_split_k == 1
    assert cfg_121.wo_a_warps == expected_121
    assert cfg_121.wo_b_warps == expected_121
    TUNING.validate_config(q, cfg_121, sm121)
