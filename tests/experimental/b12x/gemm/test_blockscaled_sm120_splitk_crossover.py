"""SM120 MXFP8 A16 split-K / crossover heuristics, non-SM120 invariance, and CUDA parity."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x.gemm import blockscaled
from b12x.gemm.blockscaled import _a16, _preparation
from b12x.gemm.blockscaled._tuning import (
    TUNING,
    BlockscaledConfig,
    BlockscaledQuery,
    _sm120_mxfp8_prefer_quantized,
    _tc_gemv_default_config,
)
from b12x.preparation import (
    DeviceIdentity,
    PreparedCall,
    PreparationSession,
    detect_device,
)
from b12x.testing.reference.helpers import require_b12x

SM120_5090 = DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA GeForce RTX 5090")
SM120_PRO6000 = DeviceIdentity("nvidia", (12, 0), 188, "NVIDIA RTX PRO 6000 Blackwell")
SM121_GB10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
SM90_H100 = DeviceIdentity("nvidia", (9, 0), 132, "NVIDIA H100")
SM100_B200 = DeviceIdentity("nvidia", (10, 0), 160, "NVIDIA B200")
SM103_B300 = DeviceIdentity("nvidia", (10, 3), 160, "NVIDIA B300")


def _query(
    m: int,
    n: int,
    k: int,
    *,
    padded_k: int | None = None,
    activation_mode: str = "auto",
    workspace_nbytes: int | None = None,
    source_contiguous: bool = True,
) -> BlockscaledQuery:
    pk = ((k + 127) // 128) * 128 if padded_k is None else padded_k
    return BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=m,
        in_features=k,
        padded_in_features=pk,
        out_features=n,
        activation_mode=activation_mode,
        workspace_nbytes=workspace_nbytes,
        source_contiguous=source_contiguous,
    )


@pytest.mark.parametrize(
    "m,n,k,expected_mode,expected_tile_n,expected_split_k",
    [
        # DeepSeek-V4.1 qkv_a [1792, 5120]: n16 sk1 for M<=16, n32 sk8 for M=17..24, n32 sk4 for M=28..32, quantized at M>=48.
        (1, 1792, 5120, "a16", 16, 1),
        (8, 1792, 5120, "a16", 16, 1),
        (12, 1792, 5120, "a16", 16, 1),
        (16, 1792, 5120, "a16", 16, 1),
        (17, 1792, 5120, "a16", 32, 8),
        (20, 1792, 5120, "a16", 32, 8),
        (24, 1792, 5120, "a16", 32, 8),
        (28, 1792, 5120, "a16", 32, 4),
        (32, 1792, 5120, "a16", 32, 4),
        (48, 1792, 5120, "quantized", None, None),
        # DeepSeek-V4.1 shared_gate_up [1152, 5120]: stays n16 sk1 for M<=16 and single-wave n32 sk4 for M=17..32.
        (8, 1152, 5120, "a16", 16, 1),
        (12, 1152, 5120, "a16", 16, 1),
        (16, 1152, 5120, "a16", 16, 1),
        (20, 1152, 5120, "a16", 32, 4),
        (32, 1152, 5120, "a16", 32, 4),
        # DeepSeek-V4.1 dspark_main [1280, 15360] (active_k >= 12288): n16 sk1 for M<=11, n32 sk8 for M=12..32.
        (4, 1280, 15360, "a16", 16, 1),
        (8, 1280, 15360, "a16", 16, 1),
        (11, 1280, 15360, "a16", 16, 1),
        (12, 1280, 15360, "a16", 32, 8),
        (16, 1280, 15360, "a16", 32, 8),
        (24, 1280, 15360, "a16", 32, 8),
        (32, 1280, 15360, "a16", 32, 8),
        # Single-wave [1280, 8192] (active_k < 12288, 40 * 4 = 160 <= sm_count): stays on base #188 defaults.
        (8, 1280, 8192, "a16", 16, 1),
        (12, 1280, 8192, "a16", 16, 1),
        (16, 1280, 8192, "a16", 16, 1),
        (20, 1280, 8192, "a16", 32, 4),
        (32, 1280, 8192, "a16", 32, 4),
        # Sibling [1536, 5120]: stays n16 sk1 through M=16, n32 sk8 for M=17..24, n32 sk4 for M=28..32.
        (12, 1536, 5120, "a16", 16, 1),
        (16, 1536, 5120, "a16", 16, 1),
        (17, 1536, 5120, "a16", 32, 8),
        (24, 1536, 5120, "a16", 32, 8),
        (28, 1536, 5120, "a16", 32, 4),
        (32, 1536, 5120, "a16", 32, 4),
        # Sibling [2112, 5120]: stays n16 sk1 for M<=16 and n32 sk4 for M=17..32.
        (12, 2112, 5120, "a16", 16, 1),
        (16, 2112, 5120, "a16", 16, 1),
        (20, 2112, 5120, "a16", 32, 4),
        (32, 2112, 5120, "a16", 32, 4),
        # DeepSeek-V4.1 q_b [8192, 1280]: keeps 8-warp A16 TC-GEMV through M=16, switches to quantized at M=17..28.
        (1, 8192, 1280, "a16", 16, 1),
        (12, 8192, 1280, "a16", 16, 1),
        (16, 8192, 1280, "a16", 16, 1),
        (17, 8192, 1280, "quantized", None, None),
        (20, 8192, 1280, "quantized", None, None),
        (24, 8192, 1280, "quantized", None, None),
        (28, 8192, 1280, "quantized", None, None),
        (32, 8192, 1280, "quantized", None, None),
        # DeepSeek-V4.1 engram_proj [25600, 1536]: keeps 8-warp A16 TC-GEMV through M=16, quantized from M=17.
        (1, 25600, 1536, "a16", 16, 1),
        (12, 25600, 1536, "a16", 16, 1),
        (16, 25600, 1536, "a16", 16, 1),
        (17, 25600, 1536, "quantized", None, None),
        (20, 25600, 1536, "quantized", None, None),
        (24, 25600, 1536, "quantized", None, None),
        (28, 25600, 1536, "quantized", None, None),
        # Large vocab [32320, 5120]: keeps 8-warp A16 TC-GEMV through M=16, quantized from M=17.
        (1, 32320, 5120, "a16", 16, 1),
        (8, 32320, 5120, "a16", 16, 1),
        (12, 32320, 5120, "a16", 16, 1),
        (16, 32320, 5120, "a16", 16, 1),
        (17, 32320, 5120, "quantized", None, None),
        (20, 32320, 5120, "quantized", None, None),
        (28, 32320, 5120, "quantized", None, None),
        # Mid-N siblings stay tc_gemv through M=28 (avoiding warm-L2 regressions at M=20..24).
        (20, 4096, 1280, "a16", 16, 1),
        (24, 4096, 1280, "a16", 16, 1),
        (20, 4096, 4096, "a16", 16, 1),
        (24, 4096, 4096, "a16", 16, 1),
        (20, 5120, 5120, "a16", 16, 1),
        (24, 5120, 5120, "a16", 16, 1),
        (20, 5120, 576, "a16", 16, 1),
        (24, 5120, 576, "a16", 16, 1),
    ],
)
def test_sm120_mxfp8_splitk_and_crossover_defaults(
    m, n, k, expected_mode, expected_tile_n, expected_split_k
):
    q = _query(m, n, k)
    for dev in (SM120_5090, SM120_PRO6000):
        cfg = TUNING.default_config(q, dev)
        assert cfg.mode == expected_mode
        if expected_mode == "a16":
            assert cfg.a16_backend == "tc_gemv"
            assert cfg.tile_n == expected_tile_n
            assert cfg.split_k == expected_split_k
        TUNING.validate_config(q, cfg, dev)
        space = TUNING.parameter_space(q, dev)
        assignment = TUNING.config_payload(cfg)
        space.validate(assignment)
        assert assignment in tuple(space.configurations())


def test_sm120_respects_workspace_and_explicit_a16_mode():
    # Zero caller-provided workspace budget falls back safely to split_k=1 or tc_gemv.
    q_dspark_zero = replace(
        _query(12, 1280, 15360, workspace_nbytes=0),
        output_mode="provided",
        workspace_form="provided",
    )
    cfg_dspark = TUNING.default_config(q_dspark_zero, SM120_5090)
    assert (
        cfg_dspark.mode == "a16" and cfg_dspark.tile_n == 16 and cfg_dspark.split_k == 1
    )
    TUNING.validate_config(q_dspark_zero, cfg_dspark, SM120_5090)

    q_qkv_zero = replace(
        _query(20, 1792, 5120, workspace_nbytes=0),
        output_mode="provided",
        workspace_form="provided",
    )
    cfg_qkv = TUNING.default_config(q_qkv_zero, SM120_5090)
    assert cfg_qkv.mode == "a16" and cfg_qkv.tile_n == 32 and cfg_qkv.split_k == 1
    TUNING.validate_config(q_qkv_zero, cfg_qkv, SM120_5090)

    q_qb_zero = replace(
        _query(24, 8192, 1280, workspace_nbytes=0),
        output_mode="provided",
        workspace_form="provided",
    )
    cfg_qb = TUNING.default_config(q_qb_zero, SM120_5090)
    assert cfg_qb.mode == "a16" and cfg_qb.a16_backend == "tc_gemv"
    TUNING.validate_config(q_qb_zero, cfg_qb, SM120_5090)

    # Explicit activation_mode="a16" is never overridden to quantized.
    for m, n, k in (
        (17, 8192, 1280),
        (24, 8192, 1280),
        (20, 25600, 1536),
        (20, 32320, 5120),
    ):
        q_a16 = _query(m, n, k, activation_mode="a16")
        cfg_a16 = TUNING.default_config(q_a16, SM120_5090)
        assert cfg_a16.mode == "a16" and cfg_a16.a16_backend == "tc_gemv"
        TUNING.validate_config(q_a16, cfg_a16, SM120_5090)

    # Non-contiguous source stays on a16 tc_gemv.
    q_strided = _query(24, 8192, 1280, source_contiguous=False)
    cfg_strided = TUNING.default_config(q_strided, SM120_5090)
    assert cfg_strided.mode == "a16" and cfg_strided.a16_backend == "tc_gemv"
    TUNING.validate_config(q_strided, cfg_strided, SM120_5090)


def test_mxfp8_splitk_and_crossover_non_sm120_invariance():
    """SM121 (GB10), SM90, SM100, SM103, and None must remain strictly invariant."""
    shapes = (
        (1792, 5120),
        (1152, 5120),
        (8192, 1280),
        (5120, 576),
        (1280, 15360),
        (4096, 1280),
        (2112, 5120),
        (1536, 5120),
        (4096, 4096),
        (5120, 5120),
        (25600, 1536),
        (32320, 5120),
    )
    for n, k in shapes:
        for m in (1, 2, 4, 8, 12, 16, 17, 20, 24, 28, 32, 48, 64, 128):
            q = _query(m, n, k)
            # SM121 GB10: tc_gemv for M<=28 (tile_n=32, split_k=4 when M>=17, K>=2048,
            # 512<=N<=2560; never promoted to SM120 split_k=8 or early quantized crossover).
            cfg_121 = TUNING.default_config(q, SM121_GB10)
            if m <= 28:
                expect_n32 = m >= 17 and k >= 2048 and 512 <= n <= 2560
                assert cfg_121.mode == "a16"
                assert cfg_121.a16_backend == "tc_gemv"
                assert cfg_121.tile_n == (32 if expect_n32 else 16)
                assert cfg_121.split_k == (4 if expect_n32 else 1)
                assert cfg_121 == _tc_gemv_default_config(q, SM121_GB10)
            else:
                assert cfg_121 == BlockscaledConfig(mode="quantized")
            TUNING.validate_config(q, cfg_121, SM121_GB10)

            # Non-SM12x and None always select quantized in auto mode.
            for other in (SM90_H100, SM100_B200, SM103_B300, None):
                assert TUNING.default_config(q, other) == BlockscaledConfig(
                    mode="quantized"
                )

    # Both SM120 and SM121 preserve #188's tc_n32_ok threshold at M >= 12 (no tile_n=32 at M=8).
    q_m8 = _query(8, 1280, 15360)
    for dev in (SM120_5090, SM121_GB10):
        cands_m8 = [cfg for _, cfg in TUNING.choices(q_m8, dev)]
        assert all(
            not (
                cfg.mode == "a16" and cfg.a16_backend == "tc_gemv" and cfg.tile_n == 32
            )
            for cfg in cands_m8
        )

    # At M=12 on deep-K [1280, 15360], SM120 selects n32 sk8 while SM121 stays n16 sk1.
    q_m12 = _query(12, 1280, 15360)
    cfg_120_m12 = TUNING.default_config(q_m12, SM120_5090)
    cfg_121_m12 = TUNING.default_config(q_m12, SM121_GB10)
    assert (cfg_120_m12.mode, cfg_120_m12.tile_n, cfg_120_m12.split_k) == ("a16", 32, 8)
    assert (cfg_121_m12.mode, cfg_121_m12.tile_n, cfg_121_m12.split_k) == ("a16", 16, 1)


def test_sm120_quantized_crossover_preserves_compact_tma_a16_search_space():
    """SM120 quantized crossover must not leak dead TMA A16 candidates into default choices."""
    crossover_cases = (
        (17, 8192, 1280, 3),
        (20, 8192, 1280, 3),
        (24, 25600, 1536, 3),
        (28, 32320, 5120, 3),
    )
    for m, n, k, max_tma_a16 in crossover_cases:
        q = _query(m, n, k)
        for dev in (SM120_5090, SM120_PRO6000):
            default_cfg = TUNING.default_config(q, dev)
            assert default_cfg == BlockscaledConfig(mode="quantized")
            off_choices = {
                payload
                for payload, _ in TUNING.choices(replace(q, autotune_effort="off"), dev)
            }
            default_choices = tuple(
                TUNING.choices(replace(q, autotune_effort="default"), dev)
            )
            default_payloads = {payload for payload, _ in default_choices}
            assert TUNING.config_payload(default_cfg) in off_choices
            assert off_choices <= default_payloads
            tma_a16 = [
                cfg
                for _, cfg in default_choices
                if cfg.mode == "a16" and cfg.a16_backend == "auto"
            ]
            assert len(tma_a16) <= max_tma_a16
            assert any(cfg.mode == "quantized" for _, cfg in default_choices)
            assert any(
                cfg.mode == "a16" and cfg.a16_backend == "tc_gemv"
                for _, cfg in default_choices
            )

    # M <= 16 wide projections stay on A16 TC-GEMV with compact TMA A16 choices.
    for m, n, k, max_tma_a16 in ((1, 32320, 5120, 0), (16, 25600, 1536, 3)):
        q = _query(m, n, k)
        for dev in (SM120_5090, SM120_PRO6000):
            default_cfg = TUNING.default_config(q, dev)
            assert default_cfg.mode == "a16" and default_cfg.a16_backend == "tc_gemv"
            default_choices = tuple(
                TUNING.choices(replace(q, autotune_effort="default"), dev)
            )
            tma_a16 = [
                cfg
                for _, cfg in default_choices
                if cfg.mode == "a16" and cfg.a16_backend == "auto"
            ]
            assert len(tma_a16) <= max_tma_a16
            if max_tma_a16 == 0:
                assert len(tma_a16) == 0


def test_sm120_sm_count_differentiates_5090_vs_pro6000_and_n32_sk8_bounds():
    """[1408, 5120] (n32_blocks * 4 = 176) diverges across 170-SM 5090 and 188-SM PRO 6000."""
    # M=16: both 5090 and PRO 6000 stay on 8-warp n16 sk1 (avoiding warm-L2 regressions).
    q16 = _query(16, 1408, 5120)
    for dev in (SM120_5090, SM120_PRO6000):
        cfg_16 = TUNING.default_config(q16, dev)
        assert (cfg_16.mode, cfg_16.tile_n, cfg_16.split_k) == ("a16", 16, 1)

    # M=17, 20, 24: 176 > 170 (5090 promotes to n32 sk8) vs 176 <= 188 (PRO 6000 stays n32 sk4).
    for m in (17, 20, 24):
        qm = _query(m, 1408, 5120)
        cfg_5090 = TUNING.default_config(qm, SM120_5090)
        cfg_pro = TUNING.default_config(qm, SM120_PRO6000)
        assert (cfg_5090.mode, cfg_5090.tile_n, cfg_5090.split_k) == ("a16", 32, 8)
        assert (cfg_pro.mode, cfg_pro.tile_n, cfg_pro.split_k) == ("a16", 32, 4)

    # Upper N ceiling for split_k=8 is N=1792 (56 * 8 = 448); N=1800 stays off split_k=8.
    cfg_1792_m20 = TUNING.default_config(_query(20, 1792, 5120), SM120_5090)
    cfg_1800_m20 = TUNING.default_config(_query(20, 1800, 5120), SM120_5090)
    cfg_1792_m12 = TUNING.default_config(_query(12, 1792, 15360), SM120_5090)
    cfg_1800_m12 = TUNING.default_config(_query(12, 1800, 15360), SM120_5090)
    assert (cfg_1792_m20.tile_n, cfg_1792_m20.split_k) == (32, 8)
    assert (cfg_1800_m20.tile_n, cfg_1800_m20.split_k) == (32, 4)
    assert (cfg_1792_m12.tile_n, cfg_1792_m12.split_k) == (32, 8)
    assert (cfg_1800_m12.tile_n, cfg_1800_m12.split_k) == (16, 1)

    # Verify tile_n=32, split_k=8, mma_warps=8 defaults on deep-K chunks_per_split % 8 == 0 shapes.
    for m, n, k in ((12, 1280, 12288), (16, 1280, 12288)):
        cfg = TUNING.default_config(_query(m, n, k), SM120_5090)
        assert (cfg.mode, cfg.a16_backend, cfg.tile_n, cfg.split_k, cfg.mma_warps) == (
            "a16",
            "tc_gemv",
            32,
            8,
            8,
        )


def test_sm120_tight_workspace_alignment_and_non_mxfp8_invariance():
    """Verify needed-1 workspace fallback, alignment/K%128 guards, and non-MXFP8 invariance."""
    # Tight workspace boundary (needed - 1 vs exact needed) for split_k=8 (both M=12 deep-K and M=20).
    for m, n, k in ((12, 1280, 15360), (20, 1792, 5120)):
        q_sk8_base = replace(
            _query(m, n, k),
            output_mode="provided",
            workspace_form="provided",
        )
        cfg_sk8 = TUNING.default_config(q_sk8_base, SM120_5090)
        assert (cfg_sk8.tile_n, cfg_sk8.split_k) == (32, 8)
        needed_sk8 = _preparation._workspace_bytes(q_sk8_base, cfg_sk8, SM120_5090)
        assert needed_sk8 > 0
        q_sk8_short = replace(q_sk8_base, workspace_nbytes=needed_sk8 - 1)
        cfg_sk8_short = TUNING.default_config(q_sk8_short, SM120_5090)
        assert cfg_sk8_short.mode == "a16" and cfg_sk8_short.split_k < 8
        TUNING.validate_config(q_sk8_short, cfg_sk8_short, SM120_5090)
        q_sk8_exact = replace(q_sk8_base, workspace_nbytes=needed_sk8)
        cfg_sk8_exact = TUNING.default_config(q_sk8_exact, SM120_5090)
        assert (cfg_sk8_exact.tile_n, cfg_sk8_exact.split_k) == (32, 8)
        TUNING.validate_config(q_sk8_exact, cfg_sk8_exact, SM120_5090)

    # Tight workspace boundary (needed - 1 vs exact needed) for quantized crossover.
    q_q_base = replace(
        _query(24, 8192, 1280),
        output_mode="provided",
        workspace_form="provided",
    )
    needed_q = _preparation._workspace_bytes(
        q_q_base, BlockscaledConfig(mode="quantized"), SM120_5090
    )
    assert needed_q > 0
    q_q_short = replace(q_q_base, workspace_nbytes=needed_q - 1)
    cfg_q_short = TUNING.default_config(q_q_short, SM120_5090)
    assert cfg_q_short.mode == "a16" and cfg_q_short.a16_backend == "tc_gemv"
    TUNING.validate_config(q_q_short, cfg_q_short, SM120_5090)
    q_q_exact = replace(q_q_base, workspace_nbytes=needed_q)
    cfg_q_exact = TUNING.default_config(q_q_exact, SM120_5090)
    assert cfg_q_exact == BlockscaledConfig(mode="quantized")
    TUNING.validate_config(q_q_exact, cfg_q_exact, SM120_5090)

    # Unaligned source (source_aligned=False) is rejected by the SM120 crossover helper
    # and preserves the base fallback (tc_gemv also requires source_aligned=True).
    for m, n, k in ((24, 8192, 1280), (20, 32320, 5120)):
        q_unaligned = replace(_query(m, n, k), source_aligned=False)
        assert not _sm120_mxfp8_prefer_quantized(q_unaligned, SM120_5090)
        cfg_unaligned = TUNING.default_config(q_unaligned, SM120_5090)
        assert cfg_unaligned == BlockscaledConfig(mode="quantized")
        TUNING.validate_config(q_unaligned, cfg_unaligned, SM120_5090)

    # padded_in_features % 128 != 0 is rejected by the crossover helper and stays on a16 tc_gemv.
    q_k64 = _query(24, 8192, 1216, padded_k=1216)
    assert q_k64.padded_in_features % 128 != 0
    assert not _sm120_mxfp8_prefer_quantized(q_k64, SM120_5090)
    cfg_k64 = TUNING.default_config(q_k64, SM120_5090)
    assert cfg_k64.mode == "a16" and cfg_k64.a16_backend == "tc_gemv"
    TUNING.validate_config(q_k64, cfg_k64, SM120_5090)

    # Non-MXFP8 recipes (nvfp4 / mxfp4) on SM120 never trigger MXFP8 split_k=8 or crossover.
    for m, n, k in (
        (20, 1792, 5120),
        (12, 1280, 15360),
        (24, 8192, 1280),
        (20, 25600, 1536),
        (20, 32320, 5120),
    ):
        for dev in (SM120_5090, SM120_PRO6000):
            q_nvfp4 = BlockscaledQuery(
                recipe="nvfp4",
                num_tokens=m,
                in_features=k,
                padded_in_features=k,
                out_features=n,
                activation_mode="auto",
            )
            cfg_nvfp4 = TUNING.default_config(q_nvfp4, dev)
            assert cfg_nvfp4.mode == "a16" and cfg_nvfp4.a16_backend == "tc_gemv"
            assert cfg_nvfp4.split_k != 8
            TUNING.validate_config(q_nvfp4, cfg_nvfp4, dev)

            q_mxfp4 = BlockscaledQuery(
                recipe="mxfp4",
                num_tokens=m,
                in_features=k,
                padded_in_features=k,
                out_features=n,
                activation_mode="auto",
            )
            cfg_mxfp4 = TUNING.default_config(q_mxfp4, dev)
            assert cfg_mxfp4 == BlockscaledConfig(mode="quantized")
            TUNING.validate_config(q_mxfp4, cfg_mxfp4, dev)


def _make_mxfp8_weight(n: int, k: int, device: torch.device):
    values = (torch.randn(n, k, device=device) * 2).to(torch.float8_e4m3fn)
    exponent = torch.randint(120, 133, (n, k // 32), device=device, dtype=torch.uint8)
    weight = blockscaled.pack_weight(values, exponent)
    decoded = values.float() * torch.exp2(exponent.float() - 127).repeat_interleave(
        32, 1
    )
    return weight, decoded.to(torch.bfloat16).float()


def _assert_close(
    actual: torch.Tensor, expected: torch.Tensor, *, quantized: bool
) -> None:
    err = torch.linalg.vector_norm(actual.float() - expected.float())
    denom = torch.linalg.vector_norm(expected.float()).clamp_min(1e-12)
    rel_err = float(err / denom)
    if quantized:
        # Dynamic E4M3 activation quantization (3-bit mantissa) has ~2.5-3.0% L2 quantization floor.
        cos_sim = float(
            torch.nn.functional.cosine_similarity(
                actual.float().reshape(1, -1), expected.float().reshape(1, -1)
            )
        )
        assert rel_err < 0.035 and cos_sim > 0.999
        return
    assert rel_err < 0.008
    torch.testing.assert_close(
        actual.float(),
        expected.float(),
        atol=float(expected.abs().max()) * 0.015 + 1e-5,
        rtol=0.015,
    )


@pytest.mark.parametrize(
    "m,n,k,expected_mode,expected_tile_n,expected_split_k",
    [
        (16, 1792, 5120, "a16", 16, 1),
        (17, 1792, 5120, "a16", 32, 8),
        (24, 1792, 5120, "a16", 32, 8),
        (24, 1792, 4096, "a16", 32, 8),
        (12, 1280, 12288, "a16", 32, 8),
        (16, 1280, 12288, "a16", 32, 8),
        (12, 1280, 15360, "a16", 32, 8),
        (16, 1280, 15360, "a16", 32, 8),
        (20, 1536, 5120, "a16", 32, 8),
        (16, 8192, 1280, "a16", 16, 1),
        (17, 8192, 1280, "quantized", None, None),
        (24, 8192, 1280, "quantized", None, None),
        (28, 8192, 1280, "quantized", None, None),
        (16, 25600, 1536, "a16", 16, 1),
        (20, 25600, 1536, "quantized", None, None),
        (1, 32320, 5120, "a16", 16, 1),
        (20, 32320, 5120, "quantized", None, None),
    ],
)
@torch.no_grad()
def test_sm120_mxfp8_splitk_and_crossover_cuda_and_cudagraph_parity(
    m, n, k, expected_mode, expected_tile_n, expected_split_k
):
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    dev_id = detect_device(device).identity

    torch.manual_seed(8000 + m * 31 + n)
    source = (
        torch.randn(m, k, device=device, dtype=torch.bfloat16) * 0.125
    ).contiguous()
    weight, decoded = _make_mxfp8_weight(n, k, device)
    out = torch.full((m, n), float("nan"), device=device, dtype=torch.bfloat16)

    q_probe = replace(
        blockscaled.query_from_call(source, weight, activation_mode="auto", out=out),
        workspace_form="provided",
    )
    cfg = TUNING.default_config(q_probe, dev_id)
    if dev_id.compute_capability == (12, 0):
        assert cfg.mode == expected_mode
        if expected_mode == "a16":
            assert cfg.a16_backend == "tc_gemv"
            assert cfg.tile_n == expected_tile_n
            assert cfg.split_k == expected_split_k
            if (m, n, k) in ((12, 1280, 12288), (16, 1280, 12288)):
                assert cfg.mma_warps == 8

    ws_bytes = max(_preparation._workspace_bytes(q_probe, cfg, dev_id), 256)
    workspace = torch.full((ws_bytes,), 255, device=device, dtype=torch.uint8)
    query = blockscaled.query_from_call(
        source, weight, activation_mode="auto", out=out, workspace=workspace
    )
    declaration = blockscaled.plan(query)
    values, scales, global_scale, _ = _a16._weight_parts(weight)

    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        session.prepare(
            (
                declaration.request(
                    name=f"bs_{m}_{n}_{k}",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(
                            source,
                            values,
                            scales,
                            global_scale,
                            activation_scale=None,
                            out=out,
                            workspace=workspace,
                        )
                    ),
                ),
            )
        )
        actual = blockscaled.mm(
            source, weight, out=out, workspace=workspace, plan=declaration
        )
        torch.cuda.synchronize(device)
        assert actual.data_ptr() == out.data_ptr()
        assert torch.isfinite(actual).all() and torch.count_nonzero(actual)
        expected = source.float() @ decoded.T
        _assert_close(actual, expected, quantized=(cfg.mode == "quantized"))
        ref_eager = actual.clone()

        # CUDA graph capture and bit-exact replay with poisoned scratch/output.
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            blockscaled.mm(
                source, weight, out=out, workspace=workspace, plan=declaration
            )
        out.fill_(float("nan"))
        workspace.fill_(255)
        g.replay()
        torch.cuda.synchronize(device)
        assert torch.equal(out.view(torch.uint16), ref_eager.view(torch.uint16))
        g.reset()


def test_blockscaled_tuning_reexports_backend_config():
    from b12x.gemm.blockscaled._tuning import BackendConfig as BlockscaledBackendConfig
    from b12x.gemm.tensor_fp8_linear._tuning import (
        BackendConfig as TensorFp8BackendConfig,
    )
    from b12x.preparation import BackendConfig

    assert BlockscaledBackendConfig is BackendConfig
    assert TensorFp8BackendConfig is BackendConfig
