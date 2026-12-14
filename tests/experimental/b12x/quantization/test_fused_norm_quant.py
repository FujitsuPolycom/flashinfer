# SPDX-License-Identifier: Apache-2.0
"""GPU parity, poison-buffer, guard, spill, and CUDA-graph tests for b12x fused 2D norm+MXFP8 kernels."""

from __future__ import annotations

import pytest
import torch

from b12x._lib.runtime_control import (
    KernelResolutionFrozenError,
    kernel_resolution_guard,
)
from b12x.norm import torch_rmsnorm as b12x_torch_rmsnorm
from b12x.preparation import PreparationSession, PreparedCall
from b12x.quantization import fused_norm_quant, mxfp8
from b12x.testing import mhc as mhc_testing

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="requires SM100+ CUDA GPU for MXFP8",
)


def _norm_plan(hidden: int, device: torch.device):
    plan = b12x_torch_rmsnorm.plan(
        b12x_torch_rmsnorm.RMSNormQuery(hidden_size=hidden), device=device
    )
    with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
        sd = torch.zeros((1, hidden), device=device, dtype=torch.bfloat16)
        wd = torch.ones((hidden,), device=device, dtype=torch.bfloat16)
        od = torch.empty_like(sd)
        sess.prepare(
            (
                plan.request(
                    name=f"test_norm_{hidden}",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: b12x_torch_rmsnorm._run_state(st, sd, wd, od, 1e-6)
                    ),
                ),
            )
        )
    return plan


def _poisoned_mxfp8_outputs(
    rows: int, hidden: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    val_sh, sr_sh, sm_sh = mxfp8.dense_rows_storage_shapes(rows, hidden)
    values = torch.full(val_sh, 0x5A, dtype=torch.uint8, device=device).view(
        torch.float8_e4m3fn
    )
    scale_rows = torch.full(sr_sh, 0x5A, dtype=torch.uint8, device=device)
    scale_mma = torch.full(sm_sh, 0x5A, dtype=torch.uint8, device=device)
    return values, scale_rows, scale_mma


def _assert_matches_cute_mxfp8(
    bf16_tensor: torch.Tensor,
    v_f: torch.Tensor,
    sr_f: torch.Tensor,
    sm_f: torch.Tensor,
    *,
    min_amax: float,
    expected_m: int | None = None,
) -> None:
    rows, hidden = int(bf16_tensor.shape[0]), int(bf16_tensor.shape[1])
    v_r, sr_r, sm_r = _poisoned_mxfp8_outputs(rows, hidden, bf16_tensor.device)
    mxfp8.quantize_mxfp8_rows_cute(
        bf16_tensor, v_r, sr_r, sm_r, min_amax=min_amax, expected_m=expected_m
    )
    assert torch.equal(v_f.view(torch.uint8), v_r.view(torch.uint8))
    assert torch.equal(sr_f, sr_r)
    assert torch.equal(sm_f, sm_r)


def _asymmetric_comb(rows: int, device: torch.device) -> torch.Tensor:
    """Build strongly non-symmetric Sinkhorn-like [M, 4, 4] mixing matrices."""
    base = torch.tensor(
        [
            [0.65, 0.25, 0.08, 0.02],
            [0.05, 0.60, 0.30, 0.05],
            [0.10, 0.05, 0.55, 0.30],
            [0.20, 0.10, 0.07, 0.63],
        ],
        device=device,
        dtype=torch.float32,
    )
    noise = torch.randn(rows, 4, 4, device=device, dtype=torch.float32) * 0.25
    comb = torch.softmax(torch.log(base)[None, :, :] + noise, dim=-1).contiguous()
    assert (comb - comb.transpose(-1, -2)).abs().max().item() > 0.2
    return comb


def test_validation_and_runtime_guards():
    device = torch.device("cuda:0")
    x = torch.randn(4, 5120, device=device, dtype=torch.bfloat16)
    res = torch.randn_like(x)
    x_res = torch.randn(4, 4, 5120, device=device, dtype=torch.bfloat16)
    post = torch.rand(4, 4, device=device, dtype=torch.float32)
    comb = _asymmetric_comb(4, device)
    pre = torch.rand(4, 4, device=device, dtype=torch.float32)
    w = torch.ones(5120, device=device, dtype=torch.bfloat16)

    # Unsupported hidden widths (alignment, pow2 decomposition, spill-free upper bound)
    with pytest.raises(ValueError, match="multiple of 128"):
        fused_norm_quant.fused_rmsnorm_mxfp8(
            x[:, :64].contiguous(), w[:64].contiguous()
        )
    with pytest.raises(ValueError, match="sum of one or two powers of two"):
        fused_norm_quant.fused_rmsnorm_mxfp8(
            x[:, :3584].contiguous(), w[:3584].contiguous()
        )
    with pytest.raises(ValueError, match="128, 5120"):
        fused_norm_quant.fused_rmsnorm_mxfp8(
            torch.empty(2, 6144, device=device, dtype=torch.bfloat16),
            torch.ones(6144, device=device, dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="128, 5120"):
        fused_norm_quant.fused_rmsnorm_mxfp8(
            torch.empty(2, 8192, device=device, dtype=torch.bfloat16),
            torch.ones(8192, device=device, dtype=torch.bfloat16),
        )

    # Zero rows rejected across all 3 ops
    x0 = torch.empty(0, 2048, device=device, dtype=torch.bfloat16)
    w0 = torch.ones(2048, device=device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="row count"):
        fused_norm_quant.fused_rmsnorm_mxfp8(x0, w0)
    with pytest.raises(ValueError, match="row count"):
        fused_norm_quant.fused_resadd_rmsnorm_mxfp8(x0, x0, w0)
    with pytest.raises(ValueError, match="row count"):
        fused_norm_quant.fused_mhc_post_pre_norm_mxfp8(
            x0,
            torch.empty(0, 4, 2048, device=device, dtype=torch.bfloat16),
            torch.empty(0, 4, device=device),
            torch.empty(0, 4, 4, device=device),
            torch.empty(0, 4, device=device),
            w0,
        )

    # CPU / mismatched device, non-contiguous inputs & coefficients, unsupported dtypes
    with pytest.raises(ValueError, match="CUDA"):
        fused_norm_quant.fused_rmsnorm_mxfp8(x.cpu(), w.cpu())
    with pytest.raises(ValueError, match="weight"):
        fused_norm_quant.fused_rmsnorm_mxfp8(x, w.cpu())
    with pytest.raises(ValueError, match="weight"):
        fused_norm_quant.fused_rmsnorm_mxfp8(x, w.to(torch.int32))
    with pytest.raises(ValueError, match="residual"):
        fused_norm_quant.fused_resadd_rmsnorm_mxfp8(x, x[:2], w)
    with pytest.raises(ValueError, match="x_res"):
        fused_norm_quant.fused_mhc_post_pre_norm_mxfp8(
            x,
            torch.zeros(4, 2, 5120, device=device, dtype=torch.bfloat16),
            post,
            comb,
            pre,
            w,
        )
    # Non-contiguous mHC coefficients must raise (zero silent .contiguous() copies)
    with pytest.raises(ValueError, match="post_coeff"):
        fused_norm_quant.fused_mhc_post_pre_norm_mxfp8(x, x_res, post.t(), comb, pre, w)
    with pytest.raises(ValueError, match="comb"):
        fused_norm_quant.fused_mhc_post_pre_norm_mxfp8(
            x, x_res, post, comb.transpose(1, 2), pre, w
        )
    with pytest.raises(ValueError, match="pre_coeff"):
        fused_norm_quant.fused_mhc_post_pre_norm_mxfp8(x, x_res, post, comb, pre.t(), w)
    with pytest.raises(ValueError, match="post_coeff"):
        fused_norm_quant.fused_mhc_post_pre_norm_mxfp8(
            x, x_res, post.to(torch.int32), comb, pre, w
        )

    # Invalid eps / min_amax
    for bad in (-1e-6, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="eps"):
            fused_norm_quant.fused_rmsnorm_mxfp8(x, w, eps=bad)
        with pytest.raises(ValueError, match="min_amax"):
            fused_norm_quant.fused_rmsnorm_mxfp8(x, w, min_amax=bad)

    # Bad output shapes / dtypes / contiguity
    v_ok, sr_ok, sm_ok = _poisoned_mxfp8_outputs(4, 5120, device)
    with pytest.raises(ValueError, match="values_out"):
        fused_norm_quant.fused_rmsnorm_mxfp8(x, w, values_out=v_ok[:2])
    with pytest.raises(ValueError, match="scale_rows_out"):
        fused_norm_quant.fused_rmsnorm_mxfp8(x, w, scale_rows_out=sr_ok.to(torch.int32))
    with pytest.raises(ValueError, match="scale_mma_out"):
        fused_norm_quant.fused_rmsnorm_mxfp8(x, w, scale_mma_out=sm_ok.cpu())
    with pytest.raises(ValueError, match="bf16_out"):
        fused_norm_quant.fused_rmsnorm_mxfp8(x, w, bf16_out=x.to(torch.float32))
    with pytest.raises(ValueError, match="residual_out"):
        fused_norm_quant.fused_resadd_rmsnorm_mxfp8(x, res, w, residual_out=res[::2])

    # Aliasing guards: distinct outputs, weight overlap, partial cross-row overlap
    with pytest.raises(ValueError, match="overlap"):
        fused_norm_quant.fused_resadd_rmsnorm_mxfp8(
            x, res, w, residual_out=res, bf16_out=res
        )
    with pytest.raises(ValueError, match="alias or partially overlap"):
        buf = torch.randn(6, 5120, device=device, dtype=torch.bfloat16)
        fused_norm_quant.fused_rmsnorm_mxfp8(buf[:4], w, bf16_out=buf[2:6])
    with pytest.raises(ValueError, match="alias or partially overlap"):
        w_view = x[0]
        fused_norm_quant.fused_rmsnorm_mxfp8(x, w_view, bf16_out=x)
    with pytest.raises(ValueError, match="alias or partially overlap"):
        vals_alias = (
            x.view(torch.uint8)
            .reshape(-1)[: 4 * 5120]
            .view(4, 5120)
            .view(torch.float8_e4m3fn)
        )
        fused_norm_quant.fused_rmsnorm_mxfp8(x, w, values_out=vals_alias)
    with pytest.raises(ValueError, match="overlap"):
        sr_alias = sm_ok.reshape(-1)[: 4 * (5120 // 32)].view(1, 4, 5120 // 32)
        fused_norm_quant.fused_rmsnorm_mxfp8(
            x, w, scale_rows_out=sr_alias, scale_mma_out=sm_ok
        )

    # Frozen kernel resolution & graph-capture cold-compile rejection
    xs = torch.randn(2, 128, device=device, dtype=torch.bfloat16)
    ws = torch.ones(128, device=device, dtype=torch.bfloat16)
    with kernel_resolution_guard("test_freeze"):
        with pytest.raises(KernelResolutionFrozenError):
            fused_norm_quant.fused_rmsnorm_mxfp8(xs, ws, eps=1.2345e-5)

    g = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="prewarmed before CUDA graph capture"):
        with torch.cuda.graph(g):
            fused_norm_quant.fused_rmsnorm_mxfp8(xs, ws, eps=2.3456e-5)


@pytest.mark.parametrize("hidden", [2048, 3072, 4096, 5120])
@pytest.mark.parametrize("rows", [1, 3, 7, 16, 64, 512])
def test_fused_rmsnorm_mxfp8_parity_and_poison(rows: int, hidden: int):
    torch.manual_seed(100 + rows + hidden)
    device = torch.device("cuda:0")
    x = (
        torch.randn(rows, hidden, device=device, dtype=torch.bfloat16) * 1.5
    ).contiguous()
    if rows >= 3:
        x[1].zero_()
    x_orig = x.clone()
    w = (
        torch.randn(hidden, device=device, dtype=torch.bfloat16) * 0.5 + 1.0
    ).contiguous()

    v_f, sr_f, sm_f = _poisoned_mxfp8_outputs(rows, hidden, device)
    bf_f = torch.empty_like(x)
    fused_norm_quant.fused_rmsnorm_mxfp8(
        x,
        w,
        1e-6,
        min_amax=1e-4,
        values_out=v_f,
        scale_rows_out=sr_f,
        scale_mma_out=sm_f,
        bf16_out=bf_f,
    )
    bf_ref = torch.empty_like(x)
    b12x_torch_rmsnorm.run(x, w, out=bf_ref, eps=1e-6, plan=_norm_plan(hidden, device))
    assert (bf_f.float() - bf_ref.float()).abs().max().item() <= 0.03125
    _assert_matches_cute_mxfp8(bf_f, v_f, sr_f, sm_f, min_amax=1e-4)

    # bf16_out=None must match bit-for-bit and leave input untouched
    v_n, sr_n, sm_n = _poisoned_mxfp8_outputs(rows, hidden, device)
    fused_norm_quant.fused_rmsnorm_mxfp8(
        x,
        w,
        1e-6,
        min_amax=1e-4,
        values_out=v_n,
        scale_rows_out=sr_n,
        scale_mma_out=sm_n,
        bf16_out=None,
    )
    assert torch.equal(x, x_orig)
    assert torch.equal(v_n.view(torch.uint8), v_f.view(torch.uint8))
    assert torch.equal(sr_n, sr_f)
    assert torch.equal(sm_n, sm_f)


@pytest.mark.parametrize("hidden", [2048, 3072, 4096, 5120])
@pytest.mark.parametrize("rows", [1, 3, 7, 16, 64, 512])
def test_fused_resadd_rmsnorm_mxfp8_parity_and_poison(rows: int, hidden: int):
    torch.manual_seed(200 + rows + hidden)
    device = torch.device("cuda:0")
    x = (
        torch.randn(rows, hidden, device=device, dtype=torch.bfloat16) * 1.2
    ).contiguous()
    res = (
        torch.randn(rows, hidden, device=device, dtype=torch.bfloat16) * 0.8
    ).contiguous()
    if rows >= 3:
        x[1].copy_(-res[1])
    x_orig = x.clone()
    w = (
        torch.randn(hidden, device=device, dtype=torch.bfloat16) * 0.5 + 1.0
    ).contiguous()

    v_f, sr_f, sm_f = _poisoned_mxfp8_outputs(rows, hidden, device)
    r_f = torch.empty_like(x)
    bf_f = torch.empty_like(x)
    fused_norm_quant.fused_resadd_rmsnorm_mxfp8(
        x,
        res,
        w,
        1e-6,
        min_amax=1e-4,
        residual_out=r_f,
        values_out=v_f,
        scale_rows_out=sr_f,
        scale_mma_out=sm_f,
        bf16_out=bf_f,
    )
    r_ref = (x + res).to(torch.bfloat16)
    assert torch.equal(r_f, r_ref)
    bf_ref = torch.empty_like(x)
    b12x_torch_rmsnorm.run(
        r_ref, w, out=bf_ref, eps=1e-6, plan=_norm_plan(hidden, device)
    )
    assert (bf_f.float() - bf_ref.float()).abs().max().item() <= 0.03125
    _assert_matches_cute_mxfp8(bf_f, v_f, sr_f, sm_f, min_amax=1e-4)

    # bf16_out=None parity + input non-mutation
    v_n, sr_n, sm_n = _poisoned_mxfp8_outputs(rows, hidden, device)
    r_n = torch.empty_like(x)
    fused_norm_quant.fused_resadd_rmsnorm_mxfp8(
        x,
        res,
        w,
        1e-6,
        min_amax=1e-4,
        residual_out=r_n,
        values_out=v_n,
        scale_rows_out=sr_n,
        scale_mma_out=sm_n,
        bf16_out=None,
    )
    assert torch.equal(x, x_orig)
    assert torch.equal(r_n, r_f)
    assert torch.equal(v_n.view(torch.uint8), v_f.view(torch.uint8))
    assert torch.equal(sr_n, sr_f)
    assert torch.equal(sm_n, sm_f)


@pytest.mark.parametrize("hidden", [2048, 3072, 4096, 5120])
@pytest.mark.parametrize("rows", [1, 3, 7, 16, 64, 512])
def test_fused_mhc_post_pre_norm_mxfp8_parity_and_poison(rows: int, hidden: int):
    torch.manual_seed(300 + rows + hidden)
    device = torch.device("cuda:0")
    y = (
        torch.randn(rows, hidden, device=device, dtype=torch.bfloat16) * 0.7
    ).contiguous()
    x_res = (
        torch.randn(rows, 4, hidden, device=device, dtype=torch.bfloat16) * 0.7
    ).contiguous()
    if rows >= 3:
        y[1].zero_()
        x_res[1].zero_()
    y_orig = y.clone()
    post = (torch.rand(rows, 4, device=device, dtype=torch.float32) * 0.5).contiguous()
    comb = _asymmetric_comb(rows, device)
    pre = (torch.rand(rows, 4, device=device, dtype=torch.float32) * 0.5).contiguous()
    w = (
        torch.randn(hidden, device=device, dtype=torch.bfloat16) * 0.5 + 1.0
    ).contiguous()

    v_f, sr_f, sm_f = _poisoned_mxfp8_outputs(rows, hidden, device)
    r_f = torch.empty_like(x_res)
    bf_f = torch.empty_like(y)
    fused_norm_quant.fused_mhc_post_pre_norm_mxfp8(
        y,
        x_res,
        post,
        comb,
        pre,
        w,
        1e-6,
        min_amax=1e-4,
        residual_out=r_f,
        values_out=v_f,
        scale_rows_out=sr_f,
        scale_mma_out=sm_f,
        bf16_out=bf_f,
    )

    nr_ref = mhc_testing.post_reference(y, x_res, post, comb)
    assert (r_f.float() - nr_ref.float()).abs().max().item() <= 0.03125
    h_ref = (pre.unsqueeze(-1) * nr_ref.float()).sum(dim=1).to(torch.bfloat16)
    bf_ref = torch.empty_like(y)
    b12x_torch_rmsnorm.run(
        h_ref, w, out=bf_ref, eps=1e-6, plan=_norm_plan(hidden, device)
    )
    assert (bf_f.float() - bf_ref.float()).abs().max().item() <= 0.03125
    _assert_matches_cute_mxfp8(bf_f, v_f, sr_f, sm_f, min_amax=1e-4)

    # bf16_out=None parity + input non-mutation
    v_n, sr_n, sm_n = _poisoned_mxfp8_outputs(rows, hidden, device)
    r_n = torch.empty_like(x_res)
    fused_norm_quant.fused_mhc_post_pre_norm_mxfp8(
        y,
        x_res,
        post,
        comb,
        pre,
        w,
        1e-6,
        min_amax=1e-4,
        residual_out=r_n,
        values_out=v_n,
        scale_rows_out=sr_n,
        scale_mma_out=sm_n,
        bf16_out=None,
    )
    assert torch.equal(y, y_orig)
    assert torch.equal(r_n, r_f)
    assert torch.equal(v_n.view(torch.uint8), v_f.view(torch.uint8))
    assert torch.equal(sr_n, sr_f)
    assert torch.equal(sm_n, sm_f)


@pytest.mark.parametrize("rows", [4, 16])
def test_min_amax_zero_with_zero_and_subnormal_rows(rows: int):
    torch.manual_seed(400 + rows)
    device = torch.device("cuda:0")
    hidden = 2048
    x = torch.randn(rows, hidden, device=device, dtype=torch.bfloat16)
    res = torch.randn(rows, hidden, device=device, dtype=torch.bfloat16)
    x_res = torch.randn(rows, 4, hidden, device=device, dtype=torch.bfloat16)
    # Row 1: exact zero; Row 2: subnormal/near-underflow BF16 so amax / 448 is FP32 subnormal
    x[1].zero_()
    x[2].fill_(1e-38)
    w = torch.ones(hidden, device=device, dtype=torch.bfloat16)

    # 1. RMSNorm with min_amax=0.0
    v1, sr1, sm1 = _poisoned_mxfp8_outputs(rows, hidden, device)
    bf1 = torch.empty_like(x)
    fused_norm_quant.fused_rmsnorm_mxfp8(
        x,
        w,
        1e-6,
        min_amax=0.0,
        values_out=v1,
        scale_rows_out=sr1,
        scale_mma_out=sm1,
        bf16_out=bf1,
    )
    assert torch.all(sr1[0, 1] == 127)
    assert torch.all(v1[1].view(torch.uint8) == 0)
    # mxfp8_rows uses scale_byte=127 for zero blocks on the M > 8 specialization (expected_m=16)
    _assert_matches_cute_mxfp8(bf1, v1, sr1, sm1, min_amax=0.0, expected_m=16)

    # 2. ResAdd + RMSNorm with min_amax=0.0
    res[1].copy_(-x[1])
    x_r = x.clone()
    x_r[1].copy_(-res[1])
    x_r[2].fill_(1e-38)
    res[2].zero_()
    v2, sr2, sm2 = _poisoned_mxfp8_outputs(rows, hidden, device)
    r2 = torch.empty_like(x_r)
    bf2 = torch.empty_like(x_r)
    fused_norm_quant.fused_resadd_rmsnorm_mxfp8(
        x_r,
        res,
        w,
        1e-6,
        min_amax=0.0,
        residual_out=r2,
        values_out=v2,
        scale_rows_out=sr2,
        scale_mma_out=sm2,
        bf16_out=bf2,
    )
    assert torch.all(sr2[0, 1] == 127)
    _assert_matches_cute_mxfp8(bf2, v2, sr2, sm2, min_amax=0.0, expected_m=16)

    # 3. mHC + RMSNorm with min_amax=0.0
    y = x.clone()
    y[1].zero_()
    x_res[1].zero_()
    y[2].fill_(1e-38)
    x_res[2].zero_()
    post = torch.full((rows, 4), 0.25, device=device, dtype=torch.float32)
    comb = _asymmetric_comb(rows, device)
    pre = torch.full((rows, 4), 0.25, device=device, dtype=torch.float32)
    v3, sr3, sm3 = _poisoned_mxfp8_outputs(rows, hidden, device)
    r3 = torch.empty_like(x_res)
    bf3 = torch.empty_like(y)
    fused_norm_quant.fused_mhc_post_pre_norm_mxfp8(
        y,
        x_res,
        post,
        comb,
        pre,
        w,
        1e-6,
        min_amax=0.0,
        residual_out=r3,
        values_out=v3,
        scale_rows_out=sr3,
        scale_mma_out=sm3,
        bf16_out=bf3,
    )
    assert torch.all(sr3[0, 1] == 127)
    _assert_matches_cute_mxfp8(bf3, v3, sr3, sm3, min_amax=0.0, expected_m=16)


def test_default_allocations_inplace_and_bf16_coeffs():
    torch.manual_seed(500)
    device = torch.device("cuda:0")
    rows, hidden = 7, 3072
    x = torch.randn(rows, hidden, device=device, dtype=torch.bfloat16)
    res = torch.randn(rows, hidden, device=device, dtype=torch.bfloat16)
    x_res = torch.randn(rows, 4, hidden, device=device, dtype=torch.bfloat16)
    post = torch.rand(rows, 4, device=device, dtype=torch.bfloat16) * 0.5
    comb = _asymmetric_comb(rows, device).to(torch.bfloat16)
    pre = torch.rand(rows, 4, device=device, dtype=torch.bfloat16) * 0.5
    w_f32 = torch.randn(hidden, device=device, dtype=torch.float32) * 0.5 + 1.0

    val_sh, sr_sh, sm_sh = mxfp8.dense_rows_storage_shapes(rows, hidden)

    # Default *_out=None allocations across all 3 ops (including scale_mma_out=None)
    v1_d, sr1_d, sm1_d = fused_norm_quant.fused_rmsnorm_mxfp8(x, w_f32)
    assert (v1_d.shape, sr1_d.shape, sm1_d.shape) == (val_sh, sr_sh, sm_sh)
    r2_d, v2_d, sr2_d, sm2_d = fused_norm_quant.fused_resadd_rmsnorm_mxfp8(
        x, res, w_f32
    )
    assert (r2_d.shape, v2_d.shape, sr2_d.shape, sm2_d.shape) == (
        x.shape,
        val_sh,
        sr_sh,
        sm_sh,
    )
    r3_d, v3_d, sr3_d, sm3_d = fused_norm_quant.fused_mhc_post_pre_norm_mxfp8(
        x, x_res, post, comb, pre, w_f32
    )
    assert (r3_d.shape, v3_d.shape, sr3_d.shape, sm3_d.shape) == (
        x_res.shape,
        val_sh,
        sr_sh,
        sm_sh,
    )

    # Verify BF16 coefficients match post_reference
    nr_ref = mhc_testing.post_reference(x, x_res, post.float(), comb.float())
    assert (r3_d.float() - nr_ref.float()).abs().max().item() <= 0.03125

    # Exact in-place outputs match out-of-place results bit-for-bit
    x_ip = x.clone()
    v1_ip, sr1_ip, _ = fused_norm_quant.fused_rmsnorm_mxfp8(x_ip, w_f32, bf16_out=x_ip)
    assert torch.equal(v1_ip.view(torch.uint8), v1_d.view(torch.uint8))
    assert torch.equal(sr1_ip, sr1_d)

    res_ip = res.clone()
    x_ip2 = x.clone()
    r2_ip, v2_ip, sr2_ip, _ = fused_norm_quant.fused_resadd_rmsnorm_mxfp8(
        x_ip2, res_ip, w_f32, residual_out=res_ip, bf16_out=x_ip2
    )
    assert r2_ip is res_ip
    assert torch.equal(r2_ip, r2_d)
    assert torch.equal(v2_ip.view(torch.uint8), v2_d.view(torch.uint8))
    assert torch.equal(sr2_ip, sr2_d)

    x_res_ip = x_res.clone()
    y_ip = x.clone()
    r3_ip, v3_ip, sr3_ip, _ = fused_norm_quant.fused_mhc_post_pre_norm_mxfp8(
        y_ip, x_res_ip, post, comb, pre, w_f32, residual_out=x_res_ip, bf16_out=y_ip
    )
    assert r3_ip is x_res_ip
    assert torch.equal(r3_ip, r3_d)
    assert torch.equal(v3_ip.view(torch.uint8), v3_d.view(torch.uint8))
    assert torch.equal(sr3_ip, sr3_d)


def test_cuda_graph_replay_and_zero_spills():
    torch.manual_seed(600)
    device = torch.device("cuda:0")
    rows, hidden = 7, 5120
    x = torch.randn(rows, hidden, device=device, dtype=torch.bfloat16).contiguous()
    res = torch.randn(rows, hidden, device=device, dtype=torch.bfloat16).contiguous()
    x_res = torch.randn(
        rows, 4, hidden, device=device, dtype=torch.bfloat16
    ).contiguous()
    post = (torch.rand(rows, 4, device=device, dtype=torch.float32) * 0.5).contiguous()
    comb = _asymmetric_comb(rows, device)
    pre = (torch.rand(rows, 4, device=device, dtype=torch.float32) * 0.5).contiguous()
    w = (
        torch.randn(hidden, device=device, dtype=torch.bfloat16) * 0.5 + 1.0
    ).contiguous()

    v1, sr1, sm1 = _poisoned_mxfp8_outputs(rows, hidden, device)
    bf1 = torch.empty_like(x)
    r2 = torch.empty_like(x)
    v2, sr2, sm2 = _poisoned_mxfp8_outputs(rows, hidden, device)
    bf2 = torch.empty_like(x)
    r3 = torch.empty_like(x_res)
    v3, sr3, sm3 = _poisoned_mxfp8_outputs(rows, hidden, device)
    bf3 = torch.empty_like(x)

    def _run_all() -> None:
        fused_norm_quant.fused_rmsnorm_mxfp8(
            x,
            w,
            values_out=v1,
            scale_rows_out=sr1,
            scale_mma_out=sm1,
            bf16_out=bf1,
            release_dependents=True,
        )
        fused_norm_quant.fused_resadd_rmsnorm_mxfp8(
            x,
            res,
            w,
            residual_out=r2,
            values_out=v2,
            scale_rows_out=sr2,
            scale_mma_out=sm2,
            bf16_out=bf2,
            release_dependents=True,
        )
        fused_norm_quant.fused_mhc_post_pre_norm_mxfp8(
            x,
            x_res,
            post,
            comb,
            pre,
            w,
            residual_out=r3,
            values_out=v3,
            scale_rows_out=sr3,
            scale_mma_out=sm3,
            bf16_out=bf3,
            release_dependents=True,
        )

    # Warmup all 3 kernels (with release_dependents=True and bf16_out != None)
    _run_all()
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _run_all()

    # Mutate ALL 6 inputs and poison ALL outputs before graph replay
    x.copy_(torch.randn_like(x))
    res.copy_(torch.randn_like(res))
    x_res.copy_(torch.randn_like(x_res))
    post.copy_(torch.rand_like(post) * 0.5)
    comb.copy_(_asymmetric_comb(rows, device))
    pre.copy_(torch.rand_like(pre) * 0.5)
    for t in (v1, v2, v3):
        t.view(torch.uint8).fill_(0x5A)
    for t in (sr1, sm1, sr2, sm2, sr3, sm3):
        t.fill_(0x5A)
    for t in (bf1, r2, bf2, r3, bf3):
        t.zero_()

    g.replay()
    torch.cuda.synchronize()

    # Assert exact bit-for-bit replay parity against fresh eager calls for ALL 3 operators
    ev1, esr1, esm1 = _poisoned_mxfp8_outputs(rows, hidden, device)
    ebf1 = torch.empty_like(x)
    fused_norm_quant.fused_rmsnorm_mxfp8(
        x,
        w,
        values_out=ev1,
        scale_rows_out=esr1,
        scale_mma_out=esm1,
        bf16_out=ebf1,
        release_dependents=True,
    )
    assert torch.equal(bf1, ebf1)
    assert torch.equal(v1.view(torch.uint8), ev1.view(torch.uint8))
    assert torch.equal(sr1, esr1)
    assert torch.equal(sm1, esm1)

    ev2, esr2, esm2 = _poisoned_mxfp8_outputs(rows, hidden, device)
    er2 = torch.empty_like(x)
    ebf2 = torch.empty_like(x)
    fused_norm_quant.fused_resadd_rmsnorm_mxfp8(
        x,
        res,
        w,
        residual_out=er2,
        values_out=ev2,
        scale_rows_out=esr2,
        scale_mma_out=esm2,
        bf16_out=ebf2,
        release_dependents=True,
    )
    assert torch.equal(r2, er2)
    assert torch.equal(bf2, ebf2)
    assert torch.equal(v2.view(torch.uint8), ev2.view(torch.uint8))
    assert torch.equal(sr2, esr2)
    assert torch.equal(sm2, esm2)

    ev3, esr3, esm3 = _poisoned_mxfp8_outputs(rows, hidden, device)
    er3 = torch.empty_like(x_res)
    ebf3 = torch.empty_like(x)
    fused_norm_quant.fused_mhc_post_pre_norm_mxfp8(
        x,
        x_res,
        post,
        comb,
        pre,
        w,
        residual_out=er3,
        values_out=ev3,
        scale_rows_out=esr3,
        scale_mma_out=esm3,
        bf16_out=ebf3,
        release_dependents=True,
    )
    assert torch.equal(r3, er3)
    assert torch.equal(bf3, ebf3)
    assert torch.equal(v3.view(torch.uint8), ev3.view(torch.uint8))
    assert torch.equal(sr3, esr3)
    assert torch.equal(sm3, esm3)

    # Also compile EMIT_BF16=False specializations so standalone runs verify zero spills for both modes
    fused_norm_quant.fused_rmsnorm_mxfp8(x, w, release_dependents=True)
    fused_norm_quant.fused_resadd_rmsnorm_mxfp8(x, res, w, release_dependents=True)
    fused_norm_quant.fused_mhc_post_pre_norm_mxfp8(
        x, x_res, post, comb, pre, w, release_dependents=True
    )

    # Non-vacuous zero-spill check across all compiled kernel specializations
    compiled_entries = list(fused_norm_quant._COMPILED.values())
    assert len(compiled_entries) >= 6
    for compiled in compiled_entries:
        assert hasattr(compiled, "n_spills")
        assert compiled.n_spills == 0
