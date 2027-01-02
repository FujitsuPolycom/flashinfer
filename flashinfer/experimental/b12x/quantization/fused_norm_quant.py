# SPDX-License-Identifier: Apache-2.0
"""Register-resident, spill-free 2D single-pass fused RMSNorm / Residual / mHC + MXFP8 row quantization."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from .._lib.runtime_control import raise_if_kernel_resolution_frozen
from ..gemm.blockscaled._quantize import _scale_offset
from . import mxfp8

_MAX_HIDDEN_SIZE = 5120
_SUPPORTED_WEIGHT_DTYPES = (torch.bfloat16, torch.float32)
_COMPILED: dict[tuple, object] = {}


def _split_pow2_groups(hidden_size: int) -> tuple[int, int]:
    """Split H // 32 into exact non-padded power-of-2 group tiles (G0, G1) with G0 + G1 == H // 32."""
    if hidden_size <= 0 or hidden_size > _MAX_HIDDEN_SIZE or hidden_size % 128 != 0:
        raise ValueError(
            f"hidden_size must be a positive multiple of 128 in [128, {_MAX_HIDDEN_SIZE}], "
            f"got {hidden_size}"
        )
    groups = hidden_size // 32
    g0 = 1 << (groups.bit_length() - 1)
    g1 = groups - g0
    if g1 != 0 and (g1 & (g1 - 1)) != 0:
        raise ValueError(
            f"hidden_size={hidden_size} ({groups} groups of 32) is not a sum of one or two powers of two"
        )
    return g0, g1


@triton.jit
def _norm_quant_tile_2d(
    x,
    w,
    inv_rms,
    row,
    off,
    g_idx,
    TOTAL_GROUPS: tl.constexpr,
    H: tl.constexpr,
    MIN_AMAX: tl.constexpr,
    EMIT_BF16: tl.constexpr,
    OUT_Q,
    OUT_SROWS,
    OUT_SMMA,
    OUT_BF16,
):
    """Apply affine RMSNorm scale to BF16, optionally store BF16, and emit canonical MXFP8 outputs."""
    y_bf16 = (w * (inv_rms * x)).to(tl.bfloat16)
    if EMIT_BF16:
        tl.store(OUT_BF16 + row * H + off, y_bf16)
    yf = y_bf16.to(tl.float32)
    amax = tl.max(tl.abs(yf), axis=1)
    if MIN_AMAX > 0.0:
        amax = tl.maximum(amax, MIN_AMAX)
    zero_mask = amax == 0.0
    bits = (amax * (1.0 / 448.0)).to(tl.uint32, bitcast=True)
    mant = bits & 0x007FFFFF
    bumped = tl.where(mant != 0, (bits + 0x00800000) & 0x7F800000, bits)
    scale_byte_i32 = tl.where(zero_mask, 127, ((bumped >> 23) & 0xFF).to(tl.int32))
    scale_u8 = scale_byte_i32.to(tl.uint8)
    inv_bits = tl.maximum(254 - scale_byte_i32, 0).to(tl.uint32) << 23
    inv_scale = tl.where(
        scale_byte_i32 == 0, 0.0, inv_bits.to(tl.float32, bitcast=True)
    )
    quant = tl.minimum(tl.maximum(yf * inv_scale[:, None], -448.0), 448.0).to(
        tl.float8e4nv
    )
    tl.store(OUT_Q + row * H + off, quant)
    tl.store(OUT_SROWS + row * TOTAL_GROUPS + g_idx, scale_u8)
    tl.store(OUT_SMMA + _scale_offset(row, g_idx, TOTAL_GROUPS), scale_u8)


@triton.jit
def _load_norm_tile_2d(
    X, RES, W, OUT_RES, row, off, H: tl.constexpr, HAS_RESIDUAL: tl.constexpr
):
    """Load one (G, 32) tile, optionally apply BF16 residual add + store, and return (val_f32, w_f32)."""
    x = tl.load(X + row * H + off)
    if HAS_RESIDUAL:
        r_bf16 = (x + tl.load(RES + row * H + off)).to(tl.bfloat16)
        tl.store(OUT_RES + row * H + off, r_bf16)
        val = r_bf16.to(tl.float32)
    else:
        val = x.to(tl.float32)
    return val, tl.load(W + off).to(tl.float32)


@triton.jit
def _fused_rmsnorm_mxfp8_kernel(
    X,
    RES,
    W,
    OUT_RES,
    OUT_Q,
    OUT_SROWS,
    OUT_SMMA,
    OUT_BF16,
    H: tl.constexpr,
    G0: tl.constexpr,
    G1: tl.constexpr,
    EPS: tl.constexpr,
    MIN_AMAX: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    EMIT_BF16: tl.constexpr,
    RELEASE_DEPENDENTS: tl.constexpr,
):
    """Single-pass 2D register-resident [ResidualAdd +] RMSNorm + MXFP8 quantization."""
    row = tl.program_id(0).to(tl.int64)
    c_idx = tl.arange(0, 32)
    g0_idx = tl.arange(0, G0)
    off0 = g0_idx[:, None].to(tl.int64) * 32 + c_idx[None, :]
    x0, w0 = _load_norm_tile_2d(X, RES, W, OUT_RES, row, off0, H, HAS_RESIDUAL)
    ss = tl.sum(x0 * x0)

    if G1 > 0:
        g1_idx = G0 + tl.arange(0, G1)
        off1 = g1_idx[:, None].to(tl.int64) * 32 + c_idx[None, :]
        x1, w1 = _load_norm_tile_2d(X, RES, W, OUT_RES, row, off1, H, HAS_RESIDUAL)
        ss = ss + tl.sum(x1 * x1)

    if RELEASE_DEPENDENTS:
        tl.extra.cuda.gdc_launch_dependents()

    inv_rms = tl.rsqrt(tl.div_rn(ss, float(H)) + EPS)
    _norm_quant_tile_2d(
        x0,
        w0,
        inv_rms,
        row,
        off0,
        g0_idx,
        G0 + G1,
        H,
        MIN_AMAX,
        EMIT_BF16,
        OUT_Q,
        OUT_SROWS,
        OUT_SMMA,
        OUT_BF16,
    )
    if G1 > 0:
        _norm_quant_tile_2d(
            x1,
            w1,
            inv_rms,
            row,
            off1,
            g1_idx,
            G0 + G1,
            H,
            MIN_AMAX,
            EMIT_BF16,
            OUT_Q,
            OUT_SROWS,
            OUT_SMMA,
            OUT_BF16,
        )


@triton.jit
def _mhc4_mix_tile_2d(Y, X_RES, POST, COMB, PRE, W, OUT_RES, row, off, H: tl.constexpr):
    """Apply 4-stream mHC post-mix, store updated residual, and collapse pre-mix through BF16 seam."""
    post_base = POST + row * 4
    p0 = tl.load(post_base + 0).to(tl.float32)
    p1 = tl.load(post_base + 1).to(tl.float32)
    p2 = tl.load(post_base + 2).to(tl.float32)
    p3 = tl.load(post_base + 3).to(tl.float32)

    pre_base = PRE + row * 4
    pr0 = tl.load(pre_base + 0).to(tl.float32)
    pr1 = tl.load(pre_base + 1).to(tl.float32)
    pr2 = tl.load(pre_base + 2).to(tl.float32)
    pr3 = tl.load(pre_base + 3).to(tl.float32)

    # Column-major contraction matching flashinfer.mhc.mhc_post / b12x.testing.mhc.post_reference:
    # out[row, new, h] = post[row, new] * y[row, h] + sum_old comb[row, old, new] * x_res[row, old, h]
    cb = COMB + row * 16
    c00, c01 = tl.load(cb + 0).to(tl.float32), tl.load(cb + 4).to(tl.float32)
    c02, c03 = tl.load(cb + 8).to(tl.float32), tl.load(cb + 12).to(tl.float32)
    c10, c11 = tl.load(cb + 1).to(tl.float32), tl.load(cb + 5).to(tl.float32)
    c12, c13 = tl.load(cb + 9).to(tl.float32), tl.load(cb + 13).to(tl.float32)
    c20, c21 = tl.load(cb + 2).to(tl.float32), tl.load(cb + 6).to(tl.float32)
    c22, c23 = tl.load(cb + 10).to(tl.float32), tl.load(cb + 14).to(tl.float32)
    c30, c31 = tl.load(cb + 3).to(tl.float32), tl.load(cb + 7).to(tl.float32)
    c32, c33 = tl.load(cb + 11).to(tl.float32), tl.load(cb + 15).to(tl.float32)

    yv = tl.load(Y + row * H + off).to(tl.float32)
    res_base = row * (4 * H) + off
    xr0 = tl.load(X_RES + res_base + 0 * H).to(tl.float32)
    xr1 = tl.load(X_RES + res_base + 1 * H).to(tl.float32)
    xr2 = tl.load(X_RES + res_base + 2 * H).to(tl.float32)
    xr3 = tl.load(X_RES + res_base + 3 * H).to(tl.float32)

    nr0 = tl.fma(
        c03, xr3, tl.fma(c02, xr2, tl.fma(c01, xr1, tl.fma(c00, xr0, p0 * yv)))
    ).to(tl.bfloat16)
    nr1 = tl.fma(
        c13, xr3, tl.fma(c12, xr2, tl.fma(c11, xr1, tl.fma(c10, xr0, p1 * yv)))
    ).to(tl.bfloat16)
    nr2 = tl.fma(
        c23, xr3, tl.fma(c22, xr2, tl.fma(c21, xr1, tl.fma(c20, xr0, p2 * yv)))
    ).to(tl.bfloat16)
    nr3 = tl.fma(
        c33, xr3, tl.fma(c32, xr2, tl.fma(c31, xr1, tl.fma(c30, xr0, p3 * yv)))
    ).to(tl.bfloat16)

    tl.store(OUT_RES + res_base + 0 * H, nr0)
    tl.store(OUT_RES + res_base + 1 * H, nr1)
    tl.store(OUT_RES + res_base + 2 * H, nr2)
    tl.store(OUT_RES + res_base + 3 * H, nr3)

    h = (
        tl.fma(
            pr3,
            nr3.to(tl.float32),
            tl.fma(
                pr2,
                nr2.to(tl.float32),
                tl.fma(pr1, nr1.to(tl.float32), pr0 * nr0.to(tl.float32)),
            ),
        )
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    return h, tl.load(W + off).to(tl.float32)


@triton.jit
def _fused_mhc4_post_pre_norm_mxfp8_kernel(
    Y,
    X_RES,
    POST,
    COMB,
    PRE,
    W,
    OUT_RES,
    OUT_Q,
    OUT_SROWS,
    OUT_SMMA,
    OUT_BF16,
    H: tl.constexpr,
    G0: tl.constexpr,
    G1: tl.constexpr,
    EPS: tl.constexpr,
    MIN_AMAX: tl.constexpr,
    EMIT_BF16: tl.constexpr,
    RELEASE_DEPENDENTS: tl.constexpr,
):
    """Single-pass 2D 4-stream mHC post-mix + pre-mix + RMSNorm + MXFP8 quantization."""
    row = tl.program_id(0).to(tl.int64)
    c_idx = tl.arange(0, 32)
    g0_idx = tl.arange(0, G0)
    off0 = g0_idx[:, None].to(tl.int64) * 32 + c_idx[None, :]
    h0, w0 = _mhc4_mix_tile_2d(Y, X_RES, POST, COMB, PRE, W, OUT_RES, row, off0, H)
    ss = tl.sum(h0 * h0)

    if G1 > 0:
        g1_idx = G0 + tl.arange(0, G1)
        off1 = g1_idx[:, None].to(tl.int64) * 32 + c_idx[None, :]
        h1, w1 = _mhc4_mix_tile_2d(Y, X_RES, POST, COMB, PRE, W, OUT_RES, row, off1, H)
        ss = ss + tl.sum(h1 * h1)

    if RELEASE_DEPENDENTS:
        tl.extra.cuda.gdc_launch_dependents()

    inv_rms = tl.rsqrt(tl.div_rn(ss, float(H)) + EPS)
    _norm_quant_tile_2d(
        h0,
        w0,
        inv_rms,
        row,
        off0,
        g0_idx,
        G0 + G1,
        H,
        MIN_AMAX,
        EMIT_BF16,
        OUT_Q,
        OUT_SROWS,
        OUT_SMMA,
        OUT_BF16,
    )
    if G1 > 0:
        _norm_quant_tile_2d(
            h1,
            w1,
            inv_rms,
            row,
            off1,
            g1_idx,
            G0 + G1,
            H,
            MIN_AMAX,
            EMIT_BF16,
            OUT_Q,
            OUT_SROWS,
            OUT_SMMA,
            OUT_BF16,
        )


def _check_tensor(
    tensor: torch.Tensor,
    name: str,
    shape: tuple[int, ...],
    dtypes: tuple[torch.dtype, ...],
    device: torch.device,
) -> None:
    if (
        not tensor.is_cuda
        or tensor.device != device
        or tuple(tensor.shape) != shape
        or tensor.dtype not in dtypes
        or not tensor.is_contiguous()
    ):
        raise ValueError(
            f"{name} must be contiguous CUDA tensor with shape {shape}, "
            f"dtype in {dtypes}, on {device}"
        )


def _alloc_or_check(
    tensor: torch.Tensor | None,
    name: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    if tensor is None:
        return torch.empty(shape, dtype=dtype, device=device)
    _check_tensor(tensor, name, shape, (dtype,), device)
    return tensor


def _check_no_aliasing(
    outputs: list[tuple[str, torch.Tensor]],
    inputs: list[tuple[str, torch.Tensor]],
    allowed_inplace: set[tuple[str, str]],
) -> None:
    def _span(t: torch.Tensor) -> tuple[int, int]:
        s = t.data_ptr()
        return s, s + t.numel() * t.element_size()

    out_spans = [(name, _span(t), t) for name, t in outputs]
    for i, (na, sa, _) in enumerate(out_spans):
        for nb, sb, _ in out_spans[i + 1 :]:
            if sa[0] < sb[1] and sb[0] < sa[1]:
                raise ValueError(f"outputs {na} and {nb} must not overlap in memory")
    for oname, ospan, ot in out_spans:
        for iname, it in inputs:
            ispan = _span(it)
            if not (ospan[0] < ispan[1] and ispan[0] < ospan[1]):
                continue
            if (
                (oname, iname) in allowed_inplace
                and ospan == ispan
                and ot.shape == it.shape
                and ot.dtype == it.dtype
            ):
                continue
            raise ValueError(
                f"output {oname} must not alias or partially overlap input {iname}"
            )


def _prepare_call(
    primary: torch.Tensor,
    primary_name: str,
    weight: torch.Tensor,
    eps: float,
    min_amax: float,
    *,
    extra_inputs: tuple[
        tuple[str, torch.Tensor, tuple[int, ...], tuple[torch.dtype, ...]], ...
    ] = (),
    values_out: torch.Tensor | None,
    scale_rows_out: torch.Tensor | None,
    scale_mma_out: torch.Tensor | None,
    bf16_out: torch.Tensor | None,
    residual_out: torch.Tensor | None = None,
    residual_shape: tuple[int, ...] | None = None,
    allowed_inplace: set[tuple[str, str]],
) -> tuple[
    int,
    int,
    int,
    int,
    float,
    float,
    torch.device,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    eps_f, min_amax_f = float(eps), float(min_amax)
    if not math.isfinite(eps_f) or eps_f < 0.0:
        raise ValueError(f"eps must be finite and nonnegative, got {eps}")
    if not math.isfinite(min_amax_f) or min_amax_f < 0.0:
        raise ValueError(f"min_amax must be finite and nonnegative, got {min_amax}")
    if (
        primary.ndim != 2
        or primary.dtype != torch.bfloat16
        or not primary.is_contiguous()
        or not primary.is_cuda
    ):
        raise ValueError(f"{primary_name} must be contiguous 2D CUDA BF16")
    rows, hidden, device = int(primary.shape[0]), int(primary.shape[1]), primary.device
    if not 0 < rows < 2**31:
        raise ValueError(
            f"{primary_name} row count must be in [1, 2^31 - 1], got {rows}"
        )
    g0, g1 = _split_pow2_groups(hidden)
    _check_tensor(weight, "weight", (hidden,), _SUPPORTED_WEIGHT_DTYPES, device)
    inputs: list[tuple[str, torch.Tensor]] = [
        (primary_name, primary),
        ("weight", weight),
    ]
    for name, tensor, shape, dtypes in extra_inputs:
        _check_tensor(tensor, name, shape, dtypes, device)
        inputs.append((name, tensor))

    val_sh, srows_sh, smma_sh = mxfp8.dense_rows_storage_shapes(rows, hidden)
    values_out = _alloc_or_check(
        values_out, "values_out", val_sh, torch.float8_e4m3fn, device
    )
    scale_rows_out = _alloc_or_check(
        scale_rows_out, "scale_rows_out", srows_sh, torch.uint8, device
    )
    scale_mma_out = _alloc_or_check(
        scale_mma_out, "scale_mma_out", smma_sh, torch.uint8, device
    )
    outputs: list[tuple[str, torch.Tensor]] = [
        ("values_out", values_out),
        ("scale_rows_out", scale_rows_out),
        ("scale_mma_out", scale_mma_out),
    ]
    if bf16_out is not None:
        _check_tensor(bf16_out, "bf16_out", (rows, hidden), (torch.bfloat16,), device)
        outputs.append(("bf16_out", bf16_out))
    if residual_shape is not None:
        residual_out = _alloc_or_check(
            residual_out, "residual_out", residual_shape, torch.bfloat16, device
        )
        outputs.append(("residual_out", residual_out))
    _check_no_aliasing(outputs, inputs, allowed_inplace)
    return (
        rows,
        hidden,
        g0,
        g1,
        eps_f,
        min_amax_f,
        device,
        residual_out,
        values_out,
        scale_rows_out,
        scale_mma_out,
    )


def _launch_triton(
    kernel,
    args: tuple[torch.Tensor, ...],
    constants: dict[str, object],
    grid: tuple[int, int, int],
    *,
    device: torch.device,
    num_warps: int = 16,
) -> None:
    """Resolve by static signature, enforce b12x freeze/capture/scratch guards, and launch."""
    key = (
        kernel.__name__,
        device.index,
        tuple((arg.dtype, arg.data_ptr() % 16 == 0) for arg in args),
        tuple(constants.items()),
        num_warps,
    )
    compiled = _COMPILED.get(key)
    all_args = (*args, *constants.values())
    with torch.cuda.device(device):
        if compiled is None:
            raise_if_kernel_resolution_frozen(
                "triton.compile", target=kernel, cache_key=key
            )
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "fused_norm_quant kernel must be prewarmed before CUDA graph capture"
                )
            compiled = kernel[grid](
                *all_args, num_warps=num_warps, enable_fp_fusion=False
            )
            if (
                compiled.metadata.global_scratch_size
                or compiled.metadata.profile_scratch_size
            ):
                raise RuntimeError(
                    "fused_norm_quant kernels require zero implicit Triton launch scratch"
                )
            _COMPILED[key] = compiled
        else:
            compiled[grid](*all_args)


def fused_rmsnorm_mxfp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    min_amax: float = 1e-4,
    values_out: torch.Tensor | None = None,
    scale_rows_out: torch.Tensor | None = None,
    scale_mma_out: torch.Tensor | None = None,
    bf16_out: torch.Tensor | None = None,
    release_dependents: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass 2D RMSNorm + MXFP8 row quantization producing canonical b12x bases."""
    rows, hidden, g0, g1, eps_f, min_amax_f, device, _, v, sr, sm = _prepare_call(
        x,
        "x",
        weight,
        eps,
        min_amax,
        values_out=values_out,
        scale_rows_out=scale_rows_out,
        scale_mma_out=scale_mma_out,
        bf16_out=bf16_out,
        allowed_inplace={("bf16_out", "x")},
    )
    emit_bf16 = bf16_out is not None
    _launch_triton(
        _fused_rmsnorm_mxfp8_kernel,
        (x, x, weight, x, v, sr, sm, bf16_out if emit_bf16 else x),
        {
            "H": hidden,
            "G0": g0,
            "G1": g1,
            "EPS": eps_f,
            "MIN_AMAX": min_amax_f,
            "HAS_RESIDUAL": False,
            "EMIT_BF16": emit_bf16,
            "RELEASE_DEPENDENTS": bool(release_dependents),
        },
        (rows, 1, 1),
        device=device,
    )
    return v, sr, sm


def fused_resadd_rmsnorm_mxfp8(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    min_amax: float = 1e-4,
    residual_out: torch.Tensor | None = None,
    values_out: torch.Tensor | None = None,
    scale_rows_out: torch.Tensor | None = None,
    scale_mma_out: torch.Tensor | None = None,
    bf16_out: torch.Tensor | None = None,
    release_dependents: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass 2D ResidualAdd + RMSNorm + MXFP8 row quantization."""
    rows_hint = int(x.shape[0]) if x.ndim == 2 else 0
    hidden_hint = int(x.shape[1]) if x.ndim == 2 else 0
    rows, hidden, g0, g1, eps_f, min_amax_f, device, r, v, sr, sm = _prepare_call(
        x,
        "x",
        weight,
        eps,
        min_amax,
        extra_inputs=(
            ("residual", residual, (rows_hint, hidden_hint), (torch.bfloat16,)),
        ),
        values_out=values_out,
        scale_rows_out=scale_rows_out,
        scale_mma_out=scale_mma_out,
        bf16_out=bf16_out,
        residual_out=residual_out,
        residual_shape=(rows_hint, hidden_hint),
        allowed_inplace={("residual_out", "residual"), ("bf16_out", "x")},
    )
    assert r is not None
    emit_bf16 = bf16_out is not None
    _launch_triton(
        _fused_rmsnorm_mxfp8_kernel,
        (x, residual, weight, r, v, sr, sm, bf16_out if emit_bf16 else x),
        {
            "H": hidden,
            "G0": g0,
            "G1": g1,
            "EPS": eps_f,
            "MIN_AMAX": min_amax_f,
            "HAS_RESIDUAL": True,
            "EMIT_BF16": emit_bf16,
            "RELEASE_DEPENDENTS": bool(release_dependents),
        },
        (rows, 1, 1),
        device=device,
    )
    return r, v, sr, sm


def fused_mhc_post_pre_norm_mxfp8(
    y: torch.Tensor,
    x_res: torch.Tensor,
    post_coeff: torch.Tensor,
    comb: torch.Tensor,
    pre_coeff: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    min_amax: float = 1e-4,
    residual_out: torch.Tensor | None = None,
    values_out: torch.Tensor | None = None,
    scale_rows_out: torch.Tensor | None = None,
    scale_mma_out: torch.Tensor | None = None,
    bf16_out: torch.Tensor | None = None,
    release_dependents: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass 2D 4-stream mHC post-mix + pre-mix + RMSNorm + MXFP8 row quantization."""
    rows_hint = int(y.shape[0]) if y.ndim == 2 else 0
    hidden_hint = int(y.shape[1]) if y.ndim == 2 else 0
    rows, hidden, g0, g1, eps_f, min_amax_f, device, r, v, sr, sm = _prepare_call(
        y,
        "y",
        weight,
        eps,
        min_amax,
        extra_inputs=(
            ("x_res", x_res, (rows_hint, 4, hidden_hint), (torch.bfloat16,)),
            ("post_coeff", post_coeff, (rows_hint, 4), _SUPPORTED_WEIGHT_DTYPES),
            ("comb", comb, (rows_hint, 4, 4), _SUPPORTED_WEIGHT_DTYPES),
            ("pre_coeff", pre_coeff, (rows_hint, 4), _SUPPORTED_WEIGHT_DTYPES),
        ),
        values_out=values_out,
        scale_rows_out=scale_rows_out,
        scale_mma_out=scale_mma_out,
        bf16_out=bf16_out,
        residual_out=residual_out,
        residual_shape=(rows_hint, 4, hidden_hint),
        allowed_inplace={("residual_out", "x_res"), ("bf16_out", "y")},
    )
    assert r is not None
    emit_bf16 = bf16_out is not None
    _launch_triton(
        _fused_mhc4_post_pre_norm_mxfp8_kernel,
        (
            y,
            x_res,
            post_coeff,
            comb,
            pre_coeff,
            weight,
            r,
            v,
            sr,
            sm,
            bf16_out if emit_bf16 else y,
        ),
        {
            "H": hidden,
            "G0": g0,
            "G1": g1,
            "EPS": eps_f,
            "MIN_AMAX": min_amax_f,
            "EMIT_BF16": emit_bf16,
            "RELEASE_DEPENDENTS": bool(release_dependents),
        },
        (rows, 1, 1),
        device=device,
    )
    return r, v, sr, sm


__all__ = [
    "fused_rmsnorm_mxfp8",
    "fused_resadd_rmsnorm_mxfp8",
    "fused_mhc_post_pre_norm_mxfp8",
]
