# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-launch SM120 CuTe-DSL Fused ``x * sigmoid(gate)`` + Block-32 MXFP8 Quantization.

Fuses attention output gating (optionally with a per-row ``positions >= 0``
validity mask) and block-32 MXFP8 quantization into one zero-SMEM GPU launch
with streaming 128-bit loads and PDL overlap into the downstream ``o_proj``
block-scaled GEMM:

1. Reads two separate 2D BF16 inputs ``x [M, I]`` and ``gate [M, I]``, each
   with arbitrary 16-byte-aligned row strides (so sliced fused QKV+gate outputs
   require zero copy).
2. Optional 1D ``positions [M]`` (``int32`` or ``int64``): rows with
   ``positions[row] < 0`` bypass input loads and emit deterministic zero E4M3
   payloads with ``0x7F`` (UE8M0 1.0) scales.
3. Computes ``y = x * sigmoid(gate)`` in FP32 with IEEE-RN BF16 intermediate
   rounding and inline register-only block-32 MXFP8 quantization matching
   ``quantize_mxfp8_rows_cute`` bit-for-bit.
"""

from __future__ import annotations

import threading
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, Uint64

from b12x._lib.compile_plan import (
    attach_programs,
    load_programs,
    planning,
    program_keys,
    record_program,
    retain_program_carriers,
)
from b12x._lib.compile_pool import CompileJob
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.conversion import (
    cvt_f32x4_to_e4m3x4,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import align_up, div_rn_f32, fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    ld_global_cs_v4_u32,
    ld_global_nc_u32,
    ld_global_nc_u64,
    st_global_u16,
    st_global_u32,
    st_global_u64,
    st_global_v4_u32,
)
from b12x._lib.program_cache import program_cache, register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x.preparation import (
    FrozenMapping,
    MemoryRequirements,
    Plan,
    make_fixed_contract,
)
from b12x.preparation.types import plan_from_handle, require_prepared

from ._fused_act_mxfp8 import (
    FUSED_ACT_MXFP8_MAX_GRID_CTAS,
    FUSED_ACT_MXFP8_MAX_I,
    FUSED_ACT_MXFP8_MAX_M,
    FUSED_ACT_MXFP8_MIN_I,
    FUSED_ACT_MXFP8_SCALE_LAYOUTS,
    FUSED_ACT_MXFP8_THREADS,
    FUSED_ACT_MXFP8_WARPS,
    _UE8M0_ONE,
    _UE8M0_ONE_X4,
    _check_blackwell_capability,
    _check_view_bits,
    _forbid_cold_compile_during_capture,
    _is_unresolved_deferred_kernel,
    _is_valid_int,
    _pack_f32x2_to_bf16x2_exact,
    _ptr_gmem,
    _ranges_overlap,
    _shfl_xor_f32,
    _shfl_xor_u32,
    _unpack_bf16x2_to_f32x2,
    _validate_float_param,
    fused_act_mxfp8_scale_shape,
)

FUSED_SIGMOID_MUL_MXFP8_COMPONENT = "quantization.mxfp8_fused_sigmoid_mul"
FUSED_SIGMOID_MUL_POS_DTYPES = ("none", "i32", "i64")

_SIG_CACHE_LOCK = threading.RLock()
_SIG_EXEC_CACHE: dict[tuple[Any, ...], object] = {}
_SIG_KERNEL_CACHE: dict[tuple[Any, ...], "_FusedSigmoidMulMxfp8Bundle"] = {}
register_program_cache(_SIG_KERNEL_CACHE, lock=_SIG_CACHE_LOCK)
register_program_cache(_SIG_EXEC_CACHE, lock=_SIG_CACHE_LOCK)


def _validate_sigmoid_mul_params(
    *,
    width: int,
    scale_layout: str,
    pos_dtype: str,
) -> tuple[int, str, str]:
    if (
        not _is_valid_int(width)
        or width < FUSED_ACT_MXFP8_MIN_I
        or width > FUSED_ACT_MXFP8_MAX_I
        or width % 64 != 0
    ):
        raise ValueError(
            f"Fused SigmoidMul MXFP8 requires {FUSED_ACT_MXFP8_MIN_I} <= width <= "
            f"{FUSED_ACT_MXFP8_MAX_I} and width % 64 == 0, got {width!r}"
        )
    if (
        not isinstance(scale_layout, str)
        or scale_layout not in FUSED_ACT_MXFP8_SCALE_LAYOUTS
    ):
        raise ValueError(
            f"Fused SigmoidMul MXFP8 scale_layout must be one of "
            f"{FUSED_ACT_MXFP8_SCALE_LAYOUTS}, got {scale_layout!r}"
        )
    if (
        not isinstance(pos_dtype, str)
        or pos_dtype not in FUSED_SIGMOID_MUL_POS_DTYPES
    ):
        raise ValueError(
            f"Fused SigmoidMul MXFP8 pos_dtype must be one of "
            f"{FUSED_SIGMOID_MUL_POS_DTYPES}, got {pos_dtype!r}"
        )
    return int(width), str(scale_layout), str(pos_dtype)


def _strided_2d_span_bytes(t: torch.Tensor) -> tuple[int, int]:
    start = int(t.data_ptr())
    if t.numel() == 0:
        return start, start
    m, width = int(t.shape[0]), int(t.shape[1])
    span_elems = (m - 1) * int(t.stride(0)) + width
    return start, start + span_elems * int(t.element_size())


def _contiguous_span_bytes(t: torch.Tensor) -> tuple[int, int]:
    start = int(t.data_ptr())
    if t.numel() == 0:
        return start, start
    return start, start + int(t.numel()) * int(t.element_size())


class FusedSigmoidMulMxfp8Kernel:
    """Single-launch SM120 CuTe-DSL ``x * sigmoid(gate)`` + MXFP8 quantization kernel."""

    def __init__(
        self,
        *,
        max_m: int,
        width: int,
        scale_layout: str = "swizzled_128x4",
        pos_dtype: str = "none",
        emit_act: bool = False,
        emit_scale_rows: bool = False,
        fast_math: bool = False,
        use_pdl: bool = True,
    ):
        if not _is_valid_int(max_m) or max_m < 1 or max_m > FUSED_ACT_MXFP8_MAX_M:
            raise ValueError(
                f"Fused SigmoidMul MXFP8 requires 1 <= max_m <= {FUSED_ACT_MXFP8_MAX_M}, "
                f"got {max_m!r}"
            )
        w, layout, ptype = _validate_sigmoid_mul_params(
            width=width,
            scale_layout=scale_layout,
            pos_dtype=pos_dtype,
        )
        self.max_m = int(max_m)
        self.width = w
        self.groups_k = self.width // 32
        self.k_tiles = (self.groups_k + 3) // 4
        self.groups_k_aligned4 = (self.groups_k % 4) == 0

        self.threads = FUSED_ACT_MXFP8_THREADS
        self.warps = FUSED_ACT_MXFP8_WARPS
        self.tiles_per_pass = self.threads // 16  # 16 k-tiles = 2048 elements per pass
        self.num_passes = (
            self.k_tiles + self.tiles_per_pass - 1
        ) // self.tiles_per_pass

        self.scale_layout = layout
        self.is_swizzled = self.scale_layout == "swizzled_128x4"
        self.pos_dtype = ptype
        self.emit_act = bool(emit_act)
        self.emit_scale_rows = bool(emit_scale_rows)
        self.fast_math = bool(fast_math)
        self.use_pdl = bool(use_pdl)

    def smem_bytes(self) -> int:
        return 0

    @cute.jit
    def _sigmoid_f32(self, x: Float32) -> Float32:
        exp_neg = cute.math.exp(-x, fastmath=self.fast_math)
        return div_rn_f32(Float32(1.0), Float32(1.0) + exp_neg)

    @cute.jit
    def _store_linear_tile_scales(
        self,
        base_ptr: Int64,
        row: Int32,
        tile_k: Int32,
        pair_lo: Uint32,
        packed4: Uint32,
    ) -> None:
        tile_blk_base = tile_k * Int32(4)
        lin_addr = base_ptr + Int64(row) * Int64(self.groups_k) + Int64(tile_blk_base)
        if cutlass.const_expr(self.groups_k_aligned4):
            st_global_u32(lin_addr, packed4)
        else:
            if tile_blk_base + Int32(4) <= Int32(self.groups_k):
                st_global_u16(lin_addr, pair_lo)
                st_global_u16(lin_addr + Int64(2), packed4 >> Uint32(16))
            else:
                st_global_u16(lin_addr, pair_lo)

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        gate_ptr: cute.Pointer,
        pos_ptr: cute.Pointer,
        act_out_ptr: cute.Pointer,
        q_out_ptr: cute.Pointer,
        scale_out_ptr: cute.Pointer,
        scale_rows_out_ptr: cute.Pointer,
        x_row_stride_bytes: Int64,
        gate_row_stride_bytes: Int64,
        min_amax: Float32,
        runtime_m: Int32,
        runtime_rows_padded: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x_ptr,
            gate_ptr,
            pos_ptr,
            act_out_ptr,
            q_out_ptr,
            scale_out_ptr,
            scale_rows_out_ptr,
            x_row_stride_bytes,
            gate_row_stride_bytes,
            min_amax,
            runtime_m,
            runtime_rows_padded,
        ).launch(
            grid=(grid_x, self.num_passes, 1),
            block=(self.threads, 1, 1),
            smem=0,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        x_ptr: cute.Pointer,
        gate_ptr: cute.Pointer,
        pos_ptr: cute.Pointer,
        act_out_ptr: cute.Pointer,
        q_out_ptr: cute.Pointer,
        scale_out_ptr: cute.Pointer,
        scale_rows_out_ptr: cute.Pointer,
        x_row_stride_bytes: Int64,
        gate_row_stride_bytes: Int64,
        min_amax: Float32,
        runtime_m: Int32,
        runtime_rows_padded: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        cta_row, pass_idx, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()

        local_tile = tid // Int32(16)
        lane16 = tid % Int32(16)
        k4 = lane16 // Int32(4)
        lane4 = lane16 % Int32(4)

        x_base = x_ptr.toint()
        gate_base = gate_ptr.toint()
        pos_base = pos_ptr.toint()
        act_base = act_out_ptr.toint()
        q_base = q_out_ptr.toint()
        scale_base = scale_out_ptr.toint()
        scale_rows_base = scale_rows_out_ptr.toint()

        row_limit = runtime_rows_padded if self.is_swizzled else runtime_m
        row = cta_row
        while row < row_limit:
            if row < runtime_m:
                row_live = Int32(1)
                if cutlass.const_expr(self.pos_dtype == "i64"):
                    pos_bits = ld_global_nc_u64(pos_base + Int64(row) * Int64(8))
                    if (pos_bits >> Uint64(63)) != Uint64(0):
                        row_live = Int32(0)
                elif cutlass.const_expr(self.pos_dtype == "i32"):
                    pos_bits = ld_global_nc_u32(pos_base + Int64(row) * Int64(4))
                    if (pos_bits >> Uint32(31)) != Uint32(0):
                        row_live = Int32(0)

                x_row_ptr = x_base + Int64(row) * x_row_stride_bytes
                gate_row_ptr = gate_base + Int64(row) * gate_row_stride_bytes
                act_row_ptr = act_base + Int64(row) * Int64(self.width * 2)
                q_row_ptr = q_base + Int64(row) * Int64(self.width)

                tile_k = Int32(pass_idx) * Int32(self.tiles_per_pass) + local_tile
                block_idx = tile_k * Int32(4) + k4
                elem_base = block_idx * Int32(32) + lane4 * Int32(8)
                active = block_idx < Int32(self.groups_k)

                q_vals = cute.make_rmem_tensor((8,), Float32)
                local_amax = Float32(0.0)

                if active:
                    if row_live != Int32(0):
                        x0, x1, x2, x3 = ld_global_cs_v4_u32(
                            x_row_ptr + Int64(elem_base) * Int64(2)
                        )
                        g0, g1, g2, g3 = ld_global_cs_v4_u32(
                            gate_row_ptr + Int64(elem_base) * Int64(2)
                        )
                        x_pair = (x0, x1, x2, x3)
                        g_pair = (g0, g1, g2, g3)
                        y_vals = cute.make_rmem_tensor((8,), Float32)
                        for i in cutlass.range_constexpr(4):
                            vx0, vx1 = _unpack_bf16x2_to_f32x2(x_pair[i])
                            vg0, vg1 = _unpack_bf16x2_to_f32x2(g_pair[i])
                            y_vals[2 * i] = vx0 * self._sigmoid_f32(vg0)
                            y_vals[2 * i + 1] = vx1 * self._sigmoid_f32(vg1)

                        b0 = _pack_f32x2_to_bf16x2_exact(y_vals[0], y_vals[1])
                        b1 = _pack_f32x2_to_bf16x2_exact(y_vals[2], y_vals[3])
                        b2 = _pack_f32x2_to_bf16x2_exact(y_vals[4], y_vals[5])
                        b3 = _pack_f32x2_to_bf16x2_exact(y_vals[6], y_vals[7])

                        if cutlass.const_expr(self.emit_act):
                            st_global_v4_u32(
                                act_row_ptr + Int64(elem_base) * Int64(2),
                                b0,
                                b1,
                                b2,
                                b3,
                            )

                        q_vals[0], q_vals[1] = _unpack_bf16x2_to_f32x2(b0)
                        q_vals[2], q_vals[3] = _unpack_bf16x2_to_f32x2(b1)
                        q_vals[4], q_vals[5] = _unpack_bf16x2_to_f32x2(b2)
                        q_vals[6], q_vals[7] = _unpack_bf16x2_to_f32x2(b3)

                        local_amax = fabs_f32(q_vals[0])
                        for i in cutlass.range_constexpr(1, 8):
                            local_amax = fmax_f32(local_amax, fabs_f32(q_vals[i]))
                    else:
                        if cutlass.const_expr(self.emit_act):
                            st_global_v4_u32(
                                act_row_ptr + Int64(elem_base) * Int64(2),
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                            )

                # Convergent block-32 reduction across 4 lanes (lane4=0..3).
                blk_amax = fmax_f32(local_amax, _shfl_xor_f32(local_amax, Int32(1)))
                blk_amax = fmax_f32(blk_amax, _shfl_xor_f32(blk_amax, Int32(2)))

                sb = Uint32(_UE8M0_ONE)
                if active:
                    if row_live != Int32(0):
                        eff_amax = blk_amax
                        if min_amax > Float32(0.0):
                            eff_amax = fmax_f32(eff_amax, min_amax)
                        _, sb = pow2_ceil_ue8m0(
                            eff_amax * Float32(1.0 / FLOAT8_E4M3_MAX)
                        )
                        if eff_amax == Float32(0.0):
                            sb = Uint32(_UE8M0_ONE)
                        inv_s = ue8m0_to_output_scale(sb)

                        s_vals = cute.make_rmem_tensor((8,), Float32)
                        for i in cutlass.range_constexpr(8):
                            s_vals[i] = q_vals[i] * inv_s
                        p_lo = cvt_f32x4_to_e4m3x4(
                            s_vals[0], s_vals[1], s_vals[2], s_vals[3]
                        )
                        p_hi = cvt_f32x4_to_e4m3x4(
                            s_vals[4], s_vals[5], s_vals[6], s_vals[7]
                        )
                        packed64 = (Uint64(p_hi) << Uint64(32)) | Uint64(p_lo)
                        st_global_u64(q_row_ptr + Int64(elem_base), packed64)
                    else:
                        st_global_u64(q_row_ptr + Int64(elem_base), Uint64(0))

                # Convergent 4-byte k_tile scale pack across k4=0..3 (stride 4 lanes).
                sb_1 = _shfl_xor_u32(sb, Int32(4))
                pair = sb | (sb_1 << Uint32(8))
                pair_hi = _shfl_xor_u32(pair, Int32(8))
                packed4 = pair | (pair_hi << Uint32(16))

                if tile_k < Int32(self.k_tiles) and lane16 == Int32(0):
                    if cutlass.const_expr(self.is_swizzled):
                        row_tile = Int64(row // Int32(128))
                        row_in_tile = row % Int32(128)
                        lane32 = row_in_tile % Int32(32)
                        quarter = row_in_tile // Int32(32)
                        sf_off = (
                            row_tile * Int64(self.k_tiles * 512)
                            + Int64(tile_k) * Int64(512)
                            + Int64(lane32 * Int32(16) + quarter * Int32(4))
                        )
                        st_global_u32(scale_base + sf_off, packed4)
                    else:
                        self._store_linear_tile_scales(
                            scale_base, row, tile_k, pair, packed4
                        )
                    if cutlass.const_expr(self.emit_scale_rows):
                        self._store_linear_tile_scales(
                            scale_rows_base, row, tile_k, pair, packed4
                        )
            else:
                if cutlass.const_expr(self.is_swizzled):
                    row_tile = Int64(row // Int32(128))
                    row_in_tile = row % Int32(128)
                    lane32 = row_in_tile % Int32(32)
                    quarter = row_in_tile // Int32(32)
                    tile_base = (
                        scale_base
                        + row_tile * Int64(self.k_tiles * 512)
                        + Int64(lane32 * Int32(16) + quarter * Int32(4))
                    )
                    g_start = Int32(pass_idx) * Int32(self.tiles_per_pass)
                    g_end = g_start + Int32(self.tiles_per_pass)
                    if g_end > Int32(self.k_tiles):
                        g_end = Int32(self.k_tiles)
                    g = g_start + tid
                    while g < g_end:
                        st_global_u32(
                            tile_base + Int64(g) * Int64(512), Uint32(_UE8M0_ONE_X4)
                        )
                        g = g + Int32(self.threads)

            row = row + grid_x

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


def _restore_fused_sigmoid_mul_bundle(
    kernels: tuple[object, ...],
    metadata: dict[str, object],
) -> "_FusedSigmoidMulMxfp8Bundle":
    bundle = _FusedSigmoidMulMxfp8Bundle(
        _kernels=tuple(kernels),
        max_m=int(metadata["max_m"]),
        width=int(metadata["width"]),
        scale_layout=str(metadata["scale_layout"]),
        pos_dtype=str(metadata["pos_dtype"]),
        emit_act=bool(metadata["emit_act"]),
        emit_scale_rows=bool(metadata["emit_scale_rows"]),
        fast_math=bool(metadata["fast_math"]),
        use_pdl=bool(metadata["use_pdl"]),
        device_ordinal=int(metadata["device_ordinal"]),
    )
    try:
        attach_programs(bundle, *bundle._kernels)
    except TypeError:
        pass
    return bundle


@dataclass(frozen=True)
class _FusedSigmoidMulMxfp8Bundle:
    _kernels: tuple[object, ...]
    max_m: int
    width: int
    scale_layout: str
    pos_dtype: str
    emit_act: bool
    emit_scale_rows: bool
    fast_math: bool
    use_pdl: bool
    device_ordinal: int

    @property
    def programs(self) -> tuple[object, ...]:
        return self._kernels

    def __reduce_ex__(self, protocol):
        return (
            _restore_fused_sigmoid_mul_bundle,
            (
                self._kernels,
                {
                    "max_m": self.max_m,
                    "width": self.width,
                    "scale_layout": self.scale_layout,
                    "pos_dtype": self.pos_dtype,
                    "emit_act": self.emit_act,
                    "emit_scale_rows": self.emit_scale_rows,
                    "fast_math": self.fast_math,
                    "use_pdl": self.use_pdl,
                    "device_ordinal": self.device_ordinal,
                },
            ),
        )


def clear_fused_sigmoid_mul_mxfp8_cache() -> None:
    with _SIG_CACHE_LOCK:
        _SIG_KERNEL_CACHE.clear()
        _SIG_EXEC_CACHE.clear()


def compile_fused_sigmoid_mul_mxfp8(
    *,
    max_m: int,
    width: int,
    scale_layout: str = "swizzled_128x4",
    pos_dtype: str = "none",
    emit_act: bool = False,
    emit_scale_rows: bool = False,
    fast_math: bool = False,
    use_pdl: bool = True,
    device_ordinal: int | None = None,
) -> _FusedSigmoidMulMxfp8Bundle:
    if not _is_valid_int(max_m) or max_m < 1 or max_m > FUSED_ACT_MXFP8_MAX_M:
        raise ValueError(
            f"Fused SigmoidMul MXFP8 requires 1 <= max_m <= {FUSED_ACT_MXFP8_MAX_M}, got {max_m!r}"
        )
    w, layout, ptype = _validate_sigmoid_mul_params(
        width=width,
        scale_layout=scale_layout,
        pos_dtype=pos_dtype,
    )
    if device_ordinal is None:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "compile_fused_sigmoid_mul_mxfp8 requires CUDA or explicit device_ordinal"
            )
        device_ordinal = int(torch.cuda.current_device())
    else:
        if not _is_valid_int(device_ordinal) or device_ordinal < 0:
            raise ValueError(
                f"device_ordinal must be a non-negative int, got {device_ordinal!r}"
            )
        device_ordinal = int(device_ordinal)

    kernel = FusedSigmoidMulMxfp8Kernel(
        max_m=max_m,
        width=w,
        scale_layout=layout,
        pos_dtype=ptype,
        emit_act=emit_act,
        emit_scale_rows=emit_scale_rows,
        fast_math=fast_math,
        use_pdl=use_pdl,
    )
    exec_key = (
        kernel.width,
        kernel.scale_layout,
        kernel.pos_dtype,
        kernel.emit_act,
        kernel.emit_scale_rows,
        kernel.fast_math,
        kernel.use_pdl,
        device_ordinal,
    )
    cache_key = (int(max_m), *exec_key)

    def _record_and_retain(
        bundle: _FusedSigmoidMulMxfp8Bundle,
    ) -> _FusedSigmoidMulMxfp8Bundle:
        for key in program_keys(bundle):
            record_program(key)
        retain_program_carriers(bundle)
        return bundle

    with _SIG_CACHE_LOCK:
        cached = _SIG_KERNEL_CACHE.get(cache_key)
        if cached is not None:
            return _record_and_retain(cached)

        c_kernel = _SIG_EXEC_CACHE.get(exec_key)
        if c_kernel is None:
            raise_if_kernel_resolution_frozen(
                "cute.compile", target=kernel, cache_key=exec_key
            )
            _check_blackwell_capability(device_ordinal)
            _forbid_cold_compile_during_capture(device_ordinal)

            gmem = cute.AddressSpace.gmem
            p_bf16 = make_ptr(BFloat16, 16, gmem, assumed_align=16)
            p_u8_16 = make_ptr(Uint8, 16, gmem, assumed_align=16)
            p_u8_4 = make_ptr(Uint8, 4, gmem, assumed_align=4)
            p_u8_2 = make_ptr(Uint8, 2, gmem, assumed_align=2)

            spec_key = (
                kernel.width,
                kernel.scale_layout,
                kernel.pos_dtype,
                kernel.emit_act,
                kernel.emit_scale_rows,
                kernel.fast_math,
                kernel.use_pdl,
            )
            compile_spec = KernelCompileSpec.from_key(
                "quantization.fused_sigmoid_mul_mxfp8",
                1,
                spec_key,
                labels=(
                    "width",
                    "scale_layout",
                    "pos_dtype",
                    "emit_act",
                    "emit_scale_rows",
                    "fast_math",
                    "use_pdl",
                ),
            )
            dev_ctx = (
                torch.cuda.device(device_ordinal)
                if torch.cuda.is_available()
                else nullcontext()
            )
            with dev_ctx:
                c_kernel = b12x_compile(
                    kernel,
                    p_bf16,
                    p_bf16,
                    p_u8_4,
                    p_bf16,
                    p_u8_16,
                    p_u8_16 if kernel.is_swizzled else p_u8_2,
                    p_u8_2,
                    Int64(kernel.width * 2),
                    Int64(kernel.width * 2),
                    Float32(0.0),
                    Int32(kernel.max_m),
                    Int32(
                        align_up(kernel.max_m, 128)
                        if kernel.is_swizzled
                        else kernel.max_m
                    ),
                    Int32(
                        min(
                            align_up(kernel.max_m, 128)
                            if kernel.is_swizzled
                            else kernel.max_m,
                            FUSED_ACT_MXFP8_MAX_GRID_CTAS,
                        )
                    ),
                    current_cuda_stream()
                    if torch.cuda.is_available()
                    else cuda.CUstream(0),
                    compile_spec=compile_spec,
                )
            if not planning() and not _is_unresolved_deferred_kernel(c_kernel):
                _SIG_EXEC_CACHE[exec_key] = c_kernel

        bundle = _FusedSigmoidMulMxfp8Bundle(
            _kernels=(c_kernel,),
            max_m=kernel.max_m,
            width=kernel.width,
            scale_layout=kernel.scale_layout,
            pos_dtype=kernel.pos_dtype,
            emit_act=kernel.emit_act,
            emit_scale_rows=kernel.emit_scale_rows,
            fast_math=kernel.fast_math,
            use_pdl=kernel.use_pdl,
            device_ordinal=device_ordinal,
        )
        attach_programs(bundle, c_kernel)
        if not planning() and not _is_unresolved_deferred_kernel(c_kernel):
            _SIG_KERNEL_CACHE[cache_key] = bundle
        return _record_and_retain(bundle)


def launch_fused_sigmoid_mul_mxfp8(
    x: torch.Tensor,
    gate: torch.Tensor,
    q_out: torch.Tensor,
    scale_out: torch.Tensor,
    *,
    positions: torch.Tensor | None = None,
    act_out: torch.Tensor | None = None,
    scale_rows_out: torch.Tensor | None = None,
    scale_layout: str = "swizzled_128x4",
    min_amax: float = 0.0,
    fast_math: bool = False,
    use_pdl: bool = True,
    max_m: int | None = None,
    compiled: _FusedSigmoidMulMxfp8Bundle | None = None,
) -> None:
    if max_m is not None:
        if not _is_valid_int(max_m):
            raise TypeError(f"max_m must be an int or None, got {type(max_m).__name__}")
        if max_m < 1 or max_m > FUSED_ACT_MXFP8_MAX_M:
            raise ValueError(f"max_m={max_m} must be in [1, {FUSED_ACT_MXFP8_MAX_M}]")
    if compiled is not None and not isinstance(compiled, _FusedSigmoidMulMxfp8Bundle):
        raise TypeError(
            f"compiled must be a bundle from compile_fused_sigmoid_mul_mxfp8, "
            f"got {type(compiled).__name__}"
        )

    for name, tensor in (("x", x), ("gate", gate), ("q_out", q_out), ("scale_out", scale_out)):
        _check_view_bits(name, tensor)
    for name, opt_t in (
        ("positions", positions),
        ("act_out", act_out),
        ("scale_rows_out", scale_rows_out),
    ):
        if opt_t is not None:
            _check_view_bits(name, opt_t)

    if x.ndim != 2 or x.dtype != torch.bfloat16 or x.stride(1) != 1:
        raise ValueError("x must be row-contiguous 2D bfloat16 (stride(1) == 1)")
    if gate.ndim != 2 or gate.dtype != torch.bfloat16 or gate.stride(1) != 1:
        raise ValueError("gate must be row-contiguous 2D bfloat16 (stride(1) == 1)")
    m, width = int(x.shape[0]), int(x.shape[1])
    if tuple(gate.shape) != (m, width):
        raise ValueError(f"gate must have shape ({m}, {width}), got {tuple(gate.shape)}")
    if x.stride(0) < width or (x.stride(0) % 8) != 0:
        raise ValueError(f"x.stride(0)={x.stride(0)} must be >= {width} and divisible by 8")
    if gate.stride(0) < width or (gate.stride(0) % 8) != 0:
        raise ValueError(
            f"gate.stride(0)={gate.stride(0)} must be >= {width} and divisible by 8"
        )

    if positions is None:
        pos_dtype = "none"
    else:
        if positions.ndim != 1 or not positions.is_contiguous() or int(positions.shape[0]) != m:
            raise ValueError(f"positions must be contiguous 1D length {m}")
        if positions.dtype == torch.int64:
            pos_dtype = "i64"
        elif positions.dtype == torch.int32:
            pos_dtype = "i32"
        else:
            raise ValueError(f"positions must be int32 or int64, got {positions.dtype}")

    w, layout, ptype = _validate_sigmoid_mul_params(
        width=width,
        scale_layout=scale_layout,
        pos_dtype=pos_dtype,
    )
    min_amax_f = _validate_float_param("min_amax", min_amax, require_nonnegative=True)
    emit_act = act_out is not None
    emit_scale_rows = scale_rows_out is not None

    device = x.device
    for name, tensor in (
        ("gate", gate),
        ("q_out", q_out),
        ("scale_out", scale_out),
        *([] if positions is None else [("positions", positions)]),
        *([] if act_out is None else [("act_out", act_out)]),
        *([] if scale_rows_out is None else [("scale_rows_out", scale_rows_out)]),
    ):
        if tensor.device != device:
            raise ValueError(
                f"All tensors must be on device {device}, got {name} on {tensor.device}"
            )

    if q_out.dtype not in (torch.float8_e4m3fn, torch.uint8) or not q_out.is_contiguous():
        raise ValueError(
            f"q_out must be contiguous float8_e4m3fn or uint8, got {q_out.dtype}"
        )
    if tuple(q_out.shape) != (m, w):
        raise ValueError(f"q_out must have shape ({m}, {w}), got {tuple(q_out.shape)}")

    if scale_out.dtype not in (torch.uint8, torch.float8_e8m0fnu) or not scale_out.is_contiguous():
        raise ValueError("scale_out must be contiguous uint8 or float8_e8m0fnu")
    expected_sf_2d = fused_act_mxfp8_scale_shape(m, w, scale_layout=layout)
    expected_sf_numel = expected_sf_2d[0] * expected_sf_2d[1]
    if scale_out.ndim == 2:
        if tuple(scale_out.shape) != expected_sf_2d:
            raise ValueError(
                f"scale_out must have shape {expected_sf_2d}, got {tuple(scale_out.shape)}"
            )
    elif scale_out.ndim == 1:
        if scale_out.numel() != expected_sf_numel:
            raise ValueError(
                f"1D scale_out must have numel {expected_sf_numel}, got {scale_out.numel()}"
            )
    elif scale_out.ndim == 6 and layout == "swizzled_128x4":
        row_tiles = 0 if m == 0 else align_up(m, 128) // 128
        k_tiles = (w // 32 + 3) // 4
        expected_6d = (1, row_tiles, k_tiles, 32, 4, 4)
        if tuple(scale_out.shape) != expected_6d:
            raise ValueError(
                f"6D swizzled scale_out must have shape {expected_6d}, got {tuple(scale_out.shape)}"
            )
    else:
        raise ValueError(
            f"scale_out has unsupported shape {tuple(scale_out.shape)} for layout {layout!r}"
        )

    if act_out is not None:
        if act_out.dtype != torch.bfloat16 or not act_out.is_contiguous() or tuple(act_out.shape) != (m, w):
            raise ValueError(f"act_out must be contiguous ({m}, {w}) bfloat16")
    if scale_rows_out is not None:
        groups_k = w // 32
        if (
            scale_rows_out.dtype not in (torch.uint8, torch.float8_e8m0fnu)
            or not scale_rows_out.is_contiguous()
            or tuple(scale_rows_out.shape) not in ((m, groups_k), (1, m, groups_k))
        ):
            raise ValueError(
                f"scale_rows_out must be contiguous ({m}, {groups_k}) or (1, {m}, {groups_k}) uint8/float8_e8m0fnu"
            )

    for name, tensor in (("x", x), ("gate", gate), ("q_out", q_out)):
        if tensor.numel() > 0 and (tensor.data_ptr() % 16) != 0:
            raise ValueError(f"{name} data_ptr must be 16-byte aligned")
    if act_out is not None and act_out.numel() > 0 and (act_out.data_ptr() % 16) != 0:
        raise ValueError("act_out data_ptr must be 16-byte aligned")
    if positions is not None and positions.numel() > 0 and (positions.data_ptr() % 4) != 0:
        raise ValueError("positions data_ptr must be 4-byte aligned")
    sf_align = 16 if layout == "swizzled_128x4" else (4 if (w // 32) % 4 == 0 else 2)
    if scale_out.numel() > 0 and (scale_out.data_ptr() % sf_align) != 0:
        raise ValueError(f"scale_out data_ptr must be {sf_align}-byte aligned")
    if scale_rows_out is not None and scale_rows_out.numel() > 0:
        sr_align = 4 if (w // 32) % 4 == 0 else 2
        if (scale_rows_out.data_ptr() % sr_align) != 0:
            raise ValueError(f"scale_rows_out data_ptr must be {sr_align}-byte aligned")

    input_spans = [("x", _strided_2d_span_bytes(x)), ("gate", _strided_2d_span_bytes(gate))]
    if positions is not None:
        input_spans.append(("positions", _contiguous_span_bytes(positions)))
    outputs: list[tuple[str, torch.Tensor]] = [("q_out", q_out), ("scale_out", scale_out)]
    if act_out is not None:
        outputs.append(("act_out", act_out))
    if scale_rows_out is not None:
        outputs.append(("scale_rows_out", scale_rows_out))
    for idx_a, (name_a, t_a) in enumerate(outputs):
        rng_a = _contiguous_span_bytes(t_a)
        for in_name, in_rng in input_spans:
            if _ranges_overlap(rng_a, in_rng):
                raise ValueError(f"Output buffer {name_a} must not alias input buffer {in_name}")
        for name_b, t_b in outputs[idx_a + 1 :]:
            if _ranges_overlap(rng_a, _contiguous_span_bytes(t_b)):
                raise ValueError(f"Output buffers {name_a} and {name_b} must not alias")

    if compiled is not None:
        if max_m is not None and max_m != compiled.max_m:
            raise ValueError(f"max_m={max_m} does not match compiled.max_m={compiled.max_m}")
        if compiled.width != w:
            raise ValueError(f"compiled width={compiled.width} != {w}")
        if m > compiled.max_m:
            raise ValueError(f"runtime m={m} exceeds compiled max_m={compiled.max_m}")
        if (
            compiled.scale_layout != layout
            or compiled.pos_dtype != ptype
            or compiled.emit_act != emit_act
            or compiled.emit_scale_rows != emit_scale_rows
            or compiled.fast_math != bool(fast_math)
            or compiled.use_pdl != bool(use_pdl)
        ):
            raise ValueError("compiled bundle mode flags do not match launch arguments")
        if device.type == "cuda" and (
            device.index is not None and compiled.device_ordinal != int(device.index)
        ):
            raise ValueError(
                f"compiled bundle device_ordinal={compiled.device_ordinal} != {device.index}"
            )

    if max_m is not None and max_m < m:
        raise ValueError(f"max_m={max_m} must be >= runtime m={m}")
    if m == 0:
        return
    if device.type != "cuda":
        raise ValueError(f"launch_fused_sigmoid_mul_mxfp8 requires CUDA tensors, got {device}")

    dev_ord = int(device.index) if device.index is not None else int(torch.cuda.current_device())
    _check_blackwell_capability(dev_ord)

    if compiled is None:
        compiled = compile_fused_sigmoid_mul_mxfp8(
            max_m=m if max_m is None else int(max_m),
            width=w,
            scale_layout=layout,
            pos_dtype=ptype,
            emit_act=emit_act,
            emit_scale_rows=emit_scale_rows,
            fast_math=fast_math,
            use_pdl=use_pdl,
            device_ordinal=dev_ord,
        )

    c_kernel = compiled._kernels[0]
    if _is_unresolved_deferred_kernel(c_kernel):
        with torch.cuda.device(dev_ord):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "launch_fused_sigmoid_mul_mxfp8 cannot lazily resolve a "
                    "DeferredCuTeKernel during CUDA graph capture; materialize first"
                )

    pos_ptr = _ptr_gmem(positions, Uint8, align=4) if positions is not None else _ptr_gmem(x, Uint8, align=4)
    act_ptr = _ptr_gmem(act_out, BFloat16) if act_out is not None else _ptr_gmem(x, BFloat16)
    sf_ptr = _ptr_gmem(scale_out, Uint8, align=16 if layout == "swizzled_128x4" else 2)
    sr_ptr = (
        _ptr_gmem(scale_rows_out, Uint8, align=2)
        if scale_rows_out is not None
        else _ptr_gmem(scale_out, Uint8, align=2)
    )
    runtime_rows_padded = align_up(m, 128) if layout == "swizzled_128x4" else m
    runtime_grid_x = min(runtime_rows_padded, FUSED_ACT_MXFP8_MAX_GRID_CTAS)

    with torch.cuda.device(dev_ord):
        run_compiled(
            c_kernel,
            (
                _ptr_gmem(x, BFloat16),
                _ptr_gmem(gate, BFloat16),
                pos_ptr,
                act_ptr,
                _ptr_gmem(q_out, Uint8),
                sf_ptr,
                sr_ptr,
                Int64(int(x.stride(0)) * 2),
                Int64(int(gate.stride(0)) * 2),
                Float32(min_amax_f),
                Int32(m),
                Int32(runtime_rows_padded),
                Int32(runtime_grid_x),
                current_cuda_stream(),
            ),
        )


@dataclass(frozen=True, kw_only=True)
class FusedSigmoidMulCaps:
    device: torch.device | str
    max_m: int
    width: int
    scale_layout: str = "swizzled_128x4"
    pos_dtype: str = "none"
    emit_act: bool = False
    emit_scale_rows: bool = False
    fast_math: bool = False
    use_pdl: bool = True


@dataclass(frozen=True, kw_only=True)
class FusedSigmoidMulMxfp8Query:
    max_m: int
    width: int
    scale_layout: str
    pos_dtype: str
    emit_act: bool
    emit_scale_rows: bool
    fast_math: bool
    use_pdl: bool

    def __post_init__(self) -> None:
        if type(self.max_m) is not int or self.max_m < 1 or self.max_m > FUSED_ACT_MXFP8_MAX_M:
            raise ValueError(
                f"max_m must be an int in [1, {FUSED_ACT_MXFP8_MAX_M}], got {self.max_m!r}"
            )
        _validate_sigmoid_mul_params(
            width=self.width,
            scale_layout=self.scale_layout,
            pos_dtype=self.pos_dtype,
        )


FUSED_SIGMOID_MUL_TUNING = make_fixed_contract(
    component_id=FUSED_SIGMOID_MUL_MXFP8_COMPONENT,
    query_type=FusedSigmoidMulMxfp8Query,
    backend="cute",
)


@program_cache(scope="preparation")
def compile_fused_sigmoid_mul_plan(payload, ordinal):
    q = FusedSigmoidMulMxfp8Query(**dict(payload))
    with torch.cuda.device(ordinal):
        return compile_fused_sigmoid_mul_mxfp8(
            max_m=q.max_m,
            width=q.width,
            scale_layout=q.scale_layout,
            pos_dtype=q.pos_dtype,
            emit_act=q.emit_act,
            emit_scale_rows=q.emit_scale_rows,
            fast_math=q.fast_math,
            use_pdl=q.use_pdl,
            device_ordinal=int(ordinal),
        )


@dataclass(frozen=True)
class PreparedFusedSigmoidMulMxfp8:
    query: FusedSigmoidMulMxfp8Query
    device: torch.device
    bundle: object

    def run(
        self,
        x: torch.Tensor,
        gate: torch.Tensor,
        q_out: torch.Tensor,
        scale_out: torch.Tensor,
        *,
        positions: torch.Tensor | None = None,
        act_out: torch.Tensor | None = None,
        scale_rows_out: torch.Tensor | None = None,
        min_amax: float = 0.0,
    ) -> None:
        q = self.query
        launch_fused_sigmoid_mul_mxfp8(
            x=x,
            gate=gate,
            q_out=q_out,
            scale_out=scale_out,
            positions=positions,
            act_out=act_out,
            scale_rows_out=scale_rows_out,
            scale_layout=q.scale_layout,
            min_amax=min_amax,
            fast_math=q.fast_math,
            use_pdl=q.use_pdl,
            max_m=q.max_m,
            compiled=self.bundle,
        )


@torch.library.custom_op(
    "b12x::fused_sigmoid_mul_mxfp8",
    mutates_args=("q_out", "scale_out", "act_out", "scale_rows_out"),
)
def fused_sigmoid_mul_mxfp8_op(
    plan_handle: int,
    x: torch.Tensor,
    gate: torch.Tensor,
    q_out: torch.Tensor,
    scale_out: torch.Tensor,
    positions: torch.Tensor | None,
    act_out: torch.Tensor | None,
    scale_rows_out: torch.Tensor | None,
    min_amax: float,
) -> None:
    plan = plan_from_handle(plan_handle)
    require_prepared(plan, FUSED_SIGMOID_MUL_MXFP8_COMPONENT, x.device).run(
        x,
        gate,
        q_out,
        scale_out,
        positions=positions,
        act_out=act_out,
        scale_rows_out=scale_rows_out,
        min_amax=min_amax,
    )


@fused_sigmoid_mul_mxfp8_op.register_fake
def _fused_sigmoid_mul_mxfp8_fake(
    plan_handle: int,
    x: torch.Tensor,
    gate: torch.Tensor,
    q_out: torch.Tensor,
    scale_out: torch.Tensor,
    positions: torch.Tensor | None,
    act_out: torch.Tensor | None,
    scale_rows_out: torch.Tensor | None,
    min_amax: float,
) -> None:
    pass


def plan_fused_sigmoid_mul(
    caps: FusedSigmoidMulCaps, *, invocation=None, override=None
) -> Plan:
    if not isinstance(caps, FusedSigmoidMulCaps):
        raise TypeError("caps must be quantization.mxfp8.FusedSigmoidMulCaps")
    if invocation:
        raise ValueError("fused_sigmoid_mul_mxfp8 declarations carry no invocation metadata")
    w, layout, ptype = _validate_sigmoid_mul_params(
        width=caps.width,
        scale_layout=caps.scale_layout,
        pos_dtype=caps.pos_dtype,
    )
    query = FusedSigmoidMulMxfp8Query(
        max_m=caps.max_m,
        width=w,
        scale_layout=layout,
        pos_dtype=ptype,
        emit_act=bool(caps.emit_act),
        emit_scale_rows=bool(caps.emit_scale_rows),
        fast_math=bool(caps.fast_math),
        use_pdl=bool(caps.use_pdl),
    )
    device = torch.device(caps.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())

    def jobs(config, detected):
        return (
            CompileJob.create(
                "b12x.quantization.mxfp8._fused_sigmoid_mul_mxfp8:compile_fused_sigmoid_mul_plan",
                FUSED_SIGMOID_MUL_TUNING.encode_query(query),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def materialize(selection, detected):
        bundle = compile_fused_sigmoid_mul_plan(
            FUSED_SIGMOID_MUL_TUNING.encode_query(query), detected.ordinal
        )
        load_programs(bundle)
        cuda_device = torch.device("cuda", detected.ordinal)
        return attach_programs(
            PreparedFusedSigmoidMulMxfp8(query, cuda_device, bundle),
            bundle,
        )

    return Plan(
        contract=FUSED_SIGMOID_MUL_TUNING,
        query=query,
        invocation=FrozenMapping(),
        override=override,
        _device=device,
        _compile_jobs=jobs,
        _memory_requirements=lambda config, detected: MemoryRequirements(),
        _materialize=materialize,
    )


def run_fused_sigmoid_mul(
    *,
    plan: Plan,
    x: torch.Tensor,
    gate: torch.Tensor,
    q_out: torch.Tensor,
    scale_out: torch.Tensor,
    positions: torch.Tensor | None = None,
    act_out: torch.Tensor | None = None,
    scale_rows_out: torch.Tensor | None = None,
    min_amax: float = 0.0,
) -> None:
    fused_sigmoid_mul_mxfp8_op(
        plan.handle,
        x,
        gate,
        q_out,
        scale_out,
        positions,
        act_out,
        scale_rows_out,
        float(min_amax),
    )


__all__ = [
    "FUSED_SIGMOID_MUL_MXFP8_COMPONENT",
    "FUSED_SIGMOID_MUL_POS_DTYPES",
    "FusedSigmoidMulCaps",
    "FusedSigmoidMulMxfp8Kernel",
    "FusedSigmoidMulMxfp8Query",
    "PreparedFusedSigmoidMulMxfp8",
    "clear_fused_sigmoid_mul_mxfp8_cache",
    "compile_fused_sigmoid_mul_mxfp8",
    "launch_fused_sigmoid_mul_mxfp8",
    "plan_fused_sigmoid_mul",
    "run_fused_sigmoid_mul",
]
