"""SM120 CuTe-DSL kernels for chunked WY Gated DeltaProduct (GDP) prefill.

Three compiled kernels execute sequentially on the caller's stream per invocation:

- ``_PrologueKernel`` (1 CTA): builds banded 16-token chunk tile tables and
  window boundaries from device ``cu_seqlens`` and ``num_seqs`` with zero host sync.
- ``_PrepareKernel`` (grid ``(heads, window_tiles)``): L2-normalizes 16-token Q
  and ``16 * H``-substep K tiles, computes strictly FP32 per-token decays and
  post-sigmoid beta, computes block-16 ``K @ K^T`` and ``Q @ K^T`` on tensor
  cores, and computes the exact FP32 block-16 triangular inverse
  ``A = (I + L)^{-1}``.
- ``_RecurrenceKernel`` (grid ``(heads * (64 // v_split), recurrence_rows)``):
  walks each sequence's tiles with the FP32 master state ``S [64, 128]`` and
  its BF16 shadow resident in registers, streaming prepared tiles through a
  multi-stage TMA/cp.async shared-memory pipeline.
"""

from __future__ import annotations

from collections.abc import Callable

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Boolean, Float32, Int32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.intrinsics.atomics import ld_shared_f32, ld_shared_v4_f32
from b12x._lib.intrinsics.math import cvt_f32_to_bf16_bits, rcp_approx_ftz
from b12x._lib.intrinsics.memory import (
    cp_async_bulk_g2s_mbar,
    ld_global_nc_v2_u32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x4_b16,
    ldmatrix_m8n8x4_trans_b16,
    shared_ptr_to_u32,
    st_global_cs_v4_u32,
    st_global_u32,
    st_global_v2_f32,
    st_global_v2_u32,
    st_global_v4_u32,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.intrinsics.packed import pack_f32x2_to_bfloat2
from b12x._lib.intrinsics.reduction import warp_reduce
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr

from ._tuning import (
    CHUNK_TOKENS,
    CONV_STATE_LENGTH,
    KEY_HEAD_DIM,
    RecordLayout,
    VALUE_HEAD_DIM,
)

_PROLOGUE_THREADS = 256
_PREPARE_THREADS = 128
_COMMIT_CONV_THREADS = 128

_PROLOGUE_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
_PREPARE_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
_RECURRENCE_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
_COMMIT_CONV_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
register_program_cache(_PROLOGUE_CACHE)
register_program_cache(_PREPARE_CACHE)
register_program_cache(_RECURRENCE_CACHE)
register_program_cache(_COMMIT_CONV_CACHE)


def _add(left: Float32, right: Float32) -> Float32:
    return left + right


def _pdl_enabled(ordinal: int) -> bool:
    return sm120_consumer_pdl_enabled(
        ordinal, env_var="B12X_GDP_PREFILL_PDL", default=True
    )


def _swiz16(row: Int32, col: Int32) -> Int32:
    """Bank-conflict-free bijection for 16x16 FP32 shared tiles."""
    mask = ((row >> Int32(1)) & Int32(1)) | (((row >> Int32(2)) & Int32(1)) << Int32(3))
    return row * Int32(16) + (col ^ mask)


@dsl_user_op
def _cp_async_16_zfill(
    smem_addr: Int32, gmem_addr: Int64, src_bytes: Int32, *, loc=None, ip=None
):
    """16-byte ``cp.async.cg`` that zero-fills bytes past ``src_bytes``."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global [$0], [$1], 16, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_mbarrier_arrive_noinc(mbar_addr: Int32, *, loc=None, ip=None):
    """Arrive on ``mbar`` once prior cp.async transfers of this thread complete."""
    llvm.inline_asm(
        None,
        [Int32(mbar_addr).ir_value(loc=loc, ip=ip)],
        "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [$0];",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_v2_f32(
    smem_addr: Int32, *, loc=None, ip=None
) -> tuple[Float32, Float32]:
    """Load two consecutive FP32 values from shared memory."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v2.f32 {$0, $1}, [$2];",
        "=f,=f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _bf16x2_to_f32x2(packed: Uint32, *, loc=None, ip=None) -> tuple[Float32, Float32]:
    """Unpack packed bf16x2 into (low, high) FP32 values."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(packed).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 t; shl.b32 t, $2, 16; mov.b32 $0, t; and.b32 t, $2, 0xffff0000; mov.b32 $1, t; }",
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _stmatrix_x4_trans(
    smem_addr: Int32,
    r0: Uint32,
    r1: Uint32,
    r2: Uint32,
    r3: Uint32,
    *,
    loc=None,
    ip=None,
):
    """``stmatrix.sync.aligned.m8n8.x4.trans.shared.b16``."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Uint32(r0).ir_value(loc=loc, ip=ip),
            Uint32(r1).ir_value(loc=loc, ip=ip),
            Uint32(r2).ir_value(loc=loc, ip=ip),
            Uint32(r3).ir_value(loc=loc, ip=ip),
        ],
        "stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ex2_approx_ftz(a: Float32, *, loc=None, ip=None) -> Float32:
    """Fast base-2 exponential using PTX ``ex2.approx.ftz.f32``."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _fast_silu(x: Float32) -> Float32:
    """Fast-SFU SiLU ``x / (1 + exp(-x))`` using ``ex2.approx.ftz`` and ``rcp.approx.ftz``."""
    e_neg = _ex2_approx_ftz(-x * Float32(1.4426950408889634))
    return x * rcp_approx_ftz(Float32(1.0) + e_neg)


@cute.jit
def _is_null_slot(slot: Int64, has_null: bool, null_state_index: int) -> Boolean:
    result = slot < Int64(0)
    if cutlass.const_expr(has_null):
        result = result | (slot == Int64(null_state_index))
    return result


@cute.jit
def _load_conv_weights_4(
    conv_weight: cute.Pointer, ch: Int64, w_aligned: Boolean, is_bf16: bool
) -> tuple[Float32, Float32, Float32, Float32]:
    base = ch * Int64(4)
    w0 = Float32(0.0)
    w1 = Float32(0.0)
    w2 = Float32(0.0)
    w3 = Float32(0.0)
    if cutlass.const_expr(is_bf16):
        if w_aligned:
            w01, w23 = ld_global_nc_v2_u32(_pointer_address(conv_weight, base))
            w0, w1 = _bf16x2_to_f32x2(w01)
            w2, w3 = _bf16x2_to_f32x2(w23)
        else:
            w0 = Float32(conv_weight[base + Int64(0)])
            w1 = Float32(conv_weight[base + Int64(1)])
            w2 = Float32(conv_weight[base + Int64(2)])
            w3 = Float32(conv_weight[base + Int64(3)])
    else:
        w0 = Float32(conv_weight[base + Int64(0)])
        w1 = Float32(conv_weight[base + Int64(1)])
        w2 = Float32(conv_weight[base + Int64(2)])
        w3 = Float32(conv_weight[base + Int64(3)])
    return w0, w1, w2, w3


@cute.jit
def _conv4_silu(
    x0: Float32,
    x1: Float32,
    x2: Float32,
    x3: Float32,
    w0: Float32,
    w1: Float32,
    w2: Float32,
    w3: Float32,
    bias: Float32,
    has_bias: bool,
    round_before_silu: bool,
) -> Float32:
    acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3
    if cutlass.const_expr(has_bias):
        acc = acc + bias
    if cutlass.const_expr(round_before_silu):
        acc = u32_as_f32(cvt_f32_to_bf16_bits(acc) << Uint32(16))
    return _fast_silu(acc)


@dsl_user_op
def _ld_shared_bf16_as_f32(smem_addr: Int32, *, loc=None, ip=None) -> Float32:
    """Load one BF16 from shared memory at a 32-bit byte address and widen to FP32."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 h; .reg .b32 t; ld.shared.b16 h, [$1]; cvt.u32.u16 t, h; shl.b32 t, t, 16; mov.b32 $0, t; }",
            "=f,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_shared_bf16(smem_addr: Int32, value: BFloat16, *, loc=None, ip=None):
    """Store one BF16 to shared memory at a 32-bit byte address."""
    bits = llvm.bitcast(
        T.i16(), BFloat16(value).ir_value(loc=loc, ip=ip), loc=loc, ip=ip
    )
    llvm.inline_asm(
        None,
        [Int32(smem_addr).ir_value(loc=loc, ip=ip), bits],
        "st.shared.b16 [$0], $1;",
        "r,h",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_v2_f32(
    gmem_addr: Int64, *, loc=None, ip=None
) -> tuple[Float32, Float32]:
    """Load two consecutive FP32 values from global memory."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Int64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v2.f32 {$0, $1}, [$2];",
        "=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_global_cg_v2_f32(
    gmem_addr: Int64, *, loc=None, ip=None
) -> tuple[Float32, Float32]:
    """Load two consecutive FP32 values from global memory bypassing L1 (.cg)."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Int64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v2.f32 {$0, $1}, [$2];",
        "=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_global_cg_f32(gmem_addr: Int64, *, loc=None, ip=None) -> Float32:
    """Load one FP32 value from global memory bypassing L1 (.cg)."""
    result = llvm.inline_asm(
        T.f32(),
        [Int64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.f32 $0, [$1];",
        "=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(result)


@dsl_user_op
def _pointer_address(ptr: cute.Pointer, offset, *, loc=None, ip=None) -> Int64:
    """Return global byte address of ``ptr[offset]`` as Int64."""
    element = ptr + offset
    return Int64(llvm.ptrtoint(T.i64(), element.llvm_ptr, loc=loc, ip=ip))


def _numeric_type(dtype: torch.dtype) -> type[cutlass.Numeric]:
    if dtype == torch.bfloat16:
        return BFloat16
    if dtype == torch.float32:
        return Float32
    if dtype == torch.int32:
        return Int32
    if dtype == torch.int64:
        return Int64
    if dtype == torch.int8:
        return cutlass.Int8
    if dtype == torch.bool:
        return Uint8
    raise TypeError(f"unsupported GDP prefill dtype {dtype}")


def _fake_pointer(dtype: type[cutlass.Numeric]) -> cute.Pointer:
    return make_ptr(
        dtype, 16, cute.AddressSpace.gmem, assumed_align=max(1, dtype.width // 8)
    )


def _pointer(tensor: torch.Tensor, dtype: type[cutlass.Numeric]) -> cute.Pointer:
    return make_ptr(
        dtype,
        tensor.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=max(1, dtype.width // 8),
    )


def _tri_block_id(bi: int, bj: int) -> int:
    return bi * (bi + 1) // 2 + bj


class _PrologueKernel:
    """Build banded 16-token tile tables and window start metadata in one CTA."""

    def __init__(
        self,
        *,
        max_seqs: int,
        tiles_capacity: int,
        window_tiles: int,
        max_windows: int,
        use_pdl: bool = False,
    ) -> None:
        self.max_seqs = int(max_seqs)
        self.tiles_capacity = int(tiles_capacity)
        self.window_tiles = int(window_tiles)
        self.max_windows = int(max_windows)
        self.use_pdl = bool(use_pdl)
        self.band_entries = self.tiles_capacity + 2
        self.band_block = (
            self.band_entries + _PROLOGUE_THREADS - 1
        ) // _PROLOGUE_THREADS

    @cute.jit
    def __call__(
        self,
        cu_seqlens: cute.Pointer,
        num_seqs: cute.Pointer,
        band_base: cute.Pointer,
        sorted_seq: cute.Pointer,
        rank_of: cute.Pointer,
        pos_seq: cute.Pointer,
        pos_local: cute.Pointer,
        window_table: cute.Pointer,
        seq_capacity: Int32,
        stream: cuda.CUstream,
    ):
        # Prologue is the entry stage of GDP prefill and signals dependents for
        # _PrepareKernel; keep use_pdl=False on its launch so it never overlaps
        # with upstream kernels outside this operator.
        self.kernel(
            cu_seqlens,
            num_seqs,
            band_base,
            sorted_seq,
            rank_of,
            pos_seq,
            pos_local,
            window_table,
            seq_capacity,
        ).launch(
            grid=(1, 1, 1),
            block=(_PROLOGUE_THREADS, 1, 1),
            use_pdl=False,
            stream=stream,
        )

    @cute.jit
    def _exclusive_scan(
        self, values: cute.Tensor, block_sums: cute.Tensor, thread: Int32, length: Int32
    ) -> Int32:
        running = Int32(0)
        for item in cutlass.range_constexpr(self.band_block):
            index = thread * Int32(self.band_block) + Int32(item)
            if index < length:
                current = values[index]
                values[index] = running
                running += current
        block_sums[thread] = running
        cute.arch.sync_threads()
        for step in cutlass.range_constexpr(8):
            distance = Int32(1 << step)
            addend = Int32(0)
            if thread >= distance:
                addend = block_sums[thread - distance]
            cute.arch.sync_threads()
            block_sums[thread] = block_sums[thread] + addend
            cute.arch.sync_threads()
        offset = block_sums[thread] - running
        for item in cutlass.range_constexpr(self.band_block):
            index = thread * Int32(self.band_block) + Int32(item)
            if index < length:
                values[index] = values[index] + offset
        total = block_sums[Int32(_PROLOGUE_THREADS - 1)]
        cute.arch.sync_threads()
        return total

    @cute.kernel
    def kernel(
        self,
        cu_seqlens: cute.Pointer,
        num_seqs: cute.Pointer,
        band_base: cute.Pointer,
        sorted_seq: cute.Pointer,
        rank_of: cute.Pointer,
        pos_seq: cute.Pointer,
        pos_local: cute.Pointer,
        window_table: cute.Pointer,
        seq_capacity: Int32,
    ):
        thread, _, _ = cute.arch.thread_idx()
        thread = Int32(thread)
        allocator = cutlass.memory.SmemAllocator()
        counts = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.max_seqs,), stride=(1,)),
            byte_alignment=16,
        )
        hist = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.band_entries,), stride=(1,)),
            byte_alignment=16,
        )
        more = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.band_entries,), stride=(1,)),
            byte_alignment=16,
        )
        bands = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.band_entries,), stride=(1,)),
            byte_alignment=16,
        )
        cursor = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.band_entries,), stride=(1,)),
            byte_alignment=16,
        )
        block_sums = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((_PROLOGUE_THREADS + 1,), stride=(1,)),
            byte_alignment=16,
        )
        entry = thread
        while entry < Int32(self.band_entries):
            hist[entry] = Int32(0)
            cursor[entry] = Int32(0)
            entry += Int32(_PROLOGUE_THREADS)
        cute.arch.sync_threads()

        live_seqs = num_seqs[Int32(0)].to(Int32)
        bounded_seqs = cutlass.max(Int32(0), cutlass.min(live_seqs, seq_capacity))

        seq = thread
        while seq < Int32(self.max_seqs):
            count = Int32(0)
            if seq < bounded_seqs:
                start = cu_seqlens[seq].to(Int32)
                end = cu_seqlens[seq + Int32(1)].to(Int32)
                length = cutlass.max(Int32(0), end - start)
                count = cutlass.min(
                    (length + Int32(CHUNK_TOKENS - 1)) // Int32(CHUNK_TOKENS),
                    Int32(self.tiles_capacity),
                )
                cute.arch.atomic_add(hist.iterator + count, Int32(1))
            counts[seq] = count
            seq += Int32(_PROLOGUE_THREADS)
        cute.arch.sync_threads()

        self._exclusive_scan(hist, block_sums, thread, Int32(self.tiles_capacity + 1))
        entry = thread
        while entry < Int32(self.band_entries):
            value = Int32(0)
            if entry < Int32(self.tiles_capacity):
                value = bounded_seqs - hist[entry + Int32(1)]
            more[entry] = value
            bands[entry] = value
            entry += Int32(_PROLOGUE_THREADS)
        cute.arch.sync_threads()
        total_tiles = self._exclusive_scan(
            bands, block_sums, thread, Int32(self.band_entries)
        )
        entry = thread
        while entry < Int32(self.band_entries):
            band_base[entry] = bands[entry]
            entry += Int32(_PROLOGUE_THREADS)

        seq = thread
        while seq < bounded_seqs:
            count = counts[seq]
            rank = more[count] + cute.arch.atomic_add(cursor.iterator + count, Int32(1))
            rank_of[seq] = rank
            sorted_seq[rank] = seq
            seq += Int32(_PROLOGUE_THREADS)
        cute.arch.sync_threads()

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        window = thread
        while window < Int32(self.max_windows):
            window_begin = window * Int32(self.window_tiles)
            low = Int32(0)
            high = Int32(self.tiles_capacity)
            while high - low > Int32(1):
                mid = (low + high) >> Int32(1)
                if bands[mid] <= window_begin:
                    low = mid
                else:
                    high = mid
            window_table[window * Int32(2)] = low
            window_table[window * Int32(2) + Int32(1)] = window_begin - bands[low]
            window += Int32(_PROLOGUE_THREADS)

        bounded_tiles = cutlass.min(total_tiles, Int32(self.tiles_capacity))
        tile = thread
        while tile < bounded_tiles:
            low = Int32(0)
            high = Int32(self.tiles_capacity)
            while high - low > Int32(1):
                mid = (low + high) >> Int32(1)
                if bands[mid] <= tile:
                    low = mid
                else:
                    high = mid
            pos_seq[tile] = sorted_seq[tile - bands[low]]
            pos_local[tile] = low
            tile += Int32(_PROLOGUE_THREADS)
        tile = bounded_tiles + thread
        while tile < Int32(self.tiles_capacity):
            pos_seq[tile] = Int32(-1)
            tile += Int32(_PROLOGUE_THREADS)


class _PrepareKernel:
    """Per ``(tile, head)``: L2-norm Q/K, FP32 gates, tensor-core L/Mqk, FP32 WY inverse."""

    def __init__(
        self,
        *,
        heads: int,
        num_householder: int,
        tiles_capacity: int,
        window_tiles: int,
        qk_l2norm: bool,
        fused_gate: bool,
        use_pdl: bool = False,
        fuse_short_conv: bool = False,
        has_conv_bias: bool = False,
        conv_weight_is_bf16: bool = True,
        conv_round_before_silu: bool = False,
        null_state_index: int | None = None,
    ) -> None:
        self.heads = int(heads)
        self.num_householder = int(num_householder)
        self.rec = RecordLayout.for_householder(self.num_householder)
        self.tiles_capacity = int(tiles_capacity)
        self.window_tiles = int(window_tiles)
        if not 1 <= self.window_tiles <= 65535:
            raise ValueError(
                f"GDP prefill prepare grid.y requires 1 <= window_tiles <= 65535, got {self.window_tiles}"
            )
        self.qk_l2norm = bool(qk_l2norm)
        self.fused_gate = bool(fused_gate)
        self.use_pdl = bool(use_pdl)
        self.fuse_short_conv = bool(fuse_short_conv)
        self.has_conv_bias = bool(has_conv_bias)
        self.conv_weight_is_bf16 = bool(conv_weight_is_bf16)
        self.conv_round_before_silu = bool(conv_round_before_silu)
        self.has_null = null_state_index is not None
        self.null_state_index = 0 if null_state_index is None else int(null_state_index)
        # Compile-time list of (is_mqk, blk_i, blk_j) tensor-core 16x16x128 blocks.
        tasks: list[tuple[bool, int, int]] = []
        for bi in range(self.num_householder):
            for bj in range(bi + 1):
                tasks.append((False, bi, bj))
        for bj in range(self.num_householder):
            tasks.append((True, 0, bj))
        self.mma_tasks = tuple(tasks)

    @cute.jit
    def _compute_gates(
        self,
        tid: Int32,
        rows: Int32,
        start: Int32,
        head: Int32,
        a: cute.Pointer,
        b: cute.Pointer,
        A_log: cute.Pointer,
        dt_bias: cute.Pointer,
        a_tok_stride: Int64,
        b_tok_stride: Int64,
        has_lower_bound: Int32,
        decay_lower_bound: Float32,
        s_g: cute.Tensor,
        s_beta: cute.Tensor,
        ws_f32: cute.Pointer,
        rec_f32: Int64,
    ):
        H = self.num_householder
        M = CHUNK_TOKENS * H
        if tid < Int32(CHUNK_TOKENS):
            g_val = Float32(0.0)
            if tid < rows:
                raw_a = Float32(
                    a[(start + tid).to(Int64) * a_tok_stride + head.to(Int64)]
                )
                if cutlass.const_expr(self.fused_gate):
                    rate = cute.math.exp(Float32(A_log[head]), fastmath=False)
                    x = raw_a + Float32(dt_bias[head])
                    sp = x
                    if x <= Float32(20.0):
                        sp = cute.math.log1p(
                            cute.math.exp(x, fastmath=False), fastmath=False
                        )
                    g_val = -rate * sp
                else:
                    g_val = raw_a
                if has_lower_bound != Int32(0):
                    g_val = cutlass.max(g_val, decay_lower_bound)
            s_g[tid] = g_val

        if tid < Int32(M):
            tok_rel = tid // Int32(H)
            h_idx = tid % Int32(H)
            beta_val = Float32(0.0)
            if tok_rel < rows:
                raw_b = Float32(
                    b[
                        (start + tok_rel).to(Int64) * b_tok_stride
                        + (head * Int32(H) + h_idx).to(Int64)
                    ]
                )
                if cutlass.const_expr(self.fused_gate):
                    beta_val = Float32(1.0) / (
                        Float32(1.0) + cute.math.exp(-raw_b, fastmath=False)
                    )
                else:
                    beta_val = raw_b
            s_beta[tid] = beta_val
            ws_f32[rec_f32 + Int64(self.rec.beta // 4) + tid.to(Int64)] = beta_val

    @cute.jit
    def _stage_qk_fused_conv(
        self,
        tid: Int32,
        head: Int32,
        seq: Int32,
        local: Int32,
        seq_start: Int32,
        start: Int32,
        end: Int32,
        rows: Int32,
        q: cute.Pointer,
        k: cute.Pointer,
        a: cute.Pointer,
        b: cute.Pointer,
        A_log: cute.Pointer,
        dt_bias: cute.Pointer,
        q_tok_stride: Int64,
        k_tok_stride: Int64,
        a_tok_stride: Int64,
        b_tok_stride: Int64,
        q_aligned: Boolean,
        k_aligned: Boolean,
        has_lower_bound: Int32,
        decay_lower_bound: Float32,
        conv_weight: cute.Pointer,
        conv_bias: cute.Pointer,
        conv_state: cute.Pointer,
        conv_state_indices: cute.Pointer,
        conv_state_is_fresh: cute.Pointer,
        conv_state_slot_stride: Int64,
        conv_state_ch_stride: Int64,
        conv_idx_stride: Int64,
        conv_fresh_stride: Int64,
        s_raw: cute.Tensor,
        s_L: cute.Tensor,
        s_g: cute.Tensor,
        s_beta: cute.Tensor,
        ws_f32: cute.Pointer,
        rec_f32: Int64,
    ):
        # Zero-extra-SMEM fused causal 4-tap short_conv + fast-SFU SiLU for Q and K:
        # alias the 19x128 BF16 (4,864 B) staging window onto dead s_L (6,144 B for H=3)
        # one kind at a time, overlapping 64-bit conv_w loads with cp.async.16.
        H = self.num_householder
        s_in = cute.make_tensor(
            cute.recast_ptr(s_L.iterator, dtype=BFloat16),
            cute.make_layout((19 * KEY_HEAD_DIM,), stride=(1,)),
        )
        in_addr = shared_ptr_to_u32(s_L.iterator)
        conv_slot = Int64(conv_state_indices[seq.to(Int64) * conv_idx_stride])
        is_fresh = conv_state_is_fresh[seq.to(Int64) * conv_fresh_stride].to(
            Int32
        ) != Int32(0)
        use_hist = (
            not _is_null_slot(conv_slot, self.has_null, self.null_state_index)
        ) & (not is_fresh)
        st_slot_base = conv_slot * conv_state_slot_stride
        q_dim_i64 = Int64(self.heads * KEY_HEAD_DIM)
        w_aligned = (Int64(conv_weight.toint()) & Int64(7)) == Int64(0)
        col_chunk_tid = tid >> Int32(3)
        col_in_chunk_tid = tid & Int32(7)
        seq_len_i32 = cutlass.max(end - seq_start, Int32(1))

        for kind in cutlass.range_constexpr(1 + H):
            is_q = kind == 0
            h_idx = 0 if is_q else kind - 1
            src_ptr = q if is_q else k
            src_tok_stride = q_tok_stride if is_q else k_tok_stride
            src_aligned = q_aligned if is_q else k_aligned
            if cutlass.const_expr(is_q):
                src_head_off = head.to(Int64) * Int64(KEY_HEAD_DIM)
                kind_ch_base = src_head_off
            else:
                src_head_off = (head * Int32(H) + Int32(h_idx)).to(Int64) * Int64(
                    KEY_HEAD_DIM
                )
                kind_ch_base = q_dim_i64 + src_head_off

            for item in cutlass.range_constexpr(3):
                chunk = tid + Int32(item * _PREPARE_THREADS)
                if chunk < Int32(19 * 16):
                    r = chunk // Int32(16)
                    cc = chunk % Int32(16)
                    tok_in_seq = local * Int32(CHUNK_TOKENS) + r - Int32(3)
                    dst_byte = in_addr + chunk * Int32(16)
                    if tok_in_seq >= Int32(0):
                        is_live = (r - Int32(3)) < rows
                        live_tok = seq_start + cutlass.min(
                            tok_in_seq, seq_len_i32 - Int32(1)
                        )
                        if src_aligned:
                            src_bytes = Int32(16)
                            if not is_live:
                                src_bytes = Int32(0)
                            _cp_async_16_zfill(
                                dst_byte,
                                _pointer_address(
                                    src_ptr,
                                    live_tok.to(Int64) * src_tok_stride
                                    + src_head_off
                                    + (cc * Int32(8)).to(Int64),
                                ),
                                src_bytes,
                            )
                        else:
                            for e in cutlass.range_constexpr(8):
                                val = BFloat16(0.0)
                                if is_live:
                                    val = BFloat16(
                                        src_ptr[
                                            live_tok.to(Int64) * src_tok_stride
                                            + src_head_off
                                            + (cc * Int32(8) + Int32(e)).to(Int64)
                                        ]
                                    )
                                s_in[chunk * Int32(8) + Int32(e)] = val
                    elif use_hist:
                        for e in cutlass.range_constexpr(8):
                            ch_e = kind_ch_base + (cc * Int32(8) + Int32(e)).to(Int64)
                            s_in[chunk * Int32(8) + Int32(e)] = BFloat16(
                                conv_state[
                                    st_slot_base
                                    + ch_e * conv_state_ch_stride
                                    + r.to(Int64)
                                ]
                            )
                    else:
                        st_shared_v4_u32(
                            dst_byte, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        )

            cute.arch.cp_async_commit_group()

            my_ch = kind_ch_base + tid.to(Int64)
            w0, w1, w2, w3 = _load_conv_weights_4(
                conv_weight, my_ch, w_aligned, self.conv_weight_is_bf16
            )
            bias_val = Float32(0.0)
            if cutlass.const_expr(self.has_conv_bias):
                bias_val = Float32(conv_bias[my_ch])

            if cutlass.const_expr(is_q):
                self._compute_gates(
                    tid,
                    rows,
                    start,
                    head,
                    a,
                    b,
                    A_log,
                    dt_bias,
                    a_tok_stride,
                    b_tok_stride,
                    has_lower_bound,
                    decay_lower_bound,
                    s_g,
                    s_beta,
                    ws_f32,
                    rec_f32,
                )

            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            x0 = _ld_shared_bf16_as_f32(in_addr + tid * Int32(2))
            x1 = _ld_shared_bf16_as_f32(
                in_addr + (Int32(KEY_HEAD_DIM) + tid) * Int32(2)
            )
            x2 = _ld_shared_bf16_as_f32(
                in_addr + (Int32(2 * KEY_HEAD_DIM) + tid) * Int32(2)
            )
            for t in cutlass.range_constexpr(CHUNK_TOKENS):
                x3 = _ld_shared_bf16_as_f32(
                    in_addr + (Int32((t + 3) * KEY_HEAD_DIM) + tid) * Int32(2)
                )
                out_val = _conv4_silu(
                    x0,
                    x1,
                    x2,
                    x3,
                    w0,
                    w1,
                    w2,
                    w3,
                    bias_val,
                    self.has_conv_bias,
                    self.conv_round_before_silu,
                )
                if Int32(t) >= rows:
                    out_val = Float32(0.0)
                if cutlass.const_expr(is_q):
                    swiz_c = col_chunk_tid ^ Int32(t & 7)
                    dst_off = (Int32(t * 16) + swiz_c) * Int32(8) + col_in_chunk_tid
                else:
                    sub_k = t * H + h_idx
                    blk_k = sub_k // CHUNK_TOKENS
                    r_k = sub_k % CHUNK_TOKENS
                    swiz_c = col_chunk_tid ^ Int32(r_k & 7)
                    dst_off = (Int32((1 + blk_k) * 256 + r_k * 16) + swiz_c) * Int32(
                        8
                    ) + col_in_chunk_tid
                s_raw[dst_off] = BFloat16(out_val)
                x0, x1, x2 = x1, x2, x3
            cute.arch.sync_threads()

    @cute.jit
    def _stage_qk_unfused(
        self,
        tid: Int32,
        head: Int32,
        start: Int32,
        rows: Int32,
        q: cute.Pointer,
        k: cute.Pointer,
        a: cute.Pointer,
        b: cute.Pointer,
        A_log: cute.Pointer,
        dt_bias: cute.Pointer,
        q_tok_stride: Int64,
        k_tok_stride: Int64,
        a_tok_stride: Int64,
        b_tok_stride: Int64,
        q_aligned: Boolean,
        k_aligned: Boolean,
        has_lower_bound: Int32,
        decay_lower_bound: Float32,
        s_raw: cute.Tensor,
        raw_addr: Int32,
        s_g: cute.Tensor,
        s_beta: cute.Tensor,
        ws_f32: cute.Pointer,
        rec_f32: Int64,
    ):
        H = self.num_householder
        # Stage Q (16 x 128) into s_raw[0 : 2048], XOR-swizzled by row & 7.
        q_head_off = head.to(Int64) * Int64(KEY_HEAD_DIM)
        for item in cutlass.range_constexpr(2):
            chunk = tid + Int32(item * _PREPARE_THREADS)
            row = chunk // Int32(16)
            col_chunk = chunk % Int32(16)
            live_row = cutlass.min(row, cutlass.max(rows - Int32(1), Int32(0)))
            swiz = row * Int32(16) + (col_chunk ^ (row & Int32(7)))
            if q_aligned:
                src_bytes = Int32(16)
                if row >= rows:
                    src_bytes = Int32(0)
                _cp_async_16_zfill(
                    raw_addr + swiz * Int32(16),
                    _pointer_address(
                        q,
                        (start + live_row).to(Int64) * q_tok_stride
                        + q_head_off
                        + (col_chunk * Int32(8)).to(Int64),
                    ),
                    src_bytes,
                )
            else:
                for e in cutlass.range_constexpr(8):
                    val = BFloat16(0.0)
                    if row < rows:
                        val = BFloat16(
                            q[
                                (start + row).to(Int64) * q_tok_stride
                                + q_head_off
                                + (col_chunk * Int32(8) + Int32(e)).to(Int64)
                            ]
                        )
                    s_raw[swiz * Int32(8) + Int32(e)] = val

        # Stage K (16*H x 128) into s_raw[2048 : (1+H)*2048], block-swizzled by r & 7.
        for item in cutlass.range_constexpr(2 * H):
            chunk = tid + Int32(item * _PREPARE_THREADS)
            blk = chunk // Int32(256)
            lchunk = chunk % Int32(256)
            r = lchunk // Int32(16)
            col_chunk = lchunk % Int32(16)
            sub = blk * Int32(16) + r
            tok_rel = sub // Int32(H)
            h_idx = sub % Int32(H)
            live_t = cutlass.min(tok_rel, cutlass.max(rows - Int32(1), Int32(0)))
            swiz = (
                (Int32(1) + blk) * Int32(256)
                + r * Int32(16)
                + (col_chunk ^ (r & Int32(7)))
            )
            kh_off = (head * Int32(H) + h_idx).to(Int64) * Int64(KEY_HEAD_DIM)
            if k_aligned:
                src_bytes = Int32(16)
                if tok_rel >= rows:
                    src_bytes = Int32(0)
                _cp_async_16_zfill(
                    raw_addr + swiz * Int32(16),
                    _pointer_address(
                        k,
                        (start + live_t).to(Int64) * k_tok_stride
                        + kh_off
                        + (col_chunk * Int32(8)).to(Int64),
                    ),
                    src_bytes,
                )
            else:
                for e in cutlass.range_constexpr(8):
                    val = BFloat16(0.0)
                    if tok_rel < rows:
                        val = BFloat16(
                            k[
                                (start + tok_rel).to(Int64) * k_tok_stride
                                + kh_off
                                + (col_chunk * Int32(8) + Int32(e)).to(Int64)
                            ]
                        )
                    s_raw[swiz * Int32(8) + Int32(e)] = val

        cute.arch.cp_async_commit_group()

        # Compute FP32 per-token log-decays and strictly FP32 post-sigmoid beta
        # while cp.async transfers Q and K.
        self._compute_gates(
            tid,
            rows,
            start,
            head,
            a,
            b,
            A_log,
            dt_bias,
            a_tok_stride,
            b_tok_stride,
            has_lower_bound,
            decay_lower_bound,
            s_g,
            s_beta,
            ws_f32,
            rec_f32,
        )

        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

    @cute.jit
    def __call__(
        self,
        q: cute.Pointer,
        k: cute.Pointer,
        a: cute.Pointer,
        b: cute.Pointer,
        A_log: cute.Pointer,
        dt_bias: cute.Pointer,
        cu_seqlens: cute.Pointer,
        pos_seq: cute.Pointer,
        pos_local: cute.Pointer,
        ws_bf16: cute.Pointer,
        ws_f32: cute.Pointer,
        conv_weight: cute.Pointer,
        conv_bias: cute.Pointer,
        conv_state: cute.Pointer,
        conv_state_indices: cute.Pointer,
        conv_state_is_fresh: cute.Pointer,
        q_tok_stride: Int64,
        k_tok_stride: Int64,
        a_tok_stride: Int64,
        b_tok_stride: Int64,
        conv_state_slot_stride: Int64,
        conv_state_ch_stride: Int64,
        conv_idx_stride: Int64,
        conv_fresh_stride: Int64,
        scale: Float32,
        eps: Float32,
        has_lower_bound: Int32,
        decay_lower_bound: Float32,
        window: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            q,
            k,
            a,
            b,
            A_log,
            dt_bias,
            cu_seqlens,
            pos_seq,
            pos_local,
            ws_bf16,
            ws_f32,
            conv_weight,
            conv_bias,
            conv_state,
            conv_state_indices,
            conv_state_is_fresh,
            q_tok_stride,
            k_tok_stride,
            a_tok_stride,
            b_tok_stride,
            conv_state_slot_stride,
            conv_state_ch_stride,
            conv_idx_stride,
            conv_fresh_stride,
            scale,
            eps,
            has_lower_bound,
            decay_lower_bound,
            window,
        ).launch(
            grid=(self.heads, self.window_tiles, 1),
            block=(_PREPARE_THREADS, 1, 1),
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q: cute.Pointer,
        k: cute.Pointer,
        a: cute.Pointer,
        b: cute.Pointer,
        A_log: cute.Pointer,
        dt_bias: cute.Pointer,
        cu_seqlens: cute.Pointer,
        pos_seq: cute.Pointer,
        pos_local: cute.Pointer,
        ws_bf16: cute.Pointer,
        ws_f32: cute.Pointer,
        conv_weight: cute.Pointer,
        conv_bias: cute.Pointer,
        conv_state: cute.Pointer,
        conv_state_indices: cute.Pointer,
        conv_state_is_fresh: cute.Pointer,
        q_tok_stride: Int64,
        k_tok_stride: Int64,
        a_tok_stride: Int64,
        b_tok_stride: Int64,
        conv_state_slot_stride: Int64,
        conv_state_ch_stride: Int64,
        conv_idx_stride: Int64,
        conv_fresh_stride: Int64,
        scale: Float32,
        eps: Float32,
        has_lower_bound: Int32,
        decay_lower_bound: Float32,
        window: Int32,
    ):
        head, local_tile, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        head = Int32(head)
        local_tile = Int32(local_tile)
        tid = Int32(tid)
        tile = window * Int32(self.window_tiles) + local_tile
        warp = tid // Int32(32)
        lane = tid % Int32(32)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        seq = Int32(-1)
        local = Int32(0)
        if tile < Int32(self.tiles_capacity):
            seq = pos_seq[tile].to(Int32)
            local = pos_local[tile].to(Int32)
        if seq >= Int32(0):
            H = self.num_householder
            M = CHUNK_TOKENS * H
            tri_blocks = self.rec.tri_blocks
            tile_elems = CHUNK_TOKENS * KEY_HEAD_DIM

            allocator = cutlass.memory.SmemAllocator()
            s_raw = allocator.allocate_tensor(
                element_type=BFloat16,
                layout=cute.make_layout(((1 + H) * tile_elems,), stride=(1,)),
                byte_alignment=128,
            )
            s_L_elems = (
                max(tri_blocks * 256, 19 * 64)
                if self.fuse_short_conv
                else tri_blocks * 256
            )
            s_L = allocator.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout((s_L_elems,), stride=(1,)),
                byte_alignment=128,
            )
            s_decay = allocator.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout((CHUNK_TOKENS * CHUNK_TOKENS,), stride=(1,)),
                byte_alignment=128,
            )
            s_g = allocator.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout((CHUNK_TOKENS,), stride=(1,)),
                byte_alignment=16,
            )
            s_lam = allocator.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout((CHUNK_TOKENS,), stride=(1,)),
                byte_alignment=16,
            )
            s_lam_r = allocator.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout((CHUNK_TOKENS,), stride=(1,)),
                byte_alignment=16,
            )
            s_beta = allocator.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout((M,), stride=(1,)),
                byte_alignment=16,
            )
            raw_addr = shared_ptr_to_u32(s_raw.iterator)

            seq_start = cu_seqlens[seq].to(Int32)
            start = seq_start + local * Int32(CHUNK_TOKENS)
            end = cu_seqlens[seq + Int32(1)].to(Int32)
            rows = cutlass.min(Int32(CHUNK_TOKENS), end - start)
            record = local_tile.to(Int64) * Int64(self.heads) + head.to(Int64)
            rec_bf16 = record * Int64(self.rec.record_bytes // 2)
            rec_f32 = record * Int64(self.rec.record_bytes // 4)

            q_base_bytes = Int64(q.toint())
            k_base_bytes = Int64(k.toint())
            q_aligned = ((q_base_bytes & Int64(15)) == Int64(0)) & (
                (q_tok_stride & Int64(7)) == Int64(0)
            )
            k_aligned = ((k_base_bytes & Int64(15)) == Int64(0)) & (
                (k_tok_stride & Int64(7)) == Int64(0)
            )

            if cutlass.const_expr(self.fuse_short_conv):
                self._stage_qk_fused_conv(
                    tid,
                    head,
                    seq,
                    local,
                    seq_start,
                    start,
                    end,
                    rows,
                    q,
                    k,
                    a,
                    b,
                    A_log,
                    dt_bias,
                    q_tok_stride,
                    k_tok_stride,
                    a_tok_stride,
                    b_tok_stride,
                    q_aligned,
                    k_aligned,
                    has_lower_bound,
                    decay_lower_bound,
                    conv_weight,
                    conv_bias,
                    conv_state,
                    conv_state_indices,
                    conv_state_is_fresh,
                    conv_state_slot_stride,
                    conv_state_ch_stride,
                    conv_idx_stride,
                    conv_fresh_stride,
                    s_raw,
                    s_L,
                    s_g,
                    s_beta,
                    ws_f32,
                    rec_f32,
                )
            else:
                self._stage_qk_unfused(
                    tid,
                    head,
                    start,
                    rows,
                    q,
                    k,
                    a,
                    b,
                    A_log,
                    dt_bias,
                    q_tok_stride,
                    k_tok_stride,
                    a_tok_stride,
                    b_tok_stride,
                    q_aligned,
                    k_aligned,
                    has_lower_bound,
                    decay_lower_bound,
                    s_raw,
                    raw_addr,
                    s_g,
                    s_beta,
                    ws_f32,
                    rec_f32,
                )

            # Compute cumulative prefix/suffix decays in FP32 (summed directly to avoid
            # cancellation under strong decay).
            if tid < Int32(CHUNK_TOKENS):
                prefix = Float32(0.0)
                suffix = Float32(0.0)
                for t in cutlass.range_constexpr(CHUNK_TOKENS):
                    if Int32(t) <= tid:
                        prefix += Float32(s_g[Int32(t)])
                    if Int32(t) > tid:
                        suffix += Float32(s_g[Int32(t)])
                lam_v = cute.math.exp(prefix, fastmath=False)
                lam_r_v = cute.math.exp(suffix, fastmath=False)
                s_lam[tid] = lam_v
                s_lam_r[tid] = lam_r_v
                ws_f32[rec_f32 + Int64(self.rec.lam_tok // 4) + tid.to(Int64)] = lam_v
                if tid == Int32(CHUNK_TOKENS - 1):
                    ws_f32[rec_f32 + Int64(self.rec.lambda_c // 4)] = lam_v

            # Precompute the 16x16 lower-triangular direct-sum FP32 decay table
            # once per CTA across all 128 threads (at most 1 exp per thread).
            decay_r0 = tid >> Int32(4)
            decay_c0 = tid & Int32(15)
            if decay_c0 == decay_r0:
                s_decay[_swiz16(decay_r0, decay_r0)] = Float32(1.0)
                diag_hi = Int32(15) - decay_r0
                s_decay[_swiz16(diag_hi, diag_hi)] = Float32(1.0)
            else:
                decay_ti = decay_r0
                decay_tj = decay_c0
                if decay_c0 > decay_r0:
                    decay_ti = Int32(15) - decay_r0
                    decay_tj = Int32(15) - decay_c0
                log_iv = Float32(0.0)
                for tau in cutlass.range_constexpr(CHUNK_TOKENS):
                    if (Int32(tau) > decay_tj) & (Int32(tau) <= decay_ti):
                        log_iv += Float32(s_g[Int32(tau)])
                s_decay[_swiz16(decay_ti, decay_tj)] = cute.math.exp(
                    log_iv, fastmath=False
                )

            # Vectorized L2-norm of Q and K inside s_raw (8 lanes/row, 2 x 16B chunks/lane)
            # fused with 128-bit workspace writeback of Q_HAT and K_HAT.
            sum_row = tid >> Int32(3)
            sum_part = tid & Int32(7)
            swiz_col0 = sum_part ^ (sum_row & Int32(7))
            row_chunk_base = sum_row * Int32(16) + swiz_col0
            ws_qhat_base = rec_bf16 + Int64(self.rec.q_hat // 2)

            for norm_blk in cutlass.range_constexpr(1 + H):
                chunk0 = Int32(norm_blk * 256) + row_chunk_base
                off0_bytes = chunk0 * Int32(16)
                off1_bytes = off0_bytes + Int32(128)
                v0, v1, v2, v3 = ld_shared_v4_u32(raw_addr + off0_bytes)
                w0, w1, w2, w3 = ld_shared_v4_u32(raw_addr + off1_bytes)
                x0, x1 = _bf16x2_to_f32x2(v0)
                x2, x3 = _bf16x2_to_f32x2(v1)
                x4, x5 = _bf16x2_to_f32x2(v2)
                x6, x7 = _bf16x2_to_f32x2(v3)
                y0, y1 = _bf16x2_to_f32x2(w0)
                y2, y3 = _bf16x2_to_f32x2(w1)
                y4, y5 = _bf16x2_to_f32x2(w2)
                y6, y7 = _bf16x2_to_f32x2(w3)
                sq = (
                    x0 * x0
                    + x1 * x1
                    + x2 * x2
                    + x3 * x3
                    + x4 * x4
                    + x5 * x5
                    + x6 * x6
                    + x7 * x7
                    + y0 * y0
                    + y1 * y1
                    + y2 * y2
                    + y3 * y3
                    + y4 * y4
                    + y5 * y5
                    + y6 * y6
                    + y7 * y7
                )
                sq = warp_reduce(sq, _add, 8)
                if cutlass.const_expr(norm_blk == 0):
                    factor = scale
                    if cutlass.const_expr(self.qk_l2norm):
                        factor = cute.math.rsqrt(sq + eps, fastmath=False) * scale
                    if sum_row >= rows:
                        factor = Float32(0.0)
                else:
                    factor = Float32(1.0)
                    if cutlass.const_expr(self.qk_l2norm):
                        factor = cute.math.rsqrt(sq + eps, fastmath=False)
                    sub = Int32((norm_blk - 1) * CHUNK_TOKENS) + sum_row
                    if sub // Int32(H) >= rows:
                        factor = Float32(0.0)
                p0 = pack_f32x2_to_bfloat2(x0 * factor, x1 * factor)
                p1 = pack_f32x2_to_bfloat2(x2 * factor, x3 * factor)
                p2 = pack_f32x2_to_bfloat2(x4 * factor, x5 * factor)
                p3 = pack_f32x2_to_bfloat2(x6 * factor, x7 * factor)
                q0 = pack_f32x2_to_bfloat2(y0 * factor, y1 * factor)
                q1 = pack_f32x2_to_bfloat2(y2 * factor, y3 * factor)
                q2 = pack_f32x2_to_bfloat2(y4 * factor, y5 * factor)
                q3 = pack_f32x2_to_bfloat2(y6 * factor, y7 * factor)
                st_shared_v4_u32(raw_addr + off0_bytes, p0, p1, p2, p3)
                st_shared_v4_u32(raw_addr + off1_bytes, q0, q1, q2, q3)
                elem0 = (chunk0 * Int32(8)).to(Int64)
                st_global_v4_u32(
                    _pointer_address(ws_bf16, ws_qhat_base + elem0), p0, p1, p2, p3
                )
                st_global_v4_u32(
                    _pointer_address(ws_bf16, ws_qhat_base + elem0 + Int64(64)),
                    q0,
                    q1,
                    q2,
                    q3,
                )

            cute.arch.sync_threads()

            # Write expanded sub-step decay arrays LAM_SUB and LAM_R_SUB.
            if tid < Int32(M):
                sub_tok = tid // Int32(H)
                ws_f32[rec_f32 + Int64(self.rec.lam_sub // 4) + tid.to(Int64)] = s_lam[
                    sub_tok
                ]
                ws_f32[rec_f32 + Int64(self.rec.lam_r_sub // 4) + tid.to(Int64)] = (
                    s_lam_r[sub_tok]
                )

            # Tensor-core Gram products: lower-triangular L blocks and causal M_qk blocks
            # distributed statically across the 4 warps.
            gid = lane >> Int32(2)
            lid = lane & Int32(3)
            matrix = lane >> Int32(3)
            matrix_row = lane & Int32(7)
            a_row = (matrix & Int32(1)) * Int32(8) + matrix_row
            b_row = (matrix >> Int32(1)) * Int32(8) + matrix_row
            prod = cute.make_rmem_tensor((2, 4), Float32)

            for task_id in cutlass.range_constexpr(len(self.mma_tasks)):
                is_mqk, blk_i, blk_j = self.mma_tasks[task_id]
                if warp == Int32(task_id % 4):
                    a_base = raw_addr + Int32(
                        0 if is_mqk else (1 + blk_i) * tile_elems * 2
                    )
                    b_base = raw_addr + Int32((1 + blk_j) * tile_elems * 2)
                    for half in cutlass.range_constexpr(2):
                        for item in cutlass.range_constexpr(4):
                            prod[half, item] = Float32(0.0)
                    for kb in cutlass.range_constexpr(8):
                        a_chunk = (Int32(kb * 2) + (matrix >> Int32(1))) ^ (
                            a_row & Int32(7)
                        )
                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                            a_base + a_row * Int32(256) + a_chunk * Int32(16)
                        )
                        b_chunk = (Int32(kb * 2) + (matrix & Int32(1))) ^ (
                            b_row & Int32(7)
                        )
                        b0, b1, b2, b3 = ldmatrix_m8n8x4_b16(
                            b_base + b_row * Int32(256) + b_chunk * Int32(16)
                        )
                        prod[0, 0], prod[0, 1], prod[0, 2], prod[0, 3] = (
                            bf16_mma_m16n8k16_f32(
                                prod[0, 0],
                                prod[0, 1],
                                prod[0, 2],
                                prod[0, 3],
                                a0,
                                a1,
                                a2,
                                a3,
                                b0,
                                b1,
                            )
                        )
                        prod[1, 0], prod[1, 1], prod[1, 2], prod[1, 3] = (
                            bf16_mma_m16n8k16_f32(
                                prod[1, 0],
                                prod[1, 1],
                                prod[1, 2],
                                prod[1, 3],
                                a0,
                                a1,
                                a2,
                                a3,
                                b2,
                                b3,
                            )
                        )
                    if cutlass.const_expr(is_mqk):
                        for half in cutlass.range_constexpr(2):
                            c_j0 = Int32(half * 8) + lid * Int32(2)
                            c_j1 = c_j0 + Int32(1)
                            t_j0 = (Int32(blk_j * 16) + c_j0) // Int32(H)
                            t_j1 = (Int32(blk_j * 16) + c_j1) // Int32(H)
                            for row_half in cutlass.range_constexpr(2):
                                r_i = gid + Int32(row_half * 8)
                                mqk0 = Float32(0.0)
                                if t_j0 <= r_i:
                                    mqk0 = prod[half, row_half * 2] * Float32(
                                        s_decay[_swiz16(r_i, t_j0)]
                                    )
                                mqk1 = Float32(0.0)
                                if t_j1 <= r_i:
                                    mqk1 = prod[half, row_half * 2 + 1] * Float32(
                                        s_decay[_swiz16(r_i, t_j1)]
                                    )
                                st_global_u32(
                                    _pointer_address(
                                        ws_bf16,
                                        rec_bf16
                                        + Int64(self.rec.mqk // 2 + blk_j * 256)
                                        + (r_i * Int32(16) + c_j0).to(Int64),
                                    ),
                                    pack_f32x2_to_bfloat2(mqk0, mqk1),
                                )
                    else:
                        l_blk_off = Int32(_tri_block_id(blk_i, blk_j) * 256)
                        for half in cutlass.range_constexpr(2):
                            for item in cutlass.range_constexpr(4):
                                r_i = gid + Int32((item >> 1) * 8)
                                c_j = Int32(half * 8) + lid * Int32(2) + Int32(item & 1)
                                j_sub = Int32(blk_j * 16) + c_j
                                i_sub = Int32(blk_i * 16) + r_i
                                l_val = Float32(0.0)
                                if j_sub < i_sub:
                                    t_j = j_sub // Int32(H)
                                    t_i = i_sub // Int32(H)
                                    l_val = (
                                        Float32(s_beta[i_sub])
                                        * prod[half, item]
                                        * Float32(s_decay[_swiz16(t_i, t_j)])
                                    )
                                s_L[l_blk_off + _swiz16(r_i, c_j)] = l_val

            cute.arch.sync_threads()

            # Reuse s_raw storage (dead after Gram products) for FP32 inverse A and scratch W.
            s_raw_f32_ptr = cute.recast_ptr(s_raw.iterator, dtype=Float32)
            s_A = cute.make_tensor(
                s_raw_f32_ptr,
                cute.make_layout((tri_blocks * 256,), stride=(1,)),
            )
            s_W = cute.make_tensor(
                s_raw_f32_ptr + Int32(tri_blocks * 256),
                cute.make_layout((max(1, H - 1) * 256,), stride=(1,)),
            )

            # Exact FP32 block-16 triangular inverse A = (I + L)^{-1}.
            # Step 1: invert all H diagonal 16x16 blocks in parallel across warps 0..H-1.
            a_col = cute.make_rmem_tensor((16,), Float32)
            for b_idx in cutlass.range_constexpr(H):
                if (warp == Int32(b_idx)) & (lane < Int32(16)):
                    diag_off = Int32(_tri_block_id(b_idx, b_idx) * 256)
                    for r in cutlass.range_constexpr(16):
                        val = Float32(0.0)
                        if Int32(r) == lane:
                            val = Float32(1.0)
                        elif Int32(r) > lane:
                            acc_v = Float32(0.0)
                            for m in cutlass.range_constexpr(r):
                                acc_v -= (
                                    Float32(s_L[diag_off + _swiz16(Int32(r), Int32(m))])
                                    * a_col[m]
                                )
                            val = acc_v
                        a_col[r] = val
                    for r in cutlass.range_constexpr(16):
                        s_A[diag_off + Int32(r * 16) + lane] = a_col[r]
            cute.arch.sync_threads()

            # Step 2: off-diagonal blocks A[b, c] = -A[b, b] @ (sum_{m=c}^{b-1} L[b, m] @ A[m, c]).
            # Fuse rows (row0, row0 + 8) per thread to reuse each column load of s_A and s_W.
            inv_row0 = tid >> Int32(4)
            inv_row1 = inv_row0 + Int32(8)
            inv_col = tid & Int32(15)
            idx_lo = inv_row0 * Int32(16) + inv_col
            idx_hi = inv_row1 * Int32(16) + inv_col
            for b_idx in cutlass.range_constexpr(1, H):
                for c_idx in cutlass.range_constexpr(b_idx):
                    acc_w0 = Float32(0.0)
                    acc_w1 = Float32(0.0)
                    for m_idx in cutlass.range_constexpr(c_idx, b_idx):
                        l_base = Int32(_tri_block_id(b_idx, m_idx) * 256)
                        a_base_off = Int32(_tri_block_id(m_idx, c_idx) * 256)
                        for k_inner in cutlass.range_constexpr(16):
                            a_val = Float32(
                                s_A[a_base_off + Int32(k_inner * 16) + inv_col]
                            )
                            acc_w0 += (
                                Float32(s_L[l_base + _swiz16(inv_row0, Int32(k_inner))])
                                * a_val
                            )
                            acc_w1 += (
                                Float32(s_L[l_base + _swiz16(inv_row1, Int32(k_inner))])
                                * a_val
                            )
                    s_W[Int32(c_idx * 256) + idx_lo] = acc_w0
                    s_W[Int32(c_idx * 256) + idx_hi] = acc_w1
                cute.arch.sync_threads()
                diag_base = Int32(_tri_block_id(b_idx, b_idx) * 256)
                for c_idx in cutlass.range_constexpr(b_idx):
                    dst_base = Int32(_tri_block_id(b_idx, c_idx) * 256)
                    acc_a0 = Float32(0.0)
                    acc_a1 = Float32(0.0)
                    for k_inner in cutlass.range_constexpr(16):
                        w_val = Float32(
                            s_W[Int32(c_idx * 256 + k_inner * 16) + inv_col]
                        )
                        acc_a0 -= (
                            Float32(
                                s_A[diag_base + inv_row0 * Int32(16) + Int32(k_inner)]
                            )
                            * w_val
                        )
                        acc_a1 -= (
                            Float32(
                                s_A[diag_base + inv_row1 * Int32(16) + Int32(k_inner)]
                            )
                            * w_val
                        )
                    s_A[dst_base + idx_lo] = acc_a0
                    s_A[dst_base + idx_hi] = acc_a1
                cute.arch.sync_threads()

            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

            # Store BF16 packed lower-triangular blocks of A to workspace (64-bit stores).
            total_inv_vec4 = tri_blocks * 64
            inv_iters = (total_inv_vec4 + _PREPARE_THREADS - 1) // _PREPARE_THREADS
            ws_inv_base = rec_bf16 + Int64(self.rec.inv // 2)
            for entry in cutlass.range_constexpr(inv_iters):
                vec_idx = tid + Int32(entry * _PREPARE_THREADS)
                if cutlass.const_expr(total_inv_vec4 % _PREPARE_THREADS == 0):
                    f0, f1, f2, f3 = ld_shared_v4_f32(raw_addr + vec_idx * Int32(16))
                    st_global_v2_u32(
                        _pointer_address(
                            ws_bf16, ws_inv_base + (vec_idx * Int32(4)).to(Int64)
                        ),
                        pack_f32x2_to_bfloat2(f0, f1),
                        pack_f32x2_to_bfloat2(f2, f3),
                    )
                else:
                    if vec_idx < Int32(total_inv_vec4):
                        f0, f1, f2, f3 = ld_shared_v4_f32(
                            raw_addr + vec_idx * Int32(16)
                        )
                        st_global_v2_u32(
                            _pointer_address(
                                ws_bf16, ws_inv_base + (vec_idx * Int32(4)).to(Int64)
                            ),
                            pack_f32x2_to_bfloat2(f0, f1),
                            pack_f32x2_to_bfloat2(f2, f3),
                        )


class _RecurrenceKernel:
    """Per ``(window, sequence, head, value split)``: tensor-core WY recurrence."""

    def __init__(
        self,
        *,
        heads: int,
        num_householder: int,
        tiles_capacity: int,
        window_tiles: int,
        rows: int,
        v_split: int,
        stages: int,
        checkpoint_export: bool,
        null_state_index: int | None,
        use_pdl: bool = False,
        fuse_short_conv: bool = False,
        has_conv_bias: bool = False,
        conv_weight_is_bf16: bool = True,
        conv_round_before_silu: bool = False,
    ) -> None:
        self.heads = int(heads)
        self.num_householder = int(num_householder)
        self.rec = RecordLayout.for_householder(self.num_householder)
        self.tiles_capacity = int(tiles_capacity)
        self.window_tiles = int(window_tiles)
        self.rows = int(rows)
        self.v_split = int(v_split)
        self.stages = int(stages)
        self.splits = VALUE_HEAD_DIM // self.v_split
        self.row_groups = self.v_split // 16
        self.mma_warps = self.row_groups
        self.mma_threads = 32 * self.mma_warps
        self.threads = self.mma_threads + 32
        self.stage_bytes = self.rec.stage_bytes(self.v_split)
        self.v_chunks_per_row = self.v_split // 8
        self.v_conv_reps = max(1, self.v_split // 32)
        self.checkpoint_export = bool(checkpoint_export)
        self.has_null = null_state_index is not None
        self.null_state_index = 0 if null_state_index is None else int(null_state_index)
        self.use_pdl = bool(use_pdl)
        self.fuse_short_conv = bool(fuse_short_conv)
        self.has_conv_bias = bool(has_conv_bias)
        self.conv_weight_is_bf16 = bool(conv_weight_is_bf16)
        self.conv_round_before_silu = bool(conv_round_before_silu)

    @cute.jit
    def _is_null(self, slot: Int64) -> Boolean:
        return _is_null_slot(slot, self.has_null, self.null_state_index)

    @cute.jit
    def _load_state(
        self,
        source: cute.Pointer,
        source_bytes: Int64,
        state_aligned: Boolean,
        acc: cute.Tensor,
        base: Int64,
        row0: Int32,
        row1: Int32,
        tid: Int32,
        bypass_l1: cutlass.Constexpr[bool] = False,
    ):
        for nb in cutlass.range_constexpr(16):
            kcol = Int32(nb * 8) + tid * Int32(2)
            off0 = base + row0.to(Int64) * Int64(KEY_HEAD_DIM) + kcol.to(Int64)
            off1 = base + row1.to(Int64) * Int64(KEY_HEAD_DIM) + kcol.to(Int64)
            if state_aligned:
                if cutlass.const_expr(bypass_l1):
                    acc[nb, 0], acc[nb, 1] = _ld_global_cg_v2_f32(
                        source_bytes + off0 * Int64(4)
                    )
                    acc[nb, 2], acc[nb, 3] = _ld_global_cg_v2_f32(
                        source_bytes + off1 * Int64(4)
                    )
                else:
                    acc[nb, 0], acc[nb, 1] = _ld_global_v2_f32(
                        source_bytes + off0 * Int64(4)
                    )
                    acc[nb, 2], acc[nb, 3] = _ld_global_v2_f32(
                        source_bytes + off1 * Int64(4)
                    )
            else:
                if cutlass.const_expr(bypass_l1):
                    acc[nb, 0] = _ld_global_cg_f32(source_bytes + off0 * Int64(4))
                    acc[nb, 1] = _ld_global_cg_f32(
                        source_bytes + (off0 + Int64(1)) * Int64(4)
                    )
                    acc[nb, 2] = _ld_global_cg_f32(source_bytes + off1 * Int64(4))
                    acc[nb, 3] = _ld_global_cg_f32(
                        source_bytes + (off1 + Int64(1)) * Int64(4)
                    )
                else:
                    acc[nb, 0] = Float32(source[off0])
                    acc[nb, 1] = Float32(source[off0 + Int64(1)])
                    acc[nb, 2] = Float32(source[off1])
                    acc[nb, 3] = Float32(source[off1 + Int64(1)])

    @cute.jit
    def _store_state(
        self,
        target: cute.Pointer,
        target_bytes: Int64,
        state_aligned: Boolean,
        acc: cute.Tensor,
        base: Int64,
        row0: Int32,
        row1: Int32,
        tid: Int32,
    ):
        for nb in cutlass.range_constexpr(16):
            kcol = Int32(nb * 8) + tid * Int32(2)
            off0 = base + row0.to(Int64) * Int64(KEY_HEAD_DIM) + kcol.to(Int64)
            off1 = base + row1.to(Int64) * Int64(KEY_HEAD_DIM) + kcol.to(Int64)
            if state_aligned:
                st_global_v2_f32(target_bytes + off0 * Int64(4), acc[nb, 0], acc[nb, 1])
                st_global_v2_f32(target_bytes + off1 * Int64(4), acc[nb, 2], acc[nb, 3])
            else:
                target[off0] = acc[nb, 0]
                target[off0 + Int64(1)] = acc[nb, 1]
                target[off1] = acc[nb, 2]
                target[off1 + Int64(1)] = acc[nb, 3]

    @cute.jit
    def _refresh_shadow(self, acc: cute.Tensor, shadow: cute.Tensor):
        for kb in cutlass.range_constexpr(8):
            shadow[kb, 0] = pack_f32x2_to_bfloat2(acc[2 * kb, 0], acc[2 * kb, 1])
            shadow[kb, 1] = pack_f32x2_to_bfloat2(acc[2 * kb, 2], acc[2 * kb, 3])
            shadow[kb, 2] = pack_f32x2_to_bfloat2(
                acc[2 * kb + 1, 0], acc[2 * kb + 1, 1]
            )
            shadow[kb, 3] = pack_f32x2_to_bfloat2(
                acc[2 * kb + 1, 2], acc[2 * kb + 1, 3]
            )

    @cute.jit
    def _load_v_stage_chunks(
        self,
        v: cute.Pointer,
        v_aligned: Boolean,
        v_addr: Int32,
        head: Int32,
        token_base: Int32,
        rows_live: Int32,
        split_elements: Int64,
        v_stride: Int64,
        lane: Int32,
    ):
        H = self.num_householder
        chunks_per_row = self.v_chunks_per_row
        total_v_chunks = CHUNK_TOKENS * H * chunks_per_row
        if v_aligned:
            for item in cutlass.range_constexpr(total_v_chunks // 32):
                chunk = lane + Int32(item * 32)
                sub = chunk // Int32(chunks_per_row)
                col8 = chunk % Int32(chunks_per_row)
                blk = sub // Int32(CHUNK_TOKENS)
                r = sub % Int32(CHUNK_TOKENS)
                t_rel = sub // Int32(H)
                h_idx = sub % Int32(H)
                src_bytes = Int32(16)
                if t_rel >= rows_live:
                    src_bytes = Int32(0)
                live_t = cutlass.min(t_rel, cutlass.max(rows_live - Int32(1), Int32(0)))
                elem = (
                    (token_base + live_t).to(Int64) * v_stride
                    + (head * Int32(H) + h_idx).to(Int64) * Int64(VALUE_HEAD_DIM)
                    + split_elements
                    + (col8 * Int32(8)).to(Int64)
                )
                dst = (
                    v_addr
                    + (blk * Int32(self.row_groups) + (col8 >> Int32(1))) * Int32(512)
                    + r * Int32(32)
                    + (col8 & Int32(1)) * Int32(16)
                )
                _cp_async_16_zfill(dst, _pointer_address(v, elem), src_bytes)
        else:
            for item in cutlass.range_constexpr(total_v_chunks // 32):
                chunk = lane + Int32(item * 32)
                sub = chunk // Int32(chunks_per_row)
                col8 = chunk % Int32(chunks_per_row)
                blk = sub // Int32(CHUNK_TOKENS)
                r = sub % Int32(CHUNK_TOKENS)
                t_rel = sub // Int32(H)
                h_idx = sub % Int32(H)
                dst = (
                    v_addr
                    + (blk * Int32(self.row_groups) + (col8 >> Int32(1))) * Int32(512)
                    + r * Int32(32)
                    + (col8 & Int32(1)) * Int32(16)
                )
                for e in cutlass.range_constexpr(8):
                    val = BFloat16(0.0)
                    if t_rel < rows_live:
                        elem = (
                            (token_base + t_rel).to(Int64) * v_stride
                            + (head * Int32(H) + h_idx).to(Int64)
                            * Int64(VALUE_HEAD_DIM)
                            + split_elements
                            + (col8 * Int32(8) + Int32(e)).to(Int64)
                        )
                        val = BFloat16(v[elem])
                    _st_shared_bf16(dst + Int32(e * 2), val)

    @cute.jit
    def _issue_tile(
        self,
        ws: cute.Pointer,
        v: cute.Pointer,
        v_aligned: Boolean,
        stage_addr: Int32,
        local_tile: Int32,
        head: Int32,
        token_base: Int32,
        rows_live: Int32,
        split_elements: Int64,
        v_stride: Int64,
        full_bar_u32: Int32,
        full_bar_ptr: cute.Pointer,
        lane: Int32,
    ):
        v_addr = stage_addr + Int32(self.rec.head_bytes)
        self._load_v_stage_chunks(
            v,
            v_aligned,
            v_addr,
            head,
            token_base,
            rows_live,
            split_elements,
            v_stride,
            lane,
        )
        if v_aligned:
            _cp_async_mbarrier_arrive_noinc(full_bar_u32)
        else:
            cute.arch.sync_warp()
            cute.arch.mbarrier_arrive(full_bar_ptr)

        if lane == Int32(0):
            record = local_tile.to(Int64) * Int64(self.heads) + head.to(Int64)
            record_base = record * Int64(self.rec.record_bytes)
            cute.arch.fence_acq_rel_cta()
            cute.arch.mbarrier_arrive_and_expect_tx(
                full_bar_ptr, Int32(self.rec.head_bytes)
            )
            cute.arch.fence_proxy("async.global")
            cp_async_bulk_g2s_mbar(
                stage_addr,
                _pointer_address(ws, record_base),
                Int32(self.rec.head_bytes),
                full_bar_u32,
            )

    @cute.jit
    def _issue_tile_fused_conv(
        self,
        ws: cute.Pointer,
        v: cute.Pointer,
        v_aligned: Boolean,
        stage_addr: Int32,
        local_tile: Int32,
        head: Int32,
        token_base: Int32,
        rows_live: Int32,
        split_elements: Int64,
        v_stride: Int64,
        full_bar_u32: Int32,
        full_bar_ptr: cute.Pointer,
        lane: Int32,
        w_reg: cute.Tensor,
        b_reg: cute.Tensor,
        hist_reg: cute.Tensor,
    ):
        H = self.num_householder
        v_addr = stage_addr + Int32(self.rec.head_bytes)

        # Launch TMA of ws first so it overlaps cp.async.16 of raw V and in-place SMEM conv.
        if lane == Int32(0):
            record = local_tile.to(Int64) * Int64(self.heads) + head.to(Int64)
            record_base = record * Int64(self.rec.record_bytes)
            cute.arch.mbarrier_arrive_and_expect_tx(
                full_bar_ptr, Int32(self.rec.head_bytes)
            )
            cute.arch.fence_proxy("async.global")
            cp_async_bulk_g2s_mbar(
                stage_addr,
                _pointer_address(ws, record_base),
                Int32(self.rec.head_bytes),
                full_bar_u32,
            )

        self._load_v_stage_chunks(
            v,
            v_aligned,
            v_addr,
            head,
            token_base,
            rows_live,
            split_elements,
            v_stride,
            lane,
        )
        if v_aligned:
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
        cute.arch.sync_warp()

        # In-place SMEM rolling 4-tap causal conv + fast-SFU SiLU (0 extra SMEM).
        for h_idx in cutlass.range_constexpr(H):
            for rep in cutlass.range_constexpr(self.v_conv_reps):
                v_col = Int32(rep * 32) + lane
                if v_col < Int32(self.v_split):
                    col8 = v_col >> Int32(3)
                    col_in8 = v_col & Int32(7)
                    grp = col8 >> Int32(1)
                    col_byte = (col8 & Int32(1)) * Int32(16) + col_in8 * Int32(2)
                    w0 = w_reg[h_idx, rep, 0]
                    w1 = w_reg[h_idx, rep, 1]
                    w2 = w_reg[h_idx, rep, 2]
                    w3 = w_reg[h_idx, rep, 3]
                    x0 = hist_reg[h_idx, rep, 0]
                    x1 = hist_reg[h_idx, rep, 1]
                    x2 = hist_reg[h_idx, rep, 2]
                    for t in cutlass.range_constexpr(CHUNK_TOKENS):
                        sub = t * H + h_idx
                        blk = sub // CHUNK_TOKENS
                        r = sub % CHUNK_TOKENS
                        addr = (
                            v_addr
                            + (Int32(blk * self.row_groups) + grp) * Int32(512)
                            + Int32(r * 32)
                            + col_byte
                        )
                        x3 = _ld_shared_bf16_as_f32(addr)
                        out_v = _conv4_silu(
                            x0,
                            x1,
                            x2,
                            x3,
                            w0,
                            w1,
                            w2,
                            w3,
                            b_reg[h_idx, rep],
                            self.has_conv_bias,
                            self.conv_round_before_silu,
                        )
                        if Int32(t) >= rows_live:
                            out_v = Float32(0.0)
                        _st_shared_bf16(addr, BFloat16(out_v))
                        x0, x1, x2 = x1, x2, x3
                    hist_reg[h_idx, rep, 0] = x0
                    hist_reg[h_idx, rep, 1] = x1
                    hist_reg[h_idx, rep, 2] = x2
        cute.arch.sync_warp()
        cute.arch.mbarrier_arrive(full_bar_ptr)

    @cute.jit
    def _init_v_conv_regs(
        self,
        v: cute.Pointer,
        v_stride: Int64,
        conv_weight: cute.Pointer,
        conv_bias: cute.Pointer,
        conv_state: cute.Pointer,
        conv_state_indices: cute.Pointer,
        conv_state_is_fresh: cute.Pointer,
        conv_state_slot_stride: Int64,
        conv_state_ch_stride: Int64,
        conv_idx_stride: Int64,
        conv_fresh_stride: Int64,
        head: Int32,
        seq: Int32,
        start: Int32,
        l_begin: Int32,
        split_elements: Int64,
        lane: Int32,
        w_reg: cute.Tensor,
        b_reg: cute.Tensor,
        hist_reg: cute.Tensor,
    ):
        H = self.num_householder
        v_ch_offset = Int64(self.heads * (1 + H) * KEY_HEAD_DIM)
        w_aligned = (Int64(conv_weight.toint()) & Int64(7)) == Int64(0)
        conv_slot = Int64(conv_state_indices[seq.to(Int64) * conv_idx_stride])
        is_fresh = conv_state_is_fresh[seq.to(Int64) * conv_fresh_stride].to(
            Int32
        ) != Int32(0)
        use_hist = (not self._is_null(conv_slot)) & (not is_fresh)
        st_slot_base = conv_slot * conv_state_slot_stride
        tok0 = start + l_begin * Int32(CHUNK_TOKENS)
        for h_idx in cutlass.range_constexpr(H):
            v_head_off = (head * Int32(H) + Int32(h_idx)).to(Int64) * Int64(
                VALUE_HEAD_DIM
            )
            for rep in cutlass.range_constexpr(self.v_conv_reps):
                v_col = Int32(rep * 32) + lane
                if v_col < Int32(self.v_split):
                    ch = v_ch_offset + v_head_off + split_elements + v_col.to(Int64)
                    (
                        w_reg[h_idx, rep, 0],
                        w_reg[h_idx, rep, 1],
                        w_reg[h_idx, rep, 2],
                        w_reg[h_idx, rep, 3],
                    ) = _load_conv_weights_4(
                        conv_weight, ch, w_aligned, self.conv_weight_is_bf16
                    )
                    if cutlass.const_expr(self.has_conv_bias):
                        b_reg[h_idx, rep] = Float32(conv_bias[ch])
                    if l_begin == Int32(0):
                        if use_hist:
                            st_ch = st_slot_base + ch * conv_state_ch_stride
                            for tap in cutlass.range_constexpr(3):
                                hist_reg[h_idx, rep, tap] = Float32(
                                    conv_state[st_ch + Int64(tap)]
                                )
                        else:
                            for tap in cutlass.range_constexpr(3):
                                hist_reg[h_idx, rep, tap] = Float32(0.0)
                    else:
                        v_elem_off = v_head_off + split_elements + v_col.to(Int64)
                        for tap in cutlass.range_constexpr(3):
                            hist_reg[h_idx, rep, tap] = Float32(
                                v[
                                    (tok0 - Int32(3 - tap)).to(Int64) * v_stride
                                    + v_elem_off
                                ]
                            )

    @cute.jit
    def __call__(
        self,
        v: cute.Pointer,
        cu_seqlens: cute.Pointer,
        band_base: cute.Pointer,
        sorted_seq: cute.Pointer,
        window_table: cute.Pointer,
        initial_indices: cute.Pointer,
        final_indices: cute.Pointer,
        checkpoint_indices: cute.Pointer,
        checkpoint_offsets: cute.Pointer,
        num_seqs: cute.Pointer,
        ws: cute.Pointer,
        recurrent_state: cute.Pointer,
        output: cute.Pointer,
        conv_weight: cute.Pointer,
        conv_bias: cute.Pointer,
        conv_state: cute.Pointer,
        conv_state_indices: cute.Pointer,
        conv_state_is_fresh: cute.Pointer,
        v_stride: Int64,
        out_stride: Int64,
        slot_stride: Int64,
        init_stride: Int64,
        final_stride: Int64,
        cp_stride: Int64,
        conv_state_slot_stride: Int64,
        conv_state_ch_stride: Int64,
        conv_idx_stride: Int64,
        conv_fresh_stride: Int64,
        window: Int32,
        seq_capacity: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            v,
            cu_seqlens,
            band_base,
            sorted_seq,
            window_table,
            initial_indices,
            final_indices,
            checkpoint_indices,
            checkpoint_offsets,
            num_seqs,
            ws,
            recurrent_state,
            output,
            conv_weight,
            conv_bias,
            conv_state,
            conv_state_indices,
            conv_state_is_fresh,
            v_stride,
            out_stride,
            slot_stride,
            init_stride,
            final_stride,
            cp_stride,
            conv_state_slot_stride,
            conv_state_ch_stride,
            conv_idx_stride,
            conv_fresh_stride,
            window,
            seq_capacity,
        ).launch(
            grid=(self.heads * self.splits, self.rows, 1),
            block=(self.threads, 1, 1),
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        v: cute.Pointer,
        cu_seqlens: cute.Pointer,
        band_base: cute.Pointer,
        sorted_seq: cute.Pointer,
        window_table: cute.Pointer,
        initial_indices: cute.Pointer,
        final_indices: cute.Pointer,
        checkpoint_indices: cute.Pointer,
        checkpoint_offsets: cute.Pointer,
        num_seqs: cute.Pointer,
        ws: cute.Pointer,
        recurrent_state: cute.Pointer,
        output: cute.Pointer,
        conv_weight: cute.Pointer,
        conv_bias: cute.Pointer,
        conv_state: cute.Pointer,
        conv_state_indices: cute.Pointer,
        conv_state_is_fresh: cute.Pointer,
        v_stride: Int64,
        out_stride: Int64,
        slot_stride: Int64,
        init_stride: Int64,
        final_stride: Int64,
        cp_stride: Int64,
        conv_state_slot_stride: Int64,
        conv_state_ch_stride: Int64,
        conv_idx_stride: Int64,
        conv_fresh_stride: Int64,
        window: Int32,
        seq_capacity: Int32,
    ):
        bx, by, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        bx, by, thread = Int32(bx), Int32(by), Int32(thread)
        head = bx // Int32(self.splits)
        split = bx % Int32(self.splits)
        warp = thread // Int32(32)
        lane = thread % Int32(32)
        gid = lane >> Int32(2)
        tid = lane & Int32(3)
        matrix = lane >> Int32(3)
        matrix_row = lane & Int32(7)
        is_producer = warp == Int32(self.mma_warps)
        group = cutlass.min(warp, Int32(self.mma_warps - 1))

        H = self.num_householder
        vd = self.v_split
        # Pre-wait setup and _load_state reads are ordered after _PrologueKernel
        # and the prior window's _RecurrenceKernel because _PrepareKernel
        # unconditionally executes griddepcontrol_wait() at entry before
        # emitting launch_dependents() or exiting, while writing only ``ws``
        # (which this kernel does not read until after its own wait).
        live_seqs = cutlass.max(
            Int32(0), cutlass.min(num_seqs[Int32(0)].to(Int32), seq_capacity)
        )
        window_begin = window * Int32(self.window_tiles)
        window_end = window_begin + Int32(self.window_tiles)
        total_tiles = band_base[Int32(self.tiles_capacity + 1)].to(Int32)
        tiled_seqs = band_base[Int32(1)].to(Int32)

        band_a = window_table[window * Int32(2)].to(Int32)
        first_rank = window_table[window * Int32(2) + Int32(1)].to(Int32)
        seg1 = band_base[band_a + Int32(1)].to(Int32) - window_begin
        if window_begin >= total_tiles:
            first_rank = Int32(0)
            seg1 = Int32(0)
        rank = Int32(-1)
        l_begin = Int32(0)
        if by < seg1:
            rank = first_rank + by
            l_begin = band_a
        elif by - seg1 < first_rank:
            rank = by - seg1
            l_begin = band_a + Int32(1)

        seq = Int32(0)
        start = Int32(0)
        end = Int32(0)
        tiles_s = Int32(0)
        if rank >= Int32(0):
            seq = sorted_seq[rank].to(Int32)
            start = cu_seqlens[seq].to(Int32)
            end = cu_seqlens[seq + Int32(1)].to(Int32)
            tiles_s = cutlass.min(
                (cutlass.max(Int32(0), end - start) + Int32(CHUNK_TOKENS - 1))
                // Int32(CHUNK_TOKENS),
                Int32(self.tiles_capacity),
            )
            l_begin = cutlass.min(l_begin, tiles_s)

        allocator = cutlass.memory.SmemAllocator()
        s_band = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.window_tiles + 1,), stride=(1,)),
            byte_alignment=16,
        )
        s_stage = allocator.allocate_tensor(
            element_type=cutlass.Int8,
            layout=cute.make_layout((self.stages * self.stage_bytes,), stride=(1,)),
            byte_alignment=128,
        )
        mbar = allocator.allocate_tensor(
            element_type=Int64,
            layout=cute.make_layout((2 * self.stages,), stride=(1,)),
            byte_alignment=8,
        )
        stage_base = shared_ptr_to_u32(s_stage.iterator)
        full_bar = mbar.iterator
        empty_bar = mbar.iterator + self.stages
        if thread == Int32(0):
            for stage_idx in cutlass.range_constexpr(self.stages):
                cute.arch.mbarrier_init(full_bar + stage_idx, Int32(33))
                cute.arch.mbarrier_init(empty_bar + stage_idx, Int32(self.mma_warps))
        cute.arch.mbarrier_init_fence()
        if rank >= Int32(0):
            entry = thread
            while entry < Int32(self.window_tiles + 1):
                band = cutlass.min(l_begin + entry, Int32(self.tiles_capacity + 1))
                s_band[entry] = band_base[band].to(Int32)
                entry += Int32(self.threads)
        cute.arch.sync_threads()

        l_end = l_begin
        if rank >= Int32(0):
            span = cutlass.min(tiles_s - l_begin, Int32(self.window_tiles))
            low = Int32(0)
            high = span
            while high > low:
                mid = (low + high) >> Int32(1)
                if s_band[mid] + rank >= window_end:
                    high = mid
                else:
                    low = mid + Int32(1)
            l_end = l_begin + low
        has_tiles = l_end > l_begin

        split_elements = (split * Int32(vd)).to(Int64)
        head_base = head.to(Int64) * Int64(VALUE_HEAD_DIM * KEY_HEAD_DIM)
        head_v_off = head.to(Int64) * Int64(VALUE_HEAD_DIM)
        state_base_bytes = Int64(recurrent_state.toint())
        state_aligned = ((state_base_bytes & Int64(7)) == Int64(0)) & (
            (slot_stride & Int64(1)) == Int64(0)
        )
        v_base_bytes = Int64(v.toint())
        v_aligned = ((v_base_bytes & Int64(15)) == Int64(0)) & (
            (v_stride & Int64(7)) == Int64(0)
        )
        out_base_bytes = Int64(output.toint())
        out_aligned = ((out_base_bytes & Int64(15)) == Int64(0)) & (
            (out_stride & Int64(7)) == Int64(0)
        )

        if is_producer:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            prod_phase = Int32(1)
            count = Int32(0)
            if has_tiles:
                if cutlass.const_expr(self.fuse_short_conv):
                    w_reg = cute.make_rmem_tensor((H, self.v_conv_reps, 4), Float32)
                    b_reg = cute.make_rmem_tensor((H, self.v_conv_reps), Float32)
                    hist_reg = cute.make_rmem_tensor((H, self.v_conv_reps, 3), Float32)
                    self._init_v_conv_regs(
                        v,
                        v_stride,
                        conv_weight,
                        conv_bias,
                        conv_state,
                        conv_state_indices,
                        conv_state_is_fresh,
                        conv_state_slot_stride,
                        conv_state_ch_stride,
                        conv_idx_stride,
                        conv_fresh_stride,
                        head,
                        seq,
                        start,
                        l_begin,
                        split_elements,
                        lane,
                        w_reg,
                        b_reg,
                        hist_reg,
                    )
                step = Int32(0)
                while step < l_end - l_begin:
                    local = l_begin + step
                    stage = count % Int32(self.stages)
                    local_tile = s_band[step] + rank - window_begin
                    if lane == Int32(0):
                        cute.arch.mbarrier_wait(empty_bar + stage, phase=prod_phase)
                    cute.arch.sync_warp()
                    token_base = start + local * Int32(CHUNK_TOKENS)
                    rows_live = cutlass.min(Int32(CHUNK_TOKENS), end - token_base)
                    if cutlass.const_expr(self.fuse_short_conv):
                        self._issue_tile_fused_conv(
                            ws,
                            v,
                            v_aligned,
                            stage_base + stage * Int32(self.stage_bytes),
                            local_tile,
                            head,
                            token_base,
                            rows_live,
                            split_elements,
                            v_stride,
                            shared_ptr_to_u32(full_bar + stage),
                            full_bar + stage,
                            lane,
                            w_reg,
                            b_reg,
                            hist_reg,
                        )
                    else:
                        self._issue_tile(
                            ws,
                            v,
                            v_aligned,
                            stage_base + stage * Int32(self.stage_bytes),
                            local_tile,
                            head,
                            token_base,
                            rows_live,
                            split_elements,
                            v_stride,
                            shared_ptr_to_u32(full_bar + stage),
                            full_bar + stage,
                            lane,
                        )
                    if stage == Int32(self.stages - 1):
                        prod_phase = prod_phase ^ Int32(1)
                    count += Int32(1)
                    step += Int32(1)
        else:
            row_local0 = group * Int32(16) + gid
            row0 = split * Int32(vd) + row_local0
            row1 = row0 + Int32(8)
            acc = cute.make_rmem_tensor((16, 4), Float32)
            shadow = cute.make_rmem_tensor((8, 4), Uint32)
            a_vp = cute.make_rmem_tensor((H, 4), Uint32)
            u_blk = cute.make_rmem_tensor((2, 4), Float32)
            parts = cute.make_rmem_tensor((2, 4), Float32)
            cons_phase = Int32(0)
            count = Int32(0)
            final = Int64(-1)
            checkpoint = Int64(-1)
            cp_offset = Int32(0)

            if has_tiles:
                initial = Int64(initial_indices[seq.to(Int64) * init_stride])
                final = Int64(final_indices[seq.to(Int64) * final_stride])
                if cutlass.const_expr(self.checkpoint_export):
                    checkpoint = Int64(checkpoint_indices[seq.to(Int64) * cp_stride])
                    cp_offset = checkpoint_offsets[seq].to(Int32)

                for nb in cutlass.range_constexpr(16):
                    acc[nb, 0] = Float32(0.0)
                    acc[nb, 1] = Float32(0.0)
                    acc[nb, 2] = Float32(0.0)
                    acc[nb, 3] = Float32(0.0)

                if l_begin == Int32(0):
                    if not self._is_null(initial):
                        self._load_state(
                            recurrent_state,
                            state_base_bytes,
                            state_aligned,
                            acc,
                            initial * slot_stride + head_base,
                            row0,
                            row1,
                            tid,
                        )
                else:
                    if not self._is_null(final):
                        self._load_state(
                            recurrent_state,
                            state_base_bytes,
                            state_aligned,
                            acc,
                            final * slot_stride + head_base,
                            row0,
                            row1,
                            tid,
                            bypass_l1=True,
                        )

            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

            if has_tiles:
                tok_a = (matrix >> Int32(1)) * Int32(8) + matrix_row
                v_tok = (matrix & Int32(1)) * Int32(8) + matrix_row
                square_row = (matrix >> Int32(1)) * Int32(8) + matrix_row
                square_addr = square_row * Int32(32) + (matrix & Int32(1)) * Int32(16)
                tok_d = (matrix & Int32(1)) * Int32(8) + matrix_row

                step = Int32(0)
                while step < l_end - l_begin:
                    local = l_begin + step
                    stage = count % Int32(self.stages)
                    token_base = start + local * Int32(CHUNK_TOKENS)
                    rows_live = cutlass.min(Int32(CHUNK_TOKENS), end - token_base)
                    self._refresh_shadow(acc, shadow)
                    cute.arch.mbarrier_wait(full_bar + stage, phase=cons_phase)

                    stage_addr = stage_base + stage * Int32(self.stage_bytes)
                    q_hat_addr = stage_addr + Int32(self.rec.q_hat)
                    k_hat_addr = stage_addr + Int32(self.rec.k_hat)
                    inv_addr = stage_addr + Int32(self.rec.inv)
                    mqk_addr = stage_addr + Int32(self.rec.mqk)
                    beta_addr = stage_addr + Int32(self.rec.beta)
                    lam_sub_addr = stage_addr + Int32(self.rec.lam_sub)
                    lam_r_sub_addr = stage_addr + Int32(self.rec.lam_r_sub)
                    lam_tok_addr = stage_addr + Int32(self.rec.lam_tok)
                    lam_c_addr = stage_addr + Int32(self.rec.lambda_c)
                    v_addr = stage_addr + Int32(self.rec.head_bytes)

                    # Phase A: V'[blk]^T = (V[blk]^T - (S @ K_HAT[blk]^T) * lam_sub) * beta
                    for blk in cutlass.range_constexpr(H):
                        for half in cutlass.range_constexpr(2):
                            for item in cutlass.range_constexpr(4):
                                parts[half, item] = Float32(0.0)
                        k_blk_addr = k_hat_addr + Int32(blk * 4096)
                        for kb in cutlass.range_constexpr(8):
                            logical_chunk = Int32(kb * 2) + (matrix & Int32(1))
                            physical = logical_chunk ^ (tok_a & Int32(7))
                            b0, b1, b2, b3 = ldmatrix_m8n8x4_b16(
                                k_blk_addr + tok_a * Int32(256) + physical * Int32(16)
                            )
                            parts[0, 0], parts[0, 1], parts[0, 2], parts[0, 3] = (
                                bf16_mma_m16n8k16_f32(
                                    parts[0, 0],
                                    parts[0, 1],
                                    parts[0, 2],
                                    parts[0, 3],
                                    shadow[kb, 0],
                                    shadow[kb, 1],
                                    shadow[kb, 2],
                                    shadow[kb, 3],
                                    b0,
                                    b1,
                                )
                            )
                            parts[1, 0], parts[1, 1], parts[1, 2], parts[1, 3] = (
                                bf16_mma_m16n8k16_f32(
                                    parts[1, 0],
                                    parts[1, 1],
                                    parts[1, 2],
                                    parts[1, 3],
                                    shadow[kb, 0],
                                    shadow[kb, 1],
                                    shadow[kb, 2],
                                    shadow[kb, 3],
                                    b2,
                                    b3,
                                )
                            )
                        r0, r1, r2, r3 = ldmatrix_m8n8x4_trans_b16(
                            v_addr
                            + (Int32(blk * self.row_groups) + group) * Int32(512)
                            + v_tok * Int32(32)
                            + (matrix >> Int32(1)) * Int32(16)
                        )
                        v00, v01 = _bf16x2_to_f32x2(r0)
                        v10, v11 = _bf16x2_to_f32x2(r1)
                        v02, v03 = _bf16x2_to_f32x2(r2)
                        v12, v13 = _bf16x2_to_f32x2(r3)
                        blk_f32_off = Int32(blk * 64) + tid * Int32(8)
                        beta00, beta01 = _ld_shared_v2_f32(beta_addr + blk_f32_off)
                        beta10, beta11 = _ld_shared_v2_f32(
                            beta_addr + blk_f32_off + Int32(32)
                        )
                        lam00, lam01 = _ld_shared_v2_f32(lam_sub_addr + blk_f32_off)
                        lam10, lam11 = _ld_shared_v2_f32(
                            lam_sub_addr + blk_f32_off + Int32(32)
                        )
                        vp00 = (v00 - parts[0, 0] * lam00) * beta00
                        vp01 = (v01 - parts[0, 1] * lam01) * beta01
                        vp02 = (v02 - parts[0, 2] * lam00) * beta00
                        vp03 = (v03 - parts[0, 3] * lam01) * beta01
                        vp10 = (v10 - parts[1, 0] * lam10) * beta10
                        vp11 = (v11 - parts[1, 1] * lam11) * beta11
                        vp12 = (v12 - parts[1, 2] * lam10) * beta10
                        vp13 = (v13 - parts[1, 3] * lam11) * beta11
                        a_vp[blk, 0] = pack_f32x2_to_bfloat2(vp00, vp01)
                        a_vp[blk, 1] = pack_f32x2_to_bfloat2(vp02, vp03)
                        a_vp[blk, 2] = pack_f32x2_to_bfloat2(vp10, vp11)
                        a_vp[blk, 3] = pack_f32x2_to_bfloat2(vp12, vp13)

                    # Phase C1: O_base^T = (S @ Q_HAT^T) * diag(lam_tok).
                    # Hoisted immediately after Phase A so shadow dies before Phase B/D.
                    for half in cutlass.range_constexpr(2):
                        for item in cutlass.range_constexpr(4):
                            parts[half, item] = Float32(0.0)
                    for kb in cutlass.range_constexpr(8):
                        logical_chunk = Int32(kb * 2) + (matrix & Int32(1))
                        physical = logical_chunk ^ (tok_a & Int32(7))
                        q0, q1, q2, q3 = ldmatrix_m8n8x4_b16(
                            q_hat_addr + tok_a * Int32(256) + physical * Int32(16)
                        )
                        parts[0, 0], parts[0, 1], parts[0, 2], parts[0, 3] = (
                            bf16_mma_m16n8k16_f32(
                                parts[0, 0],
                                parts[0, 1],
                                parts[0, 2],
                                parts[0, 3],
                                shadow[kb, 0],
                                shadow[kb, 1],
                                shadow[kb, 2],
                                shadow[kb, 3],
                                q0,
                                q1,
                            )
                        )
                        parts[1, 0], parts[1, 1], parts[1, 2], parts[1, 3] = (
                            bf16_mma_m16n8k16_f32(
                                parts[1, 0],
                                parts[1, 1],
                                parts[1, 2],
                                parts[1, 3],
                                shadow[kb, 0],
                                shadow[kb, 1],
                                shadow[kb, 2],
                                shadow[kb, 3],
                                q2,
                                q3,
                            )
                        )
                    lt00, lt01 = _ld_shared_v2_f32(lam_tok_addr + tid * Int32(8))
                    lt10, lt11 = _ld_shared_v2_f32(
                        lam_tok_addr + tid * Int32(8) + Int32(32)
                    )
                    parts[0, 0] = parts[0, 0] * lt00
                    parts[0, 1] = parts[0, 1] * lt01
                    parts[0, 2] = parts[0, 2] * lt00
                    parts[0, 3] = parts[0, 3] * lt01
                    parts[1, 0] = parts[1, 0] * lt10
                    parts[1, 1] = parts[1, 1] * lt11
                    parts[1, 2] = parts[1, 2] * lt10
                    parts[1, 3] = parts[1, 3] * lt11

                    # Phase D scale: S <- lambda_c * S.
                    scalar_lambda = ld_shared_f32(lam_c_addr)
                    for nb in cutlass.range_constexpr(16):
                        acc[nb, 0] = acc[nb, 0] * scalar_lambda
                        acc[nb, 1] = acc[nb, 1] * scalar_lambda
                        acc[nb, 2] = acc[nb, 2] * scalar_lambda
                        acc[nb, 3] = acc[nb, 3] * scalar_lambda

                    # Fused Phase B + C2 + D per Householder block:
                    # U[blk_i]^T = sum_{blk_j <= blk_i} V'[blk_j]^T @ A[blk_i, blk_j]^T
                    # O^T += U[blk_i]^T @ M_qk[blk_i]^T
                    # S += (U[blk_i]^T * diag(lam_r_sub)) @ K_HAT[blk_i]
                    for blk_i in cutlass.range_constexpr(H):
                        for half in cutlass.range_constexpr(2):
                            for item in cutlass.range_constexpr(4):
                                u_blk[half, item] = Float32(0.0)
                        for blk_j in cutlass.range_constexpr(blk_i + 1):
                            inv_blk_addr = inv_addr + Int32(
                                _tri_block_id(blk_i, blk_j) * 512
                            )
                            i0, i1, i2, i3 = ldmatrix_m8n8x4_b16(
                                inv_blk_addr + square_addr
                            )
                            u_blk[0, 0], u_blk[0, 1], u_blk[0, 2], u_blk[0, 3] = (
                                bf16_mma_m16n8k16_f32(
                                    u_blk[0, 0],
                                    u_blk[0, 1],
                                    u_blk[0, 2],
                                    u_blk[0, 3],
                                    a_vp[blk_j, 0],
                                    a_vp[blk_j, 1],
                                    a_vp[blk_j, 2],
                                    a_vp[blk_j, 3],
                                    i0,
                                    i1,
                                )
                            )
                            u_blk[1, 0], u_blk[1, 1], u_blk[1, 2], u_blk[1, 3] = (
                                bf16_mma_m16n8k16_f32(
                                    u_blk[1, 0],
                                    u_blk[1, 1],
                                    u_blk[1, 2],
                                    u_blk[1, 3],
                                    a_vp[blk_j, 0],
                                    a_vp[blk_j, 1],
                                    a_vp[blk_j, 2],
                                    a_vp[blk_j, 3],
                                    i2,
                                    i3,
                                )
                            )
                        au0 = pack_f32x2_to_bfloat2(u_blk[0, 0], u_blk[0, 1])
                        au1 = pack_f32x2_to_bfloat2(u_blk[0, 2], u_blk[0, 3])
                        au2 = pack_f32x2_to_bfloat2(u_blk[1, 0], u_blk[1, 1])
                        au3 = pack_f32x2_to_bfloat2(u_blk[1, 2], u_blk[1, 3])
                        m0, m1, m2, m3 = ldmatrix_m8n8x4_b16(
                            mqk_addr + Int32(blk_i * 512) + square_addr
                        )
                        parts[0, 0], parts[0, 1], parts[0, 2], parts[0, 3] = (
                            bf16_mma_m16n8k16_f32(
                                parts[0, 0],
                                parts[0, 1],
                                parts[0, 2],
                                parts[0, 3],
                                au0,
                                au1,
                                au2,
                                au3,
                                m0,
                                m1,
                            )
                        )
                        parts[1, 0], parts[1, 1], parts[1, 2], parts[1, 3] = (
                            bf16_mma_m16n8k16_f32(
                                parts[1, 0],
                                parts[1, 1],
                                parts[1, 2],
                                parts[1, 3],
                                au0,
                                au1,
                                au2,
                                au3,
                                m2,
                                m3,
                            )
                        )
                        if cutlass.const_expr(blk_i == H - 1):
                            # Reuse group's block-0 V tile (already consumed in Phase A)
                            # to transpose and store output while overlapping with the
                            # final block's state update.
                            out_tile_addr = (
                                v_addr
                                + group * Int32(512)
                                + v_tok * Int32(32)
                                + (matrix >> Int32(1)) * Int32(16)
                            )
                            _stmatrix_x4_trans(
                                out_tile_addr,
                                pack_f32x2_to_bfloat2(parts[0, 0], parts[0, 1]),
                                pack_f32x2_to_bfloat2(parts[1, 0], parts[1, 1]),
                                pack_f32x2_to_bfloat2(parts[0, 2], parts[0, 3]),
                                pack_f32x2_to_bfloat2(parts[1, 2], parts[1, 3]),
                            )
                            cute.arch.sync_warp()
                            store_row = lane >> Int32(1)
                            store_chunk = group * Int32(2) + (lane & Int32(1))
                            if store_row < rows_live:
                                copy_addr = (
                                    v_addr
                                    + group * Int32(512)
                                    + store_row * Int32(32)
                                    + (lane & Int32(1)) * Int32(16)
                                )
                                c0, c1, c2, c3 = ld_shared_v4_u32(copy_addr)
                                o_elem = (
                                    (token_base + store_row).to(Int64) * out_stride
                                    + head_v_off
                                    + split_elements
                                    + (store_chunk * Int32(8)).to(Int64)
                                )
                                if out_aligned:
                                    if cutlass.const_expr(self.fuse_short_conv):
                                        st_global_cs_v4_u32(
                                            _pointer_address(output, o_elem),
                                            c0,
                                            c1,
                                            c2,
                                            c3,
                                        )
                                    else:
                                        st_global_v4_u32(
                                            _pointer_address(output, o_elem),
                                            c0,
                                            c1,
                                            c2,
                                            c3,
                                        )
                                else:
                                    f0, f1 = _bf16x2_to_f32x2(c0)
                                    f2, f3 = _bf16x2_to_f32x2(c1)
                                    f4, f5 = _bf16x2_to_f32x2(c2)
                                    f6, f7 = _bf16x2_to_f32x2(c3)
                                    output[o_elem + Int64(0)] = BFloat16(f0)
                                    output[o_elem + Int64(1)] = BFloat16(f1)
                                    output[o_elem + Int64(2)] = BFloat16(f2)
                                    output[o_elem + Int64(3)] = BFloat16(f3)
                                    output[o_elem + Int64(4)] = BFloat16(f4)
                                    output[o_elem + Int64(5)] = BFloat16(f5)
                                    output[o_elem + Int64(6)] = BFloat16(f6)
                                    output[o_elem + Int64(7)] = BFloat16(f7)

                        blk_f32_off = Int32(blk_i * 64) + tid * Int32(8)
                        lr00, lr01 = _ld_shared_v2_f32(lam_r_sub_addr + blk_f32_off)
                        lr10, lr11 = _ld_shared_v2_f32(
                            lam_r_sub_addr + blk_f32_off + Int32(32)
                        )
                        ur0 = pack_f32x2_to_bfloat2(
                            u_blk[0, 0] * lr00, u_blk[0, 1] * lr01
                        )
                        ur1 = pack_f32x2_to_bfloat2(
                            u_blk[0, 2] * lr00, u_blk[0, 3] * lr01
                        )
                        ur2 = pack_f32x2_to_bfloat2(
                            u_blk[1, 0] * lr10, u_blk[1, 1] * lr11
                        )
                        ur3 = pack_f32x2_to_bfloat2(
                            u_blk[1, 2] * lr10, u_blk[1, 3] * lr11
                        )
                        k_blk_addr = k_hat_addr + Int32(blk_i * 4096)
                        for pair in cutlass.range_constexpr(8):
                            logical_chunk = Int32(pair * 2) + (matrix >> Int32(1))
                            physical = logical_chunk ^ (tok_d & Int32(7))
                            k0, k1, k2, k3 = ldmatrix_m8n8x4_trans_b16(
                                k_blk_addr + tok_d * Int32(256) + physical * Int32(16)
                            )
                            (
                                acc[2 * pair, 0],
                                acc[2 * pair, 1],
                                acc[2 * pair, 2],
                                acc[2 * pair, 3],
                            ) = bf16_mma_m16n8k16_f32(
                                acc[2 * pair, 0],
                                acc[2 * pair, 1],
                                acc[2 * pair, 2],
                                acc[2 * pair, 3],
                                ur0,
                                ur1,
                                ur2,
                                ur3,
                                k0,
                                k1,
                            )
                            (
                                acc[2 * pair + 1, 0],
                                acc[2 * pair + 1, 1],
                                acc[2 * pair + 1, 2],
                                acc[2 * pair + 1, 3],
                            ) = bf16_mma_m16n8k16_f32(
                                acc[2 * pair + 1, 0],
                                acc[2 * pair + 1, 1],
                                acc[2 * pair + 1, 2],
                                acc[2 * pair + 1, 3],
                                ur0,
                                ur1,
                                ur2,
                                ur3,
                                k2,
                                k3,
                            )

                    # Fence generic SMEM reads before releasing stage to producer.
                    cute.arch.fence_view_async_shared()
                    cute.arch.sync_warp()
                    if lane == Int32(0):
                        cute.arch.mbarrier_arrive(empty_bar + stage)
                    if stage == Int32(self.stages - 1):
                        cons_phase = cons_phase ^ Int32(1)
                    count += Int32(1)
                    step += Int32(1)

                    if cutlass.const_expr(self.checkpoint_export):
                        if (
                            (cp_offset > Int32(0))
                            & (rows_live == Int32(CHUNK_TOKENS))
                            & ((local + Int32(1)) * Int32(CHUNK_TOKENS) == cp_offset)
                        ):
                            if not self._is_null(checkpoint):
                                self._store_state(
                                    recurrent_state,
                                    state_base_bytes,
                                    state_aligned,
                                    acc,
                                    checkpoint * slot_stride + head_base,
                                    row0,
                                    row1,
                                    tid,
                                )

            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

            if has_tiles:
                if not self._is_null(final):
                    self._store_state(
                        recurrent_state,
                        state_base_bytes,
                        state_aligned,
                        acc,
                        final * slot_stride + head_base,
                        row0,
                        row1,
                        tid,
                    )

            # Empty sequences (zero length) copy initial state to final state in window 0.
            if window == Int32(0):
                empty_rank = tiled_seqs + by
                while empty_rank < live_seqs:
                    empty_seq = sorted_seq[empty_rank].to(Int32)
                    e_init = Int64(initial_indices[empty_seq.to(Int64) * init_stride])
                    e_final = Int64(final_indices[empty_seq.to(Int64) * final_stride])
                    if not self._is_null(e_final):
                        for nb in cutlass.range_constexpr(16):
                            acc[nb, 0] = Float32(0.0)
                            acc[nb, 1] = Float32(0.0)
                            acc[nb, 2] = Float32(0.0)
                            acc[nb, 3] = Float32(0.0)
                        if not self._is_null(e_init):
                            self._load_state(
                                recurrent_state,
                                state_base_bytes,
                                state_aligned,
                                acc,
                                e_init * slot_stride + head_base,
                                row0,
                                row1,
                                tid,
                            )
                        self._store_state(
                            recurrent_state,
                            state_base_bytes,
                            state_aligned,
                            acc,
                            e_final * slot_stride + head_base,
                            row0,
                            row1,
                            tid,
                        )
                    empty_rank += Int32(self.rows)


class _CommitConvStateKernel:
    """Commit the final 3 raw Q/K/V tokens per sequence into ``conv_state``."""

    def __init__(
        self,
        *,
        heads: int,
        num_householder: int,
        max_seqs: int,
        null_state_index: int | None = None,
        use_pdl: bool = False,
    ) -> None:
        self.heads = int(heads)
        self.num_householder = int(num_householder)
        self.max_seqs = int(max_seqs)
        self.q_dim = self.heads * KEY_HEAD_DIM
        self.k_dim = self.heads * self.num_householder * KEY_HEAD_DIM
        self.v_dim = self.heads * self.num_householder * VALUE_HEAD_DIM
        self.conv_dim = self.q_dim + self.k_dim + self.v_dim
        self.ch_blocks = (
            self.conv_dim + _COMMIT_CONV_THREADS - 1
        ) // _COMMIT_CONV_THREADS
        self.has_null = null_state_index is not None
        self.null_state_index = 0 if null_state_index is None else int(null_state_index)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def _load_raw(
        self,
        q: cute.Pointer,
        k: cute.Pointer,
        v: cute.Pointer,
        tok: Int32,
        ch: Int32,
        qs: Int64,
        ks: Int64,
        vs: Int64,
    ) -> BFloat16:
        t64 = tok.to(Int64)
        out = BFloat16(0.0)
        if ch < Int32(self.q_dim):
            out = BFloat16(q[t64 * qs + ch.to(Int64)])
        elif ch < Int32(self.q_dim + self.k_dim):
            out = BFloat16(k[t64 * ks + (ch - Int32(self.q_dim)).to(Int64)])
        else:
            out = BFloat16(
                v[t64 * vs + (ch - Int32(self.q_dim + self.k_dim)).to(Int64)]
            )
        return out

    @cute.jit
    def __call__(
        self,
        q: cute.Pointer,
        k: cute.Pointer,
        v: cute.Pointer,
        cu_seqlens: cute.Pointer,
        conv_state: cute.Pointer,
        conv_state_indices: cute.Pointer,
        conv_state_is_fresh: cute.Pointer,
        num_seqs: cute.Pointer,
        q_tok_stride: Int64,
        k_tok_stride: Int64,
        v_tok_stride: Int64,
        conv_state_slot_stride: Int64,
        conv_state_ch_stride: Int64,
        conv_idx_stride: Int64,
        conv_fresh_stride: Int64,
        conv_state_width: Int32,
        seq_capacity: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            q,
            k,
            v,
            cu_seqlens,
            conv_state,
            conv_state_indices,
            conv_state_is_fresh,
            num_seqs,
            q_tok_stride,
            k_tok_stride,
            v_tok_stride,
            conv_state_slot_stride,
            conv_state_ch_stride,
            conv_idx_stride,
            conv_fresh_stride,
            conv_state_width,
            seq_capacity,
        ).launch(
            grid=(self.ch_blocks, self.max_seqs, 1),
            block=(_COMMIT_CONV_THREADS, 1, 1),
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q: cute.Pointer,
        k: cute.Pointer,
        v: cute.Pointer,
        cu_seqlens: cute.Pointer,
        conv_state: cute.Pointer,
        conv_state_indices: cute.Pointer,
        conv_state_is_fresh: cute.Pointer,
        num_seqs: cute.Pointer,
        q_tok_stride: Int64,
        k_tok_stride: Int64,
        v_tok_stride: Int64,
        conv_state_slot_stride: Int64,
        conv_state_ch_stride: Int64,
        conv_idx_stride: Int64,
        conv_fresh_stride: Int64,
        conv_state_width: Int32,
        seq_capacity: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        bx, seq, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        ch = Int32(bx) * Int32(_COMMIT_CONV_THREADS) + Int32(tid)
        seq = Int32(seq)
        live_seqs = cutlass.max(
            Int32(0), cutlass.min(num_seqs[Int32(0)].to(Int32), seq_capacity)
        )
        if (seq < live_seqs) & (ch < Int32(self.conv_dim)):
            conv_slot = Int64(conv_state_indices[seq.to(Int64) * conv_idx_stride])
            start = cu_seqlens[seq].to(Int32)
            end = cu_seqlens[seq + Int32(1)].to(Int32)
            q_len = cutlass.max(Int32(0), end - start)
            if (not _is_null_slot(conv_slot, self.has_null, self.null_state_index)) & (
                q_len > Int32(0)
            ):
                is_fresh = conv_state_is_fresh[seq.to(Int64) * conv_fresh_stride].to(
                    Int32
                ) != Int32(0)
                st = (
                    conv_slot * conv_state_slot_stride
                    + ch.to(Int64) * conv_state_ch_stride
                )
                h1 = BFloat16(0.0)
                h2 = BFloat16(0.0)
                if (q_len < Int32(CONV_STATE_LENGTH)) & (not is_fresh):
                    h1 = BFloat16(conv_state[st + Int64(1)])
                    h2 = BFloat16(conv_state[st + Int64(2)])

                out0 = h1
                if q_len >= Int32(3):
                    out0 = self._load_raw(
                        q,
                        k,
                        v,
                        end - Int32(3),
                        ch,
                        q_tok_stride,
                        k_tok_stride,
                        v_tok_stride,
                    )
                elif q_len == Int32(2):
                    out0 = h2
                out1 = (
                    self._load_raw(
                        q,
                        k,
                        v,
                        end - Int32(2),
                        ch,
                        q_tok_stride,
                        k_tok_stride,
                        v_tok_stride,
                    )
                    if q_len >= Int32(2)
                    else h2
                )
                out2 = self._load_raw(
                    q,
                    k,
                    v,
                    end - Int32(1),
                    ch,
                    q_tok_stride,
                    k_tok_stride,
                    v_tok_stride,
                )

                conv_state[st + Int64(0)] = out0
                conv_state[st + Int64(1)] = out1
                conv_state[st + Int64(2)] = out2
                tail = Int32(CONV_STATE_LENGTH)
                while tail < conv_state_width:
                    conv_state[st + tail.to(Int64)] = BFloat16(0.0)
                    tail += Int32(1)


def _conv_launch_args(binding, fuse_conv, conv_w_type, conv_b_type, idx_type):
    if not fuse_conv:
        return (
            _fake_pointer(conv_w_type),
            _fake_pointer(conv_b_type),
            _fake_pointer(BFloat16),
            _fake_pointer(idx_type),
            _fake_pointer(Uint8),
            1,
            1,
            1,
            1,
        )
    return (
        _pointer(binding.conv_weight, conv_w_type),
        _pointer(binding.conv_bias, conv_b_type)
        if binding.conv_bias is not None
        else _fake_pointer(conv_b_type),
        _pointer(binding.conv_state, BFloat16),
        _pointer(binding.conv_state_indices, idx_type),
        _pointer(binding.conv_state_is_fresh, Uint8),
        binding.conv_state.stride(0),
        binding.conv_state.stride(1),
        binding.conv_state_indices.stride(0),
        binding.conv_state_is_fresh.stride(0),
    )


def compile_prefill_kernels(
    layout,
    query,
    ordinal: int,
    *,
    use_pdl: bool | None = None,
) -> tuple:
    """Compile prologue, prepare, recurrence, and optional conv-commit kernels."""
    caps = layout.caps
    pdl = _pdl_enabled(ordinal) if use_pdl is None else bool(use_pdl)
    a_type = _numeric_type(getattr(torch, query.a_dtype))
    b_type = _numeric_type(getattr(torch, query.b_dtype))
    a_log_type = _numeric_type(getattr(torch, query.a_log_dtype))
    dt_bias_type = _numeric_type(getattr(torch, query.dt_bias_dtype))
    idx_type = _numeric_type(getattr(torch, query.state_indices_dtype))
    fuse_conv = bool(caps.fuse_short_conv)
    has_conv_bias = fuse_conv and query.conv_bias_dtype is not None
    conv_w_type = (
        _numeric_type(getattr(torch, query.conv_weight_dtype))
        if fuse_conv
        else BFloat16
    )
    conv_b_type = (
        _numeric_type(getattr(torch, query.conv_bias_dtype))
        if has_conv_bias
        else BFloat16
    )
    conv_idx_type = idx_type if fuse_conv else Int32
    conv_w_is_bf16 = (not fuse_conv) or (query.conv_weight_dtype == "bfloat16")

    # 1. Prologue
    p_key = (
        caps.max_seqs,
        caps.tiles_capacity,
        layout.window_tiles,
        layout.max_windows,
        pdl,
    )
    p_cache = (ordinal, *p_key)
    prologue_fn = _PROLOGUE_CACHE.get(p_cache)
    if prologue_fn is None:
        pk = _PrologueKernel(
            max_seqs=caps.max_seqs,
            tiles_capacity=caps.tiles_capacity,
            window_tiles=layout.window_tiles,
            max_windows=layout.max_windows,
            use_pdl=pdl,
        )
        raise_if_kernel_resolution_frozen("cute.compile", target=pk, cache_key=p_cache)
        raw_p = b12x_compile(
            pk,
            *(_fake_pointer(Int32) for _ in range(8)),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "sequence.gdp_prefill.prologue", 2, p_key
            ),
        )

        def launch_prologue(binding) -> None:
            raw_p(
                _pointer(binding.cu_seqlens, Int32),
                _pointer(binding.num_seqs, Int32),
                _pointer(binding.band_base, Int32),
                _pointer(binding.sorted_seq, Int32),
                _pointer(binding.rank_of, Int32),
                _pointer(binding.pos_seq, Int32),
                _pointer(binding.pos_local, Int32),
                _pointer(binding.window_table, Int32),
                binding.seq_capacity,
                current_cuda_stream(),
            )

        attach_programs(launch_prologue, raw_p)
        _PROLOGUE_CACHE[p_cache] = launch_prologue
        prologue_fn = launch_prologue

    # 2. Prepare
    prep_key = (
        caps.heads,
        caps.num_householder,
        caps.tiles_capacity,
        layout.window_tiles,
        caps.qk_l2norm,
        caps.fused_gate,
        query.a_dtype,
        query.b_dtype,
        query.a_log_dtype,
        query.dt_bias_dtype,
        fuse_conv,
        query.conv_weight_dtype if fuse_conv else None,
        query.conv_bias_dtype if fuse_conv else None,
        caps.conv_round_before_silu if fuse_conv else False,
        query.state_indices_dtype if fuse_conv else None,
        caps.null_state_index if fuse_conv else None,
        pdl,
    )
    prep_cache = (ordinal, *prep_key)
    prepare_fn = _PREPARE_CACHE.get(prep_cache)
    if prepare_fn is None:
        prepk = _PrepareKernel(
            heads=caps.heads,
            num_householder=caps.num_householder,
            tiles_capacity=caps.tiles_capacity,
            window_tiles=layout.window_tiles,
            qk_l2norm=caps.qk_l2norm,
            fused_gate=caps.fused_gate,
            use_pdl=pdl,
            fuse_short_conv=fuse_conv,
            has_conv_bias=has_conv_bias,
            conv_weight_is_bf16=conv_w_is_bf16,
            conv_round_before_silu=caps.conv_round_before_silu,
            null_state_index=caps.null_state_index if fuse_conv else None,
        )
        raise_if_kernel_resolution_frozen(
            "cute.compile", target=prepk, cache_key=prep_cache
        )
        raw_prep = b12x_compile(
            prepk,
            _fake_pointer(BFloat16),
            _fake_pointer(BFloat16),
            _fake_pointer(a_type),
            _fake_pointer(b_type),
            _fake_pointer(a_log_type),
            _fake_pointer(dt_bias_type),
            _fake_pointer(Int32),
            _fake_pointer(Int32),
            _fake_pointer(Int32),
            _fake_pointer(BFloat16),
            _fake_pointer(Float32),
            _fake_pointer(conv_w_type),
            _fake_pointer(conv_b_type),
            _fake_pointer(BFloat16),
            _fake_pointer(conv_idx_type),
            _fake_pointer(Uint8),
            *(Int64(1) for _ in range(8)),
            Float32(1.0),
            Float32(1e-6),
            Int32(0),
            Float32(0.0),
            Int32(0),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "sequence.gdp_prefill.prepare", 3, prep_key
            ),
        )

        def launch_prepare(
            binding,
            *,
            scale: float,
            eps: float,
            decay_lower_bound: float | None,
            window: int,
        ) -> None:
            has_lb = 1 if decay_lower_bound is not None else 0
            lb_val = 0.0 if decay_lower_bound is None else float(decay_lower_bound)
            a_log_ptr = (
                _pointer(binding.A_log, a_log_type)
                if binding.A_log is not None
                else _fake_pointer(a_log_type)
            )
            dt_bias_ptr = (
                _pointer(binding.dt_bias, dt_bias_type)
                if binding.dt_bias is not None
                else _fake_pointer(dt_bias_type)
            )
            (
                cw_ptr,
                cb_ptr,
                cs_ptr,
                ci_ptr,
                cf_ptr,
                cs_slot_stride,
                cs_ch_stride,
                ci_stride,
                cf_stride,
            ) = _conv_launch_args(
                binding, fuse_conv, conv_w_type, conv_b_type, conv_idx_type
            )
            raw_prep(
                _pointer(binding.q, BFloat16),
                _pointer(binding.k, BFloat16),
                _pointer(binding.a, a_type),
                _pointer(binding.b, b_type),
                a_log_ptr,
                dt_bias_ptr,
                _pointer(binding.cu_seqlens, Int32),
                _pointer(binding.pos_seq, Int32),
                _pointer(binding.pos_local, Int32),
                _pointer(binding.ws, BFloat16),
                _pointer(binding.ws, Float32),
                cw_ptr,
                cb_ptr,
                cs_ptr,
                ci_ptr,
                cf_ptr,
                binding.q.stride(0),
                binding.k.stride(0),
                binding.a.stride(0),
                binding.b.stride(0),
                cs_slot_stride,
                cs_ch_stride,
                ci_stride,
                cf_stride,
                float(scale),
                float(eps),
                has_lb,
                lb_val,
                int(window),
                current_cuda_stream(),
            )

        attach_programs(launch_prepare, raw_prep)
        _PREPARE_CACHE[prep_cache] = launch_prepare
        prepare_fn = launch_prepare

    # 3. Recurrence
    rec_key = (
        caps.heads,
        caps.num_householder,
        caps.tiles_capacity,
        layout.window_tiles,
        layout.recurrence_rows,
        layout.v_split,
        layout.stages,
        caps.checkpoint_export,
        caps.null_state_index,
        query.state_indices_dtype,
        fuse_conv,
        query.conv_weight_dtype if fuse_conv else None,
        query.conv_bias_dtype if fuse_conv else None,
        caps.conv_round_before_silu if fuse_conv else False,
        pdl,
    )
    rec_cache = (ordinal, *rec_key)
    recurrence_fn = _RECURRENCE_CACHE.get(rec_cache)
    if recurrence_fn is None:
        rk = _RecurrenceKernel(
            heads=caps.heads,
            num_householder=caps.num_householder,
            tiles_capacity=caps.tiles_capacity,
            window_tiles=layout.window_tiles,
            rows=layout.recurrence_rows,
            v_split=layout.v_split,
            stages=layout.stages,
            checkpoint_export=caps.checkpoint_export,
            null_state_index=caps.null_state_index,
            use_pdl=pdl,
            fuse_short_conv=fuse_conv,
            has_conv_bias=has_conv_bias,
            conv_weight_is_bf16=conv_w_is_bf16,
            conv_round_before_silu=caps.conv_round_before_silu,
        )
        raise_if_kernel_resolution_frozen(
            "cute.compile", target=rk, cache_key=rec_cache
        )
        raw_rec = b12x_compile(
            rk,
            _fake_pointer(BFloat16),
            _fake_pointer(Int32),
            _fake_pointer(Int32),
            _fake_pointer(Int32),
            _fake_pointer(Int32),
            _fake_pointer(idx_type),
            _fake_pointer(idx_type),
            _fake_pointer(idx_type),
            _fake_pointer(Int32),
            _fake_pointer(Int32),
            _fake_pointer(cutlass.Int8),
            _fake_pointer(Float32),
            _fake_pointer(BFloat16),
            _fake_pointer(conv_w_type),
            _fake_pointer(conv_b_type),
            _fake_pointer(BFloat16),
            _fake_pointer(idx_type),
            _fake_pointer(Uint8),
            *(Int64(1) for _ in range(10)),
            Int32(0),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "sequence.gdp_prefill.recurrence", 3, rec_key
            ),
        )

        def launch_recurrence(binding, *, window: int) -> None:
            cp_idx_ptr = (
                _pointer(binding.checkpoint_state_indices, idx_type)
                if binding.checkpoint_state_indices is not None
                else _fake_pointer(idx_type)
            )
            cp_off_ptr = (
                _pointer(binding.checkpoint_offsets, Int32)
                if binding.checkpoint_offsets is not None
                else _fake_pointer(Int32)
            )
            cp_stride = (
                binding.checkpoint_state_indices.stride(0)
                if binding.checkpoint_state_indices is not None
                else 1
            )
            (
                cw_ptr,
                cb_ptr,
                cs_ptr,
                ci_ptr,
                cf_ptr,
                cs_slot_stride,
                cs_ch_stride,
                ci_stride,
                cf_stride,
            ) = _conv_launch_args(
                binding, fuse_conv, conv_w_type, conv_b_type, idx_type
            )
            raw_rec(
                _pointer(binding.v, BFloat16),
                _pointer(binding.cu_seqlens, Int32),
                _pointer(binding.band_base, Int32),
                _pointer(binding.sorted_seq, Int32),
                _pointer(binding.window_table, Int32),
                _pointer(binding.initial_state_indices, idx_type),
                _pointer(binding.final_state_indices, idx_type),
                cp_idx_ptr,
                cp_off_ptr,
                _pointer(binding.num_seqs, Int32),
                _pointer(binding.ws, cutlass.Int8),
                _pointer(binding.recurrent_state, Float32),
                _pointer(binding.output, BFloat16),
                cw_ptr,
                cb_ptr,
                cs_ptr,
                ci_ptr,
                cf_ptr,
                binding.v.stride(0),
                binding.output.stride(0),
                binding.recurrent_state.stride(0),
                binding.initial_state_indices.stride(0),
                binding.final_state_indices.stride(0),
                cp_stride,
                cs_slot_stride,
                cs_ch_stride,
                ci_stride,
                cf_stride,
                int(window),
                binding.seq_capacity,
                current_cuda_stream(),
            )

        attach_programs(launch_recurrence, raw_rec)
        _RECURRENCE_CACHE[rec_cache] = launch_recurrence
        recurrence_fn = launch_recurrence

    if not fuse_conv:
        return (prologue_fn, prepare_fn, recurrence_fn)

    # 4. Commit conv_state (fused short_conv only)
    commit_key = (
        caps.heads,
        caps.num_householder,
        caps.max_seqs,
        caps.null_state_index,
        query.state_indices_dtype,
        pdl,
    )
    commit_cache = (ordinal, *commit_key)
    commit_fn = _COMMIT_CONV_CACHE.get(commit_cache)
    if commit_fn is None:
        ck = _CommitConvStateKernel(
            heads=caps.heads,
            num_householder=caps.num_householder,
            max_seqs=caps.max_seqs,
            null_state_index=caps.null_state_index,
            use_pdl=pdl,
        )
        raise_if_kernel_resolution_frozen(
            "cute.compile", target=ck, cache_key=commit_cache
        )
        raw_commit = b12x_compile(
            ck,
            _fake_pointer(BFloat16),
            _fake_pointer(BFloat16),
            _fake_pointer(BFloat16),
            _fake_pointer(Int32),
            _fake_pointer(BFloat16),
            _fake_pointer(idx_type),
            _fake_pointer(Uint8),
            _fake_pointer(Int32),
            *(Int64(1) for _ in range(7)),
            Int32(CONV_STATE_LENGTH),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "sequence.gdp_prefill.commit_conv_state", 1, commit_key
            ),
        )

        def launch_commit_conv(binding) -> None:
            raw_commit(
                _pointer(binding.q, BFloat16),
                _pointer(binding.k, BFloat16),
                _pointer(binding.v, BFloat16),
                _pointer(binding.cu_seqlens, Int32),
                _pointer(binding.conv_state, BFloat16),
                _pointer(binding.conv_state_indices, idx_type),
                _pointer(binding.conv_state_is_fresh, Uint8),
                _pointer(binding.num_seqs, Int32),
                binding.q.stride(0),
                binding.k.stride(0),
                binding.v.stride(0),
                binding.conv_state.stride(0),
                binding.conv_state.stride(1),
                binding.conv_state_indices.stride(0),
                binding.conv_state_is_fresh.stride(0),
                int(binding.conv_state.shape[2]),
                binding.seq_capacity,
                current_cuda_stream(),
            )

        attach_programs(launch_commit_conv, raw_commit)
        _COMMIT_CONV_CACHE[commit_cache] = launch_commit_conv
        commit_fn = launch_commit_conv

    return (prologue_fn, prepare_fn, recurrence_fn, commit_fn)


def run_prefill(
    binding,
    *,
    programs: tuple,
    scale: float,
    eps: float,
    decay_lower_bound: float | None,
    windows: int,
) -> None:
    prologue, prepare, recurrence = programs[:3]
    prologue(binding)
    for window in range(windows):
        prepare(
            binding,
            scale=scale,
            eps=eps,
            decay_lower_bound=decay_lower_bound,
            window=window,
        )
        recurrence(binding, window=window)
    if len(programs) == 4:
        programs[3](binding)


def clear_caches() -> None:
    _PROLOGUE_CACHE.clear()
    _PREPARE_CACHE.clear()
    _RECURRENCE_CACHE.clear()
    _COMMIT_CONV_CACHE.clear()


__all__ = ["clear_caches", "compile_prefill_kernels", "run_prefill"]
