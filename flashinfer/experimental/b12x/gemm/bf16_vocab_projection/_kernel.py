"""Triton kernels and opaque prepared dispatch for BF16 vocabulary projection."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from b12x.preparation.types import plan_from_handle, require_prepared


_MAX_TILE_M = 4


def _tile_m_for_max_tokens(max_tokens: int) -> int:
    """Return the token-row tile size shared per weight load for a prepared plan."""
    return min(_MAX_TILE_M, max(1, int(max_tokens)))


@triton.jit
def _row_kernel(
    source,
    weight,
    output,
    M,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    N: tl.constexpr,
    TILE_M: tl.constexpr,
):
    vocab_row = tl.program_id(0).to(tl.int64)
    token_base = (tl.program_id(1) * TILE_M).to(tl.int64)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < K
    weights = tl.load(
        weight + vocab_row * K + offsets,
        mask=mask,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    for local_row in tl.static_range(TILE_M):
        token_row = token_base + local_row
        if token_row < M:
            values = tl.load(
                source + token_row * K + offsets,
                mask=mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            tl.store(
                output + token_row * N + vocab_row,
                tl.sum(values * weights, axis=0),
            )


@triton.jit
def _row_loop_kernel(
    source,
    weight,
    output,
    M,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    N: tl.constexpr,
    TILE_M: tl.constexpr,
):
    vocab_row = tl.program_id(0).to(tl.int64)
    token_base = (tl.program_id(1) * TILE_M).to(tl.int64)
    offsets = tl.arange(0, BLOCK_K)
    acc0 = tl.zeros((BLOCK_K,), tl.float32)
    acc1 = tl.zeros((BLOCK_K,), tl.float32)
    acc2 = tl.zeros((BLOCK_K,), tl.float32)
    acc3 = tl.zeros((BLOCK_K,), tl.float32)
    r0 = token_base
    r1 = token_base + 1
    r2 = token_base + 2
    r3 = token_base + 3
    for start in range(0, K, BLOCK_K):
        positions = start + offsets
        mask = positions < K
        weights = tl.load(
            weight + vocab_row * K + positions,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        if r0 < M:
            v0 = tl.load(
                source + r0 * K + positions,
                mask=mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            acc0 += v0 * weights
        if TILE_M > 1 and r1 < M:
            v1 = tl.load(
                source + r1 * K + positions,
                mask=mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            acc1 += v1 * weights
        if TILE_M > 2 and r2 < M:
            v2 = tl.load(
                source + r2 * K + positions,
                mask=mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            acc2 += v2 * weights
        if TILE_M > 3 and r3 < M:
            v3 = tl.load(
                source + r3 * K + positions,
                mask=mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            acc3 += v3 * weights
    if r0 < M:
        tl.store(output + r0 * N + vocab_row, tl.sum(acc0, axis=0))
    if TILE_M > 1 and r1 < M:
        tl.store(output + r1 * N + vocab_row, tl.sum(acc1, axis=0))
    if TILE_M > 2 and r2 < M:
        tl.store(output + r2 * N + vocab_row, tl.sum(acc2, axis=0))
    if TILE_M > 3 and r3 < M:
        tl.store(output + r3 * N + vocab_row, tl.sum(acc3, axis=0))


@torch.library.custom_op("b12x::bf16_vocab_projection", mutates_args=())
def bf16_vocab_projection(
    source: torch.Tensor,
    weight: torch.Tensor,
    plan_handle: int,
) -> torch.Tensor:
    """Execute an already prepared Torch or Triton projection backend."""
    state = require_prepared(
        plan_from_handle(plan_handle), "gemm.bf16_vocab_projection", source.device
    )
    return state.run(source, weight)


@bf16_vocab_projection.register_fake
def _bf16_vocab_projection_fake(
    source: torch.Tensor,
    weight: torch.Tensor,
    plan_handle: int,
) -> torch.Tensor:
    del plan_handle
    return source.new_empty((source.shape[0], weight.shape[0]))


__all__ = ["bf16_vocab_projection"]
