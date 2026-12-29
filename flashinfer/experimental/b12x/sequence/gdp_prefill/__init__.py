"""Chunked WY Gated DeltaProduct (GDP) prefill over a paged recurrent-state pool.

Consumes projected BF16 ``q [T, heads, 128]``, ``k [T, heads, H, 128]``,
``v [T, heads, H, 64]`` and either raw decay/beta logits
``(a, b, A_log, dt_bias)`` (when ``Caps.fused_gate=True``) or precomputed FP32
``(g, beta)`` (when ``Caps.fused_gate=False``). When ``Caps.fuse_short_conv=True``,
fuses a causal 4-tap depthwise short convolution + SiLU over raw Q/K/V and
commits updated 3-token history into ``conv_state``; otherwise convolution is
external. Output RMSNorm and output gating are external.

For each real token, the FP32 recurrent state ``[slot, heads, 64, 128]`` decays
once by ``exp(g)``, applies ``H`` sequential Householder delta-rule updates
with strictly FP32 post-sigmoid ``beta``, and produces BF16 readout
``scale * S @ l2norm(q)``. Within each 16-token chunk, the ``16 * H``
Householder updates are evaluated via exact FP32 block-16 triangular inversion
of ``(I + L)`` and tensor-core WY updates with FP32 state accumulation.

Requests occupy ``cu_seqlens[r]:cu_seqlens[r+1]``. Device scalars ``num_seqs``
and ``num_tokens`` select live work within fixed planned capacity. Negative
state indices and ``Caps.null_state_index`` represent null slots: a null
initial slot supplies zero state, and null final or checkpoint slots suppress
writes. When ``Caps.fuse_short_conv=True``, null ``conv_state_indices``
(negative or equal to ``Caps.null_state_index``) similarly supply zero
convolution history and suppress ``conv_state`` writes while still convolving
live tokens (stateless mode; unlike standalone ``b12x.sequence.short_conv``,
which zeroes outputs for negative slots). Zero-length sequences copy initial
state to final state and leave ``conv_state`` untouched.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..._lib.meta import OpMeta, Provenance, install_lazy_api

META = OpMeta(
    name="gdp_prefill",
    group="sequence",
    api_style="planned",
    entry_points=(
        "Binding",
        "Caps",
        "GdpPrefillConfig",
        "GdpPrefillQuery",
        "Plan",
        "bind",
        "clear_caches",
        "gdp_prefill_fused_conv_out",
        "gdp_prefill_out",
        "invocation_from_tensors",
        "is_supported",
        "plan",
        "reference",
        "run",
    ),
    dtypes=("bf16", "fp32", "int32", "int64"),
    recipes=("gated_delta_product",),
    provenance=Provenance(
        repo="https://github.com/local-inference-lab/flashinfer",
        commit="5a4d39eda",
        paths=(
            "flashinfer/experimental/b12x/sequence/_shared/delta_prefill/_cute_kernels.py",
        ),
    ),
    test_path="tests/experimental/b12x/test_gdp_prefill.py",
    since="1.4.0",
    notes=(
        "SM120- and SM121-verified CuTe-DSL chunked WY Gated DeltaProduct prefill "
        "(K=128, V=64, H=1..4, 16-token chunks, FP32 state and beta); "
        "SM121 defaults to an 8 MiB single-window L2 workspace budget. "
        "Opt-in fuse_short_conv=True fuses causal 4-tap short_conv + SiLU "
        "(conv_round_before_silu=False default; null conv slots run stateless "
        "zero-history mode rather than zeroing outputs)."
    ),
)

if TYPE_CHECKING:
    from .api import (  # noqa: F401
        Binding,
        Caps,
        GdpPrefillConfig,
        GdpPrefillQuery,
        Plan,
        bind,
        clear_caches,
        gdp_prefill_fused_conv_out,
        gdp_prefill_out,
        invocation_from_tensors,
        is_supported,
        plan,
        reference,
        run,
    )

install_lazy_api(globals(), META)
