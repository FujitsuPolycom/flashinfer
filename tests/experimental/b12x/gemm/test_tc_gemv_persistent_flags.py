"""Tests for plan-owned persistent self-resetting split-K TC-GEMV flags.

Verifies:
1. CPU/unit contracts for SplitKFlagsPool (128B cacheline alignment, 8 disjoint
   stream slots, pool-exhaustion fallback, fresh re-materialization, and
   config-invariant persistent residency across candidate tile_n values).
2. Real captured CUDA-graph node inspection via ``cudaGraphGetNodes`` proving
   memset node counts drop from N to 0 across bf16_gemv (single and 43-layer
   router chain), mxfp8_tc_gemv, mxfp8_tc_gemv_rope, nvfp4_tc_gemv, and
   wo_projection (plain, inv_rope, and direct SplitKFlagsPool dispatch), with
   raw ``flags=None`` controls confirming detector sensitivity on every family.
3. Poisoned-scratch (0x5A) + NaN-output 5-round mutated-input replay
   determinism and post-replay zero-flag readback across all four TC-GEMV
   families, including partial M and non-16-aligned N/hidden.
4. Re-preparation fresh-pool isolation, candidate_memory_envelope safety,
   two-plan shared=True coalescing, concurrent 2-stream CUDA-graph replay, and
   pool-exhaustion fallback with overflow graph replay across bf16_gemv,
   blockscaled, and wo_projection.
"""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import cuda.bindings.runtime as cudart
import pytest
import torch

from b12x.gemm import bf16_gemv, blockscaled, wo_projection as wo
from b12x.gemm._shared.tc_flags import (
    SPLITK_FLAG_STREAM_SLOTS,
    SplitKFlagsPool,
    flags_persistent_memory,
    materialize_flags_pool,
    splitk_flags_pool_bytes,
)
from b12x.gemm._shared.wo_mxfp8 import (
    dequantize_mxfp8_rows_torch,
    quantize_wo_projection_weights_mxfp8_torch,
)
from b12x.gemm.bf16_gemv._tensor_core import compile_tc_projection
from b12x.gemm.bf16_gemv._tuning import GemvConfig
from b12x.gemm.blockscaled._epilogues import prepare_tc_gemv_rope, run_tc_gemv_rope
from b12x.gemm.blockscaled._mxfp8_tc_gemv import compile_mxfp8_tc_gemv_rope
from b12x.gemm.blockscaled._tuning import BlockscaledConfig
from b12x.gemm.wo_projection._tc_gemv import (
    compile_grouped_woa_tc_gemv,
    wo_a16_tc_gemv_flags_bytes,
    wo_a16_tc_gemv_splitk_bytes,
)
from b12x.gemm.wo_projection._tuning import WoProjectionConfig
from b12x.preparation import MemoryRequirements, PreparationSession, PreparedCall
from b12x.preparation.types import _plan_scope
from b12x.testing.reference.helpers import require_b12x

from .test_blockscaled_a16 import make_weight


def _graph_node_type_counts(graph: torch.cuda.CUDAGraph) -> dict[str, int]:
    """Inspect real CUDA graph nodes via cudaGraphGetNodes / cudaGraphNodeGetType."""
    raw = graph.raw_cuda_graph()
    err, _, count = cudart.cudaGraphGetNodes(raw, 0)
    assert err == cudart.cudaError_t.cudaSuccess
    err, nodes, count = cudart.cudaGraphGetNodes(raw, count)
    assert err == cudart.cudaError_t.cudaSuccess
    counts: dict[str, int] = {"kernel": 0, "memset": 0, "memcpy": 0, "other": 0}
    for node in nodes[:count]:
        err, ntype = cudart.cudaGraphNodeGetType(node)
        assert err == cudart.cudaError_t.cudaSuccess
        if ntype == cudart.cudaGraphNodeType.cudaGraphNodeTypeKernel:
            counts["kernel"] += 1
        elif ntype == cudart.cudaGraphNodeType.cudaGraphNodeTypeMemset:
            counts["memset"] += 1
        elif ntype == cudart.cudaGraphNodeType.cudaGraphNodeTypeMemcpy:
            counts["memcpy"] += 1
        else:
            counts["other"] += 1
    return counts


def _capture_and_count(
    stream: torch.cuda.Stream, fn
) -> tuple[torch.cuda.CUDAGraph, dict[str, int]]:
    with torch.cuda.stream(stream):
        fn()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=stream):
        fn()
    stream.synchronize()
    return graph, _graph_node_type_counts(graph)


@contextmanager
def _prepared_session(dev: torch.device, *requests):
    sess = PreparationSession(device=dev, autotune=False)
    res = sess.prepare(tuple(requests))
    try:
        yield sess, res
    finally:
        res.close()
        sess.close()


def _poisoned_ws(plan, dev: torch.device) -> torch.Tensor:
    return torch.full(
        (plan.memory_requirements().scratch_nbytes,),
        0x5A,
        dtype=torch.uint8,
        device=dev,
    )


def _bf16_request(plan, name: str, x: torch.Tensor, w: torch.Tensor, out: torch.Tensor):
    return plan.request(
        name=name,
        prepare_call=lambda st: PreparedCall(
            run=lambda: st.run(x, w, out=out),
            output=out,
            owners=(x, w, out),
        ),
    )


def _blockscaled_plan_req(
    recipe: str,
    x: torch.Tensor,
    w,
    out: torch.Tensor,
    probe: torch.Tensor,
    *,
    name: str,
    split_k: int = 4,
    tile_n: int = 16,
):
    cfg = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=tile_n,
        tile_k=64,
        split_k=split_k,
        mma_warps=4,
        a16_backend="tc_gemv",
    )
    plan = blockscaled.plan(
        blockscaled.query_from_call(
            x, w, activation_mode="a16", out=out, workspace=probe
        ),
        override=cfg,
    )
    values, scales, global_scale, _ = blockscaled.weight_parts(w)
    req = plan.request(
        name=name,
        prepare_call=lambda st: PreparedCall(
            run=lambda: st.run(
                x, values, scales, global_scale, out=out, workspace=probe
            ),
            output=out,
            owners=(x, w, out, probe),
        ),
    )
    return plan, req, cfg


def _wo_setup(
    dev: torch.device,
    tokens: int,
    groups: int,
    group_width: int,
    rank: int,
    hidden: int,
    *,
    split_k: int = 4,
):
    src = (
        torch.randn((tokens, groups, group_width), dtype=torch.bfloat16, device=dev)
        * 0.25
    )
    wa = (
        torch.randn((groups, rank, group_width), dtype=torch.bfloat16, device=dev)
        * 0.25
    )
    wb = torch.randn((hidden, groups * rank), dtype=torch.bfloat16, device=dev) * 0.25
    weights = quantize_wo_projection_weights_mxfp8_torch(wa, wb)
    caps = wo.Caps(
        device=dev,
        max_tokens=tokens,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
    )
    cfg = WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=16,
        wo_a_split_k=split_k,
        wo_a_warps=4,
        wo_b_warps=4,
    )
    return src, weights, caps, cfg


def _wo_dequant_reference(src: torch.Tensor, weights) -> torch.Tensor:
    """Independent mathematical reference using dequantized MXFP8 WO-A and WO-B."""
    wa_dec = dequantize_mxfp8_rows_torch(weights.wo_a.values, weights.wo_a.scale_rows)
    wa_grd = wa_dec.unsqueeze(0) if weights.groups == 1 else wa_dec.permute(2, 0, 1)
    wb_dec = dequantize_mxfp8_rows_torch(weights.wo_b.values, weights.wo_b.scale_rows)
    tmp_ref = (
        torch.einsum("tgd,grd->tgr", src.float(), wa_grd.float())
        .reshape(src.shape[0], weights.groups * weights.rank)
        .to(torch.bfloat16)
    )
    return (tmp_ref.float() @ wb_dec.float().T).to(torch.bfloat16)


def _wo_raw_workspace(
    dev: torch.device, tokens: int, groups: int, rank: int, split_k: int
) -> tuple[torch.Tensor, int]:
    splitk_bytes = wo_a16_tc_gemv_splitk_bytes(tokens, groups, rank, split_k)
    flags_bytes = wo_a16_tc_gemv_flags_bytes(groups, rank, split_k)
    raw_ws = torch.full(
        (splitk_bytes + ((flags_bytes + 255) // 256) * 256,),
        0x5A,
        dtype=torch.uint8,
        device=dev,
    )
    return raw_ws, flags_bytes


def _assert_flag_slice_zeroed(pool: SplitKFlagsPool, stream: object) -> None:
    flag_slice = pool.for_stream(stream)
    assert flag_slice is not None
    assert torch.all(flag_slice == 0)


def _assert_pool_exhaustion_replay(
    dev: torch.device,
    pool: SplitKFlagsPool,
    ws: torch.Tensor,
    out: torch.Tensor,
    ref: torch.Tensor,
    make_launch,
    *,
    atol: float,
    rtol: float,
) -> list[torch.cuda.Stream]:
    """Capture & replay in-budget streams (0 memsets) plus 1 overflow stream (>=1 memset)."""
    in_budget = SPLITK_FLAG_STREAM_SLOTS - len(pool._stream_to_slot)
    assert in_budget >= 1
    streams = [torch.cuda.Stream(device=dev) for _ in range(in_budget + 1)]
    for idx, st in enumerate(streams):
        ws.fill_(0x5A)
        out.fill_(float("nan"))
        g, counts = _capture_and_count(st, make_launch(st))
        if idx < in_budget:
            assert counts["memset"] == 0
        else:
            assert counts["memset"] >= 1
        ws.fill_(0x5A)
        out.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize(dev)
        torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)
        if idx < in_budget:
            _assert_flag_slice_zeroed(pool, st)
    return streams


def test_splitk_flags_pool_cpu_alignment_disjointness_and_fallback() -> None:
    assert SPLITK_FLAG_STREAM_SLOTS == 8
    pool = SplitKFlagsPool(24, torch.device("cpu"))
    assert (
        pool.nbytes
        == splitk_flags_pool_bytes(24 * 4)
        == splitk_flags_pool_bytes(24 * 4 - 1)
        == SPLITK_FLAG_STREAM_SLOTS * 128
    )
    seen = []
    stream_keys = [
        SimpleNamespace(cuda_stream=100),
        *range(101, 100 + SPLITK_FLAG_STREAM_SLOTS),
    ]
    for sid in stream_keys:
        view = pool.for_stream(sid)
        assert view is not None
        assert view.shape == (24,)
        assert view.dtype == torch.uint32
        assert view.is_contiguous()
        assert torch.all(view == 0)
        seen.append(view.data_ptr())
    assert len(set(seen)) == SPLITK_FLAG_STREAM_SLOTS
    for i in range(1, len(seen)):
        assert seen[i] - seen[i - 1] >= 128
    assert pool.for_stream(100).data_ptr() == seen[0]
    assert pool.for_stream(SimpleNamespace(cuda_stream=101)).data_ptr() == seen[1]
    assert pool.for_stream(9999) is None

    cpu_pool = SplitKFlagsPool(8, torch.device("cpu"))
    default_view = cpu_pool.for_stream(None)
    assert default_view is not None
    assert default_view.data_ptr() == cpu_pool.for_stream(0).data_ptr()


def test_sf1_materialize_fresh_pool_and_config_invariant_residency() -> None:
    """Re-materializing returns a fresh pool; persistent residency ignores tile_n."""
    fallback = object()
    cold_mem = flags_persistent_memory("test.flags", fallback, 24 * 4, "tc_flags")
    assert cold_mem.key == ("test.flags", fallback)
    assert cold_mem.required_nbytes == splitk_flags_pool_bytes(24 * 4)
    assert cold_mem.resident_nbytes == 0

    existing = SplitKFlagsPool(24, torch.device("cpu"))
    existing.for_stream(111)
    existing.for_stream(222)
    assert len(existing._stream_to_slot) == 2

    class _FakePlan:
        def __init__(self, state):
            self._prepared = SimpleNamespace(closed=False, state=state)

    fake_plan = _FakePlan(SimpleNamespace(tc_flags=existing))
    with _plan_scope(fake_plan):
        fresh = materialize_flags_pool(24 * 4, torch.device("cpu"))
        assert fresh is not existing
        assert fresh.n_blocks == 24
        assert len(fresh._stream_to_slot) == 0

        mem_tile16 = flags_persistent_memory(
            "blockscaled.tc_splitk_flags", fallback, 24 * 4, "tc_flags"
        )
        mem_tile8 = flags_persistent_memory(
            "blockscaled.tc_splitk_flags", fallback, 48 * 4, "tc_flags"
        )
        assert mem_tile16.key == ("blockscaled.tc_splitk_flags", fake_plan)
        assert mem_tile16.resident_nbytes == existing.nbytes
        assert mem_tile8.resident_nbytes == existing.nbytes
        assert (
            MemoryRequirements(persistent=(mem_tile16,)).pending_persistent_nbytes == 0
        )
        combined = MemoryRequirements.sequential(
            (
                MemoryRequirements(persistent=(mem_tile16,)),
                MemoryRequirements(persistent=(mem_tile8,)),
            )
        )
        by_key = combined._persistent_by_key()
        assert by_key[mem_tile16.key].required_nbytes == mem_tile8.required_nbytes
        assert combined.pending_persistent_nbytes == (
            mem_tile8.required_nbytes - existing.nbytes
        )


def test_sf1_reprepare_fresh_pool_candidate_envelope_and_shared_coalescing(
    monkeypatch,
) -> None:
    """Re-preparing yields a fresh pool, tile_n envelope succeeds, shared=True coalesces."""
    dev = require_b12x()
    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "0")
    torch.manual_seed(4051)

    m, k, n = 16, 2048, 512
    w, _, _ = make_weight("mxfp8", n, k)
    x = torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 0.25
    out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    probe = torch.empty((1 << 20,), dtype=torch.uint8, device=dev)
    plan, req, cfg16 = _blockscaled_plan_req("mxfp8", x, w, out, probe, name="bs-sf1")
    cfg8 = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=8,
        tile_k=64,
        split_k=4,
        mma_warps=4,
        a16_backend="tc_gemv",
    )
    with _prepared_session(dev, req) as (sess, _):
        old_pool = plan.prepared.state.tc_flags
        assert isinstance(old_pool, SplitKFlagsPool)
        assert plan.memory_requirements().pending_persistent_nbytes == 0
        for st in [torch.cuda.Stream(device=dev) for _ in range(3)]:
            assert old_pool.for_stream(st) is not None
        assert len(old_pool._stream_to_slot) == 4
        with _plan_scope(plan):
            m16 = plan._memory_requirements(cfg16, sess.device)
            m8 = plan._memory_requirements(cfg8, sess.device)
            combined = MemoryRequirements.sequential((m16, m8))
            assert m16.pending_persistent_nbytes == 0
            assert combined.pending_persistent_nbytes > 0

            # Re-materializing while plan._prepared still holds old_pool (as in
            # PreparationSession._instantiate / _retain_benchmark) must allocate
            # a brand-new SplitKFlagsPool with an empty stream-slot map.
            remat_state = plan._materialize(plan.selection, sess.device)
        new_pool = remat_state.tc_flags
        assert isinstance(new_pool, SplitKFlagsPool)
        assert new_pool is not old_pool
        assert len(new_pool._stream_to_slot) == 0

    # Two-plan PreparationSession shared=True coalescing.
    w_bf = torch.randn((384, 2048), dtype=torch.bfloat16, device=dev) * 0.25
    x_bf = torch.randn((16, 2048), dtype=torch.bfloat16, device=dev) * 0.25
    out_a = torch.empty((16, 384), dtype=torch.float32, device=dev)
    out_b = torch.empty((16, 384), dtype=torch.float32, device=dev)
    q_bf = bf16_gemv.query_from_call(x_bf, w_bf, out=out_a)
    plan_a = bf16_gemv.plan(q_bf, override=GemvConfig(backend="tc", split_k=4))
    plan_b = bf16_gemv.plan(q_bf, override=GemvConfig(backend="tc", split_k=4))
    with _prepared_session(
        dev,
        _bf16_request(plan_a, "shared-a", x_bf, w_bf, out_a),
        _bf16_request(plan_b, "shared-b", x_bf, w_bf, out_b),
    ):
        assert plan_a.prepared is plan_b.prepared
        assert plan_a.prepared.state.tc_flags is plan_b.prepared.state.tc_flags
        assert plan_a.memory_requirements().pending_persistent_nbytes == 0
        ws_a, ws_b = _poisoned_ws(plan_a, dev), _poisoned_ws(plan_b, dev)
        s1, s2 = torch.cuda.Stream(device=dev), torch.cuda.Stream(device=dev)
        g1, c1 = _capture_and_count(
            s1, lambda: bf16_gemv.mm(x_bf, w_bf, plan=plan_a, out=out_a, workspace=ws_a)
        )
        g2, c2 = _capture_and_count(
            s2, lambda: bf16_gemv.mm(x_bf, w_bf, plan=plan_b, out=out_b, workspace=ws_b)
        )
        assert c1["memset"] == 0 and c2["memset"] == 0
        pool = plan_a.prepared.state.tc_flags
        assert pool.for_stream(s1).data_ptr() != pool.for_stream(s2).data_ptr()
        ws_a.fill_(0x5A)
        ws_b.fill_(0x5A)
        out_a.fill_(float("nan"))
        out_b.fill_(float("nan"))
        g1.replay()
        g2.replay()
        torch.cuda.synchronize(dev)
        ref_bf = torch.mm(x_bf, w_bf.T, out_dtype=torch.float32)
        torch.testing.assert_close(out_a, ref_bf, atol=3e-2, rtol=2e-2)
        torch.testing.assert_close(out_b, ref_bf, atol=3e-2, rtol=2e-2)
        _assert_flag_slice_zeroed(pool, s1)
        _assert_flag_slice_zeroed(pool, s2)


def test_bf16_gemv_router_and_43_layer_graph_zero_memset_nodes(monkeypatch) -> None:
    """Router split-K bf16_gemv (single and 43-layer chain) drops N->0 memset nodes."""
    dev = require_b12x()
    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "0")
    torch.manual_seed(4101)
    m, k, n_target, n_draft = 20, 5120, 384, 128
    x = torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 0.25
    w_t = torch.randn((n_target, k), dtype=torch.bfloat16, device=dev) * 0.25
    w_d = torch.randn((n_draft, k), dtype=torch.bfloat16, device=dev) * 0.25
    out_t = torch.empty((m, n_target), dtype=torch.float32, device=dev)
    out_d = torch.empty((m, n_draft), dtype=torch.float32, device=dev)

    plan_t = bf16_gemv.plan(
        bf16_gemv.query_from_call(x, w_t, out=out_t),
        override=GemvConfig(backend="tc", split_k=4),
    )
    plan_d = bf16_gemv.plan(
        bf16_gemv.query_from_call(x, w_d, out=out_d),
        override=GemvConfig(backend="tc", split_k=4),
    )
    with _prepared_session(
        dev,
        _bf16_request(plan_t, "router-t", x, w_t, out_t),
        _bf16_request(plan_d, "router-d", x, w_d, out_d),
    ):
        ws_t, ws_d = _poisoned_ws(plan_t, dev), _poisoned_ws(plan_d, dev)
        stream = torch.cuda.Stream(device=dev)
        ordinal = int(dev.index or 0)

        raw_t = compile_tc_projection(
            ordinal, m, 4, n_target, k, "float32", use_dsmem=False
        )
        raw_d = compile_tc_projection(
            ordinal, m, 4, n_draft, k, "float32", use_dsmem=False
        )
        _, ctrl_single = _capture_and_count(
            stream, lambda: raw_t(x, w_t, out_t, None, scratch=ws_t, flags=None)
        )
        assert ctrl_single["memset"] >= 1 and ctrl_single["kernel"] == 1

        _, treat_single = _capture_and_count(
            stream,
            lambda: bf16_gemv.mm(x, w_t, plan=plan_t, out=out_t, workspace=ws_t),
        )
        assert treat_single["memset"] == 0 and treat_single["kernel"] == 1

        _, ctrl_chain = _capture_and_count(
            stream,
            lambda: (
                [
                    raw_t(x, w_t, out_t, None, scratch=ws_t, flags=None)
                    for _ in range(40)
                ],
                [
                    raw_d(x, w_d, out_d, None, scratch=ws_d, flags=None)
                    for _ in range(3)
                ],
            ),
        )
        assert ctrl_chain["memset"] == 43 and ctrl_chain["kernel"] == 43

        chain_graph, treat_chain = _capture_and_count(
            stream,
            lambda: (
                [
                    bf16_gemv.mm(x, w_t, plan=plan_t, out=out_t, workspace=ws_t)
                    for _ in range(40)
                ],
                [
                    bf16_gemv.mm(x, w_d, plan=plan_d, out=out_d, workspace=ws_d)
                    for _ in range(3)
                ],
            ),
        )
        assert treat_chain["memset"] == 0 and treat_chain["kernel"] == 43

        for r in range(5):
            ws_t.fill_(0x5A)
            ws_d.fill_(0x5A)
            x.copy_(
                torch.randn((m, k), dtype=torch.bfloat16, device=dev) * (0.2 + 0.05 * r)
            )
            out_t.fill_(float("nan"))
            out_d.fill_(float("nan"))
            chain_graph.replay()
            torch.cuda.synchronize(dev)
            torch.testing.assert_close(
                out_t, torch.mm(x, w_t.T, out_dtype=torch.float32), atol=3e-2, rtol=2e-2
            )
            torch.testing.assert_close(
                out_d, torch.mm(x, w_d.T, out_dtype=torch.float32), atol=3e-2, rtol=2e-2
            )
            _assert_flag_slice_zeroed(plan_t.prepared.state.tc_flags, stream)
            _assert_flag_slice_zeroed(plan_d.prepared.state.tc_flags, stream)


@pytest.mark.parametrize("recipe", ["mxfp8", "nvfp4"])
def test_blockscaled_tc_gemv_zero_memset_nodes_and_5_round_poisoned_replay(
    monkeypatch, recipe: str
) -> None:
    """Prepared MXFP8/NVFP4 split-K TC-GEMV (+ MXFP8 RoPE) drops 1->0 memset nodes."""
    dev = require_b12x()
    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "0")
    torch.manual_seed(4200 + (0 if recipe == "mxfp8" else 1))
    m, k, n, split_k = 20, 2048, 512, 4
    w, dec, _ = make_weight(recipe, n, k)
    x = torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 0.25
    out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    probe = torch.empty((1 << 20,), dtype=torch.uint8, device=dev)
    plan, req, _ = _blockscaled_plan_req(
        recipe, x, w, out, probe, name=f"{recipe}-persist", split_k=split_k
    )
    with _prepared_session(dev, req):
        ws = _poisoned_ws(plan, dev)
        stream = torch.cuda.Stream(device=dev)
        ordinal = int(dev.index or 0)
        values, scales, global_scale, _ = blockscaled.weight_parts(w)
        w_vals = values.view(torch.uint8)
        w_scales = scales.view(torch.uint8)
        raw_fn = plan.prepared.state.programs["gemm"]

        if recipe == "mxfp8":
            _, ctrl_counts = _capture_and_count(
                stream,
                lambda: raw_fn(x, w_vals, w_scales, out, ws, None, stream.cuda_stream),
            )
        else:
            _, ctrl_counts = _capture_and_count(
                stream,
                lambda: raw_fn(
                    x,
                    w_vals,
                    w_scales,
                    global_scale,
                    out,
                    ws,
                    None,
                    stream.cuda_stream,
                ),
            )
        assert ctrl_counts["memset"] >= 1 and ctrl_counts["kernel"] == 1

        graph, counts = _capture_and_count(
            stream, lambda: blockscaled.mm(x, w, plan=plan, out=out, workspace=ws)
        )
        assert counts["memset"] == 0 and counts["kernel"] == 1

        pool = plan.prepared.state.tc_flags
        for r in range(5):
            ws.fill_(0x5A)
            x.copy_(
                torch.randn((m, k), dtype=torch.bfloat16, device=dev) * (0.2 + 0.03 * r)
            )
            out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize(dev)
            torch.testing.assert_close(
                out, (x.float() @ dec.T).to(torch.bfloat16), atol=5e-2, rtol=3e-2
            )
            _assert_flag_slice_zeroed(pool, stream)

        if recipe == "mxfp8":
            rope_runner = prepare_tc_gemv_rope(plan, head_dim=512, rope_dim=64)
            assert rope_runner is not None
            cos_sin = torch.zeros((m, 64), dtype=torch.float32, device=dev)
            cos_sin[:, :32] = 1.0

            raw_rope = compile_mxfp8_tc_gemv_rope(
                ordinal, n, k, k, m, split_k, 4, 16, 512, 64, use_dsmem=False
            )
            _, ctrl_rope = _capture_and_count(
                stream,
                lambda: raw_rope(
                    x, w_vals, w_scales, out, cos_sin, ws, None, stream.cuda_stream
                ),
            )
            assert ctrl_rope["memset"] >= 1 and ctrl_rope["kernel"] == 1

            rope_graph, rope_counts = _capture_and_count(
                stream,
                lambda: run_tc_gemv_rope(
                    rope_runner, x, w_vals, w_scales, out, cos_sin, ws, stream=stream
                ),
            )
            assert rope_counts["memset"] == 0 and rope_counts["kernel"] == 1
            for r in range(5):
                ws.fill_(0x5A)
                x.copy_(
                    torch.randn((m, k), dtype=torch.bfloat16, device=dev)
                    * (0.2 + 0.02 * r)
                )
                out.fill_(float("nan"))
                rope_graph.replay()
                torch.cuda.synchronize(dev)
                torch.testing.assert_close(
                    out, (x.float() @ dec.T).to(torch.bfloat16), atol=5e-2, rtol=3e-2
                )
                _assert_flag_slice_zeroed(pool, stream)

            for rows in (1, 7, 13, 20, 3):
                ws.fill_(0x5A)
                out_sub = torch.full(
                    (rows, n), float("nan"), dtype=torch.bfloat16, device=dev
                )
                run_tc_gemv_rope(
                    rope_runner,
                    x[:rows],
                    w_vals,
                    w_scales,
                    out_sub,
                    cos_sin[:rows],
                    ws,
                    stream=stream,
                )
                stream.synchronize()
                torch.testing.assert_close(
                    out_sub,
                    (x[:rows].float() @ dec.T).to(torch.bfloat16),
                    atol=5e-2,
                    rtol=3e-2,
                )
                _assert_flag_slice_zeroed(pool, stream)

    # Partial-M and non-16-aligned N (504 % 16 == 8) for MXFP8 and NVFP4.
    n_non16 = 504
    w_n, dec_n, _ = make_weight(recipe, n_non16, k)
    out_n = torch.empty((m, n_non16), dtype=torch.bfloat16, device=dev)
    plan_n, req_n, _ = _blockscaled_plan_req(
        recipe, x, w_n, out_n, probe, name=f"{recipe}-non16", split_k=split_k
    )
    with _prepared_session(dev, req_n):
        ws_n = _poisoned_ws(plan_n, dev)
        for rows in (1, 7, 13, 20, 3):
            ws_n.fill_(0x5A)
            out_sub = torch.full(
                (rows, n_non16), float("nan"), dtype=torch.bfloat16, device=dev
            )
            blockscaled.mm(x[:rows], w_n, plan=plan_n, out=out_sub, workspace=ws_n)
            torch.cuda.synchronize(dev)
            torch.testing.assert_close(
                out_sub,
                (x[:rows].float() @ dec_n.T).to(torch.bfloat16),
                atol=5e-2,
                rtol=3e-2,
            )
            _assert_flag_slice_zeroed(plan_n.prepared.state.tc_flags, None)


def test_wo_projection_a16_tc_gemv_zero_memset_inv_rope_and_direct_pool(
    monkeypatch,
) -> None:
    """WO A16 plain, inv_rope, direct SplitKFlagsPool, partial-M, and non-16 hidden."""
    dev = require_b12x()
    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "0")
    torch.manual_seed(4301)
    tokens, groups, group_width, rank, hidden = 20, 2, 2048, 256, 504
    src, weights, caps, cfg = _wo_setup(
        dev, tokens, groups, group_width, rank, hidden, split_k=4
    )
    decl = wo.plan(caps, invocation={"dynamic_tokens": True}, override=cfg)
    out = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=dev)
    ref = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=dev)

    def _prep_plain(state):
        (spec,) = state._scratch_state.scratch_specs()
        sc = torch.full(spec.shape, 0x5A, dtype=spec.dtype, device=spec.device)
        b = state.bind(scratch=sc, source_tgd=src, weights=weights, out=ref)
        return PreparedCall(run=lambda: state.run(b), output=ref, owners=(sc, b))

    with _prepared_session(
        dev, decl.request(name="wo-persist", prepare_call=_prep_plain)
    ):
        (spec,) = decl.memory_requirements().scratch
        sc = torch.full(spec.shape, 0x5A, dtype=spec.dtype, device=spec.device)
        bind = wo.bind(decl, scratch=sc, source_tgd=src, weights=weights, out=out)
        bind_ref = wo.bind(decl, scratch=sc, source_tgd=src, weights=weights, out=ref)
        stream = torch.cuda.Stream(device=dev)
        ordinal = int(dev.index or 0)

        raw_woa = compile_grouped_woa_tc_gemv(
            ordinal, groups, rank, group_width, tokens, 4, 4, use_dsmem=False
        )
        raw_ws, flags_bytes = _wo_raw_workspace(dev, tokens, groups, rank, 4)
        tmp_ctrl = torch.empty(
            (tokens, groups * rank), dtype=torch.bfloat16, device=dev
        )
        tmp_direct = torch.empty_like(tmp_ctrl)
        _, ctrl_woa = _capture_and_count(
            stream,
            lambda: raw_woa(
                src,
                None,
                None,
                weights.wo_a.values,
                weights.wo_a.scale_mma,
                tmp_ctrl,
                raw_ws,
                None,
                stream.cuda_stream,
            ),
        )
        assert ctrl_woa["memset"] >= 1 and ctrl_woa["kernel"] == 1

        direct_pool = SplitKFlagsPool(flags_bytes // 4, dev)
        direct_graph, direct_counts = _capture_and_count(
            stream,
            lambda: raw_woa(
                src,
                None,
                None,
                weights.wo_a.values,
                weights.wo_a.scale_mma,
                tmp_direct,
                raw_ws,
                direct_pool,
                stream.cuda_stream,
            ),
        )
        assert direct_counts["memset"] == 0 and direct_counts["kernel"] == 1

        graph, counts = _capture_and_count(
            stream, lambda: wo.run(binding=bind, plan=decl, stream=stream)
        )
        assert counts["memset"] == 0 and counts["kernel"] == 2

        pool = decl.prepared.state.a16_woa_flags
        for r in range(5):
            src.copy_(torch.randn_like(src) * (0.2 + 0.03 * r))
            raw_ws.fill_(0x5A)
            tmp_ctrl.fill_(float("nan"))
            raw_woa(
                src,
                None,
                None,
                weights.wo_a.values,
                weights.wo_a.scale_mma,
                tmp_ctrl,
                raw_ws,
                None,
                stream.cuda_stream,
            )
            stream.synchronize()
            raw_ws.fill_(0x5A)
            tmp_direct.fill_(float("nan"))
            direct_graph.replay()
            torch.cuda.synchronize(dev)
            torch.testing.assert_close(tmp_direct, tmp_ctrl, atol=0, rtol=0)
            _assert_flag_slice_zeroed(direct_pool, stream)

            sc.fill_(0x5A)
            wo.run(binding=bind_ref, plan=decl)
            torch.cuda.synchronize(dev)
            sc.fill_(0x5A)
            out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize(dev)
            torch.testing.assert_close(out, ref, atol=0, rtol=0)
            torch.testing.assert_close(
                out, _wo_dequant_reference(src, weights), atol=1.5e-1, rtol=5e-2
            )
            _assert_flag_slice_zeroed(pool, stream)

        for rows in (1, 7, 13, 20):
            sc.fill_(0x5A)
            out_sub = torch.full(
                (rows, hidden), float("nan"), dtype=torch.bfloat16, device=dev
            )
            b_sub = wo.bind(
                decl, scratch=sc, source_tgd=src[:rows], weights=weights, out=out_sub
            )
            wo.run(binding=b_sub, plan=decl, stream=stream)
            stream.synchronize()
            torch.testing.assert_close(
                out_sub,
                _wo_dequant_reference(src[:rows], weights),
                atol=1.5e-1,
                rtol=5e-2,
            )
            _assert_flag_slice_zeroed(pool, stream)

    # Prepared WO inv_rope: flags=None control vs 0-memset persistent graph + 5-round replay.
    heads_per_group, nope_dim, rope_dim = 4, 448, 64
    o_inv = (
        torch.randn(
            (tokens, groups * heads_per_group, nope_dim + rope_dim),
            dtype=torch.bfloat16,
            device=dev,
        )
        * 0.25
    )
    positions = torch.arange(tokens, dtype=torch.int64, device=dev)
    cos_sin_cache = torch.zeros((tokens + 4, rope_dim), dtype=torch.float32, device=dev)
    cos_sin_cache[:, : rope_dim // 2] = 1.0
    decl_inv = wo.plan(
        caps,
        invocation={
            "operation": "inv_rope",
            "heads_per_group": heads_per_group,
            "nope_dim": nope_dim,
            "rope_dim": rope_dim,
            "positions_dtype": "int64",
            "cos_sin_dtype": "float32",
        },
        override=cfg,
    )
    out_inv = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=dev)
    ref_inv = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=dev)

    def _prep_inv(state):
        (spec,) = state._scratch_state.scratch_specs()
        sc = torch.full(spec.shape, 0x5A, dtype=spec.dtype, device=spec.device)
        b = state.bind_inv_rope(
            scratch=sc,
            o=o_inv,
            positions=positions,
            cos_sin_cache=cos_sin_cache,
            weights=weights,
            heads_per_group=heads_per_group,
            nope_dim=nope_dim,
            rope_dim=rope_dim,
            out=ref_inv,
        )
        return PreparedCall(
            run=lambda: state.run_inv_rope(b), output=ref_inv, owners=(sc, b)
        )

    with _prepared_session(
        dev, decl_inv.request(name="wo-inv-persist", prepare_call=_prep_inv)
    ):
        (spec_inv,) = decl_inv.memory_requirements().scratch
        sc_inv = torch.full(spec_inv.shape, 0x5A, dtype=spec_inv.dtype, device=dev)
        bind_inv = wo.bind_inv_rope(
            decl_inv,
            scratch=sc_inv,
            o=o_inv,
            positions=positions,
            cos_sin_cache=cos_sin_cache,
            weights=weights,
            heads_per_group=heads_per_group,
            nope_dim=nope_dim,
            rope_dim=rope_dim,
            out=out_inv,
        )
        stream_inv = torch.cuda.Stream(device=dev)
        ordinal = int(dev.index or 0)
        raw_inv = compile_grouped_woa_tc_gemv(
            ordinal,
            groups,
            rank,
            group_width,
            tokens,
            4,
            4,
            fuse_inv_rope=True,
            head_dim=nope_dim + rope_dim,
            nope_dim=nope_dim,
            rope_dim=rope_dim,
            positions_dtype="int64",
            use_dsmem=False,
        )
        raw_ws_inv, _ = _wo_raw_workspace(dev, tokens, groups, rank, 4)
        tmp_inv_ctrl = torch.empty(
            (tokens, groups * rank), dtype=torch.bfloat16, device=dev
        )
        _, ctrl_inv = _capture_and_count(
            stream_inv,
            lambda: raw_inv(
                o_inv,
                positions,
                cos_sin_cache,
                weights.wo_a.values,
                weights.wo_a.scale_mma,
                tmp_inv_ctrl,
                raw_ws_inv,
                None,
                stream_inv.cuda_stream,
            ),
        )
        assert ctrl_inv["memset"] >= 1 and ctrl_inv["kernel"] == 1

        inv_graph, inv_counts = _capture_and_count(
            stream_inv,
            lambda: wo.run_inv_rope(binding=bind_inv, plan=decl_inv, stream=stream_inv),
        )
        assert inv_counts["memset"] == 0 and inv_counts["kernel"] == 2

        inv_pool = decl_inv.prepared.state.a16_woa_flags
        wo_b_fn = decl_inv.prepared.state.a16_wo_b
        for r in range(5):
            o_inv.copy_(torch.randn_like(o_inv) * (0.2 + 0.03 * r))
            raw_ws_inv.fill_(0x5A)
            tmp_inv_ctrl.fill_(float("nan"))
            ref_inv.fill_(float("nan"))
            raw_inv(
                o_inv,
                positions,
                cos_sin_cache,
                weights.wo_a.values,
                weights.wo_a.scale_mma,
                tmp_inv_ctrl,
                raw_ws_inv,
                None,
                stream_inv.cuda_stream,
            )
            wo_b_fn(
                tmp_inv_ctrl,
                weights.wo_b.values,
                weights.wo_b.scale_mma,
                ref_inv,
                None,
                None,
                stream_inv.cuda_stream,
            )
            stream_inv.synchronize()

            sc_inv.fill_(0x5A)
            out_inv.fill_(float("nan"))
            inv_graph.replay()
            torch.cuda.synchronize(dev)
            torch.testing.assert_close(out_inv, ref_inv, atol=0, rtol=0)
            torch.testing.assert_close(
                out_inv,
                _wo_dequant_reference(
                    o_inv.reshape(tokens, groups, group_width), weights
                ),
                atol=1.5e-1,
                rtol=5e-2,
            )
            _assert_flag_slice_zeroed(inv_pool, stream_inv)


def test_bf16_gemv_partial_m_non16_n_exhaustion_replay_and_dual_stream(
    monkeypatch,
) -> None:
    """Partial M, non-16 N, exact slot-boundary exhaustion + replay, and 2-stream graph."""
    dev = require_b12x()
    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "0")
    torch.manual_seed(4401)
    max_m, k, n = 20, 2048, 380  # N % 16 == 12 (partial tail tile)
    w = torch.randn((n, k), dtype=torch.bfloat16, device=dev) * 0.25
    x_full = torch.randn((max_m, k), dtype=torch.bfloat16, device=dev) * 0.25
    out_full = torch.empty((max_m, n), dtype=torch.float32, device=dev)
    decl = bf16_gemv.plan(
        bf16_gemv.query_from_call(x_full, w, out=out_full),
        override=GemvConfig(backend="tc", split_k=4),
    )
    with _prepared_session(
        dev, _bf16_request(decl, "bf16-partial", x_full, w, out_full)
    ):
        ws = _poisoned_ws(decl, dev)
        pool = decl.prepared.state.tc_flags
        assert len(pool._stream_to_slot) == 1

        for rows in (1, 7, 13, 20, 3):
            ws.fill_(0x5A)
            x_sub = x_full[:rows]
            out_sub = torch.full(
                (rows, n), float("nan"), dtype=torch.float32, device=dev
            )
            bf16_gemv.mm(x_sub, w, plan=decl, out=out_sub, workspace=ws)
            torch.cuda.synchronize(dev)
            torch.testing.assert_close(
                out_sub,
                torch.mm(x_sub, w.T, out_dtype=torch.float32),
                atol=3e-2,
                rtol=2e-2,
            )
            _assert_flag_slice_zeroed(pool, None)
        assert len(pool._stream_to_slot) == 1

        ref_full = torch.mm(x_full, w.T, out_dtype=torch.float32)
        streams = _assert_pool_exhaustion_replay(
            dev,
            pool,
            ws,
            out_full,
            ref_full,
            lambda _st: lambda: bf16_gemv.mm(
                x_full, w, plan=decl, out=out_full, workspace=ws
            ),
            atol=3e-2,
            rtol=2e-2,
        )

        # Concurrent 2-stream CUDA graph on the SAME plan has 0 memset nodes.
        s_main, s_aux = streams[0], streams[1]
        ws_a, ws_b = torch.full_like(ws, 0x5A), torch.full_like(ws, 0x5A)
        out_a, out_b = torch.empty_like(out_full), torch.empty_like(out_full)
        w_b = torch.randn((n, k), dtype=torch.bfloat16, device=dev) * 0.25
        ev_fork, ev_join = torch.cuda.Event(), torch.cuda.Event()

        def _dual() -> None:
            ev_fork.record(s_main)
            s_aux.wait_event(ev_fork)
            bf16_gemv.mm(x_full, w, plan=decl, out=out_a, workspace=ws_a)
            with torch.cuda.stream(s_aux):
                bf16_gemv.mm(x_full, w_b, plan=decl, out=out_b, workspace=ws_b)
                ev_join.record(s_aux)
            s_main.wait_event(ev_join)

        dual_graph, dual_counts = _capture_and_count(s_main, _dual)
        assert dual_counts["memset"] == 0 and dual_counts["kernel"] == 2
        ref_a = torch.mm(x_full, w.T, out_dtype=torch.float32)
        ref_b = torch.mm(x_full, w_b.T, out_dtype=torch.float32)
        for _ in range(50):
            ws_a.fill_(0x5A)
            ws_b.fill_(0x5A)
            out_a.fill_(float("nan"))
            out_b.fill_(float("nan"))
            dual_graph.replay()
            torch.cuda.synchronize(dev)
            torch.testing.assert_close(out_a, ref_a, atol=3e-2, rtol=2e-2)
            torch.testing.assert_close(out_b, ref_b, atol=3e-2, rtol=2e-2)
        _assert_flag_slice_zeroed(pool, s_main)
        _assert_flag_slice_zeroed(pool, s_aux)


def test_blockscaled_and_wo_pool_exhaustion_fallback_graph_replay(monkeypatch) -> None:
    """Blockscaled (MXFP8) and WO A16 overflow streams fall back and replay cleanly."""
    dev = require_b12x()
    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "0")
    torch.manual_seed(4501)

    m, k, n = 16, 2048, 512
    w, dec, _ = make_weight("mxfp8", n, k)
    x = torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 0.25
    out_bs = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    probe = torch.empty((1 << 20,), dtype=torch.uint8, device=dev)
    bs_plan, bs_req, _ = _blockscaled_plan_req(
        "mxfp8", x, w, out_bs, probe, name="bs-exhaust"
    )
    with _prepared_session(dev, bs_req):
        ws = _poisoned_ws(bs_plan, dev)
        _assert_pool_exhaustion_replay(
            dev,
            bs_plan.prepared.state.tc_flags,
            ws,
            out_bs,
            (x.float() @ dec.T).to(torch.bfloat16),
            lambda _st: lambda: blockscaled.mm(
                x, w, plan=bs_plan, out=out_bs, workspace=ws
            ),
            atol=5e-2,
            rtol=3e-2,
        )

    tokens, groups, group_width, rank, hidden = 16, 2, 2048, 256, 512
    src, weights, caps, wo_cfg = _wo_setup(
        dev, tokens, groups, group_width, rank, hidden, split_k=4
    )
    wo_decl = wo.plan(caps, override=wo_cfg)
    out_wo = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=dev)

    def _prep_wo(state):
        (spec,) = state._scratch_state.scratch_specs()
        sc = torch.full(spec.shape, 0x5A, dtype=spec.dtype, device=spec.device)
        b = state.bind(scratch=sc, source_tgd=src, weights=weights, out=out_wo)
        return PreparedCall(run=lambda: state.run(b), output=out_wo, owners=(sc, b))

    with _prepared_session(
        dev, wo_decl.request(name="wo-exhaust", prepare_call=_prep_wo)
    ):
        (spec,) = wo_decl.memory_requirements().scratch
        sc = torch.full(spec.shape, 0x5A, dtype=spec.dtype, device=dev)
        bind = wo.bind(wo_decl, scratch=sc, source_tgd=src, weights=weights, out=out_wo)
        _assert_pool_exhaustion_replay(
            dev,
            wo_decl.prepared.state.a16_woa_flags,
            sc,
            out_wo,
            _wo_dequant_reference(src, weights),
            lambda st: lambda: wo.run(binding=bind, plan=wo_decl, stream=st),
            atol=1.5e-1,
            rtol=5e-2,
        )
