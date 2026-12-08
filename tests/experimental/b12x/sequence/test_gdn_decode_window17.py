"""Unmocked CPU + SM12x GPU tests for gdn_decode state_index_columns up to 17 (limit <= 32)."""

from __future__ import annotations

import pytest
import torch

from b12x.preparation import PreparedCall, prepare_default
from b12x.sequence import gdn_decode, short_conv
from b12x.sequence.gdn_decode import reference as gdn_ref

SENTINEL_U8 = 0xA5
_MAX_VRAM_BYTES = int(1.50 * (1 << 30))


def _require_sm12x() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA GPU")
    dev = torch.device("cuda", 0)
    major, minor = torch.cuda.get_device_capability(dev)
    if major != 12 or minor not in (0, 1):
        pytest.skip(f"requires SM120/SM121 GPU, found sm_{major}{minor}")
    return dev


def _guarded_alloc(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    pad_bytes: int = 4096,
):
    elem_bytes = torch.empty((), dtype=dtype).element_size()
    nbytes = elem_bytes
    for d in shape:
        nbytes *= d
    raw = torch.full(
        (pad_bytes + nbytes + pad_bytes,), SENTINEL_U8, dtype=torch.uint8, device=device
    )
    view = raw[pad_bytes : pad_bytes + nbytes].view(dtype).view(shape)
    return raw, view, pad_bytes, nbytes


def _check_guards(name: str, raw: torch.Tensor, pad_bytes: int, nbytes: int) -> None:
    assert bool((raw[:pad_bytes] == SENTINEL_U8).all().item()), (
        f"{name}: LOW guard corrupted"
    )
    assert bool((raw[pad_bytes + nbytes :] == SENTINEL_U8).all().item()), (
        f"{name}: HIGH guard corrupted"
    )


def test_gdn_decode_state_index_columns_validation_limits() -> None:
    """Verify Caps/GdnQuery accept columns up to 32 and reject > 32."""
    dev = torch.device("cuda", 0)
    for cols in (1, 4, 8, 12, 13, 16, 17, 32):
        caps = gdn_decode.Caps(
            device=dev,
            max_tokens=cols,
            max_seqs=1,
            max_state_slots=2,
            key_heads=2,
            value_heads=2,
            state_index_columns=cols,
            gate_activation="sigmoid",
            null_state_index=0,
            recover_speculative_state=True,
        )
        assert caps.state_index_columns == cols

    with pytest.raises(ValueError, match="at most 32"):
        gdn_decode.Caps(
            device=dev,
            max_tokens=1,
            max_seqs=1,
            max_state_slots=2,
            key_heads=2,
            value_heads=2,
            state_index_columns=33,
        )


def _run_gdn_window_case(
    *,
    label: str,
    window: int,
    max_spec: int,
    max_seqs: int,
    max_tokens: int,
    seq_lens: list[int],
    accept_lens: list[int],
    slot_ids: list[int],
    zero_init_state: bool = False,
    test_fused: bool = True,
    test_graph: bool = True,
    heads: int = 8,
    max_slots: int = 12,
) -> None:
    device = _require_sm12x()
    torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(
        42 + window * 100 + sum(seq_lens) * 7 + (1 if zero_init_state else 0)
    )

    total_toks = sum(seq_lens)
    assert total_toks <= max_tokens
    assert len(seq_lens) == max_seqs

    g_state_u, state_u, p_s, n_s = _guarded_alloc(
        (max_slots, heads, 128, 128), torch.float32, device
    )
    g_state_f, state_f, p_sf, n_sf = _guarded_alloc(
        (max_slots, heads, 128, 128), torch.float32, device
    )
    if zero_init_state:
        state_u.zero_()
    else:
        state_u.copy_(torch.randn_like(state_u) * 0.2)
    state_f.copy_(state_u)
    state_ref = state_u.clone()

    g_out_u, out_u, p_ou, n_ou = _guarded_alloc(
        (max_tokens, heads, 128), torch.bfloat16, device
    )
    g_out_f, out_f, p_of, n_of = _guarded_alloc(
        (max_tokens, heads, 128), torch.bfloat16, device
    )
    out_u.zero_()
    out_f.zero_()

    g_corr_u, corr_u, p_cu, n_cu = _guarded_alloc(
        (max_slots, heads, window, 128), torch.float32, device
    )
    g_kg_u, kg_u, p_ku, n_ku = _guarded_alloc(
        (max_slots, heads, window, 256), torch.bfloat16, device
    )
    corr_u.zero_()
    kg_u.zero_()

    g_corr_f, corr_f, p_cf, n_cf = _guarded_alloc(
        (max_slots, heads, window, 128), torch.float32, device
    )
    g_kg_f, kg_f, p_kf, n_kf = _guarded_alloc(
        (max_slots, heads, window, 256), torch.bfloat16, device
    )
    corr_f.zero_()
    kg_f.zero_()

    width = heads * 128
    channels = 3 * width
    conv_cap = 3 + max_spec
    g_conv_u, conv_state_u, p_cvu, n_cvu = _guarded_alloc(
        (max_slots, channels, conv_cap), torch.bfloat16, device
    )
    g_conv_f, conv_state_f, p_cvf, n_cvf = _guarded_alloc(
        (max_slots, channels, conv_cap), torch.bfloat16, device
    )
    conv_state_u.copy_(torch.randn_like(conv_state_u) * 0.25)
    conv_state_init = conv_state_u.clone()
    conv_state_f.copy_(conv_state_init)

    qkv_in = (
        torch.randn((max_tokens, channels), dtype=torch.bfloat16, device=device) * 0.25
    ).contiguous()
    conv_weight = (
        torch.randn((channels, 4), dtype=torch.bfloat16, device=device) * 0.25
    ).contiguous()
    mixed_u = torch.empty((max_tokens, channels), dtype=torch.bfloat16, device=device)
    raw_g = (
        torch.randn((max_tokens, heads, 128), dtype=torch.bfloat16, device=device)
        * 0.25
    ).contiguous()
    raw_beta = (
        torch.randn((max_tokens, heads), dtype=torch.bfloat16, device=device) * 0.25
    ).contiguous()
    z = (
        torch.randn((max_tokens, heads, 128), dtype=torch.bfloat16, device=device)
        * 0.25
    ).contiguous()
    A_log = (
        torch.randn((heads,), dtype=torch.float32, device=device) * 0.2
    ).contiguous()
    dt_bias = (
        torch.randn((heads, 128), dtype=torch.float32, device=device) * 0.2
    ).contiguous()
    norm_weight = (
        torch.randn((128,), dtype=torch.bfloat16, device=device) * 0.25 + 1.0
    ).contiguous()

    starts = [0]
    for sl in seq_lens:
        starts.append(starts[-1] + sl)
    qsl = torch.tensor(starts, dtype=torch.int32, device=device)
    num_acc = torch.ones((max_seqs,), dtype=torch.int32, device=device)
    state_idx = torch.zeros((max_seqs, window), dtype=torch.int64, device=device)
    conv_slots = torch.zeros((max_seqs,), dtype=torch.int64, device=device)
    fresh = torch.zeros((max_seqs,), dtype=torch.bool, device=device)
    for i, s_id in enumerate(slot_ids):
        state_idx[i, 0] = s_id
        conv_slots[i] = s_id
    num_seqs = torch.tensor([max_seqs], dtype=torch.int32, device=device)
    num_tokens = torch.tensor([total_toks], dtype=torch.int32, device=device)

    conv_caps = short_conv.Caps(
        device=device,
        mode="decode",
        channels=channels,
        kernel_size=4,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=max_slots,
        max_speculative_tokens=max_spec,
    )
    conv_kwargs_u = dict(
        x=qkv_in,
        conv_weight=conv_weight,
        query_start_loc=qsl,
        state_slot_ids=conv_slots,
        state_is_fresh=fresh,
        num_accepted_tokens=num_acc,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        conv_state=conv_state_u,
        out=mixed_u,
    )
    conv_plan = short_conv.plan(
        conv_caps, invocation=short_conv.invocation_from_tensors(**conv_kwargs_u)
    )

    gdn_caps = gdn_decode.Caps(
        device=device,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=max_slots,
        key_heads=heads,
        value_heads=heads,
        state_index_columns=window,
        gate_activation="sigmoid",
        null_state_index=0,
        recover_speculative_state=True,
    )
    gdn_kwargs_u = dict(
        mixed_qkv=mixed_u,
        raw_g=raw_g,
        raw_beta=raw_beta,
        z=z,
        A_log=A_log,
        dt_bias=dt_bias,
        norm_weight=norm_weight,
        recurrent_state=state_u,
        query_start_loc=qsl,
        num_accepted_tokens=num_acc,
        state_indices=state_idx,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        output=out_u,
        correction_cache=corr_u,
        kg_cache=kg_u,
    )
    gdn_plan = gdn_decode.plan(
        gdn_caps,
        invocation=gdn_decode.invocation_from_tensors(gdn_caps, **gdn_kwargs_u),
    )

    fused_plan = None
    if test_fused:
        fused_plan = gdn_decode.plan_kda_fused_verify(
            gdn_plan,
            conv_plan,
            conv_weight=conv_weight,
            norm_weight=norm_weight,
            conv_state=conv_state_f,
        )

    plans = [conv_plan, gdn_plan] + ([fused_plan] if fused_plan is not None else [])
    for idx, p in enumerate(plans):
        prepare_default(
            p.request(
                name=f"{label}_{idx}",
                prepare_call=lambda _state: PreparedCall(run=lambda: None),
            )
        )

    conv_scratch = torch.empty(
        (conv_plan.scratch_specs()[0].nbytes,), dtype=torch.uint8, device=device
    )
    gdn_scratch = torch.empty(
        (sum(s.nbytes for s in gdn_plan.scratch_specs()),),
        dtype=torch.uint8,
        device=device,
    )

    conv_b_u = short_conv.bind(conv_plan, scratch=conv_scratch, **conv_kwargs_u)
    gdn_b_u = gdn_decode.bind_kda(gdn_plan, scratch=gdn_scratch, **gdn_kwargs_u)

    short_conv.run(conv_b_u)
    gdn_decode.run_kda(gdn_b_u, lower_bound=-5.0, eps=1e-6)
    torch.cuda.synchronize(device)
    assert torch.equal(state_u, state_ref)

    ref_total_slots = max_slots + max_seqs * window
    ref_state_pool = torch.zeros(
        (ref_total_slots, heads, 128, 128), dtype=torch.float32, device=device
    )
    ref_state_pool[:max_slots].copy_(state_ref)
    si_ref = torch.zeros((max_seqs, window), dtype=torch.int64, device=device)
    for i, s_id in enumerate(slot_ids):
        si_ref[i, 0] = s_id
        for col in range(1, window):
            si_ref[i, col] = max_slots + i * window + col
    ref_out = gdn_ref.decode_kda(
        mixed_qkv=mixed_u,
        raw_g=raw_g,
        raw_beta=raw_beta,
        z=z,
        A_log=A_log,
        dt_bias=dt_bias,
        norm_weight=norm_weight,
        recurrent_state=ref_state_pool,
        query_start_loc=qsl,
        num_accepted_tokens=num_acc,
        state_indices=si_ref,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        heads=heads,
        scale=128**-0.5,
        lower_bound=-5.0,
        eps=1e-6,
        null_state_index=0,
    )
    diff_u_ref = (
        (out_u[:total_toks].float() - ref_out[:total_toks].float()).abs().max().item()
    )
    assert diff_u_ref < 0.05, f"{label}: unfused vs ref max_abs={diff_u_ref}"

    fused_exec = None
    if test_fused:
        mixed_f_dummy = torch.empty_like(mixed_u)
        conv_b_f = short_conv.bind(
            conv_plan,
            scratch=conv_scratch,
            x=qkv_in,
            conv_weight=conv_weight,
            query_start_loc=qsl,
            state_slot_ids=conv_slots,
            state_is_fresh=fresh,
            num_accepted_tokens=num_acc,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            conv_state=conv_state_f,
            out=mixed_f_dummy,
        )
        gdn_b_f = gdn_decode.bind_kda(
            gdn_plan,
            scratch=gdn_scratch,
            mixed_qkv=mixed_f_dummy,
            raw_g=raw_g,
            raw_beta=raw_beta,
            z=z,
            A_log=A_log,
            dt_bias=dt_bias,
            norm_weight=norm_weight,
            recurrent_state=state_f,
            query_start_loc=qsl,
            num_accepted_tokens=num_acc,
            state_indices=state_idx,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            output=out_f,
            correction_cache=corr_f,
            kg_cache=kg_f,
        )
        fused_exec = gdn_decode.prepare_kda_fused_verify(
            gdn_b_f, conv_b_f, retain_examples=False, plan=fused_plan
        )
        fused_exec.run_dynamic(
            gdn_b_f, conv_b_f, scale=128**-0.5, lower_bound=-5.0, eps=1e-6
        )
        torch.cuda.synchronize(device)
        assert torch.equal(state_f, state_ref)
        assert (
            out_f[:total_toks].float() - ref_out[:total_toks].float()
        ).abs().max().item() < 0.05
        assert (
            out_f[:total_toks].float() - out_u[:total_toks].float()
        ).abs().max().item() < 0.02
        assert (corr_f - corr_u).abs().max().item() < 1e-3
        assert (kg_f.float() - kg_u.float()).abs().max().item() == 0.0
        assert (conv_state_f.float() - conv_state_u.float()).abs().max().item() == 0.0

    for acc_list in [accept_lens, [0] * max_seqs]:
        state_commit = state_ref.clone()
        s_addrs = torch.tensor(
            [state_commit.data_ptr()], dtype=torch.int64, device=device
        )
        s_strides = torch.tensor(
            [state_commit.stride(0)], dtype=torch.int64, device=device
        )
        c_tensor = corr_f if test_fused else corr_u
        k_tensor = kg_f if test_fused else kg_u
        c_addrs = torch.tensor([c_tensor.data_ptr()], dtype=torch.int64, device=device)
        c_strides = torch.tensor([c_tensor.stride(0)], dtype=torch.int64, device=device)
        k_addrs = torch.tensor([k_tensor.data_ptr()], dtype=torch.int64, device=device)
        k_strides = torch.tensor([k_tensor.stride(0)], dtype=torch.int64, device=device)
        commit_lens = torch.tensor(acc_list, dtype=torch.int32, device=device)
        final_idx = state_idx[:, 0].to(torch.int32).contiguous()
        b_idx = torch.zeros((max_seqs,), dtype=torch.int32, device=device)
        b_len = torch.zeros((max_seqs,), dtype=torch.int32, device=device)
        cb = gdn_decode.bind_kda_commit(
            gdn_plan,
            scratch=gdn_scratch,
            state_base_addrs=s_addrs,
            state_block_strides=s_strides,
            correction_cache_base_addrs=c_addrs,
            correction_cache_block_strides=c_strides,
            kg_cache_base_addrs=k_addrs,
            kg_cache_block_strides=k_strides,
            A_log=A_log.unsqueeze(0),
            dt_bias=dt_bias.unsqueeze(0),
            state_indices=state_idx[:, 0],
            commit_lens=commit_lens,
            final_state_indices=final_idx,
            boundary_state_indices=b_idx,
            boundary_recovery_lens=b_len,
        )
        gdn_decode.run_kda_commit(cb, lower_bound=-5.0)
        torch.cuda.synchronize(device)
        if all(a == 0 for a in acc_list):
            assert torch.equal(state_commit, state_ref)
        else:
            for i, (s_id, a_len) in enumerate(zip(slot_ids, acc_list)):
                if a_len > 0:
                    ref_col_slot = int(si_ref[i, a_len - 1].item())
                    st_err = (
                        (state_commit[s_id] - ref_state_pool[ref_col_slot])
                        .abs()
                        .max()
                        .item()
                    )
                    assert st_err < 1e-3, (
                        f"{label}: commit(acc={a_len}) state err={st_err}"
                    )

    if (not test_fused) and test_graph:
        state_g = state_ref.clone()
        conv_state_g = conv_state_init.clone()
        out_g = torch.zeros_like(out_u)
        corr_g = torch.zeros_like(corr_u)
        kg_g = torch.zeros_like(kg_u)
        mixed_g = torch.empty_like(mixed_u)
        conv_b_g = short_conv.bind(
            conv_plan,
            scratch=conv_scratch,
            x=qkv_in,
            conv_weight=conv_weight,
            query_start_loc=qsl,
            state_slot_ids=conv_slots,
            state_is_fresh=fresh,
            num_accepted_tokens=num_acc,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            conv_state=conv_state_g,
            out=mixed_g,
        )
        gdn_b_g = gdn_decode.bind_kda(
            gdn_plan,
            scratch=gdn_scratch,
            mixed_qkv=mixed_g,
            raw_g=raw_g,
            raw_beta=raw_beta,
            z=z,
            A_log=A_log,
            dt_bias=dt_bias,
            norm_weight=norm_weight,
            recurrent_state=state_g,
            query_start_loc=qsl,
            num_accepted_tokens=num_acc,
            state_indices=state_idx,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            output=out_g,
            correction_cache=corr_g,
            kg_cache=kg_g,
        )
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            short_conv.run(conv_b_g)
            gdn_decode.run_kda(gdn_b_g, lower_bound=-5.0, eps=1e-6)
        stream.synchronize()
        conv_state_g.copy_(conv_state_init)
        out_g.zero_()
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            short_conv.run(conv_b_g)
            gdn_decode.run_kda(gdn_b_g, lower_bound=-5.0, eps=1e-6)
        mem_before = torch.cuda.memory_allocated(device)
        for _ in range(3):
            conv_state_g.copy_(conv_state_init)
            out_g.zero_()
            torch.cuda.synchronize(device)
            graph.replay()
            torch.cuda.synchronize(device)
        assert torch.cuda.memory_allocated(device) == mem_before
        assert (
            out_g[:total_toks].float() - out_u[:total_toks].float()
        ).abs().max().item() == 0.0

    if test_fused and test_graph:
        assert fused_exec is not None
        state_g = state_ref.clone()
        conv_state_g = conv_state_init.clone()
        out_g = torch.zeros_like(out_f)
        corr_g = torch.zeros_like(corr_f)
        kg_g = torch.zeros_like(kg_f)
        mixed_g = torch.empty_like(mixed_u)
        conv_b_g = short_conv.bind(
            conv_plan,
            scratch=conv_scratch,
            x=qkv_in,
            conv_weight=conv_weight,
            query_start_loc=qsl,
            state_slot_ids=conv_slots,
            state_is_fresh=fresh,
            num_accepted_tokens=num_acc,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            conv_state=conv_state_g,
            out=mixed_g,
        )
        gdn_b_g = gdn_decode.bind_kda(
            gdn_plan,
            scratch=gdn_scratch,
            mixed_qkv=mixed_g,
            raw_g=raw_g,
            raw_beta=raw_beta,
            z=z,
            A_log=A_log,
            dt_bias=dt_bias,
            norm_weight=norm_weight,
            recurrent_state=state_g,
            query_start_loc=qsl,
            num_accepted_tokens=num_acc,
            state_indices=state_idx,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            output=out_g,
            correction_cache=corr_g,
            kg_cache=kg_g,
        )
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            fused_exec.run_dynamic(
                gdn_b_g, conv_b_g, scale=128**-0.5, lower_bound=-5.0, eps=1e-6
            )
        stream.synchronize()
        conv_state_g.copy_(conv_state_init)
        out_g.zero_()
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            fused_exec.run_dynamic(
                gdn_b_g, conv_b_g, scale=128**-0.5, lower_bound=-5.0, eps=1e-6
            )
        mem_before = torch.cuda.memory_allocated(device)
        for _ in range(3):
            conv_state_g.copy_(conv_state_init)
            out_g.zero_()
            torch.cuda.synchronize(device)
            graph.replay()
            torch.cuda.synchronize(device)
        assert torch.cuda.memory_allocated(device) == mem_before
        assert (
            out_g[:total_toks].float() - out_f[:total_toks].float()
        ).abs().max().item() == 0.0

    _check_guards(f"{label}:state_u", g_state_u, p_s, n_s)
    _check_guards(f"{label}:state_f", g_state_f, p_sf, n_sf)
    _check_guards(f"{label}:out_u", g_out_u, p_ou, n_ou)
    _check_guards(f"{label}:out_f", g_out_f, p_of, n_of)
    _check_guards(f"{label}:corr_u", g_corr_u, p_cu, n_cu)
    _check_guards(f"{label}:kg_u", g_kg_u, p_ku, n_ku)
    _check_guards(f"{label}:corr_f", g_corr_f, p_cf, n_cf)
    _check_guards(f"{label}:kg_f", g_kg_f, p_kf, n_kf)
    _check_guards(f"{label}:conv_u", g_conv_u, p_cvu, n_cvu)
    _check_guards(f"{label}:conv_f", g_conv_f, p_cvf, n_cvf)
    assert torch.cuda.max_memory_allocated(device) <= _MAX_VRAM_BYTES


@pytest.mark.parametrize("columns", [1, 4, 8, 12, 13, 16, 17])
def test_gdn_decode_columns_1_to_17_parity_and_cudagraph(columns: int) -> None:
    """Verify unfused, fused verify (when speculative), commit, guard bands, and CUDAGraph for columns in {1,4,8,12,13,16,17}."""
    if columns == 1:
        # Non-speculative single-token decode (columns=1, max_spec=0 -> unfused KDA + CUDAGraph)
        _run_gdn_window_case(
            label="col1",
            window=1,
            max_spec=0,
            max_seqs=1,
            max_tokens=1,
            seq_lens=[1],
            accept_lens=[1],
            slot_ids=[3],
            zero_init_state=False,
            test_fused=False,
            test_graph=True,
        )
        return
    _run_gdn_window_case(
        label=f"col{columns}",
        window=columns,
        max_spec=columns - 1,
        max_seqs=1,
        max_tokens=columns,
        seq_lens=[columns],
        accept_lens=[columns],
        slot_ids=[3],
        zero_init_state=False,
        test_fused=True,
        test_graph=True,
    )


def test_gdn_decode_window17_partial_and_shared_narrow_conv() -> None:
    """Verify window=17 partial accept (>8), zero init, and shared narrow conv (ver8 & ver_c4)."""
    _run_gdn_window_case(
        label="w17_ver16_zero_partial",
        window=17,
        max_spec=16,
        max_seqs=1,
        max_tokens=17,
        seq_lens=[15],
        accept_lens=[11],
        slot_ids=[2],
        zero_init_state=True,
        test_fused=True,
        test_graph=False,
    )
    _run_gdn_window_case(
        label="w17_ver8_shared",
        window=17,
        max_spec=7,
        max_seqs=1,
        max_tokens=8,
        seq_lens=[8],
        accept_lens=[8],
        slot_ids=[1],
        zero_init_state=False,
        test_fused=True,
        test_graph=True,
    )
    _run_gdn_window_case(
        label="w17_verc4_shared",
        window=17,
        max_spec=7,
        max_seqs=4,
        max_tokens=20,
        seq_lens=[5, 5, 5, 5],
        accept_lens=[5, 5, 5, 5],
        slot_ids=[1, 2, 3, 4],
        zero_init_state=False,
        test_fused=True,
        test_graph=True,
    )
