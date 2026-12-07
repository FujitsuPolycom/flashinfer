"""CPU unit and SM12x GPU parity tests for EXL3 W2A16 prefill tile_m={16, 32, 64}."""

from __future__ import annotations

from contextlib import nullcontext

import pytest
import torch

from b12x.moe._shared.kernels import exl3_roofline_launch as erl
from b12x.moe._shared.kernels.exl3_w2a16_moe import (
    EXL3_PREFILL_SUPPORTED_TILE_MS,
    Exl3W2A16PrefillFC1Kernel16W,
    Exl3W2A16PrefillFC2Kernel16W,
    validate_exl3_prefill_tile_m,
)


def _has_sm12x_cuda() -> bool:
    return bool(
        torch.cuda.is_available()
        and torch.cuda.get_device_capability(torch.cuda.current_device())[0] == 12
    )


requires_sm12x_cuda = pytest.mark.skipif(
    not _has_sm12x_cuda(), reason="requires SM12x CUDA device"
)


@pytest.mark.parametrize(
    "total_rows, top_k, num_experts, cc, override, expected",
    [
        # SM120 dense / large-M stays on tile_m=64.
        (1024, 8, 128, (12, 0), None, 64),
        (4096, 8, 128, (12, 0), None, 64),
        (2048, 8, 256, (12, 0), None, 64),
        (2048, 8, 384, (12, 0), None, 64),
        (4096, 8, 384, (12, 0), None, 64),
        (256, 2, 8, (12, 0), None, 64),
        # SM120 sparse medium-M narrows to tile_m=16 (avg <= 8) or tile_m=32 (avg < 28.8).
        (64, 8, 384, (12, 0), None, 16),
        (384, 8, 384, (12, 0), None, 16),
        (512, 8, 384, (12, 0), None, 32),
        (1024, 8, 384, (12, 0), None, 32),
        (128, 8, 128, (12, 0), None, 16),
        (256, 8, 128, (12, 0), None, 32),
        # SM121 / GB10 sparse MoE narrows to 16 (avg <= 8) and 32 (avg <= 24).
        (64, 8, 128, (12, 1), None, 16),
        (128, 8, 128, (12, 1), None, 16),
        (129, 8, 128, (12, 1), None, 32),
        (384, 8, 128, (12, 1), None, 32),
        (385, 8, 128, (12, 1), None, 64),
        (512, 8, 128, (12, 1), None, 64),
        (384, 8, 384, (12, 1), None, 16),
        (512, 8, 384, (12, 1), None, 32),
        (1024, 8, 384, (12, 1), None, 32),
        (2048, 8, 384, (12, 1), None, 64),
        # SM121 / GB10 dense local shapes allow tile_m=64 (avg > 24).
        (512, 8, 32, (12, 1), None, 64),
        (4096, 8, 128, (12, 1), None, 64),
        (4096, 8, 384, (12, 1), None, 64),
        (512, 2, 8, (12, 1), None, 64),
        # Non-SM121 (e.g. SM103/Grace) uses density rule cleanly.
        (1024, 8, 384, (10, 3), None, 32),
        # Explicit override takes precedence.
        (4096, 8, 122, (12, 1), 32, 32),
        (64, 8, 384, (12, 0), 64, 64),
    ],
)
def test_select_exl3_prefill_tile_m_policy(
    total_rows, top_k, num_experts, cc, override, expected
):
    assert (
        erl.select_exl3_prefill_tile_m(
            total_rows=total_rows,
            top_k=top_k,
            num_experts=num_experts,
            compute_capability=cc,
            override=override,
        )
        == expected
    )


def test_exl3_prefill_tile_m_env_and_control_snapshot(monkeypatch):
    from b12x.moe.fused_moe._preparation import _control_snapshot

    monkeypatch.delenv("B12X_EXL3_ROOFLINE", raising=False)
    monkeypatch.delenv("B12X_EXL3_PREFILL_TILE_M", raising=False)
    assert erl.exl3_roofline_prefill_tile_m() is None
    snap_auto = _control_snapshot()
    assert snap_auto["exl3_prefill_tile_m"] is None

    for raw, expected in (("auto", None), ("16", 16), ("32", 32), ("64", 64)):
        monkeypatch.setenv("B12X_EXL3_PREFILL_TILE_M", raw)
        assert erl.exl3_roofline_prefill_tile_m() == expected
        snap = _control_snapshot()
        assert snap["exl3_prefill_tile_m"] == expected

    # Distinct env values produce distinct control-snapshot keys for @program_cache.
    monkeypatch.setenv("B12X_EXL3_PREFILL_TILE_M", "16")
    snap_16 = _control_snapshot()
    monkeypatch.setenv("B12X_EXL3_PREFILL_TILE_M", "32")
    snap_32 = _control_snapshot()
    assert snap_auto != snap_16 != snap_32

    # Invalid values fail immediately at declaration time in _control_snapshot().
    for bad in ("0", "8", "48", "128", "invalid"):
        monkeypatch.setenv("B12X_EXL3_PREFILL_TILE_M", bad)
        with pytest.raises(ValueError, match="B12X_EXL3_PREFILL_TILE_M"):
            erl.exl3_roofline_prefill_tile_m()
        with pytest.raises(ValueError, match="B12X_EXL3_PREFILL_TILE_M"):
            _control_snapshot()

    # When roofline is disabled, _control_snapshot() ignores tile_m override.
    monkeypatch.setenv("B12X_EXL3_ROOFLINE", "0")
    assert _control_snapshot()["exl3_prefill_tile_m"] is None


@pytest.mark.parametrize("cc", [(12, 0), (12, 1)])
@pytest.mark.parametrize("prefill_mode", ["w2a16", "mxfp8"])
@pytest.mark.parametrize("num_experts, top_k", [(8, 2), (32, 8), (128, 8), (384, 8)])
def test_reachable_tile_ms_matches_exact_pointwise_selection(
    cc, prefill_mode, num_experts, top_k
):
    cap_m = 2048
    reachable = erl.reachable_exl3_prefill_tile_ms(
        capacity_tokens=cap_m,
        top_k=top_k,
        num_experts=num_experts,
        prefill_mode=prefill_mode,
        compute_capability=cc,
    )
    w2a16_hi = 512 if prefill_mode == "mxfp8" else cap_m
    observed_max: dict[int, int] = {}
    for m in range(33, w2a16_hi + 1):
        tm = erl.select_exl3_prefill_tile_m(
            total_rows=m,
            top_k=top_k,
            num_experts=num_experts,
            compute_capability=cc,
        )
        observed_max[tm] = m
    assert reachable == tuple(sorted(observed_max.items()))


def test_tile_m_validation_rejects_bad_inputs():
    for bad in (True, False, 0, 8, 24, 48, 128):
        with pytest.raises(ValueError):
            validate_exl3_prefill_tile_m(bad)


def test_prefill_kernel_builders_smem_invariants():
    fc1_totals: dict[int, int] = {}
    fc2_totals: dict[int, int] = {}
    for tm in EXL3_PREFILL_SUPPORTED_TILE_MS:
        fc1 = Exl3W2A16PrefillFC1Kernel16W(top_k=8, tile_m=tm)
        fc2 = Exl3W2A16PrefillFC2Kernel16W(top_k=8, tile_m=tm)

        assert fc1.tile_m == tm and fc2.tile_m == tm
        assert fc1.stage_bytes == tm * 64 * 2 and fc2.stage_bytes == tm * 64 * 2
        assert fc1.meta_threads == max(tm, 32) and fc2.meta_threads == max(tm, 32)
        assert fc1.meta_threads % 32 == 0 and fc2.meta_threads % 32 == 0

        assert fc1.work_bytes == fc1.tok_smem_offset
        assert fc1.tok_smem_offset + tm * 4 == fc1.meta_smem_offset
        assert fc1.trellis_lut_offset % 256 == 0
        assert fc1.meta_smem_offset + 16 <= fc1.trellis_lut_offset
        assert fc1.total_smem_bytes <= 101376

        assert fc2.work_bytes == fc2.tok_smem_offset
        assert fc2.tok_smem_offset + tm * 4 == fc2.wt_smem_offset
        assert fc2.wt_smem_offset + tm * 4 == fc2.meta_smem_offset
        assert fc2.trellis_lut_offset % 256 == 0
        assert fc2.meta_smem_offset + 16 <= fc2.trellis_lut_offset
        assert fc2.total_smem_bytes <= 101376

        fc1_totals[tm] = fc1.total_smem_bytes
        fc2_totals[tm] = fc2.total_smem_bytes

    assert fc1_totals[16] < fc1_totals[32] < fc1_totals[64]
    assert fc2_totals[16] < fc2_totals[32] < fc2_totals[64]


@pytest.mark.parametrize("prefill_mode", ["w2a16", "mxfp8"])
@pytest.mark.parametrize("cap_m", [33, 128, 512, 4096])
def test_scratch_geometry_covers_all_prefill_tile_ms(prefill_mode, cap_m):
    from b12x.moe._shared.kernels.w4a16.host import route_pack_capacity

    top_k, E, I = 8, 122, 256
    max_slots, max_blks, max_slots_64, inter_words = erl.exl3_roofline_scratch_geometry(
        capacity_tokens=cap_m,
        top_k=top_k,
        hidden_size=512,
        intermediate_size=I,
        num_experts=E,
        prefill_mode=prefill_mode,
    )
    w2a16_cap = min(cap_m, 512) if prefill_mode == "mxfp8" else cap_m
    for tm in EXL3_PREFILL_SUPPORTED_TILE_MS:
        _, slots_tm, blks_tm = route_pack_capacity(
            cap_m * top_k, tm, E, topk=top_k, bucket_tokens=False
        )
        assert max_slots >= slots_tm
        assert max_blks >= blks_tm
        _, slots_w2a16, _ = route_pack_capacity(
            w2a16_cap * top_k, tm, E, topk=top_k, bucket_tokens=False
        )
        assert inter_words >= slots_w2a16 * (I // 2)
    assert max_slots >= max_slots_64
    if prefill_mode == "mxfp8":
        mx_words = max_slots_64 * (I // 4) + (I // 128) * max_slots_64
        assert inter_words >= mx_words


def _stub_offline_compile(monkeypatch, *, cc: tuple[int, int], sms: int):
    compiled_specs: list[tuple[type, int | None, object]] = []
    rp_calls: list[tuple[int, int]] = []

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: cc)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "device", lambda _ordinal: nullcontext())
    monkeypatch.setattr(erl, "get_num_sm", lambda _device: sms)
    monkeypatch.setattr(erl, "current_cuda_stream", lambda: None)

    class _FakeRP:
        def __init__(self, tokens: int, block_size: int):
            self.tokens = tokens
            self.block_size = block_size

        def carriers(self):
            return (("rp", self.tokens, self.block_size),)

    def fake_compile(kern, *args, **kwargs):
        spec = kwargs.get("compile_spec")
        compiled_specs.append((type(kern), getattr(kern, "tile_m", None), spec))
        return ("compiled", type(kern).__name__, getattr(kern, "tile_m", None), spec)

    def fake_rp(**kwargs):
        rp_calls.append((kwargs["tokens"], kwargs["block_size"]))
        return _FakeRP(kwargs["tokens"], kwargs["block_size"])

    monkeypatch.setattr(erl, "b12x_compile", fake_compile)
    monkeypatch.setattr(erl, "compile_w4a16_route_pack_launches", fake_rp)
    return compiled_specs, rp_calls


def test_compile_launches_sparse_gb10_and_strict_kernel_selection(monkeypatch):
    monkeypatch.delenv("B12X_EXL3_PREFILL_TILE_M", raising=False)
    compiled, rp_calls = _stub_offline_compile(monkeypatch, cc=(12, 1), sms=48)
    launches = erl.compile_exl3_roofline_launches(
        capacity_tokens=1024,
        hidden_size=512,
        intermediate_size=256,
        num_experts=384,
        top_k=8,
        trellis_bits=2,
        prefill_mode="w2a16",
        device=torch.device("cuda", 0),
    )
    assert launches.compute_capability == (12, 1)
    assert tuple(tm for tm, _ in launches.c_pre_by_tile_m) == (16, 32)
    # Legacy tile_m=64 slots stay None when 64 was not compiled.
    assert launches.c_pre_fc1 is None and launches.c_pre_fc2 is None
    assert launches.rp_launches_64 == ()

    fc1_16, fc2_16 = launches.select_prefill_kernels(16)
    fc1_32, fc2_32 = launches.select_prefill_kernels(32)
    assert fc1_16[2] == 16 and fc2_16[2] == 16
    assert fc1_32[2] == 32 and fc2_32[2] == 32
    with pytest.raises(RuntimeError, match="tile_m=64"):
        launches.select_prefill_kernels(64)

    # Distinct compile_spec keys for tile_m=16 vs tile_m=32.
    pre_specs = [
        spec
        for cls, _, spec in compiled
        if cls in (Exl3W2A16PrefillFC1Kernel16W, Exl3W2A16PrefillFC2Kernel16W)
    ]
    assert len(pre_specs) == 4 and len(set(pre_specs)) == 4

    # Route-pack interval pruning: tile_m=32 starts at M=385 so 64/256 are omitted.
    rp32_tokens = [tok for tok, bs in rp_calls if bs == 32]
    assert rp32_tokens == [512, 1024]
    assert launches.select_route_pack(256, 16).block_size == 16
    assert launches.select_route_pack(1024, 32).block_size == 32
    with pytest.raises(RuntimeError, match="block_size=64"):
        launches.select_route_pack(1024, 64)
    with pytest.raises(RuntimeError, match="tokens=2048"):
        launches.select_route_pack(2048, 32)

    # carriers() includes every compiled prefill kernel and route-pack carrier.
    carriers = set(launches.carriers())
    for item in (fc1_16, fc2_16, fc1_32, fc2_32):
        assert item in carriers
    for tok, bs in rp_calls:
        assert ("rp", tok, bs) in carriers

    # Mutating env var after compilation does not affect frozen override.
    monkeypatch.setenv("B12X_EXL3_PREFILL_TILE_M", "64")
    assert launches.prefill_tile_m_override is None
    assert (
        erl.select_exl3_prefill_tile_m(
            total_rows=1024,
            top_k=8,
            num_experts=384,
            compute_capability=launches.compute_capability,
            override=launches.prefill_tile_m_override,
        )
        == 32
    )


def test_compile_launches_override_mxfp8_and_legacy_fallback(monkeypatch):
    compiled, rp_calls = _stub_offline_compile(monkeypatch, cc=(12, 0), sms=188)
    launches = erl.compile_exl3_roofline_launches(
        capacity_tokens=1024,
        hidden_size=512,
        intermediate_size=256,
        num_experts=122,
        top_k=8,
        trellis_bits=2,
        prefill_mode="mxfp8",
        device=torch.device("cuda", 0),
        prefill_tile_m=32,
    )
    assert tuple(tm for tm, _ in launches.c_pre_by_tile_m) == (32,)
    assert launches.c_pre_fc1 is None and launches.c_pre_fc2 is None
    with pytest.raises(RuntimeError, match="tile_m=64"):
        launches.select_prefill_kernels(64)
    assert launches.select_route_pack(256, 32).block_size == 32
    # MXFP8 starts at M=513, so block_size=64 only compiles the 1024 bucket.
    assert [tok for tok, bs in rp_calls if bs == 64] == [1024]
    assert launches.select_route_pack(1024, 64).block_size == 64
    assert any(
        cls is Exl3W2A16PrefillFC1Kernel16W and tm == 32 for cls, tm, _ in compiled
    )

    # Legacy Exl3RooflineLaunches (empty c_pre_by_tile_m / rp_launches_by_block_size).
    class _LegacyRP:
        def carriers(self):
            return ("legacy_rp64",)

    legacy_rp = _LegacyRP()
    legacy = erl.Exl3RooflineLaunches(
        capacity_tokens=128,
        hidden_size=512,
        intermediate_size=256,
        num_experts=8,
        top_k=2,
        trellis_bits=2,
        prefill_mode="w2a16",
        sms=188,
        c_in_fp16="in",
        c_out_bf16="ob",
        c_out_f32="of",
        c_out_f32_bf16="ofb",
        c_out_f32_f32="off",
        c_dec_fc1_m1="d1",
        c_dec_act="da",
        c_dec_fc2_m1="d2",
        c_dec_fc1_fused="df",
        c_dec_fc2_pk="dp",
        rp_launches_8=(),
        c_pre_fc1="legacy_fc1",
        c_pre_fc2="legacy_fc2",
        rp_launches_64=((128, legacy_rp),),
    )
    assert legacy.select_prefill_kernels(64) == ("legacy_fc1", "legacy_fc2")
    with pytest.raises(RuntimeError, match="tile_m=32"):
        legacy.select_prefill_kernels(32)
    assert legacy.select_route_pack(64, 64) is legacy_rp
    assert {"legacy_fc1", "legacy_fc2", "legacy_rp64"}.issubset(set(legacy.carriers()))


def _build_synthetic_exl3_layer(tmp_path, *, H: int, I: int, E: int, seed: int):
    from b12x.moe._shared.kernels.w4a16.exl3 import (
        prepare_exl3_moe_weights,
        read_exl3_layer,
    )
    from b12x.moe._shared.kernels.w4a16.exl3_synth import (
        Exl3SynthConfig,
        write_exl3_checkpoint,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    config = Exl3SynthConfig(
        codebook="lut_e4m3",
        num_experts=E,
        hidden_size=H,
        intermediate_size=2 * I,
        moe_layer_indices=(0,),
        bits=2,
        intermediate_hadamard=True,
        pre_block=512,
        post_block=128,
        per_expert_input_rotations=False,
        extent_alignment_slots=4,
        seed=seed,
    )
    manifest = write_exl3_checkpoint(tmp_path, config)
    layer = read_exl3_layer(tmp_path, manifest, 0, first_slot=0, slot_count=I // 32)
    prepared = prepare_exl3_moe_weights(layer, activation="situ", device=device)
    return device, layer, prepared


@requires_sm12x_cuda
def test_gpu_exl3_prefill_tile_m_boundaries_and_streaming_k(tmp_path):
    """Verify tile_m=16/32 vs 64 on FC2 streaming K-loop (I=512 > 6*64) and exact boundaries."""
    from b12x.moe.fused_moe.trellis_layout import intermediate_hadamard_sign_table

    # I=512 => intermediate_k64_tiles=8 > stages_eff=6, exercising FC2 `not preload_all`.
    H, I, K = 512, 512, 2
    target_counts = [0, 1, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 1, 2]
    E = len(target_counts)
    num_tokens = sum(target_counts) // K  # 194 tokens, max(count)=65 < 194
    cap_tokens = num_tokens + 16
    assert sum(target_counts) == num_tokens * K

    device, _, prepared = _build_synthetic_exl3_layer(tmp_path, H=H, I=I, E=E, seed=17)

    # Round-robin column assignment guarantees K=2 distinct experts per token and exact histogram.
    flat_experts = [e for e, c in enumerate(target_counts) for _ in range(c)]
    topk_ids_cpu = (
        torch.tensor(flat_experts, dtype=torch.int32)
        .reshape(K, num_tokens)
        .transpose(0, 1)
        .contiguous()
    )
    assert (topk_ids_cpu[:, 0] != topk_ids_cpu[:, 1]).all()
    assert (
        torch.bincount(topk_ids_cpu.reshape(-1), minlength=E).tolist() == target_counts
    )
    topk_ids = topk_ids_cpu.to(device=device)

    gen = torch.Generator(device="cpu").manual_seed(2026)
    a = (torch.randn((num_tokens, H), generator=gen, dtype=torch.float32) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    raw_w = torch.rand((num_tokens, K), generator=gen, dtype=torch.float32) + 0.1
    topk_weights = (raw_w / raw_w.sum(dim=-1, keepdim=True)).to(device=device)

    max_slots, max_blks, _, inter_words = erl.exl3_roofline_scratch_geometry(
        capacity_tokens=cap_tokens,
        top_k=K,
        hidden_size=H,
        intermediate_size=I,
        num_experts=E,
        prefill_mode="w2a16",
    )
    rot_flat = prepared.intermediate_rotations.reshape(-1)
    packed_rot = 1 if rot_flat.numel() != E * 3 * I else 0
    sign_table = (
        prepared.intermediate_sign_table
        if prepared.intermediate_sign_table is not None
        else intermediate_hadamard_sign_table(I, device=device, dtype=torch.float16)
    )
    sign_patterns = (
        prepared.intermediate_sign_patterns
        if prepared.intermediate_sign_patterns is not None
        else torch.zeros((E,), dtype=torch.uint8, device=device)
    )
    buffers = erl.Exl3RooflineBuffers(
        x_rot_f16=torch.empty((cap_tokens, H), dtype=torch.float16, device=device),
        a_scales=torch.empty((cap_tokens, H // 32), dtype=torch.uint8, device=device),
        intermediate_u32=torch.empty((inter_words,), dtype=torch.uint32, device=device),
        fc1_accum_f32=torch.empty(
            (max(K * 2 * I, H),), dtype=torch.float32, device=device
        ),
        y_rot_bf16=torch.empty((cap_tokens, H), dtype=torch.bfloat16, device=device),
        packed_route_indices=torch.empty(
            (max_slots,), dtype=torch.int32, device=device
        ),
        block_expert_ids=torch.empty((max_blks,), dtype=torch.int32, device=device),
        packed_route_count=torch.empty((1,), dtype=torch.int32, device=device),
        expert_offsets=torch.empty((E + 1,), dtype=torch.int32, device=device),
        expert_counts=torch.empty((E,), dtype=torch.int32, device=device),
        direct_lut=erl.lut_e4m3_direct_table(device),
        w13_u32=prepared.w13.view(torch.uint32).reshape(-1),
        w2_u32=prepared.w2.view(torch.uint32).reshape(-1),
        rot_f16=rot_flat,
        rot_u16=rot_flat.view(torch.uint16),
        packed_rot=packed_rot,
        sign_patterns=sign_patterns.reshape(-1),
        sign_table=sign_table.reshape(-1),
        gate_suh=prepared.gate_suh.reshape(-1),
        down_svh=prepared.down_svh.reshape(-1),
    )

    def _run_poisoned(launches_obj):
        buffers.intermediate_u32.fill_(0x7E007E00)
        buffers.x_rot_f16.fill_(float("nan"))
        buffers.y_rot_bf16.fill_(float("nan"))
        buffers.packed_route_indices.fill_(-7)
        buffers.block_expert_ids.fill_(-7)
        out_full = torch.full(
            (cap_tokens, H), float("nan"), dtype=torch.float32, device=device
        )
        erl.run_exl3_roofline_moe(
            a=a,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=out_full,
            launches=launches_obj,
            buffers=buffers,
        )
        torch.cuda.synchronize(device)
        assert torch.isfinite(out_full[:num_tokens]).all()
        # Trailing guard rows beyond num_tokens must remain untouched NaN.
        assert torch.isnan(out_full[num_tokens:]).all()
        assert torch.isnan(buffers.y_rot_bf16[num_tokens:]).all()
        return out_full[:num_tokens].cpu()

    outputs: dict[int, torch.Tensor] = {}
    launches_64 = None
    for tm in EXL3_PREFILL_SUPPORTED_TILE_MS:
        launches = erl.compile_exl3_roofline_launches(
            capacity_tokens=cap_tokens,
            hidden_size=H,
            intermediate_size=I,
            num_experts=E,
            top_k=K,
            trellis_bits=2,
            prefill_mode="w2a16",
            device=device,
            prefill_tile_m=tm,
        )
        if tm == 64:
            launches_64 = launches
        outputs[tm] = _run_poisoned(launches)

    ref = outputs[64]
    ref_repeat = _run_poisoned(launches_64)
    ref_max = float(ref.abs().max().item())
    assert ref_max > 1e-3, f"degenerate near-zero reference output: {ref_max}"
    repeat_err = float((ref_repeat - ref).abs().max().item())
    tol = max(repeat_err * 2.0, 1e-2 * ref_max)
    for tm in (16, 32):
        max_abs = float((outputs[tm] - ref).abs().max().item())
        assert max_abs <= tol, (
            f"tile_m={tm} diverged from tile_m=64 (I={I}): "
            f"max_abs={max_abs:.6f}, tol={tol:.6f}, ref_max={ref_max:.6f}"
        )


@requires_sm12x_cuda
def test_gpu_exl3_auto_dispatch_multi_m_scratch_plan_and_cudagraph(
    tmp_path, monkeypatch
):
    """Verify TPMoEScratchPlan auto-dispatch across decode + tile_m={16,32,64}, bf16, and CUDAGraph."""
    from b12x.moe import fused_moe
    from b12x.moe.checkpoints.exl3 import trellis_from_exl3
    from b12x.moe.fused_moe._impl import (
        MoeDecodeConfig,
        TPMoEScratchCaps,
        b12x_moe_fp4,
        plan_tp_moe_scratch,
    )

    monkeypatch.delenv("B12X_EXL3_ROOFLINE", raising=False)
    monkeypatch.delenv("B12X_EXL3_PREFILL_MODE", raising=False)
    monkeypatch.delenv("B12X_EXL3_PREFILL_TILE_M", raising=False)

    H, I, E, K, cap_m = 512, 256, 16, 2, 256
    device, layer, _ = _build_synthetic_exl3_layer(tmp_path, H=H, I=I, E=E, seed=29)
    source_meta, source_weights = trellis_from_exl3(layer)
    weight_plan = fused_moe.plan_weights(
        source=source_meta,
        activation=fused_moe.ActivationSpec(
            mode="a16",
            nonlinearity="situ",
            io_dtype=torch.bfloat16,
            rotation_dtype=torch.float16,
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=E, hidden_size=H, intermediate_size=I
        ),
    )
    prepared_public = fused_moe.prepare_weights(
        plan=weight_plan, weights=source_weights, device=device
    )
    experts = prepared_public._impl

    caps = TPMoEScratchCaps(
        max_tokens=cap_m,
        num_topk=K,
        device=device,
        weight_plan=experts.plan,
        quant_mode="w4a16",
        apply_router_weight_on_input=False,
        exl3_roofline=True,
        exl3_prefill_mode="w2a16",
        exl3_prefill_tile_m="auto",
        decode_config=MoeDecodeConfig(
            backend="w4a16", route_planner="internal", max_active_clusters=None
        ),
    )
    plan = plan_tp_moe_scratch(caps)
    assert plan._core_workspace_plan.exl3_roofline
    assert isinstance(plan._exl3_roofline_launches, erl.Exl3RooflineLaunches)
    expected_tile_ms = tuple(
        tm
        for tm, _ in erl.reachable_exl3_prefill_tile_ms(
            capacity_tokens=cap_m,
            top_k=K,
            num_experts=E,
            prefill_mode="w2a16",
            compute_capability=torch.cuda.get_device_capability(device),
        )
    )
    assert expected_tile_ms == (16, 32, 64)
    assert (
        tuple(tm for tm, _ in plan._exl3_roofline_launches.c_pre_by_tile_m)
        == expected_tile_ms
    )

    # Mutating env var after plan compilation must not affect replay.
    monkeypatch.setenv("B12X_EXL3_PREFILL_TILE_M", "64")

    scratch = {
        spec.name: torch.zeros(spec.shape, dtype=spec.dtype, device=spec.device)
        for spec in plan.scratch_specs()
    }
    gen = torch.Generator(device="cpu").manual_seed(99)

    def _make_inputs(m: int):
        a = (torch.randn((m, H), generator=gen, dtype=torch.float32) * 0.25).to(
            device=device, dtype=torch.bfloat16
        )
        logits = torch.randn((m, E), generator=gen, dtype=torch.float32)
        ids = (
            torch.topk(logits, K, dim=-1)
            .indices.to(device=device, dtype=torch.int32)
            .contiguous()
        )
        w = torch.rand((m, K), generator=gen, dtype=torch.float32) + 0.1
        w = (w / w.sum(dim=-1, keepdim=True)).to(device=device)
        return a, ids, w

    # Replay decode (M=1, M=8) + tile_m=16 (M=40) + tile_m=32 (M=80) + tile_m=64 (M=256) on shared scratch.
    for m in (1, 8, 40, 80, 256):
        a, ids, w = _make_inputs(m)
        out_bf16 = torch.full(
            (cap_m, H), float("nan"), dtype=torch.bfloat16, device=device
        )
        binding = plan.bind(
            scratch=scratch,
            a=a,
            experts=experts,
            topk_weights=w,
            topk_ids=ids,
            output=out_bf16,
            input_scales_static=True,
        )
        b12x_moe_fp4(binding=binding)
        torch.cuda.synchronize(device)
        assert torch.isfinite(out_bf16[:m]).all()
        assert float(out_bf16[:m].float().abs().max().item()) > 1e-3
        if m < cap_m:
            assert torch.isnan(out_bf16[m:]).all()

    # Static CUDA graph capture & replay for auto-dispatched tile_m=16 (M=40) and tile_m=32 (M=80).
    for m in (40, 80):
        a, ids, w = _make_inputs(m)
        out_eager = torch.empty((m, H), dtype=torch.bfloat16, device=device)
        binding_eager = plan.bind(
            scratch=scratch,
            a=a,
            experts=experts,
            topk_weights=w,
            topk_ids=ids,
            output=out_eager,
            input_scales_static=True,
        )
        b12x_moe_fp4(binding=binding_eager)
        torch.cuda.synchronize(device)

        out_graph = torch.empty((m, H), dtype=torch.bfloat16, device=device)
        binding_graph = plan.bind(
            scratch=scratch,
            a=a,
            experts=experts,
            topk_weights=w,
            topk_ids=ids,
            output=out_graph,
            input_scales_static=True,
        )
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            b12x_moe_fp4(binding=binding_graph)
        out_graph.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize(device)
        assert torch.isfinite(out_graph).all()
        ref_max = float(out_eager.float().abs().max().item())
        diff = float((out_graph.float() - out_eager.float()).abs().max().item())
        assert diff <= 1e-2 * ref_max
