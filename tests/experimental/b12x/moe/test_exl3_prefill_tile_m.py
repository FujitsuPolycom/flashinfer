"""CPU unit and SM12x GPU parity tests for EXL3 W2A16 prefill tile_m={32, 64}."""

from __future__ import annotations

from contextlib import nullcontext
import sys

import pytest
import torch

from b12x.moe._shared.kernels import exl3_roofline_launch as erl
from b12x.moe._shared.kernels.exl3_w2a16_moe import (
    EXL3_PREFILL_SUPPORTED_TILE_MS,
    Exl3W2A16PrefillFC1Kernel16W,
    Exl3W2A16PrefillFC2Kernel16W,
    validate_exl3_prefill_tile_m,
)

from ..conftest import require_b12x


def _make_caps(
    weight_plan,
    *,
    max_tokens: int = 128,
    num_topk: int = 2,
    device: torch.device | str = torch.device("cpu"),
    quant_mode: str = "w4a16",
    exl3_roofline: bool = True,
    exl3_prefill_mode: str = "w2a16",
    exl3_prefill_tile_m: int | None = None,
):
    from b12x.moe.fused_moe._impl import MoeDecodeConfig, TPMoEScratchCaps

    return TPMoEScratchCaps(
        max_tokens=max_tokens,
        num_topk=num_topk,
        device=device,
        weight_plan=weight_plan,
        quant_mode=quant_mode,
        apply_router_weight_on_input=False,
        exl3_roofline=exl3_roofline,
        exl3_prefill_mode=exl3_prefill_mode,
        exl3_prefill_tile_m=exl3_prefill_tile_m,
        decode_config=MoeDecodeConfig(
            backend="w4a16", route_planner="internal", max_active_clusters=None
        ),
    )


def _bind(plan, scratch, a, experts, topk_weights, topk_ids, output):
    return plan.bind(
        scratch=scratch,
        a=a,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=output,
        input_scales_static=True,
    )


def _compile_launches(
    *,
    capacity_tokens: int,
    hidden_size: int = 512,
    intermediate_size: int = 256,
    num_experts: int = 384,
    top_k: int = 8,
    prefill_mode: str = "w2a16",
    device: torch.device | None = None,
    prefill_tile_m: int | None = None,
):
    return erl.compile_exl3_roofline_launches(
        capacity_tokens=capacity_tokens,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        top_k=top_k,
        trellis_bits=2,
        prefill_mode=prefill_mode,
        device=device if device is not None else torch.device("cuda", 0),
        prefill_tile_m=prefill_tile_m,
    )


def _poison_scratch(tensors) -> None:
    items = tensors.values() if isinstance(tensors, dict) else tensors
    for tensor in items:
        if tensor.is_floating_point():
            tensor.fill_(float("nan"))
        elif tensor.dtype == torch.uint32:
            tensor.fill_(0x7E007E00)
        elif tensor.dtype == torch.uint8:
            tensor.fill_(0xA5)
        else:
            tensor.fill_(-7)


def _alloc_scratch(plan) -> dict[str, torch.Tensor]:
    return {
        spec.name: torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        for spec in plan.scratch_specs()
    }


def _run_plan_poisoned(
    plan,
    scratch: dict[str, torch.Tensor],
    a: torch.Tensor,
    experts,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    cap_m: int,
    H: int,
    device: torch.device,
) -> torch.Tensor:
    from b12x.moe.fused_moe._impl import b12x_moe_fp4

    m = int(a.shape[0])
    _poison_scratch(scratch)
    out = torch.full((cap_m, H), float("nan"), dtype=torch.bfloat16, device=device)
    b12x_moe_fp4(binding=_bind(plan, scratch, a, experts, topk_weights, topk_ids, out))
    torch.cuda.synchronize(device)
    assert torch.isfinite(out[:m]).all()
    if m < cap_m:
        assert torch.isnan(out[m:]).all()
    return out[:m]


def _make_inputs(
    gen: torch.Generator, *, m: int, H: int, E: int, K: int, device: torch.device
):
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


@pytest.mark.parametrize(
    "total_rows, top_k, num_experts, cc, override, expected",
    [
        # SM120 dense / large-M stays on tile_m=64 (avg > 32).
        (1024, 8, 128, (12, 0), None, 64),
        (4096, 8, 128, (12, 0), None, 64),
        (2048, 8, 256, (12, 0), None, 64),
        (2048, 8, 384, (12, 0), None, 64),
        (4096, 8, 384, (12, 0), None, 64),
        (256, 2, 8, (12, 0), None, 64),
        (512, 8, 112, (12, 0), None, 64),
        # SM120 sparse-to-moderate uses tile_m=32 (avg <= 32).
        (64, 8, 384, (12, 0), None, 32),
        (512, 8, 384, (12, 0), None, 32),
        (1536, 8, 384, (12, 0), None, 32),
        (1537, 8, 384, (12, 0), None, 64),
        (128, 8, 128, (12, 0), None, 32),
        (512, 8, 128, (12, 0), None, 32),
        (513, 8, 128, (12, 0), None, 64),
        (448, 8, 112, (12, 0), None, 32),
        # Non-SM120 (including SM121 / GB10) stays conservatively on tile_m=64.
        (64, 8, 128, (12, 1), None, 64),
        (512, 8, 384, (12, 1), None, 64),
        (64, 8, 384, (10, 0), None, 64),
        # Explicit overrides take precedence.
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


def test_scratch_caps_lazy_import_and_tile_m_validation(monkeypatch):
    from b12x.moe import fused_moe

    weight_plan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="modelopt_nvfp4"),
        activation=fused_moe.ActivationSpec(
            mode="a4",
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=16, hidden_size=512, intermediate_size=256
        ),
    )

    erl_mod = "b12x.moe._shared.kernels.exl3_roofline_launch"
    monkeypatch.delitem(sys.modules, erl_mod, raising=False)

    # Non-roofline TPMoEScratchCaps must not import exl3_roofline_launch or fail on tile_m.
    caps_off = _make_caps(
        weight_plan._impl,
        quant_mode="nvfp4",
        exl3_roofline=False,
        exl3_prefill_tile_m="invalid",  # type: ignore[arg-type]
    )
    assert caps_off.exl3_prefill_tile_m is None
    assert erl_mod not in sys.modules

    for valid in (None, 32, 64):
        caps_on = _make_caps(
            weight_plan._impl,
            quant_mode="nvfp4",
            exl3_roofline=True,
            exl3_prefill_tile_m=valid,
        )
        assert caps_on.exl3_prefill_tile_m == valid
        assert erl_mod not in sys.modules

    for bad in (True, False, 0, 8, 16, 32.5, "32", "auto", 48, 128):
        with pytest.raises(ValueError, match="exl3_prefill_tile_m"):
            _make_caps(
                weight_plan._impl,
                quant_mode="nvfp4",
                exl3_roofline=True,
                exl3_prefill_tile_m=bad,  # type: ignore[arg-type]
            )


@pytest.mark.parametrize("cc", [(12, 0), (12, 1)])
@pytest.mark.parametrize("prefill_mode", ["w2a16", "mxfp8"])
@pytest.mark.parametrize("num_experts, top_k", [(8, 2), (32, 8), (128, 8), (384, 8)])
def test_reachable_tile_m_ranges_matches_exact_pointwise_selection(
    cc, prefill_mode, num_experts, top_k
):
    assert (
        erl._reachable_tile_m_ranges(32, top_k, num_experts, prefill_mode, cc, None)
        == ()
    )

    cap_m = 2048
    ranges = erl._reachable_tile_m_ranges(
        cap_m, top_k, num_experts, prefill_mode, cc, None
    )
    w2a16_hi = 512 if prefill_mode == "mxfp8" else cap_m
    observed: dict[int, list[int]] = {}
    for m in range(33, w2a16_hi + 1):
        tm = erl.select_exl3_prefill_tile_m(
            total_rows=m,
            top_k=top_k,
            num_experts=num_experts,
            compute_capability=cc,
        )
        if tm not in observed:
            observed[tm] = [m, m]
        else:
            observed[tm][1] = m
    assert ranges == tuple((tm, lo, hi) for tm, (lo, hi) in sorted(observed.items()))


def test_tile_m_validation_rejects_bad_inputs():
    for bad in (True, False, 0, 8, 16, 24, 32.5, "32", 48, 128):
        with pytest.raises(ValueError):
            validate_exl3_prefill_tile_m(bad)  # type: ignore[arg-type]


def test_prefill_kernel_builders_smem_invariants():
    fc1_totals: dict[int, int] = {}
    fc2_totals: dict[int, int] = {}
    for tm in EXL3_PREFILL_SUPPORTED_TILE_MS:
        fc1 = Exl3W2A16PrefillFC1Kernel16W(top_k=8, tile_m=tm)
        fc2 = Exl3W2A16PrefillFC2Kernel16W(top_k=8, tile_m=tm)

        assert fc1.tile_m == tm and fc2.tile_m == tm
        assert fc1.stage_bytes == tm * 64 * 2 and fc2.stage_bytes == tm * 64 * 2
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

    assert fc1_totals[32] < fc1_totals[64]
    assert fc2_totals[32] < fc2_totals[64]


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


def test_compile_launches_sm120_auto_and_carriers(monkeypatch):
    compiled, rp_calls = _stub_offline_compile(monkeypatch, cc=(12, 0), sms=170)
    launches = _compile_launches(capacity_tokens=2048, num_experts=384, top_k=8)
    assert launches.tile_m32_max_m == 1536
    assert tuple(tm for tm, _ in launches.c_pre_by_tile_m) == (32, 64)
    assert tuple(bs for bs, _ in launches.rp_launches_by_block_size) == (8, 32, 64)

    fc1_32, fc2_32 = launches.select_prefill_kernels(32)
    fc1_64, fc2_64 = launches.select_prefill_kernels(64)
    assert fc1_32[2] == 32 and fc2_32[2] == 32
    assert fc1_64[2] == 64 and fc2_64[2] == 64
    with pytest.raises(RuntimeError, match="tile_m=16"):
        launches.select_prefill_kernels(16)

    pre_specs = [
        spec
        for cls, _, spec in compiled
        if cls in (Exl3W2A16PrefillFC1Kernel16W, Exl3W2A16PrefillFC2Kernel16W)
    ]
    assert len(pre_specs) == 4 and len(set(pre_specs)) == 4

    # Route-pack interval pruning: tile_m=64 starts at M=1537 so 64/256/512/1024 are omitted.
    assert [tok for tok, bs in rp_calls if bs == 64] == [2048]
    assert launches.select_route_pack(16, 8).block_size == 8
    assert launches.select_route_pack(1536, 32).block_size == 32
    assert launches.select_route_pack(2048, 64).block_size == 64
    with pytest.raises(RuntimeError, match="block_size=16"):
        launches.select_route_pack(64, 16)
    with pytest.raises(RuntimeError, match="tokens=2048"):
        launches.select_route_pack(2048, 32)

    carriers = set(launches.carriers())
    for item in (fc1_32, fc2_32, fc1_64, fc2_64):
        assert item in carriers
    for tok, bs in rp_calls:
        assert ("rp", tok, bs) in carriers


def test_compile_launches_sm121_conservative_and_decode_only(monkeypatch):
    compiled, rp_calls = _stub_offline_compile(monkeypatch, cc=(12, 1), sms=48)
    launches = _compile_launches(capacity_tokens=1024, num_experts=384, top_k=8)
    assert launches.tile_m32_max_m == 0
    assert tuple(tm for tm, _ in launches.c_pre_by_tile_m) == (64,)
    assert tuple(bs for bs, _ in launches.rp_launches_by_block_size) == (8, 64)
    assert not any(tm == 32 for _, tm, _ in compiled)
    with pytest.raises(RuntimeError, match="tile_m=32"):
        launches.select_prefill_kernels(32)

    compiled_dec, rp_dec = _stub_offline_compile(monkeypatch, cc=(12, 0), sms=170)
    dec_launches = _compile_launches(capacity_tokens=32, num_experts=384, top_k=8)
    assert dec_launches.c_pre_by_tile_m == ()
    assert tuple(bs for bs, _ in dec_launches.rp_launches_by_block_size) == (8,)
    assert all(bs == 8 for _, bs in rp_dec)
    assert not any(
        cls in (Exl3W2A16PrefillFC1Kernel16W, Exl3W2A16PrefillFC2Kernel16W)
        for cls, _, _ in compiled_dec
    )


def test_compile_launches_override_and_mxfp8_pruning(monkeypatch):
    compiled, rp_calls = _stub_offline_compile(monkeypatch, cc=(12, 0), sms=170)
    launches = _compile_launches(
        capacity_tokens=1024,
        num_experts=122,
        top_k=8,
        prefill_mode="mxfp8",
        prefill_tile_m=32,
    )
    assert launches.tile_m32_max_m == sys.maxsize
    assert tuple(tm for tm, _ in launches.c_pre_by_tile_m) == (32,)
    with pytest.raises(RuntimeError, match="tile_m=64"):
        launches.select_prefill_kernels(64)
    assert launches.select_route_pack(256, 32).block_size == 32
    # MXFP8 starts at M=513, so block_size=64 only compiles the 1024 bucket.
    assert [tok for tok, bs in rp_calls if bs == 64] == [1024]
    assert launches.select_route_pack(1024, 64).block_size == 64
    assert any(
        cls is Exl3W2A16PrefillFC1Kernel16W and tm == 32 for cls, tm, _ in compiled
    )

    # Auto-dispatch under prefill_mode="mxfp8" where W2A16 reaches both tile_m=32
    # (M<=256) and tile_m=64 (257<=M<=512) must merge rp_block_ranges[64] with MXFP8.
    _, rp_auto = _stub_offline_compile(monkeypatch, cc=(12, 0), sms=170)
    launches_auto = _compile_launches(
        capacity_tokens=1024,
        num_experts=16,
        top_k=2,
        prefill_mode="mxfp8",
        prefill_tile_m=None,
    )
    assert launches_auto.tile_m32_max_m == 256
    assert tuple(tm for tm, _ in launches_auto.c_pre_by_tile_m) == (32, 64)
    assert [tok for tok, bs in rp_auto if bs == 64] == [512, 1024]
    assert launches_auto.select_route_pack(384, 64).block_size == 64
    assert launches_auto.select_route_pack(1024, 64).block_size == 64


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


def _prepare_fused_moe_experts(layer, *, H: int, I: int, E: int, device: torch.device):
    from b12x.moe import fused_moe
    from b12x.moe.checkpoints.exl3 import trellis_from_exl3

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
    return fused_moe.prepare_weights(
        plan=weight_plan, weights=source_weights, device=device
    )


def _make_roofline_buffers(
    device: torch.device, prepared, *, cap_tokens: int, H: int, I: int, E: int, K: int
) -> erl.Exl3RooflineBuffers:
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
    return erl.Exl3RooflineBuffers(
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
        sign_patterns=prepared.intermediate_sign_patterns.reshape(-1),
        sign_table=prepared.intermediate_sign_table.reshape(-1),
        gate_suh=prepared.gate_suh.reshape(-1),
        down_svh=prepared.down_svh.reshape(-1),
    )


def test_gpu_exl3_prefill_tile_m_boundaries_and_streaming_k(tmp_path):
    """Verify tile_m=32 and 64 vs unmodified decode oracle on FC2 streaming K-loop and exact boundaries."""
    require_b12x()
    H, I, K = 512, 512, 2
    target_counts = [0, 1, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 1, 2]
    E = len(target_counts)
    num_tokens = sum(target_counts) // K  # 194 tokens, max(count)=65 < 194
    cap_tokens = num_tokens + 16
    assert sum(target_counts) == num_tokens * K

    device, _, prepared = _build_synthetic_exl3_layer(tmp_path, H=H, I=I, E=E, seed=17)
    buffers = _make_roofline_buffers(
        device, prepared, cap_tokens=cap_tokens, H=H, I=I, E=E, K=K
    )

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
    a, _, topk_weights = _make_inputs(gen, m=num_tokens, H=H, E=E, K=K, device=device)

    def _run_poisoned(launches_obj, a_in, ids_in, w_in):
        m = int(a_in.shape[0])
        _poison_scratch(
            (
                buffers.intermediate_u32,
                buffers.x_rot_f16,
                buffers.y_rot_bf16,
                buffers.packed_route_indices,
                buffers.block_expert_ids,
            )
        )
        out_full = torch.full(
            (cap_tokens, H), float("nan"), dtype=torch.float32, device=device
        )
        erl.run_exl3_roofline_moe(
            a=a_in,
            topk_weights=w_in,
            topk_ids=ids_in,
            output=out_full,
            launches=launches_obj,
            buffers=buffers,
        )
        torch.cuda.synchronize(device)
        assert torch.isfinite(out_full[:m]).all()
        assert torch.isnan(out_full[m:]).all()
        assert torch.isnan(buffers.y_rot_bf16[m:]).all()
        return out_full[:m].cpu()

    outputs: dict[int, torch.Tensor] = {}
    launches_64 = None
    for tm in EXL3_PREFILL_SUPPORTED_TILE_MS:
        launches = _compile_launches(
            capacity_tokens=cap_tokens,
            hidden_size=H,
            intermediate_size=I,
            num_experts=E,
            top_k=K,
            device=device,
            prefill_tile_m=tm,
        )
        if tm == 64:
            launches_64 = launches
        outputs[tm] = _run_poisoned(launches, a, topk_ids, topk_weights)

    # Independent numerical oracle: slice tokens into unmodified decode (M <= 32, bs=8) chunks.
    assert launches_64 is not None
    decode_chunks = [
        _run_poisoned(
            launches_64,
            a[s : s + 32].contiguous(),
            topk_ids[s : s + 32].contiguous(),
            topk_weights[s : s + 32].contiguous(),
        )
        for s in range(0, num_tokens, 32)
    ]
    decode_oracle = torch.cat(decode_chunks, dim=0)
    oracle_max = float(decode_oracle.abs().max().item())
    assert oracle_max > 1e-3, f"degenerate near-zero oracle output: {oracle_max}"

    ref = outputs[64]
    ref_repeat = _run_poisoned(launches_64, a, topk_ids, topk_weights)
    repeat_err = float((ref_repeat - ref).abs().max().item())
    tol_prefill = max(repeat_err * 2.0, 1e-2 * oracle_max)
    tol_oracle = max(repeat_err * 2.0, 2e-2 * oracle_max)

    for tm in EXL3_PREFILL_SUPPORTED_TILE_MS:
        oracle_err = float((outputs[tm] - decode_oracle).abs().max().item())
        assert oracle_err <= tol_oracle, (
            f"tile_m={tm} diverged from unmodified decode oracle (I={I}): "
            f"max_abs={oracle_err:.6f}, tol={tol_oracle:.6f}, oracle_max={oracle_max:.6f}"
        )
    diff_32_64 = float((outputs[32] - ref).abs().max().item())
    assert diff_32_64 <= tol_prefill, (
        f"tile_m=32 diverged from tile_m=64 (I={I}): "
        f"max_abs={diff_32_64:.6f}, tol={tol_prefill:.6f}"
    )


@pytest.mark.parametrize("tile_m", EXL3_PREFILL_SUPPORTED_TILE_MS)
def test_gpu_exl3_prefill_zero_valid_rows_and_oob_expert_safety(tmp_path, tile_m):
    """Exercise persistent CTA loop across empty (valid_rows==0), OOB expert, and valid blocks."""
    from b12x._lib.utils.device import current_cuda_stream

    require_b12x()
    H, I, E, K = 512, 256, 8, 2
    num_tokens = 64
    device, _, prepared = _build_synthetic_exl3_layer(tmp_path, H=H, I=I, E=E, seed=41)
    buffers = _make_roofline_buffers(
        device, prepared, cap_tokens=num_tokens, H=H, I=I, E=E, K=K
    )
    launches = _compile_launches(
        capacity_tokens=num_tokens,
        hidden_size=H,
        intermediate_size=I,
        num_experts=E,
        top_k=K,
        device=device,
        prefill_tile_m=tile_m,
    )
    c_fc1, c_fc2 = launches.select_prefill_kernels(tile_m)
    stream = current_cuda_stream()

    gen = torch.Generator(device="cpu").manual_seed(42)
    a, _, _ = _make_inputs(gen, m=num_tokens, H=H, E=E, K=K, device=device)
    a_u32 = buffers.x_rot_f16[:num_tokens].view(torch.uint32).reshape(-1)
    launches.c_in_fp16(
        a, buffers.gate_suh, a_u32, buffers.a_scales[:num_tokens], num_tokens, stream
    )

    # Craft 3 blocks executed sequentially by 1 persistent CTA (grid_ctas=1):
    #   block 0: valid expert_idx=0, ALL routes invalid (-1) -> valid_rows == 0 (tests WAR barrier)
    #   block 1: OOB expert_idx=E+3 -> rejected by local_expert_id()
    #   block 2: valid expert_idx=1 with 4 valid routes
    live_routes = num_tokens * K
    pri = torch.full((3 * tile_m,), -1, dtype=torch.int32, device=device)
    pri[2 * tile_m : 2 * tile_m + 4] = torch.tensor(
        [0, 2, 4, 6], dtype=torch.int32, device=device
    )
    bei = torch.tensor([0, E + 3, 1], dtype=torch.int32, device=device)
    prc = torch.tensor([3 * tile_m], dtype=torch.int32, device=device)
    weights = torch.full((live_routes,), 0.5, dtype=torch.float32, device=device)

    def _run_blocks(pri_t, bei_t, prc_t) -> torch.Tensor:
        buffers.intermediate_u32.fill_(0x7E007E00)
        y_out = torch.zeros((num_tokens, H), dtype=torch.bfloat16, device=device)
        c_fc1(
            a_u32,
            buffers.w13_u32,
            buffers.intermediate_u32,
            pri_t,
            bei_t,
            prc_t,
            buffers.direct_lut,
            buffers.rot_f16,
            buffers.rot_u16,
            buffers.sign_patterns,
            buffers.sign_table,
            live_routes,
            H // 64,
            I // 128,
            buffers.packed_rot,
            1,
            stream,
        )
        c_fc2(
            buffers.intermediate_u32,
            buffers.w2_u32,
            y_out,
            pri_t,
            bei_t,
            prc_t,
            weights,
            buffers.direct_lut,
            live_routes,
            I // 64,
            H // 256,
            1,
            stream,
        )
        torch.cuda.synchronize(device)
        return y_out

    y_rot = _run_blocks(pri, bei, prc)
    y_clean = _run_blocks(
        pri[2 * tile_m : 3 * tile_m].contiguous(),
        bei[2:3].contiguous(),
        torch.tensor([tile_m], dtype=torch.int32, device=device),
    )
    assert torch.isfinite(y_rot).all()
    assert float(y_rot[:4].float().abs().max().item()) > 1e-3
    assert float(y_rot[4:].float().abs().max().item()) == 0.0
    assert torch.equal(y_rot[:4], y_clean[:4])


def test_gpu_exl3_auto_dispatch_multi_m_scratch_plan_and_cudagraph(
    tmp_path, monkeypatch
):
    """Verify TPMoEScratchPlan and plan_execution auto vs tile_m=64 parity, poisoned transitions, and CUDAGraph."""
    from b12x.moe import fused_moe
    from b12x.moe.fused_moe._impl import b12x_moe_fp4, plan_tp_moe_scratch
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.preparation.types import require_prepared

    require_b12x()
    monkeypatch.delenv("B12X_EXL3_ROOFLINE", raising=False)
    monkeypatch.delenv("B12X_EXL3_PREFILL_MODE", raising=False)

    # E=16, K=2: SM120 switches 32->64 at M=256 (m32_max=256), so cap_m=320 covers both 32 and 64.
    H, I, E, K, cap_m = 512, 256, 16, 2, 320
    device, layer, _ = _build_synthetic_exl3_layer(tmp_path, H=H, I=I, E=E, seed=29)
    prepared_experts = _prepare_fused_moe_experts(layer, H=H, I=I, E=E, device=device)
    experts = prepared_experts._impl

    plan_auto = plan_tp_moe_scratch(
        _make_caps(experts.plan, max_tokens=cap_m, num_topk=K, device=device)
    )
    plan_64 = plan_tp_moe_scratch(
        _make_caps(
            experts.plan,
            max_tokens=cap_m,
            num_topk=K,
            device=device,
            exl3_prefill_tile_m=64,
        )
    )
    assert plan_auto._core_workspace_plan.exl3_roofline
    assert isinstance(plan_auto._exl3_roofline_launches, erl.Exl3RooflineLaunches)
    expected_tile_ms = tuple(
        tm
        for tm, _, _ in erl._reachable_tile_m_ranges(
            cap_m, K, E, "w2a16", torch.cuda.get_device_capability(device), None
        )
    )
    assert (
        tuple(tm for tm, _ in plan_auto._exl3_roofline_launches.c_pre_by_tile_m)
        == expected_tile_ms
    )
    assert tuple(tm for tm, _ in plan_64._exl3_roofline_launches.c_pre_by_tile_m) == (
        64,
    )

    scratch_auto = _alloc_scratch(plan_auto)
    scratch_64 = _alloc_scratch(plan_64)
    gen = torch.Generator(device="cpu").manual_seed(99)

    # Downward and upward transitions across dense (64) -> sparse (32) -> decode (8/1) -> sparse (32) -> dense (64).
    for m in (320, 40, 8, 128, 1, 320):
        a, ids, w = _make_inputs(gen, m=m, H=H, E=E, K=K, device=device)
        out_auto = _run_plan_poisoned(
            plan_auto, scratch_auto, a, experts, w, ids, cap_m=cap_m, H=H, device=device
        )
        out_64 = _run_plan_poisoned(
            plan_64, scratch_64, a, experts, w, ids, cap_m=cap_m, H=H, device=device
        )
        ref_max = float(out_64.float().abs().max().item())
        assert ref_max > 1e-3
        diff = float((out_auto.float() - out_64.float()).abs().max().item())
        assert diff <= 2e-2 * ref_max, (
            f"auto vs tile_m=64 mismatch at M={m}: max_abs={diff:.6f}, ref_max={ref_max:.6f}"
        )

    # Static CUDA graph capture & replay for auto-dispatched tile_m=32 (M=80) and tile_m=64 (M=320).
    for m in (80, 320):
        a, ids, w = _make_inputs(gen, m=m, H=H, E=E, K=K, device=device)
        _poison_scratch(scratch_auto)
        out_eager = torch.empty((m, H), dtype=torch.bfloat16, device=device)
        b12x_moe_fp4(
            binding=_bind(plan_auto, scratch_auto, a, experts, w, ids, out_eager)
        )
        torch.cuda.synchronize(device)

        out_graph = torch.empty((m, H), dtype=torch.bfloat16, device=device)
        binding_graph = _bind(plan_auto, scratch_auto, a, experts, w, ids, out_graph)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            b12x_moe_fp4(binding=binding_graph)
        _poison_scratch(scratch_auto)
        out_graph.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize(device)
        assert torch.isfinite(out_graph).all()
        ref_max = float(out_eager.float().abs().max().item())
        diff = float((out_graph.float() - out_eager.float()).abs().max().item())
        assert diff <= 1e-2 * ref_max

    # Smoke check fused_moe.plan_execution auto-dispatch (exl3_prefill_tile_m=None default).
    a_exec, ids_exec, w_exec = _make_inputs(gen, m=80, H=H, E=E, K=K, device=device)
    execution = fused_moe.plan_execution(
        experts=prepared_experts,
        capacity=fused_moe.ExecutionCapacity(max_tokens=cap_m, top_k=K),
        routing=fused_moe.RoutingSpec(),
    )

    def _primer(state):
        sc = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=s.device)
            for s in state.scratch.scratch_specs()
        )
        out_p = torch.empty((80, H), dtype=torch.bfloat16, device=device)
        b = state.bind(
            scratch=sc,
            a=a_exec,
            experts=prepared_experts,
            topk_weights=w_exec,
            topk_ids=ids_exec,
            output=out_p,
        )
        return PreparedCall(run=lambda: state.run(b), owners=(*sc, out_p))

    with PreparationSession(device=device, autotune=False) as session:
        req = execution.request(name="exl3-tile-m-auto", prepare_call=_primer)
        session.prepare((req,))
        state = require_prepared(req.plan, "moe.decode")
        assert state.scratch.caps.exl3_prefill_tile_m is None
        assert (
            tuple(tm for tm, _ in state.scratch._exl3_roofline_launches.c_pre_by_tile_m)
            == expected_tile_ms
        )
        sc = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=s.device)
            for s in state.scratch.scratch_specs()
        )
        _poison_scratch(sc)
        out_exec = torch.empty((80, H), dtype=torch.bfloat16, device=device)
        state.run(
            state.bind(
                scratch=sc,
                a=a_exec,
                experts=prepared_experts,
                topk_weights=w_exec,
                topk_ids=ids_exec,
                output=out_exec,
            )
        )
        torch.cuda.synchronize(device)
        out_ref = _run_plan_poisoned(
            plan_64,
            scratch_64,
            a_exec,
            experts,
            w_exec,
            ids_exec,
            cap_m=cap_m,
            H=H,
            device=device,
        )
        ref_max = float(out_ref.float().abs().max().item())
        assert (
            float((out_exec.float() - out_ref.float()).abs().max().item())
            <= 2e-2 * ref_max
        )


def test_gpu_exl3_mxfp8_prefill_mode_transition(tmp_path, monkeypatch):
    """Verify prefill_mode='mxfp8' transitions across W2A16 tile_m=32/64 (M<=512) and MXFP8 bs=64 (M>=513)."""
    from b12x.moe.fused_moe._impl import plan_tp_moe_scratch

    require_b12x()
    monkeypatch.delenv("B12X_EXL3_ROOFLINE", raising=False)
    monkeypatch.delenv("B12X_EXL3_PREFILL_MODE", raising=False)

    H, I, E, K, cap_m = 512, 256, 16, 2, 576
    device, layer, _ = _build_synthetic_exl3_layer(tmp_path, H=H, I=I, E=E, seed=53)
    experts = _prepare_fused_moe_experts(layer, H=H, I=I, E=E, device=device)._impl

    plan_mx = plan_tp_moe_scratch(
        _make_caps(
            experts.plan,
            max_tokens=cap_m,
            num_topk=K,
            device=device,
            exl3_prefill_mode="mxfp8",
        )
    )
    plan_ref = plan_tp_moe_scratch(
        _make_caps(
            experts.plan,
            max_tokens=cap_m,
            num_topk=K,
            device=device,
            exl3_prefill_mode="w2a16",
            exl3_prefill_tile_m=64,
        )
    )
    assert plan_mx._exl3_roofline_launches.c_mx_fc1 is not None
    assert plan_mx._exl3_roofline_launches.c_mx_fc2 is not None

    scratch_mx = _alloc_scratch(plan_mx)
    scratch_ref = _alloc_scratch(plan_ref)
    gen = torch.Generator(device="cpu").manual_seed(131)

    # W2A16 tile_m=32 (128) -> W2A16 tile_m=64 (384) -> MXFP8 (576) -> W2A16 tile_m=64 (512) -> tile_m=32 (64).
    for m in (128, 384, 576, 512, 64):
        is_mxfp8 = m >= 513
        a, ids, w = _make_inputs(gen, m=m, H=H, E=E, K=K, device=device)
        out_mx = _run_plan_poisoned(
            plan_mx, scratch_mx, a, experts, w, ids, cap_m=cap_m, H=H, device=device
        )
        out_ref = _run_plan_poisoned(
            plan_ref, scratch_ref, a, experts, w, ids, cap_m=cap_m, H=H, device=device
        )
        got = out_mx.float()
        ref = out_ref.float()
        ref_max = float(ref.abs().max().item())
        assert ref_max > 1e-3
        if is_mxfp8:
            rel_l2 = float((got - ref).norm() / ref.norm().clamp_min(1e-6))
            assert rel_l2 <= 0.10, (
                f"MXFP8 M={m} diverged from W2A16 ref: rel_l2={rel_l2:.5f}"
            )
        else:
            diff = float((got - ref).abs().max().item())
            assert diff <= 2e-2 * ref_max, (
                f"W2A16 M={m} under prefill_mode='mxfp8' diverged: max_abs={diff:.6f}"
            )
