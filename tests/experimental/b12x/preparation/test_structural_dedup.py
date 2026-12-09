"""Fail-closed structural declaration deduplication tests for b12x preparation."""

from __future__ import annotations

from dataclasses import InitVar, asdict, dataclass, field, replace
from enum import Enum, IntEnum
import math
from types import SimpleNamespace
from typing import ClassVar

import pytest
import torch

from b12x.preparation import (
    CandidateResourceIneligibleError,
    CollectiveRequirement,
    FixedMemoryRequirements,
    FrozenMapping,
    Knob,
    MemoryRequirements,
    Plan,
    PreparationSession,
    PreparedCall,
    ScratchBufferSpec,
    TuningContract,
    coalesce_requests,
    declaration_key,
    expand_requests,
)
from b12x.preparation.device import DetectedDevice
from b12x.preparation.session import (
    _UNMEMOIZABLE,
    _frozen_dataclass_accessor,
    _raw_declaration_key,
    _strict_structural_key,
)
from b12x.preparation.types import DeviceIdentity, _CompositePlan


class _ModeEnum(Enum):
    FAST = "fast"
    EXACT = "exact"


class _IntFlagEnum(IntEnum):
    ONE = 1


class _OtherIntEnum(IntEnum):
    ONE = 1


class _MutableEnum(Enum):
    BAD = [1, 2]


@dataclass(frozen=True)
class _LayerQuery:
    op_kind: str
    num_tokens: int
    hidden_size: int
    strides: tuple[int, int]
    dtype: object
    num_experts: int = 0
    world_size: int = 4
    flag: object = False
    scale: object = 1.0
    meta: FrozenMapping = FrozenMapping()
    tag: int = field(default=0, compare=False)


@dataclass(frozen=True, slots=True)
class _SlottedQuery:
    width: int
    dtype: object = torch.bfloat16


class _NonDcSlottedSub(_SlottedQuery):
    __slots__ = ("extra",)

    def __init__(self, width: int, extra: int):
        super().__init__(width=width)
        object.__setattr__(self, "extra", extra)


class _SlottedBase:
    __slots__ = ("base_tag",)


@dataclass(frozen=True, slots=True)
class _DcWithSlottedBase(_SlottedBase):
    width: int


class _SingleStrSlotBase:
    __slots__ = "single_slot"


@dataclass(frozen=True, slots=True)
class _DcWithSingleStrSlotBase(_SingleStrSlotBase):
    width: int


@dataclass(frozen=True, slots=True)
class _SlottedClassAndInitVarQuery:
    width: int
    label: ClassVar[str] = "shared"
    annotation_only: ClassVar[int]
    seed: InitVar[int] = 0

    def __post_init__(self, seed: int) -> None:
        del seed


@dataclass(frozen=True)
class _DictClassAndInitVarQuery:
    width: int
    label: ClassVar[str] = "shared"
    seed: InitVar[int] = 0

    def __post_init__(self, seed: int) -> None:
        del seed


@dataclass(frozen=True, slots=True)
class _UnboundInitFalseQuery:
    width: int
    lazy: int = field(init=False)


@dataclass(frozen=True)
class _UnhashableEqDataclass:
    val: int

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _UnhashableEqDataclass) and self.val == other.val

    __hash__ = None


@dataclass(frozen=True)
class _EmptyQuery:
    pass


@dataclass(frozen=True)
class _SingleFieldQuery:
    width: int


@dataclass
class _MutableQuery:
    width: int


@dataclass(frozen=True)
class _ListFieldQuery:
    widths: list[int]


@dataclass(frozen=True)
class _LayerConfig:
    tile_m: int
    stages: int = 2


def _typed_scalar(value: object) -> object:
    if type(value) is float:
        return (
            "float",
            "nan" if math.isnan(value) else math.copysign(1.0, value),
            repr(value),
        )
    if isinstance(value, Enum):
        return (type(value).__name__, _typed_scalar(value.value))
    if isinstance(value, FrozenMapping):
        return {k: _typed_scalar(v) for k, v in value.items()}
    if isinstance(value, _UnhashableEqDataclass):
        return ("unhashable", value.val)
    if type(value) in (int, bool):
        return (type(value).__name__, value)
    return str(value) if type(value).__module__ == "torch" else value


def _make_contract(
    component_id: str,
    *,
    encode_calls: list[object] | None = None,
    configure_calls: list[object] | None = None,
    tile_values: tuple[int, ...] = (1, 2, 4),
) -> TuningContract:
    def encode_query(q):
        if encode_calls is not None:
            encode_calls.append(q)
        if isinstance(q, _LayerQuery):
            return {
                "op_kind": q.op_kind,
                "num_tokens": q.num_tokens,
                "hidden_size": q.hidden_size,
                "strides": list(q.strides),
                "dtype": str(q.dtype),
                "num_experts": q.num_experts,
                "world_size": q.world_size,
                "flag": _typed_scalar(q.flag),
                "scale": _typed_scalar(q.scale),
                "meta": _typed_scalar(q.meta),
                "tag": q.tag,
            }
        if isinstance(q, _NonDcSlottedSub):
            return {"width": q.width, "dtype": str(q.dtype), "extra": q.extra}
        if isinstance(q, _DcWithSlottedBase):
            return {"width": q.width, "base_tag": getattr(q, "base_tag", None)}
        if isinstance(q, _DcWithSingleStrSlotBase):
            return {"width": q.width, "single_slot": getattr(q, "single_slot", None)}
        if isinstance(q, _SlottedQuery):
            return {"width": q.width, "dtype": str(q.dtype)}
        if isinstance(q, _ListFieldQuery):
            return {"widths": list(q.widths)}
        if isinstance(q, _EmptyQuery):
            return {"empty": True}
        return {"width": getattr(q, "width", 0)}

    def validate_config(q, cfg, device):
        if cfg.tile_m <= 0:
            raise ValueError("tile_m must be positive")

    class _TrackedContract(TuningContract):
        def configure(self, query, *, device, override=None, search=True):
            configure_calls.append(query)
            return super().configure(
                query, device=device, override=override, search=search
            )

    cls = TuningContract if configure_calls is None else _TrackedContract
    return cls(
        component_id=component_id,
        query_schema_version=22,
        config_schema_version=22,
        query_fields=frozenset({"op_kind"}),
        config_fields=frozenset({"tile_m", "stages"}),
        encode_query=encode_query,
        encode_config=asdict,
        decode_config=lambda p: _LayerConfig(tile_m=p["tile_m"], stages=p["stages"]),
        validate_query=lambda q, d: None,
        validate_config=validate_config,
        default_config=lambda q, d: _LayerConfig(tile_m=tile_values[0]),
        knobs=(
            Knob(name="tile_m", values=tile_values),
            Knob(name="stages", values=(2,)),
        ),
    )


def _make_plan(
    contract: TuningContract,
    query: object,
    *,
    shared: bool = False,
    override: _LayerConfig | None = None,
    invocation: dict[str, object] | None = None,
    device: object | None = None,
    materialized: list[int] | None = None,
    closed: list[int] | None = None,
    scratch_bytes: int = 0,
    layer_id: int = 0,
):
    if scratch_bytes > 0:
        mem = FixedMemoryRequirements(
            MemoryRequirements(
                scratch=(
                    ScratchBufferSpec(
                        name="workspace",
                        shape=(scratch_bytes,),
                        dtype=torch.uint8,
                        device=torch.device("cpu"),
                    ),
                )
            )
        )
    else:
        mem = FixedMemoryRequirements(MemoryRequirements())

    def materialize(selection, dev):
        if materialized is not None:
            materialized.append(layer_id)
        return SimpleNamespace(tile_m=selection.config.tile_m, layer=layer_id)

    plan = Plan(
        contract=contract,
        query=query,
        shared=shared,
        override=override,
        invocation=FrozenMapping(invocation or {}),
        _device=device,
        _compile_jobs=lambda cfg, dev: (),
        _memory_requirements=mem,
        _materialize=materialize,
    )
    return plan.request(
        name=f"{contract.component_id}.l{layer_id}.{plan.handle}",
        prepare_call=lambda st: PreparedCall(
            run=lambda: st.tile_m,
            close=None if closed is None else (lambda: closed.append(layer_id)),
        ),
        benchmark_call=lambda st: PreparedCall(run=lambda: st.tile_m),
    )


def _cpu_session(cache_dir, *, autotune: bool = False):
    return PreparationSession(
        device=DetectedDevice(
            ordinal=None,
            identity=DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000"),
        ),
        autotune=autotune,
        cache_dir=cache_dir,
        compile_workers=0,
        prime=False,
    )


def test_multilayer_coalesce_deduplicates_declaration_keys_and_aliases_shared(tmp_path):
    encode_calls: list[object] = []
    shared_contract = _make_contract("test.dedup.gemm", encode_calls=encode_calls)
    private_contract = _make_contract("test.dedup.moe", encode_calls=encode_calls)
    materialized_shared: list[int] = []
    materialized_private: list[int] = []
    closed_shared: list[int] = []

    meta = FrozenMapping({"arch": "sm120", "pdl": True})
    requests = []
    layers = 92
    buckets = (16, 128, 2048)
    for bucket in buckets:
        for layer in range(layers):
            requests.append(
                _make_plan(
                    shared_contract,
                    _LayerQuery(
                        op_kind="gemm",
                        num_tokens=bucket,
                        hidden_size=7168,
                        strides=(7168, 1),
                        dtype=torch.bfloat16,
                        meta=meta,
                    ),
                    shared=True,
                    materialized=materialized_shared,
                    closed=closed_shared,
                    layer_id=layer,
                )
            )
            requests.append(
                _make_plan(
                    private_contract,
                    _LayerQuery(
                        op_kind="moe",
                        num_tokens=bucket,
                        hidden_size=7168,
                        strides=(7168, 1),
                        dtype=torch.bfloat16,
                        num_experts=384,
                        meta=meta,
                    ),
                    shared=False,
                    materialized=materialized_private,
                    layer_id=layer,
                )
            )
    requests = tuple(requests)
    unique_groups = len(buckets) * 2
    assert len(requests) == layers * unique_groups

    expanded, composites = expand_requests(requests)
    assert not composites
    assert len(expanded) == len(requests)
    groups = coalesce_requests(expanded)
    assert len(groups) == unique_groups
    assert all(len(group) == layers for group in groups)
    assert len(encode_calls) == unique_groups

    encode_calls.clear()
    with _cpu_session(tmp_path) as engine:
        engine.candidate_memory_envelope(requests)
        assert len(encode_calls) == unique_groups * 2

        encode_calls.clear()
        result = engine.prepare(requests, autotune=False)
        assert len(result.plans) == len(requests)
        assert len(materialized_shared) == len(buckets)
        assert len(materialized_private) == len(buckets) * layers
        assert len(encode_calls) == unique_groups * 2

        encode_calls.clear()
        selected = {req.plan: _LayerConfig(tile_m=2) for req in requests}
        engine.prepare(requests, autotune=False, selected_configs=selected)
        assert len(encode_calls) == unique_groups * 3
        assert all(
            req.plan.selection.config == _LayerConfig(tile_m=2) for req in requests
        )

        encode_calls.clear()
    assert len(encode_calls) == 0
    assert len(closed_shared) == len(buckets) * 2


def test_structural_dedup_never_collides_and_matches_unmemoized_grouping():
    c1 = _make_contract("test.collision.a")
    c2 = _make_contract("test.collision.b")
    base_q = _LayerQuery(
        op_kind="moe",
        num_tokens=64,
        hidden_size=4096,
        strides=(4096, 1),
        dtype=torch.bfloat16,
        num_experts=88,
        world_size=4,
        flag=1,
        scale=0.0,
        meta=FrozenMapping({"k": 1}),
        tag=0,
    )
    variants = [
        ("base", _make_plan(c1, base_q)),
        ("shape_m", _make_plan(c1, replace(base_q, num_tokens=128))),
        ("strides", _make_plan(c1, replace(base_q, strides=(8192, 1)))),
        ("dtype_fp16", _make_plan(c1, replace(base_q, dtype=torch.float16))),
        ("experts_384", _make_plan(c1, replace(base_q, num_experts=384))),
        ("world_size_8", _make_plan(c1, replace(base_q, world_size=8))),
        ("bool_vs_int", _make_plan(c1, replace(base_q, flag=True))),
        ("float_vs_int", _make_plan(c1, replace(base_q, flag=1.0))),
        ("enum_vs_str", _make_plan(c1, replace(base_q, flag=_ModeEnum.FAST))),
        ("enum_exact", _make_plan(c1, replace(base_q, flag=_ModeEnum.EXACT))),
        ("int_enum_vs_int", _make_plan(c1, replace(base_q, flag=_IntFlagEnum.ONE))),
        ("other_int_enum", _make_plan(c1, replace(base_q, flag=_OtherIntEnum.ONE))),
        ("neg_zero", _make_plan(c1, replace(base_q, scale=-0.0))),
        (
            "meta_bool_vs_int",
            _make_plan(c1, replace(base_q, meta=FrozenMapping({"k": True}))),
        ),
        ("compare_false_tag", _make_plan(c1, replace(base_q, tag=1))),
        ("invocation_kwarg", _make_plan(c1, base_q, invocation={"mode": "alt"})),
        ("override_cfg", _make_plan(c1, base_q, override=_LayerConfig(tile_m=2))),
        ("device_cuda0", _make_plan(c1, base_q, device=torch.device("cuda", 0))),
        ("device_cuda1", _make_plan(c1, base_q, device=torch.device("cuda", 1))),
        ("device_str", _make_plan(c1, base_q, device="cuda:0")),
        ("other_contract", _make_plan(c2, base_q)),
    ]

    memo = ({}, {})
    seen_keys = set()
    for label, req in variants:
        rk = _raw_declaration_key(req.plan, memo)
        assert rk is not _UNMEMOIZABLE, f"{label} should produce a structural key"
        assert rk not in seen_keys, f"{label} collided with another variant"
        seen_keys.add(rk)

    # Verify coalesce_requests grouping parity against unmemoized declaration_key.
    reqs = tuple(req for _, req in variants)
    expected_groups = len({declaration_key(req.plan) for req in reqs})
    assert expected_groups == len(variants)
    assert len(coalesce_requests(reqs)) == expected_groups

    # Distinct collective ranks stay separate during coalescing.
    r_tp2 = _make_plan(c1, base_q)
    r_tp4 = _make_plan(c1, base_q)
    r_tp2 = r_tp2.plan.request(
        name="coll.tp2",
        prepare_call=r_tp2.prepare_call,
        collective=CollectiveRequirement("c0", (0, 1)),
    )
    r_tp4 = r_tp4.plan.request(
        name="coll.tp4",
        prepare_call=r_tp4.prepare_call,
        collective=CollectiveRequirement("c1", (0, 1, 2, 3)),
    )
    assert len(coalesce_requests((r_tp2, r_tp4))) == 2

    # 0-field, 1-field, and slotted frozen dataclasses memoize and group accurately.
    slot_a = _make_plan(c1, _SlottedQuery(4, torch.bfloat16))
    slot_b = _make_plan(c1, _SlottedQuery(4, torch.float16))
    slot_c = _make_plan(c1, _SlottedQuery(4, torch.bfloat16))
    assert len(coalesce_requests((slot_a, slot_b, slot_c))) == 2

    e1, e2 = _make_plan(c1, _EmptyQuery()), _make_plan(c1, _EmptyQuery())
    assert _raw_declaration_key(e1.plan, memo) == _raw_declaration_key(e2.plan, memo)
    assert len(coalesce_requests((e1, e2))) == 1

    s1, s2, s3 = (
        _make_plan(c1, _SingleFieldQuery(1)),
        _make_plan(c1, _SingleFieldQuery(1)),
        _make_plan(c1, _SingleFieldQuery(2)),
    )
    assert len(coalesce_requests((s1, s2, s3))) == 2


def test_slotted_subclasses_classvars_and_unhashable_members_fail_closed_safely():
    c = _make_contract("test.edgecases")
    memo = ({}, {})

    # SF1: Non-dataclass slotted subclass & slotted non-dataclass bases fail closed.
    assert _frozen_dataclass_accessor(_NonDcSlottedSub) is None
    assert _frozen_dataclass_accessor(_DcWithSlottedBase) is None
    assert _frozen_dataclass_accessor(_DcWithSingleStrSlotBase) is None

    sub_a = _make_plan(c, _NonDcSlottedSub(4, extra=10))
    sub_b = _make_plan(c, _NonDcSlottedSub(4, extra=20))
    assert _raw_declaration_key(sub_a.plan, memo) is _UNMEMOIZABLE
    assert len(coalesce_requests((sub_a, sub_b))) == 2

    base_a = _DcWithSlottedBase(4)
    base_b = _DcWithSlottedBase(4)
    object.__setattr__(base_a, "base_tag", 1)
    object.__setattr__(base_b, "base_tag", 2)
    assert len(coalesce_requests((_make_plan(c, base_a), _make_plan(c, base_b)))) == 2

    str_a = _DcWithSingleStrSlotBase(4)
    str_b = _DcWithSingleStrSlotBase(4)
    object.__setattr__(str_a, "single_slot", "x")
    object.__setattr__(str_b, "single_slot", "y")
    assert len(coalesce_requests((_make_plan(c, str_a), _make_plan(c, str_b)))) == 2

    # SF2: ClassVar / InitVar work on both slotted and dict frozen dataclasses;
    # unbound init=False fields fail closed instead of raising AttributeError.
    for cls in (_SlottedClassAndInitVarQuery, _DictClassAndInitVarQuery):
        r1 = _make_plan(c, cls(width=8, seed=1))
        r2 = _make_plan(c, cls(width=8, seed=2))
        r3 = _make_plan(c, cls(width=16, seed=1))
        assert _raw_declaration_key(r1.plan, memo) is not _UNMEMOIZABLE
        assert len(coalesce_requests((r1, r2, r3))) == 2

    unbound = _make_plan(c, _UnboundInitFalseQuery(width=8))
    assert _raw_declaration_key(unbound.plan, memo) is _UNMEMOIZABLE
    assert len(coalesce_requests((unbound,))) == 1

    # SF3: FrozenMapping holding an unhashable frozen dataclass produces a hashable
    # structural key and never raises TypeError in decl_memo or coalesce_requests.
    base_q = _LayerQuery("op", 16, 64, (64, 1), "bf16")
    uh_a = _make_plan(
        c, replace(base_q, meta=FrozenMapping({"u": _UnhashableEqDataclass(1)}))
    )
    uh_b = _make_plan(
        c, replace(base_q, meta=FrozenMapping({"u": _UnhashableEqDataclass(1)}))
    )
    uh_c = _make_plan(
        c, replace(base_q, meta=FrozenMapping({"u": _UnhashableEqDataclass(2)}))
    )
    rk_a = _raw_declaration_key(uh_a.plan, memo)
    rk_b = _raw_declaration_key(uh_b.plan, memo)
    rk_c = _raw_declaration_key(uh_c.plan, memo)
    assert rk_a is not _UNMEMOIZABLE and rk_a == rk_b and rk_a != rk_c
    assert hash(rk_a) == hash(rk_b)
    assert len(coalesce_requests((uh_a, uh_b, uh_c))) == 2


def test_unmemoizable_queries_and_depth_limit_fail_closed_to_full_declaration_key():
    c = _make_contract("test.fallback")
    memo = ({}, {})

    q_extra = _LayerQuery("op", 16, 64, (64, 1), "bf16")
    object.__setattr__(q_extra, "unexpected_attr", 99)
    q_nan = replace(_LayerQuery("op", 16, 64, (64, 1), "bf16"), scale=float("nan"))
    q_mut_enum = replace(
        _LayerQuery("op", 16, 64, (64, 1), "bf16"), flag=_MutableEnum.BAD
    )

    for q in (
        _MutableQuery(width=1),
        SimpleNamespace(width=1),
        _ListFieldQuery(widths=[1, 2]),
        q_nan,
        q_extra,
        q_mut_enum,
    ):
        req = _make_plan(c, q)
        assert _raw_declaration_key(req.plan, memo) is _UNMEMOIZABLE
        assert len(coalesce_requests((req,))) == 1
        assert declaration_key(req.plan) is not None

    # Nested tuple containing int(1) vs bool(True) stays distinct.
    assert _strict_structural_key((1, 2), memo) != _strict_structural_key(
        (True, 2), memo
    )

    # Depth cutoff: nesting <= 8 memoizes, > 8 fails closed.
    nested_ok: object = 1
    for _ in range(8):
        nested_ok = (nested_ok,)
    assert _strict_structural_key(nested_ok, memo) is not _UNMEMOIZABLE
    assert _strict_structural_key((nested_ok,), memo) is _UNMEMOIZABLE


def test_selected_configs_dedup_validation_rejects_conflicts_and_overrides(tmp_path):
    configure_calls: list[object] = []
    c = _make_contract("test.sel.valid", configure_calls=configure_calls)
    q = _LayerQuery("gemm", 32, 1024, (1024, 1), "bf16")
    reqs = tuple(
        _make_plan(
            c,
            replace(q),
            shared=True,
            override=_LayerConfig(tile_m=1) if i == 17 else None,
            layer_id=i,
        )
        for i in range(32)
    )
    with _cpu_session(tmp_path) as engine:
        with pytest.raises(ValueError, match="conflicts with the plan override"):
            engine.begin(reqs, selected_configs={reqs[17].plan: _LayerConfig(tile_m=2)})
        with pytest.raises(ValueError, match="different configurations"):
            engine.begin(
                reqs[:10],
                selected_configs={
                    reqs[0].plan: _LayerConfig(tile_m=2),
                    reqs[5].plan: _LayerConfig(tile_m=4),
                },
            )
        configure_calls.clear()
        engine.prepare(
            reqs[:10],
            autotune=False,
            selected_configs={req.plan: _LayerConfig(tile_m=2) for req in reqs[:10]},
        )
        assert len(configure_calls) == 2


def test_shared_aliasing_under_scratch_limit_and_release_ownership(tmp_path):
    encode_calls: list[object] = []
    c = _make_contract("test.shared.scratch", encode_calls=encode_calls)
    q = _LayerQuery("gemm", 16, 1024, (1024, 1), "bf16")
    reqs = tuple(
        _make_plan(c, replace(q), shared=True, scratch_bytes=256, layer_id=i)
        for i in range(6)
    )
    with _cpu_session(tmp_path) as engine:
        engine.configure_scratch_limit(512)
        engine.prepare(reqs, autotune=False)
        shared_payload = reqs[0].plan.prepared
        assert all(req.plan.prepared is shared_payload for req in reqs)
        encode_calls.clear()

        # Releasing owner transfers ownership without re-encoding.
        engine.release(reqs[0].plan)
        assert reqs[0].plan.prepared is None
        assert reqs[0].plan not in engine._shared_keys
        assert len(engine._shared) == 1
        assert encode_calls == []

        extra = _make_plan(c, replace(q), shared=True, scratch_bytes=256, layer_id=99)
        engine.prepare((extra,), autotune=False)
        assert extra.plan.prepared is shared_payload

        engine.release_many(tuple(r.plan for r in reqs[1:]) + (extra.plan,))
        assert not engine._shared
        assert not engine._shared_keys
        assert shared_payload.closed

    # Exceeding scratch_limit fails closed even for shared plans.
    over_reqs = tuple(
        _make_plan(c, replace(q), shared=True, scratch_bytes=1024, layer_id=i)
        for i in range(3)
    )
    with _cpu_session(tmp_path / "over") as engine:
        engine.configure_scratch_limit(512)
        with pytest.raises(CandidateResourceIneligibleError):
            engine.prepare(over_reqs, autotune=False)


def test_expand_requests_preserves_order_with_and_without_composites():
    c = _make_contract("test.expand")
    r_a = _make_plan(c, _LayerQuery("op", 1, 8, (8, 1), "bf16"), layer_id=0)
    r_b = r_a.plan.request(
        name="b",
        prepare_call=r_a.prepare_call,
        dependencies=(r_a.name, r_a.name),
    )
    expanded, composites = expand_requests((r_b, r_a))
    assert not composites
    assert [r.name for r in expanded] == [r_a.name, "b"]
    assert expanded[1].dependencies == (r_a.name,)

    child1 = _make_plan(c, _LayerQuery("op", 1, 8, (8, 1), "bf16"), layer_id=1).plan
    child2 = _make_plan(c, _LayerQuery("op", 2, 8, (8, 1), "bf16"), layer_id=2).plan
    comp = _CompositePlan(
        component_id="test.expand",
        capacity_metadata={},
        variants={1: child1, 2: child2},
        _assemble=lambda states, dev: states,
    )
    r_comp = comp.request(
        name="comp",
        prepare_calls={
            1: lambda st: PreparedCall(run=lambda: st.tile_m),
            2: lambda st: PreparedCall(run=lambda: st.tile_m),
        },
        dependencies=(r_a.name,),
    )
    r_after = _make_plan(c, _LayerQuery("op", 4, 8, (8, 1), "bf16"), layer_id=3)
    r_after = r_after.plan.request(
        name="after",
        prepare_call=r_after.prepare_call,
        dependencies=("comp", r_a.name, "comp"),
    )
    expanded2, composites2 = expand_requests((r_after, r_comp, r_a))
    assert "comp" in composites2
    assert [r.name for r in expanded2] == [r_a.name, "comp/m1", "comp/m2", "after"]
    assert expanded2[-1].dependencies == ("comp/m1", "comp/m2", r_a.name)
