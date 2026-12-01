"""L2 policies separate preparation races and their cached selections."""

from types import SimpleNamespace

import pytest
import torch

from b12x.preparation import DetectedDevice, PreparationSession, PreparedCall
from b12x.preparation import _measurement
from b12x.preparation._cache import SelectionCache, cache_identity
from b12x._lib.compile_plan import ProgramKey


def test_cache_policy_is_explicit_and_fixed_for_a_session():
    with PreparationSession(
        device=DetectedDevice(None, None), autotune=False
    ) as session:
        assert session.cache_policy == "cold"
    with PreparationSession(
        device=DetectedDevice(None, None), autotune=False, cache_policy="warm"
    ) as session:
        assert session.cache_policy == "warm"
        with pytest.raises(AttributeError):
            session.cache_policy = "cold"
    with pytest.raises(ValueError, match="cache_policy"):
        PreparationSession(device=DetectedDevice(None, None), cache_policy="unknown")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_warm_and_cold_selections_have_distinct_caches(tmp_path):
    default = cache_identity({}, 0)
    cold = cache_identity({}, 0, cache_policy="cold")
    warm = cache_identity({}, 0, cache_policy="warm")
    assert default == cold
    assert cold["measurement"] == "stream_gated_events_v4"
    assert cold["l2_cache_size"] == int(
        torch.cuda.get_device_properties(0).L2_cache_size
    )
    cold_cache = SelectionCache(tmp_path, cold)
    warm_cache = SelectionCache(tmp_path, warm)
    assert cold_cache.path != warm_cache.path
    cold_cache.save(
        "query",
        assignment={"width": 2},
        config={"width": 2},
        coverage=dict(
            cartesian_count=2, legal_count=2, effective_count=2, measured_count=2
        ),
        programs=(ProgramKey("cute", "test-program"),),
    )
    assert cold_cache.get("query") is not None
    assert warm_cache.get("query") is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("policy", ("cold", "warm"))
def test_captured_race_uses_the_requested_l2_policy(monkeypatch, policy):
    source = torch.arange(4096, dtype=torch.float32, device="cuda")
    activation = torch.empty_like(source)
    output = torch.empty_like(source)
    requested = []
    flush = _measurement._l2_flush_fn

    def record_flush(device, *, enabled):
        requested.append(enabled)
        return flush(device, enabled=enabled)

    monkeypatch.setattr(_measurement, "_l2_flush_fn", record_flush)
    call = _measurement.capture_benchmark_call(
        PreparedCall(
            run=lambda: torch.add(activation, 1, out=output),
            produce=lambda: activation.copy_(source),
            owners=(source, activation, output),
        )
    )
    race = None
    try:
        race = _measurement._prepare_race(
            (call,), device_ordinal=0, samples=1, cache_policy=policy
        )
        result = _measurement._measure_race(race, device_ordinal=0, rounds=1)
        assert requested == [policy == "cold"]
        assert len(result.latencies_us) == 1 and result.latencies_us[0] > 0
        torch.testing.assert_close(output, source + 1, rtol=0, atol=0)
    finally:
        if race is not None:
            race.close()
            assert race.eviction is None
        call.close()


def test_l2_flush_never_shrinks_under_vram_pressure(monkeypatch):
    props = SimpleNamespace(L2_cache_size=96 * 1024**2)
    requested_sizes = []
    empty_cache_calls = []
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: props)
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda _d: (64 * 1024**2, 32 * 1024**3)
    )
    monkeypatch.setattr(
        torch.cuda, "empty_cache", lambda: empty_cache_calls.append(True)
    )

    def fail_alloc(size, *, dtype=None, device=None):
        requested_sizes.append(size)
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(torch, "ones", fail_alloc)
    with pytest.raises(MemoryError, match="cold-L2 clean read eviction requires"):
        _measurement._l2_flush_fn(torch.device("cuda", 0), enabled=True)
    # Must request full >= 2*L2 without shrinking, and retry once after empty_cache().
    expected_elems = (2 * 96 * 1024**2) // 4
    assert requested_sizes == [expected_elems, expected_elems]
    assert empty_cache_calls == [True]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_l2_flush_uses_pytorch_caching_allocator_pool_under_low_driver_free(
    monkeypatch,
):
    props = torch.cuda.get_device_properties(0)
    l2 = int(props.L2_cache_size)
    flush_bytes = ((max(2 * l2, 64 << 20) + 3) // 4) * 4
    # Populate PyTorch's caching allocator free pool, then simulate low driver mem_get_info.
    seed = torch.empty(flush_bytes // 4 + 1024, dtype=torch.float32, device="cuda:0")
    del seed
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (0, 32 * 1024**3))
    flush = _measurement._l2_flush_fn(torch.device("cuda", 0), enabled=True)
    assert flush is not None
    assert flush.borrowed is False
    assert flush.eviction_bytes == flush_bytes
    assert flush.view_count == 1
    with torch.inference_mode():
        flush()
    torch.cuda.synchronize()


def test_rotating_repetition_count_scales_with_l2_cache_size():
    l2 = 96 * 1024**2
    # 40 layers x 9.45 MiB -> K=22, (21*9.45=198.5 MiB >= 192 MiB) => Tier 1 zero-flush
    call = PreparedCall(
        run=lambda: None,
        rotating_calls=tuple((lambda: None) for _ in range(40)),
        working_set_bytes=int(9.45 * 1024**2),
    )
    count, zero_flush = _measurement.rotating_repetition_count(call, l2_cache_bytes=l2)
    assert count == 22
    assert zero_flush is True

    # 40 layers x 3.38 MiB -> 131.8 MiB < 192 MiB => Hybrid Tier 1b (K=8 + clean read-evict)
    small_call = PreparedCall(
        run=lambda: None,
        rotating_calls=tuple((lambda: None) for _ in range(40)),
        working_set_bytes=int(3.38 * 1024**2),
    )
    count_small, zero_flush_small = _measurement.rotating_repetition_count(
        small_call, l2_cache_bytes=l2
    )
    assert count_small == _measurement.ROTATING_MIN_CALLS
    assert zero_flush_small is False


def test_capture_benchmark_call_cold_never_captures_unrotated_repetitions(monkeypatch):
    from contextlib import contextmanager

    ops = []
    stream = SimpleNamespace(wait_stream=lambda other: None, synchronize=lambda: None)
    graph = SimpleNamespace(reset=lambda: None, replay=lambda: None)

    @contextmanager
    def scope(*args, **kwargs):
        yield

    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: graph)
    monkeypatch.setattr(torch.cuda, "Stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "stream", scope)
    monkeypatch.setattr(torch.cuda, "graph", scope)

    call = PreparedCall(run=lambda: ops.append("op"), produce=lambda: None)
    captured = _measurement.capture_benchmark_call(
        call, repetitions=8, cache_policy="cold"
    )
    # 2 primes + 1 captured invocation (never 8 warm invocations in one graph)
    assert len(ops) == 3
    assert captured.benchmark_repetitions == 1
    assert captured.cold_repetitions == 8
    captured.close()

    # Rotating calls DO capture R <= len(rotating_calls) disjoint invocations under cold policy,
    # and slice rotating_calls on the returned call so downstream zero-flush checks stay accurate.
    rot_ops = []
    rot_call = PreparedCall(
        run=lambda: None,
        produce=lambda: None,
        rotating_calls=tuple((lambda i=i: rot_ops.append(i)) for i in range(40)),
        working_set_bytes=10 * 1024**2,
    )
    captured_rot = _measurement.capture_benchmark_call(
        rot_call, repetitions=8, cache_policy="cold"
    )
    assert captured_rot.benchmark_repetitions == 8
    assert captured_rot.cold_repetitions == 1
    assert len(captured_rot.rotating_calls) == 8
    # 8 * 10 MiB = 80 MiB < 2 * 96 MiB -> must NOT falsely claim zero_flush=True
    rot_count, zero_flush = _measurement.rotating_repetition_count(
        captured_rot, l2_cache_bytes=96 * 1024**2
    )
    assert rot_count == 8
    assert zero_flush is False
    # 2 prime passes of 8 + 1 captured pass of 8 = 24
    assert len(rot_ops) == 24
    captured_rot.close()

    # Capturing repetitions=1 clears rotating_calls so prepare_race_steps replays the graph.
    captured_one = _measurement.capture_benchmark_call(
        rot_call, repetitions=1, cache_policy="cold"
    )
    assert captured_one.benchmark_repetitions == 1
    assert captured_one.rotating_calls == ()
    captured_one.close()

    # Cold capture rejects wrap-around repetitions > len(rotating_calls).
    short_rot = PreparedCall(
        run=lambda: None,
        produce=lambda: None,
        rotating_calls=(lambda: None, lambda: None),
        working_set_bytes=10 * 1024**2,
    )
    with pytest.raises(ValueError, match="forbids repetitions exceeding"):
        _measurement.capture_benchmark_call(
            short_rot, repetitions=8, cache_policy="cold"
        )


def test_prepare_race_rejects_unrotated_repetitions_under_cold():
    call = PreparedCall(run=lambda: None, produce=lambda: None)
    with pytest.raises(ValueError, match="forbids repetitions > 1"):
        next(
            _measurement.prepare_race_steps(
                (call,), device_ordinal=0, samples=1, cache_policy="cold", repetitions=4
            )
        )
    warm_captured = PreparedCall(
        run=lambda: None, produce=lambda: None, benchmark_repetitions=100
    )
    with pytest.raises(ValueError, match="forbids repetitions > 1"):
        next(
            _measurement.prepare_race_steps(
                (warm_captured,),
                device_ordinal=0,
                samples=1,
                cache_policy="cold",
                repetitions=1,
            )
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_borrowed_read_evict_uses_zero_extra_vram_even_under_pressure(monkeypatch):
    props = torch.cuda.get_device_properties(0)
    l2 = int(props.L2_cache_size)
    # Allocate two resident read-only tensors totaling >= 2*L2
    half = (l2 + 3) // 4 + 1024
    w0 = torch.randint(0, 1000, (half,), dtype=torch.int32, device="cuda:0")
    w1 = torch.randint(0, 1000, (half,), dtype=torch.int32, device="cuda:0")
    snap0, snap1 = w0.clone(), w1.clone()

    # Simulate severe VRAM pressure (0 bytes free)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (0, 32 * 1024**3))
    torch.cuda.synchronize()
    before_alloc = torch.cuda.memory_allocated(0)
    flush = _measurement._l2_flush_fn(
        torch.device("cuda", 0), enabled=True, eviction_sources=(w0, w1)
    )
    assert flush is not None
    assert flush.borrowed is True
    assert flush.eviction_kind == "borrowed_read"
    assert flush.eviction_bytes >= 2 * l2
    # Only the scalar 4-byte reduction output is allocated (<< 1 MiB)
    assert torch.cuda.memory_allocated(0) - before_alloc < (1 << 20)
    with torch.inference_mode():
        flush()
    torch.cuda.synchronize()
    assert torch.equal(w0, snap0)
    assert torch.equal(w1, snap1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_tier1_rotating_layer_race_runs_zero_flush():
    props = torch.cuda.get_device_properties(0)
    l2 = int(props.L2_cache_size)
    # 12 disjoint weight chunks spanning >= 2.5 * L2
    chunk_bytes = (3 * l2) // 12
    elems = chunk_bytes // 2  # bf16
    weights = [
        torch.ones((1, elems), dtype=torch.bfloat16, device="cuda:0") for _ in range(12)
    ]
    out_a = torch.empty((1,), dtype=torch.bfloat16, device="cuda:0")
    out_b = torch.empty((1,), dtype=torch.bfloat16, device="cuda:0")

    call_a = PreparedCall(
        run=lambda: torch.sum(weights[0], dim=1, out=out_a),
        produce=lambda: None,
        rotating_calls=tuple(
            (lambda w=w: torch.sum(w, dim=1, out=out_a)) for w in weights
        ),
        working_set_bytes=chunk_bytes,
    )
    call_b = PreparedCall(
        run=lambda: torch.sum(weights[0], dim=1, out=out_b),
        produce=lambda: None,
        rotating_calls=tuple(
            (
                lambda w=w: (
                    torch.sum(w, dim=1, out=out_b),
                    torch.sum(w, dim=1, out=out_b),
                )
            )
            for w in weights
        ),
        working_set_bytes=chunk_bytes,
    )
    race = None
    try:
        race = _measurement._prepare_race(
            (call_a, call_b), device_ordinal=0, samples=1, cache_policy="cold"
        )
        assert race.eviction is None
        assert all(timer.zero_flush for timer in race.timers)
        assert all(timer.repetitions >= 8 for timer in race.timers)
        measured = _measurement._consume(
            _measurement.measure_race_steps(
                race, device_ordinal=0, rounds=7, eliminate=True
            )
        )
        assert len(measured.latencies_us) == 2
        assert measured.latencies_us[0] < measured.latencies_us[1]
    finally:
        if race is not None:
            race.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_detected_device_tracks_l2_cache_size():
    from b12x.preparation import detect_device

    detected = detect_device(0)
    expected_l2 = int(torch.cuda.get_device_properties(0).L2_cache_size)
    assert detected.l2_cache_size == expected_l2


def test_tier2_adaptive_repeats_are_bounded_under_cold_eviction(monkeypatch):
    class _FakeTimer:
        def __init__(self, latency_us, *, eviction=True, repetitions=1, rotating=False):
            self.repetitions = repetitions
            self.eviction = (lambda: None) if eviction else None
            self.rotating_slice = ((lambda: None,) * repetitions) if rotating else ()
            self.zero_flush = False
            self.call = None
            self._latency_us = latency_us
            self.replays = 0

        def replay(self):
            self.replays += 1

        def samples(self):
            return (self._latency_us, self._latency_us)

    def _fake_replay(timers, **_kw):
        for t in timers:
            t.replay()
        return 0

    monkeypatch.setattr(_measurement, "_replay_timers", _fake_replay)

    # Fast 2.0 us Tier-2 kernel: capped at TIER2_MAX_SAMPLES // sample_count = 3 replays/round
    # instead of ROUND_BUDGET_US/(2*2)=64 replays/round.
    fast_a = _FakeTimer(2.0)
    fast_b = _FakeTimer(2.5)
    race_fast = _measurement.PreparedRace(
        (fast_a, fast_b), lambda: None, sample_count=2
    )
    _measurement._consume(
        _measurement.measure_race_steps(
            race_fast, device_ordinal=None, rounds=3, eliminate=False
        )
    )
    assert fast_a.replays == 9
    assert fast_b.replays == 9

    # sample_count == 4: floor(6 // 4) = 1 replay/round (4 samples/round, never 8).
    wide_a = _FakeTimer(2.0)
    wide_b = _FakeTimer(2.5)
    race_wide = _measurement.PreparedRace(
        (wide_a, wide_b), lambda: None, sample_count=4
    )
    _measurement._consume(
        _measurement.measure_race_steps(
            race_wide, device_ordinal=None, rounds=3, eliminate=False
        )
    )
    assert wide_a.replays == 3
    assert wide_b.replays == 3

    # 2 <= N < 8 rotating layers under explicit eviction: bounded (not 33 replays / 66 flushes).
    rot4_a = _FakeTimer(3.0, repetitions=4, rotating=True)
    rot4_b = _FakeTimer(3.5, repetitions=4, rotating=True)
    race_rot4 = _measurement.PreparedRace(
        (rot4_a, rot4_b), lambda: None, sample_count=2
    )
    _measurement._consume(
        _measurement.measure_race_steps(
            race_rot4, device_ordinal=None, rounds=3, eliminate=False
        )
    )
    assert rot4_a.replays == 3
    assert rot4_b.replays == 3

    # Slow 100 us Tier-2 kernel: 1 replay/round (no 2x ceil overshoot from 256/200)
    slow_a = _FakeTimer(100.0)
    slow_b = _FakeTimer(110.0)
    race_slow = _measurement.PreparedRace(
        (slow_a, slow_b), lambda: None, sample_count=2
    )
    _measurement._consume(
        _measurement.measure_race_steps(
            race_slow, device_ordinal=None, rounds=3, eliminate=False
        )
    )
    assert slow_a.replays == 3
    assert slow_b.replays == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_borrowed_read_evict_prefers_largest_storages_first():
    props = torch.cuda.get_device_properties(0)
    l2 = int(props.L2_cache_size)
    smalls = [
        torch.ones((1024,), dtype=torch.int32, device="cuda:0") for _ in range(16)
    ]
    big = torch.ones(((2 * l2 + 3) // 4 + 1024,), dtype=torch.int32, device="cuda:0")
    flush = _measurement._l2_flush_fn(
        torch.device("cuda", 0), enabled=True, eviction_sources=(*smalls, big)
    )
    assert flush is not None and flush.borrowed is True
    # Only the single largest buffer should be needed (1 view, not 17)
    assert flush.view_count == 1
    assert flush.source_storage_ptrs == frozenset(
        {int(big.untyped_storage().data_ptr())}
    )


def test_l2_cache_size_missing_or_non_positive_fails_closed(monkeypatch):
    from b12x.preparation import device as device_mod

    monkeypatch.setattr(device_mod, "_DEVICE_CACHE", {})
    monkeypatch.setattr(device_mod, "_DEVICE_UUID_CACHE", {})
    monkeypatch.setattr(device_mod, "_DEVICE_SHARED_MEMORY_CACHE", {})
    monkeypatch.setattr(device_mod, "_DEVICE_MULTIPROCESSOR_SHARED_MEMORY_CACHE", {})
    monkeypatch.setattr(device_mod, "_DEVICE_L2_CACHE_SIZE_CACHE", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", lambda _d: _null_ctx())
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _d: "RTX 5090")

    for bad_l2 in (None, 0, -1, True, False, 96.5, 100.0, "100663296", "unknown"):
        props = SimpleNamespace(
            major=12,
            minor=0,
            multi_processor_count=170,
            name="RTX 5090",
            uuid="GPU-0",
            shared_memory_per_block_optin=101376,
            shared_memory_per_multiprocessor=101376,
            L2_cache_size=bad_l2,
        )
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d, p=props: p)
        with pytest.raises(RuntimeError, match="CUDA L2 cache size is unavailable"):
            device_mod.detect_device(0)
        with pytest.raises(RuntimeError, match="CUDA L2 cache size is unavailable"):
            cache_identity({}, 0)
        with pytest.raises(RuntimeError, match="CUDA L2 cache size is unavailable"):
            _measurement._device_l2_cache_bytes(0)


def _null_ctx():
    from contextlib import nullcontext

    return nullcontext()


class _FakeCudaTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, data, *, fake_ptr=None):
        tensor = torch.Tensor._make_subclass(cls, data, require_grad=False)
        tensor._fake_ptr = fake_ptr
        return tensor

    @property
    def is_cuda(self) -> bool:
        return True


def test_clear_eviction_sources_enforces_lifecycle_guards_and_exposes_public_property():
    import threading

    from b12x.preparation import DetectedDevice, PreparationSession

    sess = PreparationSession(device=DetectedDevice(None, None), autotune=False)
    fake_w = _FakeCudaTensor(torch.zeros(4, dtype=torch.int32))
    assert sess.eviction_sources == ()
    assert sess.register_eviction_source([fake_w]) == 1
    assert sess.eviction_sources == (fake_w,)

    # Rejects mutation from another thread.
    errors = []

    def worker():
        try:
            sess.clear_eviction_sources()
        except Exception as exc:
            errors.append(exc)

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert len(errors) == 1 and isinstance(errors[0], RuntimeError)

    # Rejects clear while a preparation job is active.
    sess._job = object()
    with pytest.raises(RuntimeError, match="cannot change during preparation"):
        sess.clear_eviction_sources()
    sess._job = None

    sess.clear_eviction_sources()
    assert sess.eviction_sources == ()

    # Rejects clear after session close.
    sess.close()
    with pytest.raises(RuntimeError, match="closed"):
        sess.clear_eviction_sources()


def test_collective_race_uses_warm_policy_with_repetitions_under_cold_session(
    monkeypatch,
):
    """Unmocked _collective.race -> job._measure -> prepare_race_steps under cold session."""
    from contextlib import contextmanager

    from b12x.preparation import (
        CollectiveRequirement,
        DetectedDevice,
        DeviceIdentity,
        Knob,
        MemoryRequirements,
        PreparationSession,
        TuningContract,
        _collective,
        custom_plan,
    )
    from b12x.preparation.session import PreparationJob, _Obligation, _Trial

    stream = SimpleNamespace(
        wait_stream=lambda _other: None,
        synchronize=lambda: None,
        cuda_stream=0,
    )
    graph = SimpleNamespace(reset=lambda: None, replay=lambda: None)

    @contextmanager
    def scope(*_args, **_kwargs):
        yield

    class _FakeEvent:
        def __init__(self, enable_timing=True):
            self.enable_timing = enable_timing

        def record(self, _stream=None):
            return None

        def elapsed_time(self, _other):
            return 0.5  # 500 us total -> 5 us/rep for 100 reps

    class _FakeGate:
        @contextmanager
        def hold(self, _stream):
            yield

        def close(self):
            return None

    from b12x._lib import program_cache

    monkeypatch.setattr(program_cache, "stack_limit_bytes", lambda: 1024)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_a: None)
    monkeypatch.setattr(torch.cuda, "device", scope)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: graph)
    monkeypatch.setattr(torch.cuda, "Stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a: stream)
    monkeypatch.setattr(torch.cuda, "stream", scope)
    monkeypatch.setattr(torch.cuda, "graph", scope)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(_measurement, "_StreamGate", _FakeGate)
    monkeypatch.setattr(_measurement, "no_compilation", scope)

    seen_prepare_args = []
    orig_prepare = _measurement.prepare_race_steps

    def spy_prepare(*args, **kwargs):
        seen_prepare_args.append(dict(kwargs))
        return orig_prepare(*args, **kwargs)

    monkeypatch.setattr(_measurement, "prepare_race_steps", spy_prepare)

    contract = TuningContract(
        component_id="test.collective.warm_reps",
        query_schema_version=1,
        config_schema_version=1,
        query_fields=frozenset({"m"}),
        config_fields=frozenset({"algo"}),
        encode_query=lambda q: {"m": q},
        encode_config=lambda c: {"algo": c},
        decode_config=lambda d: d["algo"],
        validate_query=lambda q, d: None,
        validate_config=lambda q, c, d: None,
        default_config=lambda q, d: 0,
        knobs=(Knob(name="algo", values=(0, 1)),),
    )
    plan = custom_plan(
        contract=contract,
        query=1,
        compile_jobs=lambda c, d: (),
        memory_requirements=lambda c, d: MemoryRequirements(),
        materialize=lambda s, d: s.config,
    )
    req = plan.request(
        name="allreduce.m1",
        prepare_call=lambda s: PreparedCall(run=lambda: None),
        benchmark_call=lambda s: PreparedCall(
            run=lambda: None, produce=lambda: None, benchmark_repetitions=100
        ),
        collective=CollectiveRequirement("allreduce.m1", (0,)),
    )
    device = DetectedDevice(
        ordinal=0,
        identity=DeviceIdentity("nvidia", (12, 0), 170, "RTX 5090"),
        l2_cache_size=96 * 1024**2,
    )
    with PreparationSession(device=device, autotune=True, cache_policy="cold") as sess:
        assert sess.cache_policy == "cold"
        job = PreparationJob(sess, (req,), autotune=True)
        job._timing = SimpleNamespace(span=scope, record=lambda *_a, **_kw: None)
        obligation = _Obligation(
            request=req,
            configuration=SimpleNamespace(default=0, encoded_query={"m": 1}),
            requests=(req,),
            candidates=[({"algo": 0}, 0), ({"algo": 1}, 1)],
        )

        def fake_prepare_trial(
            j, ob, index, assignment, config, live, *, ledger=None, capture=True
        ):
            call = PreparedCall(
                run=lambda: None, produce=lambda: None, benchmark_repetitions=100
            )
            trial = _Trial(
                index,
                assignment,
                config,
                call,
                SimpleNamespace(finish=lambda: None, close=lambda: None),
                (),
                config,
            )
            live.append(trial)
            if False:
                yield
            return trial

        def fake_exchange(requirement, key, **payload):
            if False:
                yield
            return (payload,)

        monkeypatch.setattr(_collective, "_prepare_trial", fake_prepare_trial)
        monkeypatch.setattr(_collective, "exchange", fake_exchange)

        gen = _collective.race(job, obligation)
        result = None
        while True:
            try:
                next(gen)
            except StopIteration as finished:
                result = finished.value
                break
        assert result is not None
        assert len(seen_prepare_args) == 2
        assert all(call_kw["cache_policy"] == "warm" for call_kw in seen_prepare_args)
        assert all(call_kw["repetitions"] == 100 for call_kw in seen_prepare_args)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_borrowed_read_evict_excludes_target_obligation_weights_and_respects_subview_bounds(
    monkeypatch,
):
    from b12x.preparation import PreparationSession, detect_device
    from b12x.preparation.session import PreparationJob, _Trial

    detected = detect_device(0)
    l2 = int(detected.l2_cache_size)
    flush_bytes = ((max(2 * l2, 64 << 20) + 3) // 4) * 4

    # target_weight is the LARGEST registered tensor; backup_weight is smaller but still >= 2*L2.
    target_weight = torch.ones(
        (flush_bytes // 4 + 4096,), dtype=torch.int32, device="cuda:0"
    )
    backup_weight = torch.ones(
        (flush_bytes // 4 + 1024,), dtype=torch.int32, device="cuda:0"
    )
    out = torch.empty((), dtype=torch.int32, device="cuda:0")

    # 1. Sub-view bounds & alignment check on _borrowed_read_evict_fn.
    arena = torch.ones((flush_bytes // 4 + 8192,), dtype=torch.int32, device="cuda:0")
    sub_view = arena[1024 : 1024 + flush_bytes // 4]
    flush_sub = _measurement._borrowed_read_evict_fn(
        torch.device("cuda", 0), flush_bytes, (sub_view,), l2_bytes=l2
    )
    assert flush_sub is not None
    assert flush_sub.eviction_bytes == flush_bytes
    assert flush_sub.view_count == 1
    with torch.inference_mode():
        flush_sub()
    torch.cuda.synchronize()

    # Non-4-byte aligned sub-view (uint8 offset 1) must be skipped safely.
    raw_u8 = torch.ones((flush_bytes + 64,), dtype=torch.uint8, device="cuda:0")
    unaligned_sub = raw_u8[1 : 1 + flush_bytes]
    assert (
        _measurement._borrowed_read_evict_fn(
            torch.device("cuda", 0), flush_bytes, (unaligned_sub,), l2_bytes=l2
        )
        is None
    )

    # 2. PreparationJob._measure must exclude target_weight's storage pointer per obligation.
    target_ptr = int(target_weight.untyped_storage().data_ptr())
    backup_ptr = int(backup_weight.untyped_storage().data_ptr())
    with PreparationSession(
        device=detected, autotune=True, cache_policy="cold", samples=1, rounds=1
    ) as sess:
        sess.register_eviction_source((target_weight, backup_weight))
        job = PreparationJob(sess, (), autotune=True)

        # Race A touches backup_weight -> evictor picks largest disjoint (target_weight).
        trial_a = _Trial(
            0,
            {},
            0,
            PreparedCall(
                run=lambda: torch.sum(backup_weight[:1024], dim=0, out=out),
                produce=lambda: None,
                output=out,
            ),
            SimpleNamespace(finish=lambda: None, close=lambda: None),
            (),
            None,
        )
        # Race B touches target_weight -> MUST NOT reuse target_weight evictor; must pick backup_weight!
        trial_b = _Trial(
            0,
            {},
            0,
            PreparedCall(
                run=lambda: torch.sum(target_weight[:1024], dim=0, out=out),
                produce=lambda: None,
                output=out,
            ),
            SimpleNamespace(finish=lambda: None, close=lambda: None),
            (),
            None,
        )

        seen_evictions = []
        orig_prepare = _measurement.prepare_race_steps

        def spy_prepare(*args, **kwargs):
            seen_evictions.append(kwargs.get("eviction"))
            return orig_prepare(*args, **kwargs)

        monkeypatch.setattr(_measurement, "prepare_race_steps", spy_prepare)
        try:
            for trial in (trial_a, trial_b):
                gen = job._measure([trial], champion=False, eliminate=False)
                while True:
                    try:
                        next(gen)
                    except StopIteration:
                        break
        finally:
            job._release_race_resources()

        assert len(seen_evictions) == 2
        evict_a, evict_b = seen_evictions
        assert evict_a is not None and evict_a.borrowed is True
        assert target_ptr in evict_a.source_storage_ptrs
        assert backup_ptr not in evict_a.source_storage_ptrs

        assert evict_b is not None and evict_b.borrowed is True
        assert target_ptr not in evict_b.source_storage_ptrs
        assert backup_ptr in evict_b.source_storage_ptrs

        # 3. When ONLY target_weight is registered, falls back to allocated buffer instead of self-warming.
        sess.clear_eviction_sources()
        sess.register_eviction_source((target_weight,))
        seen_evictions.clear()
        try:
            gen = job._measure([trial_b], champion=False, eliminate=False)
            while True:
                try:
                    next(gen)
                except StopIteration:
                    break
        finally:
            job._release_race_resources()
        assert len(seen_evictions) == 1
        assert seen_evictions[0] is not None
        assert seen_evictions[0].borrowed is False
        assert seen_evictions[0].eviction_kind == "allocated_read"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_collective_race_repetitions_gt_1_under_cold_session_cuda(monkeypatch):
    """Real CUDA _collective.race -> job._measure -> prepare_race_steps with repetitions > 1."""
    from contextlib import nullcontext

    from b12x.preparation import (
        CollectiveRequirement,
        Knob,
        MemoryRequirements,
        PreparationSession,
        TuningContract,
        _collective,
        custom_plan,
        detect_device,
    )
    from b12x.preparation.session import PreparationJob, _Obligation, _Trial

    detected = detect_device(0)
    contract = TuningContract(
        component_id="test.collective.cuda_warm_reps",
        query_schema_version=1,
        config_schema_version=1,
        query_fields=frozenset({"m"}),
        config_fields=frozenset({"algo"}),
        encode_query=lambda q: {"m": q},
        encode_config=lambda c: {"algo": c},
        decode_config=lambda d: d["algo"],
        validate_query=lambda q, d: None,
        validate_config=lambda q, c, d: None,
        default_config=lambda q, d: 0,
        knobs=(Knob(name="algo", values=(0, 1)),),
    )
    plan = custom_plan(
        contract=contract,
        query=1,
        compile_jobs=lambda c, d: (),
        memory_requirements=lambda c, d: MemoryRequirements(),
        materialize=lambda s, d: s.config,
    )
    buf = torch.ones((1024,), dtype=torch.float32, device="cuda:0")
    out = torch.empty((), dtype=torch.float32, device="cuda:0")
    req = plan.request(
        name="allreduce.cuda.m1",
        prepare_call=lambda s: PreparedCall(run=lambda: torch.sum(buf, dim=0, out=out)),
        benchmark_call=lambda s: PreparedCall(
            run=lambda: torch.sum(buf, dim=0, out=out),
            produce=lambda: None,
            benchmark_repetitions=8,
        ),
        collective=CollectiveRequirement("allreduce.cuda.m1", (0,)),
    )
    with PreparationSession(
        device=detected, autotune=True, cache_policy="cold", samples=1, rounds=3
    ) as sess:
        job = PreparationJob(sess, (req,), autotune=True)
        job._timing = SimpleNamespace(
            span=lambda _n: nullcontext(), record=lambda *_a, **_kw: None
        )
        obligation = _Obligation(
            request=req,
            configuration=SimpleNamespace(default=0, encoded_query={"m": 1}),
            requests=(req,),
            candidates=[({"algo": 0}, 0), ({"algo": 1}, 1)],
        )

        def real_capture_trial(
            j, ob, index, assignment, config, live, *, ledger=None, capture=True
        ):
            raw_call = PreparedCall(
                run=lambda c=config: (
                    torch.sum(buf, dim=0, out=out)
                    if c == 0
                    else (
                        torch.sum(buf, dim=0, out=out),
                        torch.sum(buf, dim=0, out=out),
                    )
                ),
                produce=lambda: None,
                benchmark_repetitions=8,
            )
            captured = _measurement.capture_benchmark_call(
                raw_call, repetitions=8, cache_policy="warm"
            )
            trial = _Trial(
                index,
                assignment,
                config,
                captured,
                SimpleNamespace(finish=captured.close, close=captured.close),
                (),
                config,
            )
            live.append(trial)
            if False:
                yield
            return trial

        def local_exchange(requirement, key, **payload):
            if False:
                yield
            return (payload,)

        monkeypatch.setattr(_collective, "_prepare_trial", real_capture_trial)
        monkeypatch.setattr(_collective, "exchange", local_exchange)

        gen = _collective.race(job, obligation)
        selection = None
        while True:
            try:
                next(gen)
            except StopIteration as finished:
                selection = finished.value
                break
        assert selection is not None
        assert selection.config in (0, 1)


def test_collect_race_storage_ptrs_bfs_survives_deep_owners_and_skips_session():
    """Blocker 1 regression (P1a-P1c): deep owners/state metadata cannot starve call.run pointers."""
    from types import SimpleNamespace

    from b12x.preparation import (
        DetectedDevice,
        DeviceIdentity,
        Knob,
        MemoryRequirements,
        PreparationSession,
        TuningContract,
        custom_plan,
    )
    from b12x.preparation.session import _Trial, _collect_race_storage_ptrs

    device = DetectedDevice(
        ordinal=0,
        identity=DeviceIdentity("nvidia", (12, 0), 170, "rtx5090"),
        l2_cache_size=96 << 20,
    )
    contract = TuningContract(
        component_id="test.bfs.race_ptrs",
        query_schema_version=1,
        config_schema_version=1,
        query_fields=frozenset({"m"}),
        config_fields=frozenset({"k"}),
        encode_query=lambda q: {"m": q},
        encode_config=lambda c: {"k": c},
        decode_config=lambda d: d["k"],
        validate_query=lambda q, d: None,
        validate_config=lambda q, c, d: None,
        default_config=lambda q, d: 1,
        knobs=(Knob(name="k", values=(1,)),),
    )
    plans = tuple(
        custom_plan(
            contract=contract,
            query=i,
            compile_jobs=lambda c, d: (),
            memory_requirements=lambda c, d: MemoryRequirements(),
            materialize=lambda s, d: s.config,
        )
        for i in range(18)
    )
    target_w = _FakeCudaTensor(torch.empty(2 * 1024**2 // 4, dtype=torch.int32))
    donor_w = _FakeCudaTensor(torch.empty(2 * 1024**2 // 4, dtype=torch.int32))
    target_ptr = int(target_w.untyped_storage().data_ptr())
    donor_ptr = int(donor_w.untyped_storage().data_ptr())

    with PreparationSession(device=device, autotune=False) as sess:
        sess.register_eviction_source((donor_w,))
        trials = []
        for idx in range(12):
            heavy_meta = [SimpleNamespace(a=j, b=contract, c=sess) for j in range(60)]
            call = PreparedCall(
                run=lambda w=target_w: w,
                produce=lambda: None,
                owners=(*plans, *heavy_meta),
            )
            trials.append(
                _Trial(
                    idx,
                    {"k": 1},
                    1,
                    call,
                    SimpleNamespace(finish=lambda: None, close=lambda: None),
                    (),
                    {"meta": heavy_meta, "session": sess},
                )
            )
        found = _collect_race_storage_ptrs(trials)
        assert target_ptr in found
        # PreparationSession must never be crawled into _eviction_sources.
        assert donor_ptr not in found

        # Kill M1b (popleft -> pop DFS): a 600-node deep decoy chain on one trial's
        # call.run must not starve a shallow weight on the peer trial in either order.
        deep_decoy = SimpleNamespace(child=None)
        cur = deep_decoy
        for _ in range(600):
            nxt = SimpleNamespace(child=None)
            cur.child = nxt
            cur = nxt
        decoy_call = PreparedCall(run=lambda d=deep_decoy: d, produce=lambda: None)
        shallow_call = PreparedCall(run=lambda w=target_w: w, produce=lambda: None)
        assert target_ptr in _collect_race_storage_ptrs((decoy_call, shallow_call))
        assert target_ptr in _collect_race_storage_ptrs((shallow_call, decoy_call))


def test_measure_passes_nonempty_exclude_storages_to_borrowed_evictor_cpu(monkeypatch):
    """CPU kill for M2: PreparationJob._measure must exclude race target weights."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    from b12x.preparation import (
        DetectedDevice,
        DeviceIdentity,
        PreparationSession,
        _measurement,
    )
    from b12x.preparation.session import PreparationJob, _Trial

    device = DetectedDevice(
        ordinal=0,
        identity=DeviceIdentity("nvidia", (12, 0), 170, "rtx5090"),
        l2_cache_size=96 << 20,
    )
    target_w = _FakeCudaTensor(torch.empty(2 * 1024**2 // 4, dtype=torch.int32))
    donor_w = _FakeCudaTensor(torch.empty(2 * 1024**2 // 4, dtype=torch.int32))
    target_ptr = int(target_w.untyped_storage().data_ptr())
    donor_ptr = int(donor_w.untyped_storage().data_ptr())

    seen_excludes = []

    def fake_borrowed(
        dev, flush_bytes, sources, *, exclude_storages=frozenset(), l2_bytes=None
    ):
        seen_excludes.append(frozenset(exclude_storages))
        fn = lambda: None
        fn.borrowed = True
        fn.eviction_kind = "borrowed_read"
        fn.source_storage_ptrs = frozenset({donor_ptr}) - frozenset(exclude_storages)
        return fn

    def fake_prepare_race_steps(calls, **kwargs):
        seen_excludes.append(
            ("prepare_race_steps", frozenset(kwargs.get("exclude_storages", ())))
        )
        yield
        return SimpleNamespace(
            timers=(),
            sample_count=2,
            completed_rounds=1,
            planned_rounds=1,
            latest_round_us=(10.0,),
            active_count=1,
            close=lambda: None,
        )

    def fake_measure_race_steps(race, **kwargs):
        yield
        return _measurement.RaceMeasurements((10.0,), 0, 0)

    from b12x._lib import program_cache

    monkeypatch.setattr(program_cache, "stack_limit_bytes", lambda: 0)
    monkeypatch.setattr(_measurement, "_borrowed_read_evict_fn", fake_borrowed)
    monkeypatch.setattr(_measurement, "prepare_race_steps", fake_prepare_race_steps)
    monkeypatch.setattr(_measurement, "measure_race_steps", fake_measure_race_steps)

    with PreparationSession(device=device, autotune=True, cache_policy="cold") as sess:
        monkeypatch.setattr(sess, "_gpu_scope", nullcontext)
        sess.register_eviction_source((target_w, donor_w))
        job = PreparationJob(sess, (), autotune=True)
        job._timing = SimpleNamespace(
            span=lambda _n: nullcontext(), record=lambda *_a, **_kw: None
        )
        trial = _Trial(
            0,
            {"k": 1},
            1,
            PreparedCall(run=lambda: target_w, produce=lambda: None),
            SimpleNamespace(finish=lambda: None, close=lambda: None),
            (),
            None,
        )
        gen = job._measure([trial], champion=False, eliminate=False)
        while True:
            try:
                next(gen)
            except StopIteration:
                break
        assert len(seen_excludes) == 2
        assert target_ptr in seen_excludes[0]
        assert target_ptr in seen_excludes[1][1]


def test_trial_harvests_disjoint_sibling_eviction_excludes_self_and_falls_back_to_allocated(
    monkeypatch,
):
    """Verify zero-bind sibling harvesting, M4 self-weight exclusion, and PROBE_A allocated fallback."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    from b12x._lib import program_cache
    from b12x.preparation import (
        DetectedDevice,
        DeviceIdentity,
        Knob,
        MemoryRequirements,
        PreparationSession,
        TuningContract,
        _measurement,
        custom_plan,
    )
    from b12x.preparation.session import PreparationJob, _Obligation

    monkeypatch.setattr(program_cache, "stack_limit_bytes", lambda: 0)

    device = DetectedDevice(
        ordinal=0,
        identity=DeviceIdentity("nvidia", (12, 0), 170, "test"),
        l2_cache_size=32 << 20,  # 64 MiB flush floor
    )

    def make_ob(weight_tensors, *, n_candidates=4):
        contract = TuningContract(
            component_id="test.sibling.harvest",
            query_schema_version=1,
            config_schema_version=1,
            query_fields=frozenset({"m"}),
            config_fields=frozenset({"k"}),
            encode_query=lambda q: {"m": q},
            encode_config=lambda c: {"k": c},
            decode_config=lambda d: d["k"],
            validate_query=lambda q, d: None,
            validate_config=lambda q, c, d: None,
            default_config=lambda q, d: 0,
            knobs=(Knob(name="k", values=tuple(range(n_candidates))),),
        )
        bound = []
        reqs = []
        for idx, w in enumerate(weight_tensors):
            p = custom_plan(
                contract=contract,
                query=idx,
                compile_jobs=lambda c, d: (),
                memory_requirements=lambda c, d: MemoryRequirements(),
                materialize=lambda s, d: s.config,
            )

            def make_bc(i=idx, weight=w):
                def bc(_state):
                    bound.append(i)
                    return PreparedCall(
                        run=lambda: (weight, None)[1], produce=lambda: None
                    )

                return bc

            bc = make_bc()
            reqs.append(p.request(name=f"l{idx}", prepare_call=bc, benchmark_call=bc))
        ob = _Obligation(
            request=reqs[0],
            configuration=SimpleNamespace(default=0, encoded_query={"m": 0}),
            requests=tuple(reqs),
            candidates=[({"k": i}, i) for i in range(n_candidates)],
        )
        for i in range(n_candidates):
            ob.programs[contract.config_payload(i)] = frozenset()
        return ob, bound

    def run_trial(job, ob):
        gen = job._trial(ob, 0, {"k": 0}, 0)
        while True:
            try:
                next(gen)
            except StopIteration as finished:
                return finished.value

    # 1. Two disjoint 36 MiB siblings span 72 MiB >= 64 MiB without binding siblings.
    big_weights = [
        _FakeCudaTensor(torch.empty(36 * 1024**2 // 4, dtype=torch.int32))
        for _ in range(3)
    ]
    with PreparationSession(device=device, autotune=True, cache_policy="cold") as sess:
        monkeypatch.setattr(sess, "_gpu_scope", nullcontext)
        monkeypatch.setattr(sess, "_synchronize", lambda: None)
        ob, bound = make_ob(big_weights)
        job = PreparationJob(sess, ob.requests, autotune=True)
        job._timing = SimpleNamespace(
            span=lambda _n: nullcontext(), record=lambda *_a, **_kw: None
        )
        trial = run_trial(job, ob)
        assert bound == [0]
        assert trial.call.rotating_calls == ()
        assert len(job._obligation_eviction_sources) == 2
        trial.close()

    # 2. Kill M4: sibling 1 shares layer 0's weight storage -> must be excluded so
    # remaining disjoint bytes (36 MiB < 64 MiB) do NOT populate _obligation_eviction_sources.
    aliased_weights = [big_weights[0], big_weights[0], big_weights[2]]
    layer0_ptr = int(big_weights[0].untyped_storage().data_ptr())
    with PreparationSession(device=device, autotune=True, cache_policy="cold") as sess:
        monkeypatch.setattr(sess, "_gpu_scope", nullcontext)
        monkeypatch.setattr(sess, "_synchronize", lambda: None)
        ob, bound = make_ob(aliased_weights)
        job = PreparationJob(sess, ob.requests, autotune=True)
        job._timing = SimpleNamespace(
            span=lambda _n: nullcontext(), record=lambda *_a, **_kw: None
        )
        trial = run_trial(job, ob)
        assert bound == [0]
        assert job._obligation_eviction_sources == ()
        assert all(
            int(t.untyped_storage().data_ptr()) != layer0_ptr
            for t in job._obligation_eviction_sources
        )

        # 3. PROBE_A: end-to-end _trial() -> _measure() with insufficient siblings falls
        # back to _l2_flush_fn(device, enabled=True) and never silently skips cold L2.
        alloc_calls = []
        seen_prepare = []

        def fake_l2_flush(dev, *, enabled, **_kw):
            alloc_calls.append((dev, enabled))
            fn = lambda: None
            fn.borrowed = False
            fn.eviction_kind = "allocated_read"
            return fn

        def fake_prepare_race_steps(calls, **kwargs):
            seen_prepare.append(kwargs)
            race = _measurement.PreparedRace(
                timers=(), eviction=kwargs.get("eviction"), sample_count=2
            )
            if False:
                yield
            return race

        def fake_measure_race_steps(*_args, **_kwargs):
            if False:
                yield
            return _measurement.RaceMeasurements((10.0,), 0, 0)

        monkeypatch.setattr(_measurement, "_l2_flush_fn", fake_l2_flush)
        monkeypatch.setattr(_measurement, "prepare_race_steps", fake_prepare_race_steps)
        monkeypatch.setattr(_measurement, "measure_race_steps", fake_measure_race_steps)
        gen = job._measure([trial], champion=False)
        while True:
            try:
                next(gen)
            except StopIteration:
                break
        assert len(alloc_calls) == 1
        assert alloc_calls[0][1] is True
        assert seen_prepare[0]["cache_policy"] == "cold"
        assert (
            getattr(seen_prepare[0]["eviction"], "eviction_kind", None)
            == "allocated_read"
        )
        trial.close()


def test_measure_reuses_single_allocated_flush_buffer_across_mixed_obligations(
    monkeypatch,
):
    """SF-1 (PROBE_B): mixed empty and insufficient-borrowed races share one allocated flusher."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    from b12x.preparation import (
        DetectedDevice,
        DeviceIdentity,
        PreparationSession,
        _measurement,
    )
    from b12x._lib import program_cache
    from b12x.preparation.session import PreparationJob, _Trial

    monkeypatch.setattr(program_cache, "stack_limit_bytes", lambda: 0)

    device = DetectedDevice(
        ordinal=0,
        identity=DeviceIdentity("nvidia", (12, 0), 170, "rtx5090"),
        l2_cache_size=96 << 20,
    )
    target_w = _FakeCudaTensor(torch.empty(2 * 1024**2 // 4, dtype=torch.int32))
    small_donor = _FakeCudaTensor(torch.empty(1 * 1024**2 // 4, dtype=torch.int32))
    trial = _Trial(
        0,
        {"k": 0},
        0,
        PreparedCall(run=lambda w=target_w: w, produce=lambda: None),
        SimpleNamespace(finish=lambda: None, close=lambda: None),
        (),
        None,
    )

    for order in ("empty_first", "insufficient_first"):
        alloc_calls = []
        seen_evictions = []

        def fake_l2_flush(dev, *, enabled, **_kw):
            fn = lambda: None
            fn.borrowed = False
            fn.eviction_kind = "allocated_read"
            fn.alloc_id = len(alloc_calls)
            alloc_calls.append(fn)
            return fn

        def fake_borrowed(*_args, **_kwargs):
            return None

        def fake_prepare_race_steps(calls, **kwargs):
            seen_evictions.append(kwargs.get("eviction"))
            race = _measurement.PreparedRace(
                timers=(), eviction=kwargs.get("eviction"), sample_count=2
            )
            if False:
                yield
            return race

        def fake_measure_race_steps(*_args, **_kwargs):
            if False:
                yield
            return _measurement.RaceMeasurements((10.0,), 0, 0)

        monkeypatch.setattr(_measurement, "_l2_flush_fn", fake_l2_flush)
        monkeypatch.setattr(_measurement, "_borrowed_read_evict_fn", fake_borrowed)
        monkeypatch.setattr(_measurement, "prepare_race_steps", fake_prepare_race_steps)
        monkeypatch.setattr(_measurement, "measure_race_steps", fake_measure_race_steps)

        with PreparationSession(
            device=device, autotune=False, cache_policy="cold"
        ) as sess:
            monkeypatch.setattr(sess, "_gpu_scope", nullcontext)
            job = PreparationJob(sess, (), autotune=False)
            job._timing = SimpleNamespace(span=lambda _n: nullcontext())

            def run_measure():
                gen = job._measure([trial], champion=False)
                while True:
                    try:
                        next(gen)
                    except StopIteration:
                        break

            if order == "empty_first":
                job._obligation_eviction_sources = ()
                run_measure()
                job._obligation_eviction_sources = (small_donor,)
                run_measure()
            else:
                job._obligation_eviction_sources = (small_donor,)
                run_measure()
                # Emulate _race() finally clearing borrowed cache after obligation ends.
                job._race_eviction = None
                job._obligation_eviction_sources = ()
                run_measure()

            assert len(alloc_calls) == 1, f"dual allocation in {order}"
            assert seen_evictions[0] is seen_evictions[1] is alloc_calls[0]
            assert job._allocated_race_eviction is alloc_calls[0]
            assert job._race_eviction is None


def test_borrowed_read_evict_picks_largest_view_per_storage_regardless_of_order(
    monkeypatch,
):
    """SF-2 (PROBE_C): (small_view, large_view) over the same storage selects the large view."""
    from b12x.preparation.session import _disjoint_eviction_bytes

    class _IndexedFakeCudaTensor(_FakeCudaTensor):
        @property
        def device(self):
            return torch.device("cuda", 0)

    backing = torch.zeros(68 * 1024**2 // 4, dtype=torch.int32)
    small_view = _IndexedFakeCudaTensor(backing[:1024])  # 4 KiB
    large_view = _IndexedFakeCudaTensor(backing)  # 68 MiB
    assert (
        small_view.untyped_storage().data_ptr()
        == large_view.untyped_storage().data_ptr()
    )

    flush_bytes = 64 * 1024**2
    sources = (small_view, large_view)
    assert (
        _disjoint_eviction_bytes(
            sources, device_ordinal=0, exclude_storages=frozenset()
        )
        == 68 * 1024**2
    )

    real_empty = torch.empty

    def fake_empty(*size, **kwargs):
        kwargs.pop("device", None)
        return real_empty(*size, **kwargs)

    monkeypatch.setattr(torch, "empty", fake_empty)
    flusher = _measurement._borrowed_read_evict_fn(
        "cuda:0",
        flush_bytes,
        sources,
        exclude_storages=frozenset(),
        l2_bytes=32 * 1024**2,
    )
    assert flusher is not None
    assert flusher.borrowed is True
    assert flusher.eviction_bytes == flush_bytes
    assert flusher.view_count == 1


def test_collect_race_storage_ptrs_finds_weights_in_32_captured_graph_trials():
    """SF-3 (PROBE_D2): 32 captured-graph trials with 15-item trial.state still exclude owner/producer weights."""
    from types import SimpleNamespace

    from b12x.preparation.session import _Trial, _collect_race_storage_ptrs

    weights = [_FakeCudaTensor(torch.empty(16, dtype=torch.int32)) for _ in range(32)]
    produce_w = _FakeCudaTensor(torch.empty(16, dtype=torch.int32))
    bench_prod_w = _FakeCudaTensor(torch.empty(16, dtype=torch.int32))
    trials = []
    for idx, w in enumerate(weights):
        orig_call = PreparedCall(run=lambda tensor=w: tensor, produce=lambda: None)
        captured_call = PreparedCall(
            run=lambda: None,
            produce=(lambda t=produce_w: t) if idx == 0 else (lambda: None),
            benchmark_producers=((lambda t=bench_prod_w: t),) if idx == 1 else (),
            owners=(
                orig_call,
                SimpleNamespace(kind="graph"),
                SimpleNamespace(kind="stream"),
            ),
        )
        heavy_state = [SimpleNamespace(meta=j) for j in range(15)]
        trials.append(
            _Trial(
                idx,
                {"k": idx},
                idx,
                captured_call,
                SimpleNamespace(finish=lambda: None, close=lambda: None),
                (),
                heavy_state,
            )
        )
    found = _collect_race_storage_ptrs(trials)
    for w in weights:
        assert int(w.untyped_storage().data_ptr()) in found
    assert int(produce_w.untyped_storage().data_ptr()) in found
    assert int(bench_prod_w.untyped_storage().data_ptr()) in found


def test_collective_prepare_trial_captures_warm_repetitions_under_cold_session(
    monkeypatch,
):
    """SF-4 (M6 kill on CPU): real _collective._prepare_trial captures warm repetitions under cold session."""
    from contextlib import contextmanager
    from types import SimpleNamespace

    from b12x._lib import program_cache
    from b12x.preparation import (
        CollectiveRequirement,
        DetectedDevice,
        DeviceIdentity,
        Knob,
        MemoryRequirements,
        PreparationSession,
        TuningContract,
        _collective,
        custom_plan,
    )
    from b12x.preparation.session import PreparationJob, _Obligation

    stream = SimpleNamespace(
        wait_stream=lambda _other: None,
        synchronize=lambda: None,
        cuda_stream=0,
    )
    graph = SimpleNamespace(reset=lambda: None, replay=lambda: None)

    @contextmanager
    def scope(*_args, **_kwargs):
        yield

    monkeypatch.setattr(program_cache, "stack_limit_bytes", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", scope)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: graph)
    monkeypatch.setattr(torch.cuda, "Stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a: stream)
    monkeypatch.setattr(torch.cuda, "stream", scope)
    monkeypatch.setattr(torch.cuda, "graph", scope)
    monkeypatch.setattr(_measurement, "no_compilation", scope)
    monkeypatch.setattr(_collective, "no_compilation", scope)

    def fake_exchange(requirement, key, **payload):
        if False:
            yield
        return (payload,)

    monkeypatch.setattr(_collective, "exchange", fake_exchange)

    contract = TuningContract(
        component_id="test.collective.prepare_trial_warm",
        query_schema_version=1,
        config_schema_version=1,
        query_fields=frozenset({"m"}),
        config_fields=frozenset({"algo"}),
        encode_query=lambda q: {"m": q},
        encode_config=lambda c: {"algo": c},
        decode_config=lambda d: d["algo"],
        validate_query=lambda q, d: None,
        validate_config=lambda q, c, d: None,
        default_config=lambda q, d: 0,
        knobs=(Knob(name="algo", values=(0,)),),
    )
    plan = custom_plan(
        contract=contract,
        query=1,
        compile_jobs=lambda c, d: (),
        memory_requirements=lambda c, d: MemoryRequirements(),
        materialize=lambda s, d: s.config,
    )
    req = plan.request(
        name="allreduce.m1",
        prepare_call=lambda s: PreparedCall(run=lambda: None),
        benchmark_call=lambda s: PreparedCall(
            run=lambda: None, produce=lambda: None, benchmark_repetitions=16
        ),
        collective=CollectiveRequirement("allreduce.m1", (0,)),
    )
    device = DetectedDevice(
        ordinal=0,
        identity=DeviceIdentity("nvidia", (12, 0), 170, "RTX 5090"),
        l2_cache_size=96 * 1024**2,
    )
    with PreparationSession(device=device, autotune=True, cache_policy="cold") as sess:
        monkeypatch.setattr(sess, "_gpu_scope", scope)
        monkeypatch.setattr(sess, "_synchronize", lambda: None)
        job = PreparationJob(sess, (req,), autotune=True)
        job._timing = SimpleNamespace(span=scope, record=lambda *_a, **_kw: None)
        obligation = _Obligation(
            request=req,
            configuration=SimpleNamespace(
                default=0,
                encoded_query={"m": 1},
                space=SimpleNamespace(
                    compile_assignment=lambda a: tuple(sorted(a.items()))
                ),
            ),
            requests=(req,),
            candidates=[({"algo": 0}, 0)],
        )
        obligation.programs[contract.config_payload(0)] = frozenset()
        live = []
        gen = _collective._prepare_trial(
            job, obligation, 0, {"algo": 0}, 0, live, capture=True
        )
        trial = None
        while True:
            try:
                next(gen)
            except StopIteration as finished:
                trial = finished.value
                break
        assert trial is not None
        assert trial.call.benchmark_repetitions == 16
        assert trial.call.cold_repetitions == 1
        trial.close()


def test_prepared_race_close_clears_eviction_reference():
    """Nit 3: PreparedRace.close() releases self.eviction."""
    evict = lambda: None
    race = _measurement.PreparedRace(timers=(), eviction=evict, sample_count=2)
    assert race.eviction is evict
    race.close()
    assert race.eviction is None
