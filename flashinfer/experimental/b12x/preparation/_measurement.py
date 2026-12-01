"""Representative activation-producing races owned by preparation."""

from __future__ import annotations

import ctypes
import gc
import math
import os
import statistics
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace

from b12x._lib.compile_plan import (
    ProgramKey,
    forbid_lowering,
    observe_programs,
    record_program,
)
from .device import _read_l2_cache_bytes
from .types import _prime, _close_all, call_scope

# Surviving candidates complete three scored rounds within the leader margin.
SURVIVOR_ROUNDS = 3
ELIMINATION_MARGIN = 1.10
DEFAULT_SAMPLES = 2
ROUND_BUDGET_US = 256.0
# Clean read-evict and rotating-layer Cold-L2 constants (derived strictly from L2 size).
MIN_L2_EVICT_MULTIPLIER = 2
ROTATING_MIN_CALLS = 8
TIER2_SHORT_KERNEL_US = 32.0
TIER2_MIN_SAMPLES = 4
TIER2_MAX_SAMPLES = 6
MAX_COLD_SPLIT_REPETITIONS = 4
# Two-sided 99% Student-t critical values, rounded upward, at five planned looks.
COLLECTIVE_MAX_ROUNDS = 15
_COLLECTIVE_T_CRITICAL = {3: 9.925, 6: 4.033, 9: 3.356, 12: 3.106, 15: 2.977}


def _collective_pair_separated(values):
    count = len(values[0])
    critical = _COLLECTIVE_T_CRITICAL.get(count)
    if critical is None:
        return False
    differences = [right - left for left, right in zip(*values, strict=True)]
    mean = statistics.fmean(differences)
    radius = critical * math.sqrt(statistics.variance(differences) / count)
    median_difference = statistics.median(values[1]) - statistics.median(values[0])
    return abs(mean) > radius and mean * median_difference > 0


def _device_l2_cache_bytes(device: object) -> int:
    import torch

    properties = torch.cuda.get_device_properties(device)
    return _read_l2_cache_bytes(properties)


def _cold_flush_bytes(l2_bytes: int) -> int:
    return ((max(MIN_L2_EVICT_MULTIPLIER * l2_bytes, 64 << 20) + 3) // 4) * 4


def rotating_repetition_count(call, *, l2_cache_bytes: int) -> tuple[int, bool]:
    """Choose deterministic Tier-1 rotating call count and zero-flush eligibility."""
    rotating = getattr(call, "rotating_calls", ())
    count_available = len(rotating)
    if count_available < 2:
        return 1, False
    if type(l2_cache_bytes) is not int or l2_cache_bytes <= 0:
        raise ValueError("l2_cache_bytes must be a positive integer")
    working_set_bytes = int(getattr(call, "working_set_bytes", 0))
    if working_set_bytes <= 0:
        return min(count_available, ROTATING_MIN_CALLS), False
    min_evict_span = MIN_L2_EVICT_MULTIPLIER * l2_cache_bytes
    zero_flush_needed = max(
        ROTATING_MIN_CALLS,
        1 + math.ceil(min_evict_span / working_set_bytes),
    )
    if count_available >= zero_flush_needed:
        return zero_flush_needed, True
    # Hybrid Tier-1b runs an explicit >= 2x L2 clean read-evict before each pass,
    # so ROTATING_MIN_CALLS disjoint layers already provide full Cold-L2 isolation
    # and sub-quantum timer resolution without paying 40-layer bind/dispatch cost.
    return min(count_available, ROTATING_MIN_CALLS), False


def capture_benchmark_call(call, *, repetitions=1, cache_policy="warm", prime_passes=2):
    """Explicitly capture the timed operation, retaining live sample producers."""
    import torch

    if type(repetitions) is not int or repetitions <= 0:
        raise ValueError("benchmark repetitions must be a positive integer")
    if cache_policy not in ("cold", "warm"):
        raise ValueError("cache_policy must be cold or warm")
    rotating = call.rotating_calls
    if rotating:
        if cache_policy == "cold" and repetitions > len(rotating):
            raise ValueError(
                "cold-L2 capture forbids repetitions exceeding len(rotating_calls)"
            )
        graph_repetitions = repetitions
        cold_repetitions = 1
    elif cache_policy == "cold" and repetitions > 1:
        # Never capture identical back-to-back calls inside one un-evicted graph
        # under cache_policy="cold"; split into per-invocation evicted samples.
        graph_repetitions = 1
        cold_repetitions = repetitions
    else:
        graph_repetitions = repetitions
        cold_repetitions = 1
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    try:
        with torch.cuda.stream(stream):
            if rotating:
                prime_slice = rotating[: min(graph_repetitions, len(rotating))]
                for _ in range(prime_passes):
                    with call_scope():
                        if call.reset is not None:
                            call.reset()
                        if call.produce is not None:
                            call.produce()
                        for fn in prime_slice:
                            fn()
            else:
                for _ in range(2):
                    _prime(call)
        stream.synchronize()
        context = (
            nullcontext() if call.capture_context is None else call.capture_context()
        )
        with context, call_scope(), torch.cuda.graph(graph, stream=stream):
            if rotating:
                for idx in range(graph_repetitions):
                    rotating[idx % len(rotating)]()
            else:
                for _ in range(graph_repetitions):
                    call.invoke()
    except BaseException:
        try:
            graph.reset()
            with call_scope():
                if call.restore is not None:
                    call.restore()
        finally:
            if call.close is not None:
                call.close()
        raise

    def close():
        try:
            graph.reset()
        finally:
            if call.close is not None:
                call.close()

    captured_rotating = (
        rotating[:graph_repetitions] if (rotating and graph_repetitions >= 2) else ()
    )
    return replace(
        call,
        run=graph.replay,
        owners=(call, graph, stream),
        close=close,
        capture_safe=True,
        benchmark_repetitions=graph_repetitions,
        cold_repetitions=cold_repetitions,
        rotating_calls=captured_rotating,
    )


class _ParentCompilations:
    """Scoped actual-compilation counters and program keys, not launch tracing."""

    def __init__(self, *, cache_only):
        self.cache_only = cache_only
        self.cute = self.triton = 0

    def __enter__(self):
        from triton import knobs
        from b12x._lib import compiler

        self.compiler, self.knobs = compiler, knobs
        self.before = int(compiler.compile_cache_info()["compile_misses"])
        self.original_compile = compiler._call_cute_compile
        self.previous_listener = knobs.compilation.listener
        self.observation = observe_programs()
        self.programs = self.observation.__enter__()

        def listener(*args, **kwargs):
            metadata = kwargs.get("metadata", args[1] if len(args) > 1 else {})
            record_program(
                ProgramKey("triton", metadata["hash"], metadata.get("name", ""))
            )
            if not kwargs.get("cache_hit", args[4] if len(args) > 4 else False):
                self.triton += 1
            if self.previous_listener is not None:
                self.previous_listener(*args, **kwargs)

        def reject_compile(*_args, **_kwargs):
            name = getattr(_kwargs.get("compile_spec"), "kernel_id", "unknown")
            raise RuntimeError(
                f"no-compilation phase encountered an unplanned CuTe program: {name} {_kwargs.get('cache_key')}"
            )

        knobs.compilation.listener = listener
        if self.cache_only:
            compiler._call_cute_compile = reject_compile
        return self

    def check(self):
        self.cute = (
            int(self.compiler.compile_cache_info()["compile_misses"]) - self.before
        )
        if self.cache_only and (self.cute or self.triton):
            raise RuntimeError(
                f"no-compilation phase compiled CuTe={self.cute}, Triton={self.triton}"
            )

    def __exit__(self, kind, value, traceback):
        self.cute = (
            int(self.compiler.compile_cache_info()["compile_misses"]) - self.before
        )
        self.knobs.compilation.listener = self.previous_listener
        if self.cache_only:
            self.compiler._call_cute_compile = self.original_compile
        self.observation.__exit__(kind, value, traceback)


@contextmanager
def no_compilation():
    """Permit already-built object loads, but no new CuTe/Triton compilation."""
    with _ParentCompilations(cache_only=True) as observed, forbid_lowering():
        yield observed
        observed.check()


class _StreamGate:
    """Hold queued device work until the host finishes submitting a sample."""

    def __init__(self):
        if os.environ.get("CUDA_LAUNCH_BLOCKING") == "1":
            raise RuntimeError(
                "stream-gated autotuning requires CUDA_LAUNCH_BLOCKING to be disabled"
            )
        from cuda.bindings import driver

        self.driver = driver
        self.pointer = self._check(
            driver.cuMemHostAlloc(4, driver.CU_MEMHOSTALLOC_DEVICEMAP)
        )
        try:
            self.device_pointer = self._check(
                driver.cuMemHostGetDevicePointer(self.pointer, 0)
            )
            self.flag = ctypes.c_uint32.from_address(int(self.pointer))
            self.flag.value = 0
        except BaseException:
            driver.cuMemFreeHost(self.pointer)
            raise
        self.sequence = 0
        self.streams = {}

    def _check(self, result):
        status, *values = result
        if status != self.driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"CUDA autotuning stream gate failed: {status}")
        return values[0] if values else None

    @contextmanager
    def hold(self, stream):
        self.streams[stream.cuda_stream] = stream
        self.sequence = (self.sequence + 1) & 0xFFFFFFFF
        target = self.sequence
        self._check(
            self.driver.cuStreamWaitValue32(
                stream.cuda_stream,
                self.device_pointer,
                target,
                int(self.driver.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ),
            )
        )
        try:
            yield
        finally:
            # A later release must also satisfy an earlier, still queued wait.
            self.flag.value = target

    def close(self):
        if self.pointer is None:
            return
        self.flag.value = self.sequence
        for stream in self.streams.values():
            stream.synchronize()
        self._check(self.driver.cuMemFreeHost(self.pointer))
        self.pointer = None
        self.streams.clear()


@contextmanager
def _collection_paused():
    """Keep automatic garbage collection out of a gated sample.

    A collection can finalize an unreferenced CuTe module, whose
    ``cudaLibraryUnload`` waits for queued device work. Work behind the stream
    gate waits for this thread to release it, so neither would proceed.
    """
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


class _TimedCall:
    def __init__(
        self,
        call,
        eviction,
        samples,
        gate,
        *,
        repetitions=1,
        rotating_slice=(),
        zero_flush=False,
    ):
        import torch

        self.repetitions = repetitions
        self.call, self.eviction = call, eviction
        self.gate = gate
        self.rotating_slice = tuple(rotating_slice)
        self.zero_flush = bool(zero_flush)
        self.producers = call.benchmark_producers or (call.produce,)
        self.events = tuple(
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(samples * len(self.producers))
        )
        for pair in self.events:
            for event in pair:
                event.record()

    def _invoke_body(self):
        if self.rotating_slice:
            for fn in self.rotating_slice:
                fn()
        else:
            self.call.invoke()

    def prepare_sample(self, index):
        from .types import call_scope

        with call_scope():
            if index is not None and self.eviction is not None:
                self.eviction()
            if self.call.reset is not None:
                self.call.reset()
            self.producers[0 if index is None else index % len(self.producers)]()

    def enqueue_sample(self, index, stream):
        from .types import call_scope

        with call_scope():
            if index is None:
                self._invoke_body()
            else:
                start, end = self.events[index]
                start.record(stream)
                self._invoke_body()
                end.record(stream)

    def replay(self, *, align=False):
        import torch

        stream = torch.cuda.current_stream()
        if align:
            self.prepare_sample(None)
            self.enqueue_sample(None, stream)
        for index in range(len(self.events)):
            self.prepare_sample(index)
            with _collection_paused(), self.gate.hold(stream):
                self.enqueue_sample(index, stream)

    def samples(self):
        return tuple(
            start.elapsed_time(end) * 1000.0 / self.repetitions
            for start, end in self.events
        )

    def close(self):
        self.call = self.eviction = self.gate = None
        self.events = ()
        self.producers = ()
        self.rotating_slice = ()


@dataclass
class PreparedRace:
    timers: tuple[_TimedCall, ...]
    eviction: object
    sample_count: int
    completed_rounds: int = 0
    planned_rounds: int = 0
    active_count: int = 0
    latest_round_us: tuple[float, ...] = ()
    gate: object = None
    collective_gate: object = None
    cache_policy: str = "cold"
    _closed: bool = field(default=False, init=False)

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.eviction = None
        closers = [] if self.collective_gate is None else [self.collective_gate.close]
        if self.gate is not None:
            closers.append(self.gate.close)
        closers.extend(timer.close for timer in self.timers)
        _close_all(closers)


@dataclass(frozen=True)
class RaceMeasurements:
    latencies_us: tuple[float, ...]
    overlapped_samples: int
    scoring_start_round: int = 0


def _borrowed_read_evict_fn(
    device: object,
    flush_bytes: int,
    eviction_sources,
    *,
    exclude_storages=frozenset(),
    l2_bytes: int = 0,
):
    import torch

    if not eviction_sources:
        return None
    resolved = torch.device(device)
    target_ordinal = (
        int(torch.cuda.current_device()) if resolved.index is None else resolved.index
    )
    excluded = frozenset(exclude_storages)
    best_by_ptr: dict[int, tuple[int, int, int, object]] = {}
    for tensor in eviction_sources:
        if (
            not isinstance(tensor, torch.Tensor)
            or not tensor.is_cuda
            or tensor.device.index != target_ordinal
            or not tensor.is_contiguous()
        ):
            continue
        elem_size = int(tensor.element_size())
        tensor_nbytes = int(tensor.numel()) * elem_size
        if tensor_nbytes < 4:
            continue
        storage = tensor.untyped_storage()
        storage_ptr = int(storage.data_ptr())
        if storage_ptr == 0 or storage_ptr in excluded or (storage_ptr % 4) != 0:
            continue
        byte_offset = int(tensor.storage_offset()) * elem_size
        if (
            byte_offset < 0
            or (byte_offset % 4) != 0
            or byte_offset + tensor_nbytes > int(storage.nbytes())
        ):
            continue
        prev = best_by_ptr.get(storage_ptr)
        if prev is None or tensor_nbytes > prev[0]:
            best_by_ptr[storage_ptr] = (
                tensor_nbytes,
                storage_ptr,
                byte_offset,
                storage,
            )
    # Prefer the largest contiguous resident tensors to minimize reduction launches.
    candidates = sorted(best_by_ptr.values(), key=lambda item: item[0], reverse=True)
    views = []
    chosen_ptrs = []
    covered = 0
    for tensor_nbytes, storage_ptr, byte_offset, storage in candidates:
        remaining = flush_bytes - covered
        usable = min(tensor_nbytes, ((remaining + 3) // 4) * 4)
        count = usable // 4
        if count <= 0:
            continue
        view = torch.empty(0, dtype=torch.int32, device=resolved).set_(
            storage, byte_offset // 4, (count,)
        )
        views.append(view)
        chosen_ptrs.append(storage_ptr)
        covered += count * 4
        if covered >= flush_bytes:
            break
    if covered < flush_bytes:
        return None
    reduction = torch.empty((), dtype=torch.int32, device=resolved)
    tuple_views = tuple(views)

    def flush() -> None:
        for view in tuple_views:
            torch.sum(view, dim=0, dtype=torch.int32, out=reduction)

    flush.eviction_bytes = covered
    flush.l2_cache_bytes = l2_bytes
    flush.borrowed = True
    flush.eviction_kind = "borrowed_read"
    flush.view_count = len(tuple_views)
    flush.source_storage_ptrs = frozenset(chosen_ptrs)
    return flush


def _l2_flush_fn(
    device: object,
    *,
    enabled: bool,
    eviction_sources=(),
    exclude_storages=frozenset(),
):
    if not enabled:
        return None
    import torch

    l2_bytes = _device_l2_cache_bytes(device)
    flush_bytes = _cold_flush_bytes(l2_bytes)
    borrowed = _borrowed_read_evict_fn(
        device,
        flush_bytes,
        eviction_sources,
        exclude_storages=exclude_storages,
        l2_bytes=l2_bytes,
    )
    if borrowed is not None:
        return borrowed

    def _allocate():
        buf = torch.ones(
            flush_bytes // 4,
            dtype=torch.float32,
            device=device,
        )
        red = torch.empty((), dtype=torch.float32, device=device)
        return buf, red

    try:
        buffer, reduction = _allocate()
    except (RuntimeError, MemoryError) as first_error:
        # Driver mem_get_info can be low while PyTorch's caching allocator holds
        # free blocks; release cached blocks and retry once before failing closed.
        try:
            torch.cuda.empty_cache()
            buffer, reduction = _allocate()
        except (RuntimeError, MemoryError) as error:
            try:
                free_bytes, _ = torch.cuda.mem_get_info(device)
                free_detail = f", driver free={int(free_bytes)} bytes"
            except Exception:
                free_detail = ""
            raise MemoryError(
                f"cold-L2 clean read eviction requires {flush_bytes} bytes "
                f"(>= {MIN_L2_EVICT_MULTIPLIER}x L2={l2_bytes}{free_detail}) "
                f"and no sufficient borrowed read-only eviction source is registered: {error}"
            ) from first_error

    def flush() -> None:
        torch.sum(buffer, dim=0, out=reduction)

    flush.eviction_bytes = flush_bytes
    flush.l2_cache_bytes = l2_bytes
    flush.borrowed = False
    flush.eviction_kind = "allocated_read"
    flush.view_count = 1
    flush.source_storage_ptrs = frozenset()
    return flush


def prepare_race_steps(
    calls,
    *,
    device_ordinal,
    samples=DEFAULT_SAMPLES,
    primed=False,
    eviction=None,
    cache_policy="cold",
    repetitions=1,
    eviction_sources=(),
    exclude_storages=frozenset(),
    l2_cache_bytes=None,
):
    """Prepare event pairs for asynchronous calls on the current CUDA stream."""
    import torch

    if cache_policy not in ("cold", "warm"):
        raise ValueError("cache_policy must be cold or warm")
    if not calls or type(samples) is not int or samples <= 0:
        raise ValueError("a race requires candidates and positive samples")
    if any(call.produce is None for call in calls):
        raise ValueError("candidate races require an activation-producing context")
    if type(repetitions) is not int or repetitions <= 0:
        raise ValueError("benchmark repetitions must be a positive integer")
    all_rotating = all(bool(call.rotating_calls) for call in calls)
    if (
        cache_policy == "cold"
        and not all_rotating
        and (repetitions > 1 or any(call.benchmark_repetitions > 1 for call in calls))
    ):
        raise ValueError(
            "cold-L2 measurement forbids repetitions > 1 without disjoint rotating_calls"
        )
    workload_counts = {len(call.benchmark_producers) or 1 for call in calls}
    if len(workload_counts) != 1:
        raise ValueError(
            "candidate races require the same workload count for every candidate"
        )
    effective_samples = samples
    if cache_policy == "cold" and not all_rotating:
        max_cold_reps = max(call.cold_repetitions for call in calls)
        if max_cold_reps > 1:
            effective_samples = max(
                samples, min(max_cold_reps, MAX_COLD_SPLIT_REPETITIONS)
            )
    sample_count = effective_samples * workload_counts.pop()
    timers = []
    gate = None
    completed = False
    try:
        with torch.cuda.device(device_ordinal), no_compilation():
            device = torch.device("cuda", device_ordinal)
            call_plans = []
            if cache_policy == "cold" and all_rotating:
                resolved_l2 = (
                    _device_l2_cache_bytes(device)
                    if l2_cache_bytes is None
                    else l2_cache_bytes
                )
                for call in calls:
                    rot_count, zero_flush = rotating_repetition_count(
                        call, l2_cache_bytes=resolved_l2
                    )
                    if call.benchmark_repetitions > 1:
                        call_plans.append((call.benchmark_repetitions, (), zero_flush))
                    else:
                        call_plans.append(
                            (rot_count, call.rotating_calls[:rot_count], zero_flush)
                        )
            else:
                for _ in calls:
                    call_plans.append((repetitions, (), False))
            needs_eviction = cache_policy == "cold" and any(
                not zero_flush for _, _, zero_flush in call_plans
            )
            if eviction is None and needs_eviction:
                if eviction_sources:
                    eviction = _l2_flush_fn(
                        device,
                        enabled=True,
                        eviction_sources=eviction_sources,
                        exclude_storages=exclude_storages,
                    )
                else:
                    eviction = _l2_flush_fn(device, enabled=True)
            elif eviction is None and not all_rotating:
                eviction = _l2_flush_fn(device, enabled=False)
            if (
                cache_policy == "cold"
                and all_rotating
                and all(
                    call_reps >= ROTATING_MIN_CALLS for call_reps, _, _ in call_plans
                )
            ):
                effective_samples = 1
                sample_count = effective_samples * (
                    len(calls[0].benchmark_producers) or 1
                )
            try:
                if eviction is not None and needs_eviction:
                    eviction()
                if not primed:
                    for call, (_, rot_slice, _) in zip(calls, call_plans, strict=True):
                        if rot_slice:
                            with call_scope():
                                if call.reset is not None:
                                    call.reset()
                                if call.produce is not None:
                                    call.produce()
                                for fn in rot_slice:
                                    fn()
                        else:
                            _prime(call)
                elif (
                    cache_policy == "cold"
                    and all_rotating
                    and any(zf for _, _, zf in call_plans)
                ):
                    # One untimed K-layer pass evicts L2 cleanly before candidate 0;
                    # each subsequent K-layer pass keeps L2 cold for the next candidate.
                    first_call = calls[0]
                    _, first_rot, _ = call_plans[0]
                    with call_scope():
                        if first_call.reset is not None:
                            first_call.reset()
                        if first_call.produce is not None:
                            first_call.produce()
                        if first_rot:
                            for fn in first_rot:
                                fn()
                        else:
                            first_call.invoke()
            finally:
                torch.cuda.current_stream(device_ordinal).synchronize()
            gate = _StreamGate()
        yield
        for call, (call_reps, rot_slice, zero_flush) in zip(
            calls, call_plans, strict=True
        ):
            with torch.cuda.device(device_ordinal), no_compilation():
                timers.append(
                    _TimedCall(
                        call,
                        None if zero_flush else eviction,
                        effective_samples,
                        gate,
                        repetitions=call_reps,
                        rotating_slice=rot_slice,
                        zero_flush=zero_flush,
                    )
                )
            yield
        completed = True
        return PreparedRace(
            tuple(timers),
            eviction if needs_eviction else None,
            sample_count,
            gate=gate,
            cache_policy=cache_policy,
        )
    finally:
        if not completed:
            PreparedRace(tuple(timers), None, sample_count, gate=gate).close()


def _replay_timers(timers, *, device_ordinal, sample_count=0, compilation_active=None):
    import torch

    overlaps = 0
    with torch.cuda.device(device_ordinal), no_compilation():
        try:
            for timer in timers:
                if compilation_active is not None and compilation_active():
                    overlaps += sample_count
                timer.replay()
        finally:
            torch.cuda.current_stream(device_ordinal).synchronize()
    return overlaps


def measure_race_steps(
    prepared,
    *,
    device_ordinal,
    rounds=7,
    compilation_active=None,
    eliminate=False,
    champion=False,
    sample_observer=None,
    adaptive_repeats=True,
    adaptive_collective_pair=False,
    sample_exchange=None,
    launch_exchange=None,
):
    """Balanced comparison; cancellation discards this generator's result.

    With ``eliminate`` and more than three requested rounds, candidates outside
    the leader margin stop being timed during a three-round screen. A minimum
    score with fewer scored rounds than its peers triggers one fresh confirmation
    of the entire batch without elimination, within the remaining round budget.
    Confirmation replaces screening scores. ``champion`` exempts timer 0 from
    screening elimination. Smaller budgets and races without elimination time
    every timer in every round.
    """
    if type(rounds) is not int or rounds <= 0:
        raise ValueError("race rounds must be positive")
    requested_rounds = rounds
    if adaptive_collective_pair:
        if len(prepared.timers) != 2 or sample_exchange is None:
            raise ValueError(
                "adaptive collective measurement requires a coordinated pair"
            )
        rounds = min(rounds, COLLECTIVE_MAX_ROUNDS)
        eliminate = False
    elif eliminate:
        eliminate = rounds > SURVIVOR_ROUNDS
        rounds = min(rounds, SURVIVOR_ROUNDS)
    prepared.planned_rounds = rounds
    prepared.active_count = len(prepared.timers)
    if launch_exchange is not None:
        prepared.collective_gate = _StreamGate()
    values = [[] for _ in prepared.timers]
    active = list(range(len(prepared.timers)))
    overlaps = 0
    repeats = [1] * len(prepared.timers)
    scoring_start_round = 0
    turn = 0
    while turn < prepared.planned_rounds:
        phase_turn = turn - scoring_start_round
        order = list(active)
        if phase_turn % 2:
            order.reverse()
        offset = (phase_turn // 2) % len(order)
        order = order[offset:] + order[:offset]
        totals = [0.0] * len(prepared.timers)
        repetition = 0
        while repetition < max(repeats[index] for index in order):
            indices = tuple(
                index
                for index in (order if repetition % 2 == 0 else reversed(order))
                if repetition < repeats[index]
            )
            if launch_exchange is None:
                overlaps += _replay_timers(
                    tuple(prepared.timers[index] for index in indices),
                    device_ordinal=device_ordinal,
                    sample_count=prepared.sample_count,
                    compilation_active=compilation_active,
                )
                sample_groups = tuple(
                    prepared.timers[index].samples() for index in indices
                )
                if sample_exchange is not None:
                    sample_groups = yield from sample_exchange(
                        indices, turn, repetition, sample_groups
                    )
                scored_batches = ((indices, sample_groups),)
            else:
                import torch

                scored_batches = []
                with torch.cuda.device(device_ordinal), no_compilation():
                    stream = torch.cuda.current_stream(device_ordinal)
                    for index in indices:
                        candidate_indices = (index,)
                        timer = prepared.timers[index]
                        # Bound the work behind a closed gate. An untimed collective
                        # absorbs rank-release skew before the sample's start event.
                        for sample in range(len(timer.events)):
                            timer.prepare_sample(None)
                            with (
                                _collection_paused(),
                                prepared.collective_gate.hold(stream),
                            ):
                                timer.enqueue_sample(None, stream)
                                timer.prepare_sample(sample)
                                timer.enqueue_sample(sample, stream)
                                yield from launch_exchange(
                                    candidate_indices, turn, repetition, sample
                                )
                            stream.synchronize()
                        sample_groups = (prepared.timers[index].samples(),)
                        if sample_exchange is not None:
                            sample_groups = yield from sample_exchange(
                                candidate_indices, turn, repetition, sample_groups
                            )
                        scored_batches.append((candidate_indices, sample_groups))
            for scored_indices, sample_groups in scored_batches:
                for index, samples in zip(scored_indices, sample_groups, strict=True):
                    if sample_observer is not None:
                        sample_observer(index, turn, repetition, samples)
                    latency = statistics.fmean(samples)
                    if not math.isfinite(latency) or latency <= 0:
                        raise RuntimeError("candidate race produced an invalid latency")
                    totals[index] += latency
                    if adaptive_repeats and phase_turn == 0 and repetition == 0:
                        # The first scored replay also sizes the remaining work.
                        timer = prepared.timers[index]
                        repeat_count = max(
                            1,
                            math.ceil(
                                ROUND_BUDGET_US
                                / (prepared.sample_count * latency * timer.repetitions)
                            ),
                        )
                        if (
                            getattr(timer, "rotating_slice", ())
                            or getattr(timer, "zero_flush", False)
                        ) and timer.repetitions >= ROTATING_MIN_CALLS:
                            # A single K-layer rotating pass already averages >= 8
                            # disjoint Cold-L2 layers (<= 0.128 us resolution); never
                            # multiply K-layer passes or Tier-1b flushes per round.
                            repeat_count = 1
                        elif getattr(timer, "eviction", None) is not None:
                            if latency * timer.repetitions >= TIER2_SHORT_KERNEL_US:
                                repeat_count = 1
                            else:
                                samples_per_replay = (
                                    prepared.sample_count * timer.repetitions
                                )
                                min_tier2 = max(
                                    1,
                                    math.ceil(TIER2_MIN_SAMPLES / samples_per_replay),
                                )
                                max_tier2 = max(
                                    min_tier2,
                                    TIER2_MAX_SAMPLES // samples_per_replay,
                                )
                                repeat_count = max(
                                    min_tier2, min(repeat_count, max_tier2)
                                )
                        repeats[index] = repeat_count
            repetition += 1
            yield
        for index in order:
            values[index].append(totals[index] / repeats[index])
        # Timers that sat out this round report no latency, so a reader of the
        # round feed does not mistake a stale entry for a fresh measurement.
        timed = frozenset(order)
        prepared.latest_round_us = tuple(
            series[-1] if index in timed else math.nan
            for index, series in enumerate(values)
        )
        prepared.completed_rounds = turn + 1
        if adaptive_collective_pair and _collective_pair_separated(values):
            break
        if eliminate:
            best = [min(series) for series in values]
            leader = min(best[index] for index in active)
            # A timer outside the leader's margin stops being re-timed and keeps
            # the median of the rounds it completed; the champion at position 0
            # is re-timed against every batch.
            active = [
                index
                for index in active
                if best[index] <= ELIMINATION_MARGIN * leader
                or (champion and index == 0)
            ]
            prepared.active_count = len(active)
        turn += 1
        if eliminate and turn == prepared.planned_rounds:
            scores = [statistics.median(series) for series in values]
            minimum = min(scores)
            most_rounds = max(len(series) for series in values)
            if any(
                score == minimum and len(series) < most_rounds
                for score, series in zip(scores, values, strict=True)
            ):
                scoring_start_round = turn
                prepared.planned_rounds += min(SURVIVOR_ROUNDS, requested_rounds - turn)
                values = [[] for _ in prepared.timers]
                active = list(range(len(prepared.timers)))
                repeats = [1] * len(prepared.timers)
                prepared.active_count = len(active)
                eliminate = False
    latencies = tuple(statistics.median(series) for series in values)
    if any(not math.isfinite(value) or value <= 0 for value in latencies):
        raise RuntimeError("candidate race produced an invalid latency")
    return RaceMeasurements(latencies, overlaps, scoring_start_round)


def _consume(steps):
    while True:
        try:
            next(steps)
        except StopIteration as finished:
            return finished.value


def _prepare_race(
    calls,
    *,
    device_ordinal,
    samples=DEFAULT_SAMPLES,
    primed=False,
    cache_policy="cold",
    eviction_sources=(),
    exclude_storages=frozenset(),
    l2_cache_bytes=None,
):
    return _consume(
        prepare_race_steps(
            calls,
            device_ordinal=device_ordinal,
            samples=samples,
            primed=primed,
            cache_policy=cache_policy,
            eviction_sources=eviction_sources,
            exclude_storages=exclude_storages,
            l2_cache_bytes=l2_cache_bytes,
        )
    )


def _measure_race(prepared, *, device_ordinal, rounds=7, compilation_active=None):
    return _consume(
        measure_race_steps(
            prepared,
            device_ordinal=device_ordinal,
            rounds=rounds,
            compilation_active=compilation_active,
        )
    )
