"""Per-plan, stream-disjoint persistent completion flags for split-K TC-GEMV."""

from __future__ import annotations

from contextlib import nullcontext
import threading

import torch
from b12x._lib.scratch_layout import align_up
from b12x._lib.utils.device import cuda_stream_to_int
from b12x.preparation import PersistentMemory, current_plan, current_prepared_state

# Maximum distinct CUDA streams served from one plan's persistent flag slab
# before falling back to caller scratch + per-launch memset (default/priming,
# warmup, primary capture, and concurrent auxiliary/secondary capture streams).
SPLITK_FLAG_STREAM_SLOTS = 8
_FLAG_SLOT_ALIGN_U32 = 32  # 128 bytes = one Blackwell L2 cache line


def _flags_n_blocks(flags_bytes: int) -> int:
    """Convert split-K flag byte count to uint32 counter count."""
    if flags_bytes <= 0:
        return 0
    return (int(flags_bytes) + 3) // 4


def splitk_flags_pool_bytes(
    flags_bytes: int, *, slots: int = SPLITK_FLAG_STREAM_SLOTS
) -> int:
    """Return total persistent bytes for a stream-disjoint split-K flags slab."""
    n_u32 = _flags_n_blocks(flags_bytes)
    if n_u32 <= 0:
        return 0
    stride_u32 = align_up(n_u32, _FLAG_SLOT_ALIGN_U32)
    return int(slots) * stride_u32 * 4


def _current_state_attr(attr: str):
    try:
        state = current_prepared_state()
    except RuntimeError:
        return None
    return None if state is None else getattr(state, attr, None)


def flags_persistent_memory(
    label: str, fallback_owner: object, flags_bytes: int, state_attr: str
) -> PersistentMemory:
    """Declare plan-owned PersistentMemory for a SplitKFlagsPool."""
    try:
        owner = current_plan()
    except RuntimeError:
        owner = fallback_owner
    existing = _current_state_attr(state_attr)
    resident = existing.nbytes if isinstance(existing, SplitKFlagsPool) else 0
    return PersistentMemory(
        (label, owner), splitk_flags_pool_bytes(flags_bytes), resident
    )


def materialize_flags_pool(flags_bytes: int, device: torch.device) -> SplitKFlagsPool:
    """Allocate a fresh zero-initialized SplitKFlagsPool for a materialized state."""
    return SplitKFlagsPool(_flags_n_blocks(flags_bytes), torch.device(device))


class SplitKFlagsPool:
    """Plan-owned persistent zero-initialized uint32 flag slots keyed by stream.

    Every split-K TC-GEMV kernel unconditionally resets its completion counter
    to zero on the final split CTA via a global release store before exit.
    Pre-allocating cacheline-disjoint slots at materialization time avoids both
    process-global cross-stream aliasing and per-launch ``cuMemsetD32Async``
    nodes inside captured CUDA graphs, without allocating during warmup
    transient pools or graph capture.
    """

    def __init__(
        self,
        n_blocks: int,
        device: torch.device,
        *,
        slots: int = SPLITK_FLAG_STREAM_SLOTS,
    ) -> None:
        self.n_blocks = int(n_blocks)
        self.device = torch.device(device)
        self.slots = int(slots)
        self.stride_u32 = align_up(self.n_blocks, _FLAG_SLOT_ALIGN_U32)
        self.nbytes = self.slots * self.stride_u32 * 4
        ctx = (
            torch.cuda.device(self.device)
            if self.device.type == "cuda"
            else nullcontext()
        )
        with ctx:
            self._slab = torch.zeros(
                (self.slots, self.stride_u32),
                dtype=torch.uint32,
                device=self.device,
            )
            if self.device.type == "cuda":
                ev = torch.cuda.Event()
                ev.record(torch.cuda.current_stream(self.device))
                ev.synchronize()
        self._views = tuple(self._slab[i, : self.n_blocks] for i in range(self.slots))
        self._stream_to_slot: dict[int, int] = {}
        self._lock = threading.Lock()

    def for_stream(self, stream: object | None) -> torch.Tensor | None:
        """Return this stream's dedicated zeroed flag slice, or None when full."""
        stream_int = cuda_stream_to_int(stream)
        if stream_int is None:
            key = (
                int(torch.cuda.current_stream(self.device).cuda_stream)
                if self.device.type == "cuda"
                else 0
            )
        else:
            key = stream_int
        slot = self._stream_to_slot.get(key)
        if slot is None:
            with self._lock:
                slot = self._stream_to_slot.get(key)
                if slot is None:
                    if len(self._stream_to_slot) >= self.slots:
                        return None
                    slot = len(self._stream_to_slot)
                    self._stream_to_slot[key] = slot
        return self._views[slot]
