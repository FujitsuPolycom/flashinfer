"""Regression tests ensuring b12x binding wrappers release tensors via refcounting.

Dynamic heap ``type(...)()`` wrappers participate in a self-referential cycle
(``cls.__mro__`` contains ``cls``). If CPython's automatic gen-0 GC fires while
such a wrapper is live on the stack, the wrapper is promoted to gen-1 and
survives subsequent gen-0 collections, pinning all bound tensor storages until
a higher-generation GC runs.
"""

from __future__ import annotations

import gc
import traceback
from types import SimpleNamespace
import weakref

import pytest
import torch


def _run_with_gc_disabled(fn):
    was_enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        return fn()
    finally:
        gc.collect()
        if was_enabled:
            gc.enable()


def test_engram_hash_op_releases_tensors_without_cyclic_gc(monkeypatch):
    from b12x.preparation import types as prep_types
    from b12x.sequence.engram import _kernels

    seen = []

    class _FakeEngramState:
        def run(self, binding, prepared_tokens):
            seen.append(
                (prepared_tokens, binding.token_ids.shape, binding.hash_ids.shape)
            )
            # Simulate automatic gen-0 collection firing while binding is live on the stack.
            gc.collect(0)

    state = _FakeEngramState()
    monkeypatch.setattr(prep_types, "plan_from_handle", lambda handle: ("plan", handle))
    monkeypatch.setattr(prep_types, "require_prepared", lambda plan, op, dev: state)

    def invoke():
        tensors = {
            "ids": torch.zeros(4, dtype=torch.int64),
            "token_mask": torch.ones(4, dtype=torch.bool),
            "starts": torch.tensor([0, 4], dtype=torch.int32),
            "slots": torch.tensor([0], dtype=torch.int32),
            "history": torch.zeros((1, 3), dtype=torch.int64),
            "num_seqs": torch.tensor([1], dtype=torch.int32),
            "num_tokens": torch.tensor([4], dtype=torch.int32),
            "hashes": torch.zeros((4, 24), dtype=torch.int64),
            "compressed": torch.zeros(4, dtype=torch.int64),
            "request_ids": torch.zeros(4, dtype=torch.int32),
        }
        refs = {name: weakref.ref(tensor) for name, tensor in tensors.items()}
        _kernels.hash_op(
            1,
            tensors["ids"],
            tensors["token_mask"],
            tensors["starts"],
            tensors["slots"],
            tensors["history"],
            tensors["num_seqs"],
            tensors["num_tokens"],
            tensors["hashes"],
            tensors["compressed"],
            tensors["request_ids"],
            4,
        )
        return refs

    def check():
        refs = invoke()
        # Gen-0 collection alone (matching capture retirement) must not leave tensors pinned.
        gc.collect(0)
        return [name for name, ref in refs.items() if ref() is not None]

    leaked = _run_with_gc_disabled(check)
    assert seen == [(4, torch.Size([4]), torch.Size([4, 24]))]
    assert leaked == [], f"hash_op leaked tensor references past gen-0 GC: {leaked}"


def test_engram_lookup_op_releases_tensors_without_cyclic_gc(monkeypatch):
    from b12x.preparation import types as prep_types
    from b12x.sequence.engram import _kernels

    seen = []

    class _FakeEngramState:
        def run_lookup(self, binding, prepared_tokens, *, clear_tail):
            seen.append(
                (prepared_tokens, clear_tail, binding.weight.shape, binding.out.shape)
            )
            gc.collect(0)

    state = _FakeEngramState()
    monkeypatch.setattr(prep_types, "plan_from_handle", lambda handle: ("plan", handle))
    monkeypatch.setattr(prep_types, "require_prepared", lambda plan, op, dev: state)

    def invoke():
        tensors = {
            "weight": torch.zeros((4, 256), dtype=torch.uint8),
            "scale_bytes": torch.zeros((4, 8), dtype=torch.uint8),
            "hashes": torch.zeros((4, 24), dtype=torch.int64),
            "num_tokens": torch.tensor([4], dtype=torch.int32),
            "out": torch.zeros((4, 6144), dtype=torch.bfloat16),
        }
        refs = {name: weakref.ref(tensor) for name, tensor in tensors.items()}
        _kernels.lookup_op(
            1,
            tensors["weight"],
            tensors["scale_bytes"],
            tensors["hashes"],
            tensors["num_tokens"],
            tensors["out"],
            4,
            True,
        )
        return refs

    def check():
        refs = invoke()
        gc.collect(0)
        return [name for name, ref in refs.items() if ref() is not None]

    leaked = _run_with_gc_disabled(check)
    assert seen == [(4, True, torch.Size([4, 256]), torch.Size([4, 6144]))]
    assert leaked == [], f"lookup_op leaked tensor references past gen-0 GC: {leaked}"


def test_fused_moe_run_sparse_route_releases_tensors_without_cyclic_gc(monkeypatch):
    from b12x.moe.fused_moe._preparation import _FusedMoeState

    checked = []
    state = object.__new__(_FusedMoeState)
    for attr, value in (
        ("config", None),
        (
            "scratch",
            SimpleNamespace(
                caps=SimpleNamespace(
                    w4a16_fast_math=False,
                    quant_mode="nvfp4",
                    swiglu_limit=None,
                    swiglu_alpha=None,
                    swiglu_beta=None,
                    swiglu_clamp_after_silu=False,
                    relu2_clamp_scale=None,
                    k=16,
                    num_topk=2,
                    apply_router_weight_on_input=False,
                )
            ),
        ),
        ("experts", SimpleNamespace(_impl=SimpleNamespace(activation="silu"))),
        (
            "route_query",
            SimpleNamespace(
                score_func="softmax",
                renormalize=True,
                routed_scaling_factor=1.0,
                has_correction_bias=True,
                has_image_correction_bias=True,
                has_image_mask=True,
                has_valid_tokens=True,
            ),
        ),
    ):
        object.__setattr__(state, attr, value)

    orig_check_route = _FusedMoeState._check_route

    def check_route_with_gen0_gc(self, route):
        checked.append(route.score_func)
        gc.collect(0)
        orig_check_route(self, route)

    monkeypatch.setattr(_FusedMoeState, "_check_route", check_route_with_gen0_gc)

    def invoke():
        tensors = {
            "correction_bias": torch.zeros(4, dtype=torch.float32),
            "image_correction_bias": torch.zeros(4, dtype=torch.float32),
            "image_mask": torch.zeros(2, dtype=torch.bool),
            "num_valid_tokens": torch.tensor([2], dtype=torch.int32),
        }
        refs = {name: weakref.ref(tensor) for name, tensor in tensors.items()}
        binding = SimpleNamespace(
            decode_config=None,
            fast_math=None,
            quant_mode=None,
            swiglu_limit=None,
            swiglu_alpha=None,
            swiglu_beta=None,
            swiglu_clamp_after_silu=False,
            relu2_clamp_scale=None,
            hidden_states=torch.zeros((2, 16), dtype=torch.bfloat16),
            routing=None,
            top_k=2,
            score_func="softmax",
            renormalize_topk=True,
            routed_scaling_factor=1.0,
            correction_bias=tensors["correction_bias"],
            image_correction_bias=tensors["image_correction_bias"],
            image_mask=tensors["image_mask"],
            num_valid_tokens=tensors["num_valid_tokens"],
            scratch=None,
        )
        try:
            state.run_sparse(binding)
        except TypeError as exc:
            assert "TPMoEWorkspacePool" in str(exc)
            traceback.clear_frames(exc.__traceback__)
        else:
            pytest.fail("expected TypeError when scratch is not a TPMoEWorkspacePool")
        return refs

    def check():
        refs = invoke()
        gc.collect(0)
        return [name for name, ref in refs.items() if ref() is not None]

    leaked = _run_with_gc_disabled(check)
    assert checked == ["softmax"]
    assert leaked == [], (
        f"run_sparse route check leaked tensor references past gen-0 GC: {leaked}"
    )
