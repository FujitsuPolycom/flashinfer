from __future__ import annotations

import ctypes
import os
import struct
import tempfile

import pytest
import torch

from b12x.gemm import bf16_vocab_projection as projection
from b12x.gemm.bf16_vocab_projection._kernel import (
    _row_kernel,
    _row_loop_kernel,
    _tile_m_for_max_tokens,
)
from b12x.gemm.bf16_vocab_projection._tuning import TUNING
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall

cuda_required = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


def _cubin_function_attrs(cubin_bytes: bytes) -> dict[str, int]:
    """Query CUDA driver register count and local-memory spill bytes for a cubin."""
    e_shoff = struct.unpack_from("<Q", cubin_bytes, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", cubin_bytes, 58)
    shstr_off, shstr_sz = struct.unpack_from(
        "<QQ", cubin_bytes, e_shoff + e_shstrndx * e_shentsize + 24
    )
    shstr = cubin_bytes[shstr_off : shstr_off + shstr_sz]
    kernel_names = []
    for i in range(e_shnum):
        sh_name = struct.unpack_from("<I", cubin_bytes, e_shoff + i * e_shentsize)[0]
        name = shstr[sh_name : shstr.find(b"\x00", sh_name)].decode(
            "utf-8", errors="ignore"
        )
        if name.startswith(".text."):
            kernel_names.append(name[len(".text.") :])
    assert kernel_names, "expected at least one kernel symbol in cubin"

    with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as tmp:
        tmp.write(cubin_bytes)
        path = tmp.name
    try:
        libcuda = ctypes.CDLL("libcuda.so.1")
        mod = ctypes.c_void_p()
        assert libcuda.cuModuleLoad(ctypes.byref(mod), path.encode("utf-8")) == 0
        try:
            fn = ctypes.c_void_p()
            assert (
                libcuda.cuModuleGetFunction(
                    ctypes.byref(fn), mod, kernel_names[0].encode("utf-8")
                )
                == 0
            )
            regs = ctypes.c_int()
            local_bytes = ctypes.c_int()
            assert libcuda.cuFuncGetAttribute(ctypes.byref(regs), 4, fn) == 0
            assert libcuda.cuFuncGetAttribute(ctypes.byref(local_bytes), 3, fn) == 0
            return {"regs": regs.value, "local_bytes": local_bytes.value}
        finally:
            libcuda.cuModuleUnload(mod)
    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_unknown_device_default_uses_selected_torch_backend() -> None:
    query = projection.Bf16VocabProjectionQuery(
        dtype="bfloat16",
        max_tokens=1,
        in_features=2_560,
        out_features=248_320,
    )
    device = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(9, 0),
        sm_count=120,
        product_name="Synthetic GPU",
    )

    config = TUNING.configure(query, device=device).default

    assert config.backend == "torch"


@pytest.mark.parametrize("cc", [(12, 0), (12, 1)])
@pytest.mark.parametrize(
    "max_tokens,expected_backend",
    [
        (1, "triton"),
        (2, "triton"),
        (3, "triton"),
        (4, "triton"),
        (5, "torch"),
        (8, "torch"),
    ],
)
def test_sm12x_default_selects_triton_for_small_m_and_torch_above_four(
    cc: tuple[int, int], max_tokens: int, expected_backend: str
) -> None:
    query = projection.Bf16VocabProjectionQuery(
        dtype="bfloat16",
        max_tokens=max_tokens,
        in_features=5_120,
        out_features=129_280,
    )
    device = DeviceIdentity(
        vendor="nvidia",
        compute_capability=cc,
        sm_count=170 if cc == (12, 0) else 48,
        product_name="Synthetic SM12x",
    )

    config = TUNING.configure(query, device=device).default

    assert config.backend == expected_backend
    if expected_backend == "triton":
        assert config.algorithm == "row"
        assert config.block_k == 8_192
        assert config.num_warps == 8


@cuda_required
def test_prepared_projection_matches_reference_and_replays_graph() -> None:
    torch.manual_seed(4)
    device = torch.device("cuda")
    source = torch.randn(1, 256, device=device, dtype=torch.bfloat16)
    weight = torch.randn(4_096, 256, device=device, dtype=torch.bfloat16)
    declaration = projection.plan(
        projection.Caps(
            device=device,
            max_tokens=1,
            in_features=256,
            out_features=4_096,
        ),
        override=projection.Bf16VocabProjectionConfig(
            backend="triton",
            algorithm="row",
            block_k=256,
            num_warps=8,
        ),
    )

    def prepare_call(state):
        return PreparedCall(run=lambda: state.run(source, weight))

    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        session.prepare(
            (
                declaration.request(
                    name="vocab",
                    prepare_call=prepare_call,
                ),
            )
        )
        binding = projection.bind(
            declaration,
            source=source,
            weight=weight,
        )
        expected = torch.nn.functional.linear(source, weight)
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            actual = projection.run(binding)
        actual.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize(device)

    torch.testing.assert_close(actual.float(), expected.float(), rtol=1e-2, atol=1e-2)


@cuda_required
@pytest.mark.parametrize(
    "algorithm,max_tokens,out_features,in_features",
    [
        ("row", 1, 4_099, 300),
        ("row", 2, 4_099, 300),
        ("row", 4, 4_099, 300),
        ("row", 8, 4_099, 300),
        ("loop", 1, 4_099, 300),
        ("loop", 4, 4_099, 300),
        ("loop", 8, 4_099, 300),
        ("row", 1, 32_320, 5_120),
        ("row", 2, 32_320, 5_120),
        ("row", 4, 32_320, 5_120),
        ("row", 8, 32_320, 5_120),
        ("loop", 4, 32_320, 5_120),
        ("row", 1, 129_280, 5_120),
        ("row", 4, 129_280, 5_120),
        ("row", 4, 129_280, 7_168),
        ("loop", 4, 129_280, 5_120),
    ],
)
def test_multi_row_streaming_projection_matches_reference_and_dynamic_rows(
    algorithm: str,
    max_tokens: int,
    out_features: int,
    in_features: int,
) -> None:
    torch.manual_seed(100 + max_tokens + out_features + in_features)
    device = torch.device("cuda")
    source_full = (
        torch.randn(max_tokens, in_features, device=device, dtype=torch.bfloat16) * 0.25
    ).contiguous()
    weight = (
        torch.randn(out_features, in_features, device=device, dtype=torch.bfloat16)
        * 0.25
    ).contiguous()
    block_k = 1_024 if algorithm == "loop" else (1 << (in_features - 1).bit_length())
    declaration = projection.plan(
        projection.Caps(
            device=device,
            max_tokens=max_tokens,
            in_features=in_features,
            out_features=out_features,
        ),
        override=projection.Bf16VocabProjectionConfig(
            backend="triton",
            algorithm=algorithm,
            block_k=block_k,
            num_warps=8,
        ),
    )

    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare(
            (
                declaration.request(
                    name="vocab",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(source_full, weight)
                    ),
                ),
            )
        )
        # Exercise full max_tokens plus partial live row counts under one compiled plan.
        live_counts = sorted({1, max_tokens, max(1, max_tokens - 1)})
        for rows in live_counts:
            live_source = source_full[:rows].contiguous()
            binding = projection.bind(declaration, source=live_source, weight=weight)
            actual = projection.run(binding)
            expected = torch.nn.functional.linear(
                live_source.float(), weight.float()
            ).to(torch.bfloat16)
            assert actual.shape == (rows, out_features)
            assert torch.isfinite(actual).all()
            torch.testing.assert_close(
                actual.float(), expected.float(), rtol=2e-2, atol=2e-2
            )
            # Negative sensitivity: perturbing a single logit must fail tolerance.
            bad = actual.clone()
            bad[0, 0] = bad[0, 0] + 1.0
            with pytest.raises(AssertionError):
                torch.testing.assert_close(
                    bad.float(), expected.float(), rtol=2e-2, atol=2e-2
                )


@cuda_required
@pytest.mark.parametrize("rows", [1, 2, 4])
def test_multi_row_cuda_graph_capture_replay_with_nan_poison_and_mutation(
    rows: int,
) -> None:
    torch.manual_seed(2026 + rows)
    device = torch.device("cuda")
    in_features, out_features = 5_120, 32_320
    source = (
        torch.randn(rows, in_features, device=device, dtype=torch.bfloat16) * 0.25
    ).contiguous()
    weight = (
        torch.randn(out_features, in_features, device=device, dtype=torch.bfloat16)
        * 0.25
    ).contiguous()
    declaration = projection.plan(
        projection.Caps(
            device=device,
            max_tokens=4,
            in_features=in_features,
            out_features=out_features,
        ),
        override=projection.Bf16VocabProjectionConfig(
            backend="triton",
            algorithm="row",
            block_k=8_192,
            num_warps=8,
        ),
    )

    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare(
            (
                declaration.request(
                    name="vocab",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(source, weight)
                    ),
                ),
            )
        )
        binding = projection.bind(declaration, source=source, weight=weight)
        # Warmup once before capture.
        _ = projection.run(binding)
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        try:
            with session.capture(), torch.cuda.graph(graph):
                actual = projection.run(binding)
            for step in range(2):
                source.neg_()
                actual.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize(device)
                expected = torch.nn.functional.linear(
                    source.float(), weight.float()
                ).to(torch.bfloat16)
                assert torch.isfinite(actual).all()
                torch.testing.assert_close(
                    actual.float(), expected.float(), rtol=2e-2, atol=2e-2
                )
        finally:
            graph.reset()


@cuda_required
def test_multi_row_matches_single_row_bit_exact() -> None:
    """Multi-row weight sharing (TILE_M=4) produces bit-identical BF16 logits to M=1."""
    torch.manual_seed(31415)
    device = torch.device("cuda")
    in_features, out_features = 5_120, 32_320
    source = (
        torch.randn(4, in_features, device=device, dtype=torch.bfloat16) * 0.25
    ).contiguous()
    weight = (
        torch.randn(out_features, in_features, device=device, dtype=torch.bfloat16)
        * 0.25
    ).contiguous()
    cfg = projection.Bf16VocabProjectionConfig(
        backend="triton", algorithm="row", block_k=8_192, num_warps=8
    )
    decl_m1 = projection.plan(
        projection.Caps(
            device=device,
            max_tokens=1,
            in_features=in_features,
            out_features=out_features,
        ),
        override=cfg,
    )
    decl_m4 = projection.plan(
        projection.Caps(
            device=device,
            max_tokens=4,
            in_features=in_features,
            out_features=out_features,
        ),
        override=cfg,
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare(
            (
                decl_m1.request(
                    name="m1",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(source[:1], weight)
                    ),
                ),
                decl_m4.request(
                    name="m4",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(source, weight)
                    ),
                ),
            )
        )
        out_m4 = projection.run(projection.bind(decl_m4, source=source, weight=weight))
        for r in range(4):
            out_r = projection.run(
                projection.bind(
                    decl_m1, source=source[r : r + 1].contiguous(), weight=weight
                )
            )
            assert torch.equal(
                out_m4[r : r + 1].view(torch.uint16), out_r.view(torch.uint16)
            )


@cuda_required
@pytest.mark.parametrize(
    "kernel,in_features,block_k,out_features,max_tokens",
    [
        (_row_kernel, 4_096, 4_096, 151_936, 4),
        (_row_kernel, 5_120, 8_192, 129_280, 4),
        (_row_kernel, 7_168, 8_192, 129_280, 4),
        (_row_loop_kernel, 5_120, 1_024, 129_280, 4),
    ],
)
def test_streaming_cache_hints_and_zero_register_spills(
    kernel,
    in_features: int,
    block_k: int,
    out_features: int,
    max_tokens: int,
) -> None:
    _ = torch.zeros(1, device="cuda")
    compiled = kernel.warmup(
        torch.bfloat16,
        torch.bfloat16,
        torch.bfloat16,
        3,
        K=in_features,
        BLOCK_K=block_k,
        N=out_features,
        TILE_M=_tile_m_for_max_tokens(max_tokens),
        num_warps=8,
        grid=(out_features, 1, 1),
    )
    ptx = compiled.asm["ptx"]
    assert "evict_first" in ptx, (
        "weight loads must emit non-allocating evict_first hint"
    )
    assert "evict_last" in ptx, "activation loads must emit evict_last retention hint"
    if os.name == "posix" and "cubin" in compiled.asm:
        attrs = _cubin_function_attrs(compiled.asm["cubin"])
        assert attrs["local_bytes"] == 0, f"unexpected register spills: {attrs}"
        assert attrs["regs"] <= 64, f"unexpected register pressure: {attrs}"
