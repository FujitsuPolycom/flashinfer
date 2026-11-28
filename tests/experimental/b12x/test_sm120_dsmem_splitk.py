"""CPU contract and SM120 parity tests for DSMEM split-K."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import tempfile
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.compiler import clear_compile_cache
from b12x._lib.utils.dsmem import (
    SM120_DSMEM_CLUSTER_SIZES,
    sm120_dsmem_occupancy_ok,
    sm120_dsmem_split_eligible,
    sm120_dsmem_split_enabled,
)


from b12x.gemm.bf16_gemv import _dual_tc as dual_tc_mod

from b12x.gemm.bf16_gemv import _tensor_core as tc_mod

from b12x.gemm.bf16_gemv._dual_tc import (
    compile_dual_tc_projection,
    dual_tc_flags_numel,
    dual_tc_scratch_numel,
)

from b12x.gemm.bf16_gemv._tensor_core import (
    compile_tc_projection,
    tc_splitk_flags_bytes,
    tc_splitk_scratch_bytes,
)

from b12x.gemm.blockscaled import _mxfp8_tc_gemv as mxfp8_tc_mod

from b12x.gemm.blockscaled._mxfp8_tc_gemv import (
    _mxfp8_tc_gemv_auto_dsmem,
    compile_mxfp8_tc_gemv,
    compile_mxfp8_tc_gemv_rope,
    mxfp8_tc_gemv_flags_bytes,
    mxfp8_tc_gemv_workspace_bytes,
)


from b12x.gemm.wo_projection import _tc_gemv as woa_tc_mod
from b12x.gemm.wo_projection._tc_gemv import (
    compile_grouped_woa_tc_gemv,
    wo_a16_tc_gemv_flags_bytes,
    wo_a16_tc_gemv_splitk_bytes,
)


def _require_sm120() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    major, _ = torch.cuda.get_device_capability()
    if major < 12:
        pytest.skip(f"SM120+ required, found SM{major}x")
    return torch.device("cuda", torch.cuda.current_device())


def _make_mxfp8_weight(
    n: int, k: int, device: torch.device, *, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build finite E4M3 weight bytes [n, k] and F8_128x4 UE8M0 scale bytes."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    mag = torch.randint(0, 120, (n, k), generator=gen, dtype=torch.uint8)
    sign = torch.randint(0, 2, (n, k), generator=gen, dtype=torch.uint8) << 7
    vals = (mag | sign).to(device)
    n_tiles = (n + 127) // 128
    k_blocks4 = ((k // 32) + 3) // 4
    scales = torch.randint(
        122, 127, (n_tiles * k_blocks4 * 512,), generator=gen, dtype=torch.uint8
    ).to(device)
    return vals, scales


def test_dsmem_helper_and_tc_gemv_auto_occupancy_gating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DSMEM helper gating and occupancy ceilings for MXFP8 and BF16 TC-GEMV."""
    for s in SM120_DSMEM_CLUSTER_SIZES:
        assert sm120_dsmem_split_eligible(s) is True
    for s in (0, 1, 3, 5, 6, 7, 16):
        assert sm120_dsmem_split_eligible(s) is False

    monkeypatch.setenv("B12X_SM120_DSMEM_SPLIT", "1")
    assert sm120_dsmem_split_enabled(torch.device("cpu"), num_splits=4) is False

    monkeypatch.setattr("b12x._lib.utils.dsmem.get_sm_version", lambda _dev: 90)
    assert sm120_dsmem_split_enabled(0, num_splits=4) is False

    monkeypatch.setattr("b12x._lib.utils.dsmem.get_sm_version", lambda _dev: 120)
    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)
    monkeypatch.delenv("B12X_TC_GEMV_DSMEM_SPLIT", raising=False)
    assert (
        sm120_dsmem_split_enabled(0, num_splits=4, env_var="B12X_TC_GEMV_DSMEM_SPLIT")
        is False
    )

    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "1")
    assert (
        sm120_dsmem_split_enabled(0, num_splits=4, env_var="B12X_TC_GEMV_DSMEM_SPLIT")
        is True
    )
    assert (
        sm120_dsmem_split_enabled(0, num_splits=3, env_var="B12X_TC_GEMV_DSMEM_SPLIT")
        is False
    )

    # MXFP8 TC-GEMV auto occupancy gating on 188-SM RTX PRO 6000 (2 * sm_count = 376 CTAs):
    monkeypatch.setattr(
        mxfp8_tc_mod.torch.cuda,
        "get_device_properties",
        lambda _ord: SimpleNamespace(multi_processor_count=188),
    )
    # qkv_a (n=1792, n_per_cta=16 -> 112 blocks): sk=2 allowed; sk=4 (448 > 376) blocked.
    assert _mxfp8_tc_gemv_auto_dsmem(0, 1792, 2, 16) is True
    assert _mxfp8_tc_gemv_auto_dsmem(0, 1792, 4, 16) is False
    # shared_gate_up (n=1152, n_per_cta=16 -> 72 blocks): sk=4 (288 <= 376) allowed; sk=8 (576 > 376) blocked.
    assert _mxfp8_tc_gemv_auto_dsmem(0, 1152, 4, 16) is True
    assert _mxfp8_tc_gemv_auto_dsmem(0, 1152, 8, 16) is False
    # n_per_cta=32 halves n_blocks (1792 -> 56 blocks): sk=4 (224 <= 376) allowed.
    assert _mxfp8_tc_gemv_auto_dsmem(0, 1792, 4, 32) is True

    # BF16 TC-GEMV auto gating: allow split_k == 2 or (split_k == 4 and max_rows <= 8).
    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 120)
    captured_tc: list[bool] = []
    monkeypatch.setattr(
        tc_mod,
        "_compile_tc_projection_cached",
        lambda _o, _m, _sk, _n, _k, _dt, _pdl, dsmem: captured_tc.append(dsmem),
    )
    compile_tc_projection(0, 32, 2, 384, 5120, "float32")
    compile_tc_projection(0, 4, 4, 384, 5120, "float32")
    compile_tc_projection(0, 8, 4, 384, 5120, "float32")
    compile_tc_projection(0, 16, 4, 384, 5120, "float32")
    compile_tc_projection(0, 4, 8, 384, 5120, "float32")
    compile_tc_projection(0, 16, 4, 384, 5120, "float32", use_dsmem=True)
    compile_tc_projection(0, 4, 2, 384, 5120, "float32", use_dsmem=False)
    assert captured_tc == [True, True, True, False, False, True, False]

    captured_dual: list[bool] = []
    monkeypatch.setattr(
        dual_tc_mod,
        "_compile_dual_tc_projection_cached",
        lambda _o, _m, _sk, _na, _nb, _k, _pdl, dsmem: captured_dual.append(dsmem),
    )
    compile_dual_tc_projection(0, 32, 2, 512, 384, 5120)
    compile_dual_tc_projection(0, 8, 4, 512, 384, 5120)
    compile_dual_tc_projection(0, 16, 4, 512, 384, 5120)
    compile_dual_tc_projection(0, 4, 8, 512, 384, 5120)
    compile_dual_tc_projection(0, 16, 4, 512, 384, 5120, use_dsmem=True)
    assert captured_dual == [True, True, False, False, True]

    # Large-N BF16 TC-GEMV and GroupedWoaTCGemv must respect the 2*SM occupancy gate.
    captured_tc.clear()
    compile_tc_projection(0, 8, 4, 4096, 5120, "float32")  # 256*4 = 1024 > 376
    assert captured_tc == [False]

    captured_woa: list[bool] = []
    monkeypatch.setattr(
        woa_tc_mod,
        "_compile_grouped_woa_tc_gemv_cached",
        lambda _o, _g, _r, _w, _m, _sk, _wp, _ir, _hd, _nd, _rd, _pd, _pdl, dsmem: (
            captured_woa.append(dsmem)
        ),
    )
    compile_grouped_woa_tc_gemv(0, 2, 1024, 4096, 8, 2, 4)  # 128*2 -> allowed
    compile_grouped_woa_tc_gemv(0, 2, 1024, 4096, 8, 4, 4)  # 128*4=512 > 376 -> blocked
    assert captured_woa == [True, False]

    # Never allow cluster size > device SM count.
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _ord: SimpleNamespace(multi_processor_count=4),
    )
    assert sm120_dsmem_occupancy_ok(0, 1, 4) is True
    assert sm120_dsmem_occupancy_ok(0, 1, 8) is False


@torch.inference_mode()
@pytest.mark.parametrize("split_k", [2, 4, 8])
def test_tc_gemv_dsmem_cluster_splitk_0ulp_parity(split_k: int) -> None:
    """All four TC-GEMV DSMEM cluster split-K kernels are 0-ULP bit-exact vs L2 split-K."""
    device = _require_sm120()
    ordinal = int(device.index or 0)
    gen = torch.Generator(device="cpu").manual_seed(1200 + split_k)

    # 1. TensorCoreGemvKernel (router N=384, K=5120, FP32 & BF16, M in {1, 8, 16})
    for m, out_dtype in ((1, "float32"), (8, "float32"), (16, "bfloat16")):
        n, k = 384, 5120
        dt = getattr(torch, out_dtype)
        x = (torch.randn((m, k), generator=gen) * 0.2).to(
            device=device, dtype=torch.bfloat16
        )
        w = (torch.randn((n, k), generator=gen) * 0.2).to(
            device=device, dtype=torch.bfloat16
        )
        sc = torch.empty(
            tc_splitk_scratch_bytes(m, n, split_k) // 4,
            dtype=torch.float32,
            device=device,
        )
        fl = torch.zeros(
            tc_splitk_flags_bytes(n, split_k) // 4, dtype=torch.uint32, device=device
        )
        out_ref = torch.empty((m, n), dtype=dt, device=device)
        out_got = torch.empty((m, n), dtype=dt, device=device)
        compile_tc_projection(ordinal, m, split_k, n, k, out_dtype, use_dsmem=False)(
            x, w, out_ref, scratch=sc, flags=fl
        )
        compile_tc_projection(ordinal, m, split_k, n, k, out_dtype, use_dsmem=True)(
            x, w, out_got, scratch=None, flags=None
        )
        torch.cuda.synchronize(device)
        view_dt = torch.uint32 if dt == torch.float32 else torch.uint16
        assert torch.equal(out_got.view(view_dt), out_ref.view(view_dt))

    # 2. DualBf16TCGemvKernel
    m, n_a, n_b, k = 8, 512, 384, 5120
    x = (torch.randn((m, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    w_a = (torch.randn((n_a, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    w_b = (torch.randn((n_b, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    sc = torch.empty(
        dual_tc_scratch_numel(n_a, n_b, m, split_k), dtype=torch.float32, device=device
    )
    fl = torch.zeros(dual_tc_flags_numel(n_a, n_b), dtype=torch.uint32, device=device)
    oa_ref = torch.empty((m, n_a), dtype=torch.bfloat16, device=device)
    ob_ref = torch.empty((m, n_b), dtype=torch.float32, device=device)
    oa_got, ob_got = torch.empty_like(oa_ref), torch.empty_like(ob_ref)
    compile_dual_tc_projection(ordinal, m, split_k, n_a, n_b, k, use_dsmem=False)(
        x, w_a, w_b, oa_ref, ob_ref, scratch=sc, flags=fl
    )
    compile_dual_tc_projection(ordinal, m, split_k, n_a, n_b, k, use_dsmem=True)(
        x, w_a, w_b, oa_got, ob_got, scratch=None, flags=None
    )
    torch.cuda.synchronize(device)
    assert torch.equal(oa_got.view(torch.uint16), oa_ref.view(torch.uint16))
    assert torch.equal(ob_got.view(torch.uint32), ob_ref.view(torch.uint32))

    # 3. GroupedWoaTCGemvKernel (plain + inv-RoPE)
    m, groups, rank, width = 8, 2, 1024, 4096
    src = (torch.randn((m, groups, width), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    wa, sa = _make_mxfp8_weight(groups * rank, width, device, seed=1210 + split_k)
    pos = torch.arange(m, dtype=torch.int64, device=device)
    cs_cache = torch.randn((16, 64), generator=gen, dtype=torch.float32).to(device)
    sc = torch.empty(
        wo_a16_tc_gemv_splitk_bytes(m, groups, rank, split_k) // 4,
        dtype=torch.float32,
        device=device,
    )
    fl = torch.zeros(
        wo_a16_tc_gemv_flags_bytes(groups, rank, split_k) // 4,
        dtype=torch.uint32,
        device=device,
    )
    for inv_rope in (False, True):
        out_ref = torch.empty((m, groups * rank), dtype=torch.bfloat16, device=device)
        out_got = torch.empty((m, groups * rank), dtype=torch.bfloat16, device=device)
        compile_grouped_woa_tc_gemv(
            ordinal,
            groups,
            rank,
            width,
            m,
            split_k,
            4,
            fuse_inv_rope=inv_rope,
            use_dsmem=False,
        )(src, pos, cs_cache, wa, sa, out_ref, sc, fl, None)
        compile_grouped_woa_tc_gemv(
            ordinal,
            groups,
            rank,
            width,
            m,
            split_k,
            4,
            fuse_inv_rope=inv_rope,
            use_dsmem=True,
        )(src, pos, cs_cache, wa, sa, out_got, None, None, None)
        torch.cuda.synchronize(device)
        assert torch.equal(out_got.view(torch.uint16), out_ref.view(torch.uint16))

    # 4. MXFP8MultiRowTCGemvKernel (plain qkv_a + fused RoPE + CUDA-graph replay)
    m, n, k = 8, 2112, 5120
    x = (torch.randn((m, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    wm, sm = _make_mxfp8_weight(n, k, device, seed=1220 + split_k)
    sc = torch.empty(
        mxfp8_tc_gemv_workspace_bytes(m, n, split_k) // 4,
        dtype=torch.float32,
        device=device,
    )
    fl = torch.zeros(
        mxfp8_tc_gemv_flags_bytes(n, split_k) // 4, dtype=torch.uint32, device=device
    )
    out_ref = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    out_got = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    compile_mxfp8_tc_gemv(ordinal, n, k, k, m, split_k, 4, use_dsmem=False)(
        x, wm, sm, out_ref, sc, fl, None
    )
    dsmem_fn = compile_mxfp8_tc_gemv(ordinal, n, k, k, m, split_k, 4, use_dsmem=True)
    dsmem_fn(x, wm, sm, out_got, None, None, None)
    torch.cuda.synchronize(device)
    assert torch.equal(out_got.view(torch.uint16), out_ref.view(torch.uint16))

    out_graph = torch.empty_like(out_got)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dsmem_fn(x, wm, sm, out_graph, None, None, None)
    out_graph.zero_()
    alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == alloc_before
    assert torch.equal(out_graph.view(torch.uint16), out_ref.view(torch.uint16))

    n_rope = 1024
    wr, sr = _make_mxfp8_weight(n_rope, k, device, seed=1230 + split_k)
    cos_sin = torch.randn((m, 64), generator=gen, dtype=torch.float32).to(device)
    sc_r = torch.empty(
        mxfp8_tc_gemv_workspace_bytes(m, n_rope, split_k) // 4,
        dtype=torch.float32,
        device=device,
    )
    fl_r = torch.zeros(
        mxfp8_tc_gemv_flags_bytes(n_rope, split_k) // 4,
        dtype=torch.uint32,
        device=device,
    )
    or_ref = torch.empty((m, n_rope), dtype=torch.bfloat16, device=device)
    or_got = torch.empty((m, n_rope), dtype=torch.bfloat16, device=device)
    compile_mxfp8_tc_gemv_rope(ordinal, n_rope, k, k, m, split_k, 4, use_dsmem=False)(
        x, wr, sr, or_ref, cos_sin, sc_r, fl_r, None
    )
    compile_mxfp8_tc_gemv_rope(ordinal, n_rope, k, k, m, split_k, 4, use_dsmem=True)(
        x, wr, sr, or_got, cos_sin, None, None, None
    )
    torch.cuda.synchronize(device)
    assert torch.equal(or_got.view(torch.uint16), or_ref.view(torch.uint16))

    # 5. MXFP8 n_per_cta=32 + combined consumer PDL & DSMEM + fail-closed missing scratch/flags
    m32, n32, k32 = 8, 1792, 5120
    x32 = (torch.randn((m32, k32), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    w32, s32 = _make_mxfp8_weight(n32, k32, device, seed=1240 + split_k)
    sc32 = torch.empty(
        mxfp8_tc_gemv_workspace_bytes(m32, n32, split_k) // 4,
        dtype=torch.float32,
        device=device,
    )
    fl32 = torch.zeros(
        mxfp8_tc_gemv_flags_bytes(n32, split_k) // 4, dtype=torch.uint32, device=device
    )
    o32_ref = torch.empty((m32, n32), dtype=torch.bfloat16, device=device)
    o32_got = torch.empty((m32, n32), dtype=torch.bfloat16, device=device)
    ref32 = compile_mxfp8_tc_gemv(
        ordinal, n32, k32, k32, m32, split_k, 4, n_per_cta=32, use_pdl=False, use_dsmem=False
    )
    with pytest.raises(ValueError, match="requires scratch and flags"):
        ref32(x32, w32, s32, o32_ref, None, None, None)
    ref32(x32, w32, s32, o32_ref, sc32, fl32, None)
    compile_mxfp8_tc_gemv(
        ordinal, n32, k32, k32, m32, split_k, 4, n_per_cta=32, use_pdl=True, use_dsmem=True
    )(x32, w32, s32, o32_got, None, None, None)
    torch.cuda.synchronize(device)
    assert torch.equal(o32_got.view(torch.uint16), o32_ref.view(torch.uint16))


@torch.inference_mode()
def test_dsmem_2byte_aligned_bf16_out_and_pdl_sass_ordering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 2B-aligned BF16 out with DSMEM, consistent error text, and PDL+DSMEM SASS."""
    device = _require_sm120()
    ordinal = int(device.index or 0)
    gen = torch.Generator(device="cpu").manual_seed(1300)

    # 1. 2-byte-aligned BF16 output slice with scratch=None/flags=None on DSMEM TC-GEMV.
    m, n, k, sk = 4, 128, 1024, 2
    x = (torch.randn((m, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    wb = (torch.randn((n, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    sc = torch.empty(
        tc_splitk_scratch_bytes(m, n, sk) // 4, dtype=torch.float32, device=device
    )
    fl = torch.zeros(
        tc_splitk_flags_bytes(n, sk) // 4, dtype=torch.uint32, device=device
    )
    out_ref = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    compile_tc_projection(
        ordinal, m, sk, n, k, "bfloat16", use_pdl=False, use_dsmem=False
    )(x, wb, out_ref, scratch=sc, flags=fl)

    backing = torch.empty(m * n + 1, dtype=torch.bfloat16, device=device)
    out_2b = backing[1:].view(m, n)
    assert out_2b.data_ptr() % 4 == 2
    compile_tc_projection(
        ordinal, m, sk, n, k, "bfloat16", use_pdl=True, use_dsmem=True
    )(x, wb, out_2b, scratch=None, flags=None)
    torch.cuda.synchronize(device)
    assert torch.equal(out_2b.view(torch.uint16), out_ref.view(torch.uint16))

    # 2. Consistent error message on MXFP8 fused-RoPE when split_k > 1 without DSMEM.
    wr, sr = _make_mxfp8_weight(128, k, device, seed=1301)
    cs = torch.randn((m, 64), generator=gen, dtype=torch.float32).to(device)
    or_buf = torch.empty((m, 128), dtype=torch.bfloat16, device=device)
    rope_ref = compile_mxfp8_tc_gemv_rope(
        ordinal, 128, k, k, m, sk, 4, use_dsmem=False
    )
    with pytest.raises(
        ValueError, match="split_k > 1 without DSMEM requires scratch and flags buffers"
    ):
        rope_ref(x, wr, sr, or_buf, cs, None, None, None)

    # 3. SASS audit for combined use_pdl=True, use_dsmem=True across all 4 families.
    from .test_sm120_decode_pdl import _extract_em_cuda_cubins, _find_cuobjdump

    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        return

    cache_dir = tmp_path / "dsmem_pdl_sass_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))

    cached_fns = (
        compile_tc_projection,
        compile_dual_tc_projection,
        compile_mxfp8_tc_gemv,
        compile_mxfp8_tc_gemv_rope,
        compile_grouped_woa_tc_gemv,
    )
    clear_compile_cache()
    for fn in cached_fns:
        fn.cache_clear()
    try:
        compile_tc_projection(
            ordinal, 8, 4, 384, 5120, "float32", use_pdl=True, use_dsmem=True
        )
        compile_dual_tc_projection(
            ordinal, 8, 4, 512, 384, 5120, use_pdl=True, use_dsmem=True
        )
        compile_mxfp8_tc_gemv(
            ordinal, 2112, 5120, 5120, 8, 2, 4, use_pdl=True, use_dsmem=True
        )
        compile_mxfp8_tc_gemv_rope(
            ordinal, 1024, 5120, 5120, 8, 2, 4, use_pdl=True, use_dsmem=True
        )
        compile_grouped_woa_tc_gemv(
            ordinal,
            2,
            1024,
            4096,
            8,
            2,
            4,
            fuse_inv_rope=True,
            use_pdl=True,
            use_dsmem=True,
        )
    finally:
        clear_compile_cache()
        for fn in cached_fns:
            fn.cache_clear()

    objs = sorted(cache_dir.rglob("*.o"))
    assert len(objs) >= 5, f"expected >= 5 compiled DSMEM+PDL objects, found {len(objs)}"
    ldg_re = re.compile(r"\b(LDG|UTMALDG|LDGSTS)\b")
    audited = 0
    for obj in objs:
        for cubin in _extract_em_cuda_cubins(obj):
            with tempfile.NamedTemporaryFile(suffix=".cubin") as tf:
                tf.write(cubin)
                tf.flush()
                sass = subprocess.check_output([cuobjdump, "-sass", tf.name], text=True)
            for block in re.split(r"(?=Function\s*:\s*)", sass):
                m_fn = re.search(r"Function\s*:\s*(\S+)", block)
                if not m_fn:
                    continue
                audited += 1
                fname = m_fn.group(1)
                acq_seen = False
                before_acq: list[str] = []
                ldg_const: list[str] = []
                for line in block.splitlines():
                    if "ACQBULK" in line:
                        acq_seen = True
                    if ldg_re.search(line):
                        if not acq_seen:
                            before_acq.append(line.strip())
                        if "CONSTANT" in line:
                            ldg_const.append(line.strip())
                assert acq_seen, f"{fname}: missing ACQBULK in SASS"
                assert not before_acq, (
                    f"{fname}: hoisted {len(before_acq)} LDG(s) above ACQBULK: "
                    f"{before_acq[:3]}"
                )
                assert not ldg_const, (
                    f"{fname}: LDG.E.CONSTANT in PDL+DSMEM SASS: {ldg_const[:3]}"
                )
    assert audited >= 5
