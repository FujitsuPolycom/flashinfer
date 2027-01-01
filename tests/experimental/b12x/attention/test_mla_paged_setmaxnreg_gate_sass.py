"""Regression tests for named-barrier setmaxnreg gating in prefill_mg and forward_paged."""

from __future__ import annotations

import glob
import inspect
from pathlib import Path
import re
import shutil
import struct
import subprocess

import pytest
import torch

from b12x.attention._shared.mla import prefill_mg
from b12x.attention.paged import forward_paged

from ..conftest import require_b12x as require_sm120


def _require_cuda_backend() -> torch.device:
    device = require_sm120()
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    return device


def _extract_embedded_cubins(obj_path: str, out_dir: str) -> list[str]:
    obj = Path(obj_path)
    data = obj.read_bytes()
    cubins: list[str] = []
    pos = 4
    while True:
        idx = data.find(b"\x7fELF\x02\x01\x01", pos)
        if idx < 0:
            break
        if idx + 64 <= len(data):
            e_machine = struct.unpack_from("<H", data, idx + 18)[0]
            if e_machine == 190:
                e_phoff = struct.unpack_from("<Q", data, idx + 32)[0]
                e_shoff = struct.unpack_from("<Q", data, idx + 40)[0]
                e_phentsize = struct.unpack_from("<H", data, idx + 54)[0]
                e_phnum = struct.unpack_from("<H", data, idx + 56)[0]
                e_shentsize = struct.unpack_from("<H", data, idx + 58)[0]
                e_shnum = struct.unpack_from("<H", data, idx + 60)[0]
                size = 64
                if e_shoff and e_shnum:
                    size = max(size, e_shoff + e_shentsize * e_shnum)
                    for s in range(e_shnum):
                        off = idx + e_shoff + s * e_shentsize
                        if off + 40 <= len(data):
                            sh_type = struct.unpack_from("<I", data, off + 4)[0]
                            sh_off, sh_sz = struct.unpack_from("<QQ", data, off + 24)
                            if sh_type != 8:
                                size = max(size, sh_off + sh_sz)
                if e_phoff and e_phnum:
                    size = max(size, e_phoff + e_phentsize * e_phnum)
                    for p in range(e_phnum):
                        off = idx + e_phoff + p * e_phentsize
                        if off + 40 <= len(data):
                            p_off, _, _, p_filesz = struct.unpack_from(
                                "<QQQQ", data, off + 8
                            )
                            size = max(size, p_off + p_filesz)
                end = min(len(data), idx + size)
                cubin_path = Path(out_dir) / f"{obj.name}_{idx}.cubin"
                cubin_path.write_bytes(data[idx:end])
                cubins.append(str(cubin_path))
                pos = max(end, idx + 64)
                continue
        pos = idx + 4
    return cubins


def _assert_gated_setmaxnreg(
    sass: str,
    res: str,
    *,
    barrier_id: int,
    num_threads: int,
    expect_zero_stack: bool = True,
) -> None:
    bar_hex = f"0x{barrier_id:x}"
    thr_hex = f"0x{num_threads:x}"
    dealloc_matches = list(re.finditer(r"USETMAXREG\.DEALLOC\b", sass))
    try_alloc_matches = list(re.finditer(r"USETMAXREG\.TRY_ALLOC\b", sass))
    assert dealloc_matches, "expected producer USETMAXREG.DEALLOC"
    assert try_alloc_matches, "expected consumer USETMAXREG.TRY_ALLOC"

    for m in dealloc_matches:
        post_dealloc_window = sass[m.start() : m.start() + 600]
        assert re.search(
            rf"BAR\.ARV(?:\.\w+)*\s+{bar_hex},\s*{thr_hex}\b",
            post_dealloc_window,
        ), (
            f"producer must arrive on BAR {bar_hex} ({thr_hex} threads) "
            "after USETMAXREG.DEALLOC"
        )

    for m in try_alloc_matches:
        pre_try_window = sass[max(0, m.start() - 600) : m.start()]
        assert re.search(
            rf"BAR\.SYNC(?:\.\w+)*\s+{bar_hex},\s*{thr_hex}\b",
            pre_try_window,
        ), (
            f"consumer must sync on BAR {bar_hex} ({thr_hex} threads) "
            "before every USETMAXREG.TRY_ALLOC"
        )

    m_loc = re.search(r"LOCAL:(\d+)", res)
    assert m_loc is not None and int(m_loc.group(1)) == 0
    if expect_zero_stack:
        m_stk = re.search(r"STACK:(\d+)", res)
        assert m_stk is not None and int(m_stk.group(1)) == 0
        assert not re.search(r"\bLDL(?:\.\w+)*\b", sass)
        assert not re.search(r"\bSTL(?:\.\w+)*\b", sass)


@pytest.mark.cpu_only
def test_prefill_mg_reg_alloc_barrier_contract() -> None:
    bar_id = int(prefill_mg._REG_ALLOC_BARRIER_ID)
    assert 1 <= bar_id <= 15

    src = inspect.getsource(prefill_mg)
    literal_ids = {int(m) for m in re.findall(r"barrier_id\s*=\s*(\d+)\b", src)}
    assert bar_id not in literal_ids
    assert bar_id not in {0, 1, 2, 3}

    body_src = inspect.getsource(prefill_mg.UnifiedPrefillMGKernel._body)
    assert "barrier_id=_REG_ALLOC_BARRIER_ID" in body_src
    assert "number_of_threads=self.block_threads" in body_src
    assert "aligned=False" in body_src
    assert "_barrier_sync_unaligned(" in body_src
    helper_src = inspect.getsource(prefill_mg._barrier_sync_unaligned)
    assert "nvvm.barrier_cta_sync" in helper_src
    assert "aligned=False" in helper_src


@pytest.mark.cpu_only
def test_forward_paged_reg_alloc_barrier_and_q48_contract() -> None:
    bar_id = int(forward_paged._PAGED_REG_ALLOC_BARRIER_ID)
    assert 1 <= bar_id <= 15

    src = inspect.getsource(forward_paged)
    literal_ids = {int(m) for m in re.findall(r"barrier_id\s*=\s*(\d+)\b", src)}
    assert bar_id not in literal_ids
    assert bar_id not in {0, 1}

    paged_src = inspect.getsource(forward_paged.PagedForwardKernel.kernel)
    assert "barrier_id=_PAGED_REG_ALLOC_BARRIER_ID" in paged_src
    assert "number_of_threads=self.launch_num_threads" in paged_src
    assert "aligned=False" in paged_src
    assert "_barrier_sync_unaligned(" in paged_src
    helper_src = inspect.getsource(forward_paged._barrier_sync_unaligned)
    assert "nvvm.barrier_cta_sync" in helper_src
    assert "aligned=False" in helper_src

    q48_src = inspect.getsource(forward_paged.PagedFp8ExtendRawForwardKernel.kernel)
    assert "setmaxregister_increase" not in q48_src
    assert "setmaxregister_decrease" not in q48_src


@pytest.mark.parametrize(
    "case", ["dsv4_fp8_dual", "dsv41_bf16_dual", "dsv41_dual_mxfp8"]
)
def test_prefill_mg_sass_gated_setmaxnreg_and_zero_spill(
    tmp_path, monkeypatch, case: str
) -> None:
    device = _require_cuda_backend()
    if shutil.which("cuobjdump") is None or shutil.which("nvdisasm") is None:
        pytest.skip("cuobjdump and nvdisasm are required for SASS inspection")

    from b12x._lib import compiler as b12x_compiler
    from b12x.attention._shared.contiguous.api import clear_attention_caches
    from b12x.attention._shared.mla.kernel import run_unified_prefill
    from b12x.attention._shared.mla.prefill_mg import run_unified_prefill_mg
    from b12x.attention._shared.mla.traits import ComputeMode, ModelType, ScaleFormat

    cache_dir = tmp_path / "b12x_cache"
    cubin_dir = tmp_path / "cubins"
    cache_dir.mkdir()
    cubin_dir.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))

    clear_attention_caches()
    with b12x_compiler._MEMORY_CACHE_LOCK:
        b12x_compiler._MEMORY_CACHE.clear()

    if case == "dsv4_fp8_dual":
        from tests.experimental.b12x.attention.test_attention_mla_unified_corpus import (
            COMPRESSED_SPARSE_MLA_HEAD_DIM,
            _PAGE_SIZE,
            _SM_SCALE,
            _install_scenario,
            _make_inputs,
        )

        inputs = _make_inputs(
            rows=2,
            heads=16,
            main_width=128,
            extra_width=64,
            per_token=True,
            device=device,
        )
        _install_scenario(inputs, 0)
        out = torch.empty(
            (2, 16, COMPRESSED_SPARSE_MLA_HEAD_DIM), dtype=torch.bfloat16, device=device
        )
        lse = torch.empty((2, 16), dtype=torch.float32, device=device)
        run_unified_prefill(
            q=inputs.q,
            kv_cache=inputs.main_cache,
            topk_indices=inputs.main_indices,
            topk_length=inputs.main_lengths,
            sm_scale=_SM_SCALE,
            page_block_size=_PAGE_SIZE,
            output=out,
            lse_out=lse,
            extra_kv_cache=inputs.extra_cache,
            extra_indices=inputs.extra_indices,
            extra_topk_length=inputs.extra_lengths,
            extra_page_block_size=inputs.extra_page_size,
        )
    else:
        rows, heads = 4, 32
        q = torch.randn((rows, heads, 512), dtype=torch.bfloat16, device=device) * 0.2
        main_cache = torch.zeros((4, 64 * 528), dtype=torch.uint8, device=device)
        extra_cache = torch.zeros((8, 64 * 304), dtype=torch.uint8, device=device)
        main_idx = (
            torch.arange(128, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .expand(rows, 128)
            .contiguous()
        )
        extra_idx = (
            torch.arange(256, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .expand(rows, 256)
            .contiguous()
        )
        main_len = torch.full((rows,), 128, dtype=torch.int32, device=device)
        extra_len = torch.full((rows,), 256, dtype=torch.int32, device=device)
        lse = torch.empty((rows, heads), dtype=torch.float32, device=device)
        if case == "dsv41_bf16_dual":
            out = torch.empty((rows, heads, 512), dtype=torch.bfloat16, device=device)
            run_unified_prefill_mg(
                q=q,
                kv_cache=main_cache,
                topk_indices=main_idx,
                sm_scale=512**-0.5,
                compute_mode=ComputeMode.BF16,
                model_type=ModelType.DSV41,
                scale_format=ScaleFormat.NVFP4_E4M3,
                topk_length=main_len,
                page_block_size=64,
                output=out,
                lse_out=lse,
                extra_kv_cache=extra_cache,
                extra_indices=extra_idx,
                extra_topk_length=extra_len,
                extra_page_block_size=64,
            )
        else:
            mxfp8_vals = torch.empty(
                (4, rows, 8 * 512), dtype=torch.float8_e4m3fn, device=device
            )
            mxfp8_sc = torch.empty(
                (4, 1, 32, 32, 4, 4), dtype=torch.uint8, device=device
            )
            inv_angles = torch.zeros((rows, 64), dtype=torch.float32, device=device)
            run_unified_prefill_mg(
                q=q,
                kv_cache=main_cache,
                topk_indices=main_idx,
                sm_scale=512**-0.5,
                compute_mode=ComputeMode.BF16,
                model_type=ModelType.DSV41,
                scale_format=ScaleFormat.NVFP4_E4M3,
                topk_length=main_len,
                page_block_size=64,
                output=None,
                lse_out=lse,
                extra_kv_cache=extra_cache,
                extra_indices=extra_idx,
                extra_topk_length=extra_len,
                extra_page_block_size=64,
                out_mxfp8_values=mxfp8_vals,
                out_mxfp8_scale_mma=mxfp8_sc,
                inv_rope_angles=inv_angles,
                mxfp8_heads_per_group=8,
            )
    torch.cuda.synchronize(device)

    objs = sorted(glob.glob(str(cache_dir / "**" / "*.o"), recursive=True))
    assert objs, "expected compiled UnifiedPrefillMGKernel object"
    cubins: list[str] = []
    for obj in objs:
        cubins.extend(_extract_embedded_cubins(obj, str(cubin_dir)))
    assert cubins, "expected embedded SM120 cubin"

    for cubin in cubins:
        res = subprocess.check_output(["cuobjdump", "-res-usage", cubin], text=True)
        sass = subprocess.check_output(["nvdisasm", cubin], text=True)
        _assert_gated_setmaxnreg(
            sass,
            res,
            barrier_id=int(prefill_mg._REG_ALLOC_BARRIER_ID),
            num_threads=int(prefill_mg._PREFILL_BLOCK_THREADS),
            expect_zero_stack=True,
        )


@pytest.mark.parametrize(
    "mode,kv_dtype,page_size,pages_per_req,use_cuda_graph,env_overrides,expected_threads",
    [
        (
            "laguna_fp8_b1",
            torch.float8_e4m3fn,
            128,
            64,
            True,
            {},
            160,
        ),
        (
            "laguna_fp8_head_pair",
            torch.float8_e4m3fn,
            128,
            64,
            True,
            {"B12X_PAGED_LAGUNA_HEAD_PAIR_DECODE": "1"},
            288,
        ),
        (
            "minimax_bf16_role",
            torch.bfloat16,
            64,
            16,
            False,
            {"B12X_PAGED_BF16_MINIMAX_ROLE_SPECIALIZED": "1"},
            160,
        ),
    ],
)
@torch.inference_mode()
def test_forward_paged_role_specialized_sass_gated_setmaxnreg_and_parity(
    tmp_path,
    monkeypatch,
    mode: str,
    kv_dtype: torch.dtype,
    page_size: int,
    pages_per_req: int,
    use_cuda_graph: bool,
    env_overrides: dict[str, str],
    expected_threads: int,
) -> None:
    device = _require_cuda_backend()
    if shutil.which("cuobjdump") is None or shutil.which("nvdisasm") is None:
        pytest.skip("cuobjdump and nvdisasm are required for SASS inspection")

    from b12x._lib import compiler as b12x_compiler
    from b12x.attention import paged
    from b12x.attention._shared.contiguous.api import clear_attention_caches
    from b12x.attention.paged.planner import plan_decode_graph_capacity
    from b12x.attention.paged.reference import paged_attention_reference
    from b12x.preparation import PreparationSession, PreparedCall

    cache_dir = tmp_path / "b12x_cache"
    cubin_dir = tmp_path / "cubins"
    cache_dir.mkdir()
    cubin_dir.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    for k, v in env_overrides.items():
        monkeypatch.setenv(k, v)

    clear_attention_caches()
    with b12x_compiler._MEMORY_CACHE_LOCK:
        b12x_compiler._MEMORY_CACHE.clear()

    torch.manual_seed(166)
    batch, q_heads, kv_heads, head_dim = 1, 24, 4, 128
    total_pages = batch * pages_per_req
    q = (
        torch.randn((batch, q_heads, head_dim), dtype=torch.bfloat16, device=device)
        * 0.2
    )
    k = (
        torch.randn(
            (total_pages, page_size, kv_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        * 0.2
    ).to(kv_dtype)
    v = (
        torch.randn(
            (total_pages, page_size, kv_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        * 0.2
    ).to(kv_dtype)
    pt = torch.arange(total_pages, dtype=torch.int32, device=device).view(
        batch, pages_per_req
    )
    cl = torch.full(
        (batch,), pages_per_req * page_size, dtype=torch.int32, device=device
    )
    cu = torch.arange(0, batch + 1, dtype=torch.int32, device=device)
    out = torch.full_like(q, float("nan"))
    desc = (
        torch.ones((batch,), dtype=torch.float32, device=device)
        if kv_dtype == torch.float8_e4m3fn
        else None
    )

    dc = plan_decode_graph_capacity(
        device=device,
        q_dtype=q.dtype,
        kv_dtype=k.dtype,
        num_q_heads=q_heads,
        num_kv_heads=kv_heads,
        head_dim_qk=head_dim,
        head_dim_vo=head_dim,
        page_size=page_size,
        batch=batch,
        max_cache_page_count=pages_per_req,
        window_left=-1,
    )
    caps = paged.Caps(
        device=device,
        mode="decode",
        dtype=q.dtype,
        kv_dtype=k.dtype,
        num_q_heads=q_heads,
        num_kv_heads=kv_heads,
        head_dim_qk=head_dim,
        head_dim_vo=head_dim,
        page_size=page_size,
        max_total_q=batch,
        max_batch=batch,
        max_page_table_width=pages_per_req,
        max_work_items=dc.max_work_items,
        max_partial_rows=dc.max_partial_rows,
        num_cache_pages=total_pages,
        use_cuda_graph=use_cuda_graph,
    )
    arguments = dict(
        q=q,
        k_cache=k,
        v_cache=v,
        output=out,
        page_table=pt,
        cache_seqlens=cl,
        cu_seqlens_q=cu,
    )
    if desc is not None:
        arguments["k_descale"] = desc
        arguments["v_descale"] = desc

    plan = paged.plan(caps, invocation=paged.invocation_from_tensors(caps, **arguments))
    retained = []

    def prepare(state):
        scratch = [
            torch.zeros(spec.shape, dtype=spec.dtype, device=device)
            for spec in state.scratch_plan.scratch_specs()
        ]
        binding = state.bind(scratch=scratch, **arguments)
        retained[:] = [scratch, binding]
        return PreparedCall(run=lambda: state.run(binding), owners=(scratch, binding))

    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        result = session.prepare((plan.request(name=mode, prepare_call=prepare),))
    plan = result.plans[mode]
    paged.run(binding=paged.bind(plan, scratch=retained[0], **arguments), plan=plan)
    torch.cuda.synchronize(device)
    result.close()

    ref, _ = paged_attention_reference(
        q,
        k,
        v,
        pt,
        cl,
        cu,
        k_descale=desc,
        v_descale=desc,
        causal=True,
        window_left=-1,
    )
    assert torch.isfinite(out).all()
    atol = 2.5e-2 if kv_dtype == torch.float8_e4m3fn else 5e-3
    rtol = 2.5e-2 if kv_dtype == torch.float8_e4m3fn else 2e-2
    torch.testing.assert_close(out.float(), ref.float(), atol=atol, rtol=rtol)

    objs = sorted(glob.glob(str(cache_dir / "**" / "*.o"), recursive=True))
    assert objs, f"expected compiled objects for {mode}"
    cubins: list[str] = []
    for obj in objs:
        cubins.extend(_extract_embedded_cubins(obj, str(cubin_dir)))
    assert cubins, f"expected embedded cubins for {mode}"

    found_forward = False
    for cubin in cubins:
        res = subprocess.check_output(["cuobjdump", "-res-usage", cubin], text=True)
        if "PagedForwardKernel" not in res:
            continue
        found_forward = True
        sass = subprocess.check_output(["nvdisasm", cubin], text=True)
        _assert_gated_setmaxnreg(
            sass,
            res,
            barrier_id=int(forward_paged._PAGED_REG_ALLOC_BARRIER_ID),
            num_threads=expected_threads,
            expect_zero_stack=(mode != "minimax_bf16_role"),
        )
    assert found_forward, f"expected PagedForwardKernel cubin for {mode}"


@pytest.mark.parametrize("head_dim", [128, 256])
@torch.inference_mode()
def test_paged_fp8_extend_q48_no_unpaired_setmaxnreg_and_parity(
    tmp_path, monkeypatch, head_dim: int
) -> None:
    device = _require_cuda_backend()
    if shutil.which("cuobjdump") is None or shutil.which("nvdisasm") is None:
        pytest.skip("cuobjdump and nvdisasm are required for SASS inspection")

    import cutlass
    from b12x._lib import compiler as b12x_compiler
    from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
    from b12x._lib.utils.device import current_cuda_stream
    from b12x.attention._shared.contiguous.api import clear_attention_caches
    from b12x.attention.paged._forward import _to_kernel_tensor
    from b12x.attention.paged.forward_paged import PagedFp8ExtendRawForwardKernel
    from b12x.attention.paged.reference import paged_attention_reference

    cache_dir = tmp_path / "b12x_cache"
    cubin_dir = tmp_path / "cubins"
    cache_dir.mkdir()
    cubin_dir.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))

    clear_attention_caches()
    with b12x_compiler._MEMORY_CACHE_LOCK:
        b12x_compiler._MEMORY_CACHE.clear()

    torch.manual_seed(1660 + head_dim)
    q_len, q_heads, kv_heads, page_size, num_pages = 6, 8, 2, 64, 4
    q = (
        torch.randn((q_len, q_heads, head_dim), dtype=torch.bfloat16, device=device)
        * 0.2
    )
    k = (
        torch.randn(
            (num_pages, page_size, kv_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        * 0.2
    ).to(torch.float8_e4m3fn)
    v = (
        torch.randn(
            (num_pages, page_size, kv_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        * 0.2
    ).to(torch.float8_e4m3fn)
    pt = torch.arange(num_pages, dtype=torch.int32, device=device).view(1, num_pages)
    cl = torch.tensor([128], dtype=torch.int32, device=device)
    cu = torch.tensor([0, q_len], dtype=torch.int32, device=device)
    req_idx = torch.zeros(1, dtype=torch.int32, device=device)
    qo_idx = torch.zeros(1, dtype=torch.int32, device=device)
    kv_idx = torch.zeros(1, dtype=torch.int32, device=device)
    o_indptr = torch.tensor([0, q_len], dtype=torch.int32, device=device)
    chunk_sz = torch.tensor([128], dtype=torch.int32, device=device)
    valid = torch.ones(1, dtype=torch.int32, device=device)
    out = torch.full(
        (q_len, q_heads, head_dim), float("nan"), dtype=torch.bfloat16, device=device
    )
    lse = torch.full((q_heads, q_len), float("nan"), dtype=torch.float32, device=device)
    desc = torch.ones((1, kv_heads), dtype=torch.float32, device=device)

    kernel = PagedFp8ExtendRawForwardKernel(
        split_kv=False, cta_tile_q=48, head_dim=head_dim, page_size=page_size
    )
    kargs = (
        _to_kernel_tensor(q, cutlass.BFloat16),
        _to_kernel_tensor(k.view(torch.uint8), cutlass.Uint8),
        _to_kernel_tensor(v.view(torch.uint8), cutlass.Uint8),
        _to_kernel_tensor(pt, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(cl, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(cu, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(req_idx, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(qo_idx, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(kv_idx, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(o_indptr, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(chunk_sz, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(valid, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(out, cutlass.BFloat16),
        _to_kernel_tensor(lse, cutlass.Float32),
        _to_kernel_tensor(desc, cutlass.Float32),
        _to_kernel_tensor(desc, cutlass.Float32),
        current_cuda_stream(),
    )
    spec = KernelCompileSpec.from_facts(
        "test.paged.fp8_extend_q48.no_setmaxnreg", 1, ("head_dim", head_dim)
    )
    compiled = b12x_compile(kernel, *kargs, compile_spec=spec)
    compiled(*kargs)
    torch.cuda.synchronize(device)

    ref, _ = paged_attention_reference(
        q, k, v, pt, cl, cu, k_descale=desc, v_descale=desc, causal=True
    )
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), ref.float(), atol=2.5e-2, rtol=2.5e-2)

    objs = sorted(glob.glob(str(cache_dir / "**" / "*.o"), recursive=True))
    assert objs
    cubins: list[str] = []
    for obj in objs:
        cubins.extend(_extract_embedded_cubins(obj, str(cubin_dir)))
    assert cubins
    for cubin in cubins:
        res = subprocess.check_output(["cuobjdump", "-res-usage", cubin], text=True)
        sass = subprocess.check_output(["nvdisasm", cubin], text=True)
        assert "USETMAXREG" not in sass
        m_stk = re.search(r"STACK:(\d+)", res)
        m_loc = re.search(r"LOCAL:(\d+)", res)
        assert m_stk is not None and int(m_stk.group(1)) == 0
        assert m_loc is not None and int(m_loc.group(1)) == 0
        assert not re.search(r"\bLDL(?:\.\w+)*\b", sass)
        assert not re.search(r"\bSTL(?:\.\w+)*\b", sass)
