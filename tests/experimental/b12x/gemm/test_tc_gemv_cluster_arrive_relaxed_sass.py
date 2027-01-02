"""Multi-arch SASS and CUDA guards for relaxed exit-drain cluster_arrive in TC-GEMVs.

In DSMEM split-K TC-GEMV kernels, the first cluster barrier publishes each CTA's
SMEM partials before ``k_split == 0`` reads peer DSMEM via ``ld.shared::cluster``
and therefore keeps full release ``cluster_arrive()`` (``MEMBAR.ALL.GPU; ERRBAR;
CGAERRBAR; UCGABAR_ARV``).  The second cluster barrier is a pure exit-drain gate
keeping peer SMEM alive until ``k_split == 0`` completes its synchronous DSMEM
reads and writes global output; no DSMEM writes occur after the first barrier and
all CTAs exit immediately after ``cluster_wait()``.  Using
``cluster_arrive_relaxed()`` at the exit drain lowers to bare ``UCGABAR_ARV``
without ``MEMBAR.ALL.GPU; ERRBAR; CGAERRBAR`` across ``sm_120a``, ``sm_121a``,
and ``sm_103a``.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import cuda.bindings.driver as cuda
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32
import pytest
import torch

from b12x._lib.utils.pointers import make_ptr
from b12x.gemm.bf16_gemv._dual_tc import (
    DualBf16TCGemvKernel,
    compile_dual_tc_projection,
)
from b12x.gemm.bf16_gemv._tensor_core import (
    TensorCoreGemvKernel,
    compile_tc_projection,
)
from b12x.gemm.blockscaled._mxfp8_tc_gemv import MXFP8MultiRowTCGemvKernel
from b12x.gemm.blockscaled._nrv2_tc_gemv import NRV2MultiRowTCGemvKernel
from b12x.gemm.blockscaled._nrv3_tc_gemv import NRV3MultiRowTCGemvKernel
from b12x.gemm.blockscaled._nvfp4_tc_gemv import NVFP4MultiRowTCGemvKernel

_INST_RE = re.compile(r"/\*\s*[0-9a-fA-F]+\s*\*/\s+(.+?)\s*;")
_STACK_RE = re.compile(r"STACK:(\d+)")
_LOCAL_RE = re.compile(r"LOCAL:(\d+)")


def _require_sass_tools() -> tuple[str, str]:
    nvdisasm = shutil.which("nvdisasm")
    cuobjdump = shutil.which("cuobjdump")
    if nvdisasm is None or cuobjdump is None:
        pytest.skip("nvdisasm and cuobjdump are required for SASS verification")
    return nvdisasm, cuobjdump


def _disassemble_cubin(nvdisasm: str, cubin_path: Path) -> str:
    return subprocess.check_output(
        [nvdisasm, str(cubin_path)],
        text=True,
        stderr=subprocess.DEVNULL,
    )


def _dump_resource_usage(cuobjdump: str, cubin_path: Path) -> tuple[int, int]:
    out = subprocess.check_output(
        [cuobjdump, "--dump-resource-usage", str(cubin_path)],
        text=True,
        stderr=subprocess.STDOUT,
    )
    stk = max((int(m.group(1)) for m in _STACK_RE.finditer(out)), default=0)
    loc = max((int(m.group(1)) for m in _LOCAL_RE.finditer(out)), default=0)
    return stk, loc


def _compile_dsmem_tc_gemv(kind: str, *, arch: str, dump_dir: Path) -> Path:
    opts = f"--gpu-arch {arch} --keep-cubin --dump-dir {dump_dir}"
    p_bf16 = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
    p_u8 = make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16)
    p_f32_16 = make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16)
    p_f32_4 = make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4)
    p_u32 = make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
    stream = cuda.CUstream(0)

    if kind == "bf16_tc_gemv":
        kernel = TensorCoreGemvKernel(
            256,
            1024,
            max_rows=8,
            split_k=4,
            has_alpha=False,
            use_pdl=False,
            use_dsmem=True,
            has_bias=False,
            w_aligned32=False,
        )
        cute.compile(
            kernel,
            p_bf16,
            p_bf16,
            p_bf16,
            p_bf16,
            p_f32_16,
            p_u32,
            Int32(1),
            Int64(1024),
            Int64(1024),
            Int64(256),
            Float32(1.0),
            stream,
            options=opts,
        )
    elif kind == "dual_bf16_tc_gemv":
        kernel = DualBf16TCGemvKernel(
            256,
            128,
            1024,
            max_rows=8,
            split_k=4,
            use_pdl=False,
            use_dsmem=True,
            out_a_fp32=False,
            w_aligned32=False,
        )
        cute.compile(
            kernel,
            p_bf16,
            p_bf16,
            p_bf16,
            p_bf16,
            p_f32_4,
            p_f32_16,
            p_u32,
            Int32(1),
            Int64(1024),
            Int64(1024),
            Int64(1024),
            Int64(256),
            Int64(128),
            stream,
            options=opts,
        )
    elif kind in ("nvfp4_tc_gemv_nwarp", "nvfp4_tc_gemv_kwarp"):
        n_per_cta = 64 if kind.endswith("nwarp") else 16
        warps = 4 if n_per_cta == 64 else 2
        kernel = NVFP4MultiRowTCGemvKernel(
            256,
            1024,
            1024,
            1,
            split_k=4,
            warps=warps,
            n_per_cta=n_per_cta,
            alpha_reciprocal=False,
            use_pdl=False,
            use_dsmem=True,
            recipe="nvfp4",
        )
        cute.compile(
            kernel,
            p_bf16,
            p_u8,
            p_u8,
            p_f32_4,
            p_bf16,
            p_f32_16,
            p_u32,
            Int32(1),
            Int64(1024),
            stream,
            options=opts,
        )
    elif kind == "mxfp8_tc_gemv":
        kernel = MXFP8MultiRowTCGemvKernel(
            256,
            1024,
            1024,
            1,
            split_k=4,
            warps=2,
            n_per_cta=16,
            use_pdl=False,
            rhs_prefetch_ready=False,
            use_dsmem=True,
        )
        cute.compile(
            kernel,
            p_bf16,
            p_u8,
            p_u8,
            p_bf16,
            p_f32_16,
            p_u32,
            Int32(1),
            Int64(1024),
            stream,
            options=opts,
        )
    elif kind == "nrv2_tc_gemv":
        kernel = NRV2MultiRowTCGemvKernel(
            256,
            1024,
            1,
            tile_n=16,
            split_k=4,
            warps_k=1,
            x_aligned32=False,
            source_contiguous=True,
            group_size=128,
            has_global_scale=False,
            use_dsmem=True,
        )
        cute.compile(
            kernel,
            p_bf16,
            p_u8,
            p_u8,
            p_bf16,
            p_f32_16,
            p_u32,
            p_f32_4,
            Int32(1),
            Int64(1024),
            stream,
            options=opts,
        )
    elif kind == "nrv3_tc_gemv":
        kernel = NRV3MultiRowTCGemvKernel(
            256,
            1024,
            1,
            tile_n=16,
            split_k=4,
            warps_k=1,
            x_aligned32=False,
            source_contiguous=True,
            group_size=128,
            has_global_scale=False,
            use_dsmem=True,
        )
        cute.compile(
            kernel,
            p_bf16,
            p_u8,
            p_u8,
            p_bf16,
            p_f32_16,
            p_u32,
            p_f32_4,
            Int32(1),
            Int64(1024),
            stream,
            options=opts,
        )
    else:
        raise ValueError(f"Unknown kernel kind: {kind}")

    cubins = list(dump_dir.glob("*.cubin"))
    assert cubins, f"Expected compiled cubin for {kind} ({arch}) in {dump_dir}"
    return cubins[0]


@pytest.mark.parametrize("arch", ["sm_120a", "sm_121a", "sm_103a"])
@pytest.mark.parametrize(
    "kind",
    [
        "bf16_tc_gemv",
        "dual_bf16_tc_gemv",
        "nvfp4_tc_gemv_nwarp",
        "nvfp4_tc_gemv_kwarp",
        "mxfp8_tc_gemv",
        "nrv2_tc_gemv",
        "nrv3_tc_gemv",
    ],
)
def test_tc_gemv_dsmem_exit_drain_uses_relaxed_cluster_arrive_sass(
    kind: str, arch: str, tmp_path: Path
) -> None:
    nvdisasm, cuobjdump = _require_sass_tools()
    cubin = _compile_dsmem_tc_gemv(kind, arch=arch, dump_dir=tmp_path)
    stk, loc = _dump_resource_usage(cuobjdump, cubin)
    assert stk == 0 and loc == 0, (
        f"Unexpected stack/local spill for {kind} on {arch}: STK={stk}, LOC={loc}"
    )

    disasm = _disassemble_cubin(nvdisasm, cubin)
    insts = [m.group(1) for line in disasm.splitlines() if (m := _INST_RE.search(line))]

    arv_idxs = [i for i, x in enumerate(insts) if "UCGABAR_ARV" in x]
    wait_idxs = [i for i, x in enumerate(insts) if "UCGABAR_WAIT" in x]
    assert len(arv_idxs) == 2 and len(wait_idxs) == 2, (
        f"Expected 2 UCGABAR_ARV and 2 UCGABAR_WAIT for {kind} on {arch}, "
        f"got arv={arv_idxs}, wait={wait_idxs}"
    )
    arv0, arv1 = arv_idxs
    wait0, wait1 = wait_idxs
    assert arv0 < wait0 < arv1 < wait1, (
        f"Expected arv0 < wait0 < arv1 < wait1 for {kind} on {arch}, "
        f"got {arv0}, {wait0}, {arv1}, {wait1}"
    )

    # Barrier 1 (producer publish before peer DSMEM loads) MUST stay non-relaxed.
    pre_arv0 = insts[max(0, arv0 - 12) : arv0]
    assert any("MEMBAR.ALL.GPU" in x for x in pre_arv0), (
        f"Producer cluster_arrive lost MEMBAR.ALL.GPU for {kind} on {arch}:\n"
        + "\n".join(pre_arv0)
    )
    assert any(re.search(r"\bERRBAR\b", x) for x in pre_arv0), (
        f"Producer cluster_arrive lost ERRBAR for {kind} on {arch}:\n"
        + "\n".join(pre_arv0)
    )
    assert any("CGAERRBAR" in x for x in pre_arv0), (
        f"Producer cluster_arrive lost CGAERRBAR for {kind} on {arch}:\n"
        + "\n".join(pre_arv0)
    )

    # Barrier 2 (exit drain after k_split==0 DSMEM reads) MUST be relaxed (no GPU membar/errbar).
    between_wait0_and_arv1 = insts[wait0 + 1 : arv1]
    assert not any("MEMBAR.ALL.GPU" in x for x in between_wait0_and_arv1), (
        f"Exit-drain cluster_arrive emitted MEMBAR.ALL.GPU for {kind} on {arch}:\n"
        + "\n".join(between_wait0_and_arv1)
    )
    assert not any(re.search(r"\bERRBAR\b", x) for x in between_wait0_and_arv1), (
        f"Exit-drain cluster_arrive emitted ERRBAR for {kind} on {arch}:\n"
        + "\n".join(between_wait0_and_arv1)
    )
    assert not any("CGAERRBAR" in x for x in between_wait0_and_arv1), (
        f"Exit-drain cluster_arrive emitted CGAERRBAR for {kind} on {arch}:\n"
        + "\n".join(between_wait0_and_arv1)
    )
    # Confirm DSMEM loads happen strictly before the exit-drain UCGABAR_ARV
    # (mapa.shared::cluster + ld.shared::cluster.v4.f32 lowers to LD.E.128).
    assert any("LD.E.128" in x or "LDS.128" in x for x in between_wait0_and_arv1), (
        f"Expected DSMEM LD.E.128 reads between wait0 and exit arv1 for {kind} on {arch}"
    )
    assert not any("LD.E.128" in x for x in insts[arv1 + 1 :]), (
        f"Unexpected DSMEM LD.E.128 read after exit-drain UCGABAR_ARV for {kind} on {arch}"
    )


def test_dsmem_relaxed_exit_drain_cuda_graph_stress_gpu() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    device = torch.device("cuda:0")
    major, _ = torch.cuda.get_device_capability(device)
    if major < 9:
        pytest.skip("DSMEM clusters require SM90+")
    torch.cuda.set_device(device)

    gen = torch.Generator(device=device).manual_seed(181)
    rows, n, k = 8, 256, 4096
    x = torch.randn(rows, k, dtype=torch.bfloat16, device=device, generator=gen) * 0.25
    w = torch.randn(n, k, dtype=torch.bfloat16, device=device, generator=gen) * 0.25
    out = torch.empty(rows, n, dtype=torch.bfloat16, device=device)

    # Warm up DSMEM path, then replay 64 iterations inside a CUDA graph.
    tc_run = compile_tc_projection(
        0, rows, 4, n, k, "bfloat16", use_pdl=False, use_dsmem=True
    )
    assert getattr(tc_run, "use_dsmem", False), "Expected DSMEM launcher"
    tc_run(x, w, out)
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        tc_run(x, w, out)

    for step in range(64):
        x.normal_(mean=0.0, std=0.25, generator=gen)
        out.zero_()
        graph.replay()
        torch.cuda.synchronize(device)
        ref = (x.float() @ w.float().T).to(torch.bfloat16)
        torch.testing.assert_close(
            out,
            ref,
            rtol=2e-2,
            atol=2e-2,
            msg=f"TensorCoreGemvKernel DSMEM mismatch at graph step {step}",
        )

    # Also stress DualBf16TCGemvKernel with DSMEM exit drain.
    w_b = torch.randn(128, k, dtype=torch.bfloat16, device=device, generator=gen) * 0.25
    out_a = torch.empty(rows, n, dtype=torch.bfloat16, device=device)
    out_b = torch.empty(rows, 128, dtype=torch.float32, device=device)
    dual_run = compile_dual_tc_projection(
        0, rows, 4, n, 128, k, use_pdl=False, use_dsmem=True
    )
    assert getattr(dual_run, "use_dsmem", False), "Expected dual DSMEM launcher"
    dual_run(x, w, w_b, out_a, out_b)
    torch.cuda.synchronize(device)

    graph2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph2):
        dual_run(x, w, w_b, out_a, out_b)
    for step in range(32):
        x.normal_(mean=0.0, std=0.25, generator=gen)
        out_a.zero_()
        out_b.zero_()
        graph2.replay()
        torch.cuda.synchronize(device)
        ref_a = (x.float() @ w.float().T).to(torch.bfloat16)
        ref_b = x.float() @ w_b.float().T
        torch.testing.assert_close(out_a, ref_a, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(out_b, ref_b, rtol=1e-2, atol=1e-2)
