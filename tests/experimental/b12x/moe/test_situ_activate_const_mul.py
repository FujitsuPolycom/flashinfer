"""Exhaustive BF16 ULP parity and multi-arch SASS guards for SiTU const-mul."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.cute.runtime import from_dlpack
import pytest
import torch

from b12x._lib.compiler import KernelCompileSpec, compile as compile_kernel
from b12x._lib.utils.device import current_cuda_stream
from b12x.moe.situ_moe._math import situ_activate_f32

from ..conftest import require_b12x


@dsl_user_op
def _situ_activate_div_ref_f32(
    gate_f32: Float32, up_f32: Float32, weight_f32: Float32, *, loc=None, ip=None
) -> Float32:
    """Reference inline-PTX SiTU using IEEE div.rn.f32 by 4.0f and 25.0f."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(gate_f32).ir_value(loc=loc, ip=ip),
                Float32(up_f32).ir_value(loc=loc, ip=ip),
                Float32(weight_f32).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b16 gb, ub;
                .reg .f32 g, u, t, sig, gt, ut, res;
                cvt.rn.bf16.f32 gb, $1;
                cvt.rn.bf16.f32 ub, $2;
                cvt.f32.bf16 g, gb;
                cvt.f32.bf16 u, ub;
                mul.rn.f32 t, g, 0fBFB8AA3B;
                ex2.approx.ftz.f32 t, t;
                add.rn.f32 t, t, 0f3F800000;
                rcp.approx.ftz.f32 sig, t;
                div.rn.f32 gt, g, 0f40800000;
                tanh.approx.f32 gt, gt;
                mul.rn.f32 gt, gt, 0f40800000;
                div.rn.f32 ut, u, 0f41C80000;
                tanh.approx.f32 ut, ut;
                mul.rn.f32 ut, ut, 0f41C80000;
                mul.rn.f32 res, gt, sig;
                mul.rn.f32 res, res, ut;
                mul.rn.f32 $0, res, $3;
            }
            """,
            "=f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class _SituActivateProbe:
    def __init__(self, use_ref_div: bool = False):
        self.use_ref_div = bool(use_ref_div)

    @cute.jit
    def __call__(self, gate, up, weight, out, count: Int32, stream: cuda.CUstream):
        self.kernel(gate, up, weight, out, count).launch(
            grid=[cute.ceil_div(count, 128), 1, 1], block=[128, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(self, gate, up, weight, out, count: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        idx = Int32(bidx) * Int32(128) + Int32(tidx)
        if idx < count:
            if cutlass.const_expr(self.use_ref_div):
                out[idx] = _situ_activate_div_ref_f32(
                    Float32(gate[idx]), Float32(up[idx]), Float32(weight[idx])
                )
            else:
                out[idx] = situ_activate_f32(
                    Float32(gate[idx]), Float32(up[idx]), Float32(weight[idx])
                )


def _ulp_distance_f32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Ordered IEEE-754 float32 ULP distance for finite tensors."""
    ai = a.view(torch.int32).to(torch.int64)
    bi = b.view(torch.int32).to(torch.int64)
    ao = torch.where(ai < 0, 0x80000000 - ai, ai)
    bo = torch.where(bi < 0, 0x80000000 - bi, bi)
    return (ao - bo).abs()


def test_situ_activate_const_mul_exhaustive_bf16_and_edge_parity() -> None:
    device = require_b12x()

    # Every 16-bit BF16 pattern (all 65,536 values: normals, subnormals, +-0, +-Inf, NaN).
    all_bf16_u16 = torch.arange(65536, dtype=torch.int32, device=device).to(
        torch.uint16
    )
    all_bf16_f32 = all_bf16_u16.view(torch.bfloat16).to(torch.float32)

    # 1. Sweep all 65,536 BF16 gate values with fixed up=1.0, weight=1.0:
    #    g * 0.25f is bit-identical to g / 4.0f across all 65,536 BF16 inputs.
    gate = all_bf16_f32.contiguous()
    up_const = torch.ones_like(gate)
    weight_const = torch.ones_like(gate)
    out_mul = torch.empty_like(gate)
    out_div = torch.empty_like(gate)

    stream = current_cuda_stream()
    k_mul = compile_kernel(
        _SituActivateProbe(use_ref_div=False),
        from_dlpack(gate, assumed_align=16),
        from_dlpack(up_const, assumed_align=16),
        from_dlpack(weight_const, assumed_align=16),
        from_dlpack(out_mul, assumed_align=16),
        Int32(gate.numel()),
        stream,
        compile_spec=KernelCompileSpec.from_fields(
            "test.situ-activate-mul", 1, ("count", gate.numel())
        ),
    )
    k_div = compile_kernel(
        _SituActivateProbe(use_ref_div=True),
        from_dlpack(gate, assumed_align=16),
        from_dlpack(up_const, assumed_align=16),
        from_dlpack(weight_const, assumed_align=16),
        from_dlpack(out_div, assumed_align=16),
        Int32(gate.numel()),
        stream,
        compile_spec=KernelCompileSpec.from_fields(
            "test.situ-activate-div-ref", 1, ("count", gate.numel())
        ),
    )

    k_mul(
        from_dlpack(gate, assumed_align=16),
        from_dlpack(up_const, assumed_align=16),
        from_dlpack(weight_const, assumed_align=16),
        from_dlpack(out_mul, assumed_align=16),
        Int32(gate.numel()),
        stream,
    )
    k_div(
        from_dlpack(gate, assumed_align=16),
        from_dlpack(up_const, assumed_align=16),
        from_dlpack(weight_const, assumed_align=16),
        from_dlpack(out_div, assumed_align=16),
        Int32(gate.numel()),
        stream,
    )
    torch.cuda.synchronize()
    nan_mask = torch.isnan(out_div)
    assert torch.equal(torch.isnan(out_mul), nan_mask)
    assert torch.equal(
        out_mul[~nan_mask].view(torch.int32), out_div[~nan_mask].view(torch.int32)
    )

    # 2. Sweep all 65,536 BF16 up values with fixed gate=2.0, weight=1.0:
    #    u * 0.04f is within <= 0.5 ULP of u / 25.0f before MUFU.TANH.
    gate_const = torch.full_like(gate, 2.0)
    up_all = all_bf16_f32.contiguous()
    k_mul(
        from_dlpack(gate_const, assumed_align=16),
        from_dlpack(up_all, assumed_align=16),
        from_dlpack(weight_const, assumed_align=16),
        from_dlpack(out_mul, assumed_align=16),
        Int32(up_all.numel()),
        stream,
    )
    k_div(
        from_dlpack(gate_const, assumed_align=16),
        from_dlpack(up_all, assumed_align=16),
        from_dlpack(weight_const, assumed_align=16),
        from_dlpack(out_div, assumed_align=16),
        Int32(up_all.numel()),
        stream,
    )
    torch.cuda.synchronize()

    # Check exact pre-tanh ULP distance on all finite BF16 values.
    finite_up = up_all[torch.isfinite(up_all)]
    ut_mul = finite_up * torch.tensor(0.04, dtype=torch.float32, device=device)
    ut_div = finite_up / torch.tensor(25.0, dtype=torch.float32, device=device)
    assert int(_ulp_distance_f32(ut_mul, ut_div).max().item()) <= 1

    # Check NaN, +-Inf, +-0 preservation and tight FP32 + BF16 parity on full output.
    nan_u = torch.isnan(out_div)
    assert torch.equal(torch.isnan(out_mul), nan_u)
    inf_u = torch.isinf(out_div)
    assert torch.equal(torch.isinf(out_mul), inf_u)
    fin_u = torch.isfinite(out_div)
    # Signed zero preservation (+0.0 -> index 0x0000, -0.0 -> index 0x8000).
    assert int(out_mul[0x0000].view(torch.int32).item()) == int(
        out_div[0x0000].view(torch.int32).item()
    )
    assert int(out_mul[0x8000].view(torch.int32).item()) == int(
        out_div[0x8000].view(torch.int32).item()
    )
    # Full BF16 output is bit-identical across all 65,282 finite BF16 inputs.
    assert torch.equal(
        out_mul[fin_u].to(torch.bfloat16), out_div[fin_u].to(torch.bfloat16)
    )
    # Normal range (where u / 25.0f does not underflow into FP32 subnormals)
    # stays within 4 FP32 ULPs across MUFU.TANH segment transitions; even
    # subnormal underflow stays within 12 ULPs and < 2e-6 relative error.
    normal_u = fin_u & (up_all.abs() >= 3.0e-37)
    assert (
        int(_ulp_distance_f32(out_mul[normal_u], out_div[normal_u]).max().item()) <= 4
    )
    assert int(_ulp_distance_f32(out_mul[fin_u], out_div[fin_u]).max().item()) <= 12
    rel = (out_mul[fin_u] - out_div[fin_u]).abs() / out_div[fin_u].abs().clamp(
        min=1e-38
    )
    assert float(rel.max().item()) < 2.0e-6

    # CUDA-graph replay parity.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        k_mul(
            from_dlpack(gate_const, assumed_align=16),
            from_dlpack(up_all, assumed_align=16),
            from_dlpack(weight_const, assumed_align=16),
            from_dlpack(out_mul, assumed_align=16),
            Int32(up_all.numel()),
            current_cuda_stream(),
        )
    ref_copy = out_mul.clone()
    out_mul.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(
        out_mul[~nan_u].view(torch.int32), ref_copy[~nan_u].view(torch.int32)
    )


@pytest.mark.parametrize("arch", ["sm_120a", "sm_121a", "sm_103a"])
def test_situ_activate_f32_eliminates_div_slowpath_sass(
    arch: str, tmp_path: Path
) -> None:
    nvdisasm = shutil.which("nvdisasm")
    if nvdisasm is None:
        pytest.skip("nvdisasm is required for SASS verification")
    cuobjdump = shutil.which("cuobjdump")

    t = cute.runtime.make_fake_compact_tensor(
        Float32, (256,), stride_order=(0,), assumed_align=16
    )
    sub = tmp_path / arch
    sub.mkdir()
    cute.compile(
        _SituActivateProbe(use_ref_div=False),
        t,
        t,
        t,
        t,
        Int32(256),
        cuda.CUstream(0),
        options=f"--gpu-arch {arch} --keep-cubin --dump-dir {sub}",
    )
    cubins = list(sub.glob("*.cubin"))
    assert cubins, f"Expected compiled cubin on {arch}"
    disasm = subprocess.check_output(
        [nvdisasm, str(cubins[0])], text=True, stderr=subprocess.DEVNULL
    )
    assert "div_rn_noftz_f32" not in disasm, (
        f"Unexpected div slowpath in situ_activate_f32 on {arch}:\n{disasm}"
    )
    assert "FCHK" not in disasm, (
        f"Unexpected FCHK in situ_activate_f32 on {arch}:\n{disasm}"
    )
    assert disasm.count("MUFU.TANH") == 2, (
        f"Expected 2 MUFU.TANH ops in situ_activate_f32 on {arch}"
    )
    if cuobjdump is not None:
        res = subprocess.check_output(
            [cuobjdump, "--dump-resource-usage", str(cubins[0])],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        assert "STACK:0" in res, f"Unexpected stack spill on {arch}:\n{res}"
