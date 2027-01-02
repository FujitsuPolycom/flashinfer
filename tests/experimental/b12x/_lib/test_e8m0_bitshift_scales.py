"""Exhaustive bit-exact parity and multi-arch SASS guards for E8M0 scale shifts.

Verifies that ``cvt_e8m0_to_f32``, ``cvt_e8m0x4_to_f32x4``, and
``ue8m0_to_output_scale`` match all 256 E8M0 byte values bit-for-bit without
emitting ``MUFU.EX2`` SFU wrappers, and that ``pow2_ceil_ue8m0`` matches
``pow2_ceil_ue8m0_torch`` across IEEE-754 edge values without ``MUFU.LG2``.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cuda.bindings.driver as cuda
import cutlass.cute as cute
from cutlass import Float32, Int32, Uint32
from cutlass.cute.runtime import from_dlpack
import pytest
import torch

from b12x._lib.compiler import KernelCompileSpec, compile as compile_kernel
from b12x._lib.intrinsics.conversion import (
    cvt_e8m0_to_f32,
    cvt_e8m0x4_to_f32x4,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.reference import pow2_ceil_ue8m0_torch
from b12x._lib.utils.device import current_cuda_stream

from ..conftest import require_b12x


class _E8M0ScalarProbe:
    @cute.jit
    def __call__(self, src, out_fwd, out_inv, count: Int32, stream: cuda.CUstream):
        self.kernel(src, out_fwd, out_inv, count).launch(
            grid=[cute.ceil_div(count, 128), 1, 1], block=[128, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(self, src, out_fwd, out_inv, count: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        idx = Int32(bidx) * Int32(128) + Int32(tidx)
        if idx < count:
            u = Uint32(src[idx])
            out_fwd[idx] = cvt_e8m0_to_f32(u)
            out_inv[idx] = ue8m0_to_output_scale(u)


class _E8M0X4Probe:
    @cute.jit
    def __call__(self, src, out_f32, count: Int32, stream: cuda.CUstream):
        self.kernel(src, out_f32, count).launch(
            grid=[cute.ceil_div(count, 128), 1, 1], block=[128, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(self, src, out_f32, count: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        idx = Int32(bidx) * Int32(128) + Int32(tidx)
        if idx < count:
            f0, f1, f2, f3 = cvt_e8m0x4_to_f32x4(Uint32(src[idx]))
            out_f32[idx, 0] = f0
            out_f32[idx, 1] = f1
            out_f32[idx, 2] = f2
            out_f32[idx, 3] = f3


class _Pow2CeilProbe:
    @cute.jit
    def __call__(self, src, out_f32, out_byte, count: Int32, stream: cuda.CUstream):
        self.kernel(src, out_f32, out_byte, count).launch(
            grid=[cute.ceil_div(count, 128), 1, 1], block=[128, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(self, src, out_f32, out_byte, count: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        idx = Int32(bidx) * Int32(128) + Int32(tidx)
        if idx < count:
            rounded, byte = pow2_ceil_ue8m0(Float32(src[idx]))
            out_f32[idx] = rounded
            out_byte[idx] = byte


def _expected_cvt_e8m0_bits(byte_vals: torch.Tensor) -> torch.Tensor:
    b = byte_vals.to(torch.int32) & 0xFF
    return (b << 23).to(torch.int32)


def _expected_output_scale_bits(byte_vals: torch.Tensor) -> torch.Tensor:
    b = byte_vals.to(torch.int32) & 0xFF
    bits = (254 - b) << 23
    bits = torch.where(b == 254, torch.full_like(bits, 0x00400000), bits)
    bits = torch.where(b == 255, torch.full_like(bits, 0x00200000), bits)
    bits = torch.where(b == 0, torch.zeros_like(bits), bits)
    return bits.to(torch.int32)


def test_e8m0_scalar_and_inv_scale_exhaustive_256_bit_exact() -> None:
    device = require_b12x()
    # Test all 256 byte values both cleanly and with non-zero upper bits.
    raw_bytes = torch.arange(256, dtype=torch.int64, device=device)
    masked_bytes = raw_bytes | (0xABCD55 << 8)
    src = torch.cat([raw_bytes, masked_bytes], dim=0).to(torch.uint32)
    out_fwd = torch.empty(src.numel(), dtype=torch.float32, device=device)
    out_inv = torch.empty(src.numel(), dtype=torch.float32, device=device)

    arrays = tuple(from_dlpack(t, assumed_align=16) for t in (src, out_fwd, out_inv))
    stream = current_cuda_stream()
    kernel = compile_kernel(
        _E8M0ScalarProbe(),
        *arrays,
        Int32(src.numel()),
        stream,
        compile_spec=KernelCompileSpec.from_fields(
            "test.e8m0-bitshift-scalar", 1, ("count", src.numel())
        ),
    )
    kernel(*arrays, Int32(src.numel()), stream)
    torch.cuda.synchronize()

    expected_fwd = _expected_cvt_e8m0_bits(src.to(torch.int64))
    expected_inv = _expected_output_scale_bits(src.to(torch.int64))
    assert torch.equal(out_fwd.view(torch.int32), expected_fwd)
    assert torch.equal(out_inv.view(torch.int32), expected_inv)

    # Explicit edge checks for bytes 0, 1, 127, 253, 254, 255.
    fwd_bits = out_fwd[:256].view(torch.int32).cpu().tolist()
    inv_bits = out_inv[:256].view(torch.int32).cpu().tolist()
    assert fwd_bits[0] == 0x00000000
    assert fwd_bits[1] == 0x00800000
    assert fwd_bits[127] == 0x3F800000
    assert fwd_bits[254] == 0x7F000000
    assert fwd_bits[255] == 0x7F800000

    assert inv_bits[0] == 0x00000000
    assert inv_bits[1] == 0x7E800000
    assert inv_bits[127] == 0x3F800000
    assert inv_bits[253] == 0x00800000
    assert inv_bits[254] == 0x00400000
    assert inv_bits[255] == 0x00200000

    # CUDA-graph replay parity.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        kernel(*arrays, Int32(src.numel()), current_cuda_stream())
    src.copy_(src.flip(0))
    out_fwd.zero_()
    out_inv.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_fwd.view(torch.int32), expected_fwd.flip(0))
    assert torch.equal(out_inv.view(torch.int32), expected_inv.flip(0))


def test_cvt_e8m0x4_to_f32x4_exhaustive_all_lanes_bit_exact() -> None:
    device = require_b12x()
    b0 = torch.arange(256, dtype=torch.int64, device=device)
    b1 = (b0 + 64) & 0xFF
    b2 = (b0 + 128) & 0xFF
    b3 = (b0 + 192) & 0xFF
    packed = (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)).to(torch.uint32)
    out = torch.empty((256, 4), dtype=torch.float32, device=device)

    arrays = tuple(from_dlpack(t, assumed_align=16) for t in (packed, out))
    stream = current_cuda_stream()
    kernel = compile_kernel(
        _E8M0X4Probe(),
        *arrays,
        Int32(packed.numel()),
        stream,
        compile_spec=KernelCompileSpec.from_fields(
            "test.e8m0-bitshift-x4", 1, ("count", packed.numel())
        ),
    )
    kernel(*arrays, Int32(packed.numel()), stream)
    torch.cuda.synchronize()

    expected = torch.stack(
        [
            _expected_cvt_e8m0_bits(b0),
            _expected_cvt_e8m0_bits(b1),
            _expected_cvt_e8m0_bits(b2),
            _expected_cvt_e8m0_bits(b3),
        ],
        dim=1,
    )
    assert torch.equal(out.view(torch.int32), expected)


def test_pow2_ceil_ue8m0_ieee_edge_cases_bit_exact() -> None:
    device = require_b12x()
    edge_bits = [
        0x00000000,  # +0.0
        0x00000001,  # min positive subnormal
        0x00400000,  # 2^-127 subnormal
        0x007FFFFF,  # max subnormal
        0x00800000,  # 2^-126 exact
        0x00800001,  # nextafter(2^-126, +inf)
        0x3F7FFFFF,  # nextafter(1.0, 0)
        0x3F800000,  # 1.0 exact
        0x3F800001,  # nextafter(1.0, +inf)
        0x43DFFFFF,  # nextafter(448.0, 0)
        0x43E00000,  # 448.0
        0x43E00001,  # nextafter(448.0, +inf)
        0x7EFFFFFF,  # nextafter(2^127, 0)
        0x7F000000,  # 2^127 exact
        0x7F7FFFFF,  # FLT_MAX
        0x7F800000,  # +Inf
    ]
    src_bits = torch.tensor(edge_bits, dtype=torch.int32, device=device)
    src = src_bits.view(torch.float32)
    out_f32 = torch.empty_like(src)
    out_byte = torch.empty(src.numel(), dtype=torch.uint32, device=device)

    arrays = tuple(from_dlpack(t, assumed_align=16) for t in (src, out_f32, out_byte))
    stream = current_cuda_stream()
    kernel = compile_kernel(
        _Pow2CeilProbe(),
        *arrays,
        Int32(src.numel()),
        stream,
        compile_spec=KernelCompileSpec.from_fields(
            "test.pow2-ceil-ue8m0-edges", 1, ("count", src.numel())
        ),
    )
    kernel(*arrays, Int32(src.numel()), stream)
    torch.cuda.synchronize()

    ref_f32, ref_byte = pow2_ceil_ue8m0_torch(src)
    assert torch.equal(out_f32.view(torch.int32), ref_f32.view(torch.int32))
    assert torch.equal(out_byte.to(torch.uint8), ref_byte)


@pytest.mark.parametrize("arch", ["sm_120a", "sm_121a", "sm_103a"])
def test_e8m0_bitshift_intrinsics_emit_zero_mufu_ex2_and_lg2(
    arch: str, tmp_path: Path
) -> None:
    nvdisasm = shutil.which("nvdisasm")
    if nvdisasm is None:
        pytest.skip("nvdisasm is required for SASS verification")
    cuobjdump = shutil.which("cuobjdump")

    src_u32 = cute.runtime.make_fake_compact_tensor(
        Uint32, (256,), stride_order=(0,), assumed_align=16
    )
    out_f32 = cute.runtime.make_fake_compact_tensor(
        Float32, (256,), stride_order=(0,), assumed_align=16
    )
    out_f32_2 = cute.runtime.make_fake_compact_tensor(
        Float32, (256,), stride_order=(0,), assumed_align=16
    )
    out_x4 = cute.runtime.make_fake_compact_tensor(
        Float32, (256, 4), stride_order=(1, 0), assumed_align=16
    )
    src_f32 = cute.runtime.make_fake_compact_tensor(
        Float32, (256,), stride_order=(0,), assumed_align=16
    )
    out_byte = cute.runtime.make_fake_compact_tensor(
        Uint32, (256,), stride_order=(0,), assumed_align=16
    )

    probes = [
        (
            "scalar",
            _E8M0ScalarProbe(),
            (src_u32, out_f32, out_f32_2, Int32(256), cuda.CUstream(0)),
        ),
        ("x4", _E8M0X4Probe(), (src_u32, out_x4, Int32(256), cuda.CUstream(0))),
        (
            "pow2_ceil",
            _Pow2CeilProbe(),
            (src_f32, out_f32, out_byte, Int32(256), cuda.CUstream(0)),
        ),
    ]
    for name, fn, args in probes:
        sub = tmp_path / f"{arch}_{name}"
        sub.mkdir()
        cute.compile(
            fn,
            *args,
            options=f"--gpu-arch {arch} --keep-cubin --dump-dir {sub}",
        )
        cubins = list(sub.glob("*.cubin"))
        assert cubins, f"Expected compiled cubin for {name} on {arch}"
        disasm = subprocess.check_output(
            [nvdisasm, str(cubins[0])], text=True, stderr=subprocess.DEVNULL
        )
        assert "MUFU.EX2" not in disasm, (
            f"Unexpected MUFU.EX2 in {name} on {arch}:\n{disasm}"
        )
        assert "MUFU.LG2" not in disasm, (
            f"Unexpected MUFU.LG2 in {name} on {arch}:\n{disasm}"
        )
        if cuobjdump is not None:
            res = subprocess.check_output(
                [cuobjdump, "--dump-resource-usage", str(cubins[0])],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            assert "STACK:0" in res, (
                f"Unexpected stack spill in {name} on {arch}:\n{res}"
            )
