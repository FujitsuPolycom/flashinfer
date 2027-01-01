"""Contract, exhaustive BF16 parity, and SM120 SASS tests for FTZ SiLU in short_conv."""

import ast
import pathlib
import subprocess

import pytest
import torch

from b12x.preparation import PreparationSession, PreparedCall
from b12x.sequence import short_conv
from b12x.sequence.short_conv import _preparation as prep
from b12x.sequence.short_conv._tuning import ShortConvConfig

from ..conftest import require_b12x

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]
_CUTE_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "sequence"
    / "short_conv"
    / "_cute_kernel.py"
)


def test_silu_to_bf16_u16_uses_ftz_ex2_ptx() -> None:
    src = _CUTE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(_CUTE_PATH))
    fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_silu_to_bf16_u16"
    )
    asm_literals = [
        node.value
        for node in ast.walk(fn)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and "div.full.f32" in node.value
    ]
    assert len(asm_literals) == 1
    ptx = asm_literals[0]
    assert "ex2.approx.ftz.f32" in ptx
    assert "ex2.approx.f32" not in ptx


@torch.inference_mode()
def test_silu_to_bf16_u16_exhaustive_bf16_parity_against_non_ftz() -> None:
    """Verify 0/65,536 bit mismatches across all BF16 bit patterns vs non-FTZ ex2."""
    device = require_b12x()
    pytest.importorskip("cutlass")
    cute = pytest.importorskip("cutlass.cute")
    cuda_driver = pytest.importorskip("cuda.bindings.driver")
    from cutlass import Float32, Int32, Uint32
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op

    from b12x._lib.utils.device import current_cuda_stream
    from b12x._lib.utils.pointers import make_ptr
    from b12x.sequence.short_conv._cute_kernel import _silu_to_bf16_u16

    @dsl_user_op
    def _silu_non_ftz(x: Float32, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            llvm.inline_asm(
                T.i32(),
                [Float32(x).ir_value(loc=loc, ip=ip)],
                """{
                    .reg .f32 t0, t1, t2, t3, t4;
                    .reg .b16 b0;
                    mul.f32         t0, $1, 0fBFB8AA3B;
                    ex2.approx.f32  t1, t0;
                    add.f32         t2, t1, 0f3F800000;
                    div.full.f32    t3, 0f3F800000, t2;
                    mul.f32         t4, t3, $1;
                    cvt.rn.bf16.f32 b0, t4;
                    cvt.u32.u16     $0, b0;
                }""",
                "=r,f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    class _CompareKernel:
        @cute.jit
        def __call__(
            self,
            x_ptr: cute.Pointer,
            out_ftz: cute.Pointer,
            out_ref: cute.Pointer,
            n: Int32,
            stream: cuda_driver.CUstream,
        ):
            self.kernel(x_ptr, out_ftz, out_ref, n).launch(
                grid=((n + Int32(255)) // Int32(256), 1, 1),
                block=(256, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            x_ptr: cute.Pointer,
            out_ftz: cute.Pointer,
            out_ref: cute.Pointer,
            n: Int32,
        ):
            bid, _, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            idx = bid * Int32(256) + tid
            if idx < n:
                val = Float32(x_ptr[idx])
                out_ftz[idx] = _silu_to_bf16_u16(val)
                out_ref[idx] = _silu_non_ftz(val)

    all_u16 = torch.arange(65536, dtype=torch.int32, device=device).to(torch.uint16)
    x_f32 = all_u16.view(torch.bfloat16).to(torch.float32).contiguous()
    out_ftz = torch.empty(65536, dtype=torch.int32, device=device)
    out_ref = torch.empty(65536, dtype=torch.int32, device=device)

    comp = cute.compile(
        _CompareKernel(),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=16),
        Int32(65536),
        current_cuda_stream(),
    )
    comp(
        make_ptr(Float32, x_f32.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, out_ftz.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, out_ref.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        Int32(65536),
        current_cuda_stream(),
    )
    torch.cuda.synchronize(device)

    ftz_u16 = (out_ftz & 0xFFFF).cpu()
    ref_u16 = (out_ref & 0xFFFF).cpu()
    both_nan = torch.isnan(ftz_u16.to(torch.uint16).view(torch.bfloat16)) & torch.isnan(
        ref_u16.to(torch.uint16).view(torch.bfloat16)
    )
    mismatches = int(((ftz_u16 != ref_u16) & (~both_nan)).sum().item())
    assert mismatches == 0


@torch.inference_mode()
def test_short_conv_sass_eliminates_non_ftz_ex2_wrappers(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SpeculativeDecodeShortConvKernel emits MUFU.EX2 with zero FSETP.GEU wrappers."""
    device = require_b12x()
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    from b12x._lib.compiler import clear_compile_cache
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not found")

    cache_dir = tmp_path / "ftz_sass"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    clear_compile_cache()
    prep.compile_pipeline.cache_clear()

    channels, max_spec, max_seqs = 256, 3, 1
    q_len = max_spec + 1
    args = dict(
        x=torch.randn((q_len, channels), dtype=torch.bfloat16, device=device),
        conv_weight=torch.randn((channels, 4), dtype=torch.bfloat16, device=device),
        conv_state=torch.randn(
            (4, channels, 3 + max_spec), dtype=torch.bfloat16, device=device
        ),
        out=torch.empty((q_len, channels), dtype=torch.bfloat16, device=device),
        query_start_loc=torch.tensor([0, q_len], dtype=torch.int32, device=device),
        state_slot_ids=torch.tensor([0], dtype=torch.int64, device=device),
        state_is_fresh=torch.tensor([False], dtype=torch.bool, device=device),
        num_accepted_tokens=torch.tensor([1], dtype=torch.int32, device=device),
        num_seqs=torch.tensor([1], dtype=torch.int32, device=device),
        num_tokens=torch.tensor([q_len], dtype=torch.int32, device=device),
    )
    caps = short_conv.Caps(
        device=device,
        mode="decode",
        channels=channels,
        kernel_size=4,
        dilation=1,
        max_tokens=q_len,
        max_seqs=max_seqs,
        max_state_slots=4,
        max_speculative_tokens=max_spec,
        round_before_silu=True,
    )
    cfg = ShortConvConfig(
        backend="cute", block_c=32, token_block=1, num_warps=0, evict_state=False
    )
    try:
        decl = short_conv.plan(
            caps,
            invocation=short_conv.invocation_from_tensors(**args),
            override=cfg,
        )
        scratch = {
            sp.name: torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
            for sp in decl.scratch_specs()
        }
        with PreparationSession(
            device=device, autotune=False, compile_workers=0
        ) as session:
            req = decl.request(
                name="short_conv_ftz_sass",
                prepare_call=lambda st: PreparedCall(
                    run=lambda: st.run(st.bind(plan=decl, scratch=scratch, **args)),
                    restore=lambda: None,
                ),
            )
            with session.prepare((req,)):
                binding = short_conv.bind(decl, scratch=scratch, **args)
                short_conv.run(binding)
        torch.cuda.synchronize(device)

        objs = list(cache_dir.rglob("*.o"))
        assert objs, "expected compiled CuTeDSL .o artifact"
        sass_all = ""
        res_all = ""
        for obj in objs:
            for ci, cb in enumerate(_extract_em_cuda_cubins(obj)):
                cubin_path = tmp_path / f"{obj.stem}_{ci}.cubin"
                cubin_path.write_bytes(cb)
                sass_all += subprocess.check_output(
                    [cuobjdump, "-sass", str(cubin_path)], text=True
                )
                res_all += subprocess.check_output(
                    [cuobjdump, "-res-usage", str(cubin_path)], text=True
                )
        assert "MUFU.EX2" in sass_all
        assert "FSETP.GEU" not in sass_all
        assert "STACK:0" in res_all
    finally:
        clear_compile_cache()
        prep.compile_pipeline.cache_clear()
