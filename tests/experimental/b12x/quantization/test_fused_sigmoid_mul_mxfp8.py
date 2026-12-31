# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract and SM120 GPU bit-exact parity tests for FusedSigmoidMulMxfp8Kernel."""

from __future__ import annotations

import pytest
import torch

from b12x.preparation import PreparationSession, PreparedCall
from b12x.quantization import mxfp8


def _has_sm120() -> bool:
    return bool(mxfp8.is_supported())


def test_fused_sigmoid_mul_contract_validation():
    assert mxfp8.SUPPORTS_FUSED_SIGMOID_MUL_MXFP8 is True
    with pytest.raises(ValueError, match="width"):
        mxfp8.FusedSigmoidMulMxfp8Query(
            max_m=64,
            width=96,
            scale_layout="swizzled_128x4",
            pos_dtype="none",
            emit_act=False,
            emit_scale_rows=False,
            fast_math=False,
            use_pdl=True,
        )
    with pytest.raises(ValueError, match="pos_dtype"):
        mxfp8.FusedSigmoidMulMxfp8Query(
            max_m=64,
            width=128,
            scale_layout="swizzled_128x4",
            pos_dtype="f32",
            emit_act=False,
            emit_scale_rows=False,
            fast_math=False,
            use_pdl=True,
        )


@pytest.mark.skipif(not _has_sm120(), reason="SM120/SM121 CUDA device required")
@pytest.mark.parametrize(
    "m,width,strided_gate,pos_dtype",
    [
        (32, 16384, False, "none"),
        (48, 8192, True, "i64"),
        (64, 16384, True, "i32"),
        (137, 256, False, "i64"),
        (512, 16384, True, "i64"),
    ],
)
def test_fused_sigmoid_mul_mxfp8_bit_exact_and_cudagraph(
    m: int, width: int, strided_gate: bool, pos_dtype: str
):
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(m * 31 + width)
    x = torch.randn(m, width, device=dev, dtype=torch.bfloat16)
    if strided_gate:
        proj = torch.randn(m, 1600 + width, device=dev, dtype=torch.bfloat16)
        gate = proj[:, 1600 : 1600 + width]
    else:
        gate = torch.randn(m, width, device=dev, dtype=torch.bfloat16)

    if pos_dtype == "none":
        pos = None
    elif pos_dtype == "i64":
        pos = torch.arange(m, device=dev, dtype=torch.int64)
        pos[m // 2 :] = -1
    else:
        pos = torch.arange(m, device=dev, dtype=torch.int32)
        pos[-5:] = -1

    val_shape, sr_shape, mma_shape = mxfp8.dense_rows_storage_shapes(m, width)
    q_out = torch.empty(val_shape, dtype=torch.float8_e4m3fn, device=dev)
    sr_out = torch.empty(sr_shape, dtype=torch.uint8, device=dev)
    sf_out = torch.empty(mma_shape, dtype=torch.uint8, device=dev)
    act_out = torch.empty((m, width), dtype=torch.bfloat16, device=dev)

    plan = mxfp8.plan_fused_sigmoid_mul(
        mxfp8.FusedSigmoidMulCaps(
            device=dev,
            max_m=m,
            width=width,
            pos_dtype=pos_dtype,
            emit_act=True,
            emit_scale_rows=True,
        )
    )
    session = PreparationSession(device=dev)
    session.prepare(
        [
            plan.request(
                name=f"test_sig_{m}_{width}_{pos_dtype}",
                prepare_call=lambda st: PreparedCall(
                    run=lambda: st.run(
                        x,
                        gate,
                        q_out,
                        sf_out,
                        positions=pos,
                        act_out=act_out,
                        scale_rows_out=sr_out,
                    )
                ),
            )
        ]
    )

    # Execute inside a CUDA graph to verify capture safety.
    q_out.zero_()
    sr_out.zero_()
    sf_out.zero_()
    act_out.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        mxfp8.run_fused_sigmoid_mul(
            plan=plan,
            x=x,
            gate=gate,
            q_out=q_out,
            scale_out=sf_out,
            positions=pos,
            act_out=act_out,
            scale_rows_out=sr_out,
        )
    g.replay()
    torch.cuda.synchronize()

    ref_x = x if pos is None else torch.where((pos >= 0)[:, None], x, 0)
    ref_bf16 = (ref_x.float() * torch.sigmoid(gate.float())).to(torch.bfloat16)
    if pos is not None:
        ref_bf16 = torch.where((pos >= 0)[:, None], ref_bf16, 0)

    q_ref = torch.empty(val_shape, dtype=torch.float8_e4m3fn, device=dev)
    sr_ref = torch.empty(sr_shape, dtype=torch.uint8, device=dev)
    sf_ref = torch.empty(mma_shape, dtype=torch.uint8, device=dev)
    rows_ref = mxfp8.dense_rows_from_bases(q_ref, sr_ref, sf_ref)
    mxfp8.quantize_mxfp8_rows_cute(
        ref_bf16, rows_ref.values, rows_ref.scale_rows, rows_ref.scale_mma
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(act_out, ref_bf16, rtol=0, atol=0)
    torch.testing.assert_close(
        q_out.view(torch.uint8), q_ref.view(torch.uint8), rtol=0, atol=0
    )
    torch.testing.assert_close(sr_out, sr_ref, rtol=0, atol=0)
    torch.testing.assert_close(sf_out, sf_ref, rtol=0, atol=0)
