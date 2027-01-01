"""SM90 / H800 kernel correctness and dispatch tests for optimized norm, quantize, RoPE, refiner, and ELU ops."""

from __future__ import annotations

import pytest
import torch

from flashim import ops
from flashim.quant.formats import mx

pytestmark = pytest.mark.cuda
DEV = "cuda"


@pytest.mark.parametrize(
    "shape,in_nhwc,out_cl",
    [
        ((1, 16, 896, 1200), True, True),
        ((1, 80, 896, 1200), True, True),
        ((1, 64, 448, 600), True, True),
        ((1, 128, 448, 600), True, True),
        ((1, 16, 896, 1200), False, True),
        ((1, 80, 896, 1200), True, False),
        ((2, 37, 129, 257), True, True),
        ((1, 5, 193, 211), True, False),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_instance_norm_prelu_sm90_shapes(shape, in_nhwc, out_cl, dtype):
    torch.manual_seed(11)
    fmt = torch.channels_last if in_nhwc else torch.contiguous_format
    x = (torch.randn(shape, device=DEV) * 2.5 + 1.0).to(dtype).contiguous(memory_format=fmt)
    w = (torch.randn(shape[1], device=DEV) * 0.25).to(dtype)
    assert ops.instance_norm_prelu.explain(x, w, out_channels_last=out_cl)["triton"] == "selected"
    fast = ops.instance_norm_prelu.get("triton")(x, w, 1e-5, out_channels_last=out_cl)
    ref = ops.instance_norm_prelu.get("reference")(x, w, 1e-5, out_channels_last=out_cl)
    assert fast.shape == ref.shape and fast.dtype == ref.dtype
    assert fast.is_contiguous(memory_format=torch.channels_last if out_cl else torch.contiguous_format)
    tol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(fast.float(), ref.float(), atol=tol, rtol=tol)
    if dtype == torch.bfloat16:
        assert (fast != ref).float().mean().item() < 1e-3


@pytest.mark.parametrize("b,h,n,d", [(1, 1, 1850, 256), (2, 4, 2048, 64), (1, 3, 77, 34), (2, 2, 13, 128)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_rope_qk_interleaved_bit_exact(b, h, n, d, dtype):
    torch.manual_seed(12)
    q = torch.randn(b, h, n, d, device=DEV, dtype=dtype)
    k = torch.randn(b, h, n, d, device=DEV, dtype=dtype)
    cos = torch.randn(b, 1, n, d, device=DEV, dtype=dtype)
    sin = torch.randn(b, 1, n, d, device=DEV, dtype=dtype)
    with torch.inference_mode():
        assert ops.rope_qk_interleaved.explain(q, k, cos, sin)["triton"] == "selected"
        fq, fk = ops.rope_qk_interleaved.get("triton")(q, k, cos, sin)
        rq, rk = ops.rope_qk_interleaved.get("reference")(q, k, cos, sin)
    assert torch.equal(fq, rq) and torch.equal(fk, rk)


@pytest.mark.parametrize("b,h,nq,nk,d", [(1, 16, 768, 768, 64), (1, 12, 768, 512, 64), (2, 4, 37, 37, 48)])
@pytest.mark.parametrize("dtype,table_dtype", [(torch.float16, torch.float32), (torch.bfloat16, torch.bfloat16)])
def test_rope_qk_2d_bit_exact(b, h, nq, nk, d, dtype, table_dtype):
    torch.manual_seed(13)
    q = torch.randn(b, h, nq, d, device=DEV, dtype=dtype)
    k = torch.randn(b, h, nk, d, device=DEV, dtype=dtype)
    q_sin = torch.randn(nq, d, device=DEV, dtype=table_dtype)
    q_cos = torch.randn(nq, d, device=DEV, dtype=table_dtype)
    k_sin = None if nq == nk else torch.randn(nk, d, device=DEV, dtype=table_dtype)
    k_cos = None if nq == nk else torch.randn(nk, d, device=DEV, dtype=table_dtype)
    with torch.inference_mode():
        assert ops.rope_qk_2d.explain(q, k, q_sin, q_cos, k_sin, k_cos)["triton"] == "selected"
        fq, fk = ops.rope_qk_2d.get("triton")(q, k, q_sin, q_cos, k_sin, k_cos)
        rq, rk = ops.rope_qk_2d.get("reference")(q, k, q_sin, q_cos, k_sin, k_cos)
    assert torch.equal(fq, rq) and torch.equal(fk, rk)


@pytest.mark.parametrize("b,h,n,d,prefix", [(2, 16, 2505, 64, 5), (1, 12, 2400, 64, 0), (2, 4, 73, 48, 3)])
@pytest.mark.parametrize("table_dtype", [torch.bfloat16, torch.float32])
def test_rope_qk_half_split_shapes(b, h, n, d, prefix, table_dtype):
    torch.manual_seed(14)
    q = torch.randn(b, h, n, d, device=DEV, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    sin = torch.randn(n - prefix, d, device=DEV, dtype=table_dtype)
    cos = torch.randn_like(sin)
    with torch.inference_mode():
        assert ops.rope_qk.explain(q, k, sin, cos)["triton"] == "selected"
        fq, fk = ops.rope_qk.get("triton")(q, k, sin, cos)
        rq, rk = ops.rope_qk.get("reference")(q, k, sin, cos)
    if prefix > 0:
        assert torch.equal(fq[:, :, :prefix], q[:, :, :prefix])
        assert torch.equal(fk[:, :, :prefix], k[:, :, :prefix])
    tol = 2 * torch.finfo(torch.bfloat16).eps * rq.float().abs().max()
    assert (fq.float() - rq.float()).abs().max() <= tol
    assert (fk.float() - rk.float()).abs().max() <= tol


@pytest.mark.parametrize("proj,emb,radius,hw", [(192, 64, 2, (40, 50)), (192, 79, 3, (33, 41)), (96, 32, 1, (25, 29))])
def test_romav2_refiner_input_chunked_p(proj, emb, radius, hw):
    torch.manual_seed(15)
    fa = torch.randn(2, *hw, proj, device=DEV)
    fb = torch.randn(2, *hw, proj, device=DEV)
    warp = (torch.rand(2, *hw, 2, device=DEV) * 2.4 - 1.2).contiguous()
    ew = torch.randn(emb, 2, 1, 1, device=DEV)
    eb = torch.randn(emb, device=DEV)
    sc = torch.tensor([1.5625, 2.0], device=DEV)
    assert ops.romav2_refiner_input.explain(fa, fb, warp, ew, eb, sc, radius)["triton"] == "selected"
    fast = ops.romav2_refiner_input.get("triton")(fa, fb, warp, ew, eb, sc, radius)
    ref = ops.romav2_refiner_input.get("reference")(fa, fb, warp, ew, eb, sc, radius)
    assert torch.equal(fast[:, : 2 * proj], ref[:, : 2 * proj])
    tail_fast, tail_ref = fast[:, 2 * proj :].float(), ref[:, 2 * proj :].float()
    assert ((tail_fast - tail_ref).abs() <= tail_ref.abs().amax() * 2**-7).all()


@pytest.mark.parametrize("rows,c", [(2505, 1024), (2400, 768), (333, 1000), (129, 256)])
@pytest.mark.parametrize("residual", [False, True])
def test_layernorm_quantize_single_pass(rows, c, residual):
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("requires FP8 E4M3")
    torch.manual_seed(16)
    x = torch.randn(rows, c, device=DEV, dtype=torch.bfloat16) * 2.5
    r = torch.randn_like(x) if residual else None
    w = torch.randn(c, device=DEV, dtype=torch.bfloat16)
    b = torch.randn(c, device=DEV, dtype=torch.bfloat16)
    exp = mx.calibrate_block32_exponent(torch.randn(8, c) * 2).to(DEV)
    assert ops.layernorm_quantize.explain(x, r, w, b, 1e-5, exp)["triton"] == "selected"
    fast = ops.layernorm_quantize.get("triton")(x, r, w, b, 1e-5, exp)
    ref = ops.layernorm_quantize.get("reference")(x, r, w, b, 1e-5, exp)
    mismatch = (fast.values.view(torch.uint8) != ref.values.view(torch.uint8)).float().mean().item()
    assert mismatch < 1e-4


@pytest.mark.parametrize("n,seq_l,seq_s,h,d", [(1, 4720, 4720, 8, 32), (1, 8190, 8085, 8, 32), (1, 16800, 16500, 8, 32)])
def test_elu_linear_attention_fused_and_split(n, seq_l, seq_s, h, d):
    torch.manual_seed(17)
    q = torch.randn(n, seq_l, h, d, device=DEV, dtype=torch.bfloat16) * 0.5
    k = torch.randn(n, seq_s, h, d, device=DEV, dtype=torch.bfloat16) * 0.5
    v = torch.randn(n, seq_s, h, d, device=DEV, dtype=torch.bfloat16) * 0.5
    assert ops.elu_linear_attention.explain(q, k, v, 1e-6, torch.bfloat16)["triton"] == "selected"
    fast = ops.elu_linear_attention.get("triton")(q, k, v, 1e-6, torch.bfloat16)
    ref = ops.elu_linear_attention.get("reference")(q, k, v, 1e-6, torch.bfloat16)
    torch.testing.assert_close(fast.float(), ref.float(), atol=3e-2, rtol=2e-2)
    assert (fast.float() - ref.float()).abs().mean().item() < 3e-3
