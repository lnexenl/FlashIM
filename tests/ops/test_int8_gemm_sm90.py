"""Shape-sweep, epilogue, alignment, cache, and compile tests for INT8 GEMM (sm_90 / Hopper tuning)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from flashim import ops

pytestmark = pytest.mark.cuda
DEV = "cuda"


@pytest.mark.parametrize(
    "rows,k,n",
    [
        # Real H800 call-site shapes (dad, loma, romav2, ufm, mast3r, dust3r, traqpoint, lightglue, omniglue)
        (5377, 4096, 1024),
        (5377, 1024, 4096),
        (2505, 1024, 4096),
        (2505, 4096, 1024),
        (2505, 1024, 3072),
        (2402, 1024, 4096),
        (768, 4096, 1024),
        (768, 1024, 4096),
        (4096, 256, 512),
        (1024, 256, 256),
        # Tiny, odd, and non-multiple-of-tile / non-EVEN_K shapes
        (1, 32, 32),
        (17, 130, 97),
        (33, 128, 17),
        (129, 255, 131),
        (513, 96, 65),
    ],
)
@pytest.mark.parametrize("row_scale", [False, True])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16])
def test_int8_linear_shape_sweep_and_cache(rows, k, n, row_scale, out_dtype):
    """Exact INT32 accumulation + explicit FMA epilogue across real and odd shapes, static & per-row scales,
    BF16 & FP16 outputs; verifies both cold compilation and cached eager fast-launch return identical bits."""
    torch.manual_seed(0)
    a = torch.randint(-127, 127, (rows, k), dtype=torch.int8, device=DEV)
    w = torch.randint(-127, 127, (n, k), dtype=torch.int8, device=DEV)
    a_scale = (
        torch.rand((rows, 1), device=DEV, dtype=torch.float32) * 0.01 + 0.001
        if row_scale
        else torch.tensor(0.013, device=DEV, dtype=torch.float32)
    )
    w_scale = torch.rand((n,), device=DEV, dtype=torch.float32) * 0.01 + 0.001
    bias = torch.randn((n,), device=DEV, dtype=out_dtype)

    assert ops.int8_linear.explain(a, w, a_scale, w_scale, bias, out_dtype=out_dtype)["triton"] == "selected"
    ref = ops.int8_linear.get("reference")(a, w, a_scale, w_scale, bias, out_dtype=out_dtype)
    first = ops.int8_linear(a, w, a_scale, w_scale, bias, out_dtype=out_dtype)
    second = ops.int8_linear(a, w, a_scale, w_scale, bias, out_dtype=out_dtype)  # exercises eager launch cache

    assert first.shape == (rows, n) and first.dtype == out_dtype
    assert torch.equal(first, second)
    # Reference uses separate mul + add while Triton uses explicit FMA: within 1 ULP of output dtype.
    ulp = 2**-7 if out_dtype == torch.bfloat16 else 2**-10
    tol = ref.float().abs() * ulp + 1e-5
    assert ((first.float() - ref.float()).abs() <= tol).all()

    # Without bias: multiplication only -> 100% bit-identical to reference.
    no_bias = ops.int8_linear(a, w, a_scale, w_scale, None, out_dtype=out_dtype)
    no_bias_ref = ops.int8_linear.get("reference")(a, w, a_scale, w_scale, None, out_dtype=out_dtype)
    assert torch.equal(no_bias, no_bias_ref)


@pytest.mark.parametrize(
    "rows,k,n,out_dtype",
    [
        (2402, 1024, 4096, torch.bfloat16),
        (2402, 4096, 1024, torch.bfloat16),
        (768, 1024, 4096, torch.float16),
        (768, 4096, 1024, torch.float16),
        (129, 255, 131, torch.bfloat16),
    ],
)
def test_int8_linear_epilogues_bit_identical(rows, k, n, out_dtype):
    """Fused ReLU, GELU, and residual epilogues match the separate ops bit for bit on sm_90 tiles."""
    torch.manual_seed(1)
    a = torch.randint(-127, 127, (rows, k), dtype=torch.int8, device=DEV)
    w = torch.randint(-127, 127, (n, k), dtype=torch.int8, device=DEV)
    a_scale = torch.rand((rows, 1), device=DEV, dtype=torch.float32) * 0.01 + 0.001
    w_scale = torch.rand((n,), device=DEV, dtype=torch.float32) * 0.01 + 0.001
    bias = torch.randn((n,), device=DEV, dtype=out_dtype)
    res = torch.randn((rows, n), device=DEV, dtype=out_dtype)

    plain = ops.int8_linear(a, w, a_scale, w_scale, bias, out_dtype=out_dtype)
    relu_out = ops.int8_linear(a, w, a_scale, w_scale, bias, relu=True, out_dtype=out_dtype)
    res_out = ops.int8_linear(a, w, a_scale, w_scale, bias, residual=res, out_dtype=out_dtype)
    res_out2 = ops.int8_linear(a, w, a_scale, w_scale, bias, residual=res, out_dtype=out_dtype)
    assert torch.equal(relu_out, F.relu(plain))
    assert torch.equal(res_out, res + plain)
    assert torch.equal(res_out, res_out2)

    if ops.int8_linear.supports(a, w, a_scale, w_scale, bias, gelu=True, out_dtype=out_dtype):
        gelu_out = ops.int8_linear(a, w, a_scale, w_scale, bias, gelu=True, out_dtype=out_dtype)
        gelu_out2 = ops.int8_linear(a, w, a_scale, w_scale, bias, gelu=True, out_dtype=out_dtype)
        assert torch.equal(gelu_out, F.gelu(plain))
        assert torch.equal(gelu_out, gelu_out2)


def test_int8_linear_unaligned_and_torch_compile():
    """Unaligned slices bypass the aligned fast-launch path cleanly; torch.compile traces fullgraph."""
    torch.manual_seed(2)
    buf = torch.randint(-127, 127, (130, 128), dtype=torch.int8, device=DEV)
    a = buf[1:]  # 129 x 128, data_ptr offset by 128 (still 16B aligned); also test 1B unaligned via slice of 1D
    raw = torch.randint(-127, 127, (129 * 128 + 3,), dtype=torch.int8, device=DEV)
    a_unaligned = raw[1 : 1 + 129 * 128].view(129, 128)
    assert a_unaligned.data_ptr() % 16 != 0
    w = torch.randint(-127, 127, (128, 128), dtype=torch.int8, device=DEV)
    a_scale = torch.tensor(0.02, device=DEV, dtype=torch.float32)
    w_scale = torch.rand((128,), device=DEV, dtype=torch.float32) * 0.01 + 0.001
    bias = torch.randn((128,), device=DEV, dtype=torch.bfloat16)

    out_unaligned = ops.int8_linear(a_unaligned, w, a_scale, w_scale, bias)
    out_aligned = ops.int8_linear(a_unaligned.clone(), w, a_scale, w_scale, bias)
    assert torch.equal(out_unaligned, out_aligned)

    torch._dynamo.reset()
    compiled = torch.compile(lambda x: ops.int8_linear(x, w, a_scale, w_scale, bias), fullgraph=True)
    with torch.inference_mode():
        assert torch.equal(compiled(a), ops.int8_linear(a, w, a_scale, w_scale, bias))


@pytest.mark.parametrize("rows,k,n", [(1024, 256, 256), (4096, 256, 512), (77, 130, 96)])
def test_int8_linear_quantize_shapes(rows, k, n):
    """int8_linear_quantize (STORE_QUANTIZE) matches unfused int8_linear + quantize_int8 bit for bit."""
    torch.manual_seed(3)
    a = torch.randint(-127, 127, (rows, k), dtype=torch.int8, device=DEV)
    w = torch.randint(-127, 127, (n, k), dtype=torch.int8, device=DEV)
    a_scale = torch.tensor(0.02, device=DEV, dtype=torch.float32)
    w_scale = torch.rand((n,), device=DEV, dtype=torch.float32) * 0.01 + 0.001
    bias = torch.randn((n,), device=DEV, dtype=torch.bfloat16)
    out_scale = torch.tensor(0.05, device=DEV, dtype=torch.float32)
    out = torch.empty((rows, n), dtype=torch.int8, device=DEV)

    ops.int8_linear_quantize(a, w, a_scale, w_scale, bias, out_scale, out)
    expected = ops.quantize_int8.get("triton")(ops.int8_linear(a, w, a_scale, w_scale, bias), out_scale).values
    assert torch.equal(out, expected)
