"""Every optimized impl against its torch reference (and RoMaV2's kernels where available)."""

import pytest
import torch
import torch.nn.functional as F

from flashim import ops
from flashim.platforms import Feature, platform_for
from flashim.quant.formats import mx
from flashim.quant.tensor import QuantizedWeight, quantize_static

pytestmark = pytest.mark.cuda
DEV = "cuda"


def _both(op, impl, *args, **kwargs):
    return op.get(impl)(*args, **kwargs), op.get("reference")(*args, **kwargs)


def _mismatch(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.view(torch.uint8) != b.view(torch.uint8)).float().mean().item()


# E4M3 conversions and MMA exist from sm_89 on (not on Ampere: sm_80 / sm_86 / Jetson Orin's sm_87).
_needs_e4m3 = pytest.mark.skipif(
    not torch.cuda.is_available() or not platform_for(DEV).supports(Feature.FP8_E4M3), reason="needs E4M3 (sm_89+)"
)


@_needs_e4m3
@pytest.mark.parametrize("channels", [768, 1024, 1000, 48])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("residual", [False, True])
def test_layernorm_quantize(channels, dtype, residual):
    torch.manual_seed(0)
    x = torch.randn(333, channels, device=DEV, dtype=dtype) * 3
    r = torch.randn_like(x) if residual else None
    w, b = torch.randn(channels, device=DEV, dtype=dtype), torch.randn(channels, device=DEV, dtype=dtype)
    exponent = mx.calibrate_block32_exponent(torch.randn(8, channels) * 2).to(DEV)
    fast, ref = _both(ops.layernorm_quantize, "triton", x, r, w, b, 1e-5, exponent)
    assert fast.values.shape == ref.values.shape and fast.logical_shape == ref.logical_shape
    # FP32 statistics differ only by summation order: allow rare one-code flips.
    assert _mismatch(fast.values, ref.values) < 1e-4
    assert (fast.dequantize() - ref.dequantize()).abs().max() <= ref.dequantize().abs().max() * 0.07


@_needs_e4m3
@pytest.mark.parametrize("approximate", ["none", "tanh"])
def test_gelu_quantize(approximate):
    x = torch.randn(257, 3072, device=DEV, dtype=torch.bfloat16) * 4
    exponent = mx.calibrate_block32_exponent(F.gelu(x.float())).to(DEV)
    fast, ref = _both(ops.gelu_quantize, "triton", x, exponent, approximate)
    assert _mismatch(fast.values, ref.values) < 1e-4


@_needs_e4m3
@pytest.mark.parametrize("channels", [32, 128, 512])
@pytest.mark.parametrize("hw", [(7, 9), (50, 50)])
def test_depthwise_relu_mxfp8(channels, hw):
    torch.manual_seed(1)
    x = torch.randn(2, channels, *hw, device=DEV).to(memory_format=torch.channels_last)
    w = (torch.randn(25, channels, device=DEV) * 0.3).to(torch.bfloat16)
    b = torch.randn(channels, device=DEV)
    (q1, s1), (q2, s2) = _both(ops.depthwise5x5_relu_mxfp8, "triton", x, w, b)
    assert torch.equal(s1.view(torch.uint8), s2.view(torch.uint8))
    assert _mismatch(q1, q2) < 1e-3
    # All-zero rows (ReLU of negative) must encode the -127 exponent, not NaN/Inf.
    z1, _ = ops.depthwise5x5_relu_mxfp8(x, w, torch.full_like(b, -1e4))
    assert torch.equal(z1.float(), torch.zeros_like(z1.float()))


_needs_tilelang = pytest.mark.skipif(
    not torch.cuda.is_available() or not platform_for(DEV).supports(Feature.TILELANG, Feature.TMA), reason="needs TileLang + TMA (sm_90+)"
)


@_needs_tilelang
@pytest.mark.parametrize(
    "batch,channels,hw", [(1, 64, (7, 17)), (2, 128, (37, 45)), (3, 512, (50, 300)), (8, 512, (256, 256))]
)
def test_depthwise_relu_mxfp8_tilelang_matches_triton(batch, channels, hw):
    """Bit-identical to the Triton kernel (same FP32 order and scale math), and stable
    across repeated launches (guards the shared-memory stage reuse race)."""
    torch.manual_seed(2)
    x = torch.randn(batch, channels, *hw, device=DEV).to(torch.bfloat16).to(memory_format=torch.channels_last)
    w = (torch.randn(25, channels, device=DEV) * 0.3).to(torch.bfloat16)
    b = torch.randn(channels, device=DEV)
    q_ref, s_ref = ops.depthwise5x5_relu_mxfp8.get("triton")(x, w, b)
    fast = ops.depthwise5x5_relu_mxfp8.get("tilelang")
    for _ in range(20):
        q, s = fast(x, w, b)
        assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))
        assert torch.equal(s.view(torch.uint8), s_ref.view(torch.uint8))
    z, _ = fast(x, w, torch.full_like(b, -1e4))
    assert torch.equal(z.float(), torch.zeros_like(z.float()))


# cuBLAS block-scaled MMA: FP32 summation order only. The Triton kernel runs one E4M3 mma.sync per scale block,
# whose FP32 results differ enough from the emulation to flip about 1% of the BF16 output roundings on sm_89.
@pytest.mark.parametrize("impl,tol", [pytest.param("cublas", 1e-4, marks=pytest.mark.sm120),
                                      pytest.param("triton", 1e-3, marks=_needs_e4m3)])
@pytest.mark.parametrize("rows", [1, 300, 2500])
def test_mxfp8_scaled_mm_matches_emulation(rows, impl, tol):
    w = QuantizedWeight.from_float(torch.randn(768, 1024, device=DEV))
    x = torch.randn(rows, 1024, device=DEV)
    exponent = mx.calibrate_block32_exponent(x)
    q = quantize_static(x, exponent)
    args = (q.matrix(), w.values.t(), mx.static_input_scales(exponent, rows), mx.swizzle_scales(w.scale_exponent))
    fast, ref = _both(ops.mxfp8_scaled_mm, impl, *args, None)
    rel = (fast.float() - ref.float()).norm() / ref.float().norm()
    assert rel < tol


@_needs_e4m3
@pytest.mark.parametrize("rows,k,n", [(1, 32, 32), (333, 128, 128), (4099, 512, 512), (130, 96, 40)])
def test_mxfp8_scaled_mm_triton_dynamic_scales(rows, k, n):
    """Per-(row, 32-block) scales on both operands in the swizzled layout (what ``depthwise5x5_relu_mxfp8`` produces),
    with a bias; rows / N that are not multiples of the tile."""
    torch.manual_seed(3)
    x = torch.randn(rows, k, device=DEV).relu() * torch.rand(rows, 1, device=DEV) * 8
    x[rows // 2, :32] = 0  # an all-zero block: exponent -127
    a, a_exponent = mx.quantize_dynamic_2d(x)
    w, w_exponent = mx.quantize_dynamic_2d(torch.randn(n, k, device=DEV) * 0.1)
    bias = torch.randn(n, device=DEV).to(torch.bfloat16)
    args = (a, w.t(), mx.swizzle_scales(a_exponent), mx.swizzle_scales(w_exponent), bias)
    assert ops.mxfp8_scaled_mm.explain(*args)["triton"] in ("selected", "lower priority")
    fast, ref = _both(ops.mxfp8_scaled_mm, "triton", *args)
    assert fast.shape == ref.shape == (rows, n) and fast.dtype == torch.bfloat16
    assert ((fast.float() - ref.float()).norm() / ref.float().norm()) < 1e-3


@_needs_e4m3
def test_mxfp8_linear_triton_matches_reference():
    w = QuantizedWeight.from_float(torch.randn(96, 160, device=DEV))  # not a multiple of 128
    x = torch.randn(77, 160, device=DEV)
    q = quantize_static(x, mx.calibrate_block32_exponent(x))
    bias = torch.randn(96, device=DEV)
    ops.reset_call_counts()
    fast, ref = _both(ops.mxfp8_linear, "triton", q, bias, w)
    # Dataclass arguments must resolve to their CUDA device (a pinned impl used to fall back silently).
    assert ops.call_counts()["mxfp8_linear"] == {"triton": 1, "reference": 1}
    assert ((fast.float() - ref.float()).norm() / ref.float().norm()) < 1e-2


_tilelang_gemm = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not platform_for(DEV).supports(Feature.TILELANG, Feature.FP8_E4M3)
    or platform_for(DEV).supports(Feature.WGMMA),
    reason="needs TileLang and E4M3 MMA; sm_90 keeps mxfp8_linear on Triton (measured faster than the TileLang "
    "kernel on an H20)",
)


@_tilelang_gemm
@pytest.mark.parametrize("n,k", [(64, 3200), (196, 2016), (196, 2304), (128, 2016)])  # real DISK / LoFTR shapes
@pytest.mark.parametrize("bias", [False, True])
def test_mxfp8_linear_tilelang_matches_reference(n, k, bias):
    """The batched-chunk K-loop kernel (``backends/tilelang/_gemm_kernels.py``) against the dequantize-then-matmul
    reference, at the large-K shapes it targets (cuBLAS rejects them; below K=2000 this backend declines and
    Triton handles them, see ``backends/tilelang/gemm.py:MIN_K``)."""
    w = QuantizedWeight.from_float(torch.randn(n, k, device=DEV) * 0.3)
    x = torch.randn(4000, k, device=DEV) * 0.3
    q = quantize_static(x, mx.calibrate_block32_exponent(x))
    # bias is padded to the physical (32-padded) out_features before it reaches the op, same as StaticMXFP8Linear
    # pads it once at construction (__init__); an unpadded bias is a caller bug, not something the op handles.
    b = F.pad(torch.randn(n, device=DEV), (0, w.out_features - n)) if bias else None
    ops.reset_call_counts()
    fast, ref = _both(ops.mxfp8_linear, "tilelang", q, b, w)
    assert ops.call_counts()["mxfp8_linear"] == {"tilelang": 1, "reference": 1}
    assert ((fast.float() - ref.float()).norm() / ref.float().norm()) < 1e-2


@_needs_e4m3
def test_mxfp8_linear_dispatch_prefers_tilelang_above_k_threshold():
    """Large-K, cuBLAS-ineligible shapes reach the new kernel through normal dispatch; smaller ones stay on Triton."""
    big = QuantizedWeight.from_float(torch.randn(64, 3200, device=DEV))
    small = QuantizedWeight.from_float(torch.randn(64, 576, device=DEV))
    x_big, x_small = torch.randn(500, 3200, device=DEV), torch.randn(500, 576, device=DEV)
    q_big = quantize_static(x_big, mx.calibrate_block32_exponent(x_big))
    q_small = quantize_static(x_small, mx.calibrate_block32_exponent(x_small))
    ops.reset_call_counts()
    ops.mxfp8_linear(q_big, None, big)
    ops.mxfp8_linear(q_small, None, small)
    if platform_for(DEV).supports(Feature.WGMMA):  # sm_90: Triton for every shape
        assert ops.call_counts()["mxfp8_linear"] == {"triton": 2}
        return
    assert ops.call_counts()["mxfp8_linear"] == {"tilelang": 1, "triton": 1}


@pytest.mark.parametrize("table_dtype", [torch.bfloat16, torch.float32])
def test_rope_qk(table_dtype):
    q = torch.randn(2, 12, 505, 64, device=DEV, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    sin = torch.randn(500, 64, device=DEV, dtype=table_dtype)
    cos = torch.randn_like(sin)
    with torch.inference_mode():
        (fq, fk), (rq, rk) = _both(ops.rope_qk, "triton", q, k, sin, cos)
    # Prefix tokens untouched; the fused kernel may differ by one BF16 ulp (FMA contraction).
    assert torch.equal(fq[:, :, :5], q[:, :, :5]) and torch.equal(fk[:, :, :5], k[:, :, :5])
    tol = 2 * torch.finfo(torch.bfloat16).eps * rq.float().abs().max()
    assert (fq.float() - rq.float()).abs().max() <= tol
    assert (fk.float() - rk.float()).abs().max() <= tol


@pytest.mark.parametrize(
    "channels,hw,radius",
    [(48, (30, 40), 1), (48, (30, 40), 3), (192, (37, 45), 3), (48, (64, 80), 1), (5, (7, 9), 0),
     (256, (13, 11), 2), (512, (40, 40), 7), (512, (23, 19), 3), (384, (17, 15), 5)],
)
@pytest.mark.parametrize("layout", ["nchw", "channels_last"])
def test_local_corr(channels, hw, radius, layout):
    torch.manual_seed(4)
    if layout == "channels_last":  # RoMaV2's refiner: NCHW views of BHWC features, warp a [B, 2, H, W] view
        f0 = torch.randn(2, *hw, channels, device=DEV).permute(0, 3, 1, 2)
        f1 = torch.randn(2, *hw, channels, device=DEV).permute(0, 3, 1, 2)
        warp = (torch.rand(2, 2, *hw, device=DEV) * 2.2 - 1.1).permute(0, 2, 3, 1)  # includes out-of-frame
    else:
        f0 = torch.randn(2, channels, *hw, device=DEV)
        f1 = torch.randn_like(f0)
        warp = torch.rand(2, *hw, 2, device=DEV) * 2.2 - 1.1
    assert ops.local_corr.explain(f0, f1, warp, radius)["triton"] == "selected"
    fast, ref = _both(ops.local_corr, "triton", f0, f1, warp, radius)
    assert fast.shape == (2, (2 * radius + 1) ** 2, *hw) and fast.dtype == torch.float32
    assert fast.is_contiguous()
    # FP32 summation order, plus taps whose coordinate is within ~1e-5 px of an integer (the reference
    # switches corners there, the kernel's shared corners extrapolate by that much).
    assert torch.allclose(fast, ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    "channels,hw",
    [(24, (17, 23)), (32, (37, 53)), (192, (40, 48)), (576, (35, 41)), (1152, (24, 28)), (1408, (20, 20))],
)
def test_depthwise_relu_bf16(channels, hw):
    torch.manual_seed(3)
    x = torch.randn(2, channels, *hw, device=DEV).to(torch.bfloat16).to(memory_format=torch.channels_last)
    dw = (torch.randn(25, channels, device=DEV) * 0.2).to(torch.bfloat16).contiguous()
    dwb = torch.randn(channels, device=DEV, dtype=torch.float32)
    explain = ops.depthwise5x5_relu.explain(x, dw, dwb)
    assert explain.get("cuda") == "selected" or explain["triton"] == "selected"
    fast, ref = _both(ops.depthwise5x5_relu, "triton", x, dw, dwb)
    assert fast.shape == ref.shape and fast.dtype == torch.bfloat16 and fast.is_contiguous()
    assert torch.allclose(fast.float(), ref.float(), atol=2e-2, rtol=1e-2)
    mismatch = (fast != ref).float().mean().item()
    assert mismatch < 5e-3


@pytest.mark.parametrize(
    "channels,hw", [(16, (33, 70)), (32, (37, 53)), (32, (256, 256)), (64, (40, 48)), (64, (130, 97)), (128, (45, 67))]
)
def test_depthwise_relu_pointwise_bf16(channels, hw):
    torch.manual_seed(2)
    x = torch.randn(2, channels, *hw, device=DEV).to(memory_format=torch.channels_last)
    dw = (torch.randn(25, channels, device=DEV) * 0.2).to(torch.bfloat16)
    dwb = torch.randn(channels, device=DEV).to(torch.bfloat16)
    pw = (torch.randn(channels, channels, device=DEV) * 0.2).to(torch.bfloat16).contiguous()
    pwb = torch.randn(channels, device=DEV).to(torch.bfloat16)
    fast, ref = _both(ops.depthwise5x5_relu_pointwise, "triton", x, dw, dwb, pw, pwb)
    assert fast.shape == ref.shape and fast.is_contiguous(memory_format=torch.channels_last)
    # Only FP32 reduction order differs: at most one BF16 ulp.
    assert ((fast.float() - ref.float()).abs() <= ref.float().abs() * 2**-7 + 1e-6).all()


@pytest.mark.parametrize("proj,emb,radius,hw", [(192, 79, 3, (37, 45)), (48, 23, 1, (64, 80)), (12, 8, -1, (50, 70))])
def test_romav2_refiner_input(proj, emb, radius, hw):
    torch.manual_seed(3)
    f_a = torch.randn(2, *hw, proj, device=DEV)
    f_b = torch.randn(2, *hw, proj, device=DEV)
    warp = (torch.rand(2, *hw, 2, device=DEV) * 2.4 - 1.2).contiguous()  # includes out-of-frame
    weight, bias = torch.randn(emb, 2, 1, 1, device=DEV), torch.randn(emb, device=DEV)
    scale = torch.tensor([1.5625, 2.0], device=DEV)
    fast, ref = _both(ops.romav2_refiner_input, "triton", f_a, f_b, warp, weight, bias, scale, radius)
    assert fast.shape == ref.shape and fast.dtype == torch.bfloat16
    # f_a and f_ba are exact; emb/corr differ by FP32 order (and cuDNN TF32 in the reference): <= 1 BF16 ulp
    assert torch.equal(fast[:, : 2 * proj], ref[:, : 2 * proj])
    tail_fast, tail_ref = fast[:, 2 * proj :].float(), ref[:, 2 * proj :].float()
    assert ((tail_fast - tail_ref).abs() <= tail_ref.abs().amax() * 2**-7).all()


@pytest.mark.parametrize("channels,hw,prev_c", [(512, (40, 50), 4), (128, (64, 64), 4), (32, (70, 90), 1)])
def test_romav2_refiner_heads(channels, hw, prev_c):
    torch.manual_seed(4)
    z = (torch.randn(2, channels, *hw, device=DEV) * 0.5).to(torch.bfloat16).contiguous(memory_format=torch.channels_last)
    weight, bias = torch.randn(6, channels, device=DEV) * 0.05, torch.randn(6, device=DEV)
    prev_warp = torch.rand(2, *hw, 2, device=DEV) * 2 - 1
    prev_conf = torch.randn(2, *hw, prev_c, device=DEV)
    with torch.backends.cudnn.flags(allow_tf32=False):  # compare against a true-FP32 reference
        (w1, c1), (w0, c0) = _both(ops.romav2_refiner_heads, "triton", z, weight, bias, prev_warp, prev_conf, 4.0)
    assert w1.shape == w0.shape == (2, *hw, 2) and c1.shape == c0.shape == (2, *hw, 4)
    assert torch.allclose(w1, w0, atol=1e-6, rtol=1e-5)
    assert torch.allclose(c1, c0, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("proj,emb,radius,hw", [(192, 79, 3, (37, 45)), (12, 8, -1, (50, 70))])
def test_romav2_refiner_input_stacked_directions(batch, proj, emb, radius, hw):
    """pair=B: a stack [A-side; B-side] matches image i with image (i + B) % 2B, both directions at once."""
    torch.manual_seed(5)
    stack = torch.randn(2 * batch, *hw, proj, device=DEV)
    warp = (torch.rand(2 * batch, *hw, 2, device=DEV) * 2.4 - 1.2).contiguous()
    weight, bias = torch.randn(emb, 2, 1, 1, device=DEV), torch.randn(emb, device=DEV)
    scale = torch.tensor([1.5625, 2.0], device=DEV)
    fast = ops.romav2_refiner_input.get("triton")(stack, stack, warp, weight, bias, scale, radius, batch)
    ref = ops.romav2_refiner_input.get("reference")(stack, stack, warp, weight, bias, scale, radius, batch)
    # the stacked call must equal two separate one-direction calls
    a, b = stack[:batch], stack[batch:]
    ab = ops.romav2_refiner_input.get("triton")(a, b, warp[:batch], weight, bias, scale, radius)
    ba = ops.romav2_refiner_input.get("triton")(b, a, warp[batch:], weight, bias, scale, radius)
    assert torch.equal(fast[:batch], ab) and torch.equal(fast[batch:], ba)
    assert torch.equal(fast[:, : 2 * proj], ref[:, : 2 * proj])
    tail_fast, tail_ref = fast[:, 2 * proj :].float(), ref[:, 2 * proj :].float()
    assert ((tail_fast - tail_ref).abs() <= tail_ref.abs().amax() * 2**-7).all()


@pytest.mark.parametrize("k,p,rows", [(64, 12, 5000), (32, 8, 777), (128, 16, 4096)])
def test_linear_fp32_small_n(k, p, rows):
    x = torch.randn(2, rows // 2 + 1, k, device=DEV).to(torch.bfloat16)
    weight, bias = torch.randn(p, k, device=DEV) * 0.1, torch.randn(p, device=DEV)
    with torch.backends.cudnn.flags(allow_tf32=False):
        fast, ref = _both(ops.linear_fp32, "triton", x, weight, bias)
    assert fast.shape == ref.shape == (2, rows // 2 + 1, p) and fast.dtype == torch.float32
    assert torch.allclose(fast, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.sm120
@pytest.mark.parametrize("batch,hw", [(1, (37, 45)), (2, (64, 64)), (2, (100, 33))])
def test_depthwise5x5_relu_pointwise_mxfp8_fused(batch, hw):
    """The fused kernel equals depthwise5x5_relu_mxfp8 -> mxfp8_scaled_mm (up to BF16 rounding of a
    different FP32 summation order)."""
    torch.manual_seed(6)
    channels = 128
    x = torch.randn(batch, channels, *hw, device=DEV).to(torch.bfloat16).to(memory_format=torch.channels_last)
    dw = (torch.randn(25, channels, device=DEV) * 0.3).to(torch.bfloat16)
    dwb = torch.randn(channels, device=DEV).to(torch.bfloat16)
    weight, exponent = mx.quantize_dynamic_2d(torch.randn(channels, channels, device=DEV) * 0.1)
    args = (
        x, dw, dwb, weight, mx.swizzle_scales(exponent), (exponent.to(torch.int16) + 127).to(torch.uint8),
        torch.randn(channels, device=DEV).to(torch.bfloat16),
    )
    fast, ref = _both(ops.depthwise5x5_relu_pointwise_mxfp8, "triton_fused", *args)
    assert fast.shape == ref.shape and fast.dtype == torch.bfloat16
    assert ((fast.float() - ref.float()).abs() <= ref.float().abs() * 2**-7 + 1e-6).all()


@pytest.mark.parametrize("n", [1, 777, 20000])
def test_kde_density(n):
    torch.manual_seed(7)
    centers = torch.rand(20, 4, device=DEV) * 2 - 1
    x = (centers[torch.randint(0, 20, (n,), device=DEV)] + torch.randn(n, 4, device=DEV) * 0.08).clamp(-1, 1)
    fast = ops.kde_density.get("triton")(x)
    exact = torch.exp(-torch.cdist(x.double(), x.double()) ** 2 / 0.02).sum(-1)
    assert fast.dtype == torch.float16 and fast.shape == (n,)
    # FP32 accumulation: only the FP16 output rounding remains (the reference FP16 matrix is ~1e-1 off)
    assert ((fast.double() - exact).abs() / exact).max() < 1e-3


@pytest.mark.parametrize("rows,k,n", [(3000, 256, 192), (5000, 128, 48), (77, 64, 40)])
def test_linear_fp32_split_close_to_fp32(rows, k, n):
    torch.manual_seed(0)
    x = torch.randn(rows, k, device=DEV).bfloat16()
    w, b = torch.randn(n, k, device=DEV) * 0.1, torch.randn(n, device=DEV)
    got = ops.linear_fp32.get("triton_split")(x, w, b)
    want = ops.linear_fp32.get("reference")(x, w, b)
    assert got.dtype == torch.float32 and ((got - want).norm() / want.norm()) < 1e-5


@pytest.mark.parametrize("impl,tol", [("sage", 0.02), ("sage-fp8", 0.06)])
def test_sdpa_sage_close_to_sdpa(impl, tol):
    pytest.importorskip("sageattention")
    torch.manual_seed(0)
    qkv = torch.randn(2, 700, 3, 12, 64, device=DEV, dtype=torch.bfloat16)
    q, k, v = qkv.permute(2, 0, 3, 1, 4)  # strided views, as the transformer block passes them
    want = ops.sdpa.get("reference")(q, k, v).float()
    got = ops.sdpa.get(impl)(q, k, v).float()
    assert got.shape == want.shape and ((got - want).norm() / want.norm()) < tol


def _deformable_inputs(batch=2, heads=8, dim=32, levels=((24, 32), (12, 16), (6, 8), (3, 4)), points=4, dtype=torch.bfloat16):
    torch.manual_seed(0)
    tokens = sum(h * w for h, w in levels)
    value = torch.randn(batch, tokens, heads, dim, device=DEV).to(dtype)
    width = heads * len(levels) * points
    proj = (torch.randn(batch, tokens, width * 3, device=DEV) * 3).to(dtype)  # fused [offsets | logits] projection
    offsets = proj[..., : width * 2].view(batch, tokens, heads, len(levels), points, 2)
    logits = proj[..., width * 2 :].view(batch, tokens, heads, len(levels), points)
    reference = torch.rand(batch, tokens, 2, device=DEV) * 1.2 - 0.1  # some samples fall outside the map
    return value, offsets, logits, reference, levels


def _detr_core(value, shapes, locations, weights):
    """Deformable DETR's ``ms_deform_attn_core_pytorch`` (the RDD reference path), for cross-checking."""
    n, _, m, d = value.shape
    _, lq, _, levels, points, _ = locations.shape
    value_list = value.split([h * w for h, w in shapes], dim=1)
    grids = 2 * locations - 1
    sampled = []
    for level, (h, w) in enumerate(shapes):
        v = value_list[level].flatten(2).transpose(1, 2).reshape(n * m, d, h, w)
        g = grids[:, :, :, level].transpose(1, 2).flatten(0, 1)
        sampled.append(F.grid_sample(v, g, mode="bilinear", padding_mode="zeros", align_corners=False))
    weights = weights.transpose(1, 2).reshape(n * m, 1, lq, levels * points)
    out = (torch.stack(sampled, dim=-2).flatten(-2) * weights).sum(-1).view(n, m * d, lq)
    return out.transpose(1, 2)


def test_deformable_attention_reference_matches_detr_core():
    value, offsets, logits, reference, shapes = _deformable_inputs(dtype=torch.float32)
    weights = torch.softmax(logits.flatten(-2), -1).view_as(logits)
    normalizer = torch.tensor([[w, h] for h, w in shapes], device=DEV, dtype=torch.float32)
    locations = reference[:, :, None, None, None, :] + offsets / normalizer[None, None, None, :, None, :]
    expected = _detr_core(value, shapes, locations, weights)
    out = ops.deformable_attention.get("reference")(value, offsets, logits, reference, shapes, softmax=True)
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("softmax", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_deformable_attention_triton(softmax, dtype):
    value, offsets, logits, reference, shapes = _deformable_inputs(dtype=dtype)
    weights = logits if softmax else torch.softmax(logits.float().flatten(-2), -1).view_as(logits)
    ops.reset_call_counts()
    fast, ref = _both(ops.deformable_attention, "triton", value, offsets, weights, reference, shapes, softmax)
    assert ops.call_counts()["deformable_attention"] == {"triton": 1, "reference": 1}
    tol = 1e-2 if dtype == torch.bfloat16 else 1e-5  # output rounding only (FP32 accumulation in both)
    torch.testing.assert_close(fast.float(), ref.float(), atol=tol, rtol=tol)


def test_deformable_attention_compiles_without_fallback():
    value, offsets, logits, reference, shapes = _deformable_inputs()
    compiled = torch.compile(lambda *a: ops.deformable_attention(*a, shapes, softmax=True), fullgraph=True)
    with torch.inference_mode():
        out = compiled(value, offsets, logits, reference)
        ref = ops.deformable_attention.get("reference")(value, offsets, logits, reference, shapes, softmax=True)
    torch.testing.assert_close(out.float(), ref.float(), atol=1e-2, rtol=1e-2)


@_needs_e4m3
def test_quantize_mxfp8():
    x = torch.randn(300, 96, device=DEV, dtype=torch.bfloat16) * 5
    exponent = mx.calibrate_block32_exponent(x.float())
    fast, ref = _both(ops.quantize_mxfp8, "triton", x, exponent)
    assert torch.equal(fast.values.view(torch.uint8), ref.values.view(torch.uint8))


@pytest.mark.parametrize("channels", [16, 48, 96, 257])
@pytest.mark.parametrize("fmt", ["int8", pytest.param("mxfp8", marks=_needs_e4m3)])
def test_quantize_channels_first_view(channels, fmt):
    """The channels-last view of NCHW memory (quantized convolutions' input) is read in place: bytes equal to
    quantizing the packed copy, and to the reference."""
    torch.manual_seed(0)
    x = torch.randn(2, channels, 17, 19, device=DEV, dtype=torch.bfloat16) * 5
    view = x.permute(0, 2, 3, 1)
    assert not view.is_contiguous()
    if fmt == "int8":
        op, scale = ops.quantize_int8, torch.tensor(0.04, device=DEV)
    else:
        op, scale = ops.quantize_mxfp8, mx.calibrate_block32_exponent(view.reshape(-1, channels).float())
    fast, ref = _both(op, "triton", view, scale)
    packed = op.get("triton")(view.contiguous(), scale)
    assert fast.values.is_contiguous() and fast.values.shape == packed.values.shape == ref.values.shape
    assert torch.equal(fast.values.view(torch.uint8), packed.values.view(torch.uint8))
    assert torch.equal(fast.values.view(torch.uint8), ref.values.view(torch.uint8))


@_needs_e4m3
def test_layernorm_quantize_input_bias_and_dense_output():
    torch.manual_seed(0)
    x = torch.randn(333, 256, device=DEV, dtype=torch.bfloat16) * 3
    r, bias = torch.randn_like(x), torch.randn(256, device=DEV, dtype=torch.bfloat16)
    w, b = torch.randn(256, device=DEV), torch.randn(256, device=DEV)
    exponent = mx.calibrate_block32_exponent(torch.randn(8, 256) * 2).to(DEV)
    (fast, fast_dense), (ref, ref_dense) = _both(
        ops.layernorm_quantize, "triton", x, r, w, b, 1e-5, exponent, input_bias=bias, return_dense=True
    )
    assert _mismatch(fast.values, ref.values) < 1e-4
    torch.testing.assert_close(fast_dense, ref_dense, atol=0.02, rtol=0.01)


@_needs_e4m3
def test_gelu_quantize_input_bias():
    x = torch.randn(257, 1024, device=DEV, dtype=torch.bfloat16) * 4
    bias = torch.randn(1024, device=DEV, dtype=torch.bfloat16)
    exponent = mx.calibrate_block32_exponent(F.gelu(x.float() + bias.float())).to(DEV)
    fast, ref = _both(ops.gelu_quantize, "triton", x, exponent, "none", input_bias=bias)
    assert _mismatch(fast.values, ref.values) < 1e-4


@pytest.mark.parametrize(
    "cin,cout,kh,kw,sh,sw,ph,pw,dh,dw",
    [
        (64, 64, 3, 3, 1, 1, 1, 1, 1, 1),
        (48, 40, 3, 3, 1, 1, 1, 1, 1, 1),  # Cin not a multiple of 32
        (16, 24, 3, 3, 1, 1, 1, 1, 1, 1),  # Cin < 32 (tl.dot's K minimum)
        (64, 64, 1, 1, 1, 1, 0, 0, 1, 1),  # 1x1
        (32, 32, 3, 3, 2, 2, 1, 1, 1, 1),  # stride 2
        (32, 32, 3, 3, 1, 1, 2, 2, 2, 2),  # dilation 2
        (8, 16, 7, 7, 2, 2, 3, 3, 1, 1),  # 7x7 stride 2 (loftr-like stem), Cin < 32
        (196, 128, 3, 3, 1, 1, 1, 1, 1, 1),  # Cin > 128, not a multiple of the 64/128 chunk (LoFTR)
        (512, 64, 3, 3, 1, 1, 1, 1, 1, 1),  # four 128-channel chunks per tap (VGG conv4)
        (96, 64, 5, 5, 1, 1, 2, 2, 1, 1),  # 5x5, Cin a multiple of neither 64 nor 128 (DISK)
    ],
)
@pytest.mark.parametrize("has_bias", [True, False])
def test_int8_conv2d(cin, cout, kh, kw, sh, sw, ph, pw, dh, dw, has_bias):
    torch.manual_seed(0)
    x = torch.randint(-127, 127, (2, 17, 19, cin), dtype=torch.int8, device=DEV)
    weight = torch.randint(-127, 127, (cout, kh * kw * cin), dtype=torch.int8, device=DEV)
    a_scale = torch.tensor(0.017, device=DEV)
    w_scale = torch.rand(cout, device=DEV) * 0.01 + 0.001
    bias = torch.randn(cout, device=DEV, dtype=torch.bfloat16) if has_bias else None
    fast, ref = _both(
        ops.int8_conv2d, "triton", x, weight, a_scale, w_scale, bias, kh, kw, sh, sw, ph, pw, dh, dw
    )
    assert fast.shape == ref.shape
    assert torch.equal(fast, ref)  # exact INT32 accumulation and a non-contracted epilogue, whatever the config
    # ReLU epilogue: the same bits as a separate ReLU on the plain result (it commutes with the BF16 rounding)
    fused = ops.int8_conv2d.get("triton")(x, weight, a_scale, w_scale, bias, kh, kw, sh, sw, ph, pw, dh, dw, relu=True)
    assert torch.equal(fused, F.relu(fast))


@pytest.mark.parametrize("batch,height,width", [(1, 18, 22), (2, 36, 70), (1, 6, 130), (1, 2, 2)])
@pytest.mark.parametrize("cin,cout,k", [(64, 64, 3), (64, 128, 3), (32, 48, 3), (96, 64, 1)])
@pytest.mark.parametrize("relu", [True, False])
def test_int8_conv2d_maxpool(batch, height, width, cin, cout, k, relu):
    """The conv's epilogue pool: ``out`` is the plain conv's bits and ``pooled`` the Triton quantize of its 2x2 max
    pool, whichever tile the autotuner picks (sizes that are not multiples of the tile's column segment included)."""
    torch.manual_seed(0)
    x = torch.randint(-127, 127, (batch, height, width, cin), dtype=torch.int8, device=DEV)
    weight = torch.randint(-127, 127, (cout, k * k * cin), dtype=torch.int8, device=DEV)
    a_scale, out_scale = torch.tensor(0.017, device=DEV), torch.tensor(0.9, device=DEV)
    w_scale = torch.rand(cout, device=DEV) * 0.01 + 0.001
    bias = torch.randn(cout, device=DEV, dtype=torch.bfloat16)
    args = (x, weight, a_scale, w_scale, bias, k, k, 1, 1, k // 2, k // 2, 1, 1)
    out, pooled = ops.int8_conv2d_maxpool.get("triton")(*args, relu=relu, out_scale=out_scale)
    plain = ops.int8_conv2d.get("triton")(*args, relu=relu)
    unfused = ops.quantize_int8.get("triton")(F.max_pool2d(plain.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1), out_scale)
    assert out.dtype == torch.bfloat16 and pooled.dtype == torch.int8 and pooled.shape == (batch, height // 2, width // 2, cout)
    assert torch.equal(out, plain) and torch.equal(pooled, unfused.values)
    ref_out, ref_pooled = ops.int8_conv2d_maxpool.get("reference")(*args, relu=relu, out_scale=out_scale)
    assert torch.equal(out, ref_out) and (pooled.int() - ref_pooled.int()).abs().max() <= 1  # reciprocal vs division


def test_int8_conv2d_maxpool_odd_size_takes_the_reference():
    x = torch.randint(-127, 127, (1, 9, 10, 32), dtype=torch.int8, device=DEV)
    weight = torch.randint(-127, 127, (32, 9 * 32), dtype=torch.int8, device=DEV)
    args = (x, weight, torch.tensor(0.017, device=DEV), torch.rand(32, device=DEV) * 0.01, None, 3, 3, 1, 1, 1, 1, 1, 1)
    assert not ops.int8_conv2d_maxpool.supports(*args, relu=True, out_scale=torch.tensor(0.9, device=DEV))
    out, pooled = ops.int8_conv2d_maxpool(*args, relu=True, out_scale=torch.tensor(0.9, device=DEV))
    assert out.shape == (1, 9, 10, 32) and pooled.shape == (1, 4, 5, 32)


_needs_stem_tc = pytest.mark.skipif(
    not torch.cuda.is_available() or platform_for(DEV).capability not in ((8, 9), (9, 0), (12, 0)),
    reason="the tensor-core stem is registered for sm_89 / sm_90 / sm_120 only",
)
_needs_patch_embed_tc = pytest.mark.skipif(
    not torch.cuda.is_available() or platform_for(DEV).capability not in ((8, 9), (9, 0), (12, 0)),
    reason="the cuBLAS patch embedding is registered for sm_89 / sm_90 / sm_120 only",
)


@_needs_stem_tc
@pytest.mark.parametrize("batch,height,width", [(1, 17, 50), (2, 40, 129), (1, 224, 300)])
@pytest.mark.parametrize("cout", [64, 32])
def test_conv2d_small_cin_quantize_int8(batch, height, width, cout):
    """3-channel first conv on tensor cores: the INT8 maps of the reference chain (cuDNN + bias + ReLU + quantize) up to
    the FP32 summation order, which flips a conv output by one BF16 ulp on ~2e-7 of the elements (one INT8 step)."""
    torch.manual_seed(0)
    x = torch.randn(batch, 3, height, width, device=DEV).bfloat16()
    weight = (torch.randn(cout, 3, 3, 3, device=DEV) * 0.3).bfloat16()
    bias = torch.randn(cout, device=DEV).bfloat16()
    scale = torch.tensor(0.04, device=DEV)
    fast = ops.conv2d_small_cin_quantize_int8.get("triton")(x, scale, weight, bias)
    ref = ops.conv2d_small_cin_quantize_int8.get("reference")(x, scale, weight, bias)
    assert fast.values.shape == (batch, height, width, cout) and fast.scale is scale
    assert (fast.values.int() - ref.values.int()).abs().max() <= 1 and _mismatch(fast.values, ref.values) < 1e-4
    bound = ops.conv2d_small_cin_quantize_int8.bind(weight, bias).warmup()
    assert bound.primary == "triton" and torch.equal(bound(x, scale).values, fast.values)


@_needs_patch_embed_tc
@pytest.mark.parametrize("hw", [(28, 42), (56, 28), (14, 14)])
def test_patch_embed_tokens(hw):
    """Patch embedding as a GEMM into the token buffer: the reference's tokens up to the summation order (1 BF16 ulp)."""
    torch.manual_seed(0)
    h, w = hw
    image = torch.randn(1, 3, h * 14, w * 14, device=DEV).bfloat16()
    weight = (torch.randn(1024, 3, 14, 14, device=DEV) * 0.03).bfloat16()
    bias, cls = (torch.randn(1024, device=DEV) * 0.5).bfloat16(), torch.randn(1, 1, 1024, device=DEV).bfloat16()
    pos = (torch.randn(1, 1 + h * w, 1024, device=DEV) * 0.5).bfloat16()
    fast = ops.patch_embed_tokens.get("cublas")(image, cls, pos, weight, bias)
    ref = ops.patch_embed_tokens.get("reference")(image, cls, pos, weight, bias)
    assert fast.shape == ref.shape == (1, 1 + h * w, 1024) and fast.dtype == torch.bfloat16
    assert torch.equal(fast[:, 0], ref[:, 0])
    err = (fast.float() - ref.float()).abs()
    assert err.max() <= 0.04 and (err > 0).float().mean() < 1e-2  # a BF16 ulp or two of the intermediate sums (|x| < 4)
    bound = ops.patch_embed_tokens.bind(weight, bias).warmup()
    assert bound.primary == "cublas" and torch.equal(bound(image, cls, pos), fast)
    batch2 = ops.patch_embed_tokens(image.expand(2, -1, -1, -1).contiguous(), cls, pos, weight, bias)
    assert batch2.shape == (2, 1 + h * w, 1024)  # batch > 1 takes the reference


@_needs_patch_embed_tc
def test_patch_embed_tokens_compiles():
    torch.manual_seed(0)
    image = torch.randn(1, 3, 56, 84, device=DEV).bfloat16()
    weight, bias = (torch.randn(1024, 3, 14, 14, device=DEV) * 0.05).bfloat16(), torch.randn(1024, device=DEV).bfloat16()
    cls, pos = torch.randn(1, 1, 1024, device=DEV).bfloat16(), torch.randn(1, 1 + 4 * 6, 1024, device=DEV).bfloat16()
    bound = ops.patch_embed_tokens.bind(weight, bias).warmup()
    compiled = torch.compile(lambda x: bound(x, cls, pos), fullgraph=True)
    torch.testing.assert_close(compiled(image), bound(image, cls, pos), atol=0.04, rtol=2**-7)  # Inductor fuses the BF16 adds (<= 1 BF16 ulp)


@pytest.mark.parametrize("batch,height,width", [(1, 8, 40), (2, 13, 37), (1, 120, 160)])
@pytest.mark.parametrize("channels", [64, 32])
def test_bias_relu_quantize_int8(batch, height, width, channels):
    """cuDNN's bias-free output -> bias (BF16 rounding), ReLU, quantize: the reference's bits (a BF16 add, ReLU and the
    static quantize with the same reciprocal multiply)."""
    torch.manual_seed(0)
    raw = (torch.randn(batch, channels, height, width, device=DEV) * 3).bfloat16()
    bias = torch.randn(channels, device=DEV).bfloat16()
    scale = torch.tensor(0.05, device=DEV)
    fast, ref = _both(ops.bias_relu_quantize_int8, "triton", raw, bias, scale)
    assert fast.values.shape == (batch, height, width, channels) and fast.scale is scale
    assert (fast.values.int() - ref.values.int()).abs().max() <= 1 and _mismatch(fast.values, ref.values) < 1e-3
    unfused = ops.quantize_int8.get("triton")(F.relu(raw + bias.view(1, -1, 1, 1)).permute(0, 2, 3, 1), scale)
    assert torch.equal(fast.values, unfused.values)  # the layer-by-layer path it replaces


@pytest.mark.sm120
@pytest.mark.parametrize(
    "cin,cout,kh,kw,sh,sw,ph,pw,dh,dw",
    [
        (64, 64, 3, 3, 1, 1, 1, 1, 1, 1),
        (224, 128, 3, 3, 1, 1, 1, 1, 1, 1),  # LoFTR's 196 channels padded to 224: 32- and 64-channel chunks only
        (512, 64, 3, 3, 1, 1, 1, 1, 1, 1),  # 128-channel chunks (VGG conv4)
        (96, 64, 5, 5, 1, 1, 2, 2, 1, 1),  # 5x5 (DISK)
        (64, 196, 3, 3, 2, 2, 1, 1, 1, 1),  # stride 2, Cout not a multiple of the tile
        (32, 32, 3, 3, 1, 1, 2, 2, 2, 2),  # dilation 2
        (128, 128, 1, 1, 1, 1, 0, 0, 1, 1),  # 1x1
    ],
)
@pytest.mark.parametrize("has_bias", [True, False])
def test_mxfp8_conv2d_scaled(cin, cout, kh, kw, sh, sw, ph, pw, dh, dw, has_bias):
    """Block-scaled MMA implicit GEMM vs the reference (im2col + MXFP8 linear): same E4M3 operands and scales, FP32
    accumulation in a different order."""
    torch.manual_seed(0)
    x = (torch.randn(2, 17, 19, cin, device=DEV) * 3).to(torch.float8_e4m3fn)
    channel_exponent = torch.randint(-6, 3, (cin // 32,), dtype=torch.int8, device=DEV)
    weight = (torch.randn(cout, kh * kw * cin, device=DEV) * 2).to(torch.float8_e4m3fn)
    weight_exponent = torch.randint(-9, -3, (cout, kh * kw * cin // 32), dtype=torch.int8, device=DEV)
    bias = torch.randn(cout, device=DEV, dtype=torch.bfloat16) if has_bias else None
    args = (x, channel_exponent, weight, weight_exponent, bias, kh, kw, sh, sw, ph, pw, dh, dw)
    fast, ref = _both(ops.mxfp8_conv2d, "triton_scaled", *args)
    assert fast.shape == ref.shape
    assert ((fast.float() - ref.float()).norm() / ref.float().norm()) < 1e-3
    fused = ops.mxfp8_conv2d.get("triton_scaled")(*args, relu=True)
    assert torch.equal(fused, F.relu(fast))
    if cout % 32 == 0:
        out_exp = torch.randint(-6, 3, (cout // 32,), dtype=torch.int8, device=DEV)
        chained = ops.mxfp8_conv2d.get("triton_scaled")(*args, relu=True, out_exponent=out_exp)
        expected = ops.quantize_mxfp8.get("triton")(fused, out_exp).values
        assert chained.dtype == torch.float8_e4m3fn and torch.equal(chained.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("impl", ["triton", "cublas"])
def test_int8_linear_relu(impl):
    torch.manual_seed(0)
    a = torch.randint(-127, 127, (300, 256), dtype=torch.int8, device=DEV)
    weight = torch.randint(-127, 127, (96, 256), dtype=torch.int8, device=DEV)
    a_scale, w_scale = torch.tensor(0.02, device=DEV), torch.rand(96, device=DEV) * 0.01
    bias = torch.randn(96, device=DEV, dtype=torch.bfloat16)
    plain = ops.int8_linear.get(impl)(a, weight, a_scale, w_scale, bias)
    fused, ref = _both(ops.int8_linear, impl, a, weight, a_scale, w_scale, bias, relu=True)
    assert torch.equal(fused, F.relu(plain))
    torch.testing.assert_close(fused, ref)


@pytest.mark.parametrize("fmt", ["int8", "mxfp8"])
def test_layernorm_quantize_return_sum(fmt):
    """``return_sum``: the residual stream ``value + residual`` with exactly a BF16 add's rounding."""
    torch.manual_seed(0)
    x = torch.randn(333, 1024, device=DEV, dtype=torch.bfloat16) * 3
    r = torch.randn_like(x) * 10
    w, b = torch.randn(1024, device=DEV, dtype=torch.bfloat16), torch.randn(1024, device=DEV, dtype=torch.bfloat16)
    if fmt == "int8":
        op, scale = ops.layernorm_quantize_int8, torch.tensor(0.05, device=DEV)
    else:
        op, scale = ops.layernorm_quantize, mx.calibrate_block32_exponent(torch.randn(8, 1024) * 2).to(DEV)
    (fast, fast_sum), (ref, ref_sum) = _both(op, "triton", x, r, w, b, 1e-6, scale, return_sum=True)
    plain = op.get("triton")(x, r, w, b, 1e-6, scale)
    assert torch.equal(fast_sum, x + r) and torch.equal(ref_sum, x + r)
    assert torch.equal(fast.values.view(torch.uint8), plain.values.view(torch.uint8))
    assert _mismatch(fast.values, ref.values) < 1e-4


@pytest.mark.parametrize("impl", [pytest.param("triton", marks=pytest.mark.sm120), "triton_mma"])
@pytest.mark.parametrize("rows", [1, 200, 4099])
def test_mxfp8_gelu_mlp_matches_two_linears(rows, impl):
    if not platform_for(DEV).supports(Feature.FP8_E4M3):
        pytest.skip("needs E4M3 MMA (sm_89+)")
    torch.manual_seed(0)
    w1 = QuantizedWeight.from_float(torch.randn(1024, 256, device=DEV) * 0.05)
    w2 = QuantizedWeight.from_float(torch.randn(256, 1024, device=DEV) * 0.05)
    b1 = torch.randn(1024, device=DEV) * 0.1
    x = torch.randn(rows, 256, device=DEV, dtype=torch.bfloat16)
    q = quantize_static(x, mx.calibrate_block32_exponent(x.float()))
    hidden_exponent = mx.calibrate_block32_exponent(F.gelu(torch.randn(64, 1024) * 2)).to(DEV)
    fast, ref = _both(ops.mxfp8_gelu_mlp, impl, q, w1, b1, hidden_exponent, w2)
    if impl == "triton_mma":  # one E4M3 MMA per scale block, scaled and summed in FP32: the per-op kernels' numerics
        linear = ops.mxfp8_linear.get("triton")
        if platform_for(DEV).supports(Feature.WGMMA):
            # sm_90: Triton lowers tiles of 64+ rows to wgmma and smaller ones to mma.sync, and the two E4M3 MMAs
            # round differently (H20, the 256 -> 1024 linear: wgmma differs from the exactly rounded BF16 result in
            # 2.6% of the outputs, mma.sync in 4 of 4.2M). Give the per-op kernels the fused kernel's 32-row tiles.
            from flashim.backends.triton.gemm import MLP_MMA_TILE, fp8_gemm_bf16

            def linear(activation, bias, weight):
                return fp8_gemm_bf16(activation, weight, bias, config=(MLP_MMA_TILE["block_m"], 64, 32, 4, 3))

        hidden = linear(q, None, w1)
        chain = linear(ops.gelu_quantize.get("triton")(hidden, hidden_exponent, input_bias=b1), None, w2)
        assert torch.equal(fast, chain)
        assert ((fast.float() - ref.float()).norm() / ref.float().norm()) < 1e-2
        return
    # Same rounding points; FP32 accumulation order differs only inside each block-scaled MMA.
    assert ((fast.float() - ref.float()).norm() / ref.float().norm()) < 1e-3


@pytest.mark.parametrize("rows", [1, 200, 4099])
def test_mxfp8_gelu_mlp_dispatches_to_the_per_op_chain_on_sm90(rows):
    """Hopper: the op runs ``mxfp8_linear -> gelu_quantize -> mxfp8_linear`` (wgmma tiles; faster than the fused kernel
    there), so its output is the per-op kernels' output bit for bit."""
    if not platform_for(DEV).supports(Feature.WGMMA):
        pytest.skip("sm_90 only")
    torch.manual_seed(0)
    w1 = QuantizedWeight.from_float(torch.randn(1024, 256, device=DEV) * 0.05)
    w2 = QuantizedWeight.from_float(torch.randn(256, 1024, device=DEV) * 0.05)
    b1 = torch.randn(1024, device=DEV) * 0.1
    x = torch.randn(rows, 256, device=DEV, dtype=torch.bfloat16)
    q = quantize_static(x, mx.calibrate_block32_exponent(x.float()))
    hidden_exponent = mx.calibrate_block32_exponent(F.gelu(torch.randn(64, 1024) * 2)).to(DEV)
    ops.reset_call_counts()
    fast = ops.mxfp8_gelu_mlp(q, w1, b1, hidden_exponent, w2)
    assert ops.call_counts()["mxfp8_gelu_mlp"] == {"triton_chain": 1}
    linear = ops.mxfp8_linear.get("triton")
    hidden = linear(q, None, w1)
    chain = linear(ops.gelu_quantize.get("triton")(hidden, hidden_exponent, input_bias=b1), None, w2)
    assert torch.equal(fast, chain)
    ref = ops.mxfp8_gelu_mlp.get("reference")(q, w1, b1, hidden_exponent, w2)
    assert ((fast.float() - ref.float()).norm() / ref.float().norm()) < 1e-2


@pytest.mark.parametrize("k,dtype", [(5, torch.bfloat16), (3, torch.float32), (1, torch.bfloat16)])
def test_conv2d_at_points_matches_dense(k, dtype):
    """The convolution read at given pixels (borders included) equals the dense FP32 convolution indexed there."""
    torch.manual_seed(0)
    x = torch.randn(1, 24, 37, 45, device=DEV).to(dtype)
    weight, bias = torch.randn(16, 24, k, k, device=DEV), torch.randn(16, device=DEV)
    points = torch.cat([torch.randint(0, 45, (300, 1)), torch.randint(0, 37, (300, 1))], 1).to(DEV)
    points[:4] = torch.tensor([[0, 0], [44, 36], [0, 36], [44, 0]], device=DEV)  # corners: padding taps
    # FP64: cuDNN's FP32 convolution is not a full-precision oracle everywhere. On a Jetson AGX Thor (sm_110, cuDNN
    # 9.19) it stays at TF32 accuracy with ``allow_tf32`` off: 7e-3 of the output's standard deviation on this case.
    dense = F.conv2d(x.double(), weight.double(), bias.double(), padding=k // 2)[0][:, points[:, 1], points[:, 0]].t()
    out = ops.conv2d_at_points(x, weight, bias, points)
    dense = dense.to(out.dtype)
    torch.testing.assert_close(out, dense, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("k,hw,dtype", [(5, (37, 45), torch.bfloat16), (3, (130, 70), torch.float32), (1, (64, 90), torch.bfloat16)])
def test_conv2d_single_output(k, hw, dtype):
    torch.manual_seed(0)
    x = torch.randn(2, 12, *hw, device=DEV).to(dtype)
    weight, bias = torch.randn(1, 12, k, k, device=DEV) * 0.1, torch.randn(1, device=DEV)
    exact = F.conv2d(x.double(), weight.double(), bias.double(), padding=k // 2)
    for view in (x, x.contiguous(memory_format=torch.channels_last)):
        out = ops.conv2d_single_output.get("triton")(view, weight, bias)
        assert out.dtype == torch.float32 and out.shape == exact.shape
        assert ((out.double() - exact).abs().max() / exact.abs().max()) < 1e-5  # full FP32, not TF32


@pytest.mark.parametrize(
    "k,shape,dtype",
    [(5, (2, 12, 37, 72), torch.bfloat16), (5, (1, 81, 130, 264), torch.bfloat16), (3, (2, 33, 61, 88), torch.float32),
     (5, (1, 80, 50, 64), torch.float16)],
)
def test_conv2d_single_output_cuda(k, shape, dtype):
    """The CUDA C++ stencil: ragged tiles, a partial last channel stage, batch > 1, a channel-slice view (strided
    planes), the dtype it reads."""
    from flashim.backends.cuda import conv as cuda_conv

    if not cuda_conv._available():
        pytest.skip("nvcc unavailable")
    torch.manual_seed(0)
    b, c, h, w = shape
    x = torch.randn(b, c + 3, h, w, device=DEV).to(dtype)[:, 1 : 1 + c]
    weight, bias = torch.randn(1, c, k, k, device=DEV) * 0.1, torch.randn(1, device=DEV)
    assert ops.conv2d_single_output.explain(x, weight, bias)["cuda"] == "selected"
    exact = F.conv2d(x.double(), weight.double(), bias.double(), padding=k // 2)
    out = ops.conv2d_single_output.get("cuda")(x, weight, bias)
    assert out.dtype == torch.float32 and out.shape == exact.shape
    assert ((out.double() - exact).abs().max() / exact.abs().max()) < 1e-5


@pytest.mark.parametrize("fmt", ["int8", "mxfp8"])
@pytest.mark.parametrize("layout", ["nhwc", "nchw"])
def test_conv2d_residual_relu_epilogue(fmt, layout):
    """``relu(conv + residual)`` with the residual in the epilogue: one BF16 rounding instead of two, so within one
    BF16 ulp of the reference (which rounds the convolution first)."""
    torch.manual_seed(0)
    cin, cout = 64, 96
    residual = torch.randn(2, cout, 17, 19, device=DEV, dtype=torch.bfloat16)
    residual = residual.contiguous(memory_format=torch.channels_last) if layout == "nhwc" else residual
    if fmt == "int8":
        x = torch.randint(-127, 127, (2, 17, 19, cin), dtype=torch.int8, device=DEV)
        weight = torch.randint(-127, 127, (cout, 9 * cin), dtype=torch.int8, device=DEV)
        args = (x, weight, torch.tensor(0.002, device=DEV), torch.rand(cout, device=DEV) * 0.001,
                torch.randn(cout, device=DEV, dtype=torch.bfloat16), 3, 3, 1, 1, 1, 1, 1, 1)
        op, impl = ops.int8_conv2d, "triton"
    else:
        if not platform_for(DEV).supports(Feature.MXFP8_SCALED_MM):
            pytest.skip("needs block-scaled MXFP8")
        x = (torch.randn(2, 17, 19, cin, device=DEV) * 3).to(torch.float8_e4m3fn)
        weight = (torch.randn(cout, 9 * cin, device=DEV) * 2).to(torch.float8_e4m3fn)
        args = (x, torch.randint(-6, 0, (cin // 32,), dtype=torch.int8, device=DEV), weight,
                torch.randint(-9, -5, (cout, 9 * cin // 32), dtype=torch.int8, device=DEV),
                torch.randn(cout, device=DEV, dtype=torch.bfloat16), 3, 3, 1, 1, 1, 1, 1, 1)
        op, impl = ops.mxfp8_conv2d, "triton_scaled"
    fused, ref = _both(op, impl, *args, relu=True, residual=residual.permute(0, 2, 3, 1))
    assert fused.shape == ref.shape and (fused >= 0).all()
    # the reference rounds the convolution to BF16 before adding: its error scales with the operands, not the sum
    plain = op.get(impl)(*args)
    bound = (plain.float().abs() + residual.permute(0, 2, 3, 1).float().abs()) * 2**-7 + 1e-6
    assert ((fused.float() - ref.float()).abs() <= bound).all()


@pytest.mark.parametrize("batch,tokens,heads,dim", [(2, 4096, 4, 64), (1, 3614, 4, 64), (2, 777, 1, 96)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("table_dtype", [torch.float32, torch.bfloat16])  # LightGlue's bf16 presets cast the tables
def test_rope_qk_interleaved(batch, tokens, heads, dim, dtype, table_dtype):
    """LightGlue's RoPE on q / k views of the packed QKV output: bit-identical to the FP32 torch reference."""
    torch.manual_seed(0)
    qkv = torch.randn(batch, tokens, 3, heads, dim, device=DEV).to(dtype)
    q, k, _ = qkv.permute(2, 0, 3, 1, 4)
    angles = torch.randn(batch, tokens, dim // 2, device=DEV) * 3
    tables = torch.stack((angles.cos(), angles.sin()), 0).unsqueeze(-3).repeat_interleave(2, dim=-1).to(table_dtype)
    with torch.inference_mode():
        assert ops.rope_qk_interleaved.select(q, k, tables[0], tables[1])[0] == "triton"
        (fq, fk), (rq, rk) = _both(ops.rope_qk_interleaved, "triton", q, k, tables[0], tables[1])
    assert torch.equal(fq, rq) and torch.equal(fk, rk)


@pytest.mark.parametrize("fmt", ["int8", "mxfp8"])
@pytest.mark.parametrize("approximate", ["none", "tanh"])
def test_layernorm_gelu_quantize(fmt, approximate):
    """LayerNorm -> GELU -> quantize in one kernel: the rounding points of nn.LayerNorm -> nn.GELU in BF16."""
    torch.manual_seed(0)
    x = torch.randn(4096, 512, device=DEV, dtype=torch.bfloat16) * 3
    w, b = torch.randn(512, device=DEV, dtype=torch.bfloat16), torch.randn(512, device=DEV, dtype=torch.bfloat16)
    if fmt == "int8":
        op, scale = ops.layernorm_quantize_int8, torch.tensor(0.03, device=DEV)
    else:
        op, scale = ops.layernorm_quantize, mx.calibrate_block32_exponent(torch.randn(8, 512) * 2).to(DEV)
    fast, ref = _both(op, "triton", x, None, w, b, 1e-5, scale, activation=approximate)
    unfused = F.gelu(F.layer_norm(x, (512,), w, b, 1e-5), approximate=approximate)
    expected = (ops.quantize_int8 if fmt == "int8" else ops.quantize_mxfp8)(unfused, scale)
    assert _mismatch(fast.values, ref.values) < 1e-4  # FP32 statistics differ only by summation order
    assert _mismatch(fast.values, expected.values) < 1e-3


@pytest.mark.parametrize("size,coarse_size", [((37, 45), (19, 23)), ((448, 600), (224, 300)), ((64, 80), (8, 10))])
@pytest.mark.parametrize("layout", ["nchw", "nhwc"])
def test_upsample_concat_and_add(size, coarse_size, layout):
    """Bilinear (align_corners=False) upsampling fused with a concat / an add: the reference's values (FP32 rounding
    of the interpolation weights aside)."""
    torch.manual_seed(0)
    fmt = torch.channels_last if layout == "nhwc" else torch.contiguous_format
    features = torch.randn(2, 24, *size, device=DEV, dtype=torch.bfloat16).contiguous(memory_format=fmt)
    coarse = torch.randn(2, 40, *coarse_size, device=DEV).contiguous(memory_format=fmt)
    fast, ref = _both(ops.upsample_concat, "triton", features, coarse)
    assert fast.shape == ref.shape and fast.dtype == ref.dtype and fast.is_contiguous(memory_format=torch.channels_last)
    assert torch.equal(fast[:, :24], ref[:, :24])
    assert ((fast.float() - ref.float()).abs() <= ref.float().abs() * 2**-7 + 1e-6).all()  # within one BF16 ulp
    delta = torch.randn(2, 40, *size, device=DEV, dtype=torch.bfloat16).contiguous(memory_format=fmt)
    fast, ref = _both(ops.upsample_add, "triton", coarse, delta)
    assert fast.dtype == torch.float32
    torch.testing.assert_close(fast, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("size,coarse_size", [((37, 45), (19, 23)), ((112, 150), (56, 75)), ((64, 85), (37, 48))])
@pytest.mark.parametrize("layout", ["nchw", "nhwc"])
def test_upsample_concat_int8(size, coarse_size, layout):
    """The INT8 refiner input: bit-identical to the BF16 Triton upsample-concat followed by the Triton static quantize
    (the unfused path it replaces); within one INT8 step of the reference (reciprocal multiply vs division)."""
    torch.manual_seed(0)
    fmt = torch.channels_last if layout == "nhwc" else torch.contiguous_format
    features = (torch.randn(1, 96, *size, device=DEV) * 2).bfloat16().contiguous(memory_format=fmt)
    coarse = (torch.randn(1, 160, *coarse_size, device=DEV) * 2).contiguous(memory_format=fmt)
    scale = torch.tensor(0.023, device=DEV)
    fast, ref = _both(ops.upsample_concat_int8, "triton", features, coarse, scale)
    unfused = ops.quantize_int8.get("triton")(ops.upsample_concat.get("triton")(features, coarse).permute(0, 2, 3, 1), scale)
    assert fast.values.shape == (1, *size, 256) and fast.values.is_contiguous() and fast.scale is scale
    assert torch.equal(fast.values, unfused.values)
    assert (fast.values.int() - ref.values.int()).abs().max() <= 1 and _mismatch(fast.values, ref.values) < 1e-3


# The row kernels of ``backends/triton/resample.py`` (sm_89 / sm_90 / sm_120): bit-identical to the tile kernel they replace.
_needs_rows = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in {(8, 9), (9, 0), (12, 0)},
    reason="the upsample row kernels are registered for sm_89 / sm_90 / sm_120",
)


def _channels(layout):
    return torch.channels_last if layout == "nhwc" else torch.contiguous_format


@_needs_rows
@pytest.mark.parametrize("coarse_size", [(1, 1), (3, 5), (19, 23), (112, 150), (7, 70)])
@pytest.mark.parametrize("channels", [(256, 256), (128, 128), (64, 32), (24, 40), (512, 512)])
@pytest.mark.parametrize("layout", ["nchw", "nhwc"])
def test_upsample_concat_int8_rows_is_bit_identical_to_the_tile_kernel(coarse_size, channels, layout):
    """Exact 2x, BF16 taps: every product of the bilinear weights (1/4, 3/4) is exact, so the row-pair kernel gives the
    tile kernel's INT8 bytes. Batch 2, widths that are not a multiple of any tile, non-power-of-two channel counts."""
    torch.manual_seed(0)
    fmt = _channels(layout)
    (c_features, c_coarse), (h, w) = channels, coarse_size
    features = (torch.randn(2, c_features, 2 * h, 2 * w, device=DEV) * 2).bfloat16().contiguous(memory_format=fmt)
    coarse = (torch.randn(2, c_coarse, h, w, device=DEV) * 2).bfloat16().contiguous(memory_format=fmt)
    features[0, 0, 0, 0] = 1e4  # saturates the +-127 clamp
    scale = torch.tensor(0.023, device=DEV)
    assert ops.upsample_concat_int8.explain(features, coarse, scale)["triton_rows"] == "selected"
    ops.reset_call_counts()
    got = ops.upsample_concat_int8(features, coarse, scale)
    assert ops.call_counts()["upsample_concat_int8"] == {"triton_rows": 1}
    want = ops.upsample_concat_int8.get("triton")(features, coarse, scale)
    assert got.values.shape == (2, 2 * h, 2 * w, c_features + c_coarse) and got.values.is_contiguous()
    assert got.scale is scale and torch.equal(got.values, want.values)


@_needs_rows
@pytest.mark.parametrize("coarse_size", [(1, 1), (3, 5), (19, 23), (112, 150), (7, 70)])
@pytest.mark.parametrize("channels", [(256, 256), (128, 128), (64, 32), (24, 40), (512, 512)])
@pytest.mark.parametrize("layout", ["nchw", "nhwc"])
@pytest.mark.parametrize("coarse_first", [False, True])
def test_upsample_concat_bf16_rows_is_bit_identical_to_the_tile_kernel(coarse_size, channels, layout, coarse_first):
    """Exact 2x, BF16 taps: every product of the bilinear weights (1/4, 3/4) is exact, so the row-pair kernel gives the
    tile kernel's BF16 values bit for bit (and declines non-2x / FP32 taps)."""
    torch.manual_seed(0)
    fmt = _channels(layout)
    (c_features, c_coarse), (h, w) = channels, coarse_size
    features = (torch.randn(2, c_features, 2 * h, 2 * w, device=DEV) * 2).bfloat16().contiguous(memory_format=fmt)
    coarse = (torch.randn(2, c_coarse, h, w, device=DEV) * 2).bfloat16().contiguous(memory_format=fmt)
    assert ops.upsample_concat.explain(features, coarse, coarse_first=coarse_first)["triton_rows"] == "selected"
    ops.reset_call_counts()
    got = ops.upsample_concat(features, coarse, coarse_first=coarse_first)
    assert ops.call_counts()["upsample_concat"] == {"triton_rows": 1}
    want = ops.upsample_concat.get("triton")(features, coarse, coarse_first=coarse_first)
    assert got.shape == (2, c_features + c_coarse, 2 * h, 2 * w) and got.dtype == torch.bfloat16
    assert got.is_contiguous(memory_format=torch.channels_last) and torch.equal(got, want)


@_needs_rows
def test_upsample_concat_int8_rows_declines_what_it_does_not_reproduce():
    """Other ratios (the descriptor's 56 -> 98 map) and FP32 taps stay on the tile kernel."""
    features = torch.randn(1, 32, 98, 98, device=DEV).bfloat16().contiguous(memory_format=torch.channels_last)
    scale = torch.tensor(0.05, device=DEV)
    not_2x = torch.randn(1, 32, 56, 56, device=DEV).bfloat16().contiguous(memory_format=torch.channels_last)
    fp32_taps = torch.randn(1, 32, 49, 49, device=DEV).contiguous(memory_format=torch.channels_last)
    for coarse in (not_2x, fp32_taps):
        assert ops.upsample_concat_int8.explain(features, coarse, scale)["triton_rows"] == "when() rejected the arguments"
        ops.reset_call_counts()
        ops.upsample_concat_int8(features, coarse, scale)
        assert ops.call_counts()["upsample_concat_int8"] == {"triton": 1}


@_needs_rows
@pytest.mark.parametrize("channels", [1, 3, 16, 48, 64])
def test_upsample_add_rows_declines_narrow_maps(channels):
    """RIPE's 1-channel logit map (and other narrow ones) stay on the tile kernel: the row kernel is slower there and
    not bit-identical."""
    coarse = torch.randn(1, channels, 112, 150, device=DEV)
    delta = torch.randn(1, channels, 224, 300, device=DEV).bfloat16()
    ops.reset_call_counts()
    ops.upsample_add(coarse, delta)
    assert ops.call_counts()["upsample_add"] == {"triton": 1}


@_needs_rows
@pytest.mark.parametrize(
    "size,coarse_size",
    [((224, 300), (112, 150)), ((448, 600), (224, 300)), ((112, 147), (64, 84)), ((37, 45), (19, 23)), ((6, 11), (2, 3))],
)
@pytest.mark.parametrize("coarse_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("channels", [256, 96, 128, 512])
def test_upsample_add_rows_is_bit_identical_to_the_tile_kernel(size, coarse_size, coarse_dtype, channels):
    """The FP32 sum is not exact (FP32 taps, arbitrary ratios): the row kernel's contraction must match the tile
    kernel's bit for bit. That is codegen-dependent, so it is checked at the real call shapes (channels-last) and odd
    ones, and the kernel declines NCHW operands (where the tile kernel's codegen differs in the last bit)."""
    torch.manual_seed(0)
    coarse = torch.randn(2, channels, *coarse_size, device=DEV).to(coarse_dtype).contiguous(memory_format=torch.channels_last)
    delta = torch.randn(2, channels, *size, device=DEV).bfloat16().contiguous(memory_format=torch.channels_last)
    ops.reset_call_counts()
    got = ops.upsample_add(coarse, delta)
    assert ops.call_counts()["upsample_add"] == {"triton_rows": 1}
    want = ops.upsample_add.get("triton")(coarse, delta)
    assert got.dtype == torch.float32 and got.is_contiguous(memory_format=torch.channels_last)
    assert torch.equal(got, want)
    torch.testing.assert_close(got, ops.upsample_add.get("reference")(coarse, delta), atol=1e-5, rtol=1e-5)
    ops.reset_call_counts()
    ops.upsample_add(coarse.contiguous(), delta.contiguous())
    assert ops.call_counts()["upsample_add"] == {"triton": 1}


@pytest.mark.parametrize("rows,k", [(5376, 1024), (777, 4096), (300, 1000), (5, 64)])
def test_quantize_int8_rows(rows, k):
    """Per-row dynamic INT8: bit-identical to the reference (scales and values), outlier rows and all-zero rows too."""
    torch.manual_seed(0)
    x = torch.randn(rows, k, device=DEV, dtype=torch.bfloat16) * 3
    x[rows // 2] *= 300  # a "massive activation" token
    x[-1] = 0
    fast, ref = _both(ops.quantize_int8_rows, "triton", x)
    assert fast[1].shape == (rows, 1) and fast[1].dtype == torch.float32
    assert torch.equal(fast[0], ref[0]) and torch.equal(fast[1], ref[1])
    cpu = ops.quantize_int8_rows.reference(x.cpu())
    assert torch.equal(cpu[0], ref[0].cpu()) and torch.equal(cpu[1], ref[1].cpu())


@pytest.mark.parametrize(
    "batch,heads,tokens,dim",
    [(1, 16, 3137, 64), (2, 16, 5377, 64), (2, 16, 1201, 64), (1, 12, 2400, 64), (2, 4, 77, 64), (1, 12, 33, 48)],
)
@pytest.mark.parametrize("nhd", [False, True])
def test_quantize_int8_rows_heads(batch, heads, tokens, dim, nhd):
    """Per-token dynamic INT8 directly from [B, H, N, D] (both HND-contiguous and NHD-backed FlashAttention views):
    bit-identical to transpose + quantize_int8_rows."""
    torch.manual_seed(0)
    x = torch.randn(batch, heads, tokens, dim, device=DEV, dtype=torch.bfloat16) * 3
    x[0, :, tokens // 2, :] *= 200
    x[-1, :, -1, :] = 0
    if nhd:
        x = x.transpose(1, 2).contiguous().transpose(1, 2)
    assert ops.quantize_int8_rows_heads.explain(x)["triton"] == "selected"
    fast, ref = _both(ops.quantize_int8_rows_heads, "triton", x)
    assert fast[0].shape == (batch * tokens, heads * dim) and fast[1].shape == (batch * tokens, 1)
    assert torch.equal(fast[0], ref[0]) and torch.equal(fast[1], ref[1])


@pytest.mark.parametrize("rows,k", [(3137, 4096), (2402, 4096), (2400, 3072), (777, 1024), (333, 1024), (5, 64)])
@pytest.mark.parametrize("approximate", ["none", "tanh"])
def test_gelu_quantize_int8_rows(rows, k, approximate):
    """Fused GELU + per-row dynamic INT8 vs reference (exact within <=1 INT8 step where libdevice erf differs)."""
    torch.manual_seed(0)
    x = torch.randn(rows, k, device=DEV, dtype=torch.bfloat16) * 3
    x[rows // 2] *= 100
    x[-1] = 0
    assert ops.gelu_quantize_int8_rows.explain(x, approximate)["triton"] == "selected"
    fast, ref = _both(ops.gelu_quantize_int8_rows, "triton", x, approximate)
    assert fast[0].shape == ref[0].shape and fast[1].shape == ref[1].shape
    assert (fast[0].int() - ref[0].int()).abs().max() <= 1 and _mismatch(fast[0], ref[0]) < 1e-4
    torch.testing.assert_close(fast[1], ref[1], atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("impl", ["triton", "cublas"])
def test_int8_linear_per_row_scale(impl):
    torch.manual_seed(0)
    x = torch.randn(3000, 1024, device=DEV, dtype=torch.bfloat16)
    x[17] *= 100
    q, scale = ops.quantize_int8_rows(x)
    w = torch.randint(-127, 128, (768, 1024), device=DEV, dtype=torch.int8)
    w_scale, bias = torch.rand(768, device=DEV) * 1e-3, torch.randn(768, device=DEV, dtype=torch.bfloat16)
    fast, ref = _both(ops.int8_linear, impl, q, w, scale, w_scale, bias)
    fast, ref = fast.float(), ref.float()
    assert ((fast - ref).abs() <= ref.abs() * 2**-7 + 1e-3).all()
    # row 17's large scale is applied to row 17 only
    plain = ops.int8_linear.get(impl)(q, w, scale.median(), w_scale, bias).float()
    assert not torch.allclose(fast[17], plain[17]) and torch.allclose(fast[16], ref[16], rtol=2**-7, atol=1e-3)


# -- ViT glue: LayerNorm + per-row INT8, and the GELU / residual epilogues of the INT8 GEMM -------------------------------
_EXACT_LN_ARCH = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((8, 9), (9, 0), (12, 0)),
    reason="the torch-exact LayerNorm kernel is registered for sm_89 / sm_90 / sm_120 (the archs it was checked on)",
)


@_EXACT_LN_ARCH
@pytest.mark.parametrize("rows,n", [(1, 1024), (7, 512), (333, 1024), (5376, 1024), (100, 2048), (64, 1536)])
def test_layernorm_quantize_int8_rows(rows, n):
    """Bit-identical to ``quantize_int8_rows(nn.LayerNorm(x))`` (torch's own kernel, BF16 in / out): values, scales."""
    torch.manual_seed(0)
    x = torch.randn(rows, n, device=DEV, dtype=torch.bfloat16) * 3 + 0.5
    x[rows // 2] *= 300  # a massive-activation token
    x[:, 5] += 40  # an outlier channel
    w = torch.randn(n, device=DEV, dtype=torch.bfloat16)
    b = torch.randn(n, device=DEV, dtype=torch.bfloat16)
    assert ops.layernorm_quantize_int8_rows.supports(x, w, b, 1e-6)
    fast, ref = _both(ops.layernorm_quantize_int8_rows, "triton", x, w, b, 1e-6)
    assert torch.equal(fast[0], ref[0]) and torch.equal(fast[1], ref[1])
    norm = torch.nn.LayerNorm(n, eps=1e-6).to(DEV, torch.bfloat16)
    norm.weight.data.copy_(w)
    norm.bias.data.copy_(b)
    unfused = ops.quantize_int8_rows(norm(x))
    assert torch.equal(fast[0], unfused[0]) and torch.equal(fast[1], unfused[1])


@pytest.mark.parametrize("rows,n", [(2400, 768), (333, 384), (17, 768)])
def test_layernorm_quantize_int8_rows_general(rows, n):
    """Non-exact-multiple channel widths dispatch to ``triton_general`` (sm_120 covers multiples of 256 in ``triton``)."""
    torch.manual_seed(0)
    x = torch.randn(rows, n, device=DEV, dtype=torch.bfloat16) * 2.5
    w = torch.randn(n, device=DEV, dtype=torch.bfloat16)
    b = torch.randn(n, device=DEV, dtype=torch.bfloat16)
    cap = torch.cuda.get_device_capability()
    exact_mult = 256 if cap == (12, 0) else 512
    expected = "triton" if cap in ((8, 9), (9, 0), (12, 0)) and n % exact_mult == 0 else "triton_general"
    assert ops.layernorm_quantize_int8_rows.explain(x, w, b, 1e-6)[expected] == "selected"
    fast, ref = _both(ops.layernorm_quantize_int8_rows, "triton_general", x, w, b, 1e-6)
    assert (fast[0].int() - ref[0].int()).abs().max() <= 1 and _mismatch(fast[0], ref[0]) < 1e-4
    torch.testing.assert_close(fast[1], ref[1], atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("rows,k,n", [(5376, 1024, 4096), (300, 1024, 1024), (17, 256, 96), (3000, 4096, 1024)])
def test_int8_linear_residual_epilogue(rows, k, n):
    """``residual=`` adds a BF16 tensor to the BF16-rounded GEMM output: equal to the separate add, bit for bit."""
    torch.manual_seed(0)
    x = torch.randn(rows, k, device=DEV, dtype=torch.bfloat16)
    q, scale = ops.quantize_int8_rows(x)
    w = torch.randint(-127, 128, (n, k), device=DEV, dtype=torch.int8)
    w_scale, bias = torch.rand(n, device=DEV) * 1e-3, torch.randn(n, device=DEV, dtype=torch.bfloat16)
    residual = torch.randn(rows, n, device=DEV, dtype=torch.bfloat16) * 4
    plain = ops.int8_linear.get("triton")(q, w, scale, w_scale, bias)
    fused = ops.int8_linear.get("triton")(q, w, scale, w_scale, bias, residual=residual)
    assert torch.equal(fused, residual + plain)
    assert ops.int8_linear.select(q, w, scale, w_scale, bias, residual=residual)[0] == "triton"


@pytest.mark.parametrize("rows,k,n", [(5376, 1024, 4096), (300, 1024, 1024), (17, 256, 96)])
def test_int8_linear_gelu_epilogue(rows, k, n):
    """``gelu=True``: ``F.gelu`` of the BF16 GEMM output, bit for bit, wherever a libdevice matching torch's erf exists
    (otherwise the Triton impl is not eligible and the op falls back)."""
    torch.manual_seed(0)
    x = torch.randn(rows, k, device=DEV, dtype=torch.bfloat16)
    q, scale = ops.quantize_int8_rows(x)
    w = torch.randint(-127, 128, (n, k), device=DEV, dtype=torch.int8)
    w_scale, bias = torch.rand(n, device=DEV) * 3e-3, torch.randn(n, device=DEV, dtype=torch.bfloat16)
    plain = ops.int8_linear.get("triton")(q, w, scale, w_scale, bias)
    if not ops.int8_linear.supports(q, w, scale, w_scale, bias, gelu=True):
        pytest.skip("no libdevice reproduces torch's erf on this machine")
    fused = ops.int8_linear.get("triton")(q, w, scale, w_scale, bias, gelu=True)
    assert torch.equal(fused, F.gelu(plain))
    assert ops.int8_linear.get("reference")(q, w, scale, w_scale, bias, gelu=True).shape == plain.shape


@pytest.mark.parametrize("align_corners", [True, False])
@pytest.mark.parametrize("layout", ["nhwc", "nchw"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
def test_bilinear_sample_points(align_corners, layout, dtype, out_dtype):
    """Multi-scale bilinear point sampling without upcasting full maps to FP32: matches F.grid_sample."""
    torch.manual_seed(0)
    fmt = torch.channels_last if layout == "nhwc" else torch.contiguous_format
    features = [
        torch.randn(1, c, h, w, device=DEV, dtype=dtype).contiguous(memory_format=fmt)
        for c, h, w in [(64, 96, 128), (128, 48, 64), (256, 24, 32), (512, 12, 16)]
    ]
    grid = torch.rand(513, 2, device=DEV) * 2.2 - 1.1  # includes out-of-bounds zeros padding
    grid[:4] = torch.tensor([[-1.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [1.0, -1.0]], device=DEV)
    ops.reset_call_counts()
    fast, ref = _both(ops.bilinear_sample_points, "triton", features, grid, align_corners=align_corners, out_dtype=out_dtype)
    assert ops.call_counts()["bilinear_sample_points"] == {"triton": 1, "reference": 1}
    assert fast.shape == ref.shape == (513, 960) and fast.dtype == out_dtype
    tol = 2e-2 if out_dtype == torch.bfloat16 else 2e-5
    torch.testing.assert_close(fast.float(), ref.float(), atol=tol, rtol=tol)
    empty = ops.bilinear_sample_points(features, grid[:0], align_corners=align_corners, out_dtype=out_dtype)
    assert empty.shape == (0, 960) and empty.dtype == out_dtype


@pytest.mark.parametrize(
    "p,e,radius,c_pad,hw,pair",
    [
        (512, 128, 7, 1408, (20, 20), 0),
        (512, 64, 3, 1152, (35, 35), 1),
        (256, 32, 2, 576, (44, 38), 1),
        (64, 16, -1, 192, (64, 48), 1),
        (9, 6, -1, 32, (72, 64), 1),
    ],
)
def test_roma_refiner_input(p, e, radius, c_pad, hw, pair):
    """Fused RoMa refiner input matches reference across all 5 refiner scales, with and without symmetric pairing."""
    torch.manual_seed(0)
    b = 2
    fa = torch.randn(b, p, *hw, device=DEV).contiguous(memory_format=torch.channels_last)
    fb = torch.randn(b, p, *hw, device=DEV).contiguous(memory_format=torch.channels_last)
    warp = torch.randn(b, 2, *hw, device=DEV) * 0.9
    emb_w = torch.randn(e, 2, 1, 1, device=DEV) * 0.5
    emb_b = torch.randn(e, device=DEV) * 0.5
    fast, ref = _both(ops.roma_refiner_input, "triton", fa, fb, warp, emb_w, emb_b, 1.54, radius, c_pad, pair)
    assert fast.shape == ref.shape == (b, c_pad, *hw)
    assert fast.dtype == torch.bfloat16 and fast.is_contiguous(memory_format=torch.channels_last)
    orig = 2 * p + e + ((2 * radius + 1) ** 2 if radius >= 0 else 0)
    assert (fast[:, orig:] == 0).all()
    torch.testing.assert_close(fast.float(), ref.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("c_orig,c_pad,hw", [(1377, 1408, (40, 40)), (569, 576, (70, 70)), (24, 32, (128, 128))])
def test_roma_refiner_head(c_orig, c_pad, hw):
    """Fused RoMa FP32 3-ch output head matches reference without materializing FP32 padded activations."""
    torch.manual_seed(0)
    z = torch.randn(2, c_pad, *hw, device=DEV, dtype=torch.bfloat16).contiguous(memory_format=torch.channels_last)
    z[:, c_orig:] = 999.0  # padded channels must be ignored
    w = torch.randn(3, c_orig, device=DEV) * 0.1
    b = torch.randn(3, device=DEV)
    with torch.backends.cudnn.flags(allow_tf32=False):  # compare against a true-FP32 reference
        fast, ref = _both(ops.roma_refiner_head, "triton", z, w, b)
    assert fast[0].shape == ref[0].shape == (2, 2, *hw) and fast[1].shape == ref[1].shape == (2, 1, *hw)
    torch.testing.assert_close(fast[0], ref[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(fast[1], ref[1], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("size,in_size", [((240, 320), (120, 160)), ((420, 560), (240, 320)), ((37, 45), (19, 23))])
@pytest.mark.parametrize("channels", [128, 256, 40])
@pytest.mark.parametrize("align_corners", [True, False])
@pytest.mark.parametrize("layout", ["nchw", "nhwc"])
def test_upsample_bilinear(size, in_size, channels, align_corners, layout):
    """Standalone bilinear upsampling (and optional static INT8 quantize) vs torch reference."""
    torch.manual_seed(0)
    fmt = torch.channels_last if layout == "nhwc" else torch.contiguous_format
    x = (torch.randn(1, channels, *in_size, device=DEV) * 2).bfloat16().contiguous(memory_format=fmt)
    assert ops.upsample_bilinear.explain(x, size, align_corners=align_corners)["triton"] == "selected"
    fast, ref = _both(ops.upsample_bilinear, "triton", x, size, align_corners=align_corners)
    assert fast.shape == ref.shape and fast.dtype == ref.dtype and fast.is_contiguous(memory_format=torch.channels_last)
    # FP32 vs FP64 coordinate scale + FMA contraction order: at most 1 BF16 ulp of the operands.
    tol = torch.maximum(fast.float().abs(), ref.float().abs()) * 2**-7 + x.float().abs().amax() * 1e-4
    assert ((fast.float() - ref.float()).abs() <= tol).all()

    scale = torch.tensor(0.03, device=DEV)
    q_fast, q_ref = _both(ops.upsample_bilinear, "triton", x, size, align_corners=align_corners, out_scale=scale)
    assert q_fast.values.shape == (1, *size, channels) and q_fast.values.is_contiguous() and q_fast.scale is scale
    unfused = ops.quantize_int8.get("triton")(fast.permute(0, 2, 3, 1), scale)
    assert (q_fast.values.int() - unfused.values.int()).abs().max() <= 1 and _mismatch(q_fast.values, unfused.values) < 1e-4
    assert (q_fast.values.int() - q_ref.values.int()).abs().max() <= 1 and _mismatch(q_fast.values, q_ref.values) < 1e-3


@pytest.mark.parametrize("rows,cols,block", [(2402, 4096, 64), (2400, 3072, 64), (2402, 4096, 128), (37, 128, 32)])
@pytest.mark.parametrize("with_cs", [False, True])
def test_rotate_quantize_int8_rows(rows, cols, block, with_cs):
    """Fused block-orthogonal rotation + per-row dynamic INT8 vs reference."""
    from flashim.quant.rotation import signed_hadamard

    torch.manual_seed(0)
    x = torch.randn(rows, cols, device=DEV, dtype=torch.bfloat16) * 2
    r = signed_hadamard(block, device=DEV, dtype=torch.bfloat16).contiguous()
    cs = (torch.rand(cols, device=DEV, dtype=torch.float32) * 2.0 + 0.1) if with_cs else None
    assert ops.rotate_quantize_int8_rows.select(x, r, channel_scale=cs)[0] == "triton"
    fast, ref = _both(ops.rotate_quantize_int8_rows, "triton", x, r, channel_scale=cs)
    assert fast[0].shape == ref[0].shape and fast[1].shape == ref[1].shape
    torch.testing.assert_close(fast[1], ref[1], atol=2e-4, rtol=5e-3)
    diff = (fast[0].int() - ref[0].int()).abs()
    assert diff.max().item() <= 2
    # Exact +-0.125 H_64 without cs is near bit-exact; cs rounds (x * cs) to BF16 before tl.dot, and H_32/H_128
    # have BF16-rounded +-1/sqrt(B) entries.
    tol_frac = 0.08 if with_cs else (1e-3 if block == 64 else 0.02)
    assert (diff > 0).float().mean().item() < tol_frac


def test_triton_float_scalar_ops_torch_compile():
    """Regression: Inductor passes Python float scalars as fp64; Triton kernels must stay fp32 under torch.compile."""
    torch.manual_seed(0)
    feat = torch.randn(1, 32, 32, 32, device=DEV, dtype=torch.bfloat16)
    coarse = torch.randn(1, 32, 16, 16, device=DEV, dtype=torch.bfloat16)
    scale = torch.tensor(0.1, device=DEV, dtype=torch.float32)

    def up_i8(a, b, s):
        return ops.upsample_concat_int8(a, b, s).values

    torch._dynamo.reset()
    with torch.inference_mode():
        assert torch.equal(torch.compile(up_i8)(feat, coarse, scale), up_i8(feat, coarse, scale))

    f0 = torch.randn(1, 32, 16, 16, device=DEV, dtype=torch.float32)
    f1 = torch.randn(1, 32, 16, 16, device=DEV, dtype=torch.float32)
    warp = torch.zeros(1, 16, 16, 2, device=DEV, dtype=torch.float32)

    def corr(a, b, w):
        return ops.local_corr(a, b, w, 1)

    torch._dynamo.reset()
    with torch.inference_mode():
        assert torch.equal(torch.compile(corr)(f0, f1, warp), corr(f0, f1, warp))
