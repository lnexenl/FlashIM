// Hopper (sm_90) MXFP8 -> BF16 fast dequantization helpers for mxfp8_conv2d.
// E4M3 (3 mantissa bits) * 2^(a_exp + w_exp) is exact in BF16 (7 mantissa bits, 8-bit exponent).

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

__device__ __forceinline__ float exp_scale_f32(int8_t a_exp, int8_t w_exp) {
    if (a_exp == -127 || w_exp == -127) {
        return 0.0f;
    }
    int comb = static_cast<int>(a_exp) + static_cast<int>(w_exp) + 127;
    if (comb <= 0) {
        return 0.0f;
    }
    if (comb > 254) {
        comb = 254;
    }
    uint32_t bits = static_cast<uint32_t>(comb) << 23;
    return __uint_as_float(bits);
}

// Each warp (32 threads) handles one 32-element block (one output row, one (tap, kt) block).
__global__ void dequant_w_mxfp8_bf16_kernel(
    const __nv_fp8_e4m3* __restrict__ w,
    const int8_t* __restrict__ wexp,
    const int8_t* __restrict__ cexp,
    __nv_bfloat16* __restrict__ out,
    int cout,
    int taps,
    int cin_blocks,
    int cin_pad_blocks
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int total_blocks = taps * cin_pad_blocks;
    int n = warp_id / total_blocks;
    if (n >= cout) {
        return;
    }
    int kb = warp_id - n * total_blocks;
    int tap = kb / cin_pad_blocks;
    int kt = kb - tap * cin_pad_blocks;
    int64_t out_off = static_cast<int64_t>(n) * (total_blocks * 32) + static_cast<int64_t>(kb) * 32 + lane;
    if (kt < cin_blocks) {
        int src_kb = tap * cin_blocks + kt;
        float scale = exp_scale_f32(cexp[kt], wexp[static_cast<int64_t>(n) * (taps * cin_blocks) + src_kb]);
        int64_t in_off = static_cast<int64_t>(n) * (taps * cin_blocks * 32) + static_cast<int64_t>(src_kb) * 32 + lane;
        float val = static_cast<float>(w[in_off]);
        out[out_off] = __float2bfloat16(val * scale);
    } else {
        out[out_off] = __float2bfloat16(0.0f);
    }
}

// Fast vectorized E4M3 -> BF16 cast when cin == cin_pad (4 elements per thread).
__global__ void dequant_x_mxfp8_bf16_flat_kernel(
    const __nv_fp8_e4m3* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int64_t n_elements
) {
    int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 < n_elements) {
        uint32_t raw = *reinterpret_cast<const uint32_t*>(x + idx);
        __nv_fp8_e4m3 v0 = *reinterpret_cast<const __nv_fp8_e4m3*>(&raw);
        __nv_fp8_e4m3 v1 = *(reinterpret_cast<const __nv_fp8_e4m3*>(&raw) + 1);
        __nv_fp8_e4m3 v2 = *(reinterpret_cast<const __nv_fp8_e4m3*>(&raw) + 2);
        __nv_fp8_e4m3 v3 = *(reinterpret_cast<const __nv_fp8_e4m3*>(&raw) + 3);
        __nv_bfloat162 o01 = __halves2bfloat162(__float2bfloat16(static_cast<float>(v0)),
                                                __float2bfloat16(static_cast<float>(v1)));
        __nv_bfloat162 o23 = __halves2bfloat162(__float2bfloat16(static_cast<float>(v2)),
                                                __float2bfloat16(static_cast<float>(v3)));
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t*>(&o01);
        packed.y = *reinterpret_cast<const uint32_t*>(&o23);
        *reinterpret_cast<uint2*>(out + idx) = packed;
    } else {
        for (int i = 0; i < 4 && idx + i < n_elements; ++i) {
            out[idx + i] = __float2bfloat16(static_cast<float>(x[idx + i]));
        }
    }
}

// E4M3 -> BF16 cast with trailing zero-padding (cin < cin_pad, both multiples of 32).
__global__ void dequant_x_mxfp8_bf16_pad_kernel(
    const __nv_fp8_e4m3* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int64_t pixels,
    int cin,
    int cin_pad
) {
    int64_t total = pixels * cin_pad;
    int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (idx >= total) {
        return;
    }
    int64_t p = idx / cin_pad;
    int c = static_cast<int>(idx - p * cin_pad);
    if (c + 3 < cin) {
        uint32_t raw = *reinterpret_cast<const uint32_t*>(x + p * cin + c);
        const __nv_fp8_e4m3* vp = reinterpret_cast<const __nv_fp8_e4m3*>(&raw);
        __nv_bfloat162 o01 = __halves2bfloat162(__float2bfloat16(static_cast<float>(vp[0])),
                                                __float2bfloat16(static_cast<float>(vp[1])));
        __nv_bfloat162 o23 = __halves2bfloat162(__float2bfloat16(static_cast<float>(vp[2])),
                                                __float2bfloat16(static_cast<float>(vp[3])));
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t*>(&o01);
        packed.y = *reinterpret_cast<const uint32_t*>(&o23);
        *reinterpret_cast<uint2*>(out + idx) = packed;
    } else {
        uint2 zero = make_uint2(0, 0);
        *reinterpret_cast<uint2*>(out + idx) = zero;
    }
}

}  // namespace

extern "C" int launch_dequant_w_mxfp8_bf16(
    const void* w,
    const void* wexp,
    const void* cexp,
    void* out,
    int cout,
    int taps,
    int cin_blocks,
    int cin_pad_blocks,
    void* stream
) {
    int64_t n_warps = static_cast<int64_t>(cout) * taps * cin_pad_blocks;
    int threads = 256;
    int warps_per_block = threads / 32;
    int blocks = static_cast<int>((n_warps + warps_per_block - 1) / warps_per_block);
    dequant_w_mxfp8_bf16_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_fp8_e4m3*>(w),
        reinterpret_cast<const int8_t*>(wexp),
        reinterpret_cast<const int8_t*>(cexp),
        reinterpret_cast<__nv_bfloat16*>(out),
        cout,
        taps,
        cin_blocks,
        cin_pad_blocks
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int launch_dequant_x_mxfp8_bf16(
    const void* x,
    void* out,
    int64_t pixels,
    int cin,
    int cin_pad,
    void* stream
) {
    int threads = 256;
    if (cin == cin_pad) {
        int64_t n = pixels * cin;
        int blocks = static_cast<int>((n + threads * 4 - 1) / (threads * 4));
        dequant_x_mxfp8_bf16_flat_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<const __nv_fp8_e4m3*>(x),
            reinterpret_cast<__nv_bfloat16*>(out),
            n
        );
    } else {
        int64_t total = pixels * cin_pad;
        int blocks = static_cast<int>((total + threads * 4 - 1) / (threads * 4));
        dequant_x_mxfp8_bf16_pad_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<const __nv_fp8_e4m3*>(x),
            reinterpret_cast<__nv_bfloat16*>(out),
            pixels,
            cin,
            cin_pad
        );
    }
    return static_cast<int>(cudaGetLastError());
}
