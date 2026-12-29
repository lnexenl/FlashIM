// Multi-scale deformable attention (Deformable DETR bilinear sampling, align_corners=False, zero padding).
//
// Tuned on NVIDIA H800 (sm_90); uses standard PTX (compatible with Ampere sm_80 through Blackwell sm_120):
// - 4 lanes per (query, head) for D=32 BF16 (uint4 = 8 BF16 = 16 B/lane, 64 B coalesced per query-head,
//   8 queries/warp -> half the warp LDG count of 8-lane; measured 1.61-1.64x over Triton on real RDD/TraqPoint).
// - 8 lanes per (query, head) for D=32 FP32 (float4 = 4 FP32 = 16 B/lane, 128 B coalesced per query-head).
// - Compile-time (L, P) specialization for RDD (L=5, P=8) and TraqPoint (L=4, P=8) keeps softmax weights and
//   ShapeTable accesses constant-indexed (0 bytes local stack frame, 0 spills, 63-64 registers).
// - Register-resident FP32 softmax over L*P taps via intra-group warp shuffles (0 smem, single weight load).
// - Branchless inline PTX predicated ld.global.nc.v4.u32 + if (fl == 0) skip eliminates warp divergence on
//   coarse pyramid levels; #pragma unroll 1 on the inner 4-tap broadcast loop avoids I-cache/register bloat.
// - Exact INT32 bit-shift BF16->FP32 unpack (raw << 16 / raw & 0xFFFF0000u) runs on the INT32 pipe in parallel
//   with FP32 FFMA (~10% faster than __bfloat1622float2 PRMT on sm_90 with identical FP32 accumulation).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int MAX_LEVELS = 8;
constexpr int MAX_K = 64;

struct ShapeTable {
    int h[MAX_LEVELS];
    int w[MAX_LEVELS];
    int start[MAX_LEVELS];
};

// -- dtype conversion helpers -------------------------------------------------------------------------

template <typename T>
__device__ __forceinline__ float load_as_float(const T* ptr);

template <>
__device__ __forceinline__ float load_as_float<__nv_bfloat16>(const __nv_bfloat16* ptr) {
    return __bfloat162float(__ldg(ptr));
}

template <>
__device__ __forceinline__ float load_as_float<float>(const float* ptr) {
    return __ldg(ptr);
}

template <typename T>
__device__ __forceinline__ float2 load_pair_as_float2(const T* ptr);

template <>
__device__ __forceinline__ float2 load_pair_as_float2<__nv_bfloat16>(const __nv_bfloat16* ptr) {
    __nv_bfloat162 v = __ldg(reinterpret_cast<const __nv_bfloat162*>(ptr));
    return __bfloat1622float2(v);
}

template <>
__device__ __forceinline__ float2 load_pair_as_float2<float>(const float* ptr) {
    return __ldg(reinterpret_cast<const float2*>(ptr));
}

// -- inline PTX predicated 128-bit read-only loads + exact FP32 FMA helpers ---------------------------

__device__ __forceinline__ uint4 ldg_u4_pred(const uint4* ptr, int pred) {
    uint4 r;
    asm(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.s32 p, %5, 0;\n\t"
        "mov.u32 %0, 0;\n\t"
        "mov.u32 %1, 0;\n\t"
        "mov.u32 %2, 0;\n\t"
        "mov.u32 %3, 0;\n\t"
        "@p ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n\t"
        "}\n"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(ptr), "r"(pred)
    );
    return r;
}

__device__ __forceinline__ float4 ldg_f4_pred(const float4* ptr, int pred) {
    float4 r;
    asm(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.s32 p, %5, 0;\n\t"
        "mov.f32 %0, 0f00000000;\n\t"
        "mov.f32 %1, 0f00000000;\n\t"
        "mov.f32 %2, 0f00000000;\n\t"
        "mov.f32 %3, 0f00000000;\n\t"
        "@p ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];\n\t"
        "}\n"
        : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
        : "l"(ptr), "r"(pred)
    );
    return r;
}

// Exact IEEE-754 BF16->FP32 unpack on the INT32 pipe + FP32 FMA (8 BF16 elements packed in uint4).
__device__ __forceinline__ void fma_bf16x8(float acc[8], const uint4& raw, float w) {
    acc[0] = fmaf(__uint_as_float(raw.x << 16), w, acc[0]);
    acc[1] = fmaf(__uint_as_float(raw.x & 0xFFFF0000u), w, acc[1]);
    acc[2] = fmaf(__uint_as_float(raw.y << 16), w, acc[2]);
    acc[3] = fmaf(__uint_as_float(raw.y & 0xFFFF0000u), w, acc[3]);
    acc[4] = fmaf(__uint_as_float(raw.z << 16), w, acc[4]);
    acc[5] = fmaf(__uint_as_float(raw.z & 0xFFFF0000u), w, acc[5]);
    acc[6] = fmaf(__uint_as_float(raw.w << 16), w, acc[6]);
    acc[7] = fmaf(__uint_as_float(raw.w & 0xFFFF0000u), w, acc[7]);
}

__device__ __forceinline__ uint4 pack_bf16x8(const float acc[8]) {
    uint4 out;
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&out);
    p[0] = __floats2bfloat162_rn(acc[0], acc[1]);
    p[1] = __floats2bfloat162_rn(acc[2], acc[3]);
    p[2] = __floats2bfloat162_rn(acc[4], acc[5]);
    p[3] = __floats2bfloat162_rn(acc[6], acc[7]);
    return out;
}

__device__ __forceinline__ void fma_fp32x4(float acc[4], const float4& raw, float w) {
    acc[0] = fmaf(raw.x, w, acc[0]);
    acc[1] = fmaf(raw.y, w, acc[1]);
    acc[2] = fmaf(raw.z, w, acc[2]);
    acc[3] = fmaf(raw.w, w, acc[3]);
}

// -- Specialized kernel: D=32, BF16 value, 4 lanes/query (uint4 = 8 BF16/lane), compile-time (L, P) ---

template <typename TOff, typename TWt, bool SOFTMAX, int L_C, int P_C, int BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS, 8)
void deform_attn_d32_bf16_static_kernel(
    const __nv_bfloat16* __restrict__ value,
    const TOff* __restrict__ offsets,
    const TWt* __restrict__ weights,
    const float* __restrict__ reference,
    __nv_bfloat16* __restrict__ out,
    ShapeTable shapes,
    int tokens,
    int queries,
    int M,
    int off_stride_b,
    int off_stride_q,
    int wt_stride_b,
    int wt_stride_q,
    int ref_stride_b,
    int ref_stride_q
) {
    constexpr int LANES = 4;
    constexpr int Q_PER_CTA = BLOCK_THREADS / LANES;
    constexpr int K = L_C * P_C;
    constexpr int N_GRP = K / 4;
    constexpr int P_GRPS = P_C / 4;

    const int lane_id = threadIdx.x & 31;
    const int d_lane = lane_id & 3;
    const int base_lane = lane_id & ~3;
    const unsigned group_mask = 0xFu << base_lane;

    const int q = blockIdx.x * Q_PER_CTA + (threadIdx.x >> 2);
    if (q >= queries) return;

    const int m = blockIdx.y;
    const int b = blockIdx.z;

    const TWt* wt_base = weights + b * wt_stride_b + q * wt_stride_q + m * K;
    float w_reg[N_GRP];

    if constexpr (SOFTMAX) {
        float mx = -3.402823466e+38f;
        #pragma unroll
        for (int g = 0; g < N_GRP; ++g) {
            float v = load_as_float(wt_base + (g << 2) + d_lane);
            w_reg[g] = v;
            mx = fmaxf(mx, v);
        }
        mx = fmaxf(mx, __shfl_xor_sync(group_mask, mx, 2));
        mx = fmaxf(mx, __shfl_xor_sync(group_mask, mx, 1));

        float sum = 0.0f;
        #pragma unroll
        for (int g = 0; g < N_GRP; ++g) {
            float e = __expf(w_reg[g] - mx);
            w_reg[g] = e;
            sum += e;
        }
        sum += __shfl_xor_sync(group_mask, sum, 2);
        sum += __shfl_xor_sync(group_mask, sum, 1);
        const float inv_sum = __frcp_rn(sum);

        #pragma unroll
        for (int g = 0; g < N_GRP; ++g) {
            w_reg[g] *= inv_sum;
        }
    } else {
        #pragma unroll
        for (int g = 0; g < N_GRP; ++g) {
            w_reg[g] = load_as_float(wt_base + (g << 2) + d_lane);
        }
    }

    const float2 ref = __ldg(reinterpret_cast<const float2*>(reference + b * ref_stride_b + q * ref_stride_q));
    const float ref_x = ref.x;
    const float ref_y = ref.y;

    const TOff* off_base = offsets + b * off_stride_b + q * off_stride_q + m * (K * 2);
    const uint4* base_ptr = reinterpret_cast<const uint4*>(value) + d_lane;
    const int batch_tok = b * tokens;
    const int step_x = M << 2;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll
    for (int l = 0; l < L_C; ++l) {
        const int H = shapes.h[l];
        const int W = shapes.w[l];
        const int start = shapes.start[l];
        const float hf = static_cast<float>(H);
        const float wf = static_cast<float>(W);
        const int level_tok_base = batch_tok + start;
        const int step_y = (W * M) << 2;

        #pragma unroll
        for (int pg = 0; pg < P_GRPS; ++pg) {
            const int g_base = l * P_GRPS + pg;
            const int tap_k = (g_base << 2) + d_lane;
            const float2 off = load_pair_as_float2(off_base + tap_k * 2);
            const float wt = w_reg[g_base];

            const float px = fmaf(ref_x, wf, off.x) - 0.5f;
            const float py = fmaf(ref_y, hf, off.y) - 0.5f;
            const float x0f = floorf(px);
            const float y0f = floorf(py);
            const float lx = px - x0f;
            const float ly = py - y0f;
            const int x0 = static_cast<int>(x0f);
            const int y0 = static_cast<int>(y0f);

            const float omt_x = 1.0f - lx;
            const float omt_y = 1.0f - ly;
            const float my_w00 = wt * omt_x * omt_y;
            const float my_w01 = wt * lx * omt_y;
            const float my_w10 = wt * omt_x * ly;
            const float my_w11 = wt * lx * ly;

            const int x0_ok = (x0 >= 0) & (x0 < W);
            const int x1_ok = (x0 + 1 >= 0) & (x0 + 1 < W);
            const int y0_ok = (y0 >= 0) & (y0 < H);
            const int y1_ok = (y0 + 1 >= 0) & (y0 + 1 < H);
            const int my_fl = (y0_ok & x0_ok)
                            | ((y0_ok & x1_ok) << 1)
                            | ((y1_ok & x0_ok) << 2)
                            | ((y1_ok & x1_ok) << 3);
            const int my_off0 = ((level_tok_base + y0 * W + x0) * M + m) << 2;

            #pragma unroll 1
            for (int s = 0; s < 4; ++s) {
                const int src = base_lane + s;
                const int fl = __shfl_sync(group_mask, my_fl, src);
                const int off0 = __shfl_sync(group_mask, my_off0, src);
                const float w00 = __shfl_sync(group_mask, my_w00, src);
                const float w01 = __shfl_sync(group_mask, my_w01, src);
                const float w10 = __shfl_sync(group_mask, my_w10, src);
                const float w11 = __shfl_sync(group_mask, my_w11, src);

                if (fl == 0) continue;
                const uint4* p00 = base_ptr + off0;
                const uint4* p10 = p00 + step_y;
                const uint4 v00 = ldg_u4_pred(p00, fl & 1);
                const uint4 v01 = ldg_u4_pred(p00 + step_x, fl & 2);
                const uint4 v10 = ldg_u4_pred(p10, fl & 4);
                const uint4 v11 = ldg_u4_pred(p10 + step_x, fl & 8);
                fma_bf16x8(acc, v00, w00);
                fma_bf16x8(acc, v01, w01);
                fma_bf16x8(acc, v10, w10);
                fma_bf16x8(acc, v11, w11);
            }
        }
    }

    uint4* out_v4 = reinterpret_cast<uint4*>(out);
    const int out_row = (b * queries + q) * M + m;
    out_v4[out_row * 4 + d_lane] = pack_bf16x8(acc);
}

// -- General BF16 kernel for D in {16, 32, 64, 128} and any (L, P) with L*P <= 64 ---------------------

template <typename TOff, typename TWt, bool SOFTMAX, int LANES, int BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS, 4)
void deform_attn_bf16_general_kernel(
    const __nv_bfloat16* __restrict__ value,
    const TOff* __restrict__ offsets,
    const TWt* __restrict__ weights,
    const float* __restrict__ reference,
    __nv_bfloat16* __restrict__ out,
    ShapeTable shapes,
    int tokens,
    int queries,
    int M,
    int L,
    int P,
    int off_stride_b,
    int off_stride_q,
    int wt_stride_b,
    int wt_stride_q,
    int ref_stride_b,
    int ref_stride_q
) {
    constexpr int Q_PER_CTA = BLOCK_THREADS / LANES;
    constexpr int LANE_SHIFT = (LANES == 2) ? 1 : (LANES == 4) ? 2 : (LANES == 8) ? 3 : 4;
    constexpr int LANE_MASK = LANES - 1;
    constexpr int MAX_G = (MAX_K + LANES - 1) / LANES;

    const int lane_id = threadIdx.x & 31;
    const int d_lane = lane_id & LANE_MASK;
    const int base_lane = lane_id & ~LANE_MASK;
    const unsigned group_mask = ((1u << LANES) - 1u) << base_lane;

    const int q = blockIdx.x * Q_PER_CTA + (threadIdx.x >> LANE_SHIFT);
    if (q >= queries) return;

    const int m = blockIdx.y;
    const int b = blockIdx.z;

    const int K = L * P;
    const int n_grp = (K + LANES - 1) >> LANE_SHIFT;

    const TWt* wt_base = weights + b * wt_stride_b + q * wt_stride_q + m * K;
    float w_reg[MAX_G];

    if constexpr (SOFTMAX) {
        float mx = -3.402823466e+38f;
        #pragma unroll
        for (int g = 0; g < MAX_G; ++g) {
            int k = (g << LANE_SHIFT) + d_lane;
            if (k < K) {
                float v = load_as_float(wt_base + k);
                w_reg[g] = v;
                mx = fmaxf(mx, v);
            }
        }
        #pragma unroll
        for (int offset = LANES >> 1; offset > 0; offset >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(group_mask, mx, offset));
        }
        float sum = 0.0f;
        #pragma unroll
        for (int g = 0; g < MAX_G; ++g) {
            int k = (g << LANE_SHIFT) + d_lane;
            if (k < K) {
                float e = __expf(w_reg[g] - mx);
                w_reg[g] = e;
                sum += e;
            }
        }
        #pragma unroll
        for (int offset = LANES >> 1; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(group_mask, sum, offset);
        }
        float inv_sum = __frcp_rn(sum);
        #pragma unroll
        for (int g = 0; g < MAX_G; ++g) {
            int k = (g << LANE_SHIFT) + d_lane;
            if (k < K) w_reg[g] *= inv_sum;
        }
    } else {
        #pragma unroll
        for (int g = 0; g < MAX_G; ++g) {
            int k = (g << LANE_SHIFT) + d_lane;
            if (k < K) w_reg[g] = load_as_float(wt_base + k);
        }
    }

    const float2 ref = __ldg(reinterpret_cast<const float2*>(reference + b * ref_stride_b + q * ref_stride_q));
    const float ref_x = ref.x;
    const float ref_y = ref.y;

    const TOff* off_base = offsets + b * off_stride_b + q * off_stride_q + m * (K * 2);
    const uint4* base_ptr = reinterpret_cast<const uint4*>(value) + d_lane;
    const int batch_tok = b * tokens;
    const int step_x = M * LANES;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int g = 0; g < n_grp; ++g) {
        const int tap_k = (g << LANE_SHIFT) + d_lane;
        int my_fl = 0;
        int my_off0 = 0;
        int my_step_y = 0;
        float my_w00 = 0.0f, my_w01 = 0.0f, my_w10 = 0.0f, my_w11 = 0.0f;

        if (tap_k < K) {
            const int l = tap_k / P;
            const int H = shapes.h[l];
            const int W = shapes.w[l];
            const int start = shapes.start[l];
            const float2 off = load_pair_as_float2(off_base + tap_k * 2);
            const float wt = w_reg[g];

            const float px = fmaf(ref_x, static_cast<float>(W), off.x) - 0.5f;
            const float py = fmaf(ref_y, static_cast<float>(H), off.y) - 0.5f;
            const float x0f = floorf(px);
            const float y0f = floorf(py);
            const float lx = px - x0f;
            const float ly = py - y0f;
            const int x0 = static_cast<int>(x0f);
            const int y0 = static_cast<int>(y0f);

            const float omt_x = 1.0f - lx;
            const float omt_y = 1.0f - ly;
            my_w00 = wt * omt_x * omt_y;
            my_w01 = wt * lx * omt_y;
            my_w10 = wt * omt_x * ly;
            my_w11 = wt * lx * ly;

            const int x0_ok = (x0 >= 0) & (x0 < W);
            const int x1_ok = (x0 + 1 >= 0) & (x0 + 1 < W);
            const int y0_ok = (y0 >= 0) & (y0 < H);
            const int y1_ok = (y0 + 1 >= 0) & (y0 + 1 < H);
            my_fl = (y0_ok & x0_ok)
                  | ((y0_ok & x1_ok) << 1)
                  | ((y1_ok & x0_ok) << 2)
                  | ((y1_ok & x1_ok) << 3);
            my_off0 = ((batch_tok + start + y0 * W + x0) * M + m) * LANES;
            my_step_y = (W * M) * LANES;
        }

        #pragma unroll 1
        for (int s = 0; s < LANES; ++s) {
            const int src = base_lane + s;
            const int fl = __shfl_sync(group_mask, my_fl, src);
            const int off0 = __shfl_sync(group_mask, my_off0, src);
            const int step_y = __shfl_sync(group_mask, my_step_y, src);
            const float w00 = __shfl_sync(group_mask, my_w00, src);
            const float w01 = __shfl_sync(group_mask, my_w01, src);
            const float w10 = __shfl_sync(group_mask, my_w10, src);
            const float w11 = __shfl_sync(group_mask, my_w11, src);

            if (fl == 0) continue;
            const uint4* p00 = base_ptr + off0;
            const uint4* p10 = p00 + step_y;
            const uint4 v00 = ldg_u4_pred(p00, fl & 1);
            const uint4 v01 = ldg_u4_pred(p00 + step_x, fl & 2);
            const uint4 v10 = ldg_u4_pred(p10, fl & 4);
            const uint4 v11 = ldg_u4_pred(p10 + step_x, fl & 8);
            fma_bf16x8(acc, v00, w00);
            fma_bf16x8(acc, v01, w01);
            fma_bf16x8(acc, v10, w10);
            fma_bf16x8(acc, v11, w11);
        }
    }

    uint4* out_v4 = reinterpret_cast<uint4*>(out);
    const int out_row = (b * queries + q) * M + m;
    out_v4[out_row * LANES + d_lane] = pack_bf16x8(acc);
}

// -- FP32 D=32 kernel: 8 lanes/query (float4 = 4 FP32/lane), branchless PTX predicated loads ----------

template <bool SOFTMAX, int BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS, 4)
void deform_attn_d32_fp32_kernel(
    const float* __restrict__ value,
    const float* __restrict__ offsets,
    const float* __restrict__ weights,
    const float* __restrict__ reference,
    float* __restrict__ out,
    ShapeTable shapes,
    int tokens,
    int queries,
    int M,
    int L,
    int P,
    int off_stride_b,
    int off_stride_q,
    int wt_stride_b,
    int wt_stride_q,
    int ref_stride_b,
    int ref_stride_q
) {
    constexpr int LANES = 8;
    constexpr int Q_PER_CTA = BLOCK_THREADS / LANES;

    const int lane_id = threadIdx.x & 31;
    const int d_lane = lane_id & 7;
    const int base_lane = lane_id & ~7;
    const unsigned group_mask = 0xFFu << base_lane;

    const int q = blockIdx.x * Q_PER_CTA + (threadIdx.x >> 3);
    if (q >= queries) return;

    const int m = blockIdx.y;
    const int b = blockIdx.z;

    const int K = L * P;
    const int n_grp = (K + 7) >> 3;

    const float* wt_base = weights + b * wt_stride_b + q * wt_stride_q + m * K;
    float w_reg[MAX_K / 8];

    if constexpr (SOFTMAX) {
        float mx = -3.402823466e+38f;
        #pragma unroll
        for (int g = 0; g < MAX_K / 8; ++g) {
            int k = (g << 3) + d_lane;
            if (k < K) {
                float v = __ldg(wt_base + k);
                w_reg[g] = v;
                mx = fmaxf(mx, v);
            }
        }
        mx = fmaxf(mx, __shfl_xor_sync(group_mask, mx, 4));
        mx = fmaxf(mx, __shfl_xor_sync(group_mask, mx, 2));
        mx = fmaxf(mx, __shfl_xor_sync(group_mask, mx, 1));

        float sum = 0.0f;
        #pragma unroll
        for (int g = 0; g < MAX_K / 8; ++g) {
            int k = (g << 3) + d_lane;
            if (k < K) {
                float e = expf(w_reg[g] - mx);
                w_reg[g] = e;
                sum += e;
            }
        }
        sum += __shfl_xor_sync(group_mask, sum, 4);
        sum += __shfl_xor_sync(group_mask, sum, 2);
        sum += __shfl_xor_sync(group_mask, sum, 1);
        const float inv_sum = 1.0f / sum;

        #pragma unroll
        for (int g = 0; g < MAX_K / 8; ++g) {
            int k = (g << 3) + d_lane;
            if (k < K) w_reg[g] *= inv_sum;
        }
    } else {
        #pragma unroll
        for (int g = 0; g < MAX_K / 8; ++g) {
            int k = (g << 3) + d_lane;
            if (k < K) w_reg[g] = __ldg(wt_base + k);
        }
    }

    const float2 ref = __ldg(reinterpret_cast<const float2*>(reference + b * ref_stride_b + q * ref_stride_q));
    const float ref_x = ref.x;
    const float ref_y = ref.y;

    const float* off_base = offsets + b * off_stride_b + q * off_stride_q + m * (K * 2);
    const float4* base_ptr = reinterpret_cast<const float4*>(value) + d_lane;
    const int batch_tok = b * tokens;
    const int step_x = M << 3;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int g = 0; g < n_grp; ++g) {
        const int tap_k = (g << 3) + d_lane;
        int my_fl = 0;
        int my_off0 = 0;
        int my_step_y = 0;
        float my_w00 = 0.0f, my_w01 = 0.0f, my_w10 = 0.0f, my_w11 = 0.0f;

        if (tap_k < K) {
            const int l = tap_k / P;
            const int H = shapes.h[l];
            const int W = shapes.w[l];
            const int start = shapes.start[l];
            const float2 off = __ldg(reinterpret_cast<const float2*>(off_base + tap_k * 2));
            const float wt = w_reg[g];

            const float px = fmaf(ref_x, static_cast<float>(W), off.x) - 0.5f;
            const float py = fmaf(ref_y, static_cast<float>(H), off.y) - 0.5f;
            const float x0f = floorf(px);
            const float y0f = floorf(py);
            const float lx = px - x0f;
            const float ly = py - y0f;
            const int x0 = static_cast<int>(x0f);
            const int y0 = static_cast<int>(y0f);

            const float omt_x = 1.0f - lx;
            const float omt_y = 1.0f - ly;
            my_w00 = wt * omt_x * omt_y;
            my_w01 = wt * lx * omt_y;
            my_w10 = wt * omt_x * ly;
            my_w11 = wt * lx * ly;

            const int x0_ok = (x0 >= 0) & (x0 < W);
            const int x1_ok = (x0 + 1 >= 0) & (x0 + 1 < W);
            const int y0_ok = (y0 >= 0) & (y0 < H);
            const int y1_ok = (y0 + 1 >= 0) & (y0 + 1 < H);
            my_fl = (y0_ok & x0_ok)
                  | ((y0_ok & x1_ok) << 1)
                  | ((y1_ok & x0_ok) << 2)
                  | ((y1_ok & x1_ok) << 3);
            my_off0 = ((batch_tok + start + y0 * W + x0) * M + m) << 3;
            my_step_y = (W * M) << 3;
        }

        #pragma unroll 1
        for (int s = 0; s < 8; ++s) {
            const int src = base_lane + s;
            const int fl = __shfl_sync(group_mask, my_fl, src);
            const int off0 = __shfl_sync(group_mask, my_off0, src);
            const int step_y = __shfl_sync(group_mask, my_step_y, src);
            const float w00 = __shfl_sync(group_mask, my_w00, src);
            const float w01 = __shfl_sync(group_mask, my_w01, src);
            const float w10 = __shfl_sync(group_mask, my_w10, src);
            const float w11 = __shfl_sync(group_mask, my_w11, src);

            if (fl == 0) continue;
            const float4* p00 = base_ptr + off0;
            const float4* p10 = p00 + step_y;
            const float4 v00 = ldg_f4_pred(p00, fl & 1);
            const float4 v01 = ldg_f4_pred(p00 + step_x, fl & 2);
            const float4 v10 = ldg_f4_pred(p10, fl & 4);
            const float4 v11 = ldg_f4_pred(p10 + step_x, fl & 8);
            fma_fp32x4(acc, v00, w00);
            fma_fp32x4(acc, v01, w01);
            fma_fp32x4(acc, v10, w10);
            fma_fp32x4(acc, v11, w11);
        }
    }

    float4* out_f4 = reinterpret_cast<float4*>(out);
    const int out_row = (b * queries + q) * M + m;
    out_f4[out_row * 8 + d_lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
}

template <typename TOff, typename TWt, bool SOFTMAX>
int dispatch_bf16(
    const void* value, const void* offsets, const void* weights, const void* reference, void* out,
    const ShapeTable& shapes,
    int N, int tokens, int queries, int M, int L, int P, int D,
    int off_sb, int off_sq, int wt_sb, int wt_sq, int ref_sb, int ref_sq,
    cudaStream_t stream
) {
    constexpr int BLOCK = 128;
    const auto* val_p = static_cast<const __nv_bfloat16*>(value);
    const auto* off_p = static_cast<const TOff*>(offsets);
    const auto* wt_p = static_cast<const TWt*>(weights);
    const auto* ref_p = static_cast<const float*>(reference);
    auto* out_p = static_cast<__nv_bfloat16*>(out);

    if (D == 32 && L == 5 && P == 8) {
        constexpr int Q_PER_CTA = BLOCK / 4;
        dim3 grid((queries + Q_PER_CTA - 1) / Q_PER_CTA, M, N);
        deform_attn_d32_bf16_static_kernel<TOff, TWt, SOFTMAX, 5, 8, BLOCK><<<grid, BLOCK, 0, stream>>>(
            val_p, off_p, wt_p, ref_p, out_p, shapes,
            tokens, queries, M, off_sb, off_sq, wt_sb, wt_sq, ref_sb, ref_sq
        );
    } else if (D == 32 && L == 4 && P == 8) {
        constexpr int Q_PER_CTA = BLOCK / 4;
        dim3 grid((queries + Q_PER_CTA - 1) / Q_PER_CTA, M, N);
        deform_attn_d32_bf16_static_kernel<TOff, TWt, SOFTMAX, 4, 8, BLOCK><<<grid, BLOCK, 0, stream>>>(
            val_p, off_p, wt_p, ref_p, out_p, shapes,
            tokens, queries, M, off_sb, off_sq, wt_sb, wt_sq, ref_sb, ref_sq
        );
    } else if (D == 16) {
        constexpr int Q_PER_CTA = BLOCK / 2;
        dim3 grid((queries + Q_PER_CTA - 1) / Q_PER_CTA, M, N);
        deform_attn_bf16_general_kernel<TOff, TWt, SOFTMAX, 2, BLOCK><<<grid, BLOCK, 0, stream>>>(
            val_p, off_p, wt_p, ref_p, out_p, shapes,
            tokens, queries, M, L, P, off_sb, off_sq, wt_sb, wt_sq, ref_sb, ref_sq
        );
    } else if (D == 32) {
        constexpr int Q_PER_CTA = BLOCK / 4;
        dim3 grid((queries + Q_PER_CTA - 1) / Q_PER_CTA, M, N);
        deform_attn_bf16_general_kernel<TOff, TWt, SOFTMAX, 4, BLOCK><<<grid, BLOCK, 0, stream>>>(
            val_p, off_p, wt_p, ref_p, out_p, shapes,
            tokens, queries, M, L, P, off_sb, off_sq, wt_sb, wt_sq, ref_sb, ref_sq
        );
    } else if (D == 64) {
        constexpr int Q_PER_CTA = BLOCK / 8;
        dim3 grid((queries + Q_PER_CTA - 1) / Q_PER_CTA, M, N);
        deform_attn_bf16_general_kernel<TOff, TWt, SOFTMAX, 8, BLOCK><<<grid, BLOCK, 0, stream>>>(
            val_p, off_p, wt_p, ref_p, out_p, shapes,
            tokens, queries, M, L, P, off_sb, off_sq, wt_sb, wt_sq, ref_sb, ref_sq
        );
    } else if (D == 128) {
        constexpr int Q_PER_CTA = BLOCK / 16;
        dim3 grid((queries + Q_PER_CTA - 1) / Q_PER_CTA, M, N);
        deform_attn_bf16_general_kernel<TOff, TWt, SOFTMAX, 16, BLOCK><<<grid, BLOCK, 0, stream>>>(
            val_p, off_p, wt_p, ref_p, out_p, shapes,
            tokens, queries, M, L, P, off_sb, off_sq, wt_sb, wt_sq, ref_sb, ref_sq
        );
    } else {
        return -1;
    }
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" int launch_deformable_attention(
    const void* value,
    const void* offsets,
    const void* weights,
    const void* reference,
    void* out,
    const int* shapes_hw,  // host array of 2*L ints: [h0, w0, h1, w1, ...]
    int N,
    int tokens,
    int queries,
    int M,
    int L,
    int P,
    int D,
    int off_stride_b,
    int off_stride_q,
    int wt_stride_b,
    int wt_stride_q,
    int ref_stride_b,
    int ref_stride_q,
    int val_dtype,  // 0=fp32, 1=bf16
    int off_dtype,  // 0=fp32, 1=bf16
    int wt_dtype,   // 0=fp32, 1=bf16
    int softmax,
    void* stream_ptr
) {
    if (L <= 0 || L > MAX_LEVELS || L * P > MAX_K || queries == 0 || N == 0 || M == 0) {
        return (queries == 0 || N == 0 || M == 0) ? 0 : -1;
    }
    ShapeTable shapes{};
    int start = 0;
    for (int l = 0; l < L; ++l) {
        shapes.h[l] = shapes_hw[l * 2];
        shapes.w[l] = shapes_hw[l * 2 + 1];
        shapes.start[l] = start;
        start += shapes.h[l] * shapes.w[l];
    }

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    if (val_dtype == 1) {
        if (off_dtype == 1 && wt_dtype == 1) {
            return softmax
                ? dispatch_bf16<__nv_bfloat16, __nv_bfloat16, true>(
                      value, offsets, weights, reference, out, shapes,
                      N, tokens, queries, M, L, P, D,
                      off_stride_b, off_stride_q, wt_stride_b, wt_stride_q, ref_stride_b, ref_stride_q, stream)
                : dispatch_bf16<__nv_bfloat16, __nv_bfloat16, false>(
                      value, offsets, weights, reference, out, shapes,
                      N, tokens, queries, M, L, P, D,
                      off_stride_b, off_stride_q, wt_stride_b, wt_stride_q, ref_stride_b, ref_stride_q, stream);
        }
        if (off_dtype == 1 && wt_dtype == 0) {
            return softmax
                ? dispatch_bf16<__nv_bfloat16, float, true>(
                      value, offsets, weights, reference, out, shapes,
                      N, tokens, queries, M, L, P, D,
                      off_stride_b, off_stride_q, wt_stride_b, wt_stride_q, ref_stride_b, ref_stride_q, stream)
                : dispatch_bf16<__nv_bfloat16, float, false>(
                      value, offsets, weights, reference, out, shapes,
                      N, tokens, queries, M, L, P, D,
                      off_stride_b, off_stride_q, wt_stride_b, wt_stride_q, ref_stride_b, ref_stride_q, stream);
        }
        if (off_dtype == 0 && wt_dtype == 0) {
            return softmax
                ? dispatch_bf16<float, float, true>(
                      value, offsets, weights, reference, out, shapes,
                      N, tokens, queries, M, L, P, D,
                      off_stride_b, off_stride_q, wt_stride_b, wt_stride_q, ref_stride_b, ref_stride_q, stream)
                : dispatch_bf16<float, float, false>(
                      value, offsets, weights, reference, out, shapes,
                      N, tokens, queries, M, L, P, D,
                      off_stride_b, off_stride_q, wt_stride_b, wt_stride_q, ref_stride_b, ref_stride_q, stream);
        }
        return -1;
    }

    if (val_dtype == 0 && D == 32 && off_dtype == 0 && wt_dtype == 0) {
        constexpr int BLOCK = 128;
        constexpr int Q_PER_CTA = BLOCK / 8;
        dim3 grid((queries + Q_PER_CTA - 1) / Q_PER_CTA, M, N);
        const auto* val_p = static_cast<const float*>(value);
        const auto* off_p = static_cast<const float*>(offsets);
        const auto* wt_p = static_cast<const float*>(weights);
        const auto* ref_p = static_cast<const float*>(reference);
        auto* out_p = static_cast<float*>(out);
        if (softmax) {
            deform_attn_d32_fp32_kernel<true, BLOCK><<<grid, BLOCK, 0, stream>>>(
                val_p, off_p, wt_p, ref_p, out_p, shapes, tokens, queries, M, L, P,
                off_stride_b, off_stride_q, wt_stride_b, wt_stride_q, ref_stride_b, ref_stride_q);
        } else {
            deform_attn_d32_fp32_kernel<false, BLOCK><<<grid, BLOCK, 0, stream>>>(
                val_p, off_p, wt_p, ref_p, out_p, shapes, tokens, queries, M, L, P,
                off_stride_b, off_stride_q, wt_stride_b, wt_stride_q, ref_stride_b, ref_stride_q);
        }
        return static_cast<int>(cudaGetLastError());
    }

    return -1;
}
