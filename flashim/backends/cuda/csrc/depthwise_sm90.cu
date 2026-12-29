// Hopper (sm_90) depthwise 5x5 + ReLU (+ pointwise) CUDA C++ kernels, launched through ctypes.
//
//  * dw5x5_relu_bf16: BF16 depthwise 5x5 + FP32 bias + ReLU -> BF16 [B, H, W, C] (any C % 64 == 0).
//    Bit-identical to Triton _depthwise5x5_relu_bf16_kernel (2.36-2.70x faster on H800, up to 2.15 TB/s).
//  * dw5x5_relu_mxfp8: BF16 depthwise 5x5 + FP32 bias + ReLU -> dynamic per-(row, 32-ch) MXFP8 E4M3
//    [B*H*W, C] + SWIZZLE_32_4_4 E8M0 scales (any C % 64 == 0). Uses 16-lane warp shuffles, exact
//    integer MXFP8 exponent ((u + 0x1FFFFF) >> 23) - 8, and cvt.rn.satfinite.e4m3x2.f32 (1.10-1.52x
//    faster than TileLang TMA on H800).
//  * dwpw_mxfp8_sm90: fused Two-Stage CTA depthwise 5x5 + ReLU + dynamic MXFP8 + E4M3 mma.sync
//    m16n8k32 pointwise GEMM + bias -> BF16 [B, H, W, C] for C in {128, 192, 512}:
//    - C=128, 192: B and packed E8M0 B-scales preloaded once into registers across all M tiles (1.58-1.72x).
//    - C=512: M=128 (BM=128, BN=64) with 3-stage cp.async B staging in smem + packed B-scales (1.35-1.45x).
//  * dwpw_int8_sm90: fused Two-Stage CTA INT8 depthwise + quantize + s8 mma.sync m16n8k32 pointwise
//    GEMM + dequant + bias -> BF16 [B, H, W, C] for C in {128, 192}, bit-identical to the composite
//    reference (1.57-1.70x faster than dypw_kernel on C=128; 1.11x faster than composite on C=192).
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

__device__ __forceinline__ unsigned pack_bf16(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const unsigned*>(&v);
}

// Fast exact MXFP8 quantization of two non-negative ReLU activations (a0, a1) within a 32-channel
// group (16 lanes per group: lanes 0..15 and lanes 16..31 of a warp).
// Returns packed E4M3x2 (a0 in low byte, a1 in high byte) and outputs biased E8M0 (0..254).
__device__ __forceinline__ unsigned short mxfp8_quant_pair(float a0, float a1, uint8_t& e8m0_out) {
  float m = fmaxf(a0, a1);
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 8));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
  const uint32_t u = __float_as_uint(m);
  const int e8m0 = (m == 0.0f) ? 0 : min(254, max(0, (int)((u + 0x1FFFFFu) >> 23) - 8));
  e8m0_out = static_cast<uint8_t>(e8m0);
  const float inv = (m == 0.0f)
                        ? 0.0f
                        : (e8m0 == 254 ? __uint_as_float(0x00400000u) : __uint_as_float((uint32_t)(254 - e8m0) << 23));
  unsigned short packed;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(a1 * inv), "f"(a0 * inv));
  return packed;
}

__device__ __forceinline__ float e8m0_to_float(uint32_t e) { return __uint_as_float(e << 23); }

__device__ __forceinline__ void ldmatrix_a4_strided(unsigned (&a)[4], const void* base, int srow, int row, int k) {
  const int lane = threadIdx.x & 31;
  const unsigned addr = static_cast<unsigned>(
      __cvta_generic_to_shared(static_cast<const uint8_t*>(base) + (row + (lane & 15)) * srow + k * 32 + (lane >> 4) * 16));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
               : "r"(addr));
}

__device__ __forceinline__ void mma_e4m3(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_s8(unsigned (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32.satfinite {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* gmem_ptr) {
  const unsigned saddr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(saddr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// 5-row ring-buffered depthwise 5x5 step (zero register-to-register accumulator moves).
template <int COLS, int R, bool INTERIOR, typename EmitFn>
__device__ __forceinline__ void dw_ring_step(const unsigned*& row, int row_words, int cw, const bool (&col_ok)[COLS + 4],
                                             const float (&wt)[25][2], float (&acc)[5][COLS][2], int step, int y0, int H,
                                             EmitFn&& emit) {
  const int iy = y0 - 2 + step;
  const bool row_ok = INTERIOR || (iy >= 0 && iy < H);
  float2 v[COLS + 4];
#pragma unroll
  for (int j = 0; j < COLS + 4; ++j) {
    unsigned bits = 0u;
    if (INTERIOR || (row_ok && col_ok[j])) bits = __ldg(row + j * cw);
    v[j] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits));
  }
  row += row_words;
#pragma unroll
  for (int s = 0; s < 5; ++s) {
    const int slot = (R + s) % 5;
    const int ky = 4 - s;
#pragma unroll
    for (int j = 0; j < COLS; ++j) {
#pragma unroll
      for (int kx = 0; kx < 5; ++kx) {
        acc[slot][j][0] = fmaf(v[j + kx].x, wt[ky * 5 + kx][0], acc[slot][j][0]);
        acc[slot][j][1] = fmaf(v[j + kx].y, wt[ky * 5 + kx][1], acc[slot][j][1]);
      }
    }
  }
  constexpr int out_slot = R % 5;
  if (step >= 4 && (INTERIOR || iy - 2 < H)) {
    emit(acc[out_slot], step - 4);
  }
#pragma unroll
  for (int j = 0; j < COLS; ++j) acc[out_slot][j][0] = acc[out_slot][j][1] = 0.0f;
}

// -- 1. BF16 depthwise 5x5 + bias + ReLU (fully unrolled TH=8) --------------------------------------------------

template <int COLS, int TH, int C, bool INTERIOR>
__device__ __forceinline__ void dw_bf16_body(const unsigned* __restrict__ xb, unsigned* __restrict__ ob,
                                             const float (&wt)[25][2], float b0, float b1, int H, int W, int channels,
                                             int x0, int y0) {
  const int cw = (C ? C : channels) / 2;
  const int row_words = W * cw;
  bool col_ok[COLS + 4];
#pragma unroll
  for (int j = 0; j < COLS + 4; ++j) col_ok[j] = INTERIOR || (x0 - 2 + j >= 0 && x0 - 2 + j < W);
  const unsigned* row = xb + (ptrdiff_t)(y0 - 2) * row_words + (ptrdiff_t)(x0 - 2) * cw;
  unsigned* orow = ob + ((size_t)y0 * W + x0) * cw;

  float acc[5][COLS][2];
#pragma unroll
  for (int s = 0; s < 5; ++s)
#pragma unroll
    for (int j = 0; j < COLS; ++j) acc[s][j][0] = acc[s][j][1] = 0.0f;

#pragma unroll
  for (int step = 0; step < TH + 4; ++step) {
    const int iy = y0 - 2 + step;
    const bool row_ok = INTERIOR || (iy >= 0 && iy < H);
    float2 v[COLS + 4];
#pragma unroll
    for (int j = 0; j < COLS + 4; ++j) {
      unsigned bits = 0u;
      if (INTERIOR || (row_ok && col_ok[j])) bits = __ldg(row + j * cw);
      v[j] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits));
    }
    row += row_words;
#pragma unroll
    for (int s = 0; s < 5; ++s) {
      const int ky = 4 - s;
#pragma unroll
      for (int j = 0; j < COLS; ++j) {
#pragma unroll
        for (int kx = 0; kx < 5; ++kx) {
          acc[s][j][0] = fmaf(v[j + kx].x, wt[ky * 5 + kx][0], acc[s][j][0]);
          acc[s][j][1] = fmaf(v[j + kx].y, wt[ky * 5 + kx][1], acc[s][j][1]);
        }
      }
    }
    if (step >= 4 && (INTERIOR || iy - 2 < H)) {
#pragma unroll
      for (int j = 0; j < COLS; ++j) {
        if (INTERIOR || x0 + j < W) {
          orow[j * cw] = pack_bf16(fmaxf(acc[0][j][0] + b0, 0.0f), fmaxf(acc[0][j][1] + b1, 0.0f));
        }
      }
      orow += row_words;
    }
#pragma unroll
    for (int s = 0; s < 4; ++s)
#pragma unroll
      for (int j = 0; j < COLS; ++j) {
        acc[s][j][0] = acc[s + 1][j][0];
        acc[s][j][1] = acc[s + 1][j][1];
      }
#pragma unroll
    for (int j = 0; j < COLS; ++j) acc[4][j][0] = acc[4][j][1] = 0.0f;
  }
}

template <int COLS, int TH, int C>
__global__ void dw_bf16_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                               const float* __restrict__ bias, __nv_bfloat16* __restrict__ out, int H, int W,
                               int channels) {
  const int ch = C ? C : channels;
  const int c = (blockIdx.x * 32 + threadIdx.x) * 2;
  const int x0 = (blockIdx.y * blockDim.y + threadIdx.y) * COLS;
  const int ytiles = (H + TH - 1) / TH;
  const int b = blockIdx.z / ytiles;
  const int y0 = (blockIdx.z % ytiles) * TH;
  if (x0 >= W) return;
  float wt[25][2];
#pragma unroll
  for (int t = 0; t < 25; ++t) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(w + t * ch + c));
    wt[t][0] = f.x;
    wt[t][1] = f.y;
  }
  const float b0 = bias[c], b1 = bias[c + 1];
  const size_t image = (size_t)b * H * W * ch;
  const unsigned* xb = reinterpret_cast<const unsigned*>(x + image + c);
  unsigned* ob = reinterpret_cast<unsigned*>(out + image + c);
  const int xc = blockIdx.y * blockDim.y * COLS;
  const bool interior = y0 >= 2 && y0 + TH + 2 <= H && xc >= 2 && xc + COLS * (int)blockDim.y + 2 <= W;
  if (interior)
    dw_bf16_body<COLS, TH, C, true>(xb, ob, wt, b0, b1, H, W, ch, x0, y0);
  else
    dw_bf16_body<COLS, TH, C, false>(xb, ob, wt, b0, b1, H, W, ch, x0, y0);
}

template <int COLS, int TH, int C>
int launch_dw_bf16_c(const void* x, const void* w, const float* bias, void* out, int B, int H, int W, int channels,
                     int cy, cudaStream_t stream) {
  const dim3 block(32, cy);
  const dim3 grid((C ? C : channels) / 64, (W + COLS * cy - 1) / (COLS * cy), B * ((H + TH - 1) / TH));
  dw_bf16_kernel<COLS, TH, C><<<grid, block, 0, stream>>>(static_cast<const __nv_bfloat16*>(x),
                                                          static_cast<const __nv_bfloat16*>(w), bias,
                                                          static_cast<__nv_bfloat16*>(out), H, W, channels);
  return (int)cudaGetLastError();
}

template <int COLS, int TH>
int launch_dw_bf16_t(const void* x, const void* w, const float* bias, void* out, int B, int H, int W, int C, int cy,
                     cudaStream_t stream) {
  switch (C) {
    case 128: return launch_dw_bf16_c<COLS, TH, 128>(x, w, bias, out, B, H, W, C, cy, stream);
    case 192: return launch_dw_bf16_c<COLS, TH, 192>(x, w, bias, out, B, H, W, C, cy, stream);
    case 512: return launch_dw_bf16_c<COLS, TH, 512>(x, w, bias, out, B, H, W, C, cy, stream);
    case 576: return launch_dw_bf16_c<COLS, TH, 576>(x, w, bias, out, B, H, W, C, cy, stream);
    case 1152: return launch_dw_bf16_c<COLS, TH, 1152>(x, w, bias, out, B, H, W, C, cy, stream);
    case 1408: return launch_dw_bf16_c<COLS, TH, 1408>(x, w, bias, out, B, H, W, C, cy, stream);
  }
  return launch_dw_bf16_c<COLS, TH, 0>(x, w, bias, out, B, H, W, C, cy, stream);
}

// -- 2. MXFP8 depthwise 5x5 + bias + ReLU producer (fully unrolled TH=8) ----------------------------------------

template <int COLS, int TH, int C, bool INTERIOR>
__device__ __forceinline__ void dw_mxfp8_body(const unsigned* __restrict__ xb, uint8_t* __restrict__ ob,
                                              uint8_t* __restrict__ scale_bits, const float (&wt)[25][2], float b0,
                                              float b1, int b, int H, int W, int channels, int group, int scale_tiles,
                                              int x0, int y0) {
  const int ch = C ? C : channels;
  const int cw = ch / 2;
  const int row_words = W * cw;
  const int lane16 = threadIdx.x & 15;
  bool col_ok[COLS + 4];
#pragma unroll
  for (int j = 0; j < COLS + 4; ++j) col_ok[j] = INTERIOR || (x0 - 2 + j >= 0 && x0 - 2 + j < W);
  const unsigned* row = xb + (ptrdiff_t)(y0 - 2) * row_words + (ptrdiff_t)(x0 - 2) * cw;
  uint8_t* orow = ob + ((size_t)y0 * W + x0) * ch;
  size_t pix_row = (size_t)b * H * W + (size_t)y0 * W + x0;

  float acc[5][COLS][2];
#pragma unroll
  for (int s = 0; s < 5; ++s)
#pragma unroll
    for (int j = 0; j < COLS; ++j) acc[s][j][0] = acc[s][j][1] = 0.0f;

#pragma unroll
  for (int step = 0; step < TH + 4; ++step) {
    const int iy = y0 - 2 + step;
    const bool row_ok = INTERIOR || (iy >= 0 && iy < H);
    float2 v[COLS + 4];
#pragma unroll
    for (int j = 0; j < COLS + 4; ++j) {
      unsigned bits = 0u;
      if (INTERIOR || (row_ok && col_ok[j])) bits = __ldg(row + j * cw);
      v[j] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits));
    }
    row += row_words;
#pragma unroll
    for (int s = 0; s < 5; ++s) {
      const int ky = 4 - s;
#pragma unroll
      for (int j = 0; j < COLS; ++j) {
#pragma unroll
        for (int kx = 0; kx < 5; ++kx) {
          acc[s][j][0] = fmaf(v[j + kx].x, wt[ky * 5 + kx][0], acc[s][j][0]);
          acc[s][j][1] = fmaf(v[j + kx].y, wt[ky * 5 + kx][1], acc[s][j][1]);
        }
      }
    }
    if (step >= 4 && (INTERIOR || iy - 2 < H)) {
#pragma unroll
      for (int j = 0; j < COLS; ++j) {
        const float a0 = fmaxf(acc[0][j][0] + b0, 0.0f);
        const float a1 = fmaxf(acc[0][j][1] + b1, 0.0f);
        uint8_t e8m0;
        const unsigned short packed = mxfp8_quant_pair(a0, a1, e8m0);
        if (INTERIOR || x0 + j < W) {
          *reinterpret_cast<unsigned short*>(orow + j * ch) = packed;
          if (lane16 == 0) {
            const size_t r = pix_row + j;
            const size_t r_in = r & 127;
            const size_t soff =
                ((r >> 7) * (size_t)scale_tiles + (size_t)(group >> 2)) * 512 + (r_in & 31) * 16 + (r_in >> 5) * 4 + (group & 3);
            scale_bits[soff] = e8m0;
          }
        }
      }
      orow += (size_t)W * ch;
      pix_row += W;
    }
#pragma unroll
    for (int s = 0; s < 4; ++s)
#pragma unroll
      for (int j = 0; j < COLS; ++j) {
        acc[s][j][0] = acc[s + 1][j][0];
        acc[s][j][1] = acc[s + 1][j][1];
      }
#pragma unroll
    for (int j = 0; j < COLS; ++j) acc[4][j][0] = acc[4][j][1] = 0.0f;
  }
}

template <int COLS, int TH, int C>
__global__ void dw_mxfp8_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                const float* __restrict__ bias, uint8_t* __restrict__ out,
                                uint8_t* __restrict__ scale_bits, int H, int W, int channels) {
  const int ch = C ? C : channels;
  const int c = (blockIdx.x * 32 + threadIdx.x) * 2;
  const int group = c >> 5;
  const int scale_tiles = ((ch >> 5) + 3) >> 2;
  const int x0 = (blockIdx.y * blockDim.y + threadIdx.y) * COLS;
  const int ytiles = (H + TH - 1) / TH;
  const int b = blockIdx.z / ytiles;
  const int y0 = (blockIdx.z % ytiles) * TH;
  if (x0 >= W) return;
  float wt[25][2];
#pragma unroll
  for (int t = 0; t < 25; ++t) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(w + t * ch + c));
    wt[t][0] = f.x;
    wt[t][1] = f.y;
  }
  const float b0 = bias[c], b1 = bias[c + 1];
  const size_t image = (size_t)b * H * W * ch;
  const unsigned* xb = reinterpret_cast<const unsigned*>(x + image + c);
  uint8_t* ob = out + image + c;
  const int xc = blockIdx.y * blockDim.y * COLS;
  const bool interior = y0 >= 2 && y0 + TH + 2 <= H && xc >= 2 && xc + COLS * (int)blockDim.y + 2 <= W;
  if (interior)
    dw_mxfp8_body<COLS, TH, C, true>(xb, ob, scale_bits, wt, b0, b1, b, H, W, ch, group, scale_tiles, x0, y0);
  else
    dw_mxfp8_body<COLS, TH, C, false>(xb, ob, scale_bits, wt, b0, b1, b, H, W, ch, group, scale_tiles, x0, y0);
}

template <int COLS, int TH, int C>
int launch_dw_mxfp8_c(const void* x, const void* w, const float* bias, void* out, void* scale_bits, int B, int H,
                      int W, int channels, int cy, cudaStream_t stream) {
  const dim3 block(32, cy);
  const dim3 grid((C ? C : channels) / 64, (W + COLS * cy - 1) / (COLS * cy), B * ((H + TH - 1) / TH));
  dw_mxfp8_kernel<COLS, TH, C><<<grid, block, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(w), bias, static_cast<uint8_t*>(out),
      static_cast<uint8_t*>(scale_bits), H, W, channels);
  return (int)cudaGetLastError();
}

template <int COLS, int TH>
int launch_dw_mxfp8_t(const void* x, const void* w, const float* bias, void* out, void* scale_bits, int B, int H,
                      int W, int C, int cy, cudaStream_t stream) {
  switch (C) {
    case 128: return launch_dw_mxfp8_c<COLS, TH, 128>(x, w, bias, out, scale_bits, B, H, W, C, cy, stream);
    case 192: return launch_dw_mxfp8_c<COLS, TH, 192>(x, w, bias, out, scale_bits, B, H, W, C, cy, stream);
    case 512: return launch_dw_mxfp8_c<COLS, TH, 512>(x, w, bias, out, scale_bits, B, H, W, C, cy, stream);
    case 576: return launch_dw_mxfp8_c<COLS, TH, 576>(x, w, bias, out, scale_bits, B, H, W, C, cy, stream);
    case 1152: return launch_dw_mxfp8_c<COLS, TH, 1152>(x, w, bias, out, scale_bits, B, H, W, C, cy, stream);
    case 1408: return launch_dw_mxfp8_c<COLS, TH, 1408>(x, w, bias, out, scale_bits, B, H, W, C, cy, stream);
  }
  return launch_dw_mxfp8_c<COLS, TH, 0>(x, w, bias, out, scale_bits, B, H, W, C, cy, stream);
}

// -- 3. Fused Two-Stage CTA: MXFP8 ------------------------------------------------------------------------------

template <int C, int COLS, int TH, int NG, bool INTERIOR, bool RING>
__device__ __forceinline__ void dwpw_mxfp8_stage1(const unsigned* __restrict__ xb, const float (&wt)[25][2], float b0,
                                                  float b1, uint8_t* smem_a, uint8_t* smem_sa, int H, int W, int xc,
                                                  int y0) {
  constexpr int CW = C / 2;
  constexpr int PX = NG * COLS;
  constexpr int SROW = C + 16;
  constexpr int GROUPS = C / 32;
  const int tid = threadIdx.x;
  const int cp = tid % CW;
  const int g = tid / CW;
  const int c = 2 * cp;
  const int grp = c >> 5;
  const int lane16 = tid & 15;
  const int x0 = xc + g * COLS;
  const int row_words = W * CW;

  bool col_ok[COLS + 4];
#pragma unroll
  for (int j = 0; j < COLS + 4; ++j) col_ok[j] = INTERIOR || (x0 - 2 + j >= 0 && x0 - 2 + j < W);
  const unsigned* row = xb + (ptrdiff_t)(y0 - 2) * row_words + (ptrdiff_t)(x0 - 2) * CW + cp;

  float acc[5][COLS][2];
#pragma unroll
  for (int s = 0; s < 5; ++s)
#pragma unroll
    for (int j = 0; j < COLS; ++j) acc[s][j][0] = acc[s][j][1] = 0.0f;

  auto emit = [&](float (&a)[COLS][2], int oy_local) {
#pragma unroll
    for (int j = 0; j < COLS; ++j) {
      const float a0 = fmaxf(a[j][0] + b0, 0.0f);
      const float a1 = fmaxf(a[j][1] + b1, 0.0f);
      uint8_t e8m0;
      const unsigned short packed = mxfp8_quant_pair(a0, a1, e8m0);
      const int m = oy_local * PX + g * COLS + j;
      *reinterpret_cast<unsigned short*>(smem_a + m * SROW + c) = packed;
      if (lane16 == 0) smem_sa[m * GROUPS + grp] = e8m0;
    }
  };

  if constexpr (RING) {
    constexpr int FULL5 = (TH + 4) / 5;
    constexpr int REM = (TH + 4) % 5;
    for (int blk = 0; blk < FULL5; ++blk) {
      const int base = blk * 5;
      dw_ring_step<COLS, 0, INTERIOR>(row, row_words, CW, col_ok, wt, acc, base + 0, y0, H, emit);
      dw_ring_step<COLS, 1, INTERIOR>(row, row_words, CW, col_ok, wt, acc, base + 1, y0, H, emit);
      dw_ring_step<COLS, 2, INTERIOR>(row, row_words, CW, col_ok, wt, acc, base + 2, y0, H, emit);
      dw_ring_step<COLS, 3, INTERIOR>(row, row_words, CW, col_ok, wt, acc, base + 3, y0, H, emit);
      dw_ring_step<COLS, 4, INTERIOR>(row, row_words, CW, col_ok, wt, acc, base + 4, y0, H, emit);
    }
    if constexpr (REM > 0) dw_ring_step<COLS, 0, INTERIOR>(row, row_words, CW, col_ok, wt, acc, FULL5 * 5 + 0, y0, H, emit);
    if constexpr (REM > 1) dw_ring_step<COLS, 1, INTERIOR>(row, row_words, CW, col_ok, wt, acc, FULL5 * 5 + 1, y0, H, emit);
    if constexpr (REM > 2) dw_ring_step<COLS, 2, INTERIOR>(row, row_words, CW, col_ok, wt, acc, FULL5 * 5 + 2, y0, H, emit);
    if constexpr (REM > 3) dw_ring_step<COLS, 3, INTERIOR>(row, row_words, CW, col_ok, wt, acc, FULL5 * 5 + 3, y0, H, emit);
  } else {
    const int steps = INTERIOR ? (TH + 4) : min(TH + 4, H - y0 + 4);
    for (int step = 0; step < steps; ++step) {
      const int iy = y0 - 2 + step;
      const bool row_ok = INTERIOR || (iy >= 0 && iy < H);
      float2 v[COLS + 4];
#pragma unroll
      for (int j = 0; j < COLS + 4; ++j) {
        unsigned bits = 0u;
        if (INTERIOR || (row_ok && col_ok[j])) bits = __ldg(row + j * CW);
        v[j] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits));
      }
      row += row_words;
#pragma unroll
      for (int s = 0; s < 5; ++s) {
        const int ky = 4 - s;
#pragma unroll
        for (int j = 0; j < COLS; ++j) {
#pragma unroll
          for (int kx = 0; kx < 5; ++kx) {
            acc[s][j][0] = fmaf(v[j + kx].x, wt[ky * 5 + kx][0], acc[s][j][0]);
            acc[s][j][1] = fmaf(v[j + kx].y, wt[ky * 5 + kx][1], acc[s][j][1]);
          }
        }
      }
      if (step >= 4) emit(acc[0], step - 4);
#pragma unroll
      for (int s = 0; s < 4; ++s)
#pragma unroll
        for (int j = 0; j < COLS; ++j) {
          acc[s][j][0] = acc[s + 1][j][0];
          acc[s][j][1] = acc[s + 1][j][1];
        }
#pragma unroll
      for (int j = 0; j < COLS; ++j) acc[4][j][0] = acc[4][j][1] = 0.0f;
    }
  }
}

// Small-C (128, 192): B and packed E8M0 B-scales preloaded ONCE into registers per N-tile.
template <int C, int COLS, int TH, int NG, int WM, int WN, int MTW, int NTW>
__global__ void __launch_bounds__((C / 2) * NG, 2)
    dwpw_mxfp8_regb_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ dw_w,
                           const float* __restrict__ dw_b, const uint8_t* __restrict__ pw_w,
                           const uint8_t* __restrict__ pw_scale_u8, const __nv_bfloat16* __restrict__ pw_b,
                           __nv_bfloat16* __restrict__ out, int H, int W) {
  constexpr int CW = C / 2;
  constexpr int PX = NG * COLS;
  constexpr int M = PX * TH;
  constexpr int SROW = C + 16;
  constexpr int GROUPS = C / 32;
  constexpr int BM = WM * MTW * 16;
  constexpr int BN = WN * NTW * 8;
  static_assert(M % BM == 0 && C % BN == 0 && (CW * NG) == WM * WN * 32, "tile");

  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* smem_a = smem;
  uint8_t* smem_sa = smem + M * SROW;

  const int tid = threadIdx.x;
  const int cp = tid % CW;
  const int c = 2 * cp;
  const int xc = blockIdx.x * PX;
  const int ytiles = (H + TH - 1) / TH;
  const int b = blockIdx.y / ytiles;
  const int y0 = (blockIdx.y % ytiles) * TH;

  const size_t image = (size_t)b * H * W * C;
  const unsigned* xb = reinterpret_cast<const unsigned*>(x + image);
  __nv_bfloat16* ob = out + image;

  {
    float wt[25][2];
#pragma unroll
    for (int t = 0; t < 25; ++t) {
      const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(dw_w + t * C + c));
      wt[t][0] = f.x;
      wt[t][1] = f.y;
    }
    const float b0 = dw_b[c], b1 = dw_b[c + 1];
    const bool interior = y0 >= 2 && y0 + TH + 2 <= H && xc >= 2 && xc + PX + 2 <= W;
    if (interior)
      dwpw_mxfp8_stage1<C, COLS, TH, NG, true, true>(xb, wt, b0, b1, smem_a, smem_sa, H, W, xc, y0);
    else
      dwpw_mxfp8_stage1<C, COLS, TH, NG, false, true>(xb, wt, b0, b1, smem_a, smem_sa, H, W, xc, y0);
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wn = warp % WN;
  const int wm = warp / WN;
  const int gq = lane >> 2;
  const int tq = lane & 3;
  const bool interior_out = (y0 + TH <= H) && (xc + PX <= W);

  for (int n_base = 0; n_base < C; n_base += BN) {
    unsigned bw[NTW][GROUPS][2];
    uint32_t sb_packed[NTW][(GROUPS + 3) / 4][2];
    float pb[NTW][2];
#pragma unroll
    for (int ni = 0; ni < NTW; ++ni) {
      const int nb = n_base + (wn * NTW + ni) * 8 + gq;
      const int n = n_base + (wn * NTW + ni) * 8 + 2 * tq;
      const unsigned* wrow = reinterpret_cast<const unsigned*>(pw_w + (size_t)nb * C);
#pragma unroll
      for (int k = 0; k < GROUPS; ++k) {
        bw[ni][k][0] = __ldg(wrow + k * 8 + tq);
        bw[ni][k][1] = __ldg(wrow + k * 8 + 4 + tq);
      }
#pragma unroll
      for (int kp = 0; kp < (GROUPS + 3) / 4; ++kp) {
        uint32_t p0 = 0, p1 = 0;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          if (kp * 4 + s < GROUPS) {
            p0 |= (uint32_t)__ldg(pw_scale_u8 + n * GROUPS + kp * 4 + s) << (s * 8);
            p1 |= (uint32_t)__ldg(pw_scale_u8 + (n + 1) * GROUPS + kp * 4 + s) << (s * 8);
          }
        }
        sb_packed[ni][kp][0] = p0;
        sb_packed[ni][kp][1] = p1;
      }
      pb[ni][0] = __bfloat162float(__ldg(pw_b + n));
      pb[ni][1] = __bfloat162float(__ldg(pw_b + n + 1));
    }

    for (int m_base = 0; m_base < M; m_base += BM) {
      float d[MTW][NTW][4];
#pragma unroll
      for (int mi = 0; mi < MTW; ++mi)
#pragma unroll
        for (int ni = 0; ni < NTW; ++ni) {
          d[mi][ni][0] = d[mi][ni][2] = pb[ni][0];
          d[mi][ni][1] = d[mi][ni][3] = pb[ni][1];
        }

#pragma unroll
      for (int k = 0; k < GROUPS; ++k) {
        const int kp = k >> 2, ks = (k & 3) * 8;
#pragma unroll
        for (int mi = 0; mi < MTW; ++mi) {
          const int m0 = m_base + (wm * MTW + mi) * 16;
          unsigned a[4];
          ldmatrix_a4_strided(a, smem_a, SROW, m0, k);
          const float sa0 = e8m0_to_float(smem_sa[(m0 + gq) * GROUPS + k]);
          const float sa1 = e8m0_to_float(smem_sa[(m0 + gq + 8) * GROUPS + k]);
#pragma unroll
          for (int ni = 0; ni < NTW; ++ni) {
            const float sb0 = e8m0_to_float((sb_packed[ni][kp][0] >> ks) & 0xffu);
            const float sb1 = e8m0_to_float((sb_packed[ni][kp][1] >> ks) & 0xffu);
            float blk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_e4m3(blk, a, bw[ni][k][0], bw[ni][k][1]);
            d[mi][ni][0] = fmaf(blk[0] * sa0, sb0, d[mi][ni][0]);
            d[mi][ni][1] = fmaf(blk[1] * sa0, sb1, d[mi][ni][1]);
            d[mi][ni][2] = fmaf(blk[2] * sa1, sb0, d[mi][ni][2]);
            d[mi][ni][3] = fmaf(blk[3] * sa1, sb1, d[mi][ni][3]);
          }
        }
      }

#pragma unroll
      for (int mi = 0; mi < MTW; ++mi) {
        const int m0 = m_base + (wm * MTW + mi) * 16 + gq;
        const int m1 = m0 + 8;
        const int oy0 = y0 + m0 / PX, ox0 = xc + m0 % PX;
        const int oy1 = y0 + m1 / PX, ox1 = xc + m1 % PX;
        const bool ok0 = interior_out || (oy0 < H && ox0 < W);
        const bool ok1 = interior_out || (oy1 < H && ox1 < W);
#pragma unroll
        for (int ni = 0; ni < NTW; ++ni) {
          const int n = n_base + (wn * NTW + ni) * 8 + 2 * tq;
          if (ok0) *reinterpret_cast<unsigned*>(ob + ((size_t)oy0 * W + ox0) * C + n) = pack_bf16(d[mi][ni][0], d[mi][ni][1]);
          if (ok1) *reinterpret_cast<unsigned*>(ob + ((size_t)oy1 * W + ox1) * C + n) = pack_bf16(d[mi][ni][2], d[mi][ni][3]);
        }
      }
    }
  }
}

// Large-C (512): M=128 (TH=32, PX=4), BM=128, BN=64, 3-stage cp.async B + packed E8M0 B-scales (0 gmem loads in k-loop!)
template <int C, int COLS, int TH, int NG>
__global__ void __launch_bounds__(256, 2)
    dwpw_mxfp8_cpasync_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ dw_w,
                              const float* __restrict__ dw_b, const uint8_t* __restrict__ pw_w,
                              const uint8_t* __restrict__ pw_scale_u8, const __nv_bfloat16* __restrict__ pw_b,
                              __nv_bfloat16* __restrict__ out, int H, int W) {
  constexpr int CW = C / 2;
  constexpr int PX = NG * COLS;
  constexpr int M = PX * TH;
  constexpr int SROW = C + 16;
  constexpr int GROUPS = C / 32;
  constexpr int BN = 64;
  constexpr int BSROW = 80;
  constexpr int STAGES = 3;
  constexpr int WN = 4, MTW = 4, NTW = 2;
  static_assert(CW * NG == 256 && M == 128 && C % 64 == 0 && GROUPS % 4 == 0, "tile");

  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* smem_a = smem;
  uint8_t* smem_sa = smem + M * SROW;
  uint8_t* smem_b = smem_sa + M * GROUPS;

  const int tid = threadIdx.x;
  const int cp = tid % CW;
  const int c = 2 * cp;
  const int xc = blockIdx.x * PX;
  const int ytiles = (H + TH - 1) / TH;
  const int b = blockIdx.y / ytiles;
  const int y0 = (blockIdx.y % ytiles) * TH;

  const size_t image = (size_t)b * H * W * C;
  const unsigned* xb = reinterpret_cast<const unsigned*>(x + image);
  __nv_bfloat16* ob = out + image;

  {
    float wt[25][2];
#pragma unroll
    for (int t = 0; t < 25; ++t) {
      const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(dw_w + t * C + c));
      wt[t][0] = f.x;
      wt[t][1] = f.y;
    }
    const float b0 = dw_b[c], b1 = dw_b[c + 1];
    const bool interior = y0 >= 2 && y0 + TH + 2 <= H && xc >= 2 && xc + PX + 2 <= W;
    if (interior)
      dwpw_mxfp8_stage1<C, COLS, TH, NG, true, false>(xb, wt, b0, b1, smem_a, smem_sa, H, W, xc, y0);
    else
      dwpw_mxfp8_stage1<C, COLS, TH, NG, false, false>(xb, wt, b0, b1, smem_a, smem_sa, H, W, xc, y0);
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wn = warp % WN;
  const int wm = warp / WN;
  const int gq = lane >> 2;
  const int tq = lane & 3;
  const int b_row = tid >> 2;
  const int b_col = (tid & 3) * 16;
  const bool interior_out = (y0 + TH <= H) && (xc + PX <= W);
  constexpr int K2_ITERS = GROUPS / 2;

  for (int n_base = 0; n_base < C; n_base += BN) {
    float pb[NTW][2];
    uint32_t sb_packed[NTW][GROUPS / 4][2];
#pragma unroll
    for (int ni = 0; ni < NTW; ++ni) {
      const int n = n_base + (wn * NTW + ni) * 8 + 2 * tq;
      pb[ni][0] = __bfloat162float(__ldg(pw_b + n));
      pb[ni][1] = __bfloat162float(__ldg(pw_b + n + 1));
      const uint32_t* s0 = reinterpret_cast<const uint32_t*>(pw_scale_u8 + n * GROUPS);
      const uint32_t* s1 = reinterpret_cast<const uint32_t*>(pw_scale_u8 + (n + 1) * GROUPS);
#pragma unroll
      for (int kp = 0; kp < GROUPS / 4; ++kp) {
        sb_packed[ni][kp][0] = __ldg(s0 + kp);
        sb_packed[ni][kp][1] = __ldg(s1 + kp);
      }
    }

    float d[MTW][NTW][4];
#pragma unroll
    for (int mi = 0; mi < MTW; ++mi)
#pragma unroll
      for (int ni = 0; ni < NTW; ++ni) {
        d[mi][ni][0] = d[mi][ni][2] = pb[ni][0];
        d[mi][ni][1] = d[mi][ni][3] = pb[ni][1];
      }

    cp_async_16(smem_b + 0 * BN * BSROW + b_row * BSROW + b_col, pw_w + (size_t)(n_base + b_row) * C + 0 * 64 + b_col);
    cp_async_commit();
    cp_async_16(smem_b + 1 * BN * BSROW + b_row * BSROW + b_col, pw_w + (size_t)(n_base + b_row) * C + 1 * 64 + b_col);
    cp_async_commit();

    for (int k2 = 0; k2 < K2_ITERS; ++k2) {
      if (k2 + 1 < K2_ITERS) {
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();
      if (k2 + 2 < K2_ITERS) {
        const int pf_stage = (k2 + 2) % STAGES;
        cp_async_16(smem_b + pf_stage * BN * BSROW + b_row * BSROW + b_col,
                    pw_w + (size_t)(n_base + b_row) * C + (k2 + 2) * 64 + b_col);
        cp_async_commit();
      }

      const uint8_t* sb_tile = smem_b + (k2 % STAGES) * BN * BSROW;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int k = k2 * 2 + kk;
        const int kp = k >> 2, ks = (k & 3) * 8;
        unsigned b0[NTW], b1[NTW];
        float sb0[NTW], sb1[NTW];
#pragma unroll
        for (int ni = 0; ni < NTW; ++ni) {
          const int nb_local = (wn * NTW + ni) * 8 + gq;
          const unsigned* brow = reinterpret_cast<const unsigned*>(sb_tile + nb_local * BSROW + kk * 32);
          b0[ni] = brow[tq];
          b1[ni] = brow[4 + tq];
          sb0[ni] = e8m0_to_float((sb_packed[ni][kp][0] >> ks) & 0xffu);
          sb1[ni] = e8m0_to_float((sb_packed[ni][kp][1] >> ks) & 0xffu);
        }
#pragma unroll
        for (int mi = 0; mi < MTW; ++mi) {
          const int m0 = (wm * MTW + mi) * 16;
          unsigned a[4];
          ldmatrix_a4_strided(a, smem_a, SROW, m0, k);
          const float sa0 = e8m0_to_float(smem_sa[(m0 + gq) * GROUPS + k]);
          const float sa1 = e8m0_to_float(smem_sa[(m0 + gq + 8) * GROUPS + k]);
#pragma unroll
          for (int ni = 0; ni < NTW; ++ni) {
            float blk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_e4m3(blk, a, b0[ni], b1[ni]);
            d[mi][ni][0] = fmaf(blk[0] * sa0, sb0[ni], d[mi][ni][0]);
            d[mi][ni][1] = fmaf(blk[1] * sa0, sb1[ni], d[mi][ni][1]);
            d[mi][ni][2] = fmaf(blk[2] * sa1, sb0[ni], d[mi][ni][2]);
            d[mi][ni][3] = fmaf(blk[3] * sa1, sb1[ni], d[mi][ni][3]);
          }
        }
      }
    }

#pragma unroll
    for (int mi = 0; mi < MTW; ++mi) {
      const int m0 = (wm * MTW + mi) * 16 + gq;
      const int m1 = m0 + 8;
      const int oy0 = y0 + m0 / PX, ox0 = xc + m0 % PX;
      const int oy1 = y0 + m1 / PX, ox1 = xc + m1 % PX;
      const bool ok0 = interior_out || (oy0 < H && ox0 < W);
      const bool ok1 = interior_out || (oy1 < H && ox1 < W);
#pragma unroll
      for (int ni = 0; ni < NTW; ++ni) {
        const int n = n_base + (wn * NTW + ni) * 8 + 2 * tq;
        if (ok0) *reinterpret_cast<unsigned*>(ob + ((size_t)oy0 * W + ox0) * C + n) = pack_bf16(d[mi][ni][0], d[mi][ni][1]);
        if (ok1) *reinterpret_cast<unsigned*>(ob + ((size_t)oy1 * W + ox1) * C + n) = pack_bf16(d[mi][ni][2], d[mi][ni][3]);
      }
    }
    __syncthreads();
  }
}

// -- 4. Fused Two-Stage CTA: INT8 (C=128, 192 with 5-step ring buffer + preloaded B, bit-identical) -------------

template <int C, int COLS, int TH, int NG, bool INTERIOR>
__device__ __forceinline__ void dwpw_int8_stage1_ring(const unsigned* __restrict__ xb, const float (&wt)[25][2],
                                                      float b0, float b1, float inv, int8_t* smem_a, int H, int W,
                                                      int xc, int y0) {
  constexpr int CW = C / 2;
  constexpr int PX = NG * COLS;
  constexpr int SROW = C + 16;
  const int tid = threadIdx.x;
  const int cp = tid % CW;
  const int g = tid / CW;
  const int c = 2 * cp;
  const int x0 = xc + g * COLS;
  const int row_words = W * CW;

  bool col_ok[COLS + 4];
#pragma unroll
  for (int j = 0; j < COLS + 4; ++j) col_ok[j] = INTERIOR || (x0 - 2 + j >= 0 && x0 - 2 + j < W);
  const unsigned* row = xb + (ptrdiff_t)(y0 - 2) * row_words + (ptrdiff_t)(x0 - 2) * CW + cp;

  float acc[5][COLS][2];
#pragma unroll
  for (int s = 0; s < 5; ++s)
#pragma unroll
    for (int j = 0; j < COLS; ++j) acc[s][j][0] = acc[s][j][1] = 0.0f;

  auto emit = [&](float (&a)[COLS][2], int oy_local) {
#pragma unroll
    for (int j = 0; j < COLS; ++j) {
      const float f0 = __bfloat162float(__float2bfloat16_rn(fmaxf(a[j][0] + b0, 0.0f)));
      const float f1 = __bfloat162float(__float2bfloat16_rn(fmaxf(a[j][1] + b1, 0.0f)));
      int q0, q1;
      asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(q0) : "f"(f0 * inv));
      asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(q1) : "f"(f1 * inv));
      const int m = oy_local * PX + g * COLS + j;
      *reinterpret_cast<unsigned short*>(smem_a + m * SROW + c) =
          (unsigned short)((q0 & 0xff) | ((q1 & 0xff) << 8));
    }
  };

  constexpr int FULL5 = (TH + 4) / 5;
  constexpr int REM = (TH + 4) % 5;
  for (int blk = 0; blk < FULL5; ++blk) {
    const int base = blk * 5;
    dw_ring_step<COLS, 0, INTERIOR>(row, row_words, CW, col_ok, wt, acc, base + 0, y0, H, emit);
    dw_ring_step<COLS, 1, INTERIOR>(row, row_words, CW, col_ok, wt, acc, base + 1, y0, H, emit);
    dw_ring_step<COLS, 2, INTERIOR>(row, row_words, CW, col_ok, wt, acc, base + 2, y0, H, emit);
    dw_ring_step<COLS, 3, INTERIOR>(row, row_words, CW, col_ok, wt, acc, base + 3, y0, H, emit);
    dw_ring_step<COLS, 4, INTERIOR>(row, row_words, CW, col_ok, wt, acc, base + 4, y0, H, emit);
  }
  if constexpr (REM > 0) dw_ring_step<COLS, 0, INTERIOR>(row, row_words, CW, col_ok, wt, acc, FULL5 * 5 + 0, y0, H, emit);
  if constexpr (REM > 1) dw_ring_step<COLS, 1, INTERIOR>(row, row_words, CW, col_ok, wt, acc, FULL5 * 5 + 1, y0, H, emit);
  if constexpr (REM > 2) dw_ring_step<COLS, 2, INTERIOR>(row, row_words, CW, col_ok, wt, acc, FULL5 * 5 + 2, y0, H, emit);
  if constexpr (REM > 3) dw_ring_step<COLS, 3, INTERIOR>(row, row_words, CW, col_ok, wt, acc, FULL5 * 5 + 3, y0, H, emit);
}

template <int C, int COLS, int TH, int NG, int WM, int WN, int MTW, int NTW>
__global__ void __launch_bounds__((C / 2) * NG, 2)
    dwpw_int8_regb_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ dw_w,
                          const float* __restrict__ dw_b, const uint8_t* __restrict__ pw_w,
                          const float* __restrict__ pw_wscale, const __nv_bfloat16* __restrict__ pw_b,
                          const float* __restrict__ in_scale, __nv_bfloat16* __restrict__ out, int H, int W) {
  constexpr int CW = C / 2;
  constexpr int PX = NG * COLS;
  constexpr int M = PX * TH;
  constexpr int SROW = C + 16;
  constexpr int KT = C / 32;
  constexpr int BM = WM * MTW * 16;
  constexpr int BN = WN * NTW * 8;
  static_assert(M % BM == 0 && C % BN == 0 && (CW * NG) == WM * WN * 32, "tile");

  extern __shared__ __align__(16) uint8_t smem[];
  int8_t* smem_a = reinterpret_cast<int8_t*>(smem);

  const int tid = threadIdx.x;
  const int cp = tid % CW;
  const int c = 2 * cp;
  const int xc = blockIdx.x * PX;
  const int ytiles = (H + TH - 1) / TH;
  const int b = blockIdx.y / ytiles;
  const int y0 = (blockIdx.y % ytiles) * TH;

  const float a_scale = in_scale[0];
  float inv = 0.0f;
  asm("div.full.f32 %0, %1, %2;" : "=f"(inv) : "f"(1.0f), "f"(a_scale));

  const size_t image = (size_t)b * H * W * C;
  const unsigned* xb = reinterpret_cast<const unsigned*>(x + image);
  __nv_bfloat16* ob = out + image;

  {
    float wt[25][2];
#pragma unroll
    for (int t = 0; t < 25; ++t) {
      const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(dw_w + t * C + c));
      wt[t][0] = f.x;
      wt[t][1] = f.y;
    }
    const float b0 = dw_b[c], b1 = dw_b[c + 1];
    const bool interior = y0 >= 2 && y0 + TH + 2 <= H && xc >= 2 && xc + PX + 2 <= W;
    if (interior)
      dwpw_int8_stage1_ring<C, COLS, TH, NG, true>(xb, wt, b0, b1, inv, smem_a, H, W, xc, y0);
    else
      dwpw_int8_stage1_ring<C, COLS, TH, NG, false>(xb, wt, b0, b1, inv, smem_a, H, W, xc, y0);
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wn = warp % WN;
  const int wm = warp / WN;
  const int gq = lane >> 2;
  const int tq = lane & 3;
  const bool interior_out = (y0 + TH <= H) && (xc + PX <= W);

  for (int n_base = 0; n_base < C; n_base += BN) {
    unsigned bw[NTW][KT][2];
    float pb[NTW][2];
    float pr[NTW][2];
#pragma unroll
    for (int ni = 0; ni < NTW; ++ni) {
      const int nb = n_base + (wn * NTW + ni) * 8 + gq;
      const int n = n_base + (wn * NTW + ni) * 8 + 2 * tq;
      const unsigned* wrow = reinterpret_cast<const unsigned*>(pw_w + (size_t)nb * C);
#pragma unroll
      for (int k = 0; k < KT; ++k) {
        bw[ni][k][0] = __ldg(wrow + k * 8 + tq);
        bw[ni][k][1] = __ldg(wrow + k * 8 + 4 + tq);
      }
      pb[ni][0] = __bfloat162float(__ldg(pw_b + n));
      pb[ni][1] = __bfloat162float(__ldg(pw_b + n + 1));
      pr[ni][0] = __fmul_rn(a_scale, __ldg(pw_wscale + n));
      pr[ni][1] = __fmul_rn(a_scale, __ldg(pw_wscale + n + 1));
    }

    for (int m_base = 0; m_base < M; m_base += BM) {
      unsigned d[MTW][NTW][4];
#pragma unroll
      for (int mi = 0; mi < MTW; ++mi)
#pragma unroll
        for (int ni = 0; ni < NTW; ++ni) d[mi][ni][0] = d[mi][ni][1] = d[mi][ni][2] = d[mi][ni][3] = 0u;

#pragma unroll
      for (int k = 0; k < KT; ++k) {
#pragma unroll
        for (int mi = 0; mi < MTW; ++mi) {
          const int m0 = m_base + (wm * MTW + mi) * 16;
          unsigned a[4];
          ldmatrix_a4_strided(a, smem_a, SROW, m0, k);
#pragma unroll
          for (int ni = 0; ni < NTW; ++ni) mma_s8(d[mi][ni], a, bw[ni][k][0], bw[ni][k][1]);
        }
      }

#pragma unroll
      for (int mi = 0; mi < MTW; ++mi) {
        const int m0 = m_base + (wm * MTW + mi) * 16 + gq;
        const int m1 = m0 + 8;
        const int oy0 = y0 + m0 / PX, ox0 = xc + m0 % PX;
        const int oy1 = y0 + m1 / PX, ox1 = xc + m1 % PX;
        const bool ok0 = interior_out || (oy0 < H && ox0 < W);
        const bool ok1 = interior_out || (oy1 < H && ox1 < W);
#pragma unroll
        for (int ni = 0; ni < NTW; ++ni) {
          const int n = n_base + (wn * NTW + ni) * 8 + 2 * tq;
          const float e00 = fmaf((float)(int)d[mi][ni][0], pr[ni][0], pb[ni][0]);
          const float e01 = fmaf((float)(int)d[mi][ni][1], pr[ni][1], pb[ni][1]);
          const float e10 = fmaf((float)(int)d[mi][ni][2], pr[ni][0], pb[ni][0]);
          const float e11 = fmaf((float)(int)d[mi][ni][3], pr[ni][1], pb[ni][1]);
          if (ok0) *reinterpret_cast<unsigned*>(ob + ((size_t)oy0 * W + ox0) * C + n) = pack_bf16(e00, e01);
          if (ok1) *reinterpret_cast<unsigned*>(ob + ((size_t)oy1 * W + ox1) * C + n) = pack_bf16(e10, e11);
        }
      }
    }
  }
}

template <int C, int COLS, int TH, int NG, int WM, int WN, int MTW, int NTW>
int launch_dwpw_mxfp8_regb(const void* x, const void* dw_w, const void* dw_b, const void* pw_w, const void* pw_scale_u8,
                           const void* pw_b, void* out, int B, int H, int W, cudaStream_t stream) {
  constexpr int PX = NG * COLS;
  constexpr int M = PX * TH;
  constexpr int smem = M * (C + 16) + M * (C / 32);
  const int ytiles = (H + TH - 1) / TH;
  if ((long long)B * ytiles > 65535) return 98;
  auto kernel = dwpw_mxfp8_regb_kernel<C, COLS, TH, NG, WM, WN, MTW, NTW>;
  if (smem > 48 * 1024) {
    cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (err != cudaSuccess) return static_cast<int>(err);
  }
  kernel<<<dim3((W + PX - 1) / PX, B * ytiles), (C / 2) * NG, smem, stream>>>(
      static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(dw_w), static_cast<const float*>(dw_b),
      static_cast<const uint8_t*>(pw_w), static_cast<const uint8_t*>(pw_scale_u8),
      static_cast<const __nv_bfloat16*>(pw_b), static_cast<__nv_bfloat16*>(out), H, W);
  return static_cast<int>(cudaGetLastError());
}

template <int C, int COLS, int TH, int NG>
int launch_dwpw_mxfp8_cpasync(const void* x, const void* dw_w, const void* dw_b, const void* pw_w,
                              const void* pw_scale_u8, const void* pw_b, void* out, int B, int H, int W,
                              cudaStream_t stream) {
  constexpr int PX = NG * COLS;
  constexpr int M = PX * TH;
  constexpr int smem = M * (C + 16) + M * (C / 32) + 3 * 64 * 80;
  const int ytiles = (H + TH - 1) / TH;
  if ((long long)B * ytiles > 65535) return 98;
  auto kernel = dwpw_mxfp8_cpasync_kernel<C, COLS, TH, NG>;
  if (smem > 48 * 1024) {
    cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (err != cudaSuccess) return static_cast<int>(err);
  }
  kernel<<<dim3((W + PX - 1) / PX, B * ytiles), 256, smem, stream>>>(
      static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(dw_w), static_cast<const float*>(dw_b),
      static_cast<const uint8_t*>(pw_w), static_cast<const uint8_t*>(pw_scale_u8),
      static_cast<const __nv_bfloat16*>(pw_b), static_cast<__nv_bfloat16*>(out), H, W);
  return static_cast<int>(cudaGetLastError());
}

template <int C, int COLS, int TH, int NG, int WM, int WN, int MTW, int NTW>
int launch_dwpw_int8_regb(const void* x, const void* dw_w, const void* dw_b, const void* pw_w, const void* pw_wscale,
                          const void* pw_b, const void* in_scale, void* out, int B, int H, int W, cudaStream_t stream) {
  constexpr int PX = NG * COLS;
  constexpr int M = PX * TH;
  constexpr int smem = M * (C + 16);
  const int ytiles = (H + TH - 1) / TH;
  if ((long long)B * ytiles > 65535) return 98;
  auto kernel = dwpw_int8_regb_kernel<C, COLS, TH, NG, WM, WN, MTW, NTW>;
  if (smem > 48 * 1024) {
    cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (err != cudaSuccess) return static_cast<int>(err);
  }
  kernel<<<dim3((W + PX - 1) / PX, B * ytiles), (C / 2) * NG, smem, stream>>>(
      static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(dw_w), static_cast<const float*>(dw_b),
      static_cast<const uint8_t*>(pw_w), static_cast<const float*>(pw_wscale), static_cast<const __nv_bfloat16*>(pw_b),
      static_cast<const float*>(in_scale), static_cast<__nv_bfloat16*>(out), H, W);
  return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" int launch_dw5x5_relu_bf16(const void* x, const void* w, const float* bias, void* out, int B, int H, int W,
                                      int C, int cols, int th, int cy, void* stream) {
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (cols == 4 && th == 8) return launch_dw_bf16_t<4, 8>(x, w, bias, out, B, H, W, C, cy, s);
  return 99;
}

extern "C" int launch_dw5x5_relu_mxfp8(const void* x, const void* w, const float* bias, void* out, void* scale_bits,
                                       int B, int H, int W, int C, int cols, int th, int cy, void* stream) {
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (cols == 4 && th == 8) return launch_dw_mxfp8_t<4, 8>(x, w, bias, out, scale_bits, B, H, W, C, cy, s);
  return 99;
}

extern "C" int launch_dwpw_mxfp8_sm90(const void* x, const void* dw_w, const void* dw_b, const void* pw_w,
                                      const void* pw_scale_u8, const void* pw_b, void* out, int B, int H, int W, int C,
                                      int variant, void* stream) {
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (C == 128 && variant == 0)
    return launch_dwpw_mxfp8_regb<128, 4, 16, 4, 1, 8, 2, 2>(x, dw_w, dw_b, pw_w, pw_scale_u8, pw_b, out, B, H, W, s);
  if (C == 192 && variant == 0)
    return launch_dwpw_mxfp8_regb<192, 4, 32, 2, 1, 6, 2, 2>(x, dw_w, dw_b, pw_w, pw_scale_u8, pw_b, out, B, H, W, s);
  if (C == 512 && variant == 0)
    return launch_dwpw_mxfp8_cpasync<512, 4, 32, 1>(x, dw_w, dw_b, pw_w, pw_scale_u8, pw_b, out, B, H, W, s);
  return 99;
}

extern "C" int launch_dwpw_int8_sm90(const void* x, const void* dw_w, const void* dw_b, const void* pw_w,
                                     const void* pw_wscale, const void* pw_b, const void* in_scale, void* out, int B,
                                     int H, int W, int C, int variant, void* stream) {
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (C == 128 && variant == 0)
    return launch_dwpw_int8_regb<128, 4, 16, 4, 1, 8, 2, 2>(x, dw_w, dw_b, pw_w, pw_wscale, pw_b, in_scale, out, B, H, W, s);
  if (C == 192 && variant == 0)
    return launch_dwpw_int8_regb<192, 4, 32, 2, 1, 6, 2, 2>(x, dw_w, dw_b, pw_w, pw_wscale, pw_b, in_scale, out, B, H, W, s);
  return 99;
}
