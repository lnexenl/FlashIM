// Hopper sm_90a WGMMA SDPA kernel (non-causal, no mask, head_dim=64, BF16/FP16).
//
// Architecture (measured on NVIDIA H800 sm_90a, 132 SMs, 227 KB smem/SM):
//   - Two clean, non-serialized WGMMA tile variants compiled with -gencode=arch=compute_90a,code=sm_90a:
//       * BM=64,  BN=128, STAGES=2, 1 warpgroup (128T), 72 KB smem, 3 CTAs/SM (150 regs, 0 spills)
//       * BM=128, BN=128, STAGES=2, 2 warpgroups (256T), 80 KB smem, 2 CTAs/SM (4 WGs/SM, 2x shared K/V reuse)
//   - 128B swizzle layout for Q, K (K-major) and V (MN-major): exact 128B row width for D=64, zero bank conflicts.
//   - Single-sync hot loop: cp.async K[t+1]+V[t+1] prefetches are issued during gemm_qk(Q, K[t]), with one
//     cp_async_wait<0> and one __syncthreads() per KV tile; clean wgmma_wait<0> avoids ptxas C7514 serialization.
//   - High-ILP 8-wide ex2.approx.f32 online softmax packing P[32] in-place into S[64] (zero extra regs, zero shmem
//     for softmax reductions via 2-step warp shuffles).
//   - Supports arbitrary 16B-aligned (stride_b, stride_h, stride_s) with stride_d == 1 (zero-copy QKV views),
//     cross-attention (Sq != Sk), arbitrary odd lengths, custom scale, BF16 & FP16.
//
// Launched through ctypes (no torch headers); see backends/cuda/attention_sdpa.py.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace {

constexpr int BN = 128;
constexpr int HD = 64;
constexpr int STAGES = 2;
constexpr float LOG2E = 1.44269504088896340736f;

__device__ __forceinline__ uint32_t smem_u32addr(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

// Hopper WGMMA shared memory matrix descriptor (128B swizzle, mode=1).
__device__ __forceinline__ uint64_t make_smem_desc_swiz128(uint32_t smem_addr) {
  uint64_t desc = 0;
  desc |= static_cast<uint64_t>((smem_addr >> 4) & 0x3FFF);
  desc |= static_cast<uint64_t>(1) << 16;   // LBO >> 4 (ignored for 128B swizzle)
  desc |= static_cast<uint64_t>(64) << 32;  // SBO >> 4 = 1024 >> 4 = 64
  desc |= static_cast<uint64_t>(1) << 62;   // swizzle mode 1 = 128B
  return desc;
}

__device__ __forceinline__ void cp_async16(uint32_t smem_addr, const void* gmem_ptr) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async16_pred(uint32_t smem_addr, const void* gmem_ptr, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr), "l"(gmem_ptr),
               "r"(valid ? 16 : 0));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }

template <int N>
__device__ __forceinline__ void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}

template <typename T>
struct TypeTraits;

template <>
struct TypeTraits<__nv_bfloat16> {
  __device__ __forceinline__ static uint32_t pack2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&v);
  }

  template <int ScaleD>
  __device__ __forceinline__ static void wgmma_ss_m64n128k16(float d[64], uint64_t desc_a, uint64_t desc_b) {
    if constexpr (ScaleD == 0) {
      asm volatile(
          "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
          "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
          " %8,  %9,  %10, %11, %12, %13, %14, %15, "
          " %16, %17, %18, %19, %20, %21, %22, %23, "
          " %24, %25, %26, %27, %28, %29, %30, %31, "
          " %32, %33, %34, %35, %36, %37, %38, %39, "
          " %40, %41, %42, %43, %44, %45, %46, %47, "
          " %48, %49, %50, %51, %52, %53, %54, %55, "
          " %56, %57, %58, %59, %60, %61, %62, %63}, "
          "%64, %65, 0, 1, 1, 0, 0;\n"
          : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
            "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
            "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
            "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]),
            "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]),
            "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]),
            "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]),
            "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
          : "l"(desc_a), "l"(desc_b));
    } else {
      asm volatile(
          "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
          "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
          " %8,  %9,  %10, %11, %12, %13, %14, %15, "
          " %16, %17, %18, %19, %20, %21, %22, %23, "
          " %24, %25, %26, %27, %28, %29, %30, %31, "
          " %32, %33, %34, %35, %36, %37, %38, %39, "
          " %40, %41, %42, %43, %44, %45, %46, %47, "
          " %48, %49, %50, %51, %52, %53, %54, %55, "
          " %56, %57, %58, %59, %60, %61, %62, %63}, "
          "%64, %65, 1, 1, 1, 0, 0;\n"
          : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
            "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
            "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
            "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
            "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
            "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
            "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
            "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
          : "l"(desc_a), "l"(desc_b));
    }
  }

  template <int ScaleD>
  __device__ __forceinline__ static void wgmma_rs_m64n64k16_tn(float d[32], uint32_t a0, uint32_t a1, uint32_t a2,
                                                               uint32_t a3, uint64_t desc_b) {
    if constexpr (ScaleD == 0) {
      asm volatile(
          "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
          "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
          " %8,  %9,  %10, %11, %12, %13, %14, %15, "
          " %16, %17, %18, %19, %20, %21, %22, %23, "
          " %24, %25, %26, %27, %28, %29, %30, %31}, "
          "{%32, %33, %34, %35}, %36, 0, 1, 1, 1;\n"
          : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
            "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
            "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
            "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b));
    } else {
      asm volatile(
          "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
          "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
          " %8,  %9,  %10, %11, %12, %13, %14, %15, "
          " %16, %17, %18, %19, %20, %21, %22, %23, "
          " %24, %25, %26, %27, %28, %29, %30, %31}, "
          "{%32, %33, %34, %35}, %36, 1, 1, 1, 1;\n"
          : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
            "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
            "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
            "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b));
    }
  }
};

template <>
struct TypeTraits<__half> {
  __device__ __forceinline__ static uint32_t pack2(float a, float b) {
    __half2 v = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&v);
  }

  template <int ScaleD>
  __device__ __forceinline__ static void wgmma_ss_m64n128k16(float d[64], uint64_t desc_a, uint64_t desc_b) {
    if constexpr (ScaleD == 0) {
      asm volatile(
          "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
          "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
          " %8,  %9,  %10, %11, %12, %13, %14, %15, "
          " %16, %17, %18, %19, %20, %21, %22, %23, "
          " %24, %25, %26, %27, %28, %29, %30, %31, "
          " %32, %33, %34, %35, %36, %37, %38, %39, "
          " %40, %41, %42, %43, %44, %45, %46, %47, "
          " %48, %49, %50, %51, %52, %53, %54, %55, "
          " %56, %57, %58, %59, %60, %61, %62, %63}, "
          "%64, %65, 0, 1, 1, 0, 0;\n"
          : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
            "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
            "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
            "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]),
            "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]),
            "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]),
            "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]),
            "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
          : "l"(desc_a), "l"(desc_b));
    } else {
      asm volatile(
          "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
          "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
          " %8,  %9,  %10, %11, %12, %13, %14, %15, "
          " %16, %17, %18, %19, %20, %21, %22, %23, "
          " %24, %25, %26, %27, %28, %29, %30, %31, "
          " %32, %33, %34, %35, %36, %37, %38, %39, "
          " %40, %41, %42, %43, %44, %45, %46, %47, "
          " %48, %49, %50, %51, %52, %53, %54, %55, "
          " %56, %57, %58, %59, %60, %61, %62, %63}, "
          "%64, %65, 1, 1, 1, 0, 0;\n"
          : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
            "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
            "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
            "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
            "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
            "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
            "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
            "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
          : "l"(desc_a), "l"(desc_b));
    }
  }

  template <int ScaleD>
  __device__ __forceinline__ static void wgmma_rs_m64n64k16_tn(float d[32], uint32_t a0, uint32_t a1, uint32_t a2,
                                                               uint32_t a3, uint64_t desc_b) {
    if constexpr (ScaleD == 0) {
      asm volatile(
          "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
          "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
          " %8,  %9,  %10, %11, %12, %13, %14, %15, "
          " %16, %17, %18, %19, %20, %21, %22, %23, "
          " %24, %25, %26, %27, %28, %29, %30, %31}, "
          "{%32, %33, %34, %35}, %36, 0, 1, 1, 1;\n"
          : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
            "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
            "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
            "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b));
    } else {
      asm volatile(
          "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
          "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
          " %8,  %9,  %10, %11, %12, %13, %14, %15, "
          " %16, %17, %18, %19, %20, %21, %22, %23, "
          " %24, %25, %26, %27, %28, %29, %30, %31}, "
          "{%32, %33, %34, %35}, %36, 1, 1, 1, 1;\n"
          : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
            "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
            "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
            "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b));
    }
  }
};

__device__ __forceinline__ float exp2_approx(float x) {
  float y;
  asm volatile("ex2.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

template <typename T, int ROWS, int NUM_THREADS, bool CHECK_BOUNDS>
__device__ __forceinline__ void load_tile_128B(uint32_t smem_base, const T* __restrict__ g_ptr, int row_start,
                                               int max_rows, long long stride_s, int tid) {
  constexpr int ROWS_PER_STEP = NUM_THREADS / 8;
  constexpr int ITERS = ROWS / ROWS_PER_STEP;
  const int row_base = tid >> 3;
  const int col_16B = tid & 7;
  const int col_elem = col_16B * 8;
#pragma unroll
  for (int i = 0; i < ITERS; ++i) {
    const int row = i * ROWS_PER_STEP + row_base;
    const int swiz_col = col_16B ^ (row & 7);
    const uint32_t dst = smem_base + row * 128 + swiz_col * 16;
    const int g_row = row_start + row;
    if constexpr (CHECK_BOUNDS) {
      cp_async16_pred(dst, g_ptr + g_row * stride_s + col_elem, g_row < max_rows);
    } else {
      cp_async16(dst, g_ptr + g_row * stride_s + col_elem);
    }
  }
}

template <typename T>
__device__ __forceinline__ void gemm_qk(float s[64], uint64_t desc_q, uint64_t desc_k) {
  wgmma_fence();
  TypeTraits<T>::template wgmma_ss_m64n128k16<0>(s, desc_q, desc_k);
  TypeTraits<T>::template wgmma_ss_m64n128k16<1>(s, desc_q + 2, desc_k + 2);
  TypeTraits<T>::template wgmma_ss_m64n128k16<1>(s, desc_q + 4, desc_k + 4);
  TypeTraits<T>::template wgmma_ss_m64n128k16<1>(s, desc_q + 6, desc_k + 6);
  wgmma_commit();
}

template <typename T, int FIRST_SCALE_D>
__device__ __forceinline__ void gemm_pv(float o[32], const uint32_t p[32], uint64_t desc_v) {
  wgmma_fence();
  TypeTraits<T>::template wgmma_rs_m64n64k16_tn<FIRST_SCALE_D>(o, p[0], p[1], p[2], p[3], desc_v);
#pragma unroll
  for (int k = 1; k < 8; ++k) {
    TypeTraits<T>::template wgmma_rs_m64n64k16_tn<1>(o, p[4 * k + 0], p[4 * k + 1], p[4 * k + 2], p[4 * k + 3],
                                                     desc_v + k * 128);
  }
  wgmma_commit();
}

// Branchless high-ILP 8-wide exp2 in-place softmax packing P[32] into S[0..31].
template <typename T, bool MASK_TAIL, bool FIRST_TILE>
__device__ __forceinline__ void online_softmax_inplace(float s[64], float o[32], float& m0, float& m1, float& l0,
                                                       float& l1, float scale_log2, int valid_cols,
                                                       int lane_in_group) {
  if constexpr (MASK_TAIL) {
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      const int col0 = c * 8 + lane_in_group * 2;
      if (col0 >= valid_cols) {
        s[4 * c + 0] = -INFINITY;
        s[4 * c + 2] = -INFINITY;
      }
      if (col0 + 1 >= valid_cols) {
        s[4 * c + 1] = -INFINITY;
        s[4 * c + 3] = -INFINITY;
      }
    }
  }

  float mt0 = -INFINITY;
  float mt1 = -INFINITY;
#pragma unroll
  for (int c = 0; c < 16; ++c) {
    mt0 = fmaxf(mt0, fmaxf(s[4 * c + 0], s[4 * c + 1]));
    mt1 = fmaxf(mt1, fmaxf(s[4 * c + 2], s[4 * c + 3]));
  }
  mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffff, mt0, 1));
  mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffff, mt0, 2));
  mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffff, mt1, 1));
  mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffff, mt1, 2));

  float m_new0, m_new1;
  if constexpr (FIRST_TILE) {
    m_new0 = mt0;
    m_new1 = mt1;
  } else {
    m_new0 = fmaxf(m0, mt0);
    m_new1 = fmaxf(m1, mt1);
    const float alpha0 = exp2_approx((m0 - m_new0) * scale_log2);
    const float alpha1 = exp2_approx((m1 - m_new1) * scale_log2);
    l0 *= alpha0;
    l1 *= alpha1;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      o[4 * c + 0] *= alpha0;
      o[4 * c + 1] *= alpha0;
      o[4 * c + 2] *= alpha1;
      o[4 * c + 3] *= alpha1;
    }
  }
  m0 = m_new0;
  m1 = m_new1;
  const float m_scaled0 = -m_new0 * scale_log2;
  const float m_scaled1 = -m_new1 * scale_log2;

  uint32_t* p = reinterpret_cast<uint32_t*>(s);
  float ls0 = 0.0f;
  float ls1 = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int c0 = 2 * k;
    const int c1 = 2 * k + 1;
    const float p00 = exp2_approx(fmaf(s[4 * c0 + 0], scale_log2, m_scaled0));
    const float p01 = exp2_approx(fmaf(s[4 * c0 + 1], scale_log2, m_scaled0));
    const float p02 = exp2_approx(fmaf(s[4 * c0 + 2], scale_log2, m_scaled1));
    const float p03 = exp2_approx(fmaf(s[4 * c0 + 3], scale_log2, m_scaled1));
    const float p10 = exp2_approx(fmaf(s[4 * c1 + 0], scale_log2, m_scaled0));
    const float p11 = exp2_approx(fmaf(s[4 * c1 + 1], scale_log2, m_scaled0));
    const float p12 = exp2_approx(fmaf(s[4 * c1 + 2], scale_log2, m_scaled1));
    const float p13 = exp2_approx(fmaf(s[4 * c1 + 3], scale_log2, m_scaled1));
    ls0 += (p00 + p01) + (p10 + p11);
    ls1 += (p02 + p03) + (p12 + p13);
    p[4 * k + 0] = TypeTraits<T>::pack2(p00, p01);
    p[4 * k + 1] = TypeTraits<T>::pack2(p02, p03);
    p[4 * k + 2] = TypeTraits<T>::pack2(p10, p11);
    p[4 * k + 3] = TypeTraits<T>::pack2(p12, p13);
  }
  ls0 += __shfl_xor_sync(0xffffffff, ls0, 1);
  ls0 += __shfl_xor_sync(0xffffffff, ls0, 2);
  ls1 += __shfl_xor_sync(0xffffffff, ls1, 1);
  ls1 += __shfl_xor_sync(0xffffffff, ls1, 2);

  if constexpr (FIRST_TILE) {
    l0 = ls0;
    l1 = ls1;
  } else {
    l0 += ls0;
    l1 += ls1;
  }
}

template <typename T>
__device__ __forceinline__ void store_o(T* __restrict__ O, const float o[32], float l0, float l1, int b, int h,
                                        int q_start, int Sq, long long o_sb, long long o_sh, long long o_ss,
                                        int warp_id_in_wg, int group, int lane_in_group) {
  T* o_ptr = O + b * o_sb + h * o_sh;
  const float inv_l0 = 1.0f / l0;
  const float inv_l1 = 1.0f / l1;
  const int row0 = q_start + warp_id_in_wg * 16 + group;
  const int row1 = row0 + 8;

  if (row0 < Sq) {
    uint32_t* dst0 = reinterpret_cast<uint32_t*>(o_ptr + row0 * o_ss);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int col2 = c * 4 + lane_in_group;
      dst0[col2] = TypeTraits<T>::pack2(o[4 * c + 0] * inv_l0, o[4 * c + 1] * inv_l0);
    }
  }
  if (row1 < Sq) {
    uint32_t* dst1 = reinterpret_cast<uint32_t*>(o_ptr + row1 * o_ss);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int col2 = c * 4 + lane_in_group;
      dst1[col2] = TypeTraits<T>::pack2(o[4 * c + 2] * inv_l1, o[4 * c + 3] * inv_l1);
    }
  }
}

// Non-unrolled single-sync WGMMA kernel (0 spills in BM=64 @ 150 regs, 20B/36B in BM=128 @ 128 regs).
template <typename T, int BM, int MIN_BLOCKS>
__global__ void __launch_bounds__((BM / 64) * 128, MIN_BLOCKS) sdpa_sm90_hd64_kernel(
    const T* __restrict__ Q, const T* __restrict__ K, const T* __restrict__ V, T* __restrict__ O, int H, int Sq, int Sk,
    float scale_log2, long long q_sb, long long q_sh, long long q_ss, long long k_sb, long long k_sh, long long k_ss,
    long long v_sb, long long v_sh, long long v_ss, long long o_sb, long long o_sh, long long o_ss) {
  constexpr int NUM_THREADS = (BM / 64) * 128;
  constexpr int Q_BYTES = BM * HD * 2;
  constexpr int KV_BYTES = BN * HD * 2;
  constexpr uint64_t KV_DESC_STRIDE = KV_BYTES >> 4;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  const uint32_t smem_q_all = smem_u32addr(smem_raw);
  const uint32_t smem_k_base = smem_q_all + Q_BYTES;
  const uint32_t smem_v_base = smem_k_base + STAGES * KV_BYTES;

  const int tid = threadIdx.x;
  const int wg_id = (BM == 128) ? (tid >> 7) : 0;
  const int warp_in_wg = (tid & 127) >> 5;
  const int lane_id = tid & 31;
  const int group = lane_id >> 2;
  const int lane_in_group = lane_id & 3;

  const uint64_t desc_q = make_smem_desc_swiz128(smem_q_all + wg_id * (64 * HD * 2));
  const uint64_t desc_k_base = make_smem_desc_swiz128(smem_k_base);
  const uint64_t desc_v_base = make_smem_desc_swiz128(smem_v_base);

  const int q_block_start = blockIdx.x * BM;
  const int bh = blockIdx.y;
  const int b = bh / H;
  const int h = bh - b * H;

  const T* k_ptr = K + b * k_sb + h * k_sh;
  const T* v_ptr = V + b * v_sb + h * v_sh;

  const int num_kv_tiles = (Sk + BN - 1) / BN;
  const bool has_tail = (Sk % BN) != 0;

  load_tile_128B<T, BM, NUM_THREADS, true>(smem_q_all, Q + b * q_sb + h * q_sh, q_block_start, Sq, q_ss, tid);
  if (num_kv_tiles == 1 && has_tail) {
    load_tile_128B<T, BN, NUM_THREADS, true>(smem_k_base, k_ptr, 0, Sk, k_ss, tid);
    load_tile_128B<T, BN, NUM_THREADS, true>(smem_v_base, v_ptr, 0, Sk, v_ss, tid);
  } else {
    load_tile_128B<T, BN, NUM_THREADS, false>(smem_k_base, k_ptr, 0, Sk, k_ss, tid);
    load_tile_128B<T, BN, NUM_THREADS, false>(smem_v_base, v_ptr, 0, Sk, v_ss, tid);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  float o[32];
  float m0 = -INFINITY, m1 = -INFINITY;
  float l0 = 0.0f, l1 = 0.0f;

  {
    float s[64];
    gemm_qk<T>(s, desc_q, desc_k_base);
    if (num_kv_tiles > 1) {
      if (num_kv_tiles == 2 && has_tail) {
        load_tile_128B<T, BN, NUM_THREADS, true>(smem_k_base + KV_BYTES, k_ptr, BN, Sk, k_ss, tid);
        load_tile_128B<T, BN, NUM_THREADS, true>(smem_v_base + KV_BYTES, v_ptr, BN, Sk, v_ss, tid);
      } else {
        load_tile_128B<T, BN, NUM_THREADS, false>(smem_k_base + KV_BYTES, k_ptr, BN, Sk, k_ss, tid);
        load_tile_128B<T, BN, NUM_THREADS, false>(smem_v_base + KV_BYTES, v_ptr, BN, Sk, v_ss, tid);
      }
      cp_async_commit();
    }
    wgmma_wait<0>();

    if (num_kv_tiles == 1 && has_tail) {
      online_softmax_inplace<T, true, true>(s, o, m0, m1, l0, l1, scale_log2, Sk, lane_in_group);
    } else {
      online_softmax_inplace<T, false, true>(s, o, m0, m1, l0, l1, scale_log2, BN, lane_in_group);
    }
    gemm_pv<T, 0>(o, reinterpret_cast<const uint32_t*>(s), desc_v_base);
    wgmma_wait<0>();
  }

  for (int t = 1; t < num_kv_tiles - 1; ++t) {
    cp_async_wait<0>();
    __syncthreads();

    const int cur = t & 1;
    const int nxt = cur ^ 1;

    float s[64];
    gemm_qk<T>(s, desc_q, desc_k_base + cur * KV_DESC_STRIDE);

    const int next_start = (t + 1) * BN;
    if (t + 1 == num_kv_tiles - 1 && has_tail) {
      load_tile_128B<T, BN, NUM_THREADS, true>(smem_k_base + nxt * KV_BYTES, k_ptr, next_start, Sk, k_ss, tid);
      load_tile_128B<T, BN, NUM_THREADS, true>(smem_v_base + nxt * KV_BYTES, v_ptr, next_start, Sk, v_ss, tid);
    } else {
      load_tile_128B<T, BN, NUM_THREADS, false>(smem_k_base + nxt * KV_BYTES, k_ptr, next_start, Sk, k_ss, tid);
      load_tile_128B<T, BN, NUM_THREADS, false>(smem_v_base + nxt * KV_BYTES, v_ptr, next_start, Sk, v_ss, tid);
    }
    cp_async_commit();

    wgmma_wait<0>();
    online_softmax_inplace<T, false, false>(s, o, m0, m1, l0, l1, scale_log2, BN, lane_in_group);
    gemm_pv<T, 1>(o, reinterpret_cast<const uint32_t*>(s), desc_v_base + cur * KV_DESC_STRIDE);
    wgmma_wait<0>();
  }

  if (num_kv_tiles > 1) {
    cp_async_wait<0>();
    __syncthreads();

    const int cur = (num_kv_tiles - 1) & 1;
    float s[64];
    gemm_qk<T>(s, desc_q, desc_k_base + cur * KV_DESC_STRIDE);
    wgmma_wait<0>();

    if (has_tail) {
      const int valid_cols = Sk - (num_kv_tiles - 1) * BN;
      online_softmax_inplace<T, true, false>(s, o, m0, m1, l0, l1, scale_log2, valid_cols, lane_in_group);
    } else {
      online_softmax_inplace<T, false, false>(s, o, m0, m1, l0, l1, scale_log2, BN, lane_in_group);
    }
    gemm_pv<T, 1>(o, reinterpret_cast<const uint32_t*>(s), desc_v_base + cur * KV_DESC_STRIDE);
    wgmma_wait<0>();
  }

  store_o<T>(O, o, l0, l1, b, h, q_block_start + wg_id * 64, Sq, o_sb, o_sh, o_ss, warp_in_wg, group, lane_in_group);
}

template <typename T, int BM, int MIN_BLOCKS>
int launch_tile(const void* q, const void* k, const void* v, void* o, int B, int H, int Sq, int Sk, float scale,
                long long q_sb, long long q_sh, long long q_ss, long long k_sb, long long k_sh, long long k_ss,
                long long v_sb, long long v_sh, long long v_ss, long long o_sb, long long o_sh, long long o_ss,
                cudaStream_t stream) {
  constexpr int SMEM_BYTES = BM * HD * 2 + STAGES * BN * HD * 2 * 2;
  constexpr int NUM_THREADS = (BM / 64) * 128;
  static bool attr_set = false;
  if (!attr_set) {
    cudaError_t err = cudaFuncSetAttribute(sdpa_sm90_hd64_kernel<T, BM, MIN_BLOCKS>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    if (err != cudaSuccess) return static_cast<int>(err);
    attr_set = true;
  }
  const dim3 grid((Sq + BM - 1) / BM, B * H, 1);
  const dim3 block(NUM_THREADS, 1, 1);
  const float scale_log2 = scale * LOG2E;
  sdpa_sm90_hd64_kernel<T, BM, MIN_BLOCKS><<<grid, block, SMEM_BYTES, stream>>>(
      reinterpret_cast<const T*>(q), reinterpret_cast<const T*>(k), reinterpret_cast<const T*>(v),
      reinterpret_cast<T*>(o), H, Sq, Sk, scale_log2, q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, o_sb, o_sh,
      o_ss);
  return static_cast<int>(cudaGetLastError());
}

// Wave-aware tile picker for 132-SM H800:
//   - BM=128 (2 CTAs/SM = 264 slots/wave) wins when grid fills ~1.8-2.0 waves cleanly
//     (e.g. [2,12,2500] = 480 CTAs, [1,12,5000] = 480 CTAs, [2,8,4096] = 512 CTAs).
//   - BM=64  (3 CTAs/SM = 396 slots/wave, 0 spills) wins for shorter Sq, odd-wave counts ([1,16,2505],
//     [1,16,768]), and large Sq ([1,16,5377] where 0 spills beats BM=128's 24B stack frame).
inline int pick_tile(int B, int H, int Sq) {
  const int ctas128 = ((Sq + 127) / 128) * B * H;
  if (ctas128 < 400 || ctas128 > 600) return 0;
  const int rem128 = ctas128 % 264;
  return (rem128 == 0 || rem128 >= 200) ? 1 : 0;
}

template <typename T>
int launch_impl(const void* q, const void* k, const void* v, void* o, int variant, int B, int H, int Sq, int Sk,
                float scale, long long q_sb, long long q_sh, long long q_ss, long long k_sb, long long k_sh,
                long long k_ss, long long v_sb, long long v_sh, long long v_ss, long long o_sb, long long o_sh,
                long long o_ss, cudaStream_t stream) {
  const int chosen = (variant < 0) ? pick_tile(B, H, Sq) : variant;
  if (chosen == 1) {
    return launch_tile<T, 128, 2>(q, k, v, o, B, H, Sq, Sk, scale, q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh,
                                  v_ss, o_sb, o_sh, o_ss, stream);
  }
  return launch_tile<T, 64, 3>(q, k, v, o, B, H, Sq, Sk, scale, q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss,
                               o_sb, o_sh, o_ss, stream);
}

}  // namespace

extern "C" int launch_sdpa_sm90_hd64(const void* q, const void* k, const void* v, void* o, int dtype, int variant,
                                     int B, int H, int Sq, int Sk, float scale, long long q_sb, long long q_sh,
                                     long long q_ss, long long k_sb, long long k_sh, long long k_ss, long long v_sb,
                                     long long v_sh, long long v_ss, long long o_sb, long long o_sh, long long o_ss,
                                     void* stream_ptr) {
  if (B <= 0 || H <= 0 || Sq <= 0 || Sk <= 0) return 0;
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  if (dtype == 0) {
    return launch_impl<__nv_bfloat16>(q, k, v, o, variant, B, H, Sq, Sk, scale, q_sb, q_sh, q_ss, k_sb, k_sh, k_ss,
                                      v_sb, v_sh, v_ss, o_sb, o_sh, o_ss, stream);
  }
  if (dtype == 1) {
    return launch_impl<__half>(q, k, v, o, variant, B, H, Sq, Sk, scale, q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb,
                               v_sh, v_ss, o_sb, o_sh, o_ss, stream);
  }
  return -1;
}
