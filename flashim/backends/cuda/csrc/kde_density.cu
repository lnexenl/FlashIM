// D=4 register-specialized split-N Gaussian KDE kernel with float4 coalesced loads, shared-memory tiling,
// QPT register blocking, and pre-scaled difference accumulation (zero cancellation, exact self-term = 1.0).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr int BLOCK = 128;
constexpr int TILE_N = 128;

template <int QPT>
__global__ void kde_d4_qpt_kernel(
    const float4* __restrict__ x,  // [B, N] of float4
    float* __restrict__ partials,  // [B, split_n, N]
    __half* __restrict__ out_fp16, // [B, N] (used directly when split_n == 1)
    int N, int chunk_n, int split_n, float sqrt_scale_log2) {
  const int b = blockIdx.z;
  const int sp = blockIdx.y;
  const int tid = threadIdx.x;
  const int base_i = blockIdx.x * (BLOCK * QPT) + tid;

  const float4* xb = x + static_cast<int64_t>(b) * N;

  float4 qs[QPT];
  float acc[QPT];
  #pragma unroll
  for (int r = 0; r < QPT; ++r) {
    const int idx = base_i + r * BLOCK;
    float4 q = (idx < N) ? __ldg(xb + idx) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    qs[r] = make_float4(q.x * sqrt_scale_log2, q.y * sqrt_scale_log2, q.z * sqrt_scale_log2, q.w * sqrt_scale_log2);
    acc[r] = 0.0f;
  }

  const int n_start = sp * chunk_n;
  const int n_end = min(n_start + chunk_n, N);

  __shared__ float4 smem_p[TILE_N];

  for (int j0 = n_start; j0 < n_end; j0 += TILE_N) {
    const int tile_len = min(TILE_N, n_end - j0);
    if (tid < tile_len) {
      float4 p = __ldg(xb + j0 + tid);
      smem_p[tid] = make_float4(
          p.x * sqrt_scale_log2, p.y * sqrt_scale_log2, p.z * sqrt_scale_log2, p.w * sqrt_scale_log2);
    }
    __syncthreads();

    if (tile_len == TILE_N) {
      #pragma unroll 8
      for (int k = 0; k < TILE_N; ++k) {
        const float4 p = smem_p[k];
        #pragma unroll
        for (int r = 0; r < QPT; ++r) {
          float dx = qs[r].x - p.x;
          float dy = qs[r].y - p.y;
          float dz = qs[r].z - p.z;
          float dw = qs[r].w - p.w;
          float neg_d2 = -(dx * dx + dy * dy + dz * dz + dw * dw);
          acc[r] += exp2f(neg_d2);
        }
      }
    } else {
      for (int k = 0; k < tile_len; ++k) {
        const float4 p = smem_p[k];
        #pragma unroll
        for (int r = 0; r < QPT; ++r) {
          float dx = qs[r].x - p.x;
          float dy = qs[r].y - p.y;
          float dz = qs[r].z - p.z;
          float dw = qs[r].w - p.w;
          float neg_d2 = -(dx * dx + dy * dy + dz * dz + dw * dw);
          acc[r] += exp2f(neg_d2);
        }
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int r = 0; r < QPT; ++r) {
    const int idx = base_i + r * BLOCK;
    if (idx < N) {
      if (split_n == 1) {
        out_fp16[static_cast<int64_t>(b) * N + idx] = __float2half(acc[r]);
      } else {
        partials[(static_cast<int64_t>(b) * split_n + sp) * N + idx] = acc[r];
      }
    }
  }
}

__global__ void kde_d4_reduce_fp16_kernel(
    const float* __restrict__ partials,
    __half* __restrict__ out_fp16,
    int B, int N, int split_n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int b = blockIdx.y;
  if (i >= N || b >= B) return;
  const float* base = partials + static_cast<int64_t>(b) * split_n * N + i;
  float sum = 0.0f;
  for (int sp = 0; sp < split_n; ++sp) {
    sum += __ldg(base + static_cast<int64_t>(sp) * N);
  }
  out_fp16[static_cast<int64_t>(b) * N + i] = __float2half(sum);
}

}  // namespace

extern "C" int launch_kde_d4(
    const void* x, void* partials, void* out_fp16,
    int B, int N, int split_n, int qpt, float neg_scale_log2, void* stream) {
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  const float sqrt_scale_log2 = sqrtf(-neg_scale_log2);
  const int chunk_n = ((N + split_n - 1) / split_n + TILE_N - 1) / TILE_N * TILE_N;
  const int eff_split = (N + chunk_n - 1) / chunk_n;
  const int m_blocks = (N + BLOCK * qpt - 1) / (BLOCK * qpt);
  dim3 grid(m_blocks, eff_split, B);
  if (qpt == 1) {
    kde_d4_qpt_kernel<1><<<grid, BLOCK, 0, s>>>(
        static_cast<const float4*>(x), static_cast<float*>(partials), static_cast<__half*>(out_fp16),
        N, chunk_n, eff_split, sqrt_scale_log2);
  } else if (qpt == 2) {
    kde_d4_qpt_kernel<2><<<grid, BLOCK, 0, s>>>(
        static_cast<const float4*>(x), static_cast<float*>(partials), static_cast<__half*>(out_fp16),
        N, chunk_n, eff_split, sqrt_scale_log2);
  } else {
    kde_d4_qpt_kernel<4><<<grid, BLOCK, 0, s>>>(
        static_cast<const float4*>(x), static_cast<float*>(partials), static_cast<__half*>(out_fp16),
        N, chunk_n, eff_split, sqrt_scale_log2);
  }
  if (eff_split > 1) {
    dim3 rgrid((N + 255) / 256, B);
    kde_d4_reduce_fp16_kernel<<<rgrid, 256, 0, s>>>(
        static_cast<const float*>(partials), static_cast<__half*>(out_fp16), B, N, eff_split);
  }
  return static_cast<int>(cudaGetLastError());
}
