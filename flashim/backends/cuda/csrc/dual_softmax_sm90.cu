// Vectorized float4 two-pass dual-softmax mutual matching for Hopper (sm_90) and modern NVIDIA GPUs.
// BLOCK_N = 256 (32 lanes * 2 float4 = 256 cols per warp): cuts row partials in half (26.7 MB at
// 29600x28800, fitting completely inside H800's 50 MB L2 cache) and doubles load ILP per warp.
// Pass 1 works in log2-space with branch-predicted single-exp2f online updates.
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace {

constexpr int BLOCK_N = 256;  // 32 lanes * 8 floats (2x float4)
constexpr int WARPS = 4;      // 128 threads per CTA
constexpr int TPB = WARPS * 32;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float LN2 = 0.6931471805599453f;

__device__ __forceinline__ float warp_max(float v) {
  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
  }
  return v;
}

__device__ __forceinline__ float warp_sum(float v) {
  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ void warp_argmax(float& val, int& idx) {
  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    float ov = __shfl_xor_sync(0xFFFFFFFFu, val, off);
    int oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
    if (ov > val || (ov == val && oi < idx)) {
      val = ov;
      idx = oi;
    }
  }
}

__device__ __forceinline__ void update_lse_log2(float v2, float& peak2, float& sum) {
  if (v2 > peak2) {
    sum = (peak2 > -INFINITY) ? (sum * exp2f(peak2 - v2) + 1.0f) : 1.0f;
    peak2 = v2;
  } else if (v2 > -INFINITY) {
    sum += exp2f(v2 - peak2);
  }
}

__device__ __forceinline__ void merge_lse_log2(float p2, float s2, float& peak2, float& sum) {
  float np = fmaxf(peak2, p2);
  if (np > -INFINITY) {
    sum = sum * exp2f(peak2 - np) + s2 * exp2f(p2 - np);
    peak2 = np;
  }
}

__device__ __forceinline__ void load_row4(const float* __restrict__ row_ptr, int col_base, int S,
                                          bool aligned_full, float& v0, float& v1, float& v2, float& v3) {
  if (aligned_full) {
    float4 v = __ldg(reinterpret_cast<const float4*>(row_ptr + col_base));
    v0 = v.x;
    v1 = v.y;
    v2 = v.z;
    v3 = v.w;
  } else {
    v0 = (col_base + 0 < S) ? __ldg(row_ptr + col_base + 0) : -INFINITY;
    v1 = (col_base + 1 < S) ? __ldg(row_ptr + col_base + 1) : -INFINITY;
    v2 = (col_base + 2 < S) ? __ldg(row_ptr + col_base + 2) : -INFINITY;
    v3 = (col_base + 3 < S) ? __ldg(row_ptr + col_base + 3) : -INFINITY;
  }
}

__global__ __launch_bounds__(TPB, 4) void dual_softmax_pass1_kernel(
    const float* __restrict__ sim,
    float* __restrict__ col_peak_out,
    float* __restrict__ col_sum_out,
    float* __restrict__ row_peak_out,
    float* __restrict__ row_sum_out,
    const float* __restrict__ col_bias,
    int L, int S, int chunk_l, int split_m) {
  const int band = blockIdx.x;
  const int split = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int col0 = band * BLOCK_N;
  const int c_a = col0 + lane * 4;
  const int c_b = c_a + 128;
  const bool aligned_full = (col0 + BLOCK_N <= S) && ((S & 3) == 0);

  const int row_start = split * chunk_l;
  const int row_end = min(row_start + chunk_l, L);

  float cp[8];
  float cs[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) { cp[k] = -INFINITY; cs[k] = 0.0f; }

  const int64_t row_out_base = static_cast<int64_t>(band) * L;

  for (int i = row_start + warp; i < row_end; i += WARPS) {
    const float* row_ptr = sim + static_cast<int64_t>(i) * S;
    float v0, v1, v2, v3, v4, v5, v6, v7;
    load_row4(row_ptr, c_a, S, aligned_full, v0, v1, v2, v3);
    load_row4(row_ptr, c_b, S, aligned_full, v4, v5, v6, v7);

    const float u0 = v0 * LOG2E, u1 = v1 * LOG2E, u2 = v2 * LOG2E, u3 = v3 * LOG2E;
    const float u4 = v4 * LOG2E, u5 = v5 * LOG2E, u6 = v6 * LOG2E, u7 = v7 * LOG2E;

    update_lse_log2(u0, cp[0], cs[0]);
    update_lse_log2(u1, cp[1], cs[1]);
    update_lse_log2(u2, cp[2], cs[2]);
    update_lse_log2(u3, cp[3], cs[3]);
    update_lse_log2(u4, cp[4], cs[4]);
    update_lse_log2(u5, cp[5], cs[5]);
    update_lse_log2(u6, cp[6], cs[6]);
    update_lse_log2(u7, cp[7], cs[7]);

    float rmax = fmaxf(fmaxf(fmaxf(u0, u1), fmaxf(u2, u3)), fmaxf(fmaxf(u4, u5), fmaxf(u6, u7)));
    rmax = warp_max(rmax);
    float rsum = 0.0f;
    if (rmax > -INFINITY) {
      rsum = (exp2f(u0 - rmax) + exp2f(u1 - rmax) + exp2f(u2 - rmax) + exp2f(u3 - rmax))
           + (exp2f(u4 - rmax) + exp2f(u5 - rmax) + exp2f(u6 - rmax) + exp2f(u7 - rmax));
    }
    rsum = warp_sum(rsum);
    if (lane == 0) {
      row_peak_out[row_out_base + i] = rmax;
      row_sum_out[row_out_base + i] = rsum;
    }
  }

  __shared__ float smem_p[WARPS][BLOCK_N];
  __shared__ float smem_s[WARPS][BLOCK_N];
  const int o_a = lane * 4;
  const int o_b = o_a + 128;
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    smem_p[warp][o_a + k] = cp[k];
    smem_s[warp][o_a + k] = cs[k];
    smem_p[warp][o_b + k] = cp[k + 4];
    smem_s[warp][o_b + k] = cs[k + 4];
  }
  __syncthreads();

  #pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int local_c = tid + h * 128;
    const int col = col0 + local_c;
    if (col < S) {
      float p = smem_p[0][local_c];
      float s = smem_s[0][local_c];
      #pragma unroll
      for (int w = 1; w < WARPS; ++w) {
        merge_lse_log2(smem_p[w][local_c], smem_s[w][local_c], p, s);
      }
      if (split_m == 1) {
        float lse = p * LN2 + logf(s);
        float cb = (col_bias != nullptr) ? __ldg(col_bias + col) : 0.0f;
        col_peak_out[col] = cb - lse;
      } else {
        const int64_t off = static_cast<int64_t>(split) * S + col;
        col_peak_out[off] = p;
        col_sum_out[off] = s;
      }
    }
  }
}

__global__ void reduce_row_lse_kernel(
    const float* __restrict__ row_peak,
    const float* __restrict__ row_sum,
    const float* __restrict__ row_bias,
    float* __restrict__ row_term,
    int L, int bands) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= L) return;
  float p = -INFINITY;
  float s = 0.0f;
  for (int b = 0; b < bands; ++b) {
    const int64_t off = static_cast<int64_t>(b) * L + i;
    merge_lse_log2(__ldg(row_peak + off), __ldg(row_sum + off), p, s);
  }
  float lse = p * LN2 + logf(s);
  float rb = (row_bias != nullptr) ? __ldg(row_bias + i) : 0.0f;
  row_term[i] = rb - lse;
}

__global__ void reduce_col_lse_kernel(
    const float* __restrict__ col_peak,
    const float* __restrict__ col_sum,
    const float* __restrict__ col_bias,
    float* __restrict__ col_term,
    int S, int split_m) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= S) return;
  float p = -INFINITY;
  float s = 0.0f;
  for (int sp = 0; sp < split_m; ++sp) {
    const int64_t off = static_cast<int64_t>(sp) * S + j;
    merge_lse_log2(__ldg(col_peak + off), __ldg(col_sum + off), p, s);
  }
  float lse = p * LN2 + logf(s);
  float cb = (col_bias != nullptr) ? __ldg(col_bias + j) : 0.0f;
  col_term[j] = cb - lse;
}

__global__ __launch_bounds__(TPB, 4) void dual_softmax_pass2_kernel(
    const float* __restrict__ sim,
    const float* __restrict__ row_term,
    const float* __restrict__ col_term,
    float* __restrict__ col_val_out,
    int32_t* __restrict__ col_idx_out,
    float* __restrict__ row_val_out,
    int32_t* __restrict__ row_idx_out,
    int L, int S, int chunk_l, int split_m) {
  const int band = blockIdx.x;
  const int split = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int col0 = band * BLOCK_N;
  const int c_a = col0 + lane * 4;
  const int c_b = c_a + 128;
  const bool aligned_full = (col0 + BLOCK_N <= S) && ((S & 3) == 0);

  float ct[8];
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    ct[k] = (c_a + k < S) ? __ldg(col_term + c_a + k) : 0.0f;
    ct[k + 4] = (c_b + k < S) ? __ldg(col_term + c_b + k) : 0.0f;
  }

  const int row_start = split * chunk_l;
  const int row_end = min(row_start + chunk_l, L);

  float cb[8];
  int ci[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) { cb[k] = -INFINITY; ci[k] = 0; }

  const int64_t row_out_base = static_cast<int64_t>(band) * L;

  for (int i = row_start + warp; i < row_end; i += WARPS) {
    const float* row_ptr = sim + static_cast<int64_t>(i) * S;
    float v[8];
    load_row4(row_ptr, c_a, S, aligned_full, v[0], v[1], v[2], v[3]);
    load_row4(row_ptr, c_b, S, aligned_full, v[4], v[5], v[6], v[7]);
    const float rt = __ldg(row_term + i);

    float rv = -INFINITY;
    int rj = c_a;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float t = 2.0f * v[k];
      const float cs = t + rt;
      if (cs > cb[k]) { cb[k] = cs; ci[k] = i; }
      const int col_k = (k < 4) ? (c_a + k) : (c_b + k - 4);
      const float r = (col_k < S) ? (t + ct[k]) : -INFINITY;
      if (r > rv) { rv = r; rj = col_k; }
    }

    warp_argmax(rv, rj);
    if (lane == 0) {
      row_val_out[row_out_base + i] = rv;
      row_idx_out[row_out_base + i] = rj;
    }
  }

  __shared__ float smem_v[WARPS][BLOCK_N];
  __shared__ int32_t smem_i[WARPS][BLOCK_N];
  const int o_a = lane * 4;
  const int o_b = o_a + 128;
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    smem_v[warp][o_a + k] = cb[k];
    smem_i[warp][o_a + k] = ci[k];
    smem_v[warp][o_b + k] = cb[k + 4];
    smem_i[warp][o_b + k] = ci[k + 4];
  }
  __syncthreads();

  #pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int local_c = tid + h * 128;
    const int col = col0 + local_c;
    if (col < S) {
      float bv = smem_v[0][local_c];
      int32_t bi = smem_i[0][local_c];
      #pragma unroll
      for (int w = 1; w < WARPS; ++w) {
        float wv = smem_v[w][local_c];
        int32_t wi = smem_i[w][local_c];
        if (wv > bv || (wv == bv && wi < bi)) {
          bv = wv;
          bi = wi;
        }
      }
      if (split_m == 1) {
        col_idx_out[col] = bi;
      } else {
        const int64_t off = static_cast<int64_t>(split) * S + col;
        col_val_out[off] = bv;
        col_idx_out[off] = bi;
      }
    }
  }
}

__global__ void reduce_col_argmax_kernel(
    const float* __restrict__ col_val,
    const int32_t* __restrict__ col_idx,
    int32_t* __restrict__ best_row,
    int S, int split_m) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= S) return;
  float bv = -INFINITY;
  int32_t bi = 0;
  for (int sp = 0; sp < split_m; ++sp) {
    const int64_t off = static_cast<int64_t>(sp) * S + j;
    float v = __ldg(col_val + off);
    int32_t idx = __ldg(col_idx + off);
    if (v > bv || (v == bv && idx < bi)) {
      bv = v;
      bi = idx;
    }
  }
  best_row[j] = bi;
}

__global__ void reduce_row_argmax_mutual_kernel(
    const float* __restrict__ row_val,
    const int32_t* __restrict__ row_idx,
    const float* __restrict__ row_term,
    const int32_t* __restrict__ best_row,
    float* __restrict__ log_conf,
    int64_t* __restrict__ index_out,
    bool* __restrict__ mutual_out,
    int L, int bands) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= L) return;
  float bv = -INFINITY;
  int32_t bj = 0;
  for (int b = 0; b < bands; ++b) {
    const int64_t off = static_cast<int64_t>(b) * L + i;
    float v = __ldg(row_val + off);
    int32_t j = __ldg(row_idx + off);
    if (v > bv) {
      bv = v;
      bj = j;
    }
  }
  log_conf[i] = bv + __ldg(row_term + i);
  index_out[i] = static_cast<int64_t>(bj);
  mutual_out[i] = (__ldg(best_row + bj) == i);
}

}  // namespace

extern "C" int launch_dual_softmax_mutual(
    const void* sim,
    const void* row_bias,
    const void* col_bias,
    void* row_term,
    void* col_term,
    void* col_buf_a,
    void* col_buf_b,
    void* row_buf_a,
    void* row_buf_b,
    void* best_row,
    void* log_conf,
    void* index_out,
    void* mutual_out,
    int L, int S, int split_m, void* stream) {
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  const int bands = (S + BLOCK_N - 1) / BLOCK_N;
  const int chunk_l = (L + split_m - 1) / split_m;
  dim3 grid(bands, split_m);

  float* p1_col_p = (split_m == 1) ? static_cast<float*>(col_term) : static_cast<float*>(col_buf_a);
  float* p1_col_s = (split_m == 1) ? nullptr : static_cast<float*>(col_buf_b);
  dual_softmax_pass1_kernel<<<grid, TPB, 0, s>>>(
      static_cast<const float*>(sim), p1_col_p, p1_col_s,
      static_cast<float*>(row_buf_a), static_cast<float*>(row_buf_b),
      static_cast<const float*>(col_bias), L, S, chunk_l, split_m);

  constexpr int RED_TPB = 256;
  reduce_row_lse_kernel<<<(L + RED_TPB - 1) / RED_TPB, RED_TPB, 0, s>>>(
      static_cast<const float*>(row_buf_a), static_cast<const float*>(row_buf_b),
      static_cast<const float*>(row_bias), static_cast<float*>(row_term), L, bands);

  if (split_m > 1) {
    reduce_col_lse_kernel<<<(S + RED_TPB - 1) / RED_TPB, RED_TPB, 0, s>>>(
        static_cast<const float*>(col_buf_a), static_cast<const float*>(col_buf_b),
        static_cast<const float*>(col_bias), static_cast<float*>(col_term), S, split_m);
  }

  float* p2_col_v = (split_m == 1) ? nullptr : static_cast<float*>(col_buf_a);
  int32_t* p2_col_i = (split_m == 1) ? static_cast<int32_t*>(best_row) : static_cast<int32_t*>(col_buf_b);
  dual_softmax_pass2_kernel<<<grid, TPB, 0, s>>>(
      static_cast<const float*>(sim), static_cast<const float*>(row_term), static_cast<const float*>(col_term),
      p2_col_v, p2_col_i, static_cast<float*>(row_buf_a), static_cast<int32_t*>(row_buf_b),
      L, S, chunk_l, split_m);

  if (split_m > 1) {
    reduce_col_argmax_kernel<<<(S + RED_TPB - 1) / RED_TPB, RED_TPB, 0, s>>>(
        static_cast<const float*>(col_buf_a), static_cast<const int32_t*>(col_buf_b),
        static_cast<int32_t*>(best_row), S, split_m);
  }

  reduce_row_argmax_mutual_kernel<<<(L + RED_TPB - 1) / RED_TPB, RED_TPB, 0, s>>>(
      static_cast<const float*>(row_buf_a), static_cast<const int32_t*>(row_buf_b),
      static_cast<const float*>(row_term), static_cast<const int32_t*>(best_row),
      static_cast<float*>(log_conf), static_cast<int64_t*>(index_out), static_cast<bool*>(mutual_out),
      L, bands);

  return static_cast<int>(cudaGetLastError());
}
