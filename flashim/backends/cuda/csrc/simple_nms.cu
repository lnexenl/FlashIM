// Exact two-round fast NMS (SuperPoint r=4, ALIKE/ALIKED r=2) in shared memory using separable 1D max/OR.
// Bit-identical to PyTorch's 5x F.max_pool2d + elementwise simple_nms: out-of-image pixels use -INFINITY for max
// and 0 for mask OR.
// - r=2: 1 kernel launch (halo 5*2 = 10, 32x32 tile -> 52x52 smem = 40.5 KB).
// - r=4: 2 kernel launches (pass 1: rounds 0+1, halo 3*4 = 12 -> uint8 max1; pass 2: round 2, halo 2*4 = 8 -> out).
// The last launch also thresholds and compacts, in place of a separate mask / scatter / `torch.where` over the
// full map: border pixels become -1, surviving pixels above the threshold are packed per warp into smem and
// appended to the global index buffer with a single atomic per block, so nothing but the score map and the hits
// leave the kernel.
#include <cuda_runtime.h>
#include <math.h>
#include <cstdint>

constexpr int T = 32;       // tile side
constexpr int THREADS = 256;
constexpr int NWARP = THREADS / 32;

// Separable 1D horizontal + vertical max of a [SH, SW] float tile.
// Safe for out_s == in_s because horizontal reads in_s -> tmp_s, syncs, then vertical reads tmp_s -> out_s.
template <int R, int SH, int SW, int OH, int OW, int OFF_Y, int OFF_X>
__device__ __forceinline__ void sep_max_2d(
    const float* __restrict__ in_s,
    float* __restrict__ tmp_s,
    float* __restrict__ out_s,
    int tid) {
  constexpr int HY0 = OFF_Y - R;
  constexpr int H_ROWS = OH + 2 * R;
  constexpr int H_TOT = H_ROWS * OW;
  for (int i = tid; i < H_TOT; i += THREADS) {
    const int ry = HY0 + i / OW;
    const int rx = OFF_X + i % OW;
    float m = -INFINITY;
    #pragma unroll
    for (int d = -R; d <= R; ++d) {
      m = fmaxf(m, in_s[ry * SW + (rx + d)]);
    }
    tmp_s[ry * SW + rx] = m;
  }
  __syncthreads();
  constexpr int V_TOT = OH * OW;
  for (int i = tid; i < V_TOT; i += THREADS) {
    const int ry = OFF_Y + i / OW;
    const int rx = OFF_X + i % OW;
    float m = -INFINITY;
    #pragma unroll
    for (int d = -R; d <= R; ++d) {
      m = fmaxf(m, tmp_s[(ry + d) * SW + rx]);
    }
    out_s[ry * SW + rx] = m;
  }
  __syncthreads();
}

// Separable 1D horizontal + vertical OR of a [SH, SW] uint8 mask tile.
template <int R, int SH, int SW, int OH, int OW, int OFF_Y, int OFF_X>
__device__ __forceinline__ void sep_or_2d(
    const uint8_t* __restrict__ in_m,
    uint8_t* __restrict__ tmp_m,
    uint8_t* __restrict__ out_m,
    int tid) {
  constexpr int HY0 = OFF_Y - R;
  constexpr int H_ROWS = OH + 2 * R;
  constexpr int H_TOT = H_ROWS * OW;
  for (int i = tid; i < H_TOT; i += THREADS) {
    const int ry = HY0 + i / OW;
    const int rx = OFF_X + i % OW;
    uint8_t acc = 0;
    #pragma unroll
    for (int d = -R; d <= R; ++d) {
      acc |= in_m[ry * SW + (rx + d)];
    }
    tmp_m[ry * SW + rx] = acc;
  }
  __syncthreads();
  constexpr int V_TOT = OH * OW;
  for (int i = tid; i < V_TOT; i += THREADS) {
    const int ry = OFF_Y + i / OW;
    const int rx = OFF_X + i % OW;
    uint8_t acc = 0;
    #pragma unroll
    for (int d = -R; d <= R; ++d) {
      acc |= tmp_m[(ry + d) * SW + rx];
    }
    out_m[ry * SW + rx] = acc;
  }
  __syncthreads();
}

// Store the tile, applying the border (-1) and, when ``DETECT``, appending the packed ``y * W + x`` of every pixel
// above ``threshold``. Hits land in smem first (one private region per warp, so no global atomic per warp) and are
// flushed to this plane's compacted range with a single atomic for the whole block.
// ``TH_ * TW_`` must be a multiple of ``THREADS`` so each warp's smem slice holds exactly the pixels it owns.
template <int TH_, int TW_, int SW, int HALO, bool DETECT>
__device__ __forceinline__ void nms_store(
    const float* __restrict__ s_sc,
    const float* __restrict__ s_buf,
    const uint8_t* __restrict__ s_m,
    const uint8_t* __restrict__ s_supp,
    float* __restrict__ dst,
    int* __restrict__ dst_idx,
    int* __restrict__ count_out,
    int oy0,
    int ox0,
    int H,
    int W,
    float threshold,
    int border,
    int tid,
    int b) {
  constexpr int CAPW = TH_ * TW_ / NWARP;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  extern __shared__ int s_cap[];  // [NWARP] counters then [NWARP + 1] offsets then [TH_ * TW_] packed hits
  int* s_cnt = s_cap;
  int* s_off = s_cap + NWARP;
  int* s_hit = s_cap + 2 * NWARP + 1;
  if (DETECT) {
    if (tid < NWARP) {
      s_cnt[tid] = 0;
    }
    __syncthreads();
  }

  for (int i = tid; i < TH_ * TW_; i += THREADS) {
    const int ly = i / TW_, lx = i % TW_;
    const int gy = oy0 + ly, gx = ox0 + lx;
    const bool in_img = gy < H && gx < W;
    const int idx = (HALO + ly) * SW + (HALO + lx);
    const bool keep = s_m[idx] || (!s_supp[idx] && s_sc[idx] == s_buf[idx]);
    const bool bord = border > 0 && (gy < border || gx < border || gy >= H - border || gx >= W - border);
    const float v = bord ? -1.f : (keep ? s_sc[idx] : 0.f);
    if (in_img) {
      dst[static_cast<int64_t>(gy) * W + gx] = v;
    }
    // The map value, not the NMS mask, is what the threshold applies to: a suppressed pixel is a ``0`` hit when
    // ``threshold < 0``, exactly like ``torch.where(max_mask, scores, zeros) > threshold``.
    if (DETECT && in_img && v > threshold) {
      s_hit[warp * CAPW + atomicAdd(&s_cnt[warp], 1)] = gy * W + gx;
    }
  }
  if (!DETECT) {
    return;
  }

  __syncthreads();
  if (tid == 0) {
    int total = 0;
    #pragma unroll
    for (int w = 0; w < NWARP; ++w) {
      s_off[w] = total;
      total += s_cnt[w];
    }
    s_off[NWARP] = total ? atomicAdd(count_out + b, total) : -1;
  }
  __syncthreads();
  const int base = s_off[NWARP];
  if (base < 0) {
    return;
  }
  for (int j = lane; j < s_cnt[warp]; j += 32) {
    dst_idx[base + s_off[warp] + j] = s_hit[warp * CAPW + j];
  }
}

// Single-pass kernel for R=2 (halo 5*2 = 10 -> 52 x 52 tile).
template <bool DETECT>
__global__ void __launch_bounds__(THREADS)
simple_nms_r2_kernel(
    const float* __restrict__ scores,
    float* __restrict__ out,
    int* __restrict__ idx_out,
    int* __restrict__ count_out,
    int H,
    int W,
    float threshold,
    int border) {
  constexpr int R = 2;
  constexpr int HALO = 10;
  constexpr int SH = T + 2 * HALO;  // 52
  constexpr int SW = T + 2 * HALO;  // 52
  constexpr int N = SH * SW;

  __shared__ float s_sc[N];
  __shared__ float s_buf[N];
  __shared__ float s_tmp[N];
  __shared__ uint8_t s_m[N];
  __shared__ uint8_t s_mt[N];
  __shared__ uint8_t s_supp[N];

  const int tid = threadIdx.x;
  const int b = blockIdx.z;
  const int oy0 = blockIdx.y * T;
  const int ox0 = blockIdx.x * T;
  const int64_t plane = static_cast<int64_t>(H) * W;
  const float* src = scores + static_cast<int64_t>(b) * plane;

  for (int i = tid; i < N; i += THREADS) {
    const int ry = i / SW, rx = i % SW;
    const int gy = oy0 - HALO + ry, gx = ox0 - HALO + rx;
    const bool ok = (gy >= 0 && gy < H && gx >= 0 && gx < W);
    s_sc[i] = ok ? src[static_cast<int64_t>(gy) * W + gx] : -INFINITY;
    s_m[i] = 0;
  }
  __syncthreads();

  // Round 0: max0 over [R .. SH-R) x [R .. SW-R)
  sep_max_2d<R, SH, SW, SH - 2 * R, SW - 2 * R, R, R>(s_sc, s_tmp, s_buf, tid);
  for (int i = tid; i < (SH - 2 * R) * (SW - 2 * R); i += THREADS) {
    const int ry = R + i / (SW - 2 * R), rx = R + i % (SW - 2 * R);
    const int gy = oy0 - HALO + ry, gx = ox0 - HALO + rx;
    const int idx = ry * SW + rx;
    s_m[idx] = (gy >= 0 && gy < H && gx >= 0 && gx < W && s_sc[idx] == s_buf[idx]) ? 1 : 0;
  }
  __syncthreads();

  // Round 1: supp1 over [2R .. SH-2R), s1 -> s_buf, max_pool(s1) -> s_buf over [3R .. SH-3R)
  sep_or_2d<R, SH, SW, SH - 4 * R, SW - 4 * R, 2 * R, 2 * R>(s_m, s_mt, s_supp, tid);
  for (int i = tid; i < (SH - 4 * R) * (SW - 4 * R); i += THREADS) {
    const int ry = 2 * R + i / (SW - 4 * R), rx = 2 * R + i % (SW - 4 * R);
    const int gy = oy0 - HALO + ry, gx = ox0 - HALO + rx;
    const int idx = ry * SW + rx;
    const bool ok = (gy >= 0 && gy < H && gx >= 0 && gx < W);
    s_buf[idx] = ok ? (s_supp[idx] ? 0.f : s_sc[idx]) : -INFINITY;
  }
  __syncthreads();
  sep_max_2d<R, SH, SW, SH - 6 * R, SW - 6 * R, 3 * R, 3 * R>(s_buf, s_tmp, s_buf, tid);
  for (int i = tid; i < (SH - 6 * R) * (SW - 6 * R); i += THREADS) {
    const int ry = 3 * R + i / (SW - 6 * R), rx = 3 * R + i % (SW - 6 * R);
    const int gy = oy0 - HALO + ry, gx = ox0 - HALO + rx;
    const int idx = ry * SW + rx;
    if (gy >= 0 && gy < H && gx >= 0 && gx < W && !s_supp[idx] && s_sc[idx] == s_buf[idx]) {
      s_m[idx] = 1;
    }
  }
  __syncthreads();

  // Round 2: supp2 over [4R .. SH-4R), s2 -> s_buf, max_pool(s2) -> s_buf over [5R .. SH-5R) = output [T, T]
  sep_or_2d<R, SH, SW, SH - 8 * R, SW - 8 * R, 4 * R, 4 * R>(s_m, s_mt, s_supp, tid);
  for (int i = tid; i < (SH - 8 * R) * (SW - 8 * R); i += THREADS) {
    const int ry = 4 * R + i / (SW - 8 * R), rx = 4 * R + i % (SW - 8 * R);
    const int gy = oy0 - HALO + ry, gx = ox0 - HALO + rx;
    const int idx = ry * SW + rx;
    const bool ok = (gy >= 0 && gy < H && gx >= 0 && gx < W);
    s_buf[idx] = ok ? (s_supp[idx] ? 0.f : s_sc[idx]) : -INFINITY;
  }
  __syncthreads();
  sep_max_2d<R, SH, SW, T, T, HALO, HALO>(s_buf, s_tmp, s_buf, tid);

  const int64_t base = static_cast<int64_t>(b) * plane;
  nms_store<T, T, SW, HALO, DETECT>(
      s_sc, s_buf, s_m, s_supp, out + base, DETECT ? idx_out + base : nullptr, count_out, oy0, ox0, H, W,
      threshold, border, tid, b);
}

// Pass 1 for R=4: rounds 0 + 1 (halo 3*4 = 12 -> 56 x 56 tile) -> uint8 max1.
__global__ void __launch_bounds__(THREADS)
simple_nms_r4_pass1_kernel(const float* __restrict__ scores, uint8_t* __restrict__ max1_out, int H, int W) {
  constexpr int R = 4;
  constexpr int HALO = 12;
  constexpr int SH = T + 2 * HALO;  // 56
  constexpr int SW = T + 2 * HALO;  // 56
  constexpr int N = SH * SW;

  __shared__ float s_sc[N];
  __shared__ float s_buf[N];
  __shared__ float s_tmp[N];
  __shared__ uint8_t s_m[N];
  __shared__ uint8_t s_mt[N];
  __shared__ uint8_t s_supp[N];

  const int tid = threadIdx.x;
  const int b = blockIdx.z;
  const int oy0 = blockIdx.y * T;
  const int ox0 = blockIdx.x * T;
  const int64_t plane = static_cast<int64_t>(H) * W;
  const float* src = scores + static_cast<int64_t>(b) * plane;

  for (int i = tid; i < N; i += THREADS) {
    const int ry = i / SW, rx = i % SW;
    const int gy = oy0 - HALO + ry, gx = ox0 - HALO + rx;
    const bool ok = (gy >= 0 && gy < H && gx >= 0 && gx < W);
    s_sc[i] = ok ? src[static_cast<int64_t>(gy) * W + gx] : -INFINITY;
    s_m[i] = 0;
  }
  __syncthreads();

  // Round 0: max0 over [R .. SH-R)
  sep_max_2d<R, SH, SW, SH - 2 * R, SW - 2 * R, R, R>(s_sc, s_tmp, s_buf, tid);
  for (int i = tid; i < (SH - 2 * R) * (SW - 2 * R); i += THREADS) {
    const int ry = R + i / (SW - 2 * R), rx = R + i % (SW - 2 * R);
    const int gy = oy0 - HALO + ry, gx = ox0 - HALO + rx;
    const int idx = ry * SW + rx;
    s_m[idx] = (gy >= 0 && gy < H && gx >= 0 && gx < W && s_sc[idx] == s_buf[idx]) ? 1 : 0;
  }
  __syncthreads();

  // Round 1: supp1 over [2R .. SH-2R), s1 -> s_buf, max_pool(s1) -> s_buf over [3R .. SH-3R) = [T, T]
  sep_or_2d<R, SH, SW, SH - 4 * R, SW - 4 * R, 2 * R, 2 * R>(s_m, s_mt, s_supp, tid);
  for (int i = tid; i < (SH - 4 * R) * (SW - 4 * R); i += THREADS) {
    const int ry = 2 * R + i / (SW - 4 * R), rx = 2 * R + i % (SW - 4 * R);
    const int gy = oy0 - HALO + ry, gx = ox0 - HALO + rx;
    const int idx = ry * SW + rx;
    const bool ok = (gy >= 0 && gy < H && gx >= 0 && gx < W);
    s_buf[idx] = ok ? (s_supp[idx] ? 0.f : s_sc[idx]) : -INFINITY;
  }
  __syncthreads();
  sep_max_2d<R, SH, SW, T, T, HALO, HALO>(s_buf, s_tmp, s_buf, tid);

  uint8_t* dst = max1_out + static_cast<int64_t>(b) * plane;
  for (int i = tid; i < T * T; i += THREADS) {
    const int ly = i / T, lx = i % T;
    const int gy = oy0 + ly, gx = ox0 + lx;
    if (gy < H && gx < W) {
      const int idx = (HALO + ly) * SW + (HALO + lx);
      dst[static_cast<int64_t>(gy) * W + gx] = (s_m[idx] || (!s_supp[idx] && s_sc[idx] == s_buf[idx])) ? 1 : 0;
    }
  }
}

// Pass 2 for R=4: round 2 (halo 2*4 = 8 -> 48 x 48 tile) -> out (+ compacted hits).
template <bool DETECT>
__global__ void __launch_bounds__(THREADS)
simple_nms_r4_pass2_kernel(
    const float* __restrict__ scores,
    const uint8_t* __restrict__ max1_in,
    float* __restrict__ out,
    int* __restrict__ idx_out,
    int* __restrict__ count_out,
    int H,
    int W,
    float threshold,
    int border) {
  constexpr int R = 4;
  constexpr int HALO = 8;
  constexpr int SH = T + 2 * HALO;  // 48
  constexpr int SW = T + 2 * HALO;  // 48
  constexpr int N = SH * SW;

  __shared__ float s_sc[N];
  __shared__ float s_buf[N];
  __shared__ float s_tmp[N];
  __shared__ uint8_t s_m[N];
  __shared__ uint8_t s_mt[N];
  __shared__ uint8_t s_supp[N];

  const int tid = threadIdx.x;
  const int b = blockIdx.z;
  const int oy0 = blockIdx.y * T;
  const int ox0 = blockIdx.x * T;
  const int64_t plane = static_cast<int64_t>(H) * W;
  const float* src = scores + static_cast<int64_t>(b) * plane;
  const uint8_t* m1 = max1_in + static_cast<int64_t>(b) * plane;

  for (int i = tid; i < N; i += THREADS) {
    const int ry = i / SW, rx = i % SW;
    const int gy = oy0 - HALO + ry, gx = ox0 - HALO + rx;
    const bool ok = (gy >= 0 && gy < H && gx >= 0 && gx < W);
    const int64_t off = static_cast<int64_t>(gy) * W + gx;
    s_sc[i] = ok ? src[off] : -INFINITY;
    s_m[i] = ok ? m1[off] : 0;
  }
  __syncthreads();

  sep_or_2d<R, SH, SW, SH - 2 * R, SW - 2 * R, R, R>(s_m, s_mt, s_supp, tid);
  for (int i = tid; i < (SH - 2 * R) * (SW - 2 * R); i += THREADS) {
    const int ry = R + i / (SW - 2 * R), rx = R + i % (SW - 2 * R);
    const int gy = oy0 - HALO + ry, gx = ox0 - HALO + rx;
    const int idx = ry * SW + rx;
    const bool ok = (gy >= 0 && gy < H && gx >= 0 && gx < W);
    s_buf[idx] = ok ? (s_supp[idx] ? 0.f : s_sc[idx]) : -INFINITY;
  }
  __syncthreads();
  sep_max_2d<R, SH, SW, T, T, HALO, HALO>(s_buf, s_tmp, s_buf, tid);

  const int64_t base = static_cast<int64_t>(b) * plane;
  nms_store<T, T, SW, HALO, DETECT>(
      s_sc, s_buf, s_m, s_supp, out + base, DETECT ? idx_out + base : nullptr, count_out, oy0, ox0, H, W,
      threshold, border, tid, b);
}

// ``idx_out`` (int32, ``B * H * W``) and ``count_out`` (int32, ``B`` zeroed by the caller) enable the thresholded
// compaction: hits are appended per plane in block-major order and ``count_out[b]`` receives the hit count.
extern "C" int launch_simple_nms(
    const void* scores, void* scratch_u8, void* out, void* idx_out, void* count_out, int B, int H, int W, int radius,
    float threshold, int border, void* stream) {
  const bool detect = idx_out != nullptr;
  if (detect && count_out == nullptr) {
    return -2;
  }
  dim3 grid((W + T - 1) / T, (H + T - 1) / T, B);
  auto s = reinterpret_cast<cudaStream_t>(stream);
  const float* sc = static_cast<const float*>(scores);
  float* dst = static_cast<float*>(out);
  int* idx = static_cast<int*>(idx_out);
  int* cnt = static_cast<int*>(count_out);
  constexpr int CARRY = 2 * NWARP + 1 + T * T;  // smem_hits: per-warp counters, offsets, packed hits
  if (radius == 2) {
    if (detect) {
      simple_nms_r2_kernel<true><<<grid, THREADS, CARRY * sizeof(int), s>>>(sc, dst, idx, cnt, H, W, threshold, border);
    } else {
      simple_nms_r2_kernel<false><<<grid, THREADS, 0, s>>>(sc, dst, nullptr, nullptr, H, W, threshold, border);
    }
  } else if (radius == 4) {
    simple_nms_r4_pass1_kernel<<<grid, THREADS, 0, s>>>(sc, static_cast<uint8_t*>(scratch_u8), H, W);
    if (detect) {
      simple_nms_r4_pass2_kernel<true><<<grid, THREADS, CARRY * sizeof(int), s>>>(
          sc, static_cast<const uint8_t*>(scratch_u8), dst, idx, cnt, H, W, threshold, border);
    } else {
      simple_nms_r4_pass2_kernel<false><<<grid, THREADS, 0, s>>>(
          sc, static_cast<const uint8_t*>(scratch_u8), dst, nullptr, nullptr, H, W, threshold, border);
    }
  } else {
    return -1;
  }
  return static_cast<int>(cudaGetLastError());
}
