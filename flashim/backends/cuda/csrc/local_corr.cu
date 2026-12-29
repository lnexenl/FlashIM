// Sub-warp float4 2D-tiled local correlation kernel for channels-last FP32 feature maps (C % 4 == 0).
// Eliminates power-of-two channel padding (e.g. C=192 -> 256, C=48 -> 64 in Triton), achieves 100%
// coalesced 16-byte __ldg loads with zero register spills, and distributes tap accumulators across
// sub-warp lanes so all tap state stays in scalar registers (zero local-memory spills).
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

// Fast path when TAPS <= SUBWARP (covers all RoMaV2 shapes: C=192 r=3 TAPS=7<=16, C=48 r=1 TAPS=3<=4,
// and RoMa v1: C=256 r=2 TAPS=5<=16, C=512 r=3/7 TAPS=7/15<=32).
// Lane t (t < TAPS) owns frac_x[t], lower[t], upper[t] in 3 scalar registers (zero local arrays!).
template <int SUBWARP, int VECS, int R>
__global__ void local_corr_lane_dist_kernel(
    const float* __restrict__ f0,       // [B, H, W, C] contiguous
    const float* __restrict__ f1,       // [B, H, W, C] contiguous
    const float* __restrict__ warp,     // [B, H, W, 2] contiguous
    const float* __restrict__ window,   // [(2R+1)^2, 2] contiguous
    float* __restrict__ out,            // [B, (2R+1)^2, H, W] contiguous
    int B, int H, int W, int C, float scale,
    int tile_x, int tile_y) {
  constexpr int TAPS = 2 * R + 1;
  constexpr int SPAN = 2 * R + 2;

  const int pix_in_cta = threadIdx.x / SUBWARP;
  const int lane = threadIdx.x & (SUBWARP - 1);

  const int lx = pix_in_cta % tile_x;
  const int ly = pix_in_cta / tile_x;

  const int tiles_x = (W + tile_x - 1) / tile_x;
  const int tiles_y = (H + tile_y - 1) / tile_y;
  const int bx_idx = blockIdx.x % tiles_x;
  const int by_idx = (blockIdx.x / tiles_x) % tiles_y;
  const int b = blockIdx.x / (tiles_x * tiles_y);

  const int x = bx_idx * tile_x + lx;
  const int y = by_idx * tile_y + ly;
  if (b >= B || y >= H || x >= W) return;

  const int nvec = C >> 2;
  const int64_t hw = static_cast<int64_t>(H) * W;
  const int64_t pix = static_cast<int64_t>(y) * W + x;
  const int64_t f0_off = (static_cast<int64_t>(b) * hw + pix) * nvec;
  const float4* f0_v = reinterpret_cast<const float4*>(f0) + f0_off;
  const float4* f1_b = reinterpret_cast<const float4*>(f1) + static_cast<int64_t>(b) * hw * nvec;

  // Load f0 into registers once and pre-scale by 1/sqrt(C).
  float4 r0[VECS];
  #pragma unroll
  for (int k = 0; k < VECS; ++k) {
    const int vi = lane + k * SUBWARP;
    if (vi < nvec) {
      float4 v = __ldg(f0_v + vi);
      r0[k] = make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
    } else {
      r0[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
  }

  const int64_t w_off = (static_cast<int64_t>(b) * hw + pix) * 2;
  const float2 wp = __ldg(reinterpret_cast<const float2*>(warp + w_off));
  const float wx = wp.x;
  const float wy = wp.y;

  const float x0f = floorf(((wx + 1.0f) * W - 1.0f) * 0.5f);
  const float y0f = floorf(((wy + 1.0f) * H - 1.0f) * 0.5f);
  const int x0 = static_cast<int>(x0f);
  const int y0 = static_cast<int>(y0f);

  // Each lane < TAPS owns one tap column's frac_x and one tap row's frac_y (zero local arrays!).
  float my_fx = 0.0f;
  float my_fy = 0.0f;
  if (lane < TAPS) {
    const float ox = __ldg(window + lane * 2);
    const float oy = __ldg(window + lane * (2 * TAPS) + 1);
    const float shift = static_cast<float>(lane - R);
    my_fx = ((wx + ox + 1.0f) * W - 1.0f) * 0.5f - (x0f + shift);
    my_fy = ((wy + oy + 1.0f) * H - 1.0f) * 0.5f - (y0f + shift);
  }
  const float my_1m_fx = 1.0f - my_fx;
  float lower_t = 0.0f;

  float* out_base = out + static_cast<int64_t>(b) * (TAPS * TAPS) * hw + pix;
  const int subwarp_base = (threadIdx.x & 31) & ~(SUBWARP - 1);

  for (int v = 0; v < SPAN; ++v) {
    float upper_t = 0.0f;
    // Broadcast frac_y[v] and frac_y[v-1] from their owning lanes within the sub-warp.
    const float fy_v = __shfl_sync(0xFFFFFFFFu, my_fy, subwarp_base + (v < TAPS ? v : 0));
    const float fy_vm1 = __shfl_sync(0xFFFFFFFFu, my_fy, subwarp_base + (v >= 1 ? v - 1 : 0));
    const float wy_top = (v < TAPS) ? (1.0f - fy_v) : 0.0f;
    const float wy_bot = (v >= 1) ? fy_vm1 : 0.0f;

    const int cy = y0 + (v - R);
    const bool in_y = (cy >= 0 && cy < H);
    const float4* f1_row = f1_b + static_cast<int64_t>(cy) * W * nvec;

    for (int u = 0; u < SPAN; ++u) {
      const int cx = x0 + (u - R);
      float dot = 0.0f;
      if (in_y && cx >= 0 && cx < W) {
        const float4* f1_v = f1_row + static_cast<int64_t>(cx) * nvec;
        #pragma unroll
        for (int k = 0; k < VECS; ++k) {
          const int vi = lane + k * SUBWARP;
          if (vi < nvec) {
            float4 v1 = __ldg(f1_v + vi);
            dot += r0[k].x * v1.x + r0[k].y * v1.y + r0[k].z * v1.z + r0[k].w * v1.w;
          }
        }
      }

      // Sub-warp all-reduce: every lane gets the exact same dot product!
      #pragma unroll
      for (int off = SUBWARP >> 1; off >= 1; off >>= 1) {
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
      }

      // Lane u gets (1 - frac_x[u]) * dot; lane u-1 gets frac_x[u-1] * dot. Zero array indexing!
      float hx = 0.0f;
      if (lane == u) hx = my_1m_fx * dot;
      else if (lane == u - 1) hx = my_fx * dot;
      upper_t += hx * wy_top;
      lower_t += hx * wy_bot;
    }

    if (v >= 1 && lane < TAPS) {
      out_base[static_cast<int64_t>((v - 1) * TAPS + lane) * hw] = lower_t;
    }
    lower_t = upper_t;
  }
}

// General fallback when TAPS > SUBWARP (e.g., C <= 64 with large R >= 2).
template <int SUBWARP, int VECS, int R>
__global__ void local_corr_lane0_kernel(
    const float* __restrict__ f0,
    const float* __restrict__ f1,
    const float* __restrict__ warp,
    const float* __restrict__ window,
    float* __restrict__ out,
    int B, int H, int W, int C, float scale,
    int tile_x, int tile_y) {
  constexpr int TAPS = 2 * R + 1;
  constexpr int SPAN = 2 * R + 2;

  const int pix_in_cta = threadIdx.x / SUBWARP;
  const int lane = threadIdx.x & (SUBWARP - 1);

  const int lx = pix_in_cta % tile_x;
  const int ly = pix_in_cta / tile_x;

  const int tiles_x = (W + tile_x - 1) / tile_x;
  const int tiles_y = (H + tile_y - 1) / tile_y;
  const int bx_idx = blockIdx.x % tiles_x;
  const int by_idx = (blockIdx.x / tiles_x) % tiles_y;
  const int b = blockIdx.x / (tiles_x * tiles_y);

  const int x = bx_idx * tile_x + lx;
  const int y = by_idx * tile_y + ly;
  if (b >= B || y >= H || x >= W) return;

  const int nvec = C >> 2;
  const int64_t hw = static_cast<int64_t>(H) * W;
  const int64_t pix = static_cast<int64_t>(y) * W + x;
  const float4* f0_v = reinterpret_cast<const float4*>(f0) + (static_cast<int64_t>(b) * hw + pix) * nvec;
  const float4* f1_b = reinterpret_cast<const float4*>(f1) + static_cast<int64_t>(b) * hw * nvec;

  float4 r0[VECS];
  #pragma unroll
  for (int k = 0; k < VECS; ++k) {
    const int vi = lane + k * SUBWARP;
    if (vi < nvec) {
      float4 v = __ldg(f0_v + vi);
      r0[k] = make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
    } else {
      r0[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
  }

  const float2 wp = __ldg(reinterpret_cast<const float2*>(warp + (static_cast<int64_t>(b) * hw + pix) * 2));
  const float wx = wp.x;
  const float wy = wp.y;
  const float x0f = floorf(((wx + 1.0f) * W - 1.0f) * 0.5f);
  const float y0f = floorf(((wy + 1.0f) * H - 1.0f) * 0.5f);
  const int x0 = static_cast<int>(x0f);
  const int y0 = static_cast<int>(y0f);

  float frac_x[TAPS];
  float frac_y[TAPS];
  if (lane == 0) {
    #pragma unroll
    for (int t = 0; t < TAPS; ++t) {
      const float ox = __ldg(window + t * 2);
      const float oy = __ldg(window + t * (2 * TAPS) + 1);
      const float shift = static_cast<float>(t - R);
      frac_x[t] = ((wx + ox + 1.0f) * W - 1.0f) * 0.5f - (x0f + shift);
      frac_y[t] = ((wy + oy + 1.0f) * H - 1.0f) * 0.5f - (y0f + shift);
    }
  }

  float lower[TAPS];
  if (lane == 0) {
    #pragma unroll
    for (int t = 0; t < TAPS; ++t) lower[t] = 0.0f;
  }

  float* out_base = out + static_cast<int64_t>(b) * (TAPS * TAPS) * hw + pix;

  for (int v = 0; v < SPAN; ++v) {
    float upper[TAPS];
    float wy_top = 0.0f;
    float wy_bot = 0.0f;
    if (lane == 0) {
      #pragma unroll
      for (int t = 0; t < TAPS; ++t) upper[t] = 0.0f;
      if (v < TAPS) wy_top = 1.0f - frac_y[v];
      if (v >= 1) wy_bot = frac_y[v - 1];
    }

    const int cy = y0 + (v - R);
    const bool in_y = (cy >= 0 && cy < H);
    const float4* f1_row = f1_b + static_cast<int64_t>(cy) * W * nvec;

    for (int u = 0; u < SPAN; ++u) {
      const int cx = x0 + (u - R);
      float dot = 0.0f;
      if (in_y && cx >= 0 && cx < W) {
        const float4* f1_v = f1_row + static_cast<int64_t>(cx) * nvec;
        #pragma unroll
        for (int k = 0; k < VECS; ++k) {
          const int vi = lane + k * SUBWARP;
          if (vi < nvec) {
            float4 v1 = __ldg(f1_v + vi);
            dot += r0[k].x * v1.x + r0[k].y * v1.y + r0[k].z * v1.z + r0[k].w * v1.w;
          }
        }
      }
      #pragma unroll
      for (int off = SUBWARP >> 1; off >= 1; off >>= 1) {
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
      }
      if (lane == 0) {
        if (u < TAPS) {
          const float hx = (1.0f - frac_x[u]) * dot;
          if (v < TAPS) upper[u] += hx * wy_top;
          if (v >= 1) lower[u] += hx * wy_bot;
        }
        if (u >= 1) {
          const float hx = frac_x[u - 1] * dot;
          if (v < TAPS) upper[u - 1] += hx * wy_top;
          if (v >= 1) lower[u - 1] += hx * wy_bot;
        }
      }
    }

    if (lane == 0) {
      if (v >= 1) {
        float* row_out = out_base + static_cast<int64_t>(v - 1) * TAPS * hw;
        #pragma unroll
        for (int t = 0; t < TAPS; ++t) row_out[static_cast<int64_t>(t) * hw] = lower[t];
      }
      #pragma unroll
      for (int t = 0; t < TAPS; ++t) lower[t] = upper[t];
    }
  }
}

template <int SUBWARP, int VECS, int R>
void launch_one(
    const float* f0, const float* f1, const float* warp, const float* window, float* out,
    int B, int H, int W, int C, float scale, int grid, int TPB, int tile_x, int tile_y, cudaStream_t s) {
  if constexpr (2 * R + 1 <= SUBWARP) {
    local_corr_lane_dist_kernel<SUBWARP, VECS, R><<<grid, TPB, 0, s>>>(
        f0, f1, warp, window, out, B, H, W, C, scale, tile_x, tile_y);
  } else {
    local_corr_lane0_kernel<SUBWARP, VECS, R><<<grid, TPB, 0, s>>>(
        f0, f1, warp, window, out, B, H, W, C, scale, tile_x, tile_y);
  }
}

template <int SUBWARP, int VECS>
int dispatch_radius(
    const float* f0, const float* f1, const float* warp, const float* window, float* out,
    int B, int H, int W, int C, int R, float scale, cudaStream_t s) {
  constexpr int TPB = 256;
  constexpr int PIX_PER_CTA = TPB / SUBWARP;
  int tile_x, tile_y;
  if constexpr (PIX_PER_CTA == 64) {
    tile_x = 8; tile_y = 8;
  } else if constexpr (PIX_PER_CTA == 32) {
    tile_x = 8; tile_y = 4;
  } else if constexpr (PIX_PER_CTA == 16) {
    tile_x = 4; tile_y = 4;
  } else {
    tile_x = 4; tile_y = 2;
  }
  const int tiles_x = (W + tile_x - 1) / tile_x;
  const int tiles_y = (H + tile_y - 1) / tile_y;
  const int grid = B * tiles_x * tiles_y;

  switch (R) {
    case 0: launch_one<SUBWARP, VECS, 0>(f0, f1, warp, window, out, B, H, W, C, scale, grid, TPB, tile_x, tile_y, s); break;
    case 1: launch_one<SUBWARP, VECS, 1>(f0, f1, warp, window, out, B, H, W, C, scale, grid, TPB, tile_x, tile_y, s); break;
    case 2: launch_one<SUBWARP, VECS, 2>(f0, f1, warp, window, out, B, H, W, C, scale, grid, TPB, tile_x, tile_y, s); break;
    case 3: launch_one<SUBWARP, VECS, 3>(f0, f1, warp, window, out, B, H, W, C, scale, grid, TPB, tile_x, tile_y, s); break;
    case 4: launch_one<SUBWARP, VECS, 4>(f0, f1, warp, window, out, B, H, W, C, scale, grid, TPB, tile_x, tile_y, s); break;
    case 5: launch_one<SUBWARP, VECS, 5>(f0, f1, warp, window, out, B, H, W, C, scale, grid, TPB, tile_x, tile_y, s); break;
    case 6: launch_one<SUBWARP, VECS, 6>(f0, f1, warp, window, out, B, H, W, C, scale, grid, TPB, tile_x, tile_y, s); break;
    case 7: launch_one<SUBWARP, VECS, 7>(f0, f1, warp, window, out, B, H, W, C, scale, grid, TPB, tile_x, tile_y, s); break;
    default: return -1;
  }
  return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" int launch_local_corr(
    const void* f0, const void* f1, const void* warp, const void* window, void* out,
    int B, int H, int W, int C, int R, void* stream) {
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  const float scale = 1.0f / sqrtf(static_cast<float>(C));
  const auto* pf0 = static_cast<const float*>(f0);
  const auto* pf1 = static_cast<const float*>(f1);
  const auto* pw = static_cast<const float*>(warp);
  const auto* pwin = static_cast<const float*>(window);
  auto* pout = static_cast<float*>(out);

  if (C <= 48) {
    return dispatch_radius<4, 3>(pf0, pf1, pw, pwin, pout, B, H, W, C, R, scale, s);
  } else if (C <= 64) {
    return dispatch_radius<4, 4>(pf0, pf1, pw, pwin, pout, B, H, W, C, R, scale, s);
  } else if (C <= 128) {
    return dispatch_radius<8, 4>(pf0, pf1, pw, pwin, pout, B, H, W, C, R, scale, s);
  } else if (C <= 192) {
    return dispatch_radius<16, 3>(pf0, pf1, pw, pwin, pout, B, H, W, C, R, scale, s);
  } else if (C <= 256) {
    return dispatch_radius<16, 4>(pf0, pf1, pw, pwin, pout, B, H, W, C, R, scale, s);
  } else if (C <= 512) {
    return dispatch_radius<32, 4>(pf0, pf1, pw, pwin, pout, B, H, W, C, R, scale, s);
  }
  return -1;
}
