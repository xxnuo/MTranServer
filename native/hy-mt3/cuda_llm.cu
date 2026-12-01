#include "gpu_protocol.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <list>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#define CUDA_CHECK(call)                                                               \
  do {                                                                                 \
    cudaError_t err__ = (call);                                                        \
    if (err__ != cudaSuccess) {                                                        \
      throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err__)); \
    }                                                                                  \
  } while (0)

namespace {

using namespace mtran::hy_mt3::gpu;

__device__ __forceinline__ int dp4aInstr(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  return __dp4a(a, b, c);
#else
  const int8_t* pa = reinterpret_cast<const int8_t*>(&a);
  const int8_t* pb = reinterpret_cast<const int8_t*>(&b);
  return c + pa[0] * pb[0] + pa[1] * pb[1] + pa[2] * pb[2] + pa[3] * pb[3];
#endif
}

template <bool Fp16Scales>
__device__ __forceinline__ float readDevScale(const void* scales, std::size_t idx) {
  if constexpr (Fp16Scales) {
    return __half2float(reinterpret_cast<const __half*>(scales)[idx]);
  } else {
    return reinterpret_cast<const float*>(scales)[idx];
  }
}

// --- Embedding & Norm Kernels ---

__global__ void gatherEmbQ4Kernel(
    const std::uint8_t* __restrict__ emb_q4,
    const float* __restrict__ emb_scales,
    const std::int32_t* __restrict__ input_ids,
    int H,
    int V,
    int M,
    float* __restrict__ out) {
  const int m = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M || d >= H) return;
  const int tok = input_ids[m];
  if (tok < 0 || tok >= V) {
    out[static_cast<std::size_t>(m) * H + d] = 0.0f;
    return;
  }
  const int nb = H >> 6;
  const int blk = d >> 6;
  const int in_blk = d & 63;
  const std::uint8_t byte_val = emb_q4[static_cast<std::size_t>(tok) * (H >> 1) + (blk << 5) + (in_blk >> 1)];
  const int nib = (in_blk & 1) ? (byte_val >> 4) : (byte_val & 0x0F);
  const float sc = emb_scales[static_cast<std::size_t>(tok) * nb + blk];
  out[static_cast<std::size_t>(m) * H + d] = static_cast<float>(nib - 8) * sc;
}

__global__ void rmsNormKernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    int H,
    float eps,
    float* __restrict__ out) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const float* xs = x + static_cast<std::size_t>(m) * H;
  float* os = out + static_cast<std::size_t>(m) * H;

  float sq = 0.0f;
  for (int i = tid; i < H; i += blockDim.x) {
    const float v = xs[i];
    sq += v * v;
  }
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
  __shared__ float warp_sums[8];
  const int wid = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) warp_sums[wid] = sq;
  __syncthreads();
  if (tid < 8) {
    float v = (tid < (blockDim.x >> 5)) ? warp_sums[tid] : 0.0f;
    for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFu, v, off);
    if (tid == 0) warp_sums[0] = rsqrtf(v / static_cast<float>(H) + eps);
  }
  __syncthreads();
  const float inv = warp_sums[0];
  for (int i = tid; i < H; i += blockDim.x) {
    os[i] = xs[i] * inv * w[i];
  }
}

__global__ void skipRmsNormKernel(
    float* __restrict__ residual,
    const float* __restrict__ branch_out,
    const float* __restrict__ w,
    int H,
    float eps,
    float* __restrict__ normed_out) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  float* rs = residual + static_cast<std::size_t>(m) * H;
  const float* bs = branch_out + static_cast<std::size_t>(m) * H;
  float* ns = normed_out + static_cast<std::size_t>(m) * H;

  float sq = 0.0f;
  for (int i = tid; i < H; i += blockDim.x) {
    const float sum = rs[i] + bs[i];
    rs[i] = sum;
    sq += sum * sum;
  }
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
  __shared__ float warp_sums[8];
  const int wid = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) warp_sums[wid] = sq;
  __syncthreads();
  if (tid < 8) {
    float v = (tid < (blockDim.x >> 5)) ? warp_sums[tid] : 0.0f;
    for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFu, v, off);
    if (tid == 0) warp_sums[0] = rsqrtf(v / static_cast<float>(H) + eps);
  }
  __syncthreads();
  const float inv = warp_sums[0];
  for (int i = tid; i < H; i += blockDim.x) {
    ns[i] = rs[i] * inv * w[i];
  }
}

// --- Q8 Pre-Quantization Kernels for __dp4a ---

// Quantizes x[M, K] into even32/odd32 int8 blocks of 64: 1 warp per (b, m) block64.
__global__ void quantizeQ8EvenOddKernel(
    const float* __restrict__ x,
    int M,
    int K,
    std::int32_t* __restrict__ x_q_eo_words,
    float* __restrict__ x_scales,
    std::int32_t* __restrict__ x_sums8) {
  const int b = blockIdx.x;
  const int m = blockIdx.y;
  const int lane = threadIdx.x;  // 0..31
  const int nb = K >> 6;
  if (b >= nb || m >= M) return;

  const float* xb = x + static_cast<std::size_t>(m) * K + (b << 6);
  const float xe = xb[2 * lane];
  const float xo = xb[2 * lane + 1];
  float mx = fmaxf(fabsf(xe), fabsf(xo));
  for (int off = 16; off > 0; off >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
  }
  const float sc = mx > 0.0f ? (mx / 127.0f) : 1.0f;
  const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;

  const int qe = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, xe * inv)));
  const int qo = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, xo * inv)));
  int sum_q = qe + qo;
  for (int off = 16; off > 0; off >>= 1) {
    sum_q += __shfl_down_sync(0xFFFFFFFFu, sum_q, off);
  }
  if (lane == 0) {
    x_scales[static_cast<std::size_t>(m) * nb + b] = sc;
    x_sums8[static_cast<std::size_t>(m) * nb + b] = 8 * sum_q;
  }

  const int qe_u = qe & 0xFF;
  const int qo_u = qo & 0xFF;
  const int qe1 = __shfl_down_sync(0xFFFFFFFFu, qe_u, 1);
  const int qe2 = __shfl_down_sync(0xFFFFFFFFu, qe_u, 2);
  const int qe3 = __shfl_down_sync(0xFFFFFFFFu, qe_u, 3);
  const int qo1 = __shfl_down_sync(0xFFFFFFFFu, qo_u, 1);
  const int qo2 = __shfl_down_sync(0xFFFFFFFFu, qo_u, 2);
  const int qo3 = __shfl_down_sync(0xFFFFFFFFu, qo_u, 3);

  if ((lane & 3) == 0) {
    const std::size_t word_base = (static_cast<std::size_t>(m) * nb + b) * 16;
    const int w = lane >> 2;
    x_q_eo_words[word_base + w] = qe_u | (qe1 << 8) | (qe2 << 16) | (qe3 << 24);
    x_q_eo_words[word_base + 8 + w] = qo_u | (qo1 << 8) | (qo2 << 16) | (qo3 << 24);
  }
}

// Quantizes x[M, K] into mod4 int8 blocks of 64: [m0(4 words), m1(4), m2(4), m3(4)].
__global__ void quantizeQ8Mod4Kernel(
    const float* __restrict__ x,
    int M,
    int K,
    std::int32_t* __restrict__ x_q_m4_words,
    float* __restrict__ x_scales,
    std::int32_t* __restrict__ x_sums2) {
  const int b = blockIdx.x;
  const int m = blockIdx.y;
  const int lane = threadIdx.x;  // 0..31
  const int nb = K >> 6;
  if (b >= nb || m >= M) return;

  const float* xb = x + static_cast<std::size_t>(m) * K + (b << 6);
  const float x0 = xb[2 * lane];
  const float x1 = xb[2 * lane + 1];
  float mx = fmaxf(fabsf(x0), fabsf(x1));
  for (int off = 16; off > 0; off >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
  }
  const float sc = mx > 0.0f ? (mx / 127.0f) : 1.0f;
  const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;

  const int q0 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, x0 * inv)));
  const int q1 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, x1 * inv)));
  int sum_q = q0 + q1;
  for (int off = 16; off > 0; off >>= 1) {
    sum_q += __shfl_down_sync(0xFFFFFFFFu, sum_q, off);
  }
  if (lane == 0) {
    x_scales[static_cast<std::size_t>(m) * nb + b] = sc;
    x_sums2[static_cast<std::size_t>(m) * nb + b] = 2 * sum_q;
  }

  // Even lanes hold (m0, m1), odd lanes hold (m2, m3).
  const int q0_u = q0 & 0xFF;
  const int q1_u = q1 & 0xFF;
  const int a1 = __shfl_down_sync(0xFFFFFFFFu, q0_u, 2);
  const int a2 = __shfl_down_sync(0xFFFFFFFFu, q0_u, 4);
  const int a3 = __shfl_down_sync(0xFFFFFFFFu, q0_u, 6);
  const int b1 = __shfl_down_sync(0xFFFFFFFFu, q1_u, 2);
  const int b2 = __shfl_down_sync(0xFFFFFFFFu, q1_u, 4);
  const int b3 = __shfl_down_sync(0xFFFFFFFFu, q1_u, 6);

  if ((lane & 6) == 0) {
    const std::size_t word_base = (static_cast<std::size_t>(m) * nb + b) * 16;
    const int w = lane >> 3;  // 0..3
    const int m_pair = lane & 1;  // 0 -> (m0, m1), 1 -> (m2, m3)
    const int word0 = q0_u | (a1 << 8) | (a2 << 16) | (a3 << 24);
    const int word1 = q1_u | (b1 << 8) | (b2 << 16) | (b3 << 24);
    x_q_m4_words[word_base + (m_pair * 8 + 0) + w] = word0;
    x_q_m4_words[word_base + (m_pair * 8 + 4) + w] = word1;
  }
}

// --- Hardware __dp4a Q4 & Q2 GEMV (M == 1, 2 output rows per warp) ---

template <bool Fp16Scales>
__global__ void q4GemvDp4aKernel(
    const float* __restrict__ x,
    const std::uint8_t* __restrict__ w_q4,
    const void* __restrict__ w_scales,
    const float* __restrict__ bias,
    int N,
    int K,
    float* __restrict__ out) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int row0 = blockIdx.x * 16 + warp_id * 2;
  const int row1 = row0 + 1;

  __shared__ std::int32_t sx_even[32 * 8];
  __shared__ std::int32_t sx_odd[32 * 8];
  __shared__ float sx_scale[32];
  __shared__ std::int32_t sx_sum8[32];

  const int nb = K >> 6;
  const std::uint32_t* r0_q = (row0 < N) ? reinterpret_cast<const std::uint32_t*>(w_q4 + static_cast<std::size_t>(row0) * (nb << 5)) : nullptr;
  const std::uint32_t* r1_q = (row1 < N) ? reinterpret_cast<const std::uint32_t*>(w_q4 + static_cast<std::size_t>(row1) * (nb << 5)) : nullptr;

  float acc0 = 0.0f;
  float acc1 = 0.0f;

  for (int k0 = 0; k0 < K; k0 += 2048) {
    const int chunk = min(2048, K - k0);
    const int chunk_blocks = chunk >> 6;
    const int blk_base = k0 >> 6;

    for (int b = warp_id; b < chunk_blocks; b += 8) {
      const float* xb = x + k0 + (b << 6);
      const float xe = xb[2 * lane];
      const float xo = xb[2 * lane + 1];
      float mx = fmaxf(fabsf(xe), fabsf(xo));
      for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
      const float sc = mx > 0.0f ? (mx / 127.0f) : 1.0f;
      const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
      const int qe = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, xe * inv)));
      const int qo = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, xo * inv)));
      int sq = qe + qo;
      for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
      if (lane == 0) {
        sx_scale[b] = sc;
        sx_sum8[b] = 8 * sq;
      }
      const int qe_u = qe & 0xFF;
      const int qo_u = qo & 0xFF;
      const int qe1 = __shfl_down_sync(0xFFFFFFFFu, qe_u, 1);
      const int qe2 = __shfl_down_sync(0xFFFFFFFFu, qe_u, 2);
      const int qe3 = __shfl_down_sync(0xFFFFFFFFu, qe_u, 3);
      const int qo1 = __shfl_down_sync(0xFFFFFFFFu, qo_u, 1);
      const int qo2 = __shfl_down_sync(0xFFFFFFFFu, qo_u, 2);
      const int qo3 = __shfl_down_sync(0xFFFFFFFFu, qo_u, 3);
      if ((lane & 3) == 0) {
        const int w = lane >> 2;
        sx_even[b * 8 + w] = qe_u | (qe1 << 8) | (qe2 << 16) | (qe3 << 24);
        sx_odd[b * 8 + w] = qo_u | (qo1 << 8) | (qo2 << 16) | (qo3 << 24);
      }
    }
    __syncthreads();

    for (int b = lane; b < chunk_blocks; b += 32) {
      const float xs = sx_scale[b];
      const int xsum = sx_sum8[b];
      const int gb = blk_base + b;
      int xe_w[8], xo_w[8];
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        xe_w[w] = sx_even[b * 8 + w];
        xo_w[w] = sx_odd[b * 8 + w];
      }
      if (r0_q) {
        const uint4 u0 = reinterpret_cast<const uint4*>(r0_q)[(gb << 1) + 0];
        const uint4 u1 = reinterpret_cast<const uint4*>(r0_q)[(gb << 1) + 1];
        const std::uint32_t ww[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
        int dot = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
          dot = dp4aInstr(static_cast<int>(ww[w] & 0x0F0F0F0Fu), xe_w[w], dot);
          dot = dp4aInstr(static_cast<int>((ww[w] >> 4) & 0x0F0F0F0Fu), xo_w[w], dot);
        }
        acc0 += static_cast<float>(dot - xsum) * (xs * readDevScale<Fp16Scales>(w_scales, static_cast<std::size_t>(row0) * nb + gb));
      }
      if (r1_q) {
        const uint4 u0 = reinterpret_cast<const uint4*>(r1_q)[(gb << 1) + 0];
        const uint4 u1 = reinterpret_cast<const uint4*>(r1_q)[(gb << 1) + 1];
        const std::uint32_t ww[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
        int dot = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
          dot = dp4aInstr(static_cast<int>(ww[w] & 0x0F0F0F0Fu), xe_w[w], dot);
          dot = dp4aInstr(static_cast<int>((ww[w] >> 4) & 0x0F0F0F0Fu), xo_w[w], dot);
        }
        acc1 += static_cast<float>(dot - xsum) * (xs * readDevScale<Fp16Scales>(w_scales, static_cast<std::size_t>(row1) * nb + gb));
      }
    }
    __syncthreads();
  }

  if (r0_q) {
    for (int off = 16; off > 0; off >>= 1) acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
    if (lane == 0) out[row0] = acc0 + (bias ? bias[row0] : 0.0f);
  }
  if (r1_q) {
    for (int off = 16; off > 0; off >>= 1) acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
    if (lane == 0) out[row1] = acc1 + (bias ? bias[row1] : 0.0f);
  }
}

// --- Hardware __dp4a Q4 & Q2 GEMM (M >= 2, TILE_M=16/32, TILE_N=64, 1 lane = 1 block of 64) ---

template <int TileM, bool Fp16Scales>
__global__ void q4GemmDp4aKernel(
    const std::int32_t* __restrict__ x_q_eo_words,
    const float* __restrict__ x_scales,
    const std::int32_t* __restrict__ x_sums8,
    const std::uint8_t* __restrict__ w_q4,
    const void* __restrict__ w_scales,
    const float* __restrict__ bias,
    int M,
    int N,
    int K,
    float* __restrict__ out) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int row_sub = lane >> 2;  // 0..7
  const int b_sub = lane & 3;     // 0..3
  const int n0 = blockIdx.x * 64;
  const int m0 = blockIdx.y * TileM;
  const int tile_m = min(TileM, M - m0);
  if (tile_m <= 0 || n0 >= N) return;

  const int row = n0 + warp_id * 8 + row_sub;
  const int nb = K >> 6;
  const std::uint8_t* row_q = (row < N) ? (w_q4 + static_cast<std::size_t>(row) * (nb << 5)) : nullptr;

  __shared__ std::int32_t sx_even[TileM][32];
  __shared__ std::int32_t sx_odd[TileM][32];
  __shared__ float sx_scale[TileM][4];
  __shared__ std::int32_t sx_sum[TileM][4];

  float acc[TileM] = {};

  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int chunk_b = min(4, nb - b0);
    const int total_words = tile_m * chunk_b * 8;
    for (int idx = tid; idx < total_words; idx += 256) {
      const int ts = idx / (chunk_b * 8);
      const int rem = idx % (chunk_b * 8);
      const int bs = rem >> 3;
      const int wi = rem & 7;
      const std::size_t wbase = (static_cast<std::size_t>(m0 + ts) * nb + (b0 + bs)) * 16;
      sx_even[ts][bs * 8 + wi] = x_q_eo_words[wbase + wi];
      sx_odd[ts][bs * 8 + wi] = x_q_eo_words[wbase + 8 + wi];
    }
    const int total_meta = tile_m * chunk_b;
    if (tid < total_meta) {
      const int ts = tid / chunk_b;
      const int bs = tid % chunk_b;
      const std::size_t mb = static_cast<std::size_t>(m0 + ts) * nb + (b0 + bs);
      sx_scale[ts][bs] = x_scales[mb];
      sx_sum[ts][bs] = x_sums8[mb];
    }
    __syncthreads();

    if (row_q && b_sub < chunk_b) {
      const int gb = b0 + b_sub;
      const uint4* r4 = reinterpret_cast<const uint4*>(row_q);
      const uint4 u0 = r4[gb * 2];
      const uint4 u1 = r4[gb * 2 + 1];
      const float ws = readDevScale<Fp16Scales>(w_scales, static_cast<std::size_t>(row) * nb + gb);
      const std::uint32_t ww[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
      int we[8], wo[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        we[k] = static_cast<int>(ww[k] & 0x0F0F0F0Fu);
        wo[k] = static_cast<int>((ww[k] >> 4) & 0x0F0F0F0Fu);
      }
      for (int ts = 0; ts < tile_m; ++ts) {
        const std::int32_t* se = &sx_even[ts][b_sub * 8];
        const std::int32_t* so = &sx_odd[ts][b_sub * 8];
        int d = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          d = dp4aInstr(we[k], se[k], d);
          d = dp4aInstr(wo[k], so[k], d);
        }
        acc[ts] += static_cast<float>(d - sx_sum[ts][b_sub]) * (sx_scale[ts][b_sub] * ws);
      }
    }
    __syncthreads();
  }

  const float bval = (row_q && bias) ? bias[row] : 0.0f;
  for (int ts = 0; ts < tile_m; ++ts) {
    float v = acc[ts];
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    if (row_q && b_sub == 0) {
      out[static_cast<std::size_t>(m0 + ts) * N + row] = v + bval;
    }
  }
}

template <int TileM, bool Fp16Scales>
__global__ void q2GemmDp4aKernel(
    const std::int32_t* __restrict__ x_q_m4_words,
    const float* __restrict__ x_scales,
    const std::int32_t* __restrict__ x_sums2,
    const std::uint8_t* __restrict__ w_q2,
    const void* __restrict__ w_scales,
    const float* __restrict__ bias,
    int M,
    int N,
    int K,
    float* __restrict__ out) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int row_sub = lane >> 2;
  const int b_sub = lane & 3;
  const int n0 = blockIdx.x * 64;
  const int m0 = blockIdx.y * TileM;
  const int tile_m = min(TileM, M - m0);
  if (tile_m <= 0 || n0 >= N) return;

  const int row = n0 + warp_id * 8 + row_sub;
  const int nb = K >> 6;
  const std::uint8_t* row_q = (row < N) ? (w_q2 + static_cast<std::size_t>(row) * (nb << 4)) : nullptr;

  __shared__ std::int32_t sx_m[TileM][64];
  __shared__ float sx_scale[TileM][4];
  __shared__ std::int32_t sx_sum[TileM][4];

  float acc[TileM] = {};

  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int chunk_b = min(4, nb - b0);
    const int total_words = tile_m * chunk_b * 16;
    for (int idx = tid; idx < total_words; idx += 256) {
      const int ts = idx / (chunk_b * 16);
      const int rem = idx % (chunk_b * 16);
      const int bs = rem >> 4;
      const int wi = rem & 15;
      sx_m[ts][bs * 16 + wi] = x_q_m4_words[(static_cast<std::size_t>(m0 + ts) * nb + (b0 + bs)) * 16 + wi];
    }
    const int total_meta = tile_m * chunk_b;
    if (tid < total_meta) {
      const int ts = tid / chunk_b;
      const int bs = tid % chunk_b;
      const std::size_t mb = static_cast<std::size_t>(m0 + ts) * nb + (b0 + bs);
      sx_scale[ts][bs] = x_scales[mb];
      sx_sum[ts][bs] = x_sums2[mb];
    }
    __syncthreads();

    if (row_q && b_sub < chunk_b) {
      const int gb = b0 + b_sub;
      const uint4 u = reinterpret_cast<const uint4*>(row_q)[gb];
      const float ws = readDevScale<Fp16Scales>(w_scales, static_cast<std::size_t>(row) * nb + gb);
      const std::uint32_t ww[4] = {u.x, u.y, u.z, u.w};
      int wm0[4], wm1[4], wm2[4], wm3[4];
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        wm0[k] = static_cast<int>(ww[k] & 0x03030303u);
        wm1[k] = static_cast<int>((ww[k] >> 2) & 0x03030303u);
        wm2[k] = static_cast<int>((ww[k] >> 4) & 0x03030303u);
        wm3[k] = static_cast<int>((ww[k] >> 6) & 0x03030303u);
      }
      for (int ts = 0; ts < tile_m; ++ts) {
        const std::int32_t* sm = &sx_m[ts][b_sub * 16];
        int d = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          d = dp4aInstr(wm0[k], sm[k], d);
          d = dp4aInstr(wm1[k], sm[4 + k], d);
          d = dp4aInstr(wm2[k], sm[8 + k], d);
          d = dp4aInstr(wm3[k], sm[12 + k], d);
        }
        acc[ts] += static_cast<float>(d - sx_sum[ts][b_sub]) * (sx_scale[ts][b_sub] * ws);
      }
    }
    __syncthreads();
  }

  const float bval = (row_q && bias) ? bias[row] : 0.0f;
  for (int ts = 0; ts < tile_m; ++ts) {
    float v = acc[ts];
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    if (row_q && b_sub == 0) {
      out[static_cast<std::size_t>(m0 + ts) * N + row] = v + bval;
    }
  }
}

// --- RoPE + FP16 KV Cache + Batched Causal GQA ---

__global__ void hunyuanRopeQkNormKernel(
    const float* __restrict__ qkv,
    const std::int32_t* __restrict__ pos_ids,
    const float* __restrict__ cos_cache,
    const float* __restrict__ sin_cache,
    const float* __restrict__ q_w,
    const float* __restrict__ k_w,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float eps,
    int qk_norm_before_rope,
    int M,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out) {
  const int m = blockIdx.y;
  const int head = blockIdx.x;
  const int tid = threadIdx.x;
  if (m >= M) return;

  const int q_dim = num_q_heads * head_dim;
  const int kv_dim = num_kv_heads * head_dim;
  const int qkv_stride = q_dim + 2 * kv_dim;
  const int half = head_dim >> 1;
  const float* qkv_m = qkv + static_cast<std::size_t>(m) * qkv_stride;

  if (head >= num_q_heads + num_kv_heads) {
    const int v_head = head - (num_q_heads + num_kv_heads);
    if (v_head < num_kv_heads) {
      const float* vin = qkv_m + q_dim + kv_dim + v_head * head_dim;
      float* vout = v_out + static_cast<std::size_t>(m) * kv_dim + v_head * head_dim;
      if (tid < half) {
        vout[tid] = vin[tid];
        vout[tid + half] = vin[tid + half];
      }
    }
    return;
  }

  const int pos = pos_ids[m];
  const float* cos_r = cos_cache + static_cast<std::size_t>(pos) * half;
  const float* sin_r = sin_cache + static_cast<std::size_t>(pos) * half;

  const bool is_q = (head < num_q_heads);
  const float* x = is_q ? (qkv_m + head * head_dim) : (qkv_m + q_dim + (head - num_q_heads) * head_dim);
  const float* w = is_q ? q_w : k_w;
  float* dst = is_q
      ? (q_out + static_cast<std::size_t>(m) * q_dim + head * head_dim)
      : (k_out + static_cast<std::size_t>(m) * kv_dim + (head - num_q_heads) * head_dim);

  __shared__ float warp_sq[4];
  if (tid < 4) warp_sq[tid] = 0.0f;
  __syncthreads();
  const int wid = tid >> 5;
  const int lane = tid & 31;

  if (qk_norm_before_rope != 0) {
    float x0 = 0.0f, x1 = 0.0f, sq = 0.0f;
    if (tid < half) {
      x0 = x[tid];
      x1 = x[tid + half];
      sq = x0 * x0 + x1 * x1;
    }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0 && wid < 4) warp_sq[wid] = sq;
    __syncthreads();
    if (tid == 0) {
      warp_sq[0] = rsqrtf((warp_sq[0] + warp_sq[1] + warp_sq[2] + warp_sq[3]) / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();
    const float inv = warp_sq[0];
    if (tid < half) {
      const float n0 = x0 * inv * w[tid];
      const float n1 = x1 * inv * w[tid + half];
      const float c = cos_r[tid];
      const float sn = sin_r[tid];
      dst[tid] = n0 * c - n1 * sn;
      dst[tid + half] = n1 * c + n0 * sn;
    }
    return;
  }

  float r0 = 0.0f, r1 = 0.0f, sq = 0.0f;
  if (tid < half) {
    const float x0 = x[tid];
    const float x1 = x[tid + half];
    const float c = cos_r[tid];
    const float sn = sin_r[tid];
    r0 = x0 * c - x1 * sn;
    r1 = x1 * c + x0 * sn;
    sq = r0 * r0 + r1 * r1;
  }
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
  if (lane == 0 && wid < 4) warp_sq[wid] = sq;
  __syncthreads();
  if (tid == 0) {
    warp_sq[0] = rsqrtf((warp_sq[0] + warp_sq[1] + warp_sq[2] + warp_sq[3]) / static_cast<float>(head_dim) + eps);
  }
  __syncthreads();
  const float inv = warp_sq[0];
  if (tid < half) {
    dst[tid] = r0 * inv * w[tid];
    dst[tid + half] = r1 * inv * w[tid + half];
  }
}

__global__ void writeKvCacheF16BatchKernel(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int* __restrict__ slot_ids,
    const int* __restrict__ kv_write_pos,
    int M,
    int num_kv_heads,
    int max_seq,
    int head_dim,
    __half* const* __restrict__ k_cache_ptrs,
    __half* const* __restrict__ v_cache_ptrs) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int kv_dim = num_kv_heads * head_dim;
  const int total = M * kv_dim;
  if (idx >= total) return;
  const int m = idx / kv_dim;
  const int rem = idx % kv_dim;
  const int h = rem / head_dim;
  const int d = rem % head_dim;
  const int slot = slot_ids[m];
  const int wpos = kv_write_pos[m];
  const std::size_t dst_off = (static_cast<std::size_t>(h) * max_seq + wpos) * head_dim + d;
  k_cache_ptrs[slot][dst_off] = __float2half(k_in[idx]);
  v_cache_ptrs[slot][dst_off] = __float2half(v_in[idx]);
}

__global__ void gqaAttentionF16BatchKernel(
    const float* __restrict__ q_in,
    __half* const* __restrict__ k_cache_ptrs,
    __half* const* __restrict__ v_cache_ptrs,
    const int* __restrict__ slot_ids,
    const int* __restrict__ kv_write_pos,
    int M,
    int num_q_heads,
    int num_kv_heads,
    int max_seq,
    int head_dim,
    float* __restrict__ attn_out) {
  const int m = blockIdx.y;
  const int qh = blockIdx.x;
  const int d = threadIdx.x;
  if (m >= M || qh >= num_q_heads) return;

  const int group_size = num_q_heads / num_kv_heads;
  const int kvh = qh / group_size;
  const int q_dim = num_q_heads * head_dim;
  const float scale = rsqrtf(static_cast<float>(head_dim));
  const int slot = slot_ids[m];
  const int valid_len = kv_write_pos[m] + 1;
  const float* q_base = q_in + static_cast<std::size_t>(m) * q_dim + qh * head_dim;
  const __half* kh_base = k_cache_ptrs[slot] + static_cast<std::size_t>(kvh) * max_seq * head_dim;
  const __half* vh_base = v_cache_ptrs[slot] + static_cast<std::size_t>(kvh) * max_seq * head_dim;

  if (head_dim == 128 && blockDim.x == 128) {
    const int wid = d >> 5;
    const int lane = d & 31;
    const int d0 = lane, d1 = lane + 32, d2 = lane + 64, d3 = lane + 96;
    const float q0 = q_base[d0], q1 = q_base[d1], q2 = q_base[d2], q3 = q_base[d3];

    float mx = -1e30f;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = wid; t < valid_len; t += 4) {
      const __half* kt = kh_base + static_cast<std::size_t>(t) * 128;
      float dot = q0 * __half2float(kt[d0]) + q1 * __half2float(kt[d1]) +
                  q2 * __half2float(kt[d2]) + q3 * __half2float(kt[d3]);
      for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
      const float score = dot * scale;
      const float m_new = fmaxf(mx, score);
      const float alpha = expf(mx - m_new);
      const float beta = expf(score - m_new);
      l = l * alpha + beta;
      mx = m_new;
      const __half* vt = vh_base + static_cast<std::size_t>(t) * 128;
      o0 = o0 * alpha + beta * __half2float(vt[d0]);
      o1 = o1 * alpha + beta * __half2float(vt[d1]);
      o2 = o2 * alpha + beta * __half2float(vt[d2]);
      o3 = o3 * alpha + beta * __half2float(vt[d3]);
    }

    __shared__ float sm[4], sl[4], so[4][128];
    if (lane == 0) { sm[wid] = mx; sl[wid] = l; }
    so[wid][d0] = o0; so[wid][d1] = o1; so[wid][d2] = o2; so[wid][d3] = o3;
    __syncthreads();

    if (wid == 0) {
      const float gm = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
      const float ws0 = (sl[0] > 0.0f) ? expf(sm[0] - gm) : 0.0f;
      const float ws1 = (sl[1] > 0.0f) ? expf(sm[1] - gm) : 0.0f;
      const float ws2 = (sl[2] > 0.0f) ? expf(sm[2] - gm) : 0.0f;
      const float ws3 = (sl[3] > 0.0f) ? expf(sm[3] - gm) : 0.0f;
      const float gl = sl[0] * ws0 + sl[1] * ws1 + sl[2] * ws2 + sl[3] * ws3;
      const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
      float* dst = attn_out + static_cast<std::size_t>(m) * q_dim + qh * 128;
      dst[d0] = (so[0][d0] * ws0 + so[1][d0] * ws1 + so[2][d0] * ws2 + so[3][d0] * ws3) * inv_l;
      dst[d1] = (so[0][d1] * ws0 + so[1][d1] * ws1 + so[2][d1] * ws2 + so[3][d1] * ws3) * inv_l;
      dst[d2] = (so[0][d2] * ws0 + so[1][d2] * ws1 + so[2][d2] * ws2 + so[3][d2] * ws3) * inv_l;
      dst[d3] = (so[0][d3] * ws0 + so[1][d3] * ws1 + so[2][d3] * ws2 + so[3][d3] * ws3) * inv_l;
    }
    return;
  }

  if (d >= head_dim) return;
  const float q_val = q_base[d];
  float mx = -1e30f, l = 0.0f, o_acc = 0.0f;
  __shared__ float warp_dots[4], shared_alpha, shared_beta;
  if (d < 4) warp_dots[d] = 0.0f;
  const int wid = d >> 5, lane = d & 31;

  for (int t = 0; t < valid_len; ++t) {
    float dot = q_val * __half2float(kh_base[static_cast<std::size_t>(t) * head_dim + d]);
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
    if (lane == 0) warp_dots[wid] = dot;
    __syncthreads();
    if (d == 0) {
      float sum_dot = 0.0f;
      for (int w = 0; w < ((blockDim.x + 31) >> 5); ++w) sum_dot += warp_dots[w];
      const float score = sum_dot * scale;
      const float m_new = fmaxf(mx, score);
      const float alpha = expf(mx - m_new);
      const float beta = expf(score - m_new);
      l = l * alpha + beta;
      mx = m_new;
      shared_alpha = alpha;
      shared_beta = beta;
    }
    __syncthreads();
    o_acc = o_acc * shared_alpha + shared_beta * __half2float(vh_base[static_cast<std::size_t>(t) * head_dim + d]);
  }
  if (d == 0) shared_alpha = (l > 0.0f) ? (1.0f / l) : 0.0f;
  __syncthreads();
  attn_out[static_cast<std::size_t>(m) * q_dim + qh * head_dim + d] = o_acc * shared_alpha;
}

__global__ void swigluKernel(
    const float* __restrict__ gate_up,
    int inter,
    int M,
    float* __restrict__ out) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = M * inter;
  if (idx >= total) return;
  const int m = idx / inter;
  const int c = idx % inter;
  const float g = gate_up[static_cast<std::size_t>(m) * (2 * inter) + c];
  const float u = gate_up[static_cast<std::size_t>(m) * (2 * inter) + inter + c];
  out[idx] = (g / (1.0f + expf(-g))) * u;
}

// --- MoE Kernels (Router + Batched Experts Q4/Q2) ---

__global__ void moeRouterTopKKernel(
    const float* __restrict__ hidden,
    const float* __restrict__ router_w,
    const float* __restrict__ router_bias,
    int M,
    int H,
    int E,
    int top_k,
    float route_scale,
    int* __restrict__ out_experts,
    float* __restrict__ out_weights) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;  // 256 threads
  if (m >= M) return;

  const float* x = hidden + static_cast<std::size_t>(m) * H;
  __shared__ float s_probs[256];
  __shared__ float s_scores[256];
  __shared__ int s_chosen[256];

  // Up to 256 experts: 1 thread computes dot product if E <= 256? Better: 8 warps compute 8 experts in parallel!
  const int wid = tid >> 5;
  const int lane = tid & 31;
  for (int e = wid; e < E; e += 8) {
    const float* rw = router_w + static_cast<std::size_t>(e) * H;
    float d = 0.0f;
    for (int i = lane; i < H; i += 32) d += rw[i] * x[i];
    for (int off = 16; off > 0; off >>= 1) d += __shfl_down_sync(0xFFFFFFFFu, d, off);
    if (lane == 0) {
      const float p = 1.0f / (1.0f + expf(-d));
      s_probs[e] = p;
      s_scores[e] = p + (router_bias ? router_bias[e] : 0.0f);
      s_chosen[e] = 0;
    }
  }
  __syncthreads();

  if (tid == 0) {
    float sum_p = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      int best_e = -1;
      float best_s = -1e30f;
      for (int e = 0; e < E; ++e) {
        if (!s_chosen[e] && s_scores[e] > best_s) {
          best_s = s_scores[e];
          best_e = e;
        }
      }
      s_chosen[best_e] = 1;
      out_experts[m * top_k + k] = best_e;
      sum_p += s_probs[best_e];
    }
    const float norm = sum_p > 0.0f ? (route_scale / sum_p) : (route_scale / static_cast<float>(top_k));
    for (int k = 0; k < top_k; ++k) {
      const int e = out_experts[m * top_k + k];
      out_weights[m * top_k + k] = s_probs[e] * norm;
    }
  }
}

template <int Bits, bool Fp16Scales, bool FusedGu>
__global__ void moeExpertsBatchGateUpKernel(
    const std::int32_t* __restrict__ x_q_words,
    const float* __restrict__ x_scales,
    const std::int32_t* __restrict__ x_sums,
    const std::uint8_t* __restrict__ layer_base,
    std::size_t expert_stride,
    std::size_t gate_q_bytes,
    std::size_t gate_bytes,
    std::size_t up_q_bytes,
    const int* __restrict__ assign_expert,
    const int* __restrict__ assign_tok,
    int num_assign,
    int H,
    int I,
    float* __restrict__ gu_out) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int a = blockIdx.y;
  const int row0 = blockIdx.x * 16 + warp_id * 2;
  const int row1 = row0 + 1;
  if (a >= num_assign) return;

  const int total_rows = 2 * I;
  const int e = assign_expert[a];
  const int tok = assign_tok[a];
  const std::uint8_t* e_base = layer_base + static_cast<std::size_t>(e) * expert_stride;
  const int nb = H >> 6;

  auto runRow = [&](int r) -> float {
    if (r >= total_rows) return 0.0f;
    const std::uint8_t* q_ptr = nullptr;
    const void* s_ptr = nullptr;
    int local_r = r;
    if constexpr (FusedGu) {
      q_ptr = e_base;
      s_ptr = e_base + gate_q_bytes;
    } else {
      if (r < I) {
        q_ptr = e_base;
        s_ptr = e_base + gate_q_bytes;
      } else {
        local_r = r - I;
        q_ptr = e_base + gate_bytes;
        s_ptr = e_base + gate_bytes + up_q_bytes;
      }
    }
    const std::size_t bpb = (Bits == 4) ? 32 : 16;
    const std::uint32_t* rq = reinterpret_cast<const std::uint32_t*>(q_ptr + static_cast<std::size_t>(local_r) * nb * bpb);
    const std::size_t sb = static_cast<std::size_t>(local_r) * nb;
    const std::size_t xw_base = static_cast<std::size_t>(tok) * nb * 16;

    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) {
      const float xs = x_scales[static_cast<std::size_t>(tok) * nb + b];
      const int xsum = x_sums[static_cast<std::size_t>(tok) * nb + b];
      const std::int32_t* xw = x_q_words + xw_base + b * 16;
      int dot = 0;
      if constexpr (Bits == 4) {
        const std::uint32_t* bq = rq + b * 8;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
          const std::uint32_t ww = bq[w];
          dot = dp4aInstr(static_cast<int>(ww & 0x0F0F0F0Fu), xw[w], dot);
          dot = dp4aInstr(static_cast<int>((ww >> 4) & 0x0F0F0F0Fu), xw[8 + w], dot);
        }
      } else {
        const std::uint32_t* bq = rq + b * 4;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
          const std::uint32_t ww = bq[w];
          dot = dp4aInstr(static_cast<int>(ww & 0x03030303u), xw[0 + w], dot);
          dot = dp4aInstr(static_cast<int>((ww >> 2) & 0x03030303u), xw[4 + w], dot);
          dot = dp4aInstr(static_cast<int>((ww >> 4) & 0x03030303u), xw[8 + w], dot);
          dot = dp4aInstr(static_cast<int>((ww >> 6) & 0x03030303u), xw[12 + w], dot);
        }
      }
      acc += static_cast<float>(dot - xsum) * (xs * readDevScale<Fp16Scales>(s_ptr, sb + b));
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    return acc;
  };

  const float v0 = runRow(row0);
  const float v1 = runRow(row1);
  if (lane == 0) {
    if (row0 < total_rows) gu_out[static_cast<std::size_t>(a) * total_rows + row0] = v0;
    if (row1 < total_rows) gu_out[static_cast<std::size_t>(a) * total_rows + row1] = v1;
  }
}

template <int Bits, bool Fp16Scales>
__global__ void moeExpertsBatchDownKernel(
    const std::int32_t* __restrict__ a_q_words,
    const float* __restrict__ a_scales,
    const std::int32_t* __restrict__ a_sums,
    const std::uint8_t* __restrict__ layer_base,
    std::size_t expert_stride,
    std::size_t down_off,
    std::size_t down_q_bytes,
    const int* __restrict__ assign_expert,
    const float* __restrict__ assign_weight,
    int num_assign,
    int H,
    int I,
    float* __restrict__ down_partials) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int a = blockIdx.y;
  const int row0 = blockIdx.x * 16 + warp_id * 2;
  const int row1 = row0 + 1;
  if (a >= num_assign) return;

  const int e = assign_expert[a];
  const float weight = assign_weight[a];
  const std::uint8_t* d_base = layer_base + static_cast<std::size_t>(e) * expert_stride + down_off;
  const void* s_ptr = d_base + down_q_bytes;
  const int nb = I >> 6;
  const std::size_t bpb = (Bits == 4) ? 32 : 16;

  auto runRow = [&](int r) -> float {
    if (r >= H) return 0.0f;
    const std::uint32_t* rq = reinterpret_cast<const std::uint32_t*>(d_base + static_cast<std::size_t>(r) * nb * bpb);
    const std::size_t sb = static_cast<std::size_t>(r) * nb;
    const std::size_t aw_base = static_cast<std::size_t>(a) * nb * 16;
    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) {
      const float xs = a_scales[static_cast<std::size_t>(a) * nb + b];
      const int xsum = a_sums[static_cast<std::size_t>(a) * nb + b];
      const std::int32_t* aw = a_q_words + aw_base + b * 16;
      int dot = 0;
      if constexpr (Bits == 4) {
        const std::uint32_t* bq = rq + b * 8;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
          const std::uint32_t ww = bq[w];
          dot = dp4aInstr(static_cast<int>(ww & 0x0F0F0F0Fu), aw[w], dot);
          dot = dp4aInstr(static_cast<int>((ww >> 4) & 0x0F0F0F0Fu), aw[8 + w], dot);
        }
      } else {
        const std::uint32_t* bq = rq + b * 4;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
          const std::uint32_t ww = bq[w];
          dot = dp4aInstr(static_cast<int>(ww & 0x03030303u), aw[0 + w], dot);
          dot = dp4aInstr(static_cast<int>((ww >> 2) & 0x03030303u), aw[4 + w], dot);
          dot = dp4aInstr(static_cast<int>((ww >> 4) & 0x03030303u), aw[8 + w], dot);
          dot = dp4aInstr(static_cast<int>((ww >> 6) & 0x03030303u), aw[12 + w], dot);
        }
      }
      acc += static_cast<float>(dot - xsum) * (xs * readDevScale<Fp16Scales>(s_ptr, sb + b));
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    return acc * weight;
  };

  const float v0 = runRow(row0);
  const float v1 = runRow(row1);
  if (lane == 0) {
    if (row0 < H) down_partials[static_cast<std::size_t>(a) * H + row0] = v0;
    if (row1 < H) down_partials[static_cast<std::size_t>(a) * H + row1] = v1;
  }
}

__global__ void moeAccumReduceKernel(
    const float* __restrict__ down_partials,
    int M,
    int top_k,
    int H,
    float* __restrict__ branch_out) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = M * H;
  if (idx >= total) return;
  const int m = idx / H;
  const int h = idx % H;
  float sum = branch_out[idx];
  const int base_a = m * top_k;
  for (int k = 0; k < top_k; ++k) {
    sum += down_partials[static_cast<std::size_t>(base_a + k) * H + h];
  }
  branch_out[idx] = sum;
}

// --- Penalty & Shortlist LM Head (__dp4a) + Argmax ---

__global__ void markPenFlagsBatchKernel(
    const std::int32_t* __restrict__ ids,
    const int* __restrict__ slots,
    int count,
    int V,
    std::uint8_t* __restrict__ pen_flags) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int tok = ids[i];
  const int slot = slots ? slots[i] : 0;
  if (tok >= 0 && tok < V) pen_flags[static_cast<std::size_t>(slot) * V + tok] = 1;
}

__global__ void markPenFlagsSharedPrefixKernel(
    const std::int32_t* __restrict__ ids,
    int count,
    int B,
    int V,
    std::uint8_t* __restrict__ pen_flags) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int tok = ids[i];
  if (tok >= 0 && tok < V) {
    for (int s = 0; s < B; ++s) {
      pen_flags[static_cast<std::size_t>(s) * V + tok] = 1;
    }
  }
}

__global__ void clearPenFlagsListKernel(
    const std::int32_t* __restrict__ dirty_offsets,
    int count,
    std::uint8_t* __restrict__ pen_flags) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) pen_flags[dirty_offsets[i]] = 0;
}

__global__ void gatherRowsKernel(
    const float* __restrict__ src,
    const int* __restrict__ indices,
    int num_lm,
    int H,
    float* __restrict__ dst) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = num_lm * H;
  if (idx >= total) return;
  const int r = idx / H;
  const int d = idx % H;
  dst[idx] = src[static_cast<std::size_t>(indices[r]) * H + d];
}

__global__ void shortlistLmHeadQ4Dp4aGemvKernel(
    const float* __restrict__ hidden,
    const std::uint8_t* __restrict__ lm_q4,
    const float* __restrict__ lm_scales,
    const std::int32_t* __restrict__ shortlist_ids,
    const std::uint8_t* __restrict__ pen_flags_slot,
    const std::int32_t* __restrict__ extra_pen,
    int extra_pen_cnt,
    float rep_penalty,
    int count,
    int H,
    float* __restrict__ logits) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int k0_row = blockIdx.x * 16 + warp_id * 2;
  const int k1_row = k0_row + 1;
  const int v0 = (k0_row < count) ? (shortlist_ids ? shortlist_ids[k0_row] : k0_row) : -1;
  const int v1 = (k1_row < count) ? (shortlist_ids ? shortlist_ids[k1_row] : k1_row) : -1;

  __shared__ std::int32_t sx_even[32 * 8];
  __shared__ std::int32_t sx_odd[32 * 8];
  __shared__ float sx_scale[32];
  __shared__ std::int32_t sx_sum8[32];

  const int nb = H >> 6;
  const std::uint32_t* r0_q = (v0 >= 0) ? reinterpret_cast<const std::uint32_t*>(lm_q4 + static_cast<std::size_t>(v0) * (nb << 5)) : nullptr;
  const std::uint32_t* r1_q = (v1 >= 0) ? reinterpret_cast<const std::uint32_t*>(lm_q4 + static_cast<std::size_t>(v1) * (nb << 5)) : nullptr;

  float acc0 = 0.0f, acc1 = 0.0f;
  for (int h0 = 0; h0 < H; h0 += 2048) {
    const int chunk = min(2048, H - h0);
    const int chunk_blocks = chunk >> 6;
    const int blk_base = h0 >> 6;
    for (int b = warp_id; b < chunk_blocks; b += 8) {
      const float* xb = hidden + h0 + (b << 6);
      const float xe = xb[2 * lane];
      const float xo = xb[2 * lane + 1];
      float mx = fmaxf(fabsf(xe), fabsf(xo));
      for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
      const float sc = mx > 0.0f ? (mx / 127.0f) : 1.0f;
      const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
      const int qe = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, xe * inv)));
      const int qo = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, xo * inv)));
      int sq = qe + qo;
      for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
      if (lane == 0) { sx_scale[b] = sc; sx_sum8[b] = 8 * sq; }
      const int qe_u = qe & 0xFF, qo_u = qo & 0xFF;
      const int qe1 = __shfl_down_sync(0xFFFFFFFFu, qe_u, 1);
      const int qe2 = __shfl_down_sync(0xFFFFFFFFu, qe_u, 2);
      const int qe3 = __shfl_down_sync(0xFFFFFFFFu, qe_u, 3);
      const int qo1 = __shfl_down_sync(0xFFFFFFFFu, qo_u, 1);
      const int qo2 = __shfl_down_sync(0xFFFFFFFFu, qo_u, 2);
      const int qo3 = __shfl_down_sync(0xFFFFFFFFu, qo_u, 3);
      if ((lane & 3) == 0) {
        const int w = lane >> 2;
        sx_even[b * 8 + w] = qe_u | (qe1 << 8) | (qe2 << 16) | (qe3 << 24);
        sx_odd[b * 8 + w] = qo_u | (qo1 << 8) | (qo2 << 16) | (qo3 << 24);
      }
    }
    __syncthreads();

    for (int b = lane; b < chunk_blocks; b += 32) {
      const float xs = sx_scale[b];
      const int xsum = sx_sum8[b];
      const int gb = blk_base + b;
      int xe_w[8], xo_w[8];
      #pragma unroll
      for (int w = 0; w < 8; ++w) { xe_w[w] = sx_even[b * 8 + w]; xo_w[w] = sx_odd[b * 8 + w]; }
      if (r0_q) {
        const uint4 u0 = reinterpret_cast<const uint4*>(r0_q)[(gb << 1) + 0];
        const uint4 u1 = reinterpret_cast<const uint4*>(r0_q)[(gb << 1) + 1];
        const std::uint32_t ww[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
        int dot = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
          dot = dp4aInstr(static_cast<int>(ww[w] & 0x0F0F0F0Fu), xe_w[w], dot);
          dot = dp4aInstr(static_cast<int>((ww[w] >> 4) & 0x0F0F0F0Fu), xo_w[w], dot);
        }
        acc0 += static_cast<float>(dot - xsum) * (xs * lm_scales[static_cast<std::size_t>(v0) * nb + gb]);
      }
      if (r1_q) {
        const uint4 u0 = reinterpret_cast<const uint4*>(r1_q)[(gb << 1) + 0];
        const uint4 u1 = reinterpret_cast<const uint4*>(r1_q)[(gb << 1) + 1];
        const std::uint32_t ww[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
        int dot = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
          dot = dp4aInstr(static_cast<int>(ww[w] & 0x0F0F0F0Fu), xe_w[w], dot);
          dot = dp4aInstr(static_cast<int>((ww[w] >> 4) & 0x0F0F0F0Fu), xo_w[w], dot);
        }
        acc1 += static_cast<float>(dot - xsum) * (xs * lm_scales[static_cast<std::size_t>(v1) * nb + gb]);
      }
    }
    __syncthreads();
  }

  auto finishRow = [&](int k, int v, float acc) {
    if (v < 0) return;
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
      if (rep_penalty != 1.0f) {
        bool pen = (pen_flags_slot[v] != 0);
        if (!pen) {
          for (int j = 0; j < extra_pen_cnt; ++j) {
            if (extra_pen[j] == v) { pen = true; break; }
          }
        }
        if (pen) acc = (acc > 0.0f) ? (acc / rep_penalty) : (acc * rep_penalty);
      }
      logits[k] = acc;
    }
  };
  finishRow(k0_row, v0, acc0);
  finishRow(k1_row, v1, acc1);
}

template <int TileM>
__global__ void shortlistLmHeadQ4Dp4aGemmKernel(
    const std::int32_t* __restrict__ x_q_eo_words,
    const float* __restrict__ x_scales,
    const std::int32_t* __restrict__ x_sums8,
    const std::uint8_t* __restrict__ lm_q4,
    const float* __restrict__ lm_scales,
    const std::int32_t* __restrict__ shortlist_ids,
    const std::uint8_t* __restrict__ pen_flags,
    const int* __restrict__ lm_slots,
    const std::int32_t* __restrict__ extra_pen_ids,
    const int* __restrict__ extra_pen_offsets,
    const int* __restrict__ extra_pen_counts,
    float rep_penalty,
    int M_lm,
    int count,
    int H,
    int V,
    float* __restrict__ logits) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int row_sub = lane >> 2;
  const int b_sub = lane & 3;
  const int k_row = blockIdx.x * 64 + warp_id * 8 + row_sub;
  const int m0 = blockIdx.y * TileM;
  const int tile_m = min(TileM, M_lm - m0);
  if (tile_m <= 0 || blockIdx.x * 64 >= count) return;

  const int v = (k_row < count) ? (shortlist_ids ? shortlist_ids[k_row] : k_row) : -1;
  const int nb = H >> 6;
  const std::uint8_t* row_q = (v >= 0) ? (lm_q4 + static_cast<std::size_t>(v) * (nb << 5)) : nullptr;

  __shared__ std::int32_t sx_even[TileM][32];
  __shared__ std::int32_t sx_odd[TileM][32];
  __shared__ float sx_scale[TileM][4];
  __shared__ std::int32_t sx_sum[TileM][4];

  float acc[TileM] = {};

  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int chunk_b = min(4, nb - b0);
    const int total_words = tile_m * chunk_b * 8;
    for (int idx = tid; idx < total_words; idx += 256) {
      const int ts = idx / (chunk_b * 8);
      const int rem = idx % (chunk_b * 8);
      const int bs = rem >> 3;
      const int wi = rem & 7;
      const std::size_t wbase = (static_cast<std::size_t>(m0 + ts) * nb + (b0 + bs)) * 16;
      sx_even[ts][bs * 8 + wi] = x_q_eo_words[wbase + wi];
      sx_odd[ts][bs * 8 + wi] = x_q_eo_words[wbase + 8 + wi];
    }
    const int total_meta = tile_m * chunk_b;
    if (tid < total_meta) {
      const int ts = tid / chunk_b;
      const int bs = tid % chunk_b;
      const std::size_t mb = static_cast<std::size_t>(m0 + ts) * nb + (b0 + bs);
      sx_scale[ts][bs] = x_scales[mb];
      sx_sum[ts][bs] = x_sums8[mb];
    }
    __syncthreads();

    if (row_q && b_sub < chunk_b) {
      const int gb = b0 + b_sub;
      const uint4* r4 = reinterpret_cast<const uint4*>(row_q);
      const uint4 u0 = r4[gb * 2];
      const uint4 u1 = r4[gb * 2 + 1];
      const float ws = lm_scales[static_cast<std::size_t>(v) * nb + gb];
      const std::uint32_t ww[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
      int we[8], wo[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        we[k] = static_cast<int>(ww[k] & 0x0F0F0F0Fu);
        wo[k] = static_cast<int>((ww[k] >> 4) & 0x0F0F0F0Fu);
      }
      for (int ts = 0; ts < tile_m; ++ts) {
        const std::int32_t* se = &sx_even[ts][b_sub * 8];
        const std::int32_t* so = &sx_odd[ts][b_sub * 8];
        int d = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          d = dp4aInstr(we[k], se[k], d);
          d = dp4aInstr(wo[k], so[k], d);
        }
        acc[ts] += static_cast<float>(d - sx_sum[ts][b_sub]) * (sx_scale[ts][b_sub] * ws);
      }
    }
    __syncthreads();
  }

  for (int ts = 0; ts < tile_m; ++ts) {
    float val = acc[ts];
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 2);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 1);
    if (v >= 0 && b_sub == 0) {
      const int m = m0 + ts;
      if (rep_penalty != 1.0f) {
        const int slot = lm_slots ? lm_slots[m] : 0;
        const std::uint8_t* pf = pen_flags + static_cast<std::size_t>(slot) * V;
        bool pen = (pf[v] != 0);
        if (!pen && extra_pen_counts) {
          const int ex_off = extra_pen_offsets[m];
          const int ex_cnt = extra_pen_counts[m];
          for (int j = 0; j < ex_cnt; ++j) {
            if (extra_pen_ids[ex_off + j] == v) { pen = true; break; }
          }
        }
        if (pen) val = (val > 0.0f) ? (val / rep_penalty) : (val * rep_penalty);
      }
      logits[static_cast<std::size_t>(m) * count + k_row] = val;
    }
  }
}

__global__ void argmaxStage1Kernel(
    const float* __restrict__ logits,
    int M,
    int count,
    float* __restrict__ stage_vals,
    int* __restrict__ stage_keys) {
  const int chunk_id = blockIdx.x;
  const int m = blockIdx.y;
  const int tid = threadIdx.x;
  if (m >= M) return;
  const float* ls = logits + static_cast<std::size_t>(m) * count;

  float best_v = -INFINITY;
  int best_k = INT_MAX;
  const int stride = gridDim.x * blockDim.x;
  for (int k = chunk_id * blockDim.x + tid; k < count; k += stride) {
    const float val = ls[k];
    if (val > best_v || (val == best_v && k < best_k)) { best_v = val; best_k = k; }
  }
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
    const int ok = __shfl_down_sync(0xFFFFFFFFu, best_k, off);
    if (ov > best_v || (ov == best_v && ok < best_k)) { best_v = ov; best_k = ok; }
  }
  __shared__ float s_vals[8];
  __shared__ int s_keys[8];
  const int wid = tid >> 5, lane = tid & 31;
  if (lane == 0) { s_vals[wid] = best_v; s_keys[wid] = best_k; }
  __syncthreads();
  if (tid == 0) {
    float fv = s_vals[0];
    int fk = s_keys[0];
    for (int w = 1; w < (blockDim.x >> 5); ++w) {
      if (s_vals[w] > fv || (s_vals[w] == fv && s_keys[w] < fk)) { fv = s_vals[w]; fk = s_keys[w]; }
    }
    const std::size_t out_off = static_cast<std::size_t>(m) * gridDim.x + chunk_id;
    stage_vals[out_off] = fv;
    stage_keys[out_off] = fk;
  }
}

__global__ void argmaxStage2Kernel(
    const float* __restrict__ stage_vals,
    const int* __restrict__ stage_keys,
    const std::int32_t* __restrict__ shortlist_ids,
    int nchunks,
    int M,
    std::int32_t* __restrict__ out_tokens) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  if (m >= M) return;
  const float* sv = stage_vals + static_cast<std::size_t>(m) * nchunks;
  const int* sk = stage_keys + static_cast<std::size_t>(m) * nchunks;

  float best_v = (tid < nchunks) ? sv[tid] : -INFINITY;
  int best_k = (tid < nchunks) ? sk[tid] : INT_MAX;
  for (int i = tid + blockDim.x; i < nchunks; i += blockDim.x) {
    const float val = sv[i];
    const int key = sk[i];
    if (val > best_v || (val == best_v && key < best_k)) { best_v = val; best_k = key; }
  }
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
    const int ok = __shfl_down_sync(0xFFFFFFFFu, best_k, off);
    if (ov > best_v || (ov == best_v && ok < best_k)) { best_v = ov; best_k = ok; }
  }
  __shared__ float s_vals[4];
  __shared__ int s_keys[4];
  const int wid = tid >> 5, lane = tid & 31;
  if (lane == 0) { s_vals[wid] = best_v; s_keys[wid] = best_k; }
  __syncthreads();
  if (tid == 0) {
    float fv = s_vals[0];
    int fk = s_keys[0];
    for (int w = 1; w < (blockDim.x >> 5); ++w) {
      if (s_vals[w] > fv || (s_vals[w] == fv && s_keys[w] < fk)) { fv = s_vals[w]; fk = s_keys[w]; }
    }
    out_tokens[m] = shortlist_ids ? shortlist_ids[fk] : fk;
  }
}

// --- Engine Structures & Class ---

struct CudaMoeHeader {
  char magic[8];
  std::uint32_t version;
  std::uint32_t numLayers;
  std::uint32_t firstMoELayer;
  std::uint32_t numExperts;
  std::uint32_t topK;
  std::uint32_t hiddenSize;
  std::uint32_t moeInterSize;
  std::uint32_t bits;
  std::uint32_t blockSize;
  float routeScale;
  std::uint32_t flags;
  std::uint8_t reserved[12];
  std::uint64_t layerOffsets[504];
};
static_assert(sizeof(CudaMoeHeader) == 4096, "CudaMoeHeader must be 4096 bytes");

struct DeviceLayer {
  float* ln1 = nullptr;
  float* ln2 = nullptr;
  float* qn = nullptr;
  float* kn = nullptr;
  std::uint8_t* qkv_q4 = nullptr;
  float* qkv_s = nullptr;
  float* qkv_bias = nullptr;
  std::uint8_t* o_q4 = nullptr;
  float* o_s = nullptr;
  std::uint8_t* gu_q4 = nullptr;
  float* gu_s = nullptr;
  std::uint8_t* d_q4 = nullptr;
  float* d_s = nullptr;
  int inter = 0;
  bool is_moe = false;
  float* router_w = nullptr;
  float* router_bias = nullptr;
  const std::uint8_t* d_moe_layer = nullptr;
};

struct CudaPrefixEntry {
  std::uint64_t hash = 0;
  std::vector<std::int32_t> prefixIds;
  std::vector<__half*> d_keys;
  std::vector<__half*> d_values;
  ~CudaPrefixEntry() {
    for (__half* p : d_keys) if (p) cudaFree(p);
    for (__half* p : d_values) if (p) cudaFree(p);
  }
  CudaPrefixEntry() = default;
  CudaPrefixEntry(CudaPrefixEntry&& o) noexcept
      : hash(o.hash), prefixIds(std::move(o.prefixIds)), d_keys(std::move(o.d_keys)), d_values(std::move(o.d_values)) {
    o.d_keys.clear();
    o.d_values.clear();
  }
  CudaPrefixEntry(const CudaPrefixEntry&) = delete;
  CudaPrefixEntry& operator=(const CudaPrefixEntry&) = delete;
};

inline std::size_t alignUp64(std::size_t v) noexcept { return (v + 63) & ~std::size_t(63); }

class CudaLlmEngine {
 public:
  explicit CudaLlmEngine(const std::string& modelDir) {
    CUDA_CHECK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    device_name_ = prop.name;

    const std::string dir = resolveModelDir(modelDir);
    manifest_ = loadManifest(dir);
    cfg_ = manifest_.config;
    const bool moe_arch = isMoeArch(cfg_.arch) || cfg_.numExperts > 0;
    if (cfg_.arch != "hunyuan-dense" && !moe_arch) {
      throw std::runtime_error("cuda_llm unsupported arch=" + cfg_.arch);
    }
    mapped_.open(dir + "/model.onnx.data");

    auto uploadBytes = [&](const std::string& name) -> void* {
      auto it = manifest_.tensors.find(name);
      if (it == manifest_.tensors.end()) throw std::runtime_error("Missing tensor in manifest: " + name);
      const auto& ts = it->second;
      const std::uint8_t* ptr = mapped_.slicePtr(ts, name);
      void* d_ptr = nullptr;
      CUDA_CHECK(cudaMalloc(&d_ptr, ts.length));
      CUDA_CHECK(cudaMemcpy(d_ptr, ptr, ts.length, cudaMemcpyHostToDevice));
      owned_ptrs_.push_back(d_ptr);
      return d_ptr;
    };
    auto uploadOpt = [&](const std::string& name) -> void* {
      auto it = manifest_.tensors.find(name);
      if (it == manifest_.tensors.end()) return nullptr;
      const auto& ts = it->second;
      const std::uint8_t* ptr = mapped_.slicePtr(ts, name);
      void* d_ptr = nullptr;
      CUDA_CHECK(cudaMalloc(&d_ptr, ts.length));
      CUDA_CHECK(cudaMemcpy(d_ptr, ptr, ts.length, cudaMemcpyHostToDevice));
      owned_ptrs_.push_back(d_ptr);
      return d_ptr;
    };

    d_emb_q4_ = static_cast<std::uint8_t*>(uploadBytes("emb_q4"));
    d_emb_s_ = static_cast<float*>(uploadBytes("emb_scales"));
    d_cos_ = static_cast<float*>(uploadBytes("cos_cache"));
    d_sin_ = static_cast<float*>(uploadBytes("sin_cache"));
    d_final_ln_ = static_cast<float*>(uploadBytes("final_ln"));

    const auto& emb_ts = manifest_.tensors.at("emb_q4");
    const auto& lm_ts = manifest_.tensors.at("lm_head_q4");
    if (lm_ts.offset == emb_ts.offset) {
      d_lm_q4_ = d_emb_q4_;
      d_lm_s_ = d_emb_s_;
    } else {
      d_lm_q4_ = static_cast<std::uint8_t*>(uploadBytes("lm_head_q4"));
      d_lm_s_ = static_cast<float*>(uploadBytes("lm_head_scales"));
    }

    // Load experts.mtran.bin if MoE.
    if (moe_arch && std::filesystem::exists(dir + "/experts.mtran.bin")) {
      moe_mapped_.open(dir + "/experts.mtran.bin");
      if (moe_mapped_.size() < sizeof(CudaMoeHeader)) throw std::runtime_error("Invalid experts.mtran.bin size");
      std::memcpy(&moe_hdr_, moe_mapped_.data(), sizeof(CudaMoeHeader));
      if (std::memcmp(moe_hdr_.magic, "MTMOE001", 8) != 0 || moe_hdr_.version != 1) {
        throw std::runtime_error("Invalid MTMOE001 header");
      }
      moe_fp16_scales_ = (moe_hdr_.flags & 1u) != 0;
      moe_fused_gu_ = (moe_hdr_.flags & 2u) != 0;
      const std::size_t bpb = moe_hdr_.bits == 4 ? 32 : 16;
      const std::size_t sc_bytes = moe_fp16_scales_ ? 2 : 4;
      const std::size_t nb_h = moe_hdr_.hiddenSize / 64;
      const std::size_t nb_i = moe_hdr_.moeInterSize / 64;
      if (moe_fused_gu_) {
        moe_gate_q_bytes_ = 2 * static_cast<std::size_t>(moe_hdr_.moeInterSize) * nb_h * bpb;
        moe_gate_bytes_ = moe_gate_q_bytes_ + 2 * static_cast<std::size_t>(moe_hdr_.moeInterSize) * nb_h * sc_bytes;
        moe_up_q_bytes_ = 0;
        moe_up_bytes_ = 0;
      } else {
        moe_gate_q_bytes_ = static_cast<std::size_t>(moe_hdr_.moeInterSize) * nb_h * bpb;
        moe_gate_bytes_ = moe_gate_q_bytes_ + static_cast<std::size_t>(moe_hdr_.moeInterSize) * nb_h * sc_bytes;
        moe_up_q_bytes_ = moe_gate_q_bytes_;
        moe_up_bytes_ = moe_gate_bytes_;
      }
      moe_down_q_bytes_ = static_cast<std::size_t>(moe_hdr_.hiddenSize) * nb_i * bpb;
      moe_down_bytes_ = moe_down_q_bytes_ + static_cast<std::size_t>(moe_hdr_.hiddenSize) * nb_i * sc_bytes;
      moe_expert_stride_ = alignUp64(moe_gate_bytes_ + moe_up_bytes_ + moe_down_bytes_);
      moe_layer_bytes_ = static_cast<std::size_t>(moe_hdr_.numExperts) * moe_expert_stride_;

      std::size_t total_moe_bytes = 0;
      for (std::uint32_t l = 0; l < moe_hdr_.numLayers; ++l) {
        if (moe_hdr_.layerOffsets[l] != 0) total_moe_bytes += moe_layer_bytes_;
      }

      std::size_t free_mem = 0, total_mem = 0;
      CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));
      const std::size_t headroom = 2ULL * 1024 * 1024 * 1024;
      if (free_mem >= total_moe_bytes + headroom) {
        moe_in_vram_ = true;
      } else {
        // Try zero-copy mapped host registration on mmap.
        cudaError_t reg_err = cudaHostRegister(
            const_cast<std::uint8_t*>(moe_mapped_.data()), moe_mapped_.size(),
            cudaHostRegisterReadOnly | cudaHostRegisterMapped);
        if (reg_err == cudaSuccess) {
          moe_host_registered_ = true;
          void* dev_p = nullptr;
          if (cudaHostGetDevicePointer(&dev_p, const_cast<std::uint8_t*>(moe_mapped_.data()), 0) == cudaSuccess) {
            d_moe_mapped_base_ = static_cast<const std::uint8_t*>(dev_p);
          } else {
            cudaGetLastError();
          }
        } else {
          cudaGetLastError();
          // Graceful fallback: allocate mapped pinned host buffer if fits.
          if (cudaHostAlloc(&h_moe_pinned_, moe_mapped_.size(), cudaHostAllocMapped) == cudaSuccess) {
            std::memcpy(h_moe_pinned_, moe_mapped_.data(), moe_mapped_.size());
            void* dev_p = nullptr;
            if (cudaHostGetDevicePointer(&dev_p, h_moe_pinned_, 0) == cudaSuccess) {
              d_moe_mapped_base_ = static_cast<const std::uint8_t*>(dev_p);
            } else {
              cudaGetLastError();
            }
          } else {
            cudaGetLastError();
          }
        }
      }
      has_moe_ = true;
    }

    layers_.resize(cfg_.numHiddenLayers);
    max_inter_ = cfg_.intermediateSize;
    for (int i = 0; i < cfg_.numHiddenLayers; ++i) {
      const std::string p = "l" + std::to_string(i) + "_";
      auto& ly = layers_[i];
      ly.ln1 = static_cast<float*>(uploadBytes(p + "ln1"));
      ly.ln2 = static_cast<float*>(uploadBytes(p + "ln2"));
      ly.qn = static_cast<float*>(uploadBytes(p + "qn"));
      ly.kn = static_cast<float*>(uploadBytes(p + "kn"));
      ly.qkv_q4 = static_cast<std::uint8_t*>(uploadBytes(p + "qkv_q4"));
      ly.qkv_s = static_cast<float*>(uploadBytes(p + "qkv_scales"));
      ly.qkv_bias = static_cast<float*>(uploadOpt(p + "qkv_bias"));
      ly.o_q4 = static_cast<std::uint8_t*>(uploadBytes(p + "o_q4"));
      ly.o_s = static_cast<float*>(uploadBytes(p + "o_scales"));
      ly.gu_q4 = static_cast<std::uint8_t*>(uploadBytes(p + "gu_q4"));
      ly.gu_s = static_cast<float*>(uploadBytes(p + "gu_scales"));
      ly.d_q4 = static_cast<std::uint8_t*>(uploadBytes(p + "d_q4"));
      ly.d_s = static_cast<float*>(uploadBytes(p + "d_scales"));

      const auto& gu_ts = manifest_.tensors.at(p + "gu_q4");
      ly.inter = (!gu_ts.dims.empty()) ? static_cast<int>(gu_ts.dims[0] / 2) : cfg_.intermediateSize;
      max_inter_ = std::max(max_inter_, ly.inter);

      if (has_moe_ && i >= cfg_.firstMoeLayer &&
          static_cast<std::uint32_t>(i) < moe_hdr_.numLayers && moe_hdr_.layerOffsets[i] != 0) {
        ly.router_w = static_cast<float*>(uploadOpt(p + "router_w"));
        if (ly.router_w) {
          ly.is_moe = true;
          ly.router_bias = static_cast<float*>(uploadOpt(p + "router_bias"));
          if (moe_in_vram_) {
            void* d_layer = nullptr;
            CUDA_CHECK(cudaMalloc(&d_layer, moe_layer_bytes_));
            CUDA_CHECK(cudaMemcpy(d_layer, moe_mapped_.data() + moe_hdr_.layerOffsets[i], moe_layer_bytes_, cudaMemcpyHostToDevice));
            owned_ptrs_.push_back(d_layer);
            ly.d_moe_layer = static_cast<const std::uint8_t*>(d_layer);
          } else if (d_moe_mapped_base_) {
            ly.d_moe_layer = d_moe_mapped_base_ + moe_hdr_.layerOffsets[i];
          } else {
            throw std::runtime_error("Cannot map or upload MoE experts into CUDA memory");
          }
        }
      }
    }

    max_seq_ = std::min(std::max(cfg_.maxPositionEmbeddings, 2048), 8192);
    mapped_.close();
    if (moe_in_vram_ || h_moe_pinned_) moe_mapped_.close();
    ensureScratch(16, 16, 0);
  }

  ~CudaLlmEngine() {
    prefix_lru_.clear();
    for (auto& layer_vec : slot_k_caches_) {
      for (__half* p : layer_vec) if (p) cudaFree(p);
    }
    for (auto& layer_vec : slot_v_caches_) {
      for (__half* p : layer_vec) if (p) cudaFree(p);
    }
    if (d_k_ptrs_) cudaFree(d_k_ptrs_);
    if (d_v_ptrs_) cudaFree(d_v_ptrs_);
    if (d_pen_flags_) cudaFree(d_pen_flags_);
    if (d_dirty_pen_) cudaFree(d_dirty_pen_);
    for (void* p : owned_ptrs_) if (p) cudaFree(p);
    if (moe_host_registered_ && moe_mapped_.data()) cudaHostUnregister(const_cast<std::uint8_t*>(moe_mapped_.data()));
    if (h_moe_pinned_) cudaFreeHost(h_moe_pinned_);
    auto freePtr = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freePtr(d_in_ids_); freePtr(d_pos_ids_); freePtr(d_slot_ids_); freePtr(d_kv_wpos_);
    freePtr(d_shortlist_); freePtr(d_next_tokens_); freePtr(d_lm_indices_); freePtr(d_lm_slots_);
    freePtr(d_extra_pen_ids_); freePtr(d_extra_pen_offs_); freePtr(d_extra_pen_cnts_);
    freePtr(d_hidden_); freePtr(d_normed_); freePtr(d_lm_hidden_);
    freePtr(d_qkv_); freePtr(d_q_); freePtr(d_k_); freePtr(d_v_); freePtr(d_attn_);
    freePtr(d_branch_); freePtr(d_gu_); freePtr(d_act_);
    freePtr(d_xq_words_); freePtr(d_x_scales_); freePtr(d_x_sums_);
    freePtr(d_moe_xq_words_); freePtr(d_moe_x_scales_); freePtr(d_moe_x_sums_);
    freePtr(d_moe_top_exp_); freePtr(d_moe_top_w_);
    freePtr(d_moe_assign_exp_); freePtr(d_moe_assign_tok_); freePtr(d_moe_assign_w_);
    freePtr(d_moe_gu_); freePtr(d_moe_act_); freePtr(d_moe_aq_); freePtr(d_moe_as_); freePtr(d_moe_asum_);
    freePtr(d_moe_down_);
    freePtr(d_logits_); freePtr(d_argmax_vals_); freePtr(d_argmax_idx_);
  }

  const std::string& deviceName() const noexcept { return device_name_; }

  void translate(const FrameRequest& req, std::vector<std::int32_t>& out_tokens,
                 bool& prefix_hit, std::uint32_t& forward_calls,
                 std::uint32_t& accepted_drafts, float& prefill_ms, float& decode_ms) {
    BatchFrameRequest breq;
    breq.sharedPrefixIds = req.prefixIds;
    breq.shortlistIds = req.shortlistIds;
    breq.stopIds = req.stopIds;
    breq.eosTokenId = req.eosTokenId;
    breq.repetitionPenalty = req.repetitionPenalty;
    breq.ngramSpeculative = req.ngramSpeculative;
    breq.specDraftLen = req.specDraftLen;
    breq.items.push_back(BatchFrameItem{req.suffixIds, req.draftIds, req.maxNewTokens});
    std::vector<std::vector<std::int32_t>> batch_out;
    translateBatch(breq, batch_out, prefix_hit, forward_calls, accepted_drafts, prefill_ms, decode_ms);
    out_tokens = std::move(batch_out[0]);
  }

  void translateBatch(const BatchFrameRequest& req, std::vector<std::vector<std::int32_t>>& batch_out,
                      bool& prefix_hit, std::uint32_t& forward_calls,
                      std::uint32_t& accepted_drafts, float& prefill_ms, float& decode_ms) {
    if (req.items.empty()) throw std::runtime_error("Empty batch items");
    const std::size_t B = req.items.size();
    batch_out.assign(B, {});
    prefix_hit = false;
    forward_calls = 0;
    accepted_drafts = 0;
    prefill_ms = 0.0f;
    decode_ms = 0.0f;

    std::vector<std::int32_t> eff_prefix = req.sharedPrefixIds;
    std::vector<std::vector<std::int32_t>> eff_suffixes(B);
    for (std::size_t i = 0; i < B; ++i) {
      if (req.items[i].suffixIds.empty() && eff_prefix.empty()) throw std::runtime_error("Empty input tokens");
      eff_suffixes[i] = req.items[i].suffixIds;
    }
    if (!eff_prefix.empty()) {
      bool any_empty = false;
      for (std::size_t i = 0; i < B; ++i) if (eff_suffixes[i].empty()) any_empty = true;
      if (any_empty) {
        const std::int32_t last_p = eff_prefix.back();
        eff_prefix.pop_back();
        for (std::size_t i = 0; i < B; ++i) {
          if (eff_suffixes[i].empty()) eff_suffixes[i].push_back(last_p);
          else eff_suffixes[i].insert(eff_suffixes[i].begin(), last_p);
        }
      }
    }

    const std::size_t spec_k_max = std::min<std::size_t>(req.specDraftLen, 16);
    int max_needed = 0;
    std::size_t max_prefill_m = eff_prefix.size();
    std::size_t sum_suf = 0;
    for (std::size_t i = 0; i < B; ++i) {
      sum_suf += eff_suffixes[i].size();
      const int need = static_cast<int>(eff_prefix.size() + eff_suffixes[i].size() + req.items[i].maxNewTokens + spec_k_max + 4);
      max_needed = std::max(max_needed, need);
    }
    if (max_needed > max_seq_) {
      throw std::runtime_error("Prompt + generation exceeds allocated GPU max_seq");
    }
    max_prefill_m = std::max(max_prefill_m, sum_suf);

    ensureKvSlots(B, max_needed);
    ensurePenFlagsSlots(B);

    const bool do_rep = (req.repetitionPenalty != 1.0f);
    std::vector<std::int32_t> dirty_pen_offsets;
    auto markHostDirty = [&](std::int32_t tok, int slot) {
      if (do_rep && tok >= 0 && tok < cfg_.vocabSize) {
        dirty_pen_offsets.push_back(slot * cfg_.vocabSize + tok);
      }
    };

    int count = cfg_.vocabSize;
    std::int32_t* d_sl = nullptr;
    if (!req.shortlistIds.empty()) {
      ensureShortlistCap(req.shortlistIds.size());
      CUDA_CHECK(cudaMemcpyAsync(d_shortlist_, req.shortlistIds.data(), req.shortlistIds.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
      d_sl = d_shortlist_;
      count = static_cast<int>(req.shortlistIds.size());
    }
    ensureScratch(std::max<std::size_t>(max_prefill_m, B * (1 + spec_k_max)), std::max<std::size_t>(B * (1 + spec_k_max), 16), count);

    std::unordered_set<std::int32_t> stop_set(req.stopIds.begin(), req.stopIds.end());
    auto is_stop = [&](std::int32_t tok) { return tok == req.eosTokenId || stop_set.count(tok) != 0; };

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int> past_lens(B, 0);

    // 1) Shared Prefix KV lookup / prefill + broadcast.
    if (!eff_prefix.empty()) {
      const int plen = static_cast<int>(eff_prefix.size());
      const std::uint64_t h = hashPrefix32(eff_prefix);
      CudaPrefixEntry* hit = nullptr;
      for (auto it = prefix_lru_.begin(); it != prefix_lru_.end(); ++it) {
        if (it->hash == h && it->prefixIds == eff_prefix) {
          prefix_lru_.splice(prefix_lru_.begin(), prefix_lru_, it);
          hit = &prefix_lru_.front();
          break;
        }
      }
      if (hit) {
        prefix_hit = true;
        for (int l = 0; l < cfg_.numHiddenLayers; ++l) {
          for (int kvh = 0; kvh < cfg_.numKeyValueHeads; ++kvh) {
            const std::size_t src_off = static_cast<std::size_t>(kvh) * plen * cfg_.headDim;
            const std::size_t dst_off = static_cast<std::size_t>(kvh) * kv_seq_cap_ * cfg_.headDim;
            const std::size_t bytes = static_cast<std::size_t>(plen) * cfg_.headDim * sizeof(__half);
            CUDA_CHECK(cudaMemcpyAsync(slot_k_caches_[0][l] + dst_off, hit->d_keys[l] + src_off, bytes, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpyAsync(slot_v_caches_[0][l] + dst_off, hit->d_values[l] + src_off, bytes, cudaMemcpyDeviceToDevice));
          }
        }
      } else {
        std::vector<std::int32_t> ppos(plen);
        std::vector<int> pslot(plen, 0), pwpos(plen);
        for (int i = 0; i < plen; ++i) { ppos[i] = i; pwpos[i] = i; }
        forwardTokens(eff_prefix.data(), ppos.data(), pslot.data(), pwpos.data(), plen,
                      nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                      d_sl, count, req.repetitionPenalty, nullptr);
        forward_calls++;

        CudaPrefixEntry entry;
        entry.hash = h;
        entry.prefixIds = eff_prefix;
        entry.d_keys.resize(cfg_.numHiddenLayers, nullptr);
        entry.d_values.resize(cfg_.numHiddenLayers, nullptr);
        const std::size_t slice_bytes = static_cast<std::size_t>(cfg_.numKeyValueHeads) * plen * cfg_.headDim * sizeof(__half);
        for (int l = 0; l < cfg_.numHiddenLayers; ++l) {
          CUDA_CHECK(cudaMalloc(&entry.d_keys[l], slice_bytes));
          CUDA_CHECK(cudaMalloc(&entry.d_values[l], slice_bytes));
          for (int kvh = 0; kvh < cfg_.numKeyValueHeads; ++kvh) {
            const std::size_t src_off = static_cast<std::size_t>(kvh) * kv_seq_cap_ * cfg_.headDim;
            const std::size_t dst_off = static_cast<std::size_t>(kvh) * plen * cfg_.headDim;
            const std::size_t bytes = static_cast<std::size_t>(plen) * cfg_.headDim * sizeof(__half);
            CUDA_CHECK(cudaMemcpyAsync(entry.d_keys[l] + dst_off, slot_k_caches_[0][l] + src_off, bytes, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpyAsync(entry.d_values[l] + dst_off, slot_v_caches_[0][l] + src_off, bytes, cudaMemcpyDeviceToDevice));
          }
        }
        if (prefix_lru_.size() >= 16) prefix_lru_.pop_back();
        prefix_lru_.push_front(std::move(entry));
      }

      for (std::size_t s = 1; s < B; ++s) {
        for (int l = 0; l < cfg_.numHiddenLayers; ++l) {
          for (int kvh = 0; kvh < cfg_.numKeyValueHeads; ++kvh) {
            const std::size_t off = static_cast<std::size_t>(kvh) * kv_seq_cap_ * cfg_.headDim;
            const std::size_t bytes = static_cast<std::size_t>(plen) * cfg_.headDim * sizeof(__half);
            CUDA_CHECK(cudaMemcpyAsync(slot_k_caches_[s][l] + off, slot_k_caches_[0][l] + off, bytes, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpyAsync(slot_v_caches_[s][l] + off, slot_v_caches_[0][l] + off, bytes, cudaMemcpyDeviceToDevice));
          }
        }
      }
      std::fill(past_lens.begin(), past_lens.end(), plen);

      if (do_rep) {
        CUDA_CHECK(cudaMemcpyAsync(d_in_ids_, eff_prefix.data(), plen * sizeof(std::int32_t), cudaMemcpyHostToDevice));
        markPenFlagsSharedPrefixKernel<<<(plen + 255) / 256, 256>>>(d_in_ids_, plen, static_cast<int>(B), cfg_.vocabSize, d_pen_flags_);
        for (std::size_t s = 0; s < B; ++s) {
          for (std::int32_t tok : eff_prefix) markHostDirty(tok, static_cast<int>(s));
        }
      }
    }

    // 2) Packed Suffix Prefill.
    std::vector<std::int32_t> pack_toks, pack_pos, extra_pen_ids;
    std::vector<int> pack_slots, pack_wpos, pack_lm_idx, pack_lm_slots, extra_pen_offs, extra_pen_cnts;
    for (std::size_t i = 0; i < B; ++i) {
      const auto& suf = eff_suffixes[i];
      const int ex_off = static_cast<int>(extra_pen_ids.size());
      for (std::size_t j = 0; j < suf.size(); ++j) {
        pack_toks.push_back(suf[j]);
        pack_pos.push_back(past_lens[i] + static_cast<int>(j));
        pack_slots.push_back(static_cast<int>(i));
        pack_wpos.push_back(past_lens[i] + static_cast<int>(j));
        extra_pen_ids.push_back(suf[j]);
      }
      pack_lm_idx.push_back(static_cast<int>(pack_toks.size()) - 1);
      pack_lm_slots.push_back(static_cast<int>(i));
      extra_pen_offs.push_back(ex_off);
      extra_pen_cnts.push_back(static_cast<int>(suf.size()));
      past_lens[i] += static_cast<int>(suf.size());
    }

    std::vector<std::int32_t> cur_toks(B, 0);
    forwardTokens(pack_toks.data(), pack_pos.data(), pack_slots.data(), pack_wpos.data(), static_cast<int>(pack_toks.size()),
                  pack_lm_idx.data(), pack_lm_slots.data(), extra_pen_ids.data(), extra_pen_offs.data(), extra_pen_cnts.data(),
                  static_cast<int>(B), d_sl, count, req.repetitionPenalty, cur_toks.data());
    forward_calls++;
    if (do_rep) {
      markPenFlagsBatchKernel<<<(pack_toks.size() + 255) / 256, 256>>>(d_in_ids_, d_slot_ids_, static_cast<int>(pack_toks.size()), cfg_.vocabSize, d_pen_flags_);
      for (std::size_t k = 0; k < pack_toks.size(); ++k) markHostDirty(pack_toks[k], pack_slots[k]);
    }

    const auto t_prefill = std::chrono::steady_clock::now();
    prefill_ms = std::chrono::duration<float, std::milli>(t_prefill - t0).count();

    // 3) Active-Slot Batched Speculative Decode.
    std::vector<DraftSubsequenceMatcher> matchers(B);
    for (std::size_t i = 0; i < B; ++i) matchers[i].reset(req.items[i].draftIds);

    std::vector<std::size_t> active_slots;
    for (std::size_t i = 0; i < B; ++i) {
      if (!is_stop(cur_toks[i]) && req.items[i].maxNewTokens > 0) active_slots.push_back(i);
    }

    std::vector<std::vector<std::int32_t>> slot_drafts(B);
    std::vector<bool> slot_from_bergamot(B, false);
    std::vector<std::int32_t> step_toks, step_pos, step_next;
    std::vector<int> step_slots, step_wpos, step_lm_idx, step_lm_slots, step_ex_offs, step_ex_cnts;
    std::vector<int> slot_off(B), slot_len(B);

    while (!active_slots.empty()) {
      step_toks.clear(); step_pos.clear(); step_slots.clear(); step_wpos.clear();
      step_lm_idx.clear(); step_lm_slots.clear(); step_ex_offs.clear(); step_ex_cnts.clear();

      std::vector<std::size_t> run_slots;
      run_slots.reserve(active_slots.size());
      for (std::size_t s : active_slots) {
        const std::int32_t prev_tok = batch_out[s].empty() ? 0 : batch_out[s].back();
        const bool has_prev = !batch_out[s].empty();
        batch_out[s].push_back(cur_toks[s]);
        if (batch_out[s].size() >= req.items[s].maxNewTokens) continue;
        run_slots.push_back(s);

        const std::size_t rem = req.items[s].maxNewTokens - batch_out[s].size();
        const std::size_t k_budget = std::min(spec_k_max, rem);
        slot_drafts[s].clear();
        slot_from_bergamot[s] = false;
        if (k_budget > 0 && !matchers[s].empty()) {
          slot_from_bergamot[s] = matchers[s].propose(prev_tok, has_prev, cur_toks[s], k_budget, is_stop, slot_drafts[s]);
        }
        if (slot_drafts[s].empty() && k_budget > 0 && req.ngramSpeculative && active_slots.size() <= 4) {
          findNgramDraft32(eff_suffixes[s], batch_out[s], k_budget, req.eosTokenId, stop_set, slot_drafts[s]);
        }
      }
      if (run_slots.empty()) break;

      for (std::size_t s : run_slots) {
        const int K = static_cast<int>(slot_drafts[s].size());
        const int off = static_cast<int>(step_toks.size());
        slot_off[s] = off;
        slot_len[s] = 1 + K;
        step_toks.push_back(cur_toks[s]);
        step_pos.push_back(past_lens[s]);
        step_slots.push_back(static_cast<int>(s));
        step_wpos.push_back(past_lens[s]);
        for (int i = 0; i < K; ++i) {
          step_toks.push_back(slot_drafts[s][i]);
          step_pos.push_back(past_lens[s] + 1 + i);
          step_slots.push_back(static_cast<int>(s));
          step_wpos.push_back(past_lens[s] + 1 + i);
        }
      }
      const int M_step = static_cast<int>(step_toks.size());
      for (std::size_t s : run_slots) {
        const int off = slot_off[s];
        const int len = slot_len[s];
        for (int i = 0; i < len; ++i) {
          step_lm_idx.push_back(off + i);
          step_lm_slots.push_back(static_cast<int>(s));
          step_ex_offs.push_back(off);
          step_ex_cnts.push_back(i + 1);
        }
      }

      step_next.resize(M_step);
      forwardTokens(step_toks.data(), step_pos.data(), step_slots.data(), step_wpos.data(), M_step,
                    step_lm_idx.data(), step_lm_slots.data(), step_toks.data(), step_ex_offs.data(), step_ex_cnts.data(),
                    M_step, d_sl, count, req.repetitionPenalty, step_next.data());
      forward_calls++;

      std::vector<std::int32_t> acc_toks;
      std::vector<int> acc_slots;
      active_slots.clear();
      for (std::size_t s : run_slots) {
        const int off = slot_off[s];
        const int K = static_cast<int>(slot_drafts[s].size());
        int accepted = 0;
        std::int32_t bonus_tok = step_next[off];
        for (int i = 0; i < K; ++i) {
          if (step_next[off + i] == slot_drafts[s][i]) {
            accepted++;
            bonus_tok = step_next[off + i + 1];
          } else {
            bonus_tok = step_next[off + i];
            break;
          }
        }
        past_lens[s] += 1 + accepted;
        if (do_rep) {
          for (int i = 0; i < 1 + accepted; ++i) {
            acc_toks.push_back(step_toks[off + i]);
            acc_slots.push_back(static_cast<int>(s));
            markHostDirty(step_toks[off + i], static_cast<int>(s));
          }
        }
        for (int i = 0; i < accepted; ++i) batch_out[s].push_back(slot_drafts[s][i]);
        accepted_drafts += static_cast<std::uint32_t>(accepted);
        if (slot_from_bergamot[s]) matchers[s].advance(static_cast<std::size_t>(accepted));
        cur_toks[s] = bonus_tok;
        if (!is_stop(bonus_tok) && batch_out[s].size() < req.items[s].maxNewTokens) {
          active_slots.push_back(s);
        }
      }
      if (do_rep && !acc_toks.empty()) {
        CUDA_CHECK(cudaMemcpyAsync(d_in_ids_, acc_toks.data(), acc_toks.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpyAsync(d_slot_ids_, acc_slots.data(), acc_slots.size() * sizeof(int), cudaMemcpyHostToDevice));
        markPenFlagsBatchKernel<<<(acc_toks.size() + 255) / 256, 256>>>(
            d_in_ids_, d_slot_ids_, static_cast<int>(acc_toks.size()), cfg_.vocabSize, d_pen_flags_);
      }
    }

    // Clear ONLY touched penalty flags (zero memset overhead when rep_penalty == 1.0 or small dirty list!).
    if (!dirty_pen_offsets.empty()) {
      std::sort(dirty_pen_offsets.begin(), dirty_pen_offsets.end());
      dirty_pen_offsets.erase(std::unique(dirty_pen_offsets.begin(), dirty_pen_offsets.end()), dirty_pen_offsets.end());
      if (dirty_pen_offsets.size() <= dirty_pen_cap_) {
        CUDA_CHECK(cudaMemcpyAsync(d_dirty_pen_, dirty_pen_offsets.data(), dirty_pen_offsets.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
        clearPenFlagsListKernel<<<(dirty_pen_offsets.size() + 255) / 256, 256>>>(
            d_dirty_pen_, static_cast<int>(dirty_pen_offsets.size()), d_pen_flags_);
      } else {
        CUDA_CHECK(cudaMemsetAsync(d_pen_flags_, 0, pen_flags_slots_ * static_cast<std::size_t>(cfg_.vocabSize)));
      }
    }

    const auto t_end = std::chrono::steady_clock::now();
    decode_ms = std::chrono::duration<float, std::milli>(t_end - t_prefill).count();
  }

 private:
  void ensureKvSlots(std::size_t num_slots, int needed_seq) {
    const int target_seq = std::min(max_seq_, std::max(256, ((needed_seq + 255) / 256) * 256));
    const int L = cfg_.numHiddenLayers;
    if (target_seq > kv_seq_cap_) {
      const std::size_t new_elems = static_cast<std::size_t>(cfg_.numKeyValueHeads) * target_seq * cfg_.headDim;
      for (std::size_t s = 0; s < slot_k_caches_.size(); ++s) {
        for (int l = 0; l < L; ++l) {
          __half* nk = nullptr;
          __half* nv = nullptr;
          CUDA_CHECK(cudaMalloc(&nk, new_elems * sizeof(__half)));
          CUDA_CHECK(cudaMalloc(&nv, new_elems * sizeof(__half)));
          if (kv_seq_cap_ > 0) {
            for (int h = 0; h < cfg_.numKeyValueHeads; ++h) {
              const std::size_t src_off = static_cast<std::size_t>(h) * kv_seq_cap_ * cfg_.headDim;
              const std::size_t dst_off = static_cast<std::size_t>(h) * target_seq * cfg_.headDim;
              const std::size_t bytes = static_cast<std::size_t>(kv_seq_cap_) * cfg_.headDim * sizeof(__half);
              CUDA_CHECK(cudaMemcpy(nk + dst_off, slot_k_caches_[s][l] + src_off, bytes, cudaMemcpyDeviceToDevice));
              CUDA_CHECK(cudaMemcpy(nv + dst_off, slot_v_caches_[s][l] + src_off, bytes, cudaMemcpyDeviceToDevice));
            }
          }
          cudaFree(slot_k_caches_[s][l]);
          cudaFree(slot_v_caches_[s][l]);
          slot_k_caches_[s][l] = nk;
          slot_v_caches_[s][l] = nv;
        }
      }
      kv_seq_cap_ = target_seq;
    }

    bool ptrs_dirty = (num_slots > slot_k_caches_.size());
    if (ptrs_dirty) {
      const std::size_t old_slots = slot_k_caches_.size();
      const std::size_t elems = static_cast<std::size_t>(cfg_.numKeyValueHeads) * kv_seq_cap_ * cfg_.headDim;
      slot_k_caches_.resize(num_slots);
      slot_v_caches_.resize(num_slots);
      for (std::size_t s = old_slots; s < num_slots; ++s) {
        slot_k_caches_[s].resize(L, nullptr);
        slot_v_caches_[s].resize(L, nullptr);
        for (int l = 0; l < L; ++l) {
          CUDA_CHECK(cudaMalloc(&slot_k_caches_[s][l], elems * sizeof(__half)));
          CUDA_CHECK(cudaMalloc(&slot_v_caches_[s][l], elems * sizeof(__half)));
        }
      }
      if (d_k_ptrs_) cudaFree(d_k_ptrs_);
      if (d_v_ptrs_) cudaFree(d_v_ptrs_);
      CUDA_CHECK(cudaMalloc(&d_k_ptrs_, static_cast<std::size_t>(L) * num_slots * sizeof(__half*)));
      CUDA_CHECK(cudaMalloc(&d_v_ptrs_, static_cast<std::size_t>(L) * num_slots * sizeof(__half*)));
      std::vector<__half*> hk(static_cast<std::size_t>(L) * num_slots);
      std::vector<__half*> hv(static_cast<std::size_t>(L) * num_slots);
      for (int l = 0; l < L; ++l) {
        for (std::size_t s = 0; s < num_slots; ++s) {
          hk[static_cast<std::size_t>(l) * num_slots + s] = slot_k_caches_[s][l];
          hv[static_cast<std::size_t>(l) * num_slots + s] = slot_v_caches_[s][l];
        }
      }
      CUDA_CHECK(cudaMemcpy(d_k_ptrs_, hk.data(), hk.size() * sizeof(__half*), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_v_ptrs_, hv.data(), hv.size() * sizeof(__half*), cudaMemcpyHostToDevice));
    }
  }

  void ensurePenFlagsSlots(std::size_t num_slots) {
    if (num_slots <= pen_flags_slots_) return;
    if (d_pen_flags_) cudaFree(d_pen_flags_);
    const std::size_t total = num_slots * static_cast<std::size_t>(cfg_.vocabSize);
    CUDA_CHECK(cudaMalloc(&d_pen_flags_, total));
    CUDA_CHECK(cudaMemset(d_pen_flags_, 0, total));
    pen_flags_slots_ = num_slots;
    if (!d_dirty_pen_) {
      dirty_pen_cap_ = 16384;
      CUDA_CHECK(cudaMalloc(&d_dirty_pen_, dirty_pen_cap_ * sizeof(std::int32_t)));
    }
  }

  void ensureShortlistCap(std::size_t n) {
    if (n <= shortlist_cap_) return;
    if (d_shortlist_) cudaFree(d_shortlist_);
    CUDA_CHECK(cudaMalloc(&d_shortlist_, n * sizeof(std::int32_t)));
    shortlist_cap_ = n;
  }

  void ensureScratch(std::size_t M, std::size_t M_lm, int count = 0) {
    if (M > scratch_m_) {
      const std::size_t new_m = std::max<std::size_t>(M, 16);
      auto reallocBuf = [](auto*& ptr, std::size_t bytes) {
        if (ptr) cudaFree(ptr);
        CUDA_CHECK(cudaMalloc(&ptr, bytes));
      };
      const int H = cfg_.hiddenSize;
      const int q_dim = cfg_.numAttentionHeads * cfg_.headDim;
      const int kv_dim = cfg_.numKeyValueHeads * cfg_.headDim;
      const int max_k = std::max({H, q_dim, max_inter_});
      const int max_nb = max_k / 64;
      reallocBuf(d_in_ids_, new_m * sizeof(std::int32_t));
      reallocBuf(d_pos_ids_, new_m * sizeof(std::int32_t));
      reallocBuf(d_slot_ids_, new_m * sizeof(int));
      reallocBuf(d_kv_wpos_, new_m * sizeof(int));
      reallocBuf(d_hidden_, new_m * H * sizeof(float));
      reallocBuf(d_normed_, new_m * H * sizeof(float));
      reallocBuf(d_qkv_, new_m * (q_dim + 2 * kv_dim) * sizeof(float));
      reallocBuf(d_q_, new_m * q_dim * sizeof(float));
      reallocBuf(d_k_, new_m * kv_dim * sizeof(float));
      reallocBuf(d_v_, new_m * kv_dim * sizeof(float));
      reallocBuf(d_attn_, new_m * q_dim * sizeof(float));
      reallocBuf(d_branch_, new_m * H * sizeof(float));
      reallocBuf(d_gu_, new_m * 2 * max_inter_ * sizeof(float));
      reallocBuf(d_act_, new_m * max_inter_ * sizeof(float));
      reallocBuf(d_xq_words_, new_m * max_nb * 16 * sizeof(std::int32_t));
      reallocBuf(d_x_scales_, new_m * max_nb * sizeof(float));
      reallocBuf(d_x_sums_, new_m * max_nb * sizeof(std::int32_t));
      if (has_moe_) {
        const int top_k = std::max(1, cfg_.numExpertsPerTok > 0 ? cfg_.numExpertsPerTok : static_cast<int>(moe_hdr_.topK));
        const int moe_i = static_cast<int>(moe_hdr_.moeInterSize);
        const int moe_nb_h = H / 64;
        const int moe_nb_i = moe_i / 64;
        const std::size_t max_a = new_m * static_cast<std::size_t>(top_k);
        reallocBuf(d_moe_xq_words_, new_m * moe_nb_h * 16 * sizeof(std::int32_t));
        reallocBuf(d_moe_x_scales_, new_m * moe_nb_h * sizeof(float));
        reallocBuf(d_moe_x_sums_, new_m * moe_nb_h * sizeof(std::int32_t));
        reallocBuf(d_moe_top_exp_, max_a * sizeof(int));
        reallocBuf(d_moe_top_w_, max_a * sizeof(float));
        reallocBuf(d_moe_assign_exp_, max_a * sizeof(int));
        reallocBuf(d_moe_assign_tok_, max_a * sizeof(int));
        reallocBuf(d_moe_assign_w_, max_a * sizeof(float));
        reallocBuf(d_moe_gu_, max_a * 2 * moe_i * sizeof(float));
        reallocBuf(d_moe_act_, max_a * moe_i * sizeof(float));
        reallocBuf(d_moe_aq_, max_a * moe_nb_i * 16 * sizeof(std::int32_t));
        reallocBuf(d_moe_as_, max_a * moe_nb_i * sizeof(float));
        reallocBuf(d_moe_asum_, max_a * moe_nb_i * sizeof(std::int32_t));
        reallocBuf(d_moe_down_, max_a * H * sizeof(float));
      }
      scratch_m_ = new_m;
    }
    if (M_lm > scratch_lm_) {
      const std::size_t new_lm = std::max<std::size_t>(M_lm, 16);
      auto reallocBuf = [](auto*& ptr, std::size_t bytes) {
        if (ptr) cudaFree(ptr);
        CUDA_CHECK(cudaMalloc(&ptr, bytes));
      };
      reallocBuf(d_next_tokens_, new_lm * sizeof(std::int32_t));
      reallocBuf(d_lm_indices_, new_lm * sizeof(int));
      reallocBuf(d_lm_slots_, new_lm * sizeof(int));
      reallocBuf(d_lm_hidden_, new_lm * cfg_.hiddenSize * sizeof(float));
      reallocBuf(d_extra_pen_offs_, new_lm * sizeof(int));
      reallocBuf(d_extra_pen_cnts_, new_lm * sizeof(int));
      reallocBuf(d_argmax_vals_, new_lm * 128 * sizeof(float));
      reallocBuf(d_argmax_idx_, new_lm * 128 * sizeof(int));
      scratch_lm_ = new_lm;
      logits_cap_ = 0;
    }
    if (extra_pen_cap_ < M * 32) {
      if (d_extra_pen_ids_) cudaFree(d_extra_pen_ids_);
      extra_pen_cap_ = std::max<std::size_t>(M * 32, 4096);
      CUDA_CHECK(cudaMalloc(&d_extra_pen_ids_, extra_pen_cap_ * sizeof(std::int32_t)));
    }
    const std::size_t need_logits = scratch_lm_ * static_cast<std::size_t>(std::max(count, cfg_.vocabSize));
    if (need_logits > logits_cap_) {
      if (d_logits_) cudaFree(d_logits_);
      CUDA_CHECK(cudaMalloc(&d_logits_, need_logits * sizeof(float)));
      logits_cap_ = need_logits;
    }
  }

  void launchQ4Matmul(const float* x, const std::uint8_t* wq, const float* ws,
                      const float* bias, int M, int N, int K, float* out) {
    if (M == 1) {
      q4GemvDp4aKernel<false><<<(N + 15) / 16, 256>>>(x, wq, ws, bias, N, K, out);
    } else if (M <= 16) {
      quantizeQ8EvenOddKernel<<<dim3(K >> 6, M), 32>>>(x, M, K, d_xq_words_, d_x_scales_, d_x_sums_);
      q4GemmDp4aKernel<16, false><<<dim3((N + 63) / 64, 1), 256>>>(
          d_xq_words_, d_x_scales_, d_x_sums_, wq, ws, bias, M, N, K, out);
    } else {
      quantizeQ8EvenOddKernel<<<dim3(K >> 6, M), 32>>>(x, M, K, d_xq_words_, d_x_scales_, d_x_sums_);
      q4GemmDp4aKernel<32, false><<<dim3((N + 63) / 64, (M + 31) / 32), 256>>>(
          d_xq_words_, d_x_scales_, d_x_sums_, wq, ws, bias, M, N, K, out);
    }
  }

  void forwardTokens(
      const std::int32_t* token_ids,
      const std::int32_t* pos_ids,
      const int* slot_ids,
      const int* kv_write_pos,
      int M,
      const int* lm_indices,
      const int* lm_slots,
      const std::int32_t* extra_pen_ids,
      const int* extra_pen_offs,
      const int* extra_pen_cnts,
      int M_lm,
      const std::int32_t* d_sl,
      int count,
      float rep_penalty,
      std::int32_t* out_next_tokens) {
    const int H = cfg_.hiddenSize;
    const int q_dim = cfg_.numAttentionHeads * cfg_.headDim;
    const int kv_dim = cfg_.numKeyValueHeads * cfg_.headDim;
    const int qkv_dim = q_dim + 2 * kv_dim;
    const int num_slots = static_cast<int>(slot_k_caches_.size());

    CUDA_CHECK(cudaMemcpyAsync(d_in_ids_, token_ids, M * sizeof(std::int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpyAsync(d_pos_ids_, pos_ids, M * sizeof(std::int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpyAsync(d_slot_ids_, slot_ids, M * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpyAsync(d_kv_wpos_, kv_write_pos, M * sizeof(int), cudaMemcpyHostToDevice));

    gatherEmbQ4Kernel<<<dim3((H + 255) / 256, M), 256>>>(d_emb_q4_, d_emb_s_, d_in_ids_, H, cfg_.vocabSize, M, d_hidden_);
    rmsNormKernel<<<M, 256>>>(d_hidden_, layers_[0].ln1, H, cfg_.rmsNormEps, d_normed_);

    for (int l = 0; l < cfg_.numHiddenLayers; ++l) {
      const auto& ly = layers_[l];
      const int inter = ly.inter;

      launchQ4Matmul(d_normed_, ly.qkv_q4, ly.qkv_s, ly.qkv_bias, M, qkv_dim, H, d_qkv_);

      const int total_heads = cfg_.numAttentionHeads + 2 * cfg_.numKeyValueHeads;
      const int rope_threads = std::max(32, cfg_.headDim / 2);
      hunyuanRopeQkNormKernel<<<dim3(total_heads, M), rope_threads>>>(
          d_qkv_, d_pos_ids_, d_cos_, d_sin_, ly.qn, ly.kn,
          cfg_.numAttentionHeads, cfg_.numKeyValueHeads, cfg_.headDim, cfg_.rmsNormEps,
          cfg_.qkNormBeforeRope ? 1 : 0, M,
          d_q_, d_k_, d_v_);

      writeKvCacheF16BatchKernel<<<(M * kv_dim + 255) / 256, 256>>>(
          d_k_, d_v_, d_slot_ids_, d_kv_wpos_, M, cfg_.numKeyValueHeads, kv_seq_cap_, cfg_.headDim,
          d_k_ptrs_ + static_cast<std::size_t>(l) * num_slots,
          d_v_ptrs_ + static_cast<std::size_t>(l) * num_slots);

      gqaAttentionF16BatchKernel<<<dim3(cfg_.numAttentionHeads, M), cfg_.headDim>>>(
          d_q_,
          d_k_ptrs_ + static_cast<std::size_t>(l) * num_slots,
          d_v_ptrs_ + static_cast<std::size_t>(l) * num_slots,
          d_slot_ids_, d_kv_wpos_, M, cfg_.numAttentionHeads, cfg_.numKeyValueHeads,
          kv_seq_cap_, cfg_.headDim, d_attn_);

      launchQ4Matmul(d_attn_, ly.o_q4, ly.o_s, nullptr, M, H, q_dim, d_branch_);
      skipRmsNormKernel<<<M, 256>>>(d_hidden_, d_branch_, ly.ln2, H, cfg_.rmsNormEps, d_normed_);

      launchQ4Matmul(d_normed_, ly.gu_q4, ly.gu_s, nullptr, M, 2 * inter, H, d_gu_);
      swigluKernel<<<(M * inter + 255) / 256, 256>>>(d_gu_, inter, M, d_act_);
      launchQ4Matmul(d_act_, ly.d_q4, ly.d_s, nullptr, M, H, inter, d_branch_);

      if (ly.is_moe) {
        const int E = static_cast<int>(moe_hdr_.numExperts);
        const int moe_i = static_cast<int>(moe_hdr_.moeInterSize);
        const int top_k = std::max(1, cfg_.numExpertsPerTok > 0 ? cfg_.numExpertsPerTok : static_cast<int>(moe_hdr_.topK));
        const float route_scale = cfg_.routerScalingFactor > 0.0f ? cfg_.routerScalingFactor : moe_hdr_.routeScale;
        const int num_assign = M * top_k;

        moeRouterTopKKernel<<<M, 256>>>(
            d_normed_, ly.router_w, ly.router_bias, M, H, E, top_k, route_scale,
            d_moe_top_exp_, d_moe_top_w_);

        // Quantize d_normed_ for MoE bit width.
        if (moe_hdr_.bits == 4) {
          quantizeQ8EvenOddKernel<<<dim3(H >> 6, M), 32>>>(d_normed_, M, H, d_moe_xq_words_, d_moe_x_scales_, d_moe_x_sums_);
        } else {
          quantizeQ8Mod4Kernel<<<dim3(H >> 6, M), 32>>>(d_normed_, M, H, d_moe_xq_words_, d_moe_x_scales_, d_moe_x_sums_);
        }

        // Build flat assignment arrays on host (or trivial when M==1) so experts are launched in 1 batch!
        std::vector<int> h_top_exp(num_assign);
        std::vector<float> h_top_w(num_assign);
        CUDA_CHECK(cudaMemcpy(h_top_exp.data(), d_moe_top_exp_, num_assign * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_top_w.data(), d_moe_top_w_, num_assign * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<int> h_tok(num_assign);
        for (int m = 0; m < M; ++m) {
          for (int k = 0; k < top_k; ++k) h_tok[m * top_k + k] = m;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_moe_assign_exp_, h_top_exp.data(), num_assign * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpyAsync(d_moe_assign_tok_, h_tok.data(), num_assign * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpyAsync(d_moe_assign_w_, h_top_w.data(), num_assign * sizeof(float), cudaMemcpyHostToDevice));

        auto launchGu = [&](auto bits_tag, auto fp16_tag, auto fused_tag) {
          moeExpertsBatchGateUpKernel<decltype(bits_tag)::value, decltype(fp16_tag)::value, decltype(fused_tag)::value>
              <<<dim3((2 * moe_i + 15) / 16, num_assign), 256>>>(
                  d_moe_xq_words_, d_moe_x_scales_, d_moe_x_sums_,
                  ly.d_moe_layer, moe_expert_stride_, moe_gate_q_bytes_, moe_gate_bytes_, moe_up_q_bytes_,
                  d_moe_assign_exp_, d_moe_assign_tok_, num_assign, H, moe_i, d_moe_gu_);
        };
        auto launchDown = [&](auto bits_tag, auto fp16_tag) {
          moeExpertsBatchDownKernel<decltype(bits_tag)::value, decltype(fp16_tag)::value>
              <<<dim3((H + 15) / 16, num_assign), 256>>>(
                  d_moe_aq_, d_moe_as_, d_moe_asum_,
                  ly.d_moe_layer, moe_expert_stride_, moe_gate_bytes_ + moe_up_bytes_, moe_down_q_bytes_,
                  d_moe_assign_exp_, d_moe_assign_w_, num_assign, H, moe_i, d_moe_down_);
        };

        if (moe_hdr_.bits == 4) {
          if (moe_fp16_scales_) {
            if (moe_fused_gu_) launchGu(std::integral_constant<int, 4>{}, std::true_type{}, std::true_type{});
            else launchGu(std::integral_constant<int, 4>{}, std::true_type{}, std::false_type{});
          } else {
            if (moe_fused_gu_) launchGu(std::integral_constant<int, 4>{}, std::false_type{}, std::true_type{});
            else launchGu(std::integral_constant<int, 4>{}, std::false_type{}, std::false_type{});
          }
        } else {
          if (moe_fp16_scales_) {
            if (moe_fused_gu_) launchGu(std::integral_constant<int, 2>{}, std::true_type{}, std::true_type{});
            else launchGu(std::integral_constant<int, 2>{}, std::true_type{}, std::false_type{});
          } else {
            if (moe_fused_gu_) launchGu(std::integral_constant<int, 2>{}, std::false_type{}, std::true_type{});
            else launchGu(std::integral_constant<int, 2>{}, std::false_type{}, std::false_type{});
          }
        }

        swigluKernel<<<(num_assign * moe_i + 255) / 256, 256>>>(d_moe_gu_, moe_i, num_assign, d_moe_act_);
        if (moe_hdr_.bits == 4) {
          quantizeQ8EvenOddKernel<<<dim3(moe_i >> 6, num_assign), 32>>>(d_moe_act_, num_assign, moe_i, d_moe_aq_, d_moe_as_, d_moe_asum_);
          if (moe_fp16_scales_) launchDown(std::integral_constant<int, 4>{}, std::true_type{});
          else launchDown(std::integral_constant<int, 4>{}, std::false_type{});
        } else {
          quantizeQ8Mod4Kernel<<<dim3(moe_i >> 6, num_assign), 32>>>(d_moe_act_, num_assign, moe_i, d_moe_aq_, d_moe_as_, d_moe_asum_);
          if (moe_fp16_scales_) launchDown(std::integral_constant<int, 2>{}, std::true_type{});
          else launchDown(std::integral_constant<int, 2>{}, std::false_type{});
        }

        moeAccumReduceKernel<<<(M * H + 255) / 256, 256>>>(d_moe_down_, M, top_k, H, d_branch_);
      }

      const float* next_ln = (l + 1 < cfg_.numHiddenLayers) ? layers_[l + 1].ln1 : d_final_ln_;
      skipRmsNormKernel<<<M, 256>>>(d_hidden_, d_branch_, next_ln, H, cfg_.rmsNormEps, d_normed_);
    }

    if (M_lm <= 0 || !out_next_tokens) return;

    const float* lm_x = d_normed_;
    if (M_lm != M) {
      CUDA_CHECK(cudaMemcpyAsync(d_lm_indices_, lm_indices, M_lm * sizeof(int), cudaMemcpyHostToDevice));
      gatherRowsKernel<<<(M_lm * H + 255) / 256, 256>>>(d_normed_, d_lm_indices_, M_lm, H, d_lm_hidden_);
      lm_x = d_lm_hidden_;
    }

    const int argmax_chunks = std::min(128, std::max(1, (count + 255) / 256));
    if (M_lm == 1) {
      const int ex_cnt = extra_pen_cnts ? extra_pen_cnts[0] : 0;
      const int ex_off = extra_pen_offs ? extra_pen_offs[0] : 0;
      if (ex_cnt > 0 && extra_pen_ids) {
        if (static_cast<std::size_t>(ex_cnt) > extra_pen_cap_) {
          cudaFree(d_extra_pen_ids_);
          extra_pen_cap_ = static_cast<std::size_t>(ex_cnt);
          CUDA_CHECK(cudaMalloc(&d_extra_pen_ids_, extra_pen_cap_ * sizeof(std::int32_t)));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_extra_pen_ids_, extra_pen_ids + ex_off, ex_cnt * sizeof(std::int32_t), cudaMemcpyHostToDevice));
      }
      const int slot = lm_slots ? lm_slots[0] : 0;
      shortlistLmHeadQ4Dp4aGemvKernel<<<(count + 15) / 16, 256>>>(
          lm_x, d_lm_q4_, d_lm_s_, d_sl,
          d_pen_flags_ + static_cast<std::size_t>(slot) * cfg_.vocabSize,
          d_extra_pen_ids_, ex_cnt, rep_penalty, count, H, d_logits_);
    } else {
      quantizeQ8EvenOddKernel<<<dim3(H >> 6, M_lm), 32>>>(lm_x, M_lm, H, d_xq_words_, d_x_scales_, d_x_sums_);
      CUDA_CHECK(cudaMemcpyAsync(d_lm_slots_, lm_slots, M_lm * sizeof(int), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpyAsync(d_extra_pen_offs_, extra_pen_offs, M_lm * sizeof(int), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpyAsync(d_extra_pen_cnts_, extra_pen_cnts, M_lm * sizeof(int), cudaMemcpyHostToDevice));
      int total_ex = 0;
      for (int i = 0; i < M_lm; ++i) total_ex = std::max(total_ex, extra_pen_offs[i] + extra_pen_cnts[i]);
      if (total_ex > 0 && extra_pen_ids) {
        if (static_cast<std::size_t>(total_ex) > extra_pen_cap_) {
          cudaFree(d_extra_pen_ids_);
          extra_pen_cap_ = static_cast<std::size_t>(total_ex);
          CUDA_CHECK(cudaMalloc(&d_extra_pen_ids_, extra_pen_cap_ * sizeof(std::int32_t)));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_extra_pen_ids_, extra_pen_ids, total_ex * sizeof(std::int32_t), cudaMemcpyHostToDevice));
      }
      if (M_lm <= 16) {
        shortlistLmHeadQ4Dp4aGemmKernel<16><<<dim3((count + 63) / 64, 1), 256>>>(
            d_xq_words_, d_x_scales_, d_x_sums_, d_lm_q4_, d_lm_s_, d_sl,
            d_pen_flags_, d_lm_slots_, d_extra_pen_ids_, d_extra_pen_offs_, d_extra_pen_cnts_,
            rep_penalty, M_lm, count, H, cfg_.vocabSize, d_logits_);
      } else {
        shortlistLmHeadQ4Dp4aGemmKernel<32><<<dim3((count + 63) / 64, (M_lm + 31) / 32), 256>>>(
            d_xq_words_, d_x_scales_, d_x_sums_, d_lm_q4_, d_lm_s_, d_sl,
            d_pen_flags_, d_lm_slots_, d_extra_pen_ids_, d_extra_pen_offs_, d_extra_pen_cnts_,
            rep_penalty, M_lm, count, H, cfg_.vocabSize, d_logits_);
      }
    }

    argmaxStage1Kernel<<<dim3(argmax_chunks, M_lm), 256>>>(d_logits_, M_lm, count, d_argmax_vals_, d_argmax_idx_);
    argmaxStage2Kernel<<<M_lm, 128>>>(d_argmax_vals_, d_argmax_idx_, d_sl, argmax_chunks, M_lm, d_next_tokens_);
    CUDA_CHECK(cudaMemcpy(out_next_tokens, d_next_tokens_, M_lm * sizeof(std::int32_t), cudaMemcpyDeviceToHost));
  }

  std::string device_name_;
  Manifest manifest_;
  ArchConfig cfg_;
  MappedDataFile mapped_;
  MappedDataFile moe_mapped_;
  CudaMoeHeader moe_hdr_{};
  bool has_moe_ = false;
  bool moe_fp16_scales_ = false;
  bool moe_fused_gu_ = false;
  bool moe_in_vram_ = false;
  bool moe_host_registered_ = false;
  void* h_moe_pinned_ = nullptr;
  const std::uint8_t* d_moe_mapped_base_ = nullptr;
  std::size_t moe_gate_q_bytes_ = 0, moe_gate_bytes_ = 0;
  std::size_t moe_up_q_bytes_ = 0, moe_up_bytes_ = 0;
  std::size_t moe_down_q_bytes_ = 0, moe_down_bytes_ = 0;
  std::size_t moe_expert_stride_ = 0, moe_layer_bytes_ = 0;
  int max_inter_ = 0;

  std::vector<void*> owned_ptrs_;
  std::uint8_t* d_emb_q4_ = nullptr;
  float* d_emb_s_ = nullptr;
  float* d_cos_ = nullptr;
  float* d_sin_ = nullptr;
  float* d_final_ln_ = nullptr;
  std::uint8_t* d_lm_q4_ = nullptr;
  float* d_lm_s_ = nullptr;
  std::vector<DeviceLayer> layers_;

  int max_seq_ = 2048;
  int kv_seq_cap_ = 0;
  std::vector<std::vector<__half*>> slot_k_caches_;
  std::vector<std::vector<__half*>> slot_v_caches_;
  __half** d_k_ptrs_ = nullptr;
  __half** d_v_ptrs_ = nullptr;

  std::uint8_t* d_pen_flags_ = nullptr;
  std::size_t pen_flags_slots_ = 0;
  std::int32_t* d_dirty_pen_ = nullptr;
  std::size_t dirty_pen_cap_ = 0;

  std::size_t scratch_m_ = 0, scratch_lm_ = 0, logits_cap_ = 0, shortlist_cap_ = 0, extra_pen_cap_ = 0;
  std::int32_t* d_in_ids_ = nullptr;
  std::int32_t* d_pos_ids_ = nullptr;
  int* d_slot_ids_ = nullptr;
  int* d_kv_wpos_ = nullptr;
  std::int32_t* d_shortlist_ = nullptr;
  std::int32_t* d_next_tokens_ = nullptr;
  int* d_lm_indices_ = nullptr;
  int* d_lm_slots_ = nullptr;
  std::int32_t* d_extra_pen_ids_ = nullptr;
  int* d_extra_pen_offs_ = nullptr;
  int* d_extra_pen_cnts_ = nullptr;

  float* d_hidden_ = nullptr;
  float* d_normed_ = nullptr;
  float* d_lm_hidden_ = nullptr;
  float* d_qkv_ = nullptr;
  float* d_q_ = nullptr;
  float* d_k_ = nullptr;
  float* d_v_ = nullptr;
  float* d_attn_ = nullptr;
  float* d_branch_ = nullptr;
  float* d_gu_ = nullptr;
  float* d_act_ = nullptr;
  std::int32_t* d_xq_words_ = nullptr;
  float* d_x_scales_ = nullptr;
  std::int32_t* d_x_sums_ = nullptr;

  std::int32_t* d_moe_xq_words_ = nullptr;
  float* d_moe_x_scales_ = nullptr;
  std::int32_t* d_moe_x_sums_ = nullptr;
  int* d_moe_top_exp_ = nullptr;
  float* d_moe_top_w_ = nullptr;
  int* d_moe_assign_exp_ = nullptr;
  int* d_moe_assign_tok_ = nullptr;
  float* d_moe_assign_w_ = nullptr;
  float* d_moe_gu_ = nullptr;
  float* d_moe_act_ = nullptr;
  std::int32_t* d_moe_aq_ = nullptr;
  float* d_moe_as_ = nullptr;
  std::int32_t* d_moe_asum_ = nullptr;
  float* d_moe_down_ = nullptr;

  float* d_logits_ = nullptr;
  float* d_argmax_vals_ = nullptr;
  int* d_argmax_idx_ = nullptr;

  std::list<CudaPrefixEntry> prefix_lru_;
};

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 2 && std::strcmp(argv[1], "--check") == 0) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
      std::cerr << "No CUDA device available\n";
      return 1;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || cudaFree(nullptr) != cudaSuccess) {
      std::cerr << "CUDA initialization failed\n";
      return 1;
    }
    std::cout << "GPU_RUNTIME_OK " << prop.name << "\n";
    return 0;
  }

  initBinaryStdio();
  if (argc < 2) {
    sendStartupStatus(1, "Usage: hy-mt3-cuda-worker <model-dir> [memLimitMb]");
    return 1;
  }

  std::unique_ptr<CudaLlmEngine> engine;
  try {
    engine = std::make_unique<CudaLlmEngine>(argv[1]);
    sendStartupStatus(0, engine->deviceName());
  } catch (const std::exception& e) {
    sendStartupStatus(1, e.what());
    return 1;
  }

  std::uint32_t cmd = 0;
  FrameRequest single_req;
  BatchFrameRequest batch_req;
  std::vector<std::int32_t> tokens;
  std::vector<std::vector<std::int32_t>> batch_tokens;
  while (readAnyFrameRequest(cmd, single_req, batch_req)) {
    if (cmd == 2) break;
    try {
      bool prefix_hit = false;
      std::uint32_t forward_calls = 0;
      std::uint32_t accepted_drafts = 0;
      float prefill_ms = 0.0f, decode_ms = 0.0f;
      if (cmd == 1) {
        engine->translate(single_req, tokens, prefix_hit, forward_calls, accepted_drafts, prefill_ms, decode_ms);
        sendFrameOk(tokens, prefix_hit, forward_calls, accepted_drafts, prefill_ms, decode_ms);
      } else if (cmd == 3) {
        engine->translateBatch(batch_req, batch_tokens, prefix_hit, forward_calls, accepted_drafts, prefill_ms, decode_ms);
        sendBatchFrameOk(batch_tokens, prefix_hit, forward_calls, accepted_drafts, prefill_ms, decode_ms);
      }
    } catch (const std::exception& e) {
      sendFrameErr(e.what());
    }
  }
  return 0;
}
