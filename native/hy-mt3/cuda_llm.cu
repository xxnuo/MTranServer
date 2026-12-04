#include "gpu_protocol.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <mma.h>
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
using namespace nvcuda;

__device__ __forceinline__ float fastSilu(float g) {
  return g / (1.0f + __expf(-g));
}

__device__ __forceinline__ std::uint32_t lop3MaskOr(std::uint32_t a, std::uint32_t mask, std::uint32_t bias) {
  std::uint32_t res;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(res) : "r"(a), "r"(mask), "r"(bias));
  return res;
}

__device__ __forceinline__ __half2 unpackQ4Half2(std::uint32_t pk, int sh, __half2 sub_bias) {
  std::uint32_t u = lop3MaskOr(pk >> sh, 0x000F000Fu, 0x64006400u);
  return __hsub2(*reinterpret_cast<const __half2*>(&u), sub_bias);
}

__device__ __forceinline__ __half2 unpackQ2Half2(std::uint32_t pk, int sh, __half2 sub_bias) {
  std::uint32_t u = lop3MaskOr(pk >> sh, 0x00030003u, 0x64006400u);
  return __hsub2(*reinterpret_cast<const __half2*>(&u), sub_bias);
}

__device__ __forceinline__ __half2 unpackRowByteQ4Half2(std::uint32_t byte_val, __half2 sub_bias) {
  std::uint32_t b = byte_val & 0xFFu;
  std::uint32_t paired = (b & 0x0Fu) | ((b & 0xF0u) << 12);
  std::uint32_t u = paired | 0x64006400u;
  return __hsub2(*reinterpret_cast<const __half2*>(&u), sub_bias);
}

template <typename T>
__device__ __forceinline__ void storeOutVal(T* dst, std::size_t idx, float v);

template <>
__device__ __forceinline__ void storeOutVal<__half>(__half* dst, std::size_t idx, float v) {
  dst[idx] = __float2half(v);
}

template <>
__device__ __forceinline__ void storeOutVal<float>(float* dst, std::size_t idx, float v) {
  dst[idx] = v;
}

// Speculative alignment uses shared mtran::hy_mt3::gpu::DraftSubsequenceMatcher from gpu_protocol.h.

// --- Init Conversion & Weight Repacking Kernels ---

__global__ void convertFloatToHalfKernel(
    const float* __restrict__ src,
    std::size_t count,
    __half* __restrict__ dst) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) dst[i] = __float2half(src[i]);
}

// Repack [N, nb, 32B] Q4 -> [ceil(N/16), nb, 32 * uint4] (MMA-native + coalesced GEMV)
// Also converts float/half scales [N, nb] -> [ceil(N/16), nb, 16] __half.
// blockIdx.y selects expert batch index (0 for single dense matrix).
template <bool SrcFp16Scales>
__global__ void repackQ4MmaKernel(
    const std::uint8_t* __restrict__ w_q4,
    const void* __restrict__ w_s,
    int N,
    int nb,
    uint4* __restrict__ out_q4,
    __half* __restrict__ out_s,
    int E_batch,
    std::size_t src_e_stride,
    std::size_t dst_q_elems,
    std::size_t dst_s_elems) {
  const int b = blockIdx.y;
  if (b >= E_batch) return;
  w_q4 += static_cast<std::size_t>(b) * src_e_stride;
  w_s = reinterpret_cast<const std::uint8_t*>(w_s) + static_cast<std::size_t>(b) * src_e_stride;
  out_q4 += static_cast<std::size_t>(b) * dst_q_elems;
  out_s += static_cast<std::size_t>(b) * dst_s_elems;

  const int tid = threadIdx.x;
  const int warp = (blockIdx.x * blockDim.x + tid) >> 5;
  const int lane = tid & 31;
  const int n_tiles = (N + 15) >> 4;
  if (warp >= n_tiles * nb) return;
  const int ng = warp / nb;
  const int blk = warp % nb;

  const int n0 = ng * 16 + (lane >> 2);
  const int n1 = n0 + 8;
  const int t = lane & 3;

  auto getNib = [&](int row, int k) -> std::uint32_t {
    if (row >= N) return 8u;
    const std::uint8_t b0 = w_q4[static_cast<std::size_t>(row) * (nb << 5) + (blk << 5) + (k >> 1)];
    return (k & 1) ? (b0 >> 4) : (b0 & 0x0Fu);
  };
  auto packRow = [&](int row, std::uint32_t& w_lo, std::uint32_t& w_hi) {
    const std::uint32_t a0 = getNib(row, 0 + t * 2), a1 = getNib(row, 0 + t * 2 + 1);
    const std::uint32_t b0 = getNib(row, 8 + t * 2), b1 = getNib(row, 8 + t * 2 + 1);
    const std::uint32_t c0 = getNib(row, 16 + t * 2), c1 = getNib(row, 16 + t * 2 + 1);
    const std::uint32_t d0 = getNib(row, 24 + t * 2), d1 = getNib(row, 24 + t * 2 + 1);
    w_lo = a0 | (a1 << 16) | (b0 << 4) | (b1 << 20) | (c0 << 8) | (c1 << 24) | (d0 << 12) | (d1 << 28);

    const std::uint32_t e0 = getNib(row, 32 + t * 2), e1 = getNib(row, 32 + t * 2 + 1);
    const std::uint32_t f0 = getNib(row, 40 + t * 2), f1 = getNib(row, 40 + t * 2 + 1);
    const std::uint32_t g0 = getNib(row, 48 + t * 2), g1 = getNib(row, 48 + t * 2 + 1);
    const std::uint32_t h0 = getNib(row, 56 + t * 2), h1 = getNib(row, 56 + t * 2 + 1);
    w_hi = e0 | (e1 << 16) | (f0 << 4) | (f1 << 20) | (g0 << 8) | (g1 << 24) | (h0 << 12) | (h1 << 28);
  };

  uint4 res;
  packRow(n0, res.x, res.y);
  packRow(n1, res.z, res.w);
  out_q4[(static_cast<std::size_t>(ng) * nb + blk) * 32 + lane] = res;

  if (lane < 16) {
    const int r = ng * 16 + lane;
    __half hs = __float2half(0.0f);
    if (r < N) {
      const std::size_t idx = static_cast<std::size_t>(r) * nb + blk;
      if constexpr (SrcFp16Scales) {
        hs = reinterpret_cast<const __half*>(w_s)[idx];
      } else {
        hs = __float2half(reinterpret_cast<const float*>(w_s)[idx]);
      }
    }
    out_s[(static_cast<std::size_t>(ng) * nb + blk) * 16 + lane] = hs;
  }
}

// Repack [N, nb, 16B] Q2 -> [ceil(N/16), nb, 32 * uint2]
template <bool SrcFp16Scales>
__global__ void repackQ2MmaKernel(
    const std::uint8_t* __restrict__ w_q2,
    const void* __restrict__ w_s,
    int N,
    int nb,
    uint2* __restrict__ out_q2,
    __half* __restrict__ out_s,
    int E_batch,
    std::size_t src_e_stride,
    std::size_t dst_q_elems,
    std::size_t dst_s_elems) {
  const int b = blockIdx.y;
  if (b >= E_batch) return;
  w_q2 += static_cast<std::size_t>(b) * src_e_stride;
  w_s = reinterpret_cast<const std::uint8_t*>(w_s) + static_cast<std::size_t>(b) * src_e_stride;
  out_q2 += static_cast<std::size_t>(b) * dst_q_elems;
  out_s += static_cast<std::size_t>(b) * dst_s_elems;

  const int tid = threadIdx.x;
  const int warp = (blockIdx.x * blockDim.x + tid) >> 5;
  const int lane = tid & 31;
  const int n_tiles = (N + 15) >> 4;
  if (warp >= n_tiles * nb) return;
  const int ng = warp / nb;
  const int blk = warp % nb;

  const int n0 = ng * 16 + (lane >> 2);
  const int n1 = n0 + 8;
  const int t = lane & 3;

  auto getDib = [&](int row, int k) -> std::uint32_t {
    if (row >= N) return 2u;
    const std::uint8_t b0 = w_q2[static_cast<std::size_t>(row) * (nb << 4) + (blk << 4) + (k >> 2)];
    return (b0 >> ((k & 3) * 2)) & 0x03u;
  };
  auto packRow = [&](int row) -> std::uint32_t {
    std::uint32_t w = 0;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
      const int k0 = p * 8 + t * 2;
      w |= (getDib(row, k0) << (p * 2)) | (getDib(row, k0 + 1) << (16 + p * 2));
    }
    return w;
  };

  uint2 res;
  res.x = packRow(n0);
  res.y = packRow(n1);
  out_q2[(static_cast<std::size_t>(ng) * nb + blk) * 32 + lane] = res;

  if (lane < 16) {
    const int r = ng * 16 + lane;
    __half hs = __float2half(0.0f);
    if (r < N) {
      const std::size_t idx = static_cast<std::size_t>(r) * nb + blk;
      if constexpr (SrcFp16Scales) {
        hs = reinterpret_cast<const __half*>(w_s)[idx];
      } else {
        hs = __float2half(reinterpret_cast<const float*>(w_s)[idx]);
      }
    }
    out_s[(static_cast<std::size_t>(ng) * nb + blk) * 16 + lane] = hs;
  }
}

// Repack [N, nb, 24B] Q3_B64 -> [ceil(N/16), nb, 32 * uint4] (Q4 MMA layout, q4 = q3 + 4)
template <bool SrcFp16Scales>
__global__ void repackQ3ToQ4MmaKernel(
    const std::uint8_t* __restrict__ w_q3,
    const void* __restrict__ w_s,
    int N,
    int nb,
    uint4* __restrict__ out_q4,
    __half* __restrict__ out_s) {
  const int tid = threadIdx.x;
  const int warp = (blockIdx.x * blockDim.x + tid) >> 5;
  const int lane = tid & 31;
  const int n_tiles = (N + 15) >> 4;
  if (warp >= n_tiles * nb) return;
  const int ng = warp / nb;
  const int blk = warp % nb;

  const int n0 = ng * 16 + (lane >> 2);
  const int n1 = n0 + 8;
  const int t = lane & 3;

  auto getNib = [&](int row, int k) -> std::uint32_t {
    if (row >= N) return 8u;
    const std::uint8_t* bp = w_q3 + (static_cast<std::size_t>(row) * nb + blk) * 24;
    const int j = k >> 2;
    const int l2 = k & 3;
    const std::uint32_t lo2 = (bp[j] >> (l2 << 1)) & 0x03u;
    const std::uint16_t hi_w = static_cast<std::uint16_t>(bp[16 + l2 * 2]) |
                               (static_cast<std::uint16_t>(bp[16 + l2 * 2 + 1]) << 8);
    const std::uint32_t hi1 = (hi_w >> j) & 1u;
    return (lo2 | (hi1 << 2)) + 4u;
  };
  auto packRow = [&](int row, std::uint32_t& w_lo, std::uint32_t& w_hi) {
    const std::uint32_t a0 = getNib(row, 0 + t * 2), a1 = getNib(row, 0 + t * 2 + 1);
    const std::uint32_t b0 = getNib(row, 8 + t * 2), b1 = getNib(row, 8 + t * 2 + 1);
    const std::uint32_t c0 = getNib(row, 16 + t * 2), c1 = getNib(row, 16 + t * 2 + 1);
    const std::uint32_t d0 = getNib(row, 24 + t * 2), d1 = getNib(row, 24 + t * 2 + 1);
    w_lo = a0 | (a1 << 16) | (b0 << 4) | (b1 << 20) | (c0 << 8) | (c1 << 24) | (d0 << 12) | (d1 << 28);

    const std::uint32_t e0 = getNib(row, 32 + t * 2), e1 = getNib(row, 32 + t * 2 + 1);
    const std::uint32_t f0 = getNib(row, 40 + t * 2), f1 = getNib(row, 40 + t * 2 + 1);
    const std::uint32_t g0 = getNib(row, 48 + t * 2), g1 = getNib(row, 48 + t * 2 + 1);
    const std::uint32_t h0 = getNib(row, 56 + t * 2), h1 = getNib(row, 56 + t * 2 + 1);
    w_hi = e0 | (e1 << 16) | (f0 << 4) | (f1 << 20) | (g0 << 8) | (g1 << 24) | (h0 << 12) | (h1 << 28);
  };

  uint4 res;
  packRow(n0, res.x, res.y);
  packRow(n1, res.z, res.w);
  out_q4[(static_cast<std::size_t>(ng) * nb + blk) * 32 + lane] = res;

  if (lane < 16) {
    const int r = ng * 16 + lane;
    __half hs = __float2half(0.0f);
    if (r < N) {
      const std::size_t idx = static_cast<std::size_t>(r) * nb + blk;
      if constexpr (SrcFp16Scales) {
        hs = reinterpret_cast<const __half*>(w_s)[idx];
      } else {
        hs = __float2half(reinterpret_cast<const float*>(w_s)[idx]);
      }
    }
    out_s[(static_cast<std::size_t>(ng) * nb + blk) * 16 + lane] = hs;
  }
}

// Repack [N, nb, 20B/16B] Q2_G16 or Q2_B64 -> [ceil(N/16), nb, 32 * uint2] + [ceil(N/16), nb, 4, 16] __half scales
template <bool IsG16, bool SrcFp16Scales>
__global__ void repackQ2G16MmaKernel(
    const std::uint8_t* __restrict__ w_q2,
    const void* __restrict__ w_s,
    int N,
    int nb,
    uint2* __restrict__ out_q2,
    __half* __restrict__ out_s) {
  const int tid = threadIdx.x;
  const int warp = (blockIdx.x * blockDim.x + tid) >> 5;
  const int lane = tid & 31;
  const int n_tiles = (N + 15) >> 4;
  if (warp >= n_tiles * nb) return;
  const int ng = warp / nb;
  const int blk = warp % nb;
  const int bpb = IsG16 ? 20 : 16;

  const int n0 = ng * 16 + (lane >> 2);
  const int n1 = n0 + 8;
  const int t = lane & 3;

  auto getDib = [&](int row, int k) -> std::uint32_t {
    if (row >= N) return 2u;
    const std::uint8_t b0 = w_q2[(static_cast<std::size_t>(row) * nb + blk) * bpb + (k >> 2)];
    return (b0 >> ((k & 3) * 2)) & 0x03u;
  };
  auto packRow = [&](int row) -> std::uint32_t {
    std::uint32_t w = 0;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
      const int k0 = p * 8 + t * 2;
      w |= (getDib(row, k0) << (p * 2)) | (getDib(row, k0 + 1) << (16 + p * 2));
    }
    return w;
  };

  uint2 res;
  res.x = packRow(n0);
  res.y = packRow(n1);
  out_q2[(static_cast<std::size_t>(ng) * nb + blk) * 32 + lane] = res;

  if (lane < 16) {
    const int r = ng * 16 + lane;
    float super_sc = 0.0f;
    if (r < N) {
      const std::size_t idx = static_cast<std::size_t>(r) * nb + blk;
      if constexpr (SrcFp16Scales) {
        super_sc = __half2float(reinterpret_cast<const __half*>(w_s)[idx]);
      } else {
        super_sc = reinterpret_cast<const float*>(w_s)[idx];
      }
    }
    const std::int8_t* sub_ptr = (IsG16 && r < N)
        ? reinterpret_cast<const std::int8_t*>(w_q2 + (static_cast<std::size_t>(r) * nb + blk) * 20 + 16)
        : nullptr;
    for (int g = 0; g < 4; ++g) {
      const float eff = sub_ptr ? (super_sc * static_cast<float>(sub_ptr[g])) : super_sc;
      out_s[((static_cast<std::size_t>(ng) * nb + blk) * 4 + g) * 16 + lane] = __float2half(eff);
    }
  }
}

__global__ void scatterMoeBatchKernel(
    std::uint8_t* __restrict__ q_base,
    std::uint8_t* __restrict__ s_base,
    std::size_t dst_e_stride,
    const std::uint8_t* __restrict__ tmp_base,
    std::size_t tmp_s_off,
    std::size_t tmp_e_stride,
    std::size_t q_bytes,
    std::size_t s_bytes,
    int E_batch) {
  const int b = blockIdx.y;
  if (b >= E_batch) return;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint8_t* src_q = tmp_base + static_cast<std::size_t>(b) * tmp_e_stride;
  const std::uint8_t* src_s = src_q + tmp_s_off;
  std::uint8_t* dst_q = q_base + static_cast<std::size_t>(b) * dst_e_stride;
  std::uint8_t* dst_s = s_base + static_cast<std::size_t>(b) * dst_e_stride;

  const std::size_t qw = q_bytes >> 2;
  const std::size_t sw = s_bytes >> 2;
  if ((((reinterpret_cast<std::uintptr_t>(dst_q) | reinterpret_cast<std::uintptr_t>(dst_s)) & 3u) == 0u) &&
      ((q_bytes & 3u) == 0u) && ((s_bytes & 3u) == 0u)) {
    const std::uint32_t* sq4 = reinterpret_cast<const std::uint32_t*>(src_q);
    const std::uint32_t* ss4 = reinterpret_cast<const std::uint32_t*>(src_s);
    std::uint32_t* dq4 = reinterpret_cast<std::uint32_t*>(dst_q);
    std::uint32_t* ds4 = reinterpret_cast<std::uint32_t*>(dst_s);
    for (std::size_t i = idx; i < qw; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) dq4[i] = sq4[i];
    for (std::size_t i = idx; i < sw; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) ds4[i] = ss4[i];
  } else {
    const std::uint16_t* sq2 = reinterpret_cast<const std::uint16_t*>(src_q);
    const std::uint16_t* ss2 = reinterpret_cast<const std::uint16_t*>(src_s);
    std::uint16_t* dq2 = reinterpret_cast<std::uint16_t*>(dst_q);
    std::uint16_t* ds2 = reinterpret_cast<std::uint16_t*>(dst_s);
    for (std::size_t i = idx; i < (q_bytes >> 1); i += static_cast<std::size_t>(gridDim.x) * blockDim.x) dq2[i] = sq2[i];
    for (std::size_t i = idx; i < (s_bytes >> 1); i += static_cast<std::size_t>(gridDim.x) * blockDim.x) ds2[i] = ss2[i];
  }
}

// --- FP16 Embedding & Norm Kernels ---

__global__ void gatherEmbQ4HalfKernel(
    const std::uint8_t* __restrict__ emb_q4,
    const __half* __restrict__ emb_scales_h,
    const std::int32_t* __restrict__ input_ids,
    int H,
    int V,
    int M,
    __half* __restrict__ out) {
  const int m = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M || d >= H) return;
  const int tok = input_ids[m];
  if (tok < 0 || tok >= V) {
    out[static_cast<std::size_t>(m) * H + d] = __float2half(0.0f);
    return;
  }
  const int nb = H >> 6;
  const int blk = d >> 6;
  const int in_blk = d & 63;
  const std::uint8_t byte_val = emb_q4[static_cast<std::size_t>(tok) * (H >> 1) + (blk << 5) + (in_blk >> 1)];
  const int nib = (in_blk & 1) ? (byte_val >> 4) : (byte_val & 0x0F);
  const float sc = __half2float(emb_scales_h[static_cast<std::size_t>(tok) * nb + blk]);
  out[static_cast<std::size_t>(m) * H + d] = __float2half(static_cast<float>(nib - 8) * sc);
}

__global__ void rmsNormHalfKernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    int H,
    float eps,
    __half* __restrict__ out) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const __half* xs = x + static_cast<std::size_t>(m) * H;
  __half* os = out + static_cast<std::size_t>(m) * H;

  const __half2* xs2 = reinterpret_cast<const __half2*>(xs);
  const __half2* w2 = reinterpret_cast<const __half2*>(w);
  __half2* os2 = reinterpret_cast<__half2*>(os);
  const int H2 = H >> 1;

  float sq = 0.0f;
  for (int i = tid; i < H2; i += blockDim.x) {
    const float2 v = __half22float2(xs2[i]);
    sq += v.x * v.x + v.y * v.y;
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
  for (int i = tid; i < H2; i += blockDim.x) {
    const float2 xv = __half22float2(xs2[i]);
    const float2 wv = __half22float2(w2[i]);
    os2[i] = __floats2half2_rn(xv.x * inv * wv.x, xv.y * inv * wv.y);
  }
}

template <typename BranchT>
__global__ void skipRmsNormHalfKernel(
    __half* __restrict__ residual,
    const BranchT* __restrict__ branch_out,
    const __half* __restrict__ w,
    int H,
    float eps,
    __half* __restrict__ normed_out) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  __half2* rs2 = reinterpret_cast<__half2*>(residual + static_cast<std::size_t>(m) * H);
  const __half2* w2 = reinterpret_cast<const __half2*>(w);
  __half2* ns2 = reinterpret_cast<__half2*>(normed_out + static_cast<std::size_t>(m) * H);
  const int H2 = H >> 1;

  float sq = 0.0f;
  if constexpr (std::is_same_v<BranchT, __half>) {
    const __half2* bs2 = reinterpret_cast<const __half2*>(branch_out + static_cast<std::size_t>(m) * H);
    for (int i = tid; i < H2; i += blockDim.x) {
      const float2 rv = __half22float2(rs2[i]);
      const float2 bv = __half22float2(bs2[i]);
      const float s0 = rv.x + bv.x;
      const float s1 = rv.y + bv.y;
      rs2[i] = __floats2half2_rn(s0, s1);
      sq += s0 * s0 + s1 * s1;
    }
  } else {
    const float2* bs2 = reinterpret_cast<const float2*>(branch_out + static_cast<std::size_t>(m) * H);
    for (int i = tid; i < H2; i += blockDim.x) {
      const float2 rv = __half22float2(rs2[i]);
      const float2 bv = bs2[i];
      const float s0 = rv.x + bv.x;
      const float s1 = rv.y + bv.y;
      rs2[i] = __floats2half2_rn(s0, s1);
      sq += s0 * s0 + s1 * s1;
    }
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
  for (int i = tid; i < H2; i += blockDim.x) {
    const float2 rv = __half22float2(rs2[i]);
    const float2 wv = __half22float2(w2[i]);
    ns2[i] = __floats2half2_rn(rv.x * inv * wv.x, rv.y * inv * wv.y);
  }
}

// Single-warp zero-barrier RMSNorm & SkipRMSNorm (H % 256 == 0, H <= 4096):
// Single global read of x/residual into registers + zero shared memory + zero __syncthreads()!
template <int FixedKu4>
__global__ void rmsNormHalfWarpKernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    int H,
    float eps,
    __half* __restrict__ out) {
  const int m = blockIdx.x;
  const int lane = threadIdx.x;
  constexpr int REG_MAX = (FixedKu4 > 0) ? FixedKu4 : 16;
  const int K_u4 = (FixedKu4 > 0) ? FixedKu4 : (H >> 8);
  const uint4* xs4 = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(m) * H);
  uint4* os4 = reinterpret_cast<uint4*>(out + static_cast<std::size_t>(m) * H);
  const __half2* w2 = reinterpret_cast<const __half2*>(w);

  uint4 reg_x[REG_MAX];
  float sq = 0.0f;
  #pragma unroll
  for (int k = 0; k < K_u4; ++k) {
    const int idx = lane + (k << 5);
    const uint4 v = xs4[idx];
    reg_x[k] = v;
    const __half2* h2 = reinterpret_cast<const __half2*>(&v);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fv = __half22float2(h2[j]);
      sq += fv.x * fv.x + fv.y * fv.y;
    }
  }
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
  const float inv = rsqrtf(sq / static_cast<float>(H) + eps);

  #pragma unroll
  for (int k = 0; k < K_u4; ++k) {
    const int idx = lane + (k << 5);
    const __half2* h2 = reinterpret_cast<const __half2*>(&reg_x[k]);
    const __half2* wk = w2 + (idx << 2);
    uint4 out_u;
    __half2* oh2 = reinterpret_cast<__half2*>(&out_u);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xv = __half22float2(h2[j]);
      const float2 wv = __half22float2(wk[j]);
      oh2[j] = __floats2half2_rn(xv.x * inv * wv.x, xv.y * inv * wv.y);
    }
    os4[idx] = out_u;
  }
}

template <int FixedKu4, typename BranchT>
__global__ void skipRmsNormHalfWarpKernel(
    __half* __restrict__ residual,
    const BranchT* __restrict__ branch_out,
    const __half* __restrict__ w,
    int H,
    float eps,
    __half* __restrict__ normed_out) {
  const int m = blockIdx.x;
  const int lane = threadIdx.x;
  constexpr int REG_MAX = (FixedKu4 > 0) ? FixedKu4 : 16;
  const int K_u4 = (FixedKu4 > 0) ? FixedKu4 : (H >> 8);
  uint4* rs4 = reinterpret_cast<uint4*>(residual + static_cast<std::size_t>(m) * H);
  uint4* ns4 = reinterpret_cast<uint4*>(normed_out + static_cast<std::size_t>(m) * H);
  const __half2* w2 = reinterpret_cast<const __half2*>(w);

  uint4 reg_r[REG_MAX];
  float sq = 0.0f;
  if constexpr (std::is_same_v<BranchT, __half>) {
    const uint4* bs4 = reinterpret_cast<const uint4*>(branch_out + static_cast<std::size_t>(m) * H);
    #pragma unroll
    for (int k = 0; k < K_u4; ++k) {
      const int idx = lane + (k << 5);
      const uint4 ru = rs4[idx];
      const uint4 bu = bs4[idx];
      const __half2* rh2 = reinterpret_cast<const __half2*>(&ru);
      const __half2* bh2 = reinterpret_cast<const __half2*>(&bu);
      uint4 su;
      __half2* sh2 = reinterpret_cast<__half2*>(&su);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 rv = __half22float2(rh2[j]);
        const float2 bv = __half22float2(bh2[j]);
        const float s0 = rv.x + bv.x, s1 = rv.y + bv.y;
        sh2[j] = __floats2half2_rn(s0, s1);
        sq += s0 * s0 + s1 * s1;
      }
      rs4[idx] = su;
      reg_r[k] = su;
    }
  } else {
    const float4* bf4 = reinterpret_cast<const float4*>(branch_out + static_cast<std::size_t>(m) * H);
    #pragma unroll
    for (int k = 0; k < K_u4; ++k) {
      const int idx = lane + (k << 5);
      const uint4 ru = rs4[idx];
      const float4 bf0 = bf4[idx * 2];
      const float4 bf1 = bf4[idx * 2 + 1];
      const __half2* rh2 = reinterpret_cast<const __half2*>(&ru);
      const float2 bfv[4] = {make_float2(bf0.x, bf0.y), make_float2(bf0.z, bf0.w),
                             make_float2(bf1.x, bf1.y), make_float2(bf1.z, bf1.w)};
      uint4 su;
      __half2* sh2 = reinterpret_cast<__half2*>(&su);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 rv = __half22float2(rh2[j]);
        const float s0 = rv.x + bfv[j].x, s1 = rv.y + bfv[j].y;
        sh2[j] = __floats2half2_rn(s0, s1);
        sq += s0 * s0 + s1 * s1;
      }
      rs4[idx] = su;
      reg_r[k] = su;
    }
  }

  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
  const float inv = rsqrtf(sq / static_cast<float>(H) + eps);

  #pragma unroll
  for (int k = 0; k < K_u4; ++k) {
    const int idx = lane + (k << 5);
    const __half2* rh2 = reinterpret_cast<const __half2*>(&reg_r[k]);
    const __half2* wk = w2 + (idx << 2);
    uint4 out_u;
    __half2* oh2 = reinterpret_cast<__half2*>(&out_u);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 rv = __half22float2(rh2[j]);
      const float2 wv = __half22float2(wk[j]);
      oh2[j] = __floats2half2_rn(rv.x * inv * wv.x, rv.y * inv * wv.y);
    }
    ns4[idx] = out_u;
  }
}

// --- Repacked Q4 GEMV (M == 1..4) with LOP3 Register Dequant + Optional Fused SwiGLU ---

template <int Warps, int TileM, bool FusedSwiglu, typename OutT>
__global__ void q4GemvRepackedKernel(
    const __half* __restrict__ X,
    const uint4* __restrict__ W_rep,
    const __half* __restrict__ W_scales,
    const __half* __restrict__ bias,
    int M,
    int N_out,
    int K,
    OutT* __restrict__ Y) {
  const int ng = blockIdx.x;
  const int n0_base = ng * 16;
  if (n0_base >= N_out) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int t = lane & 3;
  const int nb = K >> 6;

  extern __shared__ __half2 sx_dyn[];
  __half2* sx = sx_dyn;
  const uint4* X4 = reinterpret_cast<const uint4*>(X);
  const int k_u4 = K >> 3;
  for (int m = 0; m < M; ++m) {
    uint4* s4 = reinterpret_cast<uint4*>(sx + m * (K >> 1));
    const uint4* xm4 = X4 + static_cast<std::size_t>(m) * k_u4;
    for (int i = tid; i < k_u4; i += Warps * 32) {
      s4[i] = xm4[i];
    }
  }
  __syncthreads();

  const std::uint32_t sub_u = 0x64086408u;
  const __half2 sub_bias = *reinterpret_cast<const __half2*>(&sub_u);

  float acc_g0[TileM] = {};
  float acc_g1[TileM] = {};
  float acc_u0[TileM] = {};
  float acc_u1[TileM] = {};

  const std::size_t tile_base = static_cast<std::size_t>(ng) * nb;
  const std::size_t up_tile_off = FusedSwiglu ? (static_cast<std::size_t>(N_out >> 4) * nb) : 0;

  auto stepBlk = [&](int b_idx, const uint4& wpk, float s0, float s1,
                     const uint4& upk, float us0, float us1) {
    const __half2 d0_0 = unpackQ4Half2(wpk.x, 0, sub_bias);
    const __half2 d0_1 = unpackQ4Half2(wpk.x, 4, sub_bias);
    const __half2 d0_2 = unpackQ4Half2(wpk.x, 8, sub_bias);
    const __half2 d0_3 = unpackQ4Half2(wpk.x, 12, sub_bias);
    const __half2 d0_4 = unpackQ4Half2(wpk.y, 0, sub_bias);
    const __half2 d0_5 = unpackQ4Half2(wpk.y, 4, sub_bias);
    const __half2 d0_6 = unpackQ4Half2(wpk.y, 8, sub_bias);
    const __half2 d0_7 = unpackQ4Half2(wpk.y, 12, sub_bias);

    const __half2 d1_0 = unpackQ4Half2(wpk.z, 0, sub_bias);
    const __half2 d1_1 = unpackQ4Half2(wpk.z, 4, sub_bias);
    const __half2 d1_2 = unpackQ4Half2(wpk.z, 8, sub_bias);
    const __half2 d1_3 = unpackQ4Half2(wpk.z, 12, sub_bias);
    const __half2 d1_4 = unpackQ4Half2(wpk.w, 0, sub_bias);
    const __half2 d1_5 = unpackQ4Half2(wpk.w, 4, sub_bias);
    const __half2 d1_6 = unpackQ4Half2(wpk.w, 8, sub_bias);
    const __half2 d1_7 = unpackQ4Half2(wpk.w, 12, sub_bias);

    const int k_h2 = b_idx * 32 + t;
    #pragma unroll
    for (int m = 0; m < TileM; ++m) {
      if (m < M) {
        const __half2* xm = sx + m * (K >> 1) + k_h2;
        const __half2 x0 = xm[0], x1 = xm[4], x2 = xm[8], x3 = xm[12];
        const __half2 x4 = xm[16], x5 = xm[20], x6 = xm[24], x7 = xm[28];

        __half2 p0 = __hmul2(d0_0, x0);
        p0 = __hfma2(d0_1, x1, p0);
        p0 = __hfma2(d0_2, x2, p0);
        p0 = __hfma2(d0_3, x3, p0);
        p0 = __hfma2(d0_4, x4, p0);
        p0 = __hfma2(d0_5, x5, p0);
        p0 = __hfma2(d0_6, x6, p0);
        p0 = __hfma2(d0_7, x7, p0);
        acc_g0[m] += (__half2float(p0.x) + __half2float(p0.y)) * s0;

        __half2 p1 = __hmul2(d1_0, x0);
        p1 = __hfma2(d1_1, x1, p1);
        p1 = __hfma2(d1_2, x2, p1);
        p1 = __hfma2(d1_3, x3, p1);
        p1 = __hfma2(d1_4, x4, p1);
        p1 = __hfma2(d1_5, x5, p1);
        p1 = __hfma2(d1_6, x6, p1);
        p1 = __hfma2(d1_7, x7, p1);
        acc_g1[m] += (__half2float(p1.x) + __half2float(p1.y)) * s1;
      }
    }

    if constexpr (FusedSwiglu) {
      const __half2 u0_0 = unpackQ4Half2(upk.x, 0, sub_bias);
      const __half2 u0_1 = unpackQ4Half2(upk.x, 4, sub_bias);
      const __half2 u0_2 = unpackQ4Half2(upk.x, 8, sub_bias);
      const __half2 u0_3 = unpackQ4Half2(upk.x, 12, sub_bias);
      const __half2 u0_4 = unpackQ4Half2(upk.y, 0, sub_bias);
      const __half2 u0_5 = unpackQ4Half2(upk.y, 4, sub_bias);
      const __half2 u0_6 = unpackQ4Half2(upk.y, 8, sub_bias);
      const __half2 u0_7 = unpackQ4Half2(upk.y, 12, sub_bias);

      const __half2 u1_0 = unpackQ4Half2(upk.z, 0, sub_bias);
      const __half2 u1_1 = unpackQ4Half2(upk.z, 4, sub_bias);
      const __half2 u1_2 = unpackQ4Half2(upk.z, 8, sub_bias);
      const __half2 u1_3 = unpackQ4Half2(upk.z, 12, sub_bias);
      const __half2 u1_4 = unpackQ4Half2(upk.w, 0, sub_bias);
      const __half2 u1_5 = unpackQ4Half2(upk.w, 4, sub_bias);
      const __half2 u1_6 = unpackQ4Half2(upk.w, 8, sub_bias);
      const __half2 u1_7 = unpackQ4Half2(upk.w, 12, sub_bias);

      #pragma unroll
      for (int m = 0; m < TileM; ++m) {
        if (m < M) {
          const __half2* xm = sx + m * (K >> 1) + k_h2;
          const __half2 x0 = xm[0], x1 = xm[4], x2 = xm[8], x3 = xm[12];
          const __half2 x4 = xm[16], x5 = xm[20], x6 = xm[24], x7 = xm[28];

          __half2 q0 = __hmul2(u0_0, x0);
          q0 = __hfma2(u0_1, x1, q0);
          q0 = __hfma2(u0_2, x2, q0);
          q0 = __hfma2(u0_3, x3, q0);
          q0 = __hfma2(u0_4, x4, q0);
          q0 = __hfma2(u0_5, x5, q0);
          q0 = __hfma2(u0_6, x6, q0);
          q0 = __hfma2(u0_7, x7, q0);
          acc_u0[m] += (__half2float(q0.x) + __half2float(q0.y)) * us0;

          __half2 q1 = __hmul2(u1_0, x0);
          q1 = __hfma2(u1_1, x1, q1);
          q1 = __hfma2(u1_2, x2, q1);
          q1 = __hfma2(u1_3, x3, q1);
          q1 = __hfma2(u1_4, x4, q1);
          q1 = __hfma2(u1_5, x5, q1);
          q1 = __hfma2(u1_6, x6, q1);
          q1 = __hfma2(u1_7, x7, q1);
          acc_u1[m] += (__half2float(q1.x) + __half2float(q1.y)) * us1;
        }
      }
    }
  };

  int blk = wid;
  if constexpr (TileM == 1) {
    for (; blk + Warps < nb; blk += 2 * Warps) {
      const int b0 = blk, b1 = blk + Warps;
      const uint4 wpk0 = __ldg(&W_rep[(tile_base + b0) * 32 + lane]);
      const float s0_0 = __half2float(__ldg(&W_scales[(tile_base + b0) * 16 + groupID]));
      const float s1_0 = __half2float(__ldg(&W_scales[(tile_base + b0) * 16 + groupID + 8]));
      const uint4 wpk1 = __ldg(&W_rep[(tile_base + b1) * 32 + lane]);
      const float s0_1 = __half2float(__ldg(&W_scales[(tile_base + b1) * 16 + groupID]));
      const float s1_1 = __half2float(__ldg(&W_scales[(tile_base + b1) * 16 + groupID + 8]));
      uint4 upk0 = make_uint4(0, 0, 0, 0), upk1 = make_uint4(0, 0, 0, 0);
      float us0_0 = 0.0f, us1_0 = 0.0f, us0_1 = 0.0f, us1_1 = 0.0f;
      if constexpr (FusedSwiglu) {
        upk0 = __ldg(&W_rep[(tile_base + up_tile_off + b0) * 32 + lane]);
        us0_0 = __half2float(__ldg(&W_scales[(tile_base + up_tile_off + b0) * 16 + groupID]));
        us1_0 = __half2float(__ldg(&W_scales[(tile_base + up_tile_off + b0) * 16 + groupID + 8]));
        upk1 = __ldg(&W_rep[(tile_base + up_tile_off + b1) * 32 + lane]);
        us0_1 = __half2float(__ldg(&W_scales[(tile_base + up_tile_off + b1) * 16 + groupID]));
        us1_1 = __half2float(__ldg(&W_scales[(tile_base + up_tile_off + b1) * 16 + groupID + 8]));
      }
      stepBlk(b0, wpk0, s0_0, s1_0, upk0, us0_0, us1_0);
      stepBlk(b1, wpk1, s0_1, s1_1, upk1, us0_1, us1_1);
    }
  }
  for (; blk < nb; blk += Warps) {
    const uint4 wpk = __ldg(&W_rep[(tile_base + blk) * 32 + lane]);
    const float s0 = __half2float(__ldg(&W_scales[(tile_base + blk) * 16 + groupID]));
    const float s1 = __half2float(__ldg(&W_scales[(tile_base + blk) * 16 + groupID + 8]));
    uint4 upk = make_uint4(0, 0, 0, 0);
    float us0 = 0.0f, us1 = 0.0f;
    if constexpr (FusedSwiglu) {
      upk = __ldg(&W_rep[(tile_base + up_tile_off + blk) * 32 + lane]);
      us0 = __half2float(__ldg(&W_scales[(tile_base + up_tile_off + blk) * 16 + groupID]));
      us1 = __half2float(__ldg(&W_scales[(tile_base + up_tile_off + blk) * 16 + groupID + 8]));
    }
    stepBlk(blk, wpk, s0, s1, upk, us0, us1);
  }

  __shared__ float sm_g[TileM][Warps][16];
  __shared__ float sm_u[FusedSwiglu ? TileM : 1][Warps][16];

  #pragma unroll
  for (int m = 0; m < TileM; ++m) {
    if (m < M) {
      float vg0 = acc_g0[m], vg1 = acc_g1[m];
      vg0 += __shfl_xor_sync(0xFFFFFFFFu, vg0, 1);
      vg0 += __shfl_xor_sync(0xFFFFFFFFu, vg0, 2);
      vg1 += __shfl_xor_sync(0xFFFFFFFFu, vg1, 1);
      vg1 += __shfl_xor_sync(0xFFFFFFFFu, vg1, 2);
      if (t == 0) {
        sm_g[m][wid][groupID] = vg0;
        sm_g[m][wid][groupID + 8] = vg1;
      }
      if constexpr (FusedSwiglu) {
        float vu0 = acc_u0[m], vu1 = acc_u1[m];
        vu0 += __shfl_xor_sync(0xFFFFFFFFu, vu0, 1);
        vu0 += __shfl_xor_sync(0xFFFFFFFFu, vu0, 2);
        vu1 += __shfl_xor_sync(0xFFFFFFFFu, vu1, 1);
        vu1 += __shfl_xor_sync(0xFFFFFFFFu, vu1, 2);
        if (t == 0) {
          sm_u[m][wid][groupID] = vu0;
          sm_u[m][wid][groupID + 8] = vu1;
        }
      }
    }
  }
  __syncthreads();

  if (tid < 16) {
    const int row = n0_base + tid;
    if (row < N_out) {
      const float b = (!FusedSwiglu && bias) ? __half2float(bias[row]) : 0.0f;
      for (int m = 0; m < M; ++m) {
        float sg = b;
        #pragma unroll
        for (int w = 0; w < Warps; ++w) sg += sm_g[m][w][tid];
        if constexpr (FusedSwiglu) {
          float su = 0.0f;
          #pragma unroll
          for (int w = 0; w < Warps; ++w) su += sm_u[m][w][tid];
          storeOutVal(Y, static_cast<std::size_t>(m) * N_out + row, fastSilu(sg) * su);
        } else {
          storeOutVal(Y, static_cast<std::size_t>(m) * N_out + row, sg);
        }
      }
    }
  }
}

// --- Pipelined Tensor Core Q4 GEMM (mma.sync.m16n8k16 + cp.async + Optional FusedSwiglu) ---

template <int BM, int WarpsM, int WarpsN, bool FusedSwiglu, typename OutT>
__global__ void q4GemmMmaKernel(
    const __half* __restrict__ A,
    const uint4* __restrict__ W_rep,
    const __half* __restrict__ W_scales,
    const __half* __restrict__ bias,
    int M,
    int N_out,
    int K,
    OutT* __restrict__ Y) {
  constexpr int N_PER_WARP = FusedSwiglu ? 16 : 32;
  constexpr int BN = WarpsN * N_PER_WARP;
  constexpr int N_TILES_LOAD = WarpsN * 2;
  constexpr int THREADS = WarpsM * WarpsN * 32;
  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;
  const int ng_out_base = blockIdx.x * (BN / 16);
  if (m0 >= M || n0 >= N_out) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wm = wid / WarpsN;
  const int wn = wid % WarpsN;
  const int nb = K >> 6;
  const int inter_ng = FusedSwiglu ? (N_out >> 4) : 0;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ __half sA[2][BM][72];
  __shared__ uint4 sW[2][N_TILES_LOAD * 32];
  __shared__ __half sS[2][N_TILES_LOAD * 16];

  auto loadStage = [&](int st, int blk) {
    const int k0 = blk << 6;
    const int total_a_u4 = BM * 8;
    for (int i = tid; i < total_a_u4; i += THREADS) {
      const int r = i >> 3;
      const int c = (i & 7) << 3;
      const int gr = m0 + r;
      uint4* dst = reinterpret_cast<uint4*>(&sA[st][r][c]);
      if (gr < M) {
        const std::uint32_t smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(dst));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :: "r"(smem_addr), "l"(&A[static_cast<std::size_t>(gr) * K + k0 + c]));
      } else {
        *dst = make_uint4(0, 0, 0, 0);
      }
    }

    const int total_w_u4 = N_TILES_LOAD * 32;
    for (int i = tid; i < total_w_u4; i += THREADS) {
      const int nt = i >> 5;
      const int l = i & 31;
      int ng = 0;
      bool valid_ng = false;
      if constexpr (FusedSwiglu) {
        const int is_up = (nt >= WarpsN) ? 1 : 0;
        const int loc = nt - is_up * WarpsN;
        ng = ng_out_base + loc + is_up * inter_ng;
        valid_ng = ((ng_out_base + loc) * 16 < N_out);
      } else {
        ng = ng_out_base + nt;
        valid_ng = (ng * 16 < N_out);
      }
      uint4* dst = &sW[st][i];
      if (valid_ng) {
        const std::uint32_t smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(dst));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :: "r"(smem_addr), "l"(&W_rep[(static_cast<std::size_t>(ng) * nb + blk) * 32 + l]));
      } else {
        *dst = make_uint4(0, 0, 0, 0);
      }
    }

    for (int i = tid; i < N_TILES_LOAD * 16; i += THREADS) {
      const int nt = i >> 4;
      const int r = i & 15;
      int ng = 0;
      bool valid_r = false;
      if constexpr (FusedSwiglu) {
        const int is_up = (nt >= WarpsN) ? 1 : 0;
        const int loc = nt - is_up * WarpsN;
        ng = ng_out_base + loc + is_up * inter_ng;
        valid_r = ((ng_out_base + loc) * 16 + r < N_out);
      } else {
        ng = ng_out_base + nt;
        valid_r = (ng * 16 + r < N_out);
      }
      sS[st][i] = valid_r ? __ldg(&W_scales[(static_cast<std::size_t>(ng) * nb + blk) * 16 + r]) : __float2half(0.0f);
    }
    asm volatile("cp.async.commit_group;\n");
  };

  float acc[4][4] = {};
  const int groupID = lane >> 2;
  const int t = lane & 3;
  const std::uint32_t sub_u = 0x64086408u;
  const __half2 sub_bias = *reinterpret_cast<const __half2*>(&sub_u);

  loadStage(0, 0);
  for (int blk = 0; blk < nb; ++blk) {
    if (blk + 1 < nb) {
      loadStage((blk + 1) & 1, blk + 1);
      asm volatile("cp.async.wait_group 1;\n");
    } else {
      asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();

    const int st = blk & 1;
    const int nt0 = FusedSwiglu ? wn : (wn * 2);
    const int nt1 = FusedSwiglu ? (WarpsN + wn) : (wn * 2 + 1);
    const uint4 wpk0 = sW[st][nt0 * 32 + lane];
    const uint4 wpk1 = sW[st][nt1 * 32 + lane];

    const __half s0_0 = sS[st][nt0 * 16 + groupID];
    const __half s0_1 = sS[st][nt0 * 16 + groupID + 8];
    const __half s1_0 = sS[st][nt1 * 16 + groupID];
    const __half s1_1 = sS[st][nt1 * 16 + groupID + 8];
    const __half2 sh0_0(s0_0, s0_0), sh0_1(s0_1, s0_1), sh1_0(s1_0, s1_0), sh1_1(s1_1, s1_1);

    const std::uint32_t w0_arr[4] = {wpk0.x, wpk0.y, wpk0.z, wpk0.w};
    const std::uint32_t w1_arr[4] = {wpk1.x, wpk1.y, wpk1.z, wpk1.w};
    const int mr = wm * 16;

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int k_base = ks << 4;
      const std::uint32_t a0 = *reinterpret_cast<const std::uint32_t*>(&sA[st][mr + groupID][k_base + t * 2]);
      const std::uint32_t a1 = *reinterpret_cast<const std::uint32_t*>(&sA[st][mr + groupID + 8][k_base + t * 2]);
      const std::uint32_t a2 = *reinterpret_cast<const std::uint32_t*>(&sA[st][mr + groupID][k_base + 8 + t * 2]);
      const std::uint32_t a3 = *reinterpret_cast<const std::uint32_t*>(&sA[st][mr + groupID + 8][k_base + 8 + t * 2]);

      const int widx = ks >> 1;
      const int sh0 = (ks & 1) ? 8 : 0;
      const int sh1 = sh0 + 4;

      __half2 b0a = __hmul2(unpackQ4Half2(w0_arr[widx], sh0, sub_bias), sh0_0);
      __half2 b0b = __hmul2(unpackQ4Half2(w0_arr[widx], sh1, sub_bias), sh0_0);
      __half2 b1a = __hmul2(unpackQ4Half2(w0_arr[2 + widx], sh0, sub_bias), sh0_1);
      __half2 b1b = __hmul2(unpackQ4Half2(w0_arr[2 + widx], sh1, sub_bias), sh0_1);
      __half2 b2a = __hmul2(unpackQ4Half2(w1_arr[widx], sh0, sub_bias), sh1_0);
      __half2 b2b = __hmul2(unpackQ4Half2(w1_arr[widx], sh1, sub_bias), sh1_0);
      __half2 b3a = __hmul2(unpackQ4Half2(w1_arr[2 + widx], sh0, sub_bias), sh1_1);
      __half2 b3b = __hmul2(unpackQ4Half2(w1_arr[2 + widx], sh1, sub_bias), sh1_1);

      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                   : "+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3])
                   : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(*reinterpret_cast<std::uint32_t*>(&b0a)),"r"(*reinterpret_cast<std::uint32_t*>(&b0b)));
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                   : "+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3])
                   : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(*reinterpret_cast<std::uint32_t*>(&b1a)),"r"(*reinterpret_cast<std::uint32_t*>(&b1b)));
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                   : "+f"(acc[2][0]),"+f"(acc[2][1]),"+f"(acc[2][2]),"+f"(acc[2][3])
                   : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(*reinterpret_cast<std::uint32_t*>(&b2a)),"r"(*reinterpret_cast<std::uint32_t*>(&b2b)));
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                   : "+f"(acc[3][0]),"+f"(acc[3][1]),"+f"(acc[3][2]),"+f"(acc[3][3])
                   : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(*reinterpret_cast<std::uint32_t*>(&b3a)),"r"(*reinterpret_cast<std::uint32_t*>(&b3b)));
    }
    __syncthreads();
  }

  const int r0 = m0 + wm * 16 + groupID;
  const int r1 = r0 + 8;
  if constexpr (FusedSwiglu) {
    const int c_base = n0 + wn * 16;
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int c0 = c_base + q * 8 + t * 2;
      const int c1 = c0 + 1;
      if (r0 < M) {
        if (c0 < N_out) storeOutVal(Y, static_cast<std::size_t>(r0) * N_out + c0, fastSilu(acc[q][0]) * acc[2 + q][0]);
        if (c1 < N_out) storeOutVal(Y, static_cast<std::size_t>(r0) * N_out + c1, fastSilu(acc[q][1]) * acc[2 + q][1]);
      }
      if (r1 < M) {
        if (c0 < N_out) storeOutVal(Y, static_cast<std::size_t>(r1) * N_out + c0, fastSilu(acc[q][2]) * acc[2 + q][2]);
        if (c1 < N_out) storeOutVal(Y, static_cast<std::size_t>(r1) * N_out + c1, fastSilu(acc[q][3]) * acc[2 + q][3]);
      }
    }
  } else {
    const int c_base = n0 + wn * 32;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int c0 = c_base + q * 8 + t * 2;
      const int c1 = c0 + 1;
      const float b0 = (bias && c0 < N_out) ? __half2float(bias[c0]) : 0.0f;
      const float b1 = (bias && c1 < N_out) ? __half2float(bias[c1]) : 0.0f;
      if (r0 < M) {
        if (c0 < N_out) storeOutVal(Y, static_cast<std::size_t>(r0) * N_out + c0, acc[q][0] + b0);
        if (c1 < N_out) storeOutVal(Y, static_cast<std::size_t>(r0) * N_out + c1, acc[q][1] + b1);
      }
      if (r1 < M) {
        if (c0 < N_out) storeOutVal(Y, static_cast<std::size_t>(r1) * N_out + c0, acc[q][2] + b0);
        if (c1 < N_out) storeOutVal(Y, static_cast<std::size_t>(r1) * N_out + c1, acc[q][3] + b1);
      }
    }
  }
#else
  // SM < 8.0 fallback (e.g. sm_75): simple register dot over repacked layout
  const int row_base = n0 + wid * N_PER_WARP;
  const int groupID = lane >> 2;
  const int t = lane & 3;
  const std::uint32_t sub_u = 0x64086408u;
  const __half2 sub_bias = *reinterpret_cast<const __half2*>(&sub_u);
  const int k_pairs[8] = {0, 8, 16, 24, 32, 40, 48, 56};
  for (int m_off = wm * 16; m_off < BM && m0 + m_off < M; m_off += WarpsM * 16) {
    // Fallback scalar per-warp loop
    for (int m = m0 + m_off; m < min(M, m0 + m_off + 16); ++m) {
      float ag0 = 0, ag1 = 0, au0 = 0, au1 = 0;
      const int ng = (ng_out_base + wn * (N_PER_WARP / 16));
      for (int q = 0; q < (FusedSwiglu ? 1 : 2); ++q) {
        const int cur_ng = ng + q;
        if (cur_ng * 16 >= N_out) continue;
        ag0 = 0; ag1 = 0; au0 = 0; au1 = 0;
        for (int blk = 0; blk < nb; ++blk) {
          const uint4 wpk = W_rep[(static_cast<std::size_t>(cur_ng) * nb + blk) * 32 + lane];
          const float s0 = __half2float(W_scales[(static_cast<std::size_t>(cur_ng) * nb + blk) * 16 + groupID]);
          const float s1 = __half2float(W_scales[(static_cast<std::size_t>(cur_ng) * nb + blk) * 16 + groupID + 8]);
          const std::uint32_t w0w[2] = {wpk.x, wpk.y}, w1w[2] = {wpk.z, wpk.w};
          for (int p = 0; p < 8; ++p) {
            const int kk = (blk << 6) + k_pairs[p] + t * 2;
            const __half2 xh = *reinterpret_cast<const __half2*>(&A[static_cast<std::size_t>(m) * K + kk]);
            const __half2 d0 = unpackQ4Half2(w0w[p >> 2], (p & 3) * 4, sub_bias);
            const __half2 d1 = unpackQ4Half2(w1w[p >> 2], (p & 3) * 4, sub_bias);
            const float2 xf = __half22float2(xh), d0f = __half22float2(d0), d1f = __half22float2(d1);
            ag0 += (xf.x * d0f.x + xf.y * d0f.y) * s0;
            ag1 += (xf.x * d1f.x + xf.y * d1f.y) * s1;
          }
          if constexpr (FusedSwiglu) {
            const uint4 upk = W_rep[(static_cast<std::size_t>(cur_ng + inter_ng) * nb + blk) * 32 + lane];
            const float us0 = __half2float(W_scales[(static_cast<std::size_t>(cur_ng + inter_ng) * nb + blk) * 16 + groupID]);
            const float us1 = __half2float(W_scales[(static_cast<std::size_t>(cur_ng + inter_ng) * nb + blk) * 16 + groupID + 8]);
            const std::uint32_t u0w[2] = {upk.x, upk.y}, u1w[2] = {upk.z, upk.w};
            for (int p = 0; p < 8; ++p) {
              const int kk = (blk << 6) + k_pairs[p] + t * 2;
              const __half2 xh = *reinterpret_cast<const __half2*>(&A[static_cast<std::size_t>(m) * K + kk]);
              const __half2 d0 = unpackQ4Half2(u0w[p >> 2], (p & 3) * 4, sub_bias);
              const __half2 d1 = unpackQ4Half2(u1w[p >> 2], (p & 3) * 4, sub_bias);
              const float2 xf = __half22float2(xh), d0f = __half22float2(d0), d1f = __half22float2(d1);
              au0 += (xf.x * d0f.x + xf.y * d0f.y) * us0;
              au1 += (xf.x * d1f.x + xf.y * d1f.y) * us1;
            }
          }
        }
        ag0 += __shfl_xor_sync(0xFFFFFFFFu, ag0, 1); ag0 += __shfl_xor_sync(0xFFFFFFFFu, ag0, 2);
        ag1 += __shfl_xor_sync(0xFFFFFFFFu, ag1, 1); ag1 += __shfl_xor_sync(0xFFFFFFFFu, ag1, 2);
        if constexpr (FusedSwiglu) {
          au0 += __shfl_xor_sync(0xFFFFFFFFu, au0, 1); au0 += __shfl_xor_sync(0xFFFFFFFFu, au0, 2);
          au1 += __shfl_xor_sync(0xFFFFFFFFu, au1, 1); au1 += __shfl_xor_sync(0xFFFFFFFFu, au1, 2);
        }
        if (t == 0) {
          const int r0 = cur_ng * 16 + groupID, r1 = r0 + 8;
          if constexpr (FusedSwiglu) {
            if (r0 < N_out) storeOutVal(Y, static_cast<std::size_t>(m) * N_out + r0, fastSilu(ag0) * au0);
            if (r1 < N_out) storeOutVal(Y, static_cast<std::size_t>(m) * N_out + r1, fastSilu(ag1) * au1);
          } else {
            if (r0 < N_out) storeOutVal(Y, static_cast<std::size_t>(m) * N_out + r0, ag0 + (bias ? __half2float(bias[r0]) : 0.0f));
            if (r1 < N_out) storeOutVal(Y, static_cast<std::size_t>(m) * N_out + r1, ag1 + (bias ? __half2float(bias[r1]) : 0.0f));
          }
        }
      }
    }
  }
  (void)row_base;
#endif
}

// High-throughput 64x128 (or 64x64 FusedSwiglu) Tensor Core Q4 GEMM for large-M prefill (M > 128).
// 8 warps (256 threads): 2 M-tiles (32 rows) x 4 N8-tiles per warp = 8 MMAs per K16 step.
template <bool FusedSwiglu, typename OutT>
__global__ void q4GemmMma64x128Kernel(
    const __half* __restrict__ A,
    const uint4* __restrict__ W_rep,
    const __half* __restrict__ W_scales,
    const __half* __restrict__ bias,
    int M,
    int N_out,
    int K,
    OutT* __restrict__ Y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BM = 64;
  constexpr int BN = FusedSwiglu ? 64 : 128;
  constexpr int N_TILES_LOAD = 8;
  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;
  const int ng_out_base = blockIdx.x * (BN / 16);
  if (m0 >= M || n0 >= N_out) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wm = wid >> 2; // 0..1
  const int wn = wid & 3;  // 0..3
  const int nb = K >> 6;
  const int inter_ng = FusedSwiglu ? (N_out >> 4) : 0;

  __shared__ __half sA[2][BM][72];
  __shared__ uint4 sW[2][N_TILES_LOAD * 32];
  __shared__ __half sS[2][N_TILES_LOAD * 16];

  auto loadStage = [&](int st, int blk) {
    const int k0 = blk << 6;
    for (int i = tid; i < BM * 8; i += 256) {
      const int r = i >> 3;
      const int c = (i & 7) << 3;
      const int gr = m0 + r;
      uint4* dst = reinterpret_cast<uint4*>(&sA[st][r][c]);
      if (gr < M) {
        const std::uint32_t smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(dst));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :: "r"(smem_addr), "l"(&A[static_cast<std::size_t>(gr) * K + k0 + c]));
      } else {
        *dst = make_uint4(0, 0, 0, 0);
      }
    }
    {
      const int nt = tid >> 5;
      const int l = tid & 31;
      int ng = 0;
      bool valid_ng = false;
      if constexpr (FusedSwiglu) {
        const int is_up = (nt >= 4) ? 1 : 0;
        const int loc = nt - is_up * 4;
        ng = ng_out_base + loc + is_up * inter_ng;
        valid_ng = ((ng_out_base + loc) * 16 < N_out);
      } else {
        ng = ng_out_base + nt;
        valid_ng = (ng * 16 < N_out);
      }
      uint4* dst = &sW[st][tid];
      if (valid_ng) {
        const std::uint32_t smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(dst));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :: "r"(smem_addr), "l"(&W_rep[(static_cast<std::size_t>(ng) * nb + blk) * 32 + l]));
      } else {
        *dst = make_uint4(0, 0, 0, 0);
      }
    }
    if (tid < 128) {
      const int nt = tid >> 4;
      const int r = tid & 15;
      int ng = 0;
      bool valid_r = false;
      if constexpr (FusedSwiglu) {
        const int is_up = (nt >= 4) ? 1 : 0;
        const int loc = nt - is_up * 4;
        ng = ng_out_base + loc + is_up * inter_ng;
        valid_r = ((ng_out_base + loc) * 16 + r < N_out);
      } else {
        ng = ng_out_base + nt;
        valid_r = (ng * 16 + r < N_out);
      }
      sS[st][tid] = valid_r ? __ldg(&W_scales[(static_cast<std::size_t>(ng) * nb + blk) * 16 + r]) : __float2half(0.0f);
    }
    asm volatile("cp.async.commit_group;\n");
  };

  float acc[2][4][4] = {};
  const int groupID = lane >> 2;
  const int t = lane & 3;
  const std::uint32_t sub_u = 0x64086408u;
  const __half2 sub_bias = *reinterpret_cast<const __half2*>(&sub_u);

  loadStage(0, 0);
  for (int blk = 0; blk < nb; ++blk) {
    if (blk + 1 < nb) {
      loadStage((blk + 1) & 1, blk + 1);
      asm volatile("cp.async.wait_group 1;\n");
    } else {
      asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();

    const int st = blk & 1;
    const int nt0 = FusedSwiglu ? wn : (wn * 2);
    const int nt1 = FusedSwiglu ? (4 + wn) : (wn * 2 + 1);
    const uint4 wpk0 = sW[st][nt0 * 32 + lane];
    const uint4 wpk1 = sW[st][nt1 * 32 + lane];
    const __half2 sh0_0(sS[st][nt0 * 16 + groupID], sS[st][nt0 * 16 + groupID]);
    const __half2 sh0_1(sS[st][nt0 * 16 + groupID + 8], sS[st][nt0 * 16 + groupID + 8]);
    const __half2 sh1_0(sS[st][nt1 * 16 + groupID], sS[st][nt1 * 16 + groupID]);
    const __half2 sh1_1(sS[st][nt1 * 16 + groupID + 8], sS[st][nt1 * 16 + groupID + 8]);
    const std::uint32_t w0a[4] = {wpk0.x, wpk0.y, wpk0.z, wpk0.w};
    const std::uint32_t w1a[4] = {wpk1.x, wpk1.y, wpk1.z, wpk1.w};
    const int mr0 = wm * 32;
    const int mr1 = mr0 + 16;

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int kb = ks << 4;
      const std::uint32_t a0_0 = *reinterpret_cast<const std::uint32_t*>(&sA[st][mr0 + groupID][kb + t * 2]);
      const std::uint32_t a0_1 = *reinterpret_cast<const std::uint32_t*>(&sA[st][mr0 + groupID + 8][kb + t * 2]);
      const std::uint32_t a0_2 = *reinterpret_cast<const std::uint32_t*>(&sA[st][mr0 + groupID][kb + 8 + t * 2]);
      const std::uint32_t a0_3 = *reinterpret_cast<const std::uint32_t*>(&sA[st][mr0 + groupID + 8][kb + 8 + t * 2]);
      const std::uint32_t a1_0 = *reinterpret_cast<const std::uint32_t*>(&sA[st][mr1 + groupID][kb + t * 2]);
      const std::uint32_t a1_1 = *reinterpret_cast<const std::uint32_t*>(&sA[st][mr1 + groupID + 8][kb + t * 2]);
      const std::uint32_t a1_2 = *reinterpret_cast<const std::uint32_t*>(&sA[st][mr1 + groupID][kb + 8 + t * 2]);
      const std::uint32_t a1_3 = *reinterpret_cast<const std::uint32_t*>(&sA[st][mr1 + groupID + 8][kb + 8 + t * 2]);

      const int wi = ks >> 1;
      const int sh_a = (ks & 1) ? 8 : 0;
      const int sh_b = sh_a + 4;
      const __half2 b0a = __hmul2(unpackQ4Half2(w0a[wi], sh_a, sub_bias), sh0_0);
      const __half2 b0b = __hmul2(unpackQ4Half2(w0a[wi], sh_b, sub_bias), sh0_0);
      const __half2 b1a = __hmul2(unpackQ4Half2(w0a[2 + wi], sh_a, sub_bias), sh0_1);
      const __half2 b1b = __hmul2(unpackQ4Half2(w0a[2 + wi], sh_b, sub_bias), sh0_1);
      const __half2 b2a = __hmul2(unpackQ4Half2(w1a[wi], sh_a, sub_bias), sh1_0);
      const __half2 b2b = __hmul2(unpackQ4Half2(w1a[wi], sh_b, sub_bias), sh1_0);
      const __half2 b3a = __hmul2(unpackQ4Half2(w1a[2 + wi], sh_a, sub_bias), sh1_1);
      const __half2 b3b = __hmul2(unpackQ4Half2(w1a[2 + wi], sh_b, sub_bias), sh1_1);

      const std::uint32_t rb[4][2] = {
        {*reinterpret_cast<const std::uint32_t*>(&b0a), *reinterpret_cast<const std::uint32_t*>(&b0b)},
        {*reinterpret_cast<const std::uint32_t*>(&b1a), *reinterpret_cast<const std::uint32_t*>(&b1b)},
        {*reinterpret_cast<const std::uint32_t*>(&b2a), *reinterpret_cast<const std::uint32_t*>(&b2b)},
        {*reinterpret_cast<const std::uint32_t*>(&b3a), *reinterpret_cast<const std::uint32_t*>(&b3b)}
      };
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                     : "+f"(acc[0][q][0]),"+f"(acc[0][q][1]),"+f"(acc[0][q][2]),"+f"(acc[0][q][3])
                     : "r"(a0_0),"r"(a0_1),"r"(a0_2),"r"(a0_3),"r"(rb[q][0]),"r"(rb[q][1]));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                     : "+f"(acc[1][q][0]),"+f"(acc[1][q][1]),"+f"(acc[1][q][2]),"+f"(acc[1][q][3])
                     : "r"(a1_0),"r"(a1_1),"r"(a1_2),"r"(a1_3),"r"(rb[q][0]),"r"(rb[q][1]));
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int r0 = m0 + wm * 32 + mi * 16 + groupID;
    const int r1 = r0 + 8;
    if constexpr (FusedSwiglu) {
      const int c_base = n0 + wn * 16;
      #pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int c0 = c_base + q * 8 + t * 2, c1 = c0 + 1;
        if (r0 < M) {
          if (c0 < N_out) storeOutVal(Y, static_cast<std::size_t>(r0) * N_out + c0, fastSilu(acc[mi][q][0]) * acc[mi][2 + q][0]);
          if (c1 < N_out) storeOutVal(Y, static_cast<std::size_t>(r0) * N_out + c1, fastSilu(acc[mi][q][1]) * acc[mi][2 + q][1]);
        }
        if (r1 < M) {
          if (c0 < N_out) storeOutVal(Y, static_cast<std::size_t>(r1) * N_out + c0, fastSilu(acc[mi][q][2]) * acc[mi][2 + q][2]);
          if (c1 < N_out) storeOutVal(Y, static_cast<std::size_t>(r1) * N_out + c1, fastSilu(acc[mi][q][3]) * acc[mi][2 + q][3]);
        }
      }
    } else {
      const int c_base = n0 + wn * 32;
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int c0 = c_base + q * 8 + t * 2, c1 = c0 + 1;
        const float b0 = (bias && c0 < N_out) ? __half2float(bias[c0]) : 0.0f;
        const float b1 = (bias && c1 < N_out) ? __half2float(bias[c1]) : 0.0f;
        if (r0 < M) {
          if (c0 < N_out) storeOutVal(Y, static_cast<std::size_t>(r0) * N_out + c0, acc[mi][q][0] + b0);
          if (c1 < N_out) storeOutVal(Y, static_cast<std::size_t>(r0) * N_out + c1, acc[mi][q][1] + b1);
        }
        if (r1 < M) {
          if (c0 < N_out) storeOutVal(Y, static_cast<std::size_t>(r1) * N_out + c0, acc[mi][q][2] + b0);
          if (c1 < N_out) storeOutVal(Y, static_cast<std::size_t>(r1) * N_out + c1, acc[mi][q][3] + b1);
        }
      }
    }
  }
#else
  (void)A; (void)W_rep; (void)W_scales; (void)bias; (void)M; (void)N_out; (void)K; (void)Y;
#endif
}

// --- Repacked Q2 / Q2_G16 GEMV (M == 1..3) with True 2-Bit Loads & Group-16 Scales ---

template <int Warps, int TileM, bool FusedSwiglu, typename OutT>
__global__ void q2G16GemvRepackedKernel(
    const __half* __restrict__ X,
    const uint2* __restrict__ W_rep,
    const __half* __restrict__ W_scales,
    const __half* __restrict__ bias,
    int M,
    int N_out,
    int K,
    OutT* __restrict__ Y) {
  const int ng = blockIdx.x;
  const int n0_base = ng * 16;
  if (n0_base >= N_out) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int t = lane & 3;
  const int nb = K >> 6;

  extern __shared__ __half2 sx_dyn[];
  __half2* sx = sx_dyn;
  const uint4* X4 = reinterpret_cast<const uint4*>(X);
  const int k_u4 = K >> 3;
  for (int m = 0; m < M; ++m) {
    uint4* s4 = reinterpret_cast<uint4*>(sx + m * (K >> 1));
    const uint4* xm4 = X4 + static_cast<std::size_t>(m) * k_u4;
    for (int i = tid; i < k_u4; i += Warps * 32) {
      s4[i] = xm4[i];
    }
  }
  __syncthreads();

  const std::uint32_t sub_u = 0x64026402u;
  const __half2 sub_bias = *reinterpret_cast<const __half2*>(&sub_u);

  float acc_g0[TileM] = {};
  float acc_g1[TileM] = {};
  float acc_u0[TileM] = {};
  float acc_u1[TileM] = {};

  const std::size_t tile_base = static_cast<std::size_t>(ng) * nb;
  const std::size_t up_tile_off = FusedSwiglu ? (static_cast<std::size_t>(N_out >> 4) * nb) : 0;

  for (int blk = wid; blk < nb; blk += Warps) {
    const std::size_t b_tile = tile_base + blk;
    const uint2 wpk = __ldg(&W_rep[b_tile * 32 + lane]);
    const __half* gs_ptr = W_scales + b_tile * 64 + groupID;

    uint2 upk = make_uint2(0, 0);
    const __half* us_ptr = nullptr;
    if constexpr (FusedSwiglu) {
      const std::size_t ub_tile = tile_base + up_tile_off + blk;
      upk = __ldg(&W_rep[ub_tile * 32 + lane]);
      us_ptr = W_scales + ub_tile * 64 + groupID;
    }

    const int k_h2 = blk * 32 + t;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
      const int p0 = g * 2;
      const int sh0 = p0 * 2;
      const int sh1 = (p0 + 1) * 2;
      const __half2 w0a = unpackQ2Half2(wpk.x, sh0, sub_bias);
      const __half2 w0b = unpackQ2Half2(wpk.x, sh1, sub_bias);
      const __half2 w1a = unpackQ2Half2(wpk.y, sh0, sub_bias);
      const __half2 w1b = unpackQ2Half2(wpk.y, sh1, sub_bias);
      const float gs0 = __half2float(__ldg(&gs_ptr[g * 16]));
      const float gs1 = __half2float(__ldg(&gs_ptr[g * 16 + 8]));

      #pragma unroll
      for (int m = 0; m < TileM; ++m) {
        if (m < M) {
          const __half2* xm = sx + m * (K >> 1) + k_h2;
          const __half2 x0 = xm[p0 * 4];
          const __half2 x1 = xm[(p0 + 1) * 4];
          const __half2 dp0 = __hfma2(w0b, x1, __hmul2(w0a, x0));
          const __half2 dp1 = __hfma2(w1b, x1, __hmul2(w1a, x0));
          acc_g0[m] += (__half2float(dp0.x) + __half2float(dp0.y)) * gs0;
          acc_g1[m] += (__half2float(dp1.x) + __half2float(dp1.y)) * gs1;
        }
      }

      if constexpr (FusedSwiglu) {
        const __half2 u0a = unpackQ2Half2(upk.x, sh0, sub_bias);
        const __half2 u0b = unpackQ2Half2(upk.x, sh1, sub_bias);
        const __half2 u1a = unpackQ2Half2(upk.y, sh0, sub_bias);
        const __half2 u1b = unpackQ2Half2(upk.y, sh1, sub_bias);
        const float us0 = __half2float(__ldg(&us_ptr[g * 16]));
        const float us1 = __half2float(__ldg(&us_ptr[g * 16 + 8]));

        #pragma unroll
        for (int m = 0; m < TileM; ++m) {
          if (m < M) {
            const __half2* xm = sx + m * (K >> 1) + k_h2;
            const __half2 x0 = xm[p0 * 4];
            const __half2 x1 = xm[(p0 + 1) * 4];
            const __half2 dp0 = __hfma2(u0b, x1, __hmul2(u0a, x0));
            const __half2 dp1 = __hfma2(u1b, x1, __hmul2(u1a, x0));
            acc_u0[m] += (__half2float(dp0.x) + __half2float(dp0.y)) * us0;
            acc_u1[m] += (__half2float(dp1.x) + __half2float(dp1.y)) * us1;
          }
        }
      }
    }
  }

  __shared__ float sm_g[TileM][Warps][16];
  __shared__ float sm_u[TileM][Warps][16];
  #pragma unroll
  for (int m = 0; m < TileM; ++m) {
    if (m < M) {
      float vg0 = acc_g0[m], vg1 = acc_g1[m];
      vg0 += __shfl_xor_sync(0xFFFFFFFFu, vg0, 1);
      vg0 += __shfl_xor_sync(0xFFFFFFFFu, vg0, 2);
      vg1 += __shfl_xor_sync(0xFFFFFFFFu, vg1, 1);
      vg1 += __shfl_xor_sync(0xFFFFFFFFu, vg1, 2);
      if (t == 0) {
        sm_g[m][wid][groupID] = vg0;
        sm_g[m][wid][groupID + 8] = vg1;
      }
      if constexpr (FusedSwiglu) {
        float vu0 = acc_u0[m], vu1 = acc_u1[m];
        vu0 += __shfl_xor_sync(0xFFFFFFFFu, vu0, 1);
        vu0 += __shfl_xor_sync(0xFFFFFFFFu, vu0, 2);
        vu1 += __shfl_xor_sync(0xFFFFFFFFu, vu1, 1);
        vu1 += __shfl_xor_sync(0xFFFFFFFFu, vu1, 2);
        if (t == 0) {
          sm_u[m][wid][groupID] = vu0;
          sm_u[m][wid][groupID + 8] = vu1;
        }
      }
    }
  }
  __syncthreads();

  if (tid < 16) {
    const int row = n0_base + tid;
    if (row < N_out) {
      const float b = (!FusedSwiglu && bias) ? __half2float(bias[row]) : 0.0f;
      for (int m = 0; m < M; ++m) {
        float sg = b;
        #pragma unroll
        for (int w = 0; w < Warps; ++w) sg += sm_g[m][w][tid];
        if constexpr (FusedSwiglu) {
          float su = 0.0f;
          #pragma unroll
          for (int w = 0; w < Warps; ++w) su += sm_u[m][w][tid];
          storeOutVal(Y, static_cast<std::size_t>(m) * N_out + row, fastSilu(sg) * su);
        } else {
          storeOutVal(Y, static_cast<std::size_t>(m) * N_out + row, sg);
        }
      }
    }
  }
}

// --- Pipelined Tensor Core Q2 / Q2_G16 GEMM (mma.sync.m16n8k16 + Group-16 Scales + Optional FusedSwiglu) ---

template <int BM, int WarpsM, int WarpsN, bool FusedSwiglu, typename OutT>
__global__ void q2G16GemmMmaKernel(
    const __half* __restrict__ A,
    const uint2* __restrict__ W_rep,
    const __half* __restrict__ W_scales,
    const __half* __restrict__ bias,
    int M,
    int N_out,
    int K,
    OutT* __restrict__ Y) {
  constexpr int N_PER_WARP = FusedSwiglu ? 16 : 32;
  constexpr int BN = WarpsN * N_PER_WARP;
  constexpr int N_TILES_LOAD = WarpsN * 2;
  constexpr int THREADS = WarpsM * WarpsN * 32;
  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;
  const int ng_out_base = blockIdx.x * (BN / 16);
  if (m0 >= M || n0 >= N_out) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wm = wid / WarpsN;
  const int wn = wid % WarpsN;
  const int nb = K >> 6;
  const int inter_ng = FusedSwiglu ? (N_out >> 4) : 0;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ __half sA[2][BM][72];
  __shared__ uint2 sW[2][N_TILES_LOAD * 32];
  __shared__ __half sS[2][N_TILES_LOAD * 64];

  auto loadStage = [&](int st, int blk) {
    const int k0 = blk << 6;
    const int total_a_u4 = BM * 8;
    for (int i = tid; i < total_a_u4; i += THREADS) {
      const int r = i >> 3;
      const int c = (i & 7) << 3;
      const int gr = m0 + r;
      uint4* dst = reinterpret_cast<uint4*>(&sA[st][r][c]);
      if (gr < M) {
        const std::uint32_t smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(dst));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :: "r"(smem_addr), "l"(&A[static_cast<std::size_t>(gr) * K + k0 + c]));
      } else {
        *dst = make_uint4(0, 0, 0, 0);
      }
    }

    const int total_w_u2 = N_TILES_LOAD * 32;
    for (int i = tid; i < total_w_u2; i += THREADS) {
      const int nt = i >> 5;
      const int l = i & 31;
      int ng = 0;
      bool valid_ng = false;
      if constexpr (FusedSwiglu) {
        const int is_up = (nt >= WarpsN) ? 1 : 0;
        const int loc = nt - is_up * WarpsN;
        ng = ng_out_base + loc + is_up * inter_ng;
        valid_ng = ((ng_out_base + loc) * 16 < N_out);
      } else {
        ng = ng_out_base + nt;
        valid_ng = (ng * 16 < N_out);
      }
      uint2* dst = &sW[st][i];
      if (valid_ng) {
        const std::uint32_t smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(dst));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"
                     :: "r"(smem_addr), "l"(&W_rep[(static_cast<std::size_t>(ng) * nb + blk) * 32 + l]));
      } else {
        *dst = make_uint2(0, 0);
      }
    }

    const int total_s_h = N_TILES_LOAD * 64;
    for (int i = tid; i < total_s_h; i += THREADS) {
      const int nt = i >> 6;
      const int sub_i = i & 63;
      const int g = sub_i >> 4;
      const int r = sub_i & 15;
      int ng = 0;
      bool valid_r = false;
      if constexpr (FusedSwiglu) {
        const int is_up = (nt >= WarpsN) ? 1 : 0;
        const int loc = nt - is_up * WarpsN;
        ng = ng_out_base + loc + is_up * inter_ng;
        valid_r = ((ng_out_base + loc) * 16 + r < N_out);
      } else {
        ng = ng_out_base + nt;
        valid_r = (ng * 16 + r < N_out);
      }
      sS[st][i] = valid_r ? __ldg(&W_scales[((static_cast<std::size_t>(ng) * nb + blk) * 4 + g) * 16 + r]) : __float2half(0.0f);
    }
    asm volatile("cp.async.commit_group;\n");
  };

  float acc[4][4] = {};
  const int groupID = lane >> 2;
  const int t = lane & 3;
  const std::uint32_t sub_u = 0x64026402u;
  const __half2 sub_bias = *reinterpret_cast<const __half2*>(&sub_u);

  loadStage(0, 0);
  for (int blk = 0; blk < nb; ++blk) {
    if (blk + 1 < nb) {
      loadStage((blk + 1) & 1, blk + 1);
      asm volatile("cp.async.wait_group 1;\n");
    } else {
      asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();

    const int st = blk & 1;
    const int nt0 = FusedSwiglu ? wn : (wn * 2);
    const int nt1 = FusedSwiglu ? (WarpsN + wn) : (wn * 2 + 1);
    const uint2 wpk0 = sW[st][nt0 * 32 + lane];
    const uint2 wpk1 = sW[st][nt1 * 32 + lane];
    const int mr = wm * 16;

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int k_base = ks << 4;
      const std::uint32_t a0 = *reinterpret_cast<const std::uint32_t*>(&sA[st][mr + groupID][k_base + t * 2]);
      const std::uint32_t a1 = *reinterpret_cast<const std::uint32_t*>(&sA[st][mr + groupID + 8][k_base + t * 2]);
      const std::uint32_t a2 = *reinterpret_cast<const std::uint32_t*>(&sA[st][mr + groupID][k_base + 8 + t * 2]);
      const std::uint32_t a3 = *reinterpret_cast<const std::uint32_t*>(&sA[st][mr + groupID + 8][k_base + 8 + t * 2]);

      const __half s0_0 = sS[st][nt0 * 64 + ks * 16 + groupID];
      const __half s0_1 = sS[st][nt0 * 64 + ks * 16 + groupID + 8];
      const __half s1_0 = sS[st][nt1 * 64 + ks * 16 + groupID];
      const __half s1_1 = sS[st][nt1 * 64 + ks * 16 + groupID + 8];
      const __half2 sh0_0(s0_0, s0_0), sh0_1(s0_1, s0_1), sh1_0(s1_0, s1_0), sh1_1(s1_1, s1_1);

      const int sh = ks * 4;
      __half2 b0a = __hmul2(unpackQ2Half2(wpk0.x, sh, sub_bias), sh0_0);
      __half2 b0b = __hmul2(unpackQ2Half2(wpk0.x, sh + 2, sub_bias), sh0_0);
      __half2 b1a = __hmul2(unpackQ2Half2(wpk0.y, sh, sub_bias), sh0_1);
      __half2 b1b = __hmul2(unpackQ2Half2(wpk0.y, sh + 2, sub_bias), sh0_1);
      __half2 b2a = __hmul2(unpackQ2Half2(wpk1.x, sh, sub_bias), sh1_0);
      __half2 b2b = __hmul2(unpackQ2Half2(wpk1.x, sh + 2, sub_bias), sh1_0);
      __half2 b3a = __hmul2(unpackQ2Half2(wpk1.y, sh, sub_bias), sh1_1);
      __half2 b3b = __hmul2(unpackQ2Half2(wpk1.y, sh + 2, sub_bias), sh1_1);

      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                   : "+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3])
                   : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(*reinterpret_cast<std::uint32_t*>(&b0a)),"r"(*reinterpret_cast<std::uint32_t*>(&b0b)));
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                   : "+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3])
                   : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(*reinterpret_cast<std::uint32_t*>(&b1a)),"r"(*reinterpret_cast<std::uint32_t*>(&b1b)));
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                   : "+f"(acc[2][0]),"+f"(acc[2][1]),"+f"(acc[2][2]),"+f"(acc[2][3])
                   : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(*reinterpret_cast<std::uint32_t*>(&b2a)),"r"(*reinterpret_cast<std::uint32_t*>(&b2b)));
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                   : "+f"(acc[3][0]),"+f"(acc[3][1]),"+f"(acc[3][2]),"+f"(acc[3][3])
                   : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(*reinterpret_cast<std::uint32_t*>(&b3a)),"r"(*reinterpret_cast<std::uint32_t*>(&b3b)));
    }
    __syncthreads();
  }

  const int r0 = m0 + wm * 16 + groupID;
  const int r1 = r0 + 8;
  if constexpr (FusedSwiglu) {
    const int c_base = n0 + wn * 16;
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int c0 = c_base + q * 8 + t * 2;
      const int c1 = c0 + 1;
      if (r0 < M) {
        if (c0 < N_out) storeOutVal(Y, static_cast<std::size_t>(r0) * N_out + c0, fastSilu(acc[q][0]) * acc[2 + q][0]);
        if (c1 < N_out) storeOutVal(Y, static_cast<std::size_t>(r0) * N_out + c1, fastSilu(acc[q][1]) * acc[2 + q][1]);
      }
      if (r1 < M) {
        if (c0 < N_out) storeOutVal(Y, static_cast<std::size_t>(r1) * N_out + c0, fastSilu(acc[q][2]) * acc[2 + q][2]);
        if (c1 < N_out) storeOutVal(Y, static_cast<std::size_t>(r1) * N_out + c1, fastSilu(acc[q][3]) * acc[2 + q][3]);
      }
    }
  } else {
    const int c_base = n0 + wn * 32;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int c0 = c_base + q * 8 + t * 2;
      const int c1 = c0 + 1;
      const float b0 = (bias && c0 < N_out) ? __half2float(bias[c0]) : 0.0f;
      const float b1 = (bias && c1 < N_out) ? __half2float(bias[c1]) : 0.0f;
      if (r0 < M) {
        if (c0 < N_out) storeOutVal(Y, static_cast<std::size_t>(r0) * N_out + c0, acc[q][0] + b0);
        if (c1 < N_out) storeOutVal(Y, static_cast<std::size_t>(r0) * N_out + c1, acc[q][1] + b1);
      }
      if (r1 < M) {
        if (c0 < N_out) storeOutVal(Y, static_cast<std::size_t>(r1) * N_out + c0, acc[q][2] + b0);
        if (c1 < N_out) storeOutVal(Y, static_cast<std::size_t>(r1) * N_out + c1, acc[q][3] + b1);
      }
    }
  }
#else
  const int groupID = lane >> 2;
  const int t = lane & 3;
  const std::uint32_t sub_u = 0x64026402u;
  const __half2 sub_bias = *reinterpret_cast<const __half2*>(&sub_u);
  const int k_pairs[8] = {0, 8, 16, 24, 32, 40, 48, 56};
  for (int m_off = wm * 16; m_off < BM && m0 + m_off < M; m_off += WarpsM * 16) {
    for (int m = m0 + m_off; m < min(M, m0 + m_off + 16); ++m) {
      const int ng = (ng_out_base + wn * (N_PER_WARP / 16));
      for (int q = 0; q < (FusedSwiglu ? 1 : 2); ++q) {
        const int cur_ng = ng + q;
        if (cur_ng * 16 >= N_out) continue;
        float ag0 = 0, ag1 = 0, au0 = 0, au1 = 0;
        for (int blk = 0; blk < nb; ++blk) {
          const uint2 wpk = W_rep[(static_cast<std::size_t>(cur_ng) * nb + blk) * 32 + lane];
          const __half* ws_b = W_scales + (static_cast<std::size_t>(cur_ng) * nb + blk) * 64;
          for (int p = 0; p < 8; ++p) {
            const int g = p >> 1;
            const float s0 = __half2float(ws_b[g * 16 + groupID]);
            const float s1 = __half2float(ws_b[g * 16 + groupID + 8]);
            const int kk = (blk << 6) + k_pairs[p] + t * 2;
            const __half2 xh = *reinterpret_cast<const __half2*>(&A[static_cast<std::size_t>(m) * K + kk]);
            const __half2 d0 = unpackQ2Half2(wpk.x, p * 2, sub_bias);
            const __half2 d1 = unpackQ2Half2(wpk.y, p * 2, sub_bias);
            const float2 xf = __half22float2(xh), d0f = __half22float2(d0), d1f = __half22float2(d1);
            ag0 += (xf.x * d0f.x + xf.y * d0f.y) * s0;
            ag1 += (xf.x * d1f.x + xf.y * d1f.y) * s1;
          }
          if constexpr (FusedSwiglu) {
            const uint2 upk = W_rep[(static_cast<std::size_t>(cur_ng + inter_ng) * nb + blk) * 32 + lane];
            const __half* us_b = W_scales + (static_cast<std::size_t>(cur_ng + inter_ng) * nb + blk) * 64;
            for (int p = 0; p < 8; ++p) {
              const int g = p >> 1;
              const float us0 = __half2float(us_b[g * 16 + groupID]);
              const float us1 = __half2float(us_b[g * 16 + groupID + 8]);
              const int kk = (blk << 6) + k_pairs[p] + t * 2;
              const __half2 xh = *reinterpret_cast<const __half2*>(&A[static_cast<std::size_t>(m) * K + kk]);
              const __half2 d0 = unpackQ2Half2(upk.x, p * 2, sub_bias);
              const __half2 d1 = unpackQ2Half2(upk.y, p * 2, sub_bias);
              const float2 xf = __half22float2(xh), d0f = __half22float2(d0), d1f = __half22float2(d1);
              au0 += (xf.x * d0f.x + xf.y * d0f.y) * us0;
              au1 += (xf.x * d1f.x + xf.y * d1f.y) * us1;
            }
          }
        }
        ag0 += __shfl_xor_sync(0xFFFFFFFFu, ag0, 1); ag0 += __shfl_xor_sync(0xFFFFFFFFu, ag0, 2);
        ag1 += __shfl_xor_sync(0xFFFFFFFFu, ag1, 1); ag1 += __shfl_xor_sync(0xFFFFFFFFu, ag1, 2);
        if constexpr (FusedSwiglu) {
          au0 += __shfl_xor_sync(0xFFFFFFFFu, au0, 1); au0 += __shfl_xor_sync(0xFFFFFFFFu, au0, 2);
          au1 += __shfl_xor_sync(0xFFFFFFFFu, au1, 1); au1 += __shfl_xor_sync(0xFFFFFFFFu, au1, 2);
        }
        if (t == 0) {
          const int r0 = cur_ng * 16 + groupID, r1 = r0 + 8;
          if constexpr (FusedSwiglu) {
            if (r0 < N_out) storeOutVal(Y, static_cast<std::size_t>(m) * N_out + r0, fastSilu(ag0) * au0);
            if (r1 < N_out) storeOutVal(Y, static_cast<std::size_t>(m) * N_out + r1, fastSilu(ag1) * au1);
          } else {
            if (r0 < N_out) storeOutVal(Y, static_cast<std::size_t>(m) * N_out + r0, ag0 + (bias ? __half2float(bias[r0]) : 0.0f));
            if (r1 < N_out) storeOutVal(Y, static_cast<std::size_t>(m) * N_out + r1, ag1 + (bias ? __half2float(bias[r1]) : 0.0f));
          }
        }
      }
    }
  }
#endif
}

__global__ void advanceMultiBatchDecodeStepKernel(
    const std::int32_t* __restrict__ d_next_toks,
    int B_cur,
    int step_j,
    const std::int32_t* __restrict__ stop_ids,
    int num_stops,
    std::int32_t eos_id,
    int do_rep,
    int vocab_size,
    int pen_words_per_slot,
    int dummy_slot,
    int kv_seq_cap,
    std::uint32_t* __restrict__ d_pen_bits,
    int* __restrict__ d_stopped,
    std::int32_t* __restrict__ d_out_toks,
    std::int32_t* __restrict__ d_in_ids,
    std::int32_t* __restrict__ d_pos_ids,
    int* __restrict__ d_kv_wpos,
    int* __restrict__ d_slot_ids) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= B_cur) return;
  const std::int32_t tok = d_next_toks[i];
  d_out_toks[static_cast<std::size_t>(step_j) * B_cur + i] = tok;
  bool is_s = (d_stopped[i] != 0) || (tok == eos_id);
  if (!is_s && stop_ids) {
    for (int k = 0; k < num_stops; ++k) {
      if (stop_ids[k] == tok) { is_s = true; break; }
    }
  }
  const int slot = d_slot_ids[i];
  if (!is_s && do_rep && slot < dummy_slot && tok >= 0 && tok < vocab_size) {
    atomicOr(&d_pen_bits[static_cast<std::size_t>(slot) * pen_words_per_slot + (static_cast<std::uint32_t>(tok) >> 5)],
             1u << (static_cast<std::uint32_t>(tok) & 31u));
  }
  const int stopped = is_s ? 1 : 0;
  d_stopped[i] = stopped;
  const int next_pos = d_pos_ids[i] + 1;
  d_in_ids[i] = stopped ? 0 : tok;
  d_pos_ids[i] = next_pos;
  d_kv_wpos[i] = stopped ? 0 : ((next_pos < kv_seq_cap) ? next_pos : (kv_seq_cap - 1));
  d_slot_ids[i] = stopped ? dummy_slot : slot;
}

__global__ void scatterPermutedTokensKernel(
    const std::int32_t* __restrict__ src_toks,
    const int* __restrict__ orig_pos,
    int M_lm,
    std::int32_t* __restrict__ dst_toks) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < M_lm) {
    dst_toks[orig_pos[i]] = src_toks[i];
  }
}

// --- Fused QKNorm + RoPE + F16/FP8 KV Write + GQA KV-Shared Split-K FlashDecoding ---

template <bool Fp8Kv>
__global__ void hunyuanRopeQkNormWriteKvHalfKernel(
    const __half* __restrict__ qkv,
    const std::int32_t* __restrict__ pos_ids,
    const __half* __restrict__ cos_cache,
    const __half* __restrict__ sin_cache,
    const __half* __restrict__ q_w,
    const __half* __restrict__ k_w,
    const int* __restrict__ slot_ids,
    const int* __restrict__ kv_write_pos,
    const int* __restrict__ slot_pref_len,
    int layer_idx,
    int num_layers,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int kv_seq_cap,
    float eps,
    int qk_norm_before_rope,
    int M,
    __half* __restrict__ q_out,
    void* __restrict__ k_slab,
    void* __restrict__ v_slab,
    __half* __restrict__ k_scale_slab,
    __half* __restrict__ v_scale_slab) {
  const int m = blockIdx.y;
  const int head = blockIdx.x;
  const int tid = threadIdx.x;
  if (m >= M) return;

  const int q_dim = num_q_heads * head_dim;
  const int kv_dim = num_kv_heads * head_dim;
  const int qkv_stride = q_dim + 2 * kv_dim;
  const int half_d = head_dim >> 1;
  const __half* qkv_m = qkv + static_cast<std::size_t>(m) * qkv_stride;

  const int slot = slot_ids[m];
  const int pref_len = slot_pref_len ? slot_pref_len[slot] : 0;
  const int local_wpos = kv_write_pos[m] - pref_len;

  const int sc_groups = (head_dim == 128) ? 4 : 1;
  auto kvElemBase = [&](int kvh) -> std::size_t {
    return ((static_cast<std::size_t>(slot) * num_layers + layer_idx) * num_kv_heads + kvh) * kv_seq_cap + local_wpos;
  };
  auto kvScaleOff = [&](int kvh) -> std::size_t {
    return kvElemBase(kvh) * sc_groups;
  };
  auto kvDstOff = [&](int kvh) -> std::size_t {
    return kvElemBase(kvh) * head_dim;
  };

  __shared__ float warp_sq[4];
  const int wid = tid >> 5;
  const int lane = tid & 31;

  auto writeFp8Kv = [&](int kvh, float x0, float x1, void* slab, __half* sc_slab) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    if (head_dim == 128) {
      if (wid < 2) {
        float a0 = fabsf(x0), a1 = fabsf(x1);
        for (int off = 16; off > 0; off >>= 1) {
          a0 = fmaxf(a0, __shfl_xor_sync(0xFFFFFFFFu, a0, off));
          a1 = fmaxf(a1, __shfl_xor_sync(0xFFFFFFFFu, a1, off));
        }
        const __half hs0 = __float2half((a0 > 1e-6f) ? (a0 / 448.0f) : 1.0f);
        const __half hs1 = __float2half((a1 > 1e-6f) ? (a1 / 448.0f) : 1.0f);
        const float inv0 = 1.0f / __half2float(hs0);
        const float inv1 = 1.0f / __half2float(hs1);
        std::uint8_t* dst8 = static_cast<std::uint8_t*>(slab) + kvDstOff(kvh);
        dst8[tid] = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(x0 * inv0, __NV_SATFINITE, __NV_E4M3));
        dst8[tid + 64] = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(x1 * inv1, __NV_SATFINITE, __NV_E4M3));
        if (lane == 0) {
          const std::size_t sc_off = kvScaleOff(kvh);
          sc_slab[sc_off + wid] = hs0;
          sc_slab[sc_off + wid + 2] = hs1;
        }
      }
      return;
    }
    float amax = (tid < half_d) ? fmaxf(fabsf(x0), fabsf(x1)) : 0.0f;
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    if (tid < 4) warp_sq[tid] = 0.0f;
    __syncthreads();
    if (lane == 0 && wid < 4) warp_sq[wid] = amax;
    __syncthreads();
    if (tid == 0) {
      float mx = fmaxf(fmaxf(warp_sq[0], warp_sq[1]), fmaxf(warp_sq[2], warp_sq[3]));
      warp_sq[0] = (mx > 1e-6f) ? (mx / 448.0f) : 1.0f;
    }
    __syncthreads();
    const float sc = warp_sq[0];
    const float inv_sc = 1.0f / sc;
    if (tid < half_d) {
      std::uint8_t* dst8 = static_cast<std::uint8_t*>(slab) + kvDstOff(kvh);
      dst8[tid] = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(x0 * inv_sc, __NV_SATFINITE, __NV_E4M3));
      dst8[tid + half_d] = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(x1 * inv_sc, __NV_SATFINITE, __NV_E4M3));
    }
    if (tid == 0) sc_slab[kvScaleOff(kvh)] = __float2half(sc);
#else
    (void)kvh; (void)x0; (void)x1; (void)slab; (void)sc_slab;
#endif
  };

  if (head >= num_q_heads + num_kv_heads) {
    const int vh = head - (num_q_heads + num_kv_heads);
    if (vh < num_kv_heads) {
      const __half* vin = qkv_m + q_dim + kv_dim + vh * head_dim;
      if constexpr (Fp8Kv) {
        const float v0 = (tid < half_d) ? __half2float(vin[tid]) : 0.0f;
        const float v1 = (tid < half_d) ? __half2float(vin[tid + half_d]) : 0.0f;
        writeFp8Kv(vh, v0, v1, v_slab, v_scale_slab);
      } else if (tid < half_d) {
        __half* vdst = static_cast<__half*>(v_slab) + kvDstOff(vh);
        vdst[tid] = vin[tid];
        vdst[tid + half_d] = vin[tid + half_d];
      }
    }
    return;
  }

  const int pos = pos_ids[m];
  const __half* cos_r = cos_cache + static_cast<std::size_t>(pos) * half_d;
  const __half* sin_r = sin_cache + static_cast<std::size_t>(pos) * half_d;
  const bool is_q = (head < num_q_heads);
  const int kvh = head - num_q_heads;
  const __half* x = is_q ? (qkv_m + head * head_dim) : (qkv_m + q_dim + kvh * head_dim);
  const __half* w = is_q ? q_w : k_w;

  if (tid < 4) warp_sq[tid] = 0.0f;
  __syncthreads();

  float out0 = 0.0f, out1 = 0.0f;
  if (qk_norm_before_rope != 0) {
    float x0 = 0.0f, x1 = 0.0f, sq = 0.0f;
    if (tid < half_d) {
      x0 = __half2float(x[tid]);
      x1 = __half2float(x[tid + half_d]);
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
    if (tid < half_d) {
      const float n0 = x0 * inv * __half2float(w[tid]);
      const float n1 = x1 * inv * __half2float(w[tid + half_d]);
      const float c = __half2float(cos_r[tid]);
      const float sn = __half2float(sin_r[tid]);
      out0 = n0 * c - n1 * sn;
      out1 = n1 * c + n0 * sn;
    }
  } else {
    float r0 = 0.0f, r1 = 0.0f, sq = 0.0f;
    if (tid < half_d) {
      const float x0 = __half2float(x[tid]);
      const float x1 = __half2float(x[tid + half_d]);
      const float c = __half2float(cos_r[tid]);
      const float sn = __half2float(sin_r[tid]);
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
    if (tid < half_d) {
      out0 = r0 * inv * __half2float(w[tid]);
      out1 = r1 * inv * __half2float(w[tid + half_d]);
    }
  }

  if (is_q) {
    if (tid < half_d) {
      __half* qdst = q_out + static_cast<std::size_t>(m) * q_dim + head * head_dim;
      qdst[tid] = __float2half(out0);
      qdst[tid + half_d] = __float2half(out1);
    }
  } else if constexpr (Fp8Kv) {
    writeFp8Kv(kvh, out0, out1, k_slab, k_scale_slab);
  } else {
    if (tid < half_d) {
      __half* kdst = static_cast<__half*>(k_slab) + kvDstOff(kvh);
      kdst[tid] = __float2half(out0);
      kdst[tid + half_d] = __float2half(out1);
    }
  }
}

template <int GroupSize, bool Fp8Kv>
__global__ void gqaAttentionSplitHalfKernel(
    const __half* __restrict__ q_in,
    const void* __restrict__ k_slab,
    const void* __restrict__ v_slab,
    const __half* __restrict__ k_scale_slab,
    const __half* __restrict__ v_scale_slab,
    const void* const* __restrict__ pref_k_ptrs,
    const void* const* __restrict__ pref_v_ptrs,
    const __half* const* __restrict__ pref_ks_ptrs,
    const __half* const* __restrict__ pref_vs_ptrs,
    const int* __restrict__ slot_pref_len,
    const int* __restrict__ slot_ids,
    const int* __restrict__ kv_write_pos,
    int layer_idx,
    int num_layers,
    int M,
    int num_q_heads,
    int num_kv_heads,
    int kv_seq_cap,
    int head_dim,
    int num_splits,
    __half* __restrict__ attn_out,
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    float* __restrict__ split_o) {
  const int kvh = blockIdx.x;
  const int m = blockIdx.y;
  const int sp = blockIdx.z;
  const int d = threadIdx.x;
  if (m >= M || kvh >= num_kv_heads || sp >= num_splits) return;

  const int group_size = num_q_heads / num_kv_heads;
  const int qh_base = kvh * group_size;
  const int q_dim = num_q_heads * head_dim;
  const float scale = rsqrtf(static_cast<float>(head_dim));
  const int slot = slot_ids[m];
  const int valid_len = kv_write_pos[m] + 1;
  const int pref_len = slot_pref_len ? slot_pref_len[slot] : 0;

  const int sc_groups = (head_dim == 128) ? 4 : 1;
  const std::size_t pref_elem_off = (static_cast<std::size_t>(layer_idx) * num_kv_heads + kvh) * pref_len * head_dim;
  const std::size_t pref_sc_off = (static_cast<std::size_t>(layer_idx) * num_kv_heads + kvh) * pref_len * sc_groups;
  const std::size_t slab_sc_off = (((static_cast<std::size_t>(slot) * num_layers + layer_idx) * num_kv_heads + kvh) * kv_seq_cap) * sc_groups;
  const std::size_t slab_off = (((static_cast<std::size_t>(slot) * num_layers + layer_idx) * num_kv_heads + kvh) * kv_seq_cap) * head_dim;
  (void)pref_sc_off; (void)slab_sc_off; (void)k_scale_slab; (void)v_scale_slab; (void)pref_ks_ptrs; (void)pref_vs_ptrs;

  const int chunk = (valid_len + num_splits - 1) / num_splits;
  const int t_start = sp * chunk;
  const int t_end = min(valid_len, t_start + chunk);

  constexpr int G = (GroupSize > 0) ? GroupSize : 8;
  const int gs = (GroupSize > 0) ? GroupSize : group_size;

  if (head_dim == 128 && blockDim.x == 128 && gs <= 8) {
    const int wid = d >> 5;
    const int lane = d & 31;
    const int d_off = lane << 2; // contiguous 4 elements per lane -> coalesced loads!

    float q0[G], q1[G], q2[G], q3[G];
    float mx[G], l[G], o0[G], o1[G], o2[G], o3[G];
    #pragma unroll
    for (int g = 0; g < gs; ++g) {
      const uint2 qv = *reinterpret_cast<const uint2*>(q_in + static_cast<std::size_t>(m) * q_dim + (qh_base + g) * 128 + d_off);
      const __half2* qh2 = reinterpret_cast<const __half2*>(&qv);
      const float2 qf0 = __half22float2(qh2[0]);
      const float2 qf1 = __half22float2(qh2[1]);
      q0[g] = qf0.x; q1[g] = qf0.y; q2[g] = qf1.x; q3[g] = qf1.y;
      mx[g] = -1e30f; l[g] = 0.0f;
      o0[g] = 0.0f; o1[g] = 0.0f; o2[g] = 0.0f; o3[g] = 0.0f;
    }

    if constexpr (Fp8Kv) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
      const __half* pks_base = (pref_len > 0 && pref_ks_ptrs && pref_ks_ptrs[slot]) ? (pref_ks_ptrs[slot] + pref_sc_off) : nullptr;
      const __half* pvs_base = (pref_len > 0 && pref_vs_ptrs && pref_vs_ptrs[slot]) ? (pref_vs_ptrs[slot] + pref_sc_off) : nullptr;
      const __half* sks_base = k_scale_slab + slab_sc_off;
      const __half* svs_base = v_scale_slab + slab_sc_off;
      const std::uint8_t* pk_base = (pref_len > 0 && pref_k_ptrs && pref_k_ptrs[slot])
          ? (static_cast<const std::uint8_t*>(pref_k_ptrs[slot]) + pref_elem_off) : nullptr;
      const std::uint8_t* pv_base = (pref_len > 0 && pref_v_ptrs && pref_v_ptrs[slot])
          ? (static_cast<const std::uint8_t*>(pref_v_ptrs[slot]) + pref_elem_off) : nullptr;
      const std::uint8_t* sk_base = static_cast<const std::uint8_t*>(k_slab) + slab_off;
      const std::uint8_t* sv_base = static_cast<const std::uint8_t*>(v_slab) + slab_off;

      const int g32 = lane >> 3;
      for (int t = t_start + wid; t < t_end; t += 4) {
        const std::uint8_t* kt = (t < pref_len) ? (pk_base + static_cast<std::size_t>(t) * 128)
                                                : (sk_base + static_cast<std::size_t>(t - pref_len) * 128);
        const std::uint8_t* vt = (t < pref_len) ? (pv_base + static_cast<std::size_t>(t) * 128)
                                                : (sv_base + static_cast<std::size_t>(t - pref_len) * 128);
        const float k_sc = __half2float(__ldg((t < pref_len) ? (pks_base + t * 4 + g32) : (sks_base + (t - pref_len) * 4 + g32)));
        const float v_sc = __half2float(__ldg((t < pref_len) ? (pvs_base + t * 4 + g32) : (svs_base + (t - pref_len) * 4 + g32)));
        const std::uint32_t ku = __ldg(reinterpret_cast<const std::uint32_t*>(kt + d_off));
        const std::uint32_t vu = __ldg(reinterpret_cast<const std::uint32_t*>(vt + d_off));
        const __nv_fp8x2_e4m3* k8 = reinterpret_cast<const __nv_fp8x2_e4m3*>(&ku);
        const __nv_fp8x2_e4m3* v8 = reinterpret_cast<const __nv_fp8x2_e4m3*>(&vu);
        const float2 kf0 = __half22float2(static_cast<__half2>(k8[0]));
        const float2 kf1 = __half22float2(static_cast<__half2>(k8[1]));
        const float2 vf0 = __half22float2(static_cast<__half2>(v8[0]));
        const float2 vf1 = __half22float2(static_cast<__half2>(v8[1]));

        #pragma unroll
        for (int g = 0; g < gs; ++g) {
          float dot = (q0[g] * kf0.x + q1[g] * kf0.y + q2[g] * kf1.x + q3[g] * kf1.y) * k_sc;
          for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
          const float score = dot * scale;
          const float m_new = fmaxf(mx[g], score);
          const float alpha = __expf(mx[g] - m_new);
          const float beta = __expf(score - m_new);
          const float bv = beta * v_sc;
          l[g] = l[g] * alpha + beta;
          mx[g] = m_new;
          o0[g] = o0[g] * alpha + bv * vf0.x;
          o1[g] = o1[g] * alpha + bv * vf0.y;
          o2[g] = o2[g] * alpha + bv * vf1.x;
          o3[g] = o3[g] * alpha + bv * vf1.y;
        }
      }
#endif
    } else {
      const __half* pk_base = (pref_len > 0 && pref_k_ptrs && pref_k_ptrs[slot])
          ? (static_cast<const __half*>(pref_k_ptrs[slot]) + pref_elem_off) : nullptr;
      const __half* pv_base = (pref_len > 0 && pref_v_ptrs && pref_v_ptrs[slot])
          ? (static_cast<const __half*>(pref_v_ptrs[slot]) + pref_elem_off) : nullptr;
      const __half* sk_base = static_cast<const __half*>(k_slab) + slab_off;
      const __half* sv_base = static_cast<const __half*>(v_slab) + slab_off;

      for (int t = t_start + wid; t < t_end; t += 4) {
        const __half* kt = (t < pref_len) ? (pk_base + static_cast<std::size_t>(t) * 128)
                                          : (sk_base + static_cast<std::size_t>(t - pref_len) * 128);
        const __half* vt = (t < pref_len) ? (pv_base + static_cast<std::size_t>(t) * 128)
                                          : (sv_base + static_cast<std::size_t>(t - pref_len) * 128);
        const uint2 ku = __ldg(reinterpret_cast<const uint2*>(kt + d_off));
        const uint2 vu = __ldg(reinterpret_cast<const uint2*>(vt + d_off));
        const __half2* kh2 = reinterpret_cast<const __half2*>(&ku);
        const __half2* vh2 = reinterpret_cast<const __half2*>(&vu);
        const float2 kf0 = __half22float2(kh2[0]), kf1 = __half22float2(kh2[1]);
        const float2 vf0 = __half22float2(vh2[0]), vf1 = __half22float2(vh2[1]);

        #pragma unroll
        for (int g = 0; g < gs; ++g) {
          float dot = q0[g] * kf0.x + q1[g] * kf0.y + q2[g] * kf1.x + q3[g] * kf1.y;
          for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
          const float score = dot * scale;
          const float m_new = fmaxf(mx[g], score);
          const float alpha = __expf(mx[g] - m_new);
          const float beta = __expf(score - m_new);
          l[g] = l[g] * alpha + beta;
          mx[g] = m_new;
          o0[g] = o0[g] * alpha + beta * vf0.x;
          o1[g] = o1[g] * alpha + beta * vf0.y;
          o2[g] = o2[g] * alpha + beta * vf1.x;
          o3[g] = o3[g] * alpha + beta * vf1.y;
        }
      }
    }

    __shared__ float sm[4][G], sl[4][G], so[4][G][128];
    #pragma unroll
    for (int g = 0; g < gs; ++g) {
      if (lane == 0) { sm[wid][g] = mx[g]; sl[wid][g] = l[g]; }
      so[wid][g][d_off + 0] = o0[g];
      so[wid][g][d_off + 1] = o1[g];
      so[wid][g][d_off + 2] = o2[g];
      so[wid][g][d_off + 3] = o3[g];
    }
    __syncthreads();

    for (int g = wid; g < gs; g += 4) {
      const float gm = fmaxf(fmaxf(sm[0][g], sm[1][g]), fmaxf(sm[2][g], sm[3][g]));
      const float ws0 = (sl[0][g] > 0.0f) ? __expf(sm[0][g] - gm) : 0.0f;
      const float ws1 = (sl[1][g] > 0.0f) ? __expf(sm[1][g] - gm) : 0.0f;
      const float ws2 = (sl[2][g] > 0.0f) ? __expf(sm[2][g] - gm) : 0.0f;
      const float ws3 = (sl[3][g] > 0.0f) ? __expf(sm[3][g] - gm) : 0.0f;
      const float gl = sl[0][g] * ws0 + sl[1][g] * ws1 + sl[2][g] * ws2 + sl[3][g] * ws3;
      const int qh = qh_base + g;
      const float v0 = so[0][g][d_off + 0] * ws0 + so[1][g][d_off + 0] * ws1 + so[2][g][d_off + 0] * ws2 + so[3][g][d_off + 0] * ws3;
      const float v1 = so[0][g][d_off + 1] * ws0 + so[1][g][d_off + 1] * ws1 + so[2][g][d_off + 1] * ws2 + so[3][g][d_off + 1] * ws3;
      const float v2 = so[0][g][d_off + 2] * ws0 + so[1][g][d_off + 2] * ws1 + so[2][g][d_off + 2] * ws2 + so[3][g][d_off + 2] * ws3;
      const float v3 = so[0][g][d_off + 3] * ws0 + so[1][g][d_off + 3] * ws1 + so[2][g][d_off + 3] * ws2 + so[3][g][d_off + 3] * ws3;
      if (num_splits == 1) {
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        __half2* dst2 = reinterpret_cast<__half2*>(attn_out + static_cast<std::size_t>(m) * q_dim + qh * 128 + d_off);
        dst2[0] = __floats2half2_rn(v0 * inv_l, v1 * inv_l);
        dst2[1] = __floats2half2_rn(v2 * inv_l, v3 * inv_l);
      } else {
        const std::size_t sp_idx = (static_cast<std::size_t>(m) * num_q_heads + qh) * num_splits + sp;
        if (lane == 0) {
          split_m[sp_idx] = gm;
          split_l[sp_idx] = gl;
        }
        float* od = split_o + sp_idx * 128 + d_off;
        od[0] = v0; od[1] = v1; od[2] = v2; od[3] = v3;
      }
    }
    return;
  }

  // Generic fallback
  if (d >= head_dim) return;
  __shared__ float warp_dots[4], shared_alpha, shared_beta;
  const int wid = d >> 5, lane = d & 31;
  for (int g = 0; g < group_size; ++g) {
    const int qh = qh_base + g;
    const float q_val = __half2float(q_in[static_cast<std::size_t>(m) * q_dim + qh * head_dim + d]);
    float mx = -1e30f, l = 0.0f, o_acc = 0.0f;
    for (int t = t_start; t < t_end; ++t) {
      if (d < 4) warp_dots[d] = 0.0f;
      __syncthreads();
      float kval = 0.0f;
      if constexpr (Fp8Kv) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        const std::uint8_t* pkt = (t < pref_len)
            ? (static_cast<const std::uint8_t*>(pref_k_ptrs[slot]) + pref_elem_off + static_cast<std::size_t>(t) * head_dim)
            : (static_cast<const std::uint8_t*>(k_slab) + slab_off + static_cast<std::size_t>(t - pref_len) * head_dim);
        const float k_sc = __half2float((t < pref_len) ? pref_ks_ptrs[slot][pref_sc_off + t] : k_scale_slab[slab_sc_off + t - pref_len]);
        kval = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&pkt[d])) * k_sc;
#endif
      } else {
        const __half* kt = (t < pref_len)
            ? (static_cast<const __half*>(pref_k_ptrs[slot]) + pref_elem_off + static_cast<std::size_t>(t) * head_dim)
            : (static_cast<const __half*>(k_slab) + slab_off + static_cast<std::size_t>(t - pref_len) * head_dim);
        kval = __half2float(kt[d]);
      }
      float dot = q_val * kval;
      for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
      if (lane == 0) warp_dots[wid] = dot;
      __syncthreads();
      if (d == 0) {
        float sum_dot = 0.0f;
        for (int w = 0; w < ((blockDim.x + 31) >> 5); ++w) sum_dot += warp_dots[w];
        const float score = sum_dot * scale;
        const float m_new = fmaxf(mx, score);
        const float alpha = __expf(mx - m_new);
        const float beta = __expf(score - m_new);
        l = l * alpha + beta;
        mx = m_new;
        shared_alpha = alpha;
        shared_beta = beta;
      }
      __syncthreads();
      float vval = 0.0f;
      if constexpr (Fp8Kv) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        const std::uint8_t* pvt = (t < pref_len)
            ? (static_cast<const std::uint8_t*>(pref_v_ptrs[slot]) + pref_elem_off + static_cast<std::size_t>(t) * head_dim)
            : (static_cast<const std::uint8_t*>(v_slab) + slab_off + static_cast<std::size_t>(t - pref_len) * head_dim);
        const float v_sc = __half2float((t < pref_len) ? pref_vs_ptrs[slot][pref_sc_off + t] : v_scale_slab[slab_sc_off + t - pref_len]);
        vval = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&pvt[d])) * v_sc;
#endif
      } else {
        const __half* vt = (t < pref_len)
            ? (static_cast<const __half*>(pref_v_ptrs[slot]) + pref_elem_off + static_cast<std::size_t>(t) * head_dim)
            : (static_cast<const __half*>(v_slab) + slab_off + static_cast<std::size_t>(t - pref_len) * head_dim);
        vval = __half2float(vt[d]);
      }
      o_acc = o_acc * shared_alpha + shared_beta * vval;
    }
    if (num_splits == 1) {
      if (d == 0) shared_alpha = (l > 0.0f) ? (1.0f / l) : 0.0f;
      __syncthreads();
      attn_out[static_cast<std::size_t>(m) * q_dim + qh * head_dim + d] = __float2half(o_acc * shared_alpha);
    } else {
      const std::size_t sp_idx = (static_cast<std::size_t>(m) * num_q_heads + qh) * num_splits + sp;
      if (d == 0) {
        split_m[sp_idx] = mx;
        split_l[sp_idx] = l;
      }
      split_o[sp_idx * head_dim + d] = o_acc;
    }
  }
}

__global__ void gqaSplitReduceHalfKernel(
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    const float* __restrict__ split_o,
    int M,
    int num_q_heads,
    int head_dim,
    int num_splits,
    __half* __restrict__ attn_out) {
  const int qh = blockIdx.x;
  const int m = blockIdx.y;
  const int d = threadIdx.x;
  if (m >= M || qh >= num_q_heads || d >= head_dim) return;

  const std::size_t base = (static_cast<std::size_t>(m) * num_q_heads + qh) * num_splits;
  float gm = -1e30f;
  for (int s = 0; s < num_splits; ++s) {
    if (split_l[base + s] > 0.0f) gm = fmaxf(gm, split_m[base + s]);
  }
  float gl = 0.0f;
  float acc = 0.0f;
  for (int s = 0; s < num_splits; ++s) {
    const float ls = split_l[base + s];
    if (ls > 0.0f) {
      const float ws = __expf(split_m[base + s] - gm);
      gl += ls * ws;
      acc += split_o[(base + s) * head_dim + d] * ws;
    }
  }
  const float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
  attn_out[(static_cast<std::size_t>(m) * num_q_heads + qh) * head_dim + d] = __float2half(acc * inv);
}

// --- MoE On-GPU Routing (FP16), Parallel Counting Sort & Repacked Grouped GEMM ---

// Grid: dim3((E + 3) / 4, M), Block: 128 (4 warps, 1 warp per expert)
__global__ void moeRouterGemvHalfKernel(
    const __half* __restrict__ hidden,
    const __half* __restrict__ router_w,
    const __half* __restrict__ router_bias,
    int M,
    int H,
    int E,
    float* __restrict__ out_probs,
    float* __restrict__ out_scores) {
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int e = (blockIdx.x << 2) + wid;
  const int m = blockIdx.y;
  if (m >= M || e >= E) return;

  const __half* x = hidden + static_cast<std::size_t>(m) * H;
  const __half* rw = router_w + static_cast<std::size_t>(e) * H;
  float d = 0.0f;
  if ((((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(rw)) & 15u) == 0u) && ((H & 7) == 0)) {
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const uint4* rw4 = reinterpret_cast<const uint4*>(rw);
    const int H8 = H >> 3;
    for (int i = lane; i < H8; i += 32) {
      const uint4 xv = x4[i];
      const uint4 wv = __ldg(rw4 + i);
      const __half2* xh2 = reinterpret_cast<const __half2*>(&xv);
      const __half2* wh2 = reinterpret_cast<const __half2*>(&wv);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 xf = __half22float2(xh2[j]);
        const float2 wf = __half22float2(wh2[j]);
        d += xf.x * wf.x + xf.y * wf.y;
      }
    }
  } else {
    const __half2* x2 = reinterpret_cast<const __half2*>(x);
    const __half2* rw2 = reinterpret_cast<const __half2*>(rw);
    const int H2 = H >> 1;
    for (int i = lane; i < H2; i += 32) {
      const float2 rf = __half22float2(__ldg(rw2 + i));
      const float2 xf = __half22float2(x2[i]);
      d += rf.x * xf.x + rf.y * xf.y;
    }
  }
  for (int off = 16; off > 0; off >>= 1) d += __shfl_down_sync(0xFFFFFFFFu, d, off);
  if (lane == 0) {
    const float p = 1.0f / (1.0f + __expf(-d));
    const std::size_t idx = static_cast<std::size_t>(m) * E + e;
    out_probs[idx] = p;
    out_scores[idx] = p + (router_bias ? __half2float(router_bias[e]) : 0.0f);
  }
}

// Tensor Core Router GEMM (BM=16, BN=64, 4 warps = 128 threads) for M >= 4
__global__ void moeRouterGemmMmaKernel(
    const __half* __restrict__ hidden,
    const __half* __restrict__ router_w,
    const __half* __restrict__ router_bias,
    int M,
    int H,
    int E,
    float* __restrict__ out_probs,
    float* __restrict__ out_scores) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int n0 = blockIdx.x * 64;
  const int m0 = blockIdx.y * 16;
  if (m0 >= M || n0 >= E) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int t = lane & 3;
  const int nb = H >> 6;

  __shared__ __half sA[2][16][72];
  __shared__ __half sB[2][64][72];

  auto loadStage = [&](int st, int blk) {
    const int k0 = blk << 6;
    for (int i = tid; i < 128; i += 128) {
      const int r = i >> 3;
      const int c = (i & 7) << 3;
      uint4* dst = reinterpret_cast<uint4*>(&sA[st][r][c]);
      if (m0 + r < M) {
        const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(dst));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :: "r"(addr), "l"(&hidden[static_cast<std::size_t>(m0 + r) * H + k0 + c]));
      } else {
        *dst = make_uint4(0, 0, 0, 0);
      }
    }
    for (int i = tid; i < 512; i += 128) {
      const int r = i >> 3;
      const int c = (i & 7) << 3;
      uint4* dst = reinterpret_cast<uint4*>(&sB[st][r][c]);
      if (n0 + r < E) {
        const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(dst));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :: "r"(addr), "l"(&router_w[static_cast<std::size_t>(n0 + r) * H + k0 + c]));
      } else {
        *dst = make_uint4(0, 0, 0, 0);
      }
    }
    asm volatile("cp.async.commit_group;\n");
  };

  float d0[4] = {}, d1[4] = {};
  loadStage(0, 0);
  for (int blk = 0; blk < nb; ++blk) {
    if (blk + 1 < nb) {
      loadStage((blk + 1) & 1, blk + 1);
      asm volatile("cp.async.wait_group 1;\n");
    } else {
      asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();

    const int st = blk & 1;
    const int r_a = wid * 16 + groupID;
    const int r_b = r_a + 8;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int kb = ks << 4;
      const std::uint32_t a0 = *reinterpret_cast<const std::uint32_t*>(&sA[st][groupID][kb + t * 2]);
      const std::uint32_t a1 = *reinterpret_cast<const std::uint32_t*>(&sA[st][groupID + 8][kb + t * 2]);
      const std::uint32_t a2 = *reinterpret_cast<const std::uint32_t*>(&sA[st][groupID][kb + 8 + t * 2]);
      const std::uint32_t a3 = *reinterpret_cast<const std::uint32_t*>(&sA[st][groupID + 8][kb + 8 + t * 2]);
      const std::uint32_t b0a = *reinterpret_cast<const std::uint32_t*>(&sB[st][r_a][kb + t * 2]);
      const std::uint32_t b0b = *reinterpret_cast<const std::uint32_t*>(&sB[st][r_a][kb + 8 + t * 2]);
      const std::uint32_t b1a = *reinterpret_cast<const std::uint32_t*>(&sB[st][r_b][kb + t * 2]);
      const std::uint32_t b1b = *reinterpret_cast<const std::uint32_t*>(&sB[st][r_b][kb + 8 + t * 2]);
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                   : "+f"(d0[0]),"+f"(d0[1]),"+f"(d0[2]),"+f"(d0[3])
                   : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0a),"r"(b0b));
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                   : "+f"(d1[0]),"+f"(d1[1]),"+f"(d1[2]),"+f"(d1[3])
                   : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b1a),"r"(b1b));
    }
    __syncthreads();
  }

  const int r0 = m0 + groupID;
  const int r1 = r0 + 8;
  const int c0 = n0 + wid * 16 + t * 2;
  auto storeOut = [&](int r, int c, float val) {
    if (r < M && c < E) {
      const float p = 1.0f / (1.0f + __expf(-val));
      const std::size_t idx = static_cast<std::size_t>(r) * E + c;
      out_probs[idx] = p;
      out_scores[idx] = p + (router_bias ? __half2float(router_bias[c]) : 0.0f);
    }
  };
  storeOut(r0, c0, d0[0]);
  storeOut(r0, c0 + 1, d0[1]);
  storeOut(r1, c0, d0[2]);
  storeOut(r1, c0 + 1, d0[3]);
  storeOut(r0, c0 + 8, d1[0]);
  storeOut(r0, c0 + 9, d1[1]);
  storeOut(r1, c0 + 8, d1[2]);
  storeOut(r1, c0 + 9, d1[3]);
#else
  (void)hidden; (void)router_w; (void)router_bias; (void)M; (void)H; (void)E; (void)out_probs; (void)out_scores;
#endif
}

// Requires blockDim.x == 32 (single warp per block).
template <typename OnSelectFn>
__device__ __forceinline__ void warpSelectTopKNormalized(
    const float* __restrict__ probs,
    const float* __restrict__ scores,
    int E,
    int top_k,
    float route_scale,
    float topk_threshold,
    int min_topk,
    OnSelectFn&& on_select) {
  const int lane = threadIdx.x & 31;
  int chosen_e[16];
  float chosen_p[16];
  float sum_all_p = 0.0f;

  if (E <= 128) {
    float rp[4], rs[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int e = lane + (j << 5);
      rp[j] = (e < E) ? probs[e] : 0.0f;
      rs[j] = (e < E) ? scores[e] : -1e30f;
    }
    for (int k = 0; k < top_k; ++k) {
      float local_best = -1e30f, local_p = 0.0f;
      int local_idx = E;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int e = lane + (j << 5);
        if (e < E && (rs[j] > local_best || (rs[j] == local_best && e < local_idx))) {
          local_best = rs[j];
          local_p = rp[j];
          local_idx = e;
        }
      }
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, local_best, off);
        const float op = __shfl_xor_sync(0xFFFFFFFFu, local_p, off);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, local_idx, off);
        if (ov > local_best || (ov == local_best && oi < local_idx)) {
          local_best = ov;
          local_p = op;
          local_idx = oi;
        }
      }
      if ((local_idx & 31) == lane && local_idx < E) {
        rs[local_idx >> 5] = -1e30f;
      }
      if (lane == 0) {
        chosen_e[k] = local_idx;
        chosen_p[k] = local_p;
        sum_all_p += local_p;
      }
    }
  } else {
    __shared__ float s_probs[512];
    __shared__ float s_scores[512];
    for (int e = lane; e < E; e += 32) {
      s_probs[e] = probs[e];
      s_scores[e] = scores[e];
    }
    __syncwarp();
    for (int k = 0; k < top_k; ++k) {
      float local_best = -1e30f;
      int local_idx = E;
      for (int e = lane; e < E; e += 32) {
        const float sc = s_scores[e];
        if (sc > local_best || (sc == local_best && e < local_idx)) {
          local_best = sc;
          local_idx = e;
        }
      }
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, local_best, off);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, local_idx, off);
        if (ov > local_best || (ov == local_best && oi < local_idx)) {
          local_best = ov;
          local_idx = oi;
        }
      }
      if (lane == 0) {
        s_scores[local_idx] = -1e30f;
        chosen_e[k] = local_idx;
        chosen_p[k] = s_probs[local_idx];
        sum_all_p += chosen_p[k];
      }
      __syncwarp();
    }
  }

  if (lane == 0) {
    int kept = top_k;
    float kept_sum = sum_all_p;
    if (topk_threshold < 1.0f && sum_all_p > 0.0f) {
      const int min_k = max(1, min(top_k, min_topk));
      const float cutoff = topk_threshold * sum_all_p;
      float cum = 0.0f;
      kept_sum = 0.0f;
      kept = 0;
      for (int k = 0; k < top_k; ++k) {
        cum += chosen_p[k];
        kept_sum += chosen_p[k];
        kept = k + 1;
        if (kept >= min_k && cum >= cutoff) break;
      }
    }
    const float norm = kept_sum > 0.0f ? (route_scale / kept_sum) : (route_scale / static_cast<float>(max(1, kept)));
    on_select(chosen_e, chosen_p, kept, norm);
  }
}

// Single-warp M==1 fused TopK + direct schedule (skips counting sort completely!).
__global__ void moeTopKAndScheduleSingleKernel(
    const float* __restrict__ probs,
    const float* __restrict__ scores,
    int E,
    int top_k,
    float route_scale,
    float topk_threshold,
    int min_topk,
    int* __restrict__ tile_exp,
    int* __restrict__ tile_m0,
    int* __restrict__ tile_cnt,
    int* __restrict__ out_num_tiles,
    int* __restrict__ sorted_tok,
    float* __restrict__ sorted_w,
    int* __restrict__ work_ctr) {
  warpSelectTopKNormalized(
      probs, scores, E, top_k, route_scale, topk_threshold, min_topk,
      [&](const int* chosen_e, const float* chosen_p, int kept, float norm) {
        for (int k = 0; k < kept; ++k) {
          tile_exp[k] = chosen_e[k];
          tile_m0[k] = k;
          tile_cnt[k] = 1;
          sorted_tok[k] = 0;
          sorted_w[k] = chosen_p[k] * norm;
        }
        *out_num_tiles = kept;
        work_ctr[0] = 0;
        work_ctr[1] = 0;
      });
}

// Grid: M, Block: 32 (single warp per token).
__global__ void moeTopKFromScoresKernel(
    const float* __restrict__ probs,
    const float* __restrict__ scores,
    int M,
    int E,
    int top_k,
    float route_scale,
    float topk_threshold,
    int min_topk,
    int* __restrict__ out_experts,
    float* __restrict__ out_weights) {
  const int m = blockIdx.x;
  if (m >= M) return;
  warpSelectTopKNormalized(
      probs + static_cast<std::size_t>(m) * E,
      scores + static_cast<std::size_t>(m) * E,
      E, top_k, route_scale, topk_threshold, min_topk,
      [&](const int* chosen_e, const float* chosen_p, int kept, float norm) {
        for (int k = 0; k < top_k; ++k) {
          if (k < kept) {
            out_experts[m * top_k + k] = chosen_e[k];
            out_weights[m * top_k + k] = chosen_p[k] * norm;
          } else {
            out_experts[m * top_k + k] = -1;
            out_weights[m * top_k + k] = 0.0f;
          }
        }
      });
}

__global__ void moeCountAndScheduleKernel(
    const int* __restrict__ top_exp,
    const float* __restrict__ top_w,
    int num_assign,
    int E,
    int top_k,
    int* __restrict__ tile_exp,
    int* __restrict__ tile_m0,
    int* __restrict__ tile_cnt,
    int* __restrict__ out_num_tiles,
    int* __restrict__ sorted_tok,
    float* __restrict__ sorted_w,
    int* __restrict__ work_ctr) {
  const int tid = threadIdx.x;
  if (tid == 0) {
    work_ctr[0] = 0;
    work_ctr[1] = 0;
  }
  __shared__ int s_cnt[512];
  __shared__ int s_wr[512];
  __shared__ int s_wsum[16];
  __shared__ int s_wtile[16];

  for (int e = tid; e < E; e += 256) s_cnt[e] = 0;
  __syncthreads();

  for (int a = tid; a < num_assign; a += 256) {
    const int e = top_exp[a];
    if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();

  // Parallel scan across E (up to 512) using 256 threads (2 experts/thread or 1 when E<=256)
  // For E <= 256 (Hy-MT3 30B has E=128): 1 thread per expert!
  if (E <= 256) {
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int c = (tid < E) ? s_cnt[tid] : 0;
    const int nt_e = (c + 15) >> 4;
    int vc = c, vt = nt_e;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int oc = __shfl_up_sync(0xFFFFFFFFu, vc, off);
      const int ot = __shfl_up_sync(0xFFFFFFFFu, vt, off);
      if (lane >= off) { vc += oc; vt += ot; }
    }
    if (lane == 31) { s_wsum[wid] = vc; s_wtile[wid] = vt; }
    __syncthreads();
    if (wid == 0 && lane < 8) {
      int ws = s_wsum[lane], wt = s_wtile[lane];
      for (int off = 1; off < 8; off <<= 1) {
        const int os = __shfl_up_sync(0xFFu, ws, off);
        const int ot = __shfl_up_sync(0xFFu, wt, off);
        if (lane >= off) { ws += os; wt += ot; }
      }
      s_wsum[lane] = ws;
      s_wtile[lane] = wt;
    }
    __syncthreads();
    if (tid < E) {
      const int base_s = (wid > 0 ? s_wsum[wid - 1] : 0) + (vc - c);
      const int base_t = (wid > 0 ? s_wtile[wid - 1] : 0) + (vt - nt_e);
      s_wr[tid] = base_s;
      for (int k = 0; k < nt_e; ++k) {
        const int m0_loc = k * 16;
        tile_exp[base_t + k] = tid;
        tile_m0[base_t + k] = base_s + m0_loc;
        tile_cnt[base_t + k] = min(16, c - m0_loc);
      }
      if (tid == E - 1) *out_num_tiles = base_t + nt_e;
    }
  } else {
    if (tid == 0) {
      int sum = 0, nt = 0;
      for (int e = 0; e < E; ++e) {
        s_wr[e] = sum;
        const int c = s_cnt[e];
        for (int m0 = 0; m0 < c; m0 += 16) {
          tile_exp[nt] = e; tile_m0[nt] = sum + m0; tile_cnt[nt] = min(16, c - m0);
          ++nt;
        }
        sum += c;
      }
      *out_num_tiles = nt;
    }
  }
  __syncthreads();

  if (num_assign <= 1024) {
    if (tid == 0) {
      for (int a = 0; a < num_assign; ++a) {
        const int e = top_exp[a];
        if (e >= 0 && e < E) {
          const int pos = s_wr[e]++;
          sorted_tok[pos] = a / top_k;
          sorted_w[pos] = top_w[a];
        }
      }
    }
  } else {
    for (int a = tid; a < num_assign; a += 256) {
      const int e = top_exp[a];
      if (e >= 0 && e < E) {
        const int pos = atomicAdd(&s_wr[e], 1);
        sorted_tok[pos] = a / top_k;
        sorted_w[pos] = top_w[a];
      }
    }
  }
}

// Dedicated M==1 Single-Token K-Split Repacked MoE Gate+Up+SwiGLU (tiny 4.6 KB SMEM, 12x occupancy):
// Grid: dim3((moe_i + 15) / 16, top_k), Block: 128 threads (4 warps cooperating along K)
template <int Bits, bool FusedGu>
__global__ void moeGateUpSwigluSingleKernel(
    const __half* __restrict__ hidden,
    const std::uint8_t* __restrict__ layer_base,
    std::size_t expert_stride,
    std::size_t gate_q_bytes,
    std::size_t gate_bytes,
    std::size_t up_q_bytes,
    const int* __restrict__ tile_exp,
    const int* __restrict__ num_tiles,
    int H,
    int moe_i,
    __half* __restrict__ moe_act_h) {
  const int ng = blockIdx.x;
  const int k = blockIdx.y;
  if (ng * 16 >= moe_i || k >= *num_tiles) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int t_lane = lane & 3;
  const int nb = H >> 6;
  const int inter_ng = moe_i >> 4;
  const int up_ng = FusedGu ? (inter_ng + ng) : ng;

  const int e = tile_exp[k];
  const std::uint8_t* e_base = layer_base + static_cast<std::size_t>(e) * expert_stride;
  const std::uint8_t* g_q = e_base;
  const __half* g_s = reinterpret_cast<const __half*>(e_base + gate_q_bytes);
  const std::uint8_t* u_q = FusedGu ? e_base : (e_base + gate_bytes);
  const __half* u_s = reinterpret_cast<const __half*>(FusedGu ? (e_base + gate_q_bytes) : (e_base + gate_bytes + up_q_bytes));

  __shared__ __half2 sx[2048];
  const uint4* x4 = reinterpret_cast<const uint4*>(hidden);
  uint4* sx4 = reinterpret_cast<uint4*>(sx);
  for (int i = tid; i < (H >> 3); i += 128) sx4[i] = x4[i];
  __syncthreads();

  const std::uint32_t sub_u = (Bits == 4) ? 0x64086408u : 0x64026402u;
  const __half2 sub_bias = *reinterpret_cast<const __half2*>(&sub_u);

  float acc_g0 = 0.0f, acc_g1 = 0.0f, acc_u0 = 0.0f, acc_u1 = 0.0f;
  auto stepBlk = [&](int blk) {
    const float gs0 = __half2float(__ldg(&g_s[(static_cast<std::size_t>(ng) * nb + blk) * 16 + groupID]));
    const float gs1 = __half2float(__ldg(&g_s[(static_cast<std::size_t>(ng) * nb + blk) * 16 + groupID + 8]));
    const float us0 = __half2float(__ldg(&u_s[(static_cast<std::size_t>(up_ng) * nb + blk) * 16 + groupID]));
    const float us1 = __half2float(__ldg(&u_s[(static_cast<std::size_t>(up_ng) * nb + blk) * 16 + groupID + 8]));

    const __half2* xm = sx + blk * 32 + t_lane;
    const __half2 xv[8] = {xm[0], xm[4], xm[8], xm[12], xm[16], xm[20], xm[24], xm[28]};

    if constexpr (Bits == 4) {
      const uint4 gpk = __ldg(reinterpret_cast<const uint4*>(g_q) + (static_cast<std::size_t>(ng) * nb + blk) * 32 + lane);
      const uint4 upk = __ldg(reinterpret_cast<const uint4*>(u_q) + (static_cast<std::size_t>(up_ng) * nb + blk) * 32 + lane);

      __half2 p0 = __hmul2(unpackQ4Half2(gpk.x, 0, sub_bias), xv[0]);
      p0 = __hfma2(unpackQ4Half2(gpk.x, 4, sub_bias), xv[1], p0);
      p0 = __hfma2(unpackQ4Half2(gpk.x, 8, sub_bias), xv[2], p0);
      p0 = __hfma2(unpackQ4Half2(gpk.x, 12, sub_bias), xv[3], p0);
      p0 = __hfma2(unpackQ4Half2(gpk.y, 0, sub_bias), xv[4], p0);
      p0 = __hfma2(unpackQ4Half2(gpk.y, 4, sub_bias), xv[5], p0);
      p0 = __hfma2(unpackQ4Half2(gpk.y, 8, sub_bias), xv[6], p0);
      p0 = __hfma2(unpackQ4Half2(gpk.y, 12, sub_bias), xv[7], p0);
      acc_g0 += (__half2float(p0.x) + __half2float(p0.y)) * gs0;

      __half2 p1 = __hmul2(unpackQ4Half2(gpk.z, 0, sub_bias), xv[0]);
      p1 = __hfma2(unpackQ4Half2(gpk.z, 4, sub_bias), xv[1], p1);
      p1 = __hfma2(unpackQ4Half2(gpk.z, 8, sub_bias), xv[2], p1);
      p1 = __hfma2(unpackQ4Half2(gpk.z, 12, sub_bias), xv[3], p1);
      p1 = __hfma2(unpackQ4Half2(gpk.w, 0, sub_bias), xv[4], p1);
      p1 = __hfma2(unpackQ4Half2(gpk.w, 4, sub_bias), xv[5], p1);
      p1 = __hfma2(unpackQ4Half2(gpk.w, 8, sub_bias), xv[6], p1);
      p1 = __hfma2(unpackQ4Half2(gpk.w, 12, sub_bias), xv[7], p1);
      acc_g1 += (__half2float(p1.x) + __half2float(p1.y)) * gs1;

      __half2 q0 = __hmul2(unpackQ4Half2(upk.x, 0, sub_bias), xv[0]);
      q0 = __hfma2(unpackQ4Half2(upk.x, 4, sub_bias), xv[1], q0);
      q0 = __hfma2(unpackQ4Half2(upk.x, 8, sub_bias), xv[2], q0);
      q0 = __hfma2(unpackQ4Half2(upk.x, 12, sub_bias), xv[3], q0);
      q0 = __hfma2(unpackQ4Half2(upk.y, 0, sub_bias), xv[4], q0);
      q0 = __hfma2(unpackQ4Half2(upk.y, 4, sub_bias), xv[5], q0);
      q0 = __hfma2(unpackQ4Half2(upk.y, 8, sub_bias), xv[6], q0);
      q0 = __hfma2(unpackQ4Half2(upk.y, 12, sub_bias), xv[7], q0);
      acc_u0 += (__half2float(q0.x) + __half2float(q0.y)) * us0;

      __half2 q1 = __hmul2(unpackQ4Half2(upk.z, 0, sub_bias), xv[0]);
      q1 = __hfma2(unpackQ4Half2(upk.z, 4, sub_bias), xv[1], q1);
      q1 = __hfma2(unpackQ4Half2(upk.z, 8, sub_bias), xv[2], q1);
      q1 = __hfma2(unpackQ4Half2(upk.z, 12, sub_bias), xv[3], q1);
      q1 = __hfma2(unpackQ4Half2(upk.w, 0, sub_bias), xv[4], q1);
      q1 = __hfma2(unpackQ4Half2(upk.w, 4, sub_bias), xv[5], q1);
      q1 = __hfma2(unpackQ4Half2(upk.w, 8, sub_bias), xv[6], q1);
      q1 = __hfma2(unpackQ4Half2(upk.w, 12, sub_bias), xv[7], q1);
      acc_u1 += (__half2float(q1.x) + __half2float(q1.y)) * us1;
    } else {
      const uint2 gpk = __ldg(reinterpret_cast<const uint2*>(g_q) + (static_cast<std::size_t>(ng) * nb + blk) * 32 + lane);
      const uint2 upk = __ldg(reinterpret_cast<const uint2*>(u_q) + (static_cast<std::size_t>(up_ng) * nb + blk) * 32 + lane);

      __half2 p0 = __hmul2(unpackQ2Half2(gpk.x, 0, sub_bias), xv[0]);
      #pragma unroll
      for (int p = 1; p < 8; ++p) p0 = __hfma2(unpackQ2Half2(gpk.x, p * 2, sub_bias), xv[p], p0);
      acc_g0 += (__half2float(p0.x) + __half2float(p0.y)) * gs0;

      __half2 p1 = __hmul2(unpackQ2Half2(gpk.y, 0, sub_bias), xv[0]);
      #pragma unroll
      for (int p = 1; p < 8; ++p) p1 = __hfma2(unpackQ2Half2(gpk.y, p * 2, sub_bias), xv[p], p1);
      acc_g1 += (__half2float(p1.x) + __half2float(p1.y)) * gs1;

      __half2 q0 = __hmul2(unpackQ2Half2(upk.x, 0, sub_bias), xv[0]);
      #pragma unroll
      for (int p = 1; p < 8; ++p) q0 = __hfma2(unpackQ2Half2(upk.x, p * 2, sub_bias), xv[p], q0);
      acc_u0 += (__half2float(q0.x) + __half2float(q0.y)) * us0;

      __half2 q1 = __hmul2(unpackQ2Half2(upk.y, 0, sub_bias), xv[0]);
      #pragma unroll
      for (int p = 1; p < 8; ++p) q1 = __hfma2(unpackQ2Half2(upk.y, p * 2, sub_bias), xv[p], q1);
      acc_u1 += (__half2float(q1.x) + __half2float(q1.y)) * us1;
    }
  };
  int blk = wid;
  for (; blk + 4 < nb; blk += 8) {
    stepBlk(blk);
    stepBlk(blk + 4);
  }
  for (; blk < nb; blk += 4) stepBlk(blk);

  acc_g0 += __shfl_xor_sync(0xFFFFFFFFu, acc_g0, 1); acc_g0 += __shfl_xor_sync(0xFFFFFFFFu, acc_g0, 2);
  acc_g1 += __shfl_xor_sync(0xFFFFFFFFu, acc_g1, 1); acc_g1 += __shfl_xor_sync(0xFFFFFFFFu, acc_g1, 2);
  acc_u0 += __shfl_xor_sync(0xFFFFFFFFu, acc_u0, 1); acc_u0 += __shfl_xor_sync(0xFFFFFFFFu, acc_u0, 2);
  acc_u1 += __shfl_xor_sync(0xFFFFFFFFu, acc_u1, 1); acc_u1 += __shfl_xor_sync(0xFFFFFFFFu, acc_u1, 2);

  __shared__ float sm_g[4][16], sm_u[4][16];
  if (t_lane == 0) {
    sm_g[wid][groupID] = acc_g0;
    sm_g[wid][groupID + 8] = acc_g1;
    sm_u[wid][groupID] = acc_u0;
    sm_u[wid][groupID + 8] = acc_u1;
  }
  __syncthreads();
  if (tid < 16) {
    const int out_r = ng * 16 + tid;
    if (out_r < moe_i) {
      const float gsum = sm_g[0][tid] + sm_g[1][tid] + sm_g[2][tid] + sm_g[3][tid];
      const float usum = sm_u[0][tid] + sm_u[1][tid] + sm_u[2][tid] + sm_u[3][tid];
      moe_act_h[static_cast<std::size_t>(k) * moe_i + out_r] = __float2half(fastSilu(gsum) * usum);
    }
  }
}

// Repacked Grouped MoE Gate+Up+SwiGLU with dynamic atomic work-stealing queue:
// Grid: 1D (total_workers blocks), Block: 128 threads (4 warps)
template <int Bits, bool FusedGu>
__global__ void moeGroupedGateUpSwigluRepackedKernel(
    const __half* __restrict__ hidden,
    const std::uint8_t* __restrict__ layer_base,
    std::size_t expert_stride,
    std::size_t gate_q_bytes,
    std::size_t gate_bytes,
    std::size_t up_q_bytes,
    const int* __restrict__ tile_exp,
    const int* __restrict__ tile_m0,
    const int* __restrict__ tile_cnt,
    const int* __restrict__ num_tiles,
    const int* __restrict__ sorted_tok,
    int H,
    int moe_i,
    int nx,
    int* __restrict__ work_ctr,
    __half* __restrict__ moe_act_h) {
  const int nt = *num_tiles;
  const int total_items = nt * nx;
  const int tid = threadIdx.x; // 128 threads = 4 warps
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int t_lane = lane & 3;
  const int nb = H >> 6;
  const int inter_ng = moe_i >> 4;

  const std::uint32_t sub_u = (Bits == 4) ? 0x64086408u : 0x64026402u;
  const __half2 sub_bias = *reinterpret_cast<const __half2*>(&sub_u);

  __shared__ int s_item;
  while (true) {
    if (tid == 0) s_item = atomicAdd(work_ctr, 1);
    __syncthreads();
    const int item = s_item;
    if (item >= total_items) break;
    const int t = item / nx;
    const int bx = item - t * nx;
    const int r0 = bx * 32;
    const int ng_r0 = r0 >> 4;
    if (r0 >= moe_i) { __syncthreads(); continue; }

    const int e = tile_exp[t];
    const int m0 = tile_m0[t];
    const int cnt = tile_cnt[t];

    const std::uint8_t* e_base = layer_base + static_cast<std::size_t>(e) * expert_stride;
    const std::uint8_t* g_q = e_base;
    const __half* g_s = reinterpret_cast<const __half*>(e_base + gate_q_bytes);
    const std::uint8_t* u_q = FusedGu ? e_base : (e_base + gate_bytes);
    const __half* u_s = reinterpret_cast<const __half*>(FusedGu ? (e_base + gate_q_bytes) : (e_base + gate_bytes + up_q_bytes));

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (cnt >= 2) {
      __shared__ alignas(16) __half sA[2][16][72];
      __shared__ alignas(16) __half sS[2][4][16];
      __shared__ alignas(16) union {
        uint4 u4[2][4][32];
        uint2 u2[2][4][32];
      } sW;
      __shared__ alignas(16) float sc[16][64]; // [cnt][0..31 gate, 32..63 up]

      auto loadStage = [&](int st, int blk) {
        const int k0 = blk << 6;
        for (int i = tid; i < 128; i += 128) {
          const int ts = i >> 3;
          const int c = (i & 7) << 3;
          uint4* dst = reinterpret_cast<uint4*>(&sA[st][ts][c]);
          if (ts < cnt) {
            const int tok = sorted_tok[m0 + ts];
            const std::uint32_t smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(dst));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                         :: "r"(smem_addr), "l"(&hidden[static_cast<std::size_t>(tok) * H + k0 + c]));
          } else {
            *dst = make_uint4(0, 0, 0, 0);
          }
        }
        // 4 warps: warp 0,1 = gate ng_r0+0,1; warp 2,3 = up (FusedGu ? inter_ng+ng_r0+0,1 : ng_r0+0,1)
        const bool is_up = (wid >= 2);
        const int loc_ng = ng_r0 + (wid & 1);
        const int w_ng = (is_up && FusedGu) ? (inter_ng + loc_ng) : loc_ng;
        const std::uint8_t* wq = is_up ? u_q : g_q;
        const __half* ws = is_up ? u_s : g_s;
        if (loc_ng * 16 < moe_i) {
          if constexpr (Bits == 4) {
            const std::uint32_t smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(&sW.u4[st][wid][lane]));
            const uint4* src = reinterpret_cast<const uint4*>(wq) + (static_cast<std::size_t>(w_ng) * nb + blk) * 32 + lane;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(src));
          } else {
            const std::uint32_t smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(&sW.u2[st][wid][lane]));
            const uint2* src = reinterpret_cast<const uint2*>(wq) + (static_cast<std::size_t>(w_ng) * nb + blk) * 32 + lane;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(smem_addr), "l"(src));
          }
          if (lane < 16) {
            sS[st][wid][lane] = __ldg(&ws[(static_cast<std::size_t>(w_ng) * nb + blk) * 16 + lane]);
          }
        } else {
          if constexpr (Bits == 4) sW.u4[st][wid][lane] = make_uint4(0, 0, 0, 0);
          else sW.u2[st][wid][lane] = make_uint2(0, 0);
          if (lane < 16) sS[st][wid][lane] = __float2half(0.0f);
        }
        asm volatile("cp.async.commit_group;\n");
      };

      float d0[4] = {}, d1[4] = {};
      loadStage(0, 0);
      for (int blk = 0; blk < nb; ++blk) {
        if (blk + 1 < nb) {
          loadStage((blk + 1) & 1, blk + 1);
          asm volatile("cp.async.wait_group 1;\n");
        } else {
          asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        const int st = blk & 1;
        const __half s0 = sS[st][wid][groupID];
        const __half s1 = sS[st][wid][groupID + 8];
        const __half2 sh0(s0, s0), sh1(s1, s1);

        if constexpr (Bits == 4) {
          const uint4 wpk = sW.u4[st][wid][lane];
          const std::uint32_t w0a[2] = {wpk.x, wpk.y}, w1a[2] = {wpk.z, wpk.w};
          #pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            const int k_base = ks << 4;
            const std::uint32_t a0 = *reinterpret_cast<const std::uint32_t*>(&sA[st][groupID][k_base + t_lane * 2]);
            const std::uint32_t a1 = *reinterpret_cast<const std::uint32_t*>(&sA[st][groupID + 8][k_base + t_lane * 2]);
            const std::uint32_t a2 = *reinterpret_cast<const std::uint32_t*>(&sA[st][groupID][k_base + 8 + t_lane * 2]);
            const std::uint32_t a3 = *reinterpret_cast<const std::uint32_t*>(&sA[st][groupID + 8][k_base + 8 + t_lane * 2]);
            const int widx = ks >> 1;
            const int sh_a = (ks & 1) ? 8 : 0;
            __half2 b0a = __hmul2(unpackQ4Half2(w0a[widx], sh_a, sub_bias), sh0);
            __half2 b0b = __hmul2(unpackQ4Half2(w0a[widx], sh_a + 4, sub_bias), sh0);
            __half2 b1a = __hmul2(unpackQ4Half2(w1a[widx], sh_a, sub_bias), sh1);
            __half2 b1b = __hmul2(unpackQ4Half2(w1a[widx], sh_a + 4, sub_bias), sh1);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                         : "+f"(d0[0]),"+f"(d0[1]),"+f"(d0[2]),"+f"(d0[3])
                         : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(*reinterpret_cast<std::uint32_t*>(&b0a)),"r"(*reinterpret_cast<std::uint32_t*>(&b0b)));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                         : "+f"(d1[0]),"+f"(d1[1]),"+f"(d1[2]),"+f"(d1[3])
                         : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(*reinterpret_cast<std::uint32_t*>(&b1a)),"r"(*reinterpret_cast<std::uint32_t*>(&b1b)));
          }
        } else {
          const uint2 wpk = sW.u2[st][wid][lane];
          #pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            const int k_base = ks << 4;
            const std::uint32_t a0 = *reinterpret_cast<const std::uint32_t*>(&sA[st][groupID][k_base + t_lane * 2]);
            const std::uint32_t a1 = *reinterpret_cast<const std::uint32_t*>(&sA[st][groupID + 8][k_base + t_lane * 2]);
            const std::uint32_t a2 = *reinterpret_cast<const std::uint32_t*>(&sA[st][groupID][k_base + 8 + t_lane * 2]);
            const std::uint32_t a3 = *reinterpret_cast<const std::uint32_t*>(&sA[st][groupID + 8][k_base + 8 + t_lane * 2]);
            const int sh_a = ks * 4;
            __half2 b0a = __hmul2(unpackQ2Half2(wpk.x, sh_a, sub_bias), sh0);
            __half2 b0b = __hmul2(unpackQ2Half2(wpk.x, sh_a + 2, sub_bias), sh0);
            __half2 b1a = __hmul2(unpackQ2Half2(wpk.y, sh_a, sub_bias), sh1);
            __half2 b1b = __hmul2(unpackQ2Half2(wpk.y, sh_a + 2, sub_bias), sh1);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                         : "+f"(d0[0]),"+f"(d0[1]),"+f"(d0[2]),"+f"(d0[3])
                         : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(*reinterpret_cast<std::uint32_t*>(&b0a)),"r"(*reinterpret_cast<std::uint32_t*>(&b0b)));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                         : "+f"(d1[0]),"+f"(d1[1]),"+f"(d1[2]),"+f"(d1[3])
                         : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(*reinterpret_cast<std::uint32_t*>(&b1a)),"r"(*reinterpret_cast<std::uint32_t*>(&b1b)));
          }
        }
        __syncthreads();
      }

      const int c_off = wid * 16;
      if (groupID < cnt) {
        sc[groupID][c_off + t_lane * 2] = d0[0];
        sc[groupID][c_off + t_lane * 2 + 1] = d0[1];
        sc[groupID][c_off + 8 + t_lane * 2] = d1[0];
        sc[groupID][c_off + 8 + t_lane * 2 + 1] = d1[1];
      }
      if (groupID + 8 < cnt) {
        sc[groupID + 8][c_off + t_lane * 2] = d0[2];
        sc[groupID + 8][c_off + t_lane * 2 + 1] = d0[3];
        sc[groupID + 8][c_off + 8 + t_lane * 2] = d1[2];
        sc[groupID + 8][c_off + 8 + t_lane * 2 + 1] = d1[3];
      }
      __syncthreads();

      const int out_elems = cnt * 32;
      for (int idx = tid; idx < out_elems; idx += 128) {
        const int ts = idx >> 5;
        const int c = idx & 31;
        const int out_r = r0 + c;
        if (out_r < moe_i) {
          moe_act_h[static_cast<std::size_t>(m0 + ts) * moe_i + out_r] = __float2half(fastSilu(sc[ts][c]) * sc[ts][32 + c]);
        }
      }
      __syncthreads();
      continue;
    }
#endif

    // cnt == 1 (or SM < 8.0) GEMV path over repacked layout!
    __shared__ alignas(16) __half2 sx[2048]; // supports H up to 4096
    const int tok0 = sorted_tok[m0];
    const uint4* x4 = reinterpret_cast<const uint4*>(hidden + static_cast<std::size_t>(tok0) * H);
    uint4* sx4 = reinterpret_cast<uint4*>(sx);
    for (int i = tid; i < (H >> 3); i += 128) sx4[i] = x4[i];
    __syncthreads();

    // Warp 0,1 -> gate r0..r0+31; Warp 2,3 -> up r0..r0+31
    // Wait: if cnt > 1 (SM < 8.0 fallback), loop over ts = 0..cnt-1
    for (int ts = 0; ts < cnt; ++ts) {
      if (ts > 0) {
        const int tok = sorted_tok[m0 + ts];
        const uint4* xt4 = reinterpret_cast<const uint4*>(hidden + static_cast<std::size_t>(tok) * H);
        for (int i = tid; i < (H >> 3); i += 128) sx4[i] = xt4[i];
        __syncthreads();
      }
      const bool is_up = (wid >= 2);
      const int loc_ng = ng_r0 + (wid & 1);
      const int w_ng = (is_up && FusedGu) ? (inter_ng + loc_ng) : loc_ng;
      const std::uint8_t* wq = is_up ? u_q : g_q;
      const __half* ws = is_up ? u_s : g_s;
      float acc0 = 0.0f, acc1 = 0.0f;
      if (loc_ng * 16 < moe_i) {
        for (int blk = 0; blk < nb; ++blk) {
          const float s0 = __half2float(__ldg(&ws[(static_cast<std::size_t>(w_ng) * nb + blk) * 16 + groupID]));
          const float s1 = __half2float(__ldg(&ws[(static_cast<std::size_t>(w_ng) * nb + blk) * 16 + groupID + 8]));
          const __half2* xm = sx + blk * 32 + t_lane;
          const __half2 x0 = xm[0], x1 = xm[4], x2 = xm[8], x3 = xm[12];
          const __half2 x4 = xm[16], x5 = xm[20], x6 = xm[24], x7 = xm[28];

          if constexpr (Bits == 4) {
            const uint4 wpk = __ldg(reinterpret_cast<const uint4*>(wq) + (static_cast<std::size_t>(w_ng) * nb + blk) * 32 + lane);
            __half2 p0 = __hmul2(unpackQ4Half2(wpk.x, 0, sub_bias), x0);
            p0 = __hfma2(unpackQ4Half2(wpk.x, 4, sub_bias), x1, p0);
            p0 = __hfma2(unpackQ4Half2(wpk.x, 8, sub_bias), x2, p0);
            p0 = __hfma2(unpackQ4Half2(wpk.x, 12, sub_bias), x3, p0);
            p0 = __hfma2(unpackQ4Half2(wpk.y, 0, sub_bias), x4, p0);
            p0 = __hfma2(unpackQ4Half2(wpk.y, 4, sub_bias), x5, p0);
            p0 = __hfma2(unpackQ4Half2(wpk.y, 8, sub_bias), x6, p0);
            p0 = __hfma2(unpackQ4Half2(wpk.y, 12, sub_bias), x7, p0);
            acc0 += (__half2float(p0.x) + __half2float(p0.y)) * s0;

            __half2 p1 = __hmul2(unpackQ4Half2(wpk.z, 0, sub_bias), x0);
            p1 = __hfma2(unpackQ4Half2(wpk.z, 4, sub_bias), x1, p1);
            p1 = __hfma2(unpackQ4Half2(wpk.z, 8, sub_bias), x2, p1);
            p1 = __hfma2(unpackQ4Half2(wpk.z, 12, sub_bias), x3, p1);
            p1 = __hfma2(unpackQ4Half2(wpk.w, 0, sub_bias), x4, p1);
            p1 = __hfma2(unpackQ4Half2(wpk.w, 4, sub_bias), x5, p1);
            p1 = __hfma2(unpackQ4Half2(wpk.w, 8, sub_bias), x6, p1);
            p1 = __hfma2(unpackQ4Half2(wpk.w, 12, sub_bias), x7, p1);
            acc1 += (__half2float(p1.x) + __half2float(p1.y)) * s1;
          } else {
            const uint2 wpk = __ldg(reinterpret_cast<const uint2*>(wq) + (static_cast<std::size_t>(w_ng) * nb + blk) * 32 + lane);
            __half2 p0 = __hmul2(unpackQ2Half2(wpk.x, 0, sub_bias), x0);
            p0 = __hfma2(unpackQ2Half2(wpk.x, 2, sub_bias), x1, p0);
            p0 = __hfma2(unpackQ2Half2(wpk.x, 4, sub_bias), x2, p0);
            p0 = __hfma2(unpackQ2Half2(wpk.x, 6, sub_bias), x3, p0);
            p0 = __hfma2(unpackQ2Half2(wpk.x, 8, sub_bias), x4, p0);
            p0 = __hfma2(unpackQ2Half2(wpk.x, 10, sub_bias), x5, p0);
            p0 = __hfma2(unpackQ2Half2(wpk.x, 12, sub_bias), x6, p0);
            p0 = __hfma2(unpackQ2Half2(wpk.x, 14, sub_bias), x7, p0);
            acc0 += (__half2float(p0.x) + __half2float(p0.y)) * s0;

            __half2 p1 = __hmul2(unpackQ2Half2(wpk.y, 0, sub_bias), x0);
            p1 = __hfma2(unpackQ2Half2(wpk.y, 2, sub_bias), x1, p1);
            p1 = __hfma2(unpackQ2Half2(wpk.y, 4, sub_bias), x2, p1);
            p1 = __hfma2(unpackQ2Half2(wpk.y, 6, sub_bias), x3, p1);
            p1 = __hfma2(unpackQ2Half2(wpk.y, 8, sub_bias), x4, p1);
            p1 = __hfma2(unpackQ2Half2(wpk.y, 10, sub_bias), x5, p1);
            p1 = __hfma2(unpackQ2Half2(wpk.y, 12, sub_bias), x6, p1);
            p1 = __hfma2(unpackQ2Half2(wpk.y, 14, sub_bias), x7, p1);
            acc1 += (__half2float(p1.x) + __half2float(p1.y)) * s1;
          }
        }
      }
      acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
      acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
      acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
      acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);

      __shared__ float sm_gu[64];
      if (t_lane == 0) {
        sm_gu[wid * 16 + groupID] = acc0;
        sm_gu[wid * 16 + groupID + 8] = acc1;
      }
      __syncthreads();
      if (tid < 32) {
        const int out_r = r0 + tid;
        if (out_r < moe_i) {
          moe_act_h[static_cast<std::size_t>(m0 + ts) * moe_i + out_r] = __float2half(fastSilu(sm_gu[tid]) * sm_gu[32 + tid]);
        }
      }
      __syncthreads();
    }
  }
}

// Dedicated M==1 Single-Token Repacked MoE Down + AtomicAdd (64 rows/block, 1 warp per ng16, 1 barrier total):
// Grid: dim3((H + 63) / 64, top_k), Block: 128 threads (4 warps)
template <int Bits>
__global__ void moeDownAccumSingleKernel(
    const __half* __restrict__ moe_act_h,
    const std::uint8_t* __restrict__ layer_base,
    std::size_t expert_stride,
    std::size_t down_off,
    std::size_t down_q_bytes,
    const int* __restrict__ tile_exp,
    const int* __restrict__ num_tiles,
    const float* __restrict__ sorted_w,
    int H,
    int moe_i,
    float* __restrict__ branch_out) {
  const int r0 = blockIdx.x * 64;
  const int k = blockIdx.y;
  if (r0 >= H || k >= *num_tiles) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int t_lane = lane & 3;
  const int nb = moe_i >> 6;
  const int w_ng = (r0 >> 4) + wid;

  const int e = tile_exp[k];
  const float w = sorted_w[k];
  const std::uint8_t* d_base = layer_base + static_cast<std::size_t>(e) * expert_stride + down_off;
  const __half* d_s = reinterpret_cast<const __half*>(d_base + down_q_bytes);

  __shared__ alignas(16) __half2 sx[1024]; // moe_i up to 2048
  const uint4* x4 = reinterpret_cast<const uint4*>(moe_act_h + static_cast<std::size_t>(k) * moe_i);
  uint4* sx4 = reinterpret_cast<uint4*>(sx);
  for (int i = tid; i < (moe_i >> 3); i += 128) sx4[i] = x4[i];
  __syncthreads();

  if (w_ng * 16 >= H) return;

  const std::uint32_t sub_u = (Bits == 4) ? 0x64086408u : 0x64026402u;
  const __half2 sub_bias = *reinterpret_cast<const __half2*>(&sub_u);

  float acc0 = 0.0f, acc1 = 0.0f;
  auto stepDownBlk = [&](int blk) {
    const float s0 = __half2float(__ldg(&d_s[(static_cast<std::size_t>(w_ng) * nb + blk) * 16 + groupID]));
    const float s1 = __half2float(__ldg(&d_s[(static_cast<std::size_t>(w_ng) * nb + blk) * 16 + groupID + 8]));
    const __half2* xm = sx + blk * 32 + t_lane;
    const __half2 xv[8] = {xm[0], xm[4], xm[8], xm[12], xm[16], xm[20], xm[24], xm[28]};

    if constexpr (Bits == 4) {
      const uint4 wpk = __ldg(reinterpret_cast<const uint4*>(d_base) + (static_cast<std::size_t>(w_ng) * nb + blk) * 32 + lane);
      __half2 p0 = __hmul2(unpackQ4Half2(wpk.x, 0, sub_bias), xv[0]);
      p0 = __hfma2(unpackQ4Half2(wpk.x, 4, sub_bias), xv[1], p0);
      p0 = __hfma2(unpackQ4Half2(wpk.x, 8, sub_bias), xv[2], p0);
      p0 = __hfma2(unpackQ4Half2(wpk.x, 12, sub_bias), xv[3], p0);
      p0 = __hfma2(unpackQ4Half2(wpk.y, 0, sub_bias), xv[4], p0);
      p0 = __hfma2(unpackQ4Half2(wpk.y, 4, sub_bias), xv[5], p0);
      p0 = __hfma2(unpackQ4Half2(wpk.y, 8, sub_bias), xv[6], p0);
      p0 = __hfma2(unpackQ4Half2(wpk.y, 12, sub_bias), xv[7], p0);
      acc0 += (__half2float(p0.x) + __half2float(p0.y)) * s0;

      __half2 p1 = __hmul2(unpackQ4Half2(wpk.z, 0, sub_bias), xv[0]);
      p1 = __hfma2(unpackQ4Half2(wpk.z, 4, sub_bias), xv[1], p1);
      p1 = __hfma2(unpackQ4Half2(wpk.z, 8, sub_bias), xv[2], p1);
      p1 = __hfma2(unpackQ4Half2(wpk.z, 12, sub_bias), xv[3], p1);
      p1 = __hfma2(unpackQ4Half2(wpk.w, 0, sub_bias), xv[4], p1);
      p1 = __hfma2(unpackQ4Half2(wpk.w, 4, sub_bias), xv[5], p1);
      p1 = __hfma2(unpackQ4Half2(wpk.w, 8, sub_bias), xv[6], p1);
      p1 = __hfma2(unpackQ4Half2(wpk.w, 12, sub_bias), xv[7], p1);
      acc1 += (__half2float(p1.x) + __half2float(p1.y)) * s1;
    } else {
      const uint2 wpk = __ldg(reinterpret_cast<const uint2*>(d_base) + (static_cast<std::size_t>(w_ng) * nb + blk) * 32 + lane);
      __half2 p0 = __hmul2(unpackQ2Half2(wpk.x, 0, sub_bias), xv[0]);
      #pragma unroll
      for (int p = 1; p < 8; ++p) p0 = __hfma2(unpackQ2Half2(wpk.x, p * 2, sub_bias), xv[p], p0);
      acc0 += (__half2float(p0.x) + __half2float(p0.y)) * s0;

      __half2 p1 = __hmul2(unpackQ2Half2(wpk.y, 0, sub_bias), xv[0]);
      #pragma unroll
      for (int p = 1; p < 8; ++p) p1 = __hfma2(unpackQ2Half2(wpk.y, p * 2, sub_bias), xv[p], p1);
      acc1 += (__half2float(p1.x) + __half2float(p1.y)) * s1;
    }
  };
  int blk = 0;
  for (; blk + 1 < nb; blk += 2) {
    stepDownBlk(blk);
    stepDownBlk(blk + 1);
  }
  if (blk < nb) stepDownBlk(blk);

  acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1); acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
  acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1); acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);

  if (t_lane == 0) {
    const int out0 = w_ng * 16 + groupID;
    const int out1 = out0 + 8;
    if (out0 < H) atomicAdd(&branch_out[out0], acc0 * w);
    if (out1 < H) atomicAdd(&branch_out[out1], acc1 * w);
  }
}

// Repacked Grouped MoE Down + Weighted AtomicAdd with dynamic atomic work-stealing queue:
// Grid: 1D (total_workers blocks), Block: 128 threads (4 warps = 4 ng16 = 64 rows)
template <int Bits>
__global__ void moeGroupedDownAccumRepackedKernel(
    const __half* __restrict__ moe_act_h,
    const std::uint8_t* __restrict__ layer_base,
    std::size_t expert_stride,
    std::size_t down_off,
    std::size_t down_q_bytes,
    const int* __restrict__ tile_exp,
    const int* __restrict__ tile_m0,
    const int* __restrict__ tile_cnt,
    const int* __restrict__ num_tiles,
    const int* __restrict__ sorted_tok,
    const float* __restrict__ sorted_w,
    int H,
    int moe_i,
    int nx,
    int* __restrict__ work_ctr,
    float* __restrict__ branch_out) {
  const int nt = *num_tiles;
  const int total_items = nt * nx;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int t_lane = lane & 3;
  const int nb = moe_i >> 6;

  const std::uint32_t sub_u = (Bits == 4) ? 0x64086408u : 0x64026402u;
  const __half2 sub_bias = *reinterpret_cast<const __half2*>(&sub_u);

  __shared__ int s_item;
  while (true) {
    if (tid == 0) s_item = atomicAdd(work_ctr, 1);
    __syncthreads();
    const int item = s_item;
    if (item >= total_items) break;
    const int t = item / nx;
    const int bx = item - t * nx;
    const int r0 = bx * 64;
    const int ng_r0 = r0 >> 4;
    if (r0 >= H) { __syncthreads(); continue; }

    const int e = tile_exp[t];
    const int m0 = tile_m0[t];
    const int cnt = tile_cnt[t];
    const std::uint8_t* d_base = layer_base + static_cast<std::size_t>(e) * expert_stride + down_off;
    const __half* d_s = reinterpret_cast<const __half*>(d_base + down_q_bytes);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (cnt >= 2) {
      __shared__ alignas(16) __half sA[2][16][72];
      __shared__ alignas(16) __half sS[2][4][16];
      __shared__ alignas(16) union {
        uint4 u4[2][4][32];
        uint2 u2[2][4][32];
      } sW;

      auto loadStage = [&](int st, int blk) {
        const int k0 = blk << 6;
        for (int i = tid; i < 128; i += 128) {
          const int ts = i >> 3;
          const int c = (i & 7) << 3;
          uint4* dst = reinterpret_cast<uint4*>(&sA[st][ts][c]);
          if (ts < cnt) {
            const std::uint32_t smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(dst));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                         :: "r"(smem_addr), "l"(&moe_act_h[static_cast<std::size_t>(m0 + ts) * moe_i + k0 + c]));
          } else {
            *dst = make_uint4(0, 0, 0, 0);
          }
        }
        const int w_ng = ng_r0 + wid;
        if (w_ng * 16 < H) {
          if constexpr (Bits == 4) {
            const std::uint32_t smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(&sW.u4[st][wid][lane]));
            const uint4* src = reinterpret_cast<const uint4*>(d_base) + (static_cast<std::size_t>(w_ng) * nb + blk) * 32 + lane;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(src));
          } else {
            const std::uint32_t smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(&sW.u2[st][wid][lane]));
            const uint2* src = reinterpret_cast<const uint2*>(d_base) + (static_cast<std::size_t>(w_ng) * nb + blk) * 32 + lane;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(smem_addr), "l"(src));
          }
          if (lane < 16) {
            sS[st][wid][lane] = __ldg(&d_s[(static_cast<std::size_t>(w_ng) * nb + blk) * 16 + lane]);
          }
        } else {
          if constexpr (Bits == 4) sW.u4[st][wid][lane] = make_uint4(0, 0, 0, 0);
          else sW.u2[st][wid][lane] = make_uint2(0, 0);
          if (lane < 16) sS[st][wid][lane] = __float2half(0.0f);
        }
        asm volatile("cp.async.commit_group;\n");
      };

      float d0[4] = {}, d1[4] = {};
      loadStage(0, 0);
      for (int blk = 0; blk < nb; ++blk) {
        if (blk + 1 < nb) {
          loadStage((blk + 1) & 1, blk + 1);
          asm volatile("cp.async.wait_group 1;\n");
        } else {
          asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        const int st = blk & 1;
        const __half s0 = sS[st][wid][groupID];
        const __half s1 = sS[st][wid][groupID + 8];
        const __half2 sh0(s0, s0), sh1(s1, s1);

        if constexpr (Bits == 4) {
          const uint4 wpk = sW.u4[st][wid][lane];
          const std::uint32_t w0a[2] = {wpk.x, wpk.y}, w1a[2] = {wpk.z, wpk.w};
          #pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            const int k_base = ks << 4;
            const std::uint32_t a0 = *reinterpret_cast<const std::uint32_t*>(&sA[st][groupID][k_base + t_lane * 2]);
            const std::uint32_t a1 = *reinterpret_cast<const std::uint32_t*>(&sA[st][groupID + 8][k_base + t_lane * 2]);
            const std::uint32_t a2 = *reinterpret_cast<const std::uint32_t*>(&sA[st][groupID][k_base + 8 + t_lane * 2]);
            const std::uint32_t a3 = *reinterpret_cast<const std::uint32_t*>(&sA[st][groupID + 8][k_base + 8 + t_lane * 2]);
            const int widx = ks >> 1;
            const int sh_a = (ks & 1) ? 8 : 0;
            __half2 b0a = __hmul2(unpackQ4Half2(w0a[widx], sh_a, sub_bias), sh0);
            __half2 b0b = __hmul2(unpackQ4Half2(w0a[widx], sh_a + 4, sub_bias), sh0);
            __half2 b1a = __hmul2(unpackQ4Half2(w1a[widx], sh_a, sub_bias), sh1);
            __half2 b1b = __hmul2(unpackQ4Half2(w1a[widx], sh_a + 4, sub_bias), sh1);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                         : "+f"(d0[0]),"+f"(d0[1]),"+f"(d0[2]),"+f"(d0[3])
                         : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(*reinterpret_cast<std::uint32_t*>(&b0a)),"r"(*reinterpret_cast<std::uint32_t*>(&b0b)));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                         : "+f"(d1[0]),"+f"(d1[1]),"+f"(d1[2]),"+f"(d1[3])
                         : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(*reinterpret_cast<std::uint32_t*>(&b1a)),"r"(*reinterpret_cast<std::uint32_t*>(&b1b)));
          }
        } else {
          const uint2 wpk = sW.u2[st][wid][lane];
          #pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            const int k_base = ks << 4;
            const std::uint32_t a0 = *reinterpret_cast<const std::uint32_t*>(&sA[st][groupID][k_base + t_lane * 2]);
            const std::uint32_t a1 = *reinterpret_cast<const std::uint32_t*>(&sA[st][groupID + 8][k_base + t_lane * 2]);
            const std::uint32_t a2 = *reinterpret_cast<const std::uint32_t*>(&sA[st][groupID][k_base + 8 + t_lane * 2]);
            const std::uint32_t a3 = *reinterpret_cast<const std::uint32_t*>(&sA[st][groupID + 8][k_base + 8 + t_lane * 2]);
            const int sh_a = ks * 4;
            __half2 b0a = __hmul2(unpackQ2Half2(wpk.x, sh_a, sub_bias), sh0);
            __half2 b0b = __hmul2(unpackQ2Half2(wpk.x, sh_a + 2, sub_bias), sh0);
            __half2 b1a = __hmul2(unpackQ2Half2(wpk.y, sh_a, sub_bias), sh1);
            __half2 b1b = __hmul2(unpackQ2Half2(wpk.y, sh_a + 2, sub_bias), sh1);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                         : "+f"(d0[0]),"+f"(d0[1]),"+f"(d0[2]),"+f"(d0[3])
                         : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(*reinterpret_cast<std::uint32_t*>(&b0a)),"r"(*reinterpret_cast<std::uint32_t*>(&b0b)));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                         : "+f"(d1[0]),"+f"(d1[1]),"+f"(d1[2]),"+f"(d1[3])
                         : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(*reinterpret_cast<std::uint32_t*>(&b1a)),"r"(*reinterpret_cast<std::uint32_t*>(&b1b)));
          }
        }
        __syncthreads();
      }

      const int c0 = r0 + wid * 16 + t_lane * 2;
      if (groupID < cnt) {
        const int tok = sorted_tok[m0 + groupID];
        const float w = sorted_w[m0 + groupID];
        if (c0 < H) atomicAdd(&branch_out[static_cast<std::size_t>(tok) * H + c0], d0[0] * w);
        if (c0 + 1 < H) atomicAdd(&branch_out[static_cast<std::size_t>(tok) * H + c0 + 1], d0[1] * w);
        if (c0 + 8 < H) atomicAdd(&branch_out[static_cast<std::size_t>(tok) * H + c0 + 8], d1[0] * w);
        if (c0 + 9 < H) atomicAdd(&branch_out[static_cast<std::size_t>(tok) * H + c0 + 9], d1[1] * w);
      }
      if (groupID + 8 < cnt) {
        const int tok = sorted_tok[m0 + groupID + 8];
        const float w = sorted_w[m0 + groupID + 8];
        if (c0 < H) atomicAdd(&branch_out[static_cast<std::size_t>(tok) * H + c0], d0[2] * w);
        if (c0 + 1 < H) atomicAdd(&branch_out[static_cast<std::size_t>(tok) * H + c0 + 1], d0[3] * w);
        if (c0 + 8 < H) atomicAdd(&branch_out[static_cast<std::size_t>(tok) * H + c0 + 8], d1[2] * w);
        if (c0 + 9 < H) atomicAdd(&branch_out[static_cast<std::size_t>(tok) * H + c0 + 9], d1[3] * w);
      }
      __syncthreads();
      continue;
    }
#endif

    __shared__ alignas(16) __half2 sx[1024]; // moe_i up to 2048
    const int w_ng = ng_r0 + wid;
    for (int ts = 0; ts < cnt; ++ts) {
      const uint4* x4 = reinterpret_cast<const uint4*>(moe_act_h + static_cast<std::size_t>(m0 + ts) * moe_i);
      uint4* sx4 = reinterpret_cast<uint4*>(sx);
      for (int i = tid; i < (moe_i >> 3); i += 128) sx4[i] = x4[i];
      __syncthreads();

      float acc0 = 0.0f, acc1 = 0.0f;
      if (w_ng * 16 < H) {
        for (int blk = 0; blk < nb; ++blk) {
          const float s0 = __half2float(__ldg(&d_s[(static_cast<std::size_t>(w_ng) * nb + blk) * 16 + groupID]));
          const float s1 = __half2float(__ldg(&d_s[(static_cast<std::size_t>(w_ng) * nb + blk) * 16 + groupID + 8]));
          const __half2* xm = sx + blk * 32 + t_lane;
          const __half2 x0 = xm[0], x1 = xm[4], x2 = xm[8], x3 = xm[12];
          const __half2 x4 = xm[16], x5 = xm[20], x6 = xm[24], x7 = xm[28];

          if constexpr (Bits == 4) {
            const uint4 wpk = __ldg(reinterpret_cast<const uint4*>(d_base) + (static_cast<std::size_t>(w_ng) * nb + blk) * 32 + lane);
            __half2 p0 = __hmul2(unpackQ4Half2(wpk.x, 0, sub_bias), x0);
            p0 = __hfma2(unpackQ4Half2(wpk.x, 4, sub_bias), x1, p0);
            p0 = __hfma2(unpackQ4Half2(wpk.x, 8, sub_bias), x2, p0);
            p0 = __hfma2(unpackQ4Half2(wpk.x, 12, sub_bias), x3, p0);
            p0 = __hfma2(unpackQ4Half2(wpk.y, 0, sub_bias), x4, p0);
            p0 = __hfma2(unpackQ4Half2(wpk.y, 4, sub_bias), x5, p0);
            p0 = __hfma2(unpackQ4Half2(wpk.y, 8, sub_bias), x6, p0);
            p0 = __hfma2(unpackQ4Half2(wpk.y, 12, sub_bias), x7, p0);
            acc0 += (__half2float(p0.x) + __half2float(p0.y)) * s0;

            __half2 p1 = __hmul2(unpackQ4Half2(wpk.z, 0, sub_bias), x0);
            p1 = __hfma2(unpackQ4Half2(wpk.z, 4, sub_bias), x1, p1);
            p1 = __hfma2(unpackQ4Half2(wpk.z, 8, sub_bias), x2, p1);
            p1 = __hfma2(unpackQ4Half2(wpk.z, 12, sub_bias), x3, p1);
            p1 = __hfma2(unpackQ4Half2(wpk.w, 0, sub_bias), x4, p1);
            p1 = __hfma2(unpackQ4Half2(wpk.w, 4, sub_bias), x5, p1);
            p1 = __hfma2(unpackQ4Half2(wpk.w, 8, sub_bias), x6, p1);
            p1 = __hfma2(unpackQ4Half2(wpk.w, 12, sub_bias), x7, p1);
            acc1 += (__half2float(p1.x) + __half2float(p1.y)) * s1;
          } else {
            const uint2 wpk = __ldg(reinterpret_cast<const uint2*>(d_base) + (static_cast<std::size_t>(w_ng) * nb + blk) * 32 + lane);
            __half2 p0 = __hmul2(unpackQ2Half2(wpk.x, 0, sub_bias), x0);
            p0 = __hfma2(unpackQ2Half2(wpk.x, 2, sub_bias), x1, p0);
            p0 = __hfma2(unpackQ2Half2(wpk.x, 4, sub_bias), x2, p0);
            p0 = __hfma2(unpackQ2Half2(wpk.x, 6, sub_bias), x3, p0);
            p0 = __hfma2(unpackQ2Half2(wpk.x, 8, sub_bias), x4, p0);
            p0 = __hfma2(unpackQ2Half2(wpk.x, 10, sub_bias), x5, p0);
            p0 = __hfma2(unpackQ2Half2(wpk.x, 12, sub_bias), x6, p0);
            p0 = __hfma2(unpackQ2Half2(wpk.x, 14, sub_bias), x7, p0);
            acc0 += (__half2float(p0.x) + __half2float(p0.y)) * s0;

            __half2 p1 = __hmul2(unpackQ2Half2(wpk.y, 0, sub_bias), x0);
            p1 = __hfma2(unpackQ2Half2(wpk.y, 2, sub_bias), x1, p1);
            p1 = __hfma2(unpackQ2Half2(wpk.y, 4, sub_bias), x2, p1);
            p1 = __hfma2(unpackQ2Half2(wpk.y, 6, sub_bias), x3, p1);
            p1 = __hfma2(unpackQ2Half2(wpk.y, 8, sub_bias), x4, p1);
            p1 = __hfma2(unpackQ2Half2(wpk.y, 10, sub_bias), x5, p1);
            p1 = __hfma2(unpackQ2Half2(wpk.y, 12, sub_bias), x6, p1);
            p1 = __hfma2(unpackQ2Half2(wpk.y, 14, sub_bias), x7, p1);
            acc1 += (__half2float(p1.x) + __half2float(p1.y)) * s1;
          }
        }
      }
      acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
      acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
      acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
      acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);

      if (t_lane == 0 && w_ng * 16 < H) {
        const int tok = sorted_tok[m0 + ts];
        const float w = sorted_w[m0 + ts];
        const int out0 = w_ng * 16 + groupID;
        const int out1 = out0 + 8;
        if (out0 < H) atomicAdd(&branch_out[static_cast<std::size_t>(tok) * H + out0], acc0 * w);
        if (out1 < H) atomicAdd(&branch_out[static_cast<std::size_t>(tok) * H + out1], acc1 * w);
      }
      __syncthreads();
    }
  }
}

// --- Penalty Bitset & Fused FP16 Shortlist LM Head + Argmax ---

__global__ void markPenBitsBatchKernel(
    const std::int32_t* __restrict__ ids,
    const int* __restrict__ slots,
    int count,
    int V,
    int pen_words_per_slot,
    std::uint32_t* __restrict__ pen_bits) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int tok = ids[i];
  const int slot = slots ? slots[i] : 0;
  if (tok >= 0 && tok < V) {
    atomicOr(&pen_bits[static_cast<std::size_t>(slot) * pen_words_per_slot + (tok >> 5)], 1u << (tok & 31));
  }
}

__global__ void gatherRowsHalfKernel(
    const __half* __restrict__ src,
    const int* __restrict__ indices,
    int num_lm,
    int H,
    __half* __restrict__ dst) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total2 = num_lm * (H >> 1);
  if (idx >= total2) return;
  const int H2 = H >> 1;
  const int r = idx / H2;
  const int d2 = idx % H2;
  reinterpret_cast<__half2*>(dst)[idx] = reinterpret_cast<const __half2*>(src)[static_cast<std::size_t>(indices[r]) * H2 + d2];
}

__device__ __forceinline__ float applyRepPenaltyBitset(
    float val,
    int v,
    const std::uint32_t* __restrict__ pen_bits_slot,
    const std::int32_t* __restrict__ extra_pen,
    int ex_cnt,
    float rep_penalty) {
  if (rep_penalty == 1.0f) return val;
  bool pen = ((pen_bits_slot[v >> 5] >> (v & 31)) & 1u) != 0;
  if (!pen && extra_pen) {
    for (int j = 0; j < ex_cnt; ++j) {
      if (extra_pen[j] == v) { pen = true; break; }
    }
  }
  return pen ? ((val > 0.0f) ? (val / rep_penalty) : (val * rep_penalty)) : val;
}

// M_lm == 1 LM-Head GEMV + Argmax (FP16 x in SMEM, uint4 row-major lm_q4 + LOP3 half2 dot)
__global__ void shortlistLmHeadQ4HalfGemvArgmaxKernel(
    const __half* __restrict__ lm_x,
    const std::uint8_t* __restrict__ lm_q4,
    const __half* __restrict__ lm_scales_h,
    const std::int32_t* __restrict__ shortlist_ids,
    const std::uint32_t* __restrict__ pen_bits,
    const int* __restrict__ pen_slot_ptr,
    int pen_words_per_slot,
    int single_slot,
    const std::int32_t* __restrict__ extra_pen,
    int ex_cnt,
    float rep_penalty,
    int count,
    int H,
    int draft_check_tok,
    float* __restrict__ draft_logit_out,
    float* __restrict__ stage_vals,
    int* __restrict__ stage_keys,
    float* __restrict__ stage_sums) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int k0_row = blockIdx.x * 16 + warp_id * 2;
  const int k1_row = k0_row + 1;
  const int v0 = (k0_row < count) ? (shortlist_ids ? shortlist_ids[k0_row] : k0_row) : -1;
  const int v1 = (k1_row < count) ? (shortlist_ids ? shortlist_ids[k1_row] : k1_row) : -1;
  const int slot = pen_slot_ptr ? pen_slot_ptr[0] : single_slot;
  const std::uint32_t* pen_bits_slot = pen_bits + static_cast<std::size_t>(slot) * pen_words_per_slot;

  extern __shared__ __half2 sx_lm[];
  const uint4* x4 = reinterpret_cast<const uint4*>(lm_x);
  uint4* sx4 = reinterpret_cast<uint4*>(sx_lm);
  for (int i = tid; i < (H >> 3); i += 256) sx4[i] = x4[i];
  __syncthreads();

  const int nb = H >> 6;
  const std::uint32_t sub_u = 0x64086408u;
  const __half2 sub_bias = *reinterpret_cast<const __half2*>(&sub_u);
  const uint4* r0_q = (v0 >= 0) ? reinterpret_cast<const uint4*>(lm_q4 + static_cast<std::size_t>(v0) * (nb << 5)) : nullptr;
  const uint4* r1_q = (v1 >= 0) ? reinterpret_cast<const uint4*>(lm_q4 + static_cast<std::size_t>(v1) * (nb << 5)) : nullptr;

  float acc0 = 0.0f, acc1 = 0.0f;
  for (int b = lane; b < nb; b += 32) {
    const __half2* xb = sx_lm + b * 32;
    auto dotBlock = [&](const uint4* rq, int v) -> float {
      const uint4 u0 = __ldg(&rq[b * 2 + 0]);
      const uint4 u1 = __ldg(&rq[b * 2 + 1]);
      const std::uint32_t words[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
      __half2 sum_h2 = __float2half2_rn(0.0f);
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        const std::uint32_t pk = words[w];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const __half2 wv = unpackRowByteQ4Half2(pk >> (j * 8), sub_bias);
          sum_h2 = __hfma2(wv, xb[w * 4 + j], sum_h2);
        }
      }
      const float sc = __half2float(__ldg(&lm_scales_h[static_cast<std::size_t>(v) * nb + b]));
      return (__half2float(sum_h2.x) + __half2float(sum_h2.y)) * sc;
    };
    if (r0_q) acc0 += dotBlock(r0_q, v0);
    if (r1_q) acc1 += dotBlock(r1_q, v1);
  }

  for (int off = 16; off > 0; off >>= 1) {
    acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
    acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
  }

  __shared__ float s_vals[16];
  __shared__ int s_keys[16];
  if (lane == 0) {
    if (v0 >= 0) {
      const float val0 = applyRepPenaltyBitset(acc0, v0, pen_bits_slot, extra_pen, ex_cnt, rep_penalty);
      if (draft_logit_out && v0 == draft_check_tok) *draft_logit_out = val0;
      s_vals[warp_id * 2] = val0;
      s_keys[warp_id * 2] = k0_row;
    } else {
      s_vals[warp_id * 2] = -INFINITY;
      s_keys[warp_id * 2] = INT_MAX;
    }
    if (v1 >= 0) {
      const float val1 = applyRepPenaltyBitset(acc1, v1, pen_bits_slot, extra_pen, ex_cnt, rep_penalty);
      if (draft_logit_out && v1 == draft_check_tok) *draft_logit_out = val1;
      s_vals[warp_id * 2 + 1] = val1;
      s_keys[warp_id * 2 + 1] = k1_row;
    } else {
      s_vals[warp_id * 2 + 1] = -INFINITY;
      s_keys[warp_id * 2 + 1] = INT_MAX;
    }
  }
  __syncthreads();

  if (tid == 0) {
    float bv = s_vals[0];
    int bk = s_keys[0];
    for (int i = 1; i < 16; ++i) {
      if (s_vals[i] > bv || (s_vals[i] == bv && s_keys[i] < bk)) { bv = s_vals[i]; bk = s_keys[i]; }
    }
    stage_vals[blockIdx.x] = bv;
    stage_keys[blockIdx.x] = bk;
    if (stage_sums) {
      float sum_e = 0.0f;
      if (bv > -1e30f) {
        const float cutoff = bv - 10.0f;
        for (int i = 0; i < 16; ++i) {
          if (s_vals[i] > cutoff) sum_e += __expf(s_vals[i] - bv);
        }
      }
      stage_sums[blockIdx.x] = sum_e;
    }
  }
}

// M_lm >= 2 Shortlist LM-Head GEMM + Argmax using mma.sync.m16n8k16 + cp.async (BM=16, BN=64, 4 warps = 128 threads)
__global__ void shortlistLmHeadQ4MmaArgmaxKernel(
    const __half* __restrict__ hidden,
    const std::uint8_t* __restrict__ lm_q4,
    const __half* __restrict__ lm_scales_h,
    const std::int32_t* __restrict__ shortlist_ids,
    const std::uint32_t* __restrict__ pen_bits,
    const int* __restrict__ lm_slots,
    const std::int32_t* __restrict__ extra_pen_ids,
    const int* __restrict__ extra_pen_offsets,
    const int* __restrict__ extra_pen_counts,
    float rep_penalty,
    int M_lm,
    int count,
    int H,
    int pen_words_per_slot,
    const std::int32_t* __restrict__ draft_check_toks,
    float* __restrict__ draft_logits_out,
    float* __restrict__ stage_vals,
    int* __restrict__ stage_keys,
    float* __restrict__ stage_sums) {
  const int n0 = blockIdx.x * 64;
  const int m0 = blockIdx.y * 16;
  const int tile_m = min(16, M_lm - m0);
  if (tile_m <= 0 || n0 >= count) return;

  const int tid = threadIdx.x; // 128 threads
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int t = lane & 3;
  const int nb = H >> 6;
  const std::uint32_t sub_u = 0x64086408u;
  const __half2 sub_bias = *reinterpret_cast<const __half2*>(&sub_u);

  __shared__ int s_vrow[64];
  if (tid < 64) {
    const int kr = n0 + tid;
    s_vrow[tid] = (kr < count) ? (shortlist_ids ? shortlist_ids[kr] : kr) : -1;
  }
  __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ __half sA[2][16][72];
  __shared__ std::uint32_t sW_q4[2][64][8];
  __shared__ __half sW_s[2][64];
  __shared__ float sc[16][64];

  auto loadStage = [&](int st, int blk) {
    const int k0 = blk << 6;
    for (int i = tid; i < 128; i += 128) {
      const int ts = i >> 3;
      const int c = (i & 7) << 3;
      uint4* dst = reinterpret_cast<uint4*>(&sA[st][ts][c]);
      if (ts < tile_m) {
        const std::uint32_t smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(dst));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :: "r"(smem_addr), "l"(&hidden[static_cast<std::size_t>(m0 + ts) * H + k0 + c]));
      } else {
        *dst = make_uint4(0, 0, 0, 0);
      }
    }
    const int r = tid >> 1;
    const int hb = tid & 1;
    const int v_r = s_vrow[r];
    uint4* wdst = reinterpret_cast<uint4*>(&sW_q4[st][r][hb * 4]);
    if (v_r >= 0) {
      const std::uint32_t smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(wdst));
      const std::uint8_t* wsrc = lm_q4 + static_cast<std::size_t>(v_r) * (nb << 5) + (blk << 5) + (hb << 4);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(wsrc));
      if (hb == 0) sW_s[st][r] = __ldg(&lm_scales_h[static_cast<std::size_t>(v_r) * nb + blk]);
    } else {
      *wdst = make_uint4(0, 0, 0, 0);
      if (hb == 0) sW_s[st][r] = __float2half(0.0f);
    }
    asm volatile("cp.async.commit_group;\n");
  };

  float d0[4] = {}, d1[4] = {};
  loadStage(0, 0);
  for (int blk = 0; blk < nb; ++blk) {
    if (blk + 1 < nb) {
      loadStage((blk + 1) & 1, blk + 1);
      asm volatile("cp.async.wait_group 1;\n");
    } else {
      asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();

    const int st = blk & 1;
    const int r_a = wid * 16 + groupID;
    const int r_b = r_a + 8;
    const __half sa = sW_s[st][r_a], sb = sW_s[st][r_b];
    const __half2 sha(sa, sa), shb(sb, sb);

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int k_base = ks << 4;
      const std::uint32_t a0 = *reinterpret_cast<const std::uint32_t*>(&sA[st][groupID][k_base + t * 2]);
      const std::uint32_t a1 = *reinterpret_cast<const std::uint32_t*>(&sA[st][groupID + 8][k_base + t * 2]);
      const std::uint32_t a2 = *reinterpret_cast<const std::uint32_t*>(&sA[st][groupID][k_base + 8 + t * 2]);
      const std::uint32_t a3 = *reinterpret_cast<const std::uint32_t*>(&sA[st][groupID + 8][k_base + 8 + t * 2]);

      const std::uint32_t pa0 = sW_q4[st][r_a][ks * 2 + 0];
      const std::uint32_t pa1 = sW_q4[st][r_a][ks * 2 + 1];
      const std::uint32_t pb0 = sW_q4[st][r_b][ks * 2 + 0];
      const std::uint32_t pb1 = sW_q4[st][r_b][ks * 2 + 1];

      __half2 b0a = __hmul2(unpackRowByteQ4Half2(pa0 >> (t * 8), sub_bias), sha);
      __half2 b0b = __hmul2(unpackRowByteQ4Half2(pa1 >> (t * 8), sub_bias), sha);
      __half2 b1a = __hmul2(unpackRowByteQ4Half2(pb0 >> (t * 8), sub_bias), shb);
      __half2 b1b = __hmul2(unpackRowByteQ4Half2(pb1 >> (t * 8), sub_bias), shb);

      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                   : "+f"(d0[0]),"+f"(d0[1]),"+f"(d0[2]),"+f"(d0[3])
                   : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(*reinterpret_cast<std::uint32_t*>(&b0a)),"r"(*reinterpret_cast<std::uint32_t*>(&b0b)));
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                   : "+f"(d1[0]),"+f"(d1[1]),"+f"(d1[2]),"+f"(d1[3])
                   : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(*reinterpret_cast<std::uint32_t*>(&b1a)),"r"(*reinterpret_cast<std::uint32_t*>(&b1b)));
    }
    __syncthreads();
  }

  const int c_off = wid * 16;
  if (groupID < tile_m) {
    sc[groupID][c_off + t * 2] = d0[0];
    sc[groupID][c_off + t * 2 + 1] = d0[1];
    sc[groupID][c_off + 8 + t * 2] = d1[0];
    sc[groupID][c_off + 8 + t * 2 + 1] = d1[1];
  }
  if (groupID + 8 < tile_m) {
    sc[groupID + 8][c_off + t * 2] = d0[2];
    sc[groupID + 8][c_off + t * 2 + 1] = d0[3];
    sc[groupID + 8][c_off + 8 + t * 2] = d1[2];
    sc[groupID + 8][c_off + 8 + t * 2 + 1] = d1[3];
  }
  __syncthreads();
#else
  __shared__ float sc[16][64];
  for (int ts = 0; ts < tile_m; ++ts) {
    const int r = tid & 63;
    const int half = tid >> 6;
    const int v_r = s_vrow[r];
    float acc = 0.0f;
    if (v_r >= 0) {
      const __half2* x2 = reinterpret_cast<const __half2*>(hidden + static_cast<std::size_t>(m0 + ts) * H);
      const uint4* rq = reinterpret_cast<const uint4*>(lm_q4 + static_cast<std::size_t>(v_r) * (nb << 5));
      for (int blk = half; blk < nb; blk += 2) {
        const uint4 u0 = rq[blk * 2 + 0], u1 = rq[blk * 2 + 1];
        const std::uint32_t ww[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
        __half2 sh = __float2half2_rn(0.0f);
        for (int w = 0; w < 8; ++w) {
          for (int j = 0; j < 4; ++j) sh = __hfma2(unpackRowByteQ4Half2(ww[w] >> (j * 8), sub_bias), x2[blk * 32 + w * 4 + j], sh);
        }
        acc += (__half2float(sh.x) + __half2float(sh.y)) * __half2float(lm_scales_h[static_cast<std::size_t>(v_r) * nb + blk]);
      }
    }
    __shared__ float s_tmp[2][64];
    s_tmp[half][r] = acc;
    __syncthreads();
    if (tid < 64) sc[ts][tid] = s_tmp[0][tid] + s_tmp[1][tid];
    __syncthreads();
  }
#endif

  const int out_elems = tile_m * 64;
  for (int idx = tid; idx < out_elems; idx += 128) {
    const int ts = idx >> 6;
    const int c = idx & 63;
    const int rv = s_vrow[c];
    if (rv >= 0) {
      const int m = m0 + ts;
      const int slot = lm_slots ? lm_slots[m] : 0;
      const std::uint32_t* pf = pen_bits + static_cast<std::size_t>(slot) * pen_words_per_slot;
      const std::int32_t* ex = extra_pen_counts ? (extra_pen_ids + extra_pen_offsets[m]) : nullptr;
      const int exc = extra_pen_counts ? extra_pen_counts[m] : 0;
      const float val = applyRepPenaltyBitset(sc[ts][c], rv, pf, ex, exc, rep_penalty);
      if (draft_check_toks && draft_logits_out && rv == draft_check_toks[m]) {
        draft_logits_out[m] = val;
      }
      sc[ts][c] = val;
    } else {
      sc[ts][c] = -INFINITY;
    }
  }
  __syncthreads();

  for (int ts = wid; ts < tile_m; ts += 4) {
    const int lane_col = tid & 31;
    const float v0 = sc[ts][lane_col];
    const float v1 = sc[ts][lane_col + 32];
    float bv = (v0 >= v1) ? v0 : v1;
    int bk = (v0 >= v1) ? (n0 + lane_col) : (n0 + lane_col + 32);
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
      const int ok = __shfl_xor_sync(0xFFFFFFFFu, bk, off);
      if (ov > bv || (ov == bv && ok < bk)) { bv = ov; bk = ok; }
    }
    const std::size_t out_off = static_cast<std::size_t>(m0 + ts) * gridDim.x + blockIdx.x;
    if (lane_col == 0) {
      stage_vals[out_off] = bv;
      stage_keys[out_off] = bk;
    }
    if (stage_sums) {
      float le = 0.0f;
      if (bv > -1e30f) {
        const float cutoff = bv - 10.0f;
        if (v0 > cutoff) le += __expf(v0 - bv);
        if (v1 > cutoff) le += __expf(v1 - bv);
      }
      for (int off = 16; off > 0; off >>= 1) le += __shfl_xor_sync(0xFFFFFFFFu, le, off);
      if (lane_col == 0) stage_sums[out_off] = le;
    }
  }
}

// High-throughput M_lm >= 17 Shortlist LM-Head GEMM + Argmax (BM=64, BN=64, 8 warps = 256 threads)
// Cuts LM-head DRAM reads by 4x at B=64 and B=128!
__global__ void shortlistLmHeadQ4Mma64x64ArgmaxKernel(
    const __half* __restrict__ hidden,
    const std::uint8_t* __restrict__ lm_q4,
    const __half* __restrict__ lm_scales_h,
    const std::int32_t* __restrict__ shortlist_ids,
    const std::uint32_t* __restrict__ pen_bits,
    const int* __restrict__ lm_slots,
    const std::int32_t* __restrict__ extra_pen_ids,
    const int* __restrict__ extra_pen_offsets,
    const int* __restrict__ extra_pen_counts,
    float rep_penalty,
    int M_lm,
    int count,
    int H,
    int pen_words_per_slot,
    const std::int32_t* __restrict__ draft_check_toks,
    float* __restrict__ draft_logits_out,
    float* __restrict__ stage_vals,
    int* __restrict__ stage_keys,
    float* __restrict__ stage_sums) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int n0 = blockIdx.x * 64;
  const int m0 = blockIdx.y * 64;
  const int tile_m = min(64, M_lm - m0);
  if (tile_m <= 0 || n0 >= count) return;

  const int tid = threadIdx.x; // 256 threads = 8 warps
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wm = wid >> 2; // 0..1
  const int wn = wid & 3;  // 0..3
  const int groupID = lane >> 2;
  const int t = lane & 3;
  const int nb = H >> 6;
  const std::uint32_t sub_u = 0x64086408u;
  const __half2 sub_bias = *reinterpret_cast<const __half2*>(&sub_u);

  __shared__ int s_vrow[64];
  if (tid < 64) {
    const int kr = n0 + tid;
    s_vrow[tid] = (kr < count) ? (shortlist_ids ? shortlist_ids[kr] : kr) : -1;
  }
  __syncthreads();

  __shared__ union {
    struct {
      __half sA[2][64][72];
      std::uint32_t sW_q4[2][64][8];
      __half sW_s[2][64];
    } gemm;
    float sc[64][64];
  } sm;

  auto loadStage = [&](int st, int blk) {
    const int k0 = blk << 6;
    for (int i = tid; i < 512; i += 256) {
      const int ts = i >> 3;
      const int c = (i & 7) << 3;
      uint4* dst = reinterpret_cast<uint4*>(&sm.gemm.sA[st][ts][c]);
      if (ts < tile_m) {
        const std::uint32_t smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(dst));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :: "r"(smem_addr), "l"(&hidden[static_cast<std::size_t>(m0 + ts) * H + k0 + c]));
      } else {
        *dst = make_uint4(0, 0, 0, 0);
      }
    }
    if (tid < 128) {
      const int r = tid >> 1;
      const int hb = tid & 1;
      const int v_r = s_vrow[r];
      uint4* wdst = reinterpret_cast<uint4*>(&sm.gemm.sW_q4[st][r][hb * 4]);
      if (v_r >= 0) {
        const std::uint32_t smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(wdst));
        const std::uint8_t* wsrc = lm_q4 + static_cast<std::size_t>(v_r) * (nb << 5) + (blk << 5) + (hb << 4);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(wsrc));
        if (hb == 0) sm.gemm.sW_s[st][r] = __ldg(&lm_scales_h[static_cast<std::size_t>(v_r) * nb + blk]);
      } else {
        *wdst = make_uint4(0, 0, 0, 0);
        if (hb == 0) sm.gemm.sW_s[st][r] = __float2half(0.0f);
      }
    }
    asm volatile("cp.async.commit_group;\n");
  };

  float d[2][2][4] = {};
  loadStage(0, 0);
  for (int blk = 0; blk < nb; ++blk) {
    if (blk + 1 < nb) {
      loadStage((blk + 1) & 1, blk + 1);
      asm volatile("cp.async.wait_group 1;\n");
    } else {
      asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();

    const int st = blk & 1;
    const int r_a = wn * 16 + groupID;
    const int r_b = r_a + 8;
    const __half sa = sm.gemm.sW_s[st][r_a], sb = sm.gemm.sW_s[st][r_b];
    const __half2 sha(sa, sa), shb(sb, sb);
    const int mr0 = wm * 32;
    const int mr1 = mr0 + 16;

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int k_base = ks << 4;
      const std::uint32_t a0_0 = *reinterpret_cast<const std::uint32_t*>(&sm.gemm.sA[st][mr0 + groupID][k_base + t * 2]);
      const std::uint32_t a0_1 = *reinterpret_cast<const std::uint32_t*>(&sm.gemm.sA[st][mr0 + groupID + 8][k_base + t * 2]);
      const std::uint32_t a0_2 = *reinterpret_cast<const std::uint32_t*>(&sm.gemm.sA[st][mr0 + groupID][k_base + 8 + t * 2]);
      const std::uint32_t a0_3 = *reinterpret_cast<const std::uint32_t*>(&sm.gemm.sA[st][mr0 + groupID + 8][k_base + 8 + t * 2]);
      const std::uint32_t a1_0 = *reinterpret_cast<const std::uint32_t*>(&sm.gemm.sA[st][mr1 + groupID][k_base + t * 2]);
      const std::uint32_t a1_1 = *reinterpret_cast<const std::uint32_t*>(&sm.gemm.sA[st][mr1 + groupID + 8][k_base + t * 2]);
      const std::uint32_t a1_2 = *reinterpret_cast<const std::uint32_t*>(&sm.gemm.sA[st][mr1 + groupID][k_base + 8 + t * 2]);
      const std::uint32_t a1_3 = *reinterpret_cast<const std::uint32_t*>(&sm.gemm.sA[st][mr1 + groupID + 8][k_base + 8 + t * 2]);

      const std::uint32_t pa0 = sm.gemm.sW_q4[st][r_a][ks * 2 + 0];
      const std::uint32_t pa1 = sm.gemm.sW_q4[st][r_a][ks * 2 + 1];
      const std::uint32_t pb0 = sm.gemm.sW_q4[st][r_b][ks * 2 + 0];
      const std::uint32_t pb1 = sm.gemm.sW_q4[st][r_b][ks * 2 + 1];

      __half2 b0a = __hmul2(unpackRowByteQ4Half2(pa0 >> (t * 8), sub_bias), sha);
      __half2 b0b = __hmul2(unpackRowByteQ4Half2(pa1 >> (t * 8), sub_bias), sha);
      __half2 b1a = __hmul2(unpackRowByteQ4Half2(pb0 >> (t * 8), sub_bias), shb);
      __half2 b1b = __hmul2(unpackRowByteQ4Half2(pb1 >> (t * 8), sub_bias), shb);
      const std::uint32_t rb0a = *reinterpret_cast<std::uint32_t*>(&b0a);
      const std::uint32_t rb0b = *reinterpret_cast<std::uint32_t*>(&b0b);
      const std::uint32_t rb1a = *reinterpret_cast<std::uint32_t*>(&b1a);
      const std::uint32_t rb1b = *reinterpret_cast<std::uint32_t*>(&b1b);

      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                   : "+f"(d[0][0][0]),"+f"(d[0][0][1]),"+f"(d[0][0][2]),"+f"(d[0][0][3])
                   : "r"(a0_0),"r"(a0_1),"r"(a0_2),"r"(a0_3),"r"(rb0a),"r"(rb0b));
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                   : "+f"(d[0][1][0]),"+f"(d[0][1][1]),"+f"(d[0][1][2]),"+f"(d[0][1][3])
                   : "r"(a0_0),"r"(a0_1),"r"(a0_2),"r"(a0_3),"r"(rb1a),"r"(rb1b));
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                   : "+f"(d[1][0][0]),"+f"(d[1][0][1]),"+f"(d[1][0][2]),"+f"(d[1][0][3])
                   : "r"(a1_0),"r"(a1_1),"r"(a1_2),"r"(a1_3),"r"(rb0a),"r"(rb0b));
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                   : "+f"(d[1][1][0]),"+f"(d[1][1][1]),"+f"(d[1][1][2]),"+f"(d[1][1][3])
                   : "r"(a1_0),"r"(a1_1),"r"(a1_2),"r"(a1_3),"r"(rb1a),"r"(rb1b));
    }
    __syncthreads();
  }

  const int c_off = wn * 16;
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int lr0 = wm * 32 + mi * 16 + groupID;
    const int lr1 = lr0 + 8;
    if (lr0 < tile_m) {
      sm.sc[lr0][c_off + t * 2] = d[mi][0][0];
      sm.sc[lr0][c_off + t * 2 + 1] = d[mi][0][1];
      sm.sc[lr0][c_off + 8 + t * 2] = d[mi][1][0];
      sm.sc[lr0][c_off + 8 + t * 2 + 1] = d[mi][1][1];
    }
    if (lr1 < tile_m) {
      sm.sc[lr1][c_off + t * 2] = d[mi][0][2];
      sm.sc[lr1][c_off + t * 2 + 1] = d[mi][0][3];
      sm.sc[lr1][c_off + 8 + t * 2] = d[mi][1][2];
      sm.sc[lr1][c_off + 8 + t * 2 + 1] = d[mi][1][3];
    }
  }
  __syncthreads();

  const int out_elems = tile_m * 64;
  for (int idx = tid; idx < out_elems; idx += 256) {
    const int ts = idx >> 6;
    const int c = idx & 63;
    const int rv = s_vrow[c];
    if (rv >= 0) {
      const int m = m0 + ts;
      const int slot = lm_slots ? lm_slots[m] : 0;
      const std::uint32_t* pf = pen_bits + static_cast<std::size_t>(slot) * pen_words_per_slot;
      const std::int32_t* ex = extra_pen_counts ? (extra_pen_ids + extra_pen_offsets[m]) : nullptr;
      const int exc = extra_pen_counts ? extra_pen_counts[m] : 0;
      const float val = applyRepPenaltyBitset(sm.sc[ts][c], rv, pf, ex, exc, rep_penalty);
      if (draft_check_toks && draft_logits_out && rv == draft_check_toks[m]) {
        draft_logits_out[m] = val;
      }
      sm.sc[ts][c] = val;
    } else {
      sm.sc[ts][c] = -INFINITY;
    }
  }
  __syncthreads();

  for (int ts = wid; ts < tile_m; ts += 8) {
    const int lane_col = tid & 31;
    const float v0 = sm.sc[ts][lane_col];
    const float v1 = sm.sc[ts][lane_col + 32];
    float bv = (v0 >= v1) ? v0 : v1;
    int bk = (v0 >= v1) ? (n0 + lane_col) : (n0 + lane_col + 32);
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
      const int ok = __shfl_xor_sync(0xFFFFFFFFu, bk, off);
      if (ov > bv || (ov == bv && ok < bk)) { bv = ov; bk = ok; }
    }
    const std::size_t out_off = static_cast<std::size_t>(m0 + ts) * gridDim.x + blockIdx.x;
    if (lane_col == 0) {
      stage_vals[out_off] = bv;
      stage_keys[out_off] = bk;
    }
    if (stage_sums) {
      float le = 0.0f;
      if (bv > -1e30f) {
        const float cutoff = bv - 10.0f;
        if (v0 > cutoff) le += __expf(v0 - bv);
        if (v1 > cutoff) le += __expf(v1 - bv);
      }
      for (int off = 16; off > 0; off >>= 1) le += __shfl_xor_sync(0xFFFFFFFFu, le, off);
      if (lane_col == 0) stage_sums[out_off] = le;
    }
  }
#else
  (void)hidden; (void)lm_q4; (void)lm_scales_h; (void)shortlist_ids; (void)pen_bits;
  (void)lm_slots; (void)extra_pen_ids; (void)extra_pen_offsets; (void)extra_pen_counts;
  (void)rep_penalty; (void)M_lm; (void)count; (void)H; (void)pen_words_per_slot;
  (void)draft_check_toks; (void)draft_logits_out; (void)stage_vals; (void)stage_keys; (void)stage_sums;
#endif
}

__global__ void argmaxStage2Kernel(
    const float* __restrict__ stage_vals,
    const int* __restrict__ stage_keys,
    const float* __restrict__ stage_sums,
    const std::int32_t* __restrict__ shortlist_ids,
    int nchunks,
    int M,
    std::int32_t* __restrict__ out_tokens,
    float* __restrict__ out_best_logits,
    float* __restrict__ out_max_probs) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  if (m >= M) return;
  const float* sv = stage_vals + static_cast<std::size_t>(m) * nchunks;
  const int* sk = stage_keys + static_cast<std::size_t>(m) * nchunks;
  const float* ss = stage_sums ? (stage_sums + static_cast<std::size_t>(m) * nchunks) : nullptr;

  float best_v = -INFINITY;
  int best_k = INT_MAX;
  float sum_e = 0.0f;
  for (int i = tid; i < nchunks; i += blockDim.x) {
    const float val = sv[i];
    const int key = sk[i];
    const float ls = ss ? ss[i] : 0.0f;
    if (val > best_v || (val == best_v && key < best_k)) {
      if (ss) sum_e = (sum_e > 0.0f ? sum_e * __expf(best_v - val) : 0.0f) + ls;
      best_v = val;
      best_k = key;
    } else if (ss && ls > 0.0f) {
      sum_e += ls * __expf(val - best_v);
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
    const int ok = __shfl_down_sync(0xFFFFFFFFu, best_k, off);
    const float oe = __shfl_down_sync(0xFFFFFFFFu, sum_e, off);
    if (ov > best_v || (ov == best_v && ok < best_k)) {
      if (ss) sum_e = (sum_e > 0.0f ? sum_e * __expf(best_v - ov) : 0.0f) + oe;
      best_v = ov;
      best_k = ok;
    } else if (ss && oe > 0.0f) {
      sum_e += oe * __expf(ov - best_v);
    }
  }
  __shared__ float s_vals[8];
  __shared__ int s_keys[8];
  __shared__ float s_sums[8];
  const int wid = tid >> 5, lane = tid & 31;
  if (lane == 0) { s_vals[wid] = best_v; s_keys[wid] = best_k; s_sums[wid] = sum_e; }
  __syncthreads();
  if (tid == 0) {
    float fv = s_vals[0];
    int fk = s_keys[0];
    float fsum = s_sums[0];
    for (int w = 1; w < (blockDim.x >> 5); ++w) {
      const float ov = s_vals[w];
      const int ok = s_keys[w];
      const float oe = s_sums[w];
      if (ov > fv || (ov == fv && ok < fk)) {
        if (ss) fsum = (fsum > 0.0f ? fsum * __expf(fv - ov) : 0.0f) + oe;
        fv = ov;
        fk = ok;
      } else if (ss && oe > 0.0f) {
        fsum += oe * __expf(ov - fv);
      }
    }
    out_tokens[m] = shortlist_ids ? shortlist_ids[fk] : fk;
    if (out_best_logits) out_best_logits[m] = fv;
    if (out_max_probs) out_max_probs[m] = (fsum > 0.0f) ? (1.0f / fsum) : 0.0f;
  }
}

// Un-repacked fallback MoE kernels (used only if host-mapped !moe_in_vram_ or Q2_G16)
template <int Bits, bool Fp16Scales, bool FusedGu, bool IsQ2G16 = false>
__global__ void moeGroupedGateUpSwigluFallbackKernel(
    const __half* __restrict__ hidden,
    const std::uint8_t* __restrict__ layer_base,
    std::size_t expert_stride,
    std::size_t gate_q_bytes,
    std::size_t gate_bytes,
    std::size_t up_q_bytes,
    const int* __restrict__ tile_exp,
    const int* __restrict__ tile_m0,
    const int* __restrict__ tile_cnt,
    const int* __restrict__ num_tiles,
    const int* __restrict__ sorted_tok,
    int H,
    int moe_i,
    __half* __restrict__ moe_act_h) {
  const int t = blockIdx.y;
  if (t >= *num_tiles) return;
  const int r0 = blockIdx.x * 32;
  if (r0 >= moe_i) return;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int row_sub = lane >> 2, b_sub = lane & 3;
  const int e = tile_exp[t], m0 = tile_m0[t], cnt = tile_cnt[t], nb = H >> 6;
  const std::uint8_t* e_base = layer_base + static_cast<std::size_t>(e) * expert_stride;
  const std::uint8_t* g_q = e_base;
  const void* g_s = e_base + gate_q_bytes;
  const std::uint8_t* u_q = FusedGu ? e_base : (e_base + gate_bytes);
  const void* u_s = FusedGu ? (e_base + gate_q_bytes) : (e_base + gate_bytes + up_q_bytes);
  const int local_r = r0 + wid * 8 + row_sub;
  const bool valid = (local_r < moe_i);
  const int u_row = FusedGu ? (moe_i + local_r) : local_r;
  const std::size_t bpb = IsQ2G16 ? 20 : ((Bits == 4) ? 32 : 16);
  __shared__ float sx[3][264];
  auto rdSc = [&](const void* s, std::size_t idx) -> float {
    if constexpr (Fp16Scales) return __half2float(reinterpret_cast<const __half*>(s)[idx]);
    else return reinterpret_cast<const float*>(s)[idx];
  };
  for (int sub0 = 0; sub0 < cnt; sub0 += 3) {
    const int small_cnt = min(3, cnt - sub0);
    float ag[3] = {}, au[3] = {};
    for (int b0 = 0; b0 < nb; b0 += 4) {
      const int chunk_b = min(4, nb - b0);
      const int total_k = small_cnt * chunk_b * 64;
      for (int idx = tid; idx < total_k; idx += 128) {
        const int ts = idx / (chunk_b * 64);
        const int kk = idx % (chunk_b * 64);
        sx[ts][kk] = __half2float(hidden[static_cast<std::size_t>(sorted_tok[m0 + sub0 + ts]) * H + (b0 << 6) + kk]);
      }
      __syncthreads();
      if (valid && b_sub < chunk_b) {
        const int gb = b0 + b_sub;
        const float gs = rdSc(g_s, static_cast<std::size_t>(local_r) * nb + gb);
        const float us = rdSc(u_s, static_cast<std::size_t>(u_row) * nb + gb);
        const int k_base = b_sub << 6;
        if constexpr (Bits == 4) {
          const std::uint32_t* gq = reinterpret_cast<const std::uint32_t*>(g_q + static_cast<std::size_t>(local_r) * nb * bpb + gb * bpb);
          const std::uint32_t* uq = reinterpret_cast<const std::uint32_t*>(u_q + static_cast<std::size_t>(u_row) * nb * bpb + gb * bpb);
          for (int w = 0; w < 8; ++w) {
            const std::uint32_t pg = gq[w], pu = uq[w];
            for (int j = 0; j < 8; ++j) {
              const float wg = static_cast<float>(static_cast<int>((pg >> (4 * j)) & 0x0Fu) - 8) * gs;
              const float wu = static_cast<float>(static_cast<int>((pu >> (4 * j)) & 0x0Fu) - 8) * us;
              for (int ts = 0; ts < small_cnt; ++ts) { ag[ts] += wg * sx[ts][k_base + w * 8 + j]; au[ts] += wu * sx[ts][k_base + w * 8 + j]; }
            }
          }
        } else {
          const std::uint8_t* gp = g_q + static_cast<std::size_t>(local_r) * nb * bpb + gb * bpb;
          const std::uint8_t* up = u_q + static_cast<std::size_t>(u_row) * nb * bpb + gb * bpb;
          const std::uint32_t* gq = reinterpret_cast<const std::uint32_t*>(gp);
          const std::uint32_t* uq = reinterpret_cast<const std::uint32_t*>(up);
          const auto* g_sub = reinterpret_cast<const std::int8_t*>(gp + 16);
          const auto* u_sub = reinterpret_cast<const std::int8_t*>(up + 16);
          for (int w = 0; w < 4; ++w) {
            const std::uint32_t pg = gq[w], pu = uq[w];
            const float eff_gs = IsQ2G16 ? (gs * static_cast<float>(g_sub[w])) : gs;
            const float eff_us = IsQ2G16 ? (us * static_cast<float>(u_sub[w])) : us;
            for (int j = 0; j < 16; ++j) {
              const float wg = static_cast<float>(static_cast<int>((pg >> (2 * j)) & 0x03u) - 2) * eff_gs;
              const float wu = static_cast<float>(static_cast<int>((pu >> (2 * j)) & 0x03u) - 2) * eff_us;
              for (int ts = 0; ts < small_cnt; ++ts) { ag[ts] += wg * sx[ts][k_base + w * 16 + j]; au[ts] += wu * sx[ts][k_base + w * 16 + j]; }
            }
          }
        }
      }
      __syncthreads();
    }
    for (int ts = 0; ts < small_cnt; ++ts) {
      float g = ag[ts], u = au[ts];
      g += __shfl_xor_sync(0xFFFFFFFFu, g, 2); g += __shfl_xor_sync(0xFFFFFFFFu, g, 1);
      u += __shfl_xor_sync(0xFFFFFFFFu, u, 2); u += __shfl_xor_sync(0xFFFFFFFFu, u, 1);
      if (valid && b_sub == 0) moe_act_h[static_cast<std::size_t>(m0 + sub0 + ts) * moe_i + local_r] = __float2half(fastSilu(g) * u);
    }
  }
}

template <int Bits, bool Fp16Scales, bool IsQ2G16 = false>
__global__ void moeGroupedDownAccumFallbackKernel(
    const __half* __restrict__ moe_act_h,
    const std::uint8_t* __restrict__ layer_base,
    std::size_t expert_stride,
    std::size_t down_off,
    std::size_t down_q_bytes,
    const int* __restrict__ tile_exp,
    const int* __restrict__ tile_m0,
    const int* __restrict__ tile_cnt,
    const int* __restrict__ num_tiles,
    const int* __restrict__ sorted_tok,
    const float* __restrict__ sorted_w,
    int H,
    int moe_i,
    float* __restrict__ branch_out) {
  const int t = blockIdx.y;
  if (t >= *num_tiles) return;
  const int r0 = blockIdx.x * 64;
  if (r0 >= H) return;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int row_sub = lane >> 2, b_sub = lane & 3;
  const int e = tile_exp[t], m0 = tile_m0[t], cnt = tile_cnt[t], nb = moe_i >> 6;
  const std::uint8_t* d_base = layer_base + static_cast<std::size_t>(e) * expert_stride + down_off;
  const void* d_s = d_base + down_q_bytes;
  const std::size_t bpb = IsQ2G16 ? 20 : ((Bits == 4) ? 32 : 16);
  const int row_a = r0 + wid * 8 + row_sub, row_b = row_a + 32;
  __shared__ float sx[3][264];
  auto rdSc = [&](const void* s, std::size_t idx) -> float {
    if constexpr (Fp16Scales) return __half2float(reinterpret_cast<const __half*>(s)[idx]);
    else return reinterpret_cast<const float*>(s)[idx];
  };
  for (int sub0 = 0; sub0 < cnt; sub0 += 3) {
    const int small_cnt = min(3, cnt - sub0);
    float acc0[3] = {}, acc1[3] = {};
    for (int b0 = 0; b0 < nb; b0 += 4) {
      const int chunk_b = min(4, nb - b0);
      const int total_k = small_cnt * chunk_b * 64;
      for (int idx = tid; idx < total_k; idx += 128) {
        const int ts = idx / (chunk_b * 64);
        const int kk = idx % (chunk_b * 64);
        sx[ts][kk] = __half2float(moe_act_h[static_cast<std::size_t>(m0 + sub0 + ts) * moe_i + (b0 << 6) + kk]);
      }
      __syncthreads();
      if (b_sub < chunk_b) {
        const int gb = b0 + b_sub, k_base = b_sub << 6;
        auto accumRow = [&](int rr, float* out_acc) {
          if (rr >= H) return;
          const float sc = rdSc(d_s, static_cast<std::size_t>(rr) * nb + gb);
          if constexpr (Bits == 4) {
            const std::uint32_t* rq = reinterpret_cast<const std::uint32_t*>(d_base + static_cast<std::size_t>(rr) * nb * bpb + gb * bpb);
            for (int w = 0; w < 8; ++w) {
              const std::uint32_t pk = rq[w];
              for (int j = 0; j < 8; ++j) {
                const float wv = static_cast<float>(static_cast<int>((pk >> (4 * j)) & 0x0Fu) - 8) * sc;
                for (int ts = 0; ts < small_cnt; ++ts) out_acc[ts] += wv * sx[ts][k_base + w * 8 + j];
              }
            }
          } else {
            const std::uint8_t* rp = d_base + static_cast<std::size_t>(rr) * nb * bpb + gb * bpb;
            const std::uint32_t* rq = reinterpret_cast<const std::uint32_t*>(rp);
            const auto* d_sub = reinterpret_cast<const std::int8_t*>(rp + 16);
            for (int w = 0; w < 4; ++w) {
              const std::uint32_t pk = rq[w];
              const float eff_sc = IsQ2G16 ? (sc * static_cast<float>(d_sub[w])) : sc;
              for (int j = 0; j < 16; ++j) {
                const float wv = static_cast<float>(static_cast<int>((pk >> (2 * j)) & 0x03u) - 2) * eff_sc;
                for (int ts = 0; ts < small_cnt; ++ts) out_acc[ts] += wv * sx[ts][k_base + w * 16 + j];
              }
            }
          }
        };
        accumRow(row_a, acc0); accumRow(row_b, acc1);
      }
      __syncthreads();
    }
    for (int ts = 0; ts < small_cnt; ++ts) {
      float v0 = acc0[ts], v1 = acc1[ts];
      v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 2); v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 1);
      v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 2); v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 1);
      if (b_sub == 0) {
        const int tok = sorted_tok[m0 + sub0 + ts]; const float w = sorted_w[m0 + sub0 + ts];
        if (row_a < H) atomicAdd(&branch_out[static_cast<std::size_t>(tok) * H + row_a], v0 * w);
        if (row_b < H) atomicAdd(&branch_out[static_cast<std::size_t>(tok) * H + row_b], v1 * w);
      }
    }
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

enum class DenseQuantKind { Q4, Q3, Q2, Q2G16 };

struct DeviceMatrix {
  DenseQuantKind kind = DenseQuantKind::Q4;
  uint4* q4 = nullptr;
  uint2* q2 = nullptr;
  __half* s = nullptr;
};

struct DeviceLayer {
  __half* ln1 = nullptr;
  __half* ln2 = nullptr;
  __half* qn = nullptr;
  __half* kn = nullptr;
  DeviceMatrix qkv;
  __half* qkv_bias = nullptr;
  DeviceMatrix o;
  DeviceMatrix gu;
  DeviceMatrix d;
  int inter = 0;
  bool is_moe = false;
  __half* router_w = nullptr;
  __half* router_bias = nullptr;
  const std::uint8_t* d_moe_layer = nullptr;
};

struct CudaPrefixEntry {
  std::uint64_t hash = 0;
  std::vector<std::int32_t> prefixIds;
  int plen = 0;
  void* d_k = nullptr;
  void* d_v = nullptr;
  __half* d_k_s = nullptr;
  __half* d_v_s = nullptr;
  ~CudaPrefixEntry() {
    if (d_k) cudaFree(d_k);
    if (d_v) cudaFree(d_v);
    if (d_k_s) cudaFree(d_k_s);
    if (d_v_s) cudaFree(d_v_s);
  }
  CudaPrefixEntry() = default;
  CudaPrefixEntry(CudaPrefixEntry&& o) noexcept
      : hash(o.hash), prefixIds(std::move(o.prefixIds)), plen(o.plen),
        d_k(o.d_k), d_v(o.d_v), d_k_s(o.d_k_s), d_v_s(o.d_v_s) {
    o.d_k = nullptr;
    o.d_v = nullptr;
    o.d_k_s = nullptr;
    o.d_v_s = nullptr;
    o.plen = 0;
  }
  CudaPrefixEntry(const CudaPrefixEntry&) = delete;
  CudaPrefixEntry& operator=(const CudaPrefixEntry&) = delete;
};

struct CudaGraphKey {
  int kind; // 0 = full step same_sl, 1 = transformer only, 2 = full step mixed_sl
  int M;
  int M_lm;
  int count;
  int num_splits;
  std::uintptr_t d_sl;
  bool do_rep;
  bool moe_pruned;
  bool need_probs = false;
  bool operator==(const CudaGraphKey& o) const noexcept {
    return kind == o.kind && M == o.M && M_lm == o.M_lm && count == o.count &&
           num_splits == o.num_splits && d_sl == o.d_sl && do_rep == o.do_rep &&
           moe_pruned == o.moe_pruned && need_probs == o.need_probs;
  }
};

struct CudaGraphKeyHash {
  std::size_t operator()(const CudaGraphKey& k) const noexcept {
    std::size_t h = static_cast<std::size_t>(k.kind) * 14695981039346656037ULL;
    h ^= static_cast<std::size_t>(k.M) * 1099511628211ULL;
    h ^= static_cast<std::size_t>(k.M_lm) * 2654435761ULL;
    h ^= static_cast<std::size_t>(k.count) << 16;
    h ^= static_cast<std::size_t>(k.num_splits) << 3;
    h ^= static_cast<std::size_t>(k.d_sl);
    h ^= (k.do_rep ? 1ULL : 0ULL) | (k.moe_pruned ? 2ULL : 0ULL) | (k.need_probs ? 4ULL : 0ULL);
    return h;
  }
};

inline std::size_t alignUp64(std::size_t v) noexcept { return (v + 63) & ~std::size_t(63); }

inline int bucketM(int M) noexcept {
  static constexpr int kBuckets[] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128};
  for (int b : kBuckets) {
    if (M <= b) return b;
  }
  return M;
}

class CudaLlmEngine {
 public:
  explicit CudaLlmEngine(const std::string& modelDir) {
    CUDA_CHECK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    device_name_ = prop.name;
    sm_count_ = prop.multiProcessorCount;
    use_mma_ = (prop.major >= 8);
    const int sm_ver = prop.major * 10 + prop.minor;
    use_fp8_kv_ = (sm_ver >= 89);
    if (const char* raw = std::getenv("MTRAN_CUDA_FP8_KV")) {
      if (raw[0] == '0' || raw[0] == 'f' || raw[0] == 'F' || raw[0] == 'n' || raw[0] == 'N') {
        use_fp8_kv_ = false;
      } else if (raw[0] == '1' || raw[0] == 't' || raw[0] == 'T' || raw[0] == 'y' || raw[0] == 'Y') {
        use_fp8_kv_ = (sm_ver >= 89);
      }
    }
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));

    // Reserve portion of L2 for persisting KV cache & hot activations on L2 >= 16MB GPUs (RTX 5060 / Thor)
    if (prop.l2CacheSize >= 16 * 1024 * 1024) {
      cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, std::min<std::size_t>(prop.l2CacheSize / 2, 16ULL * 1024 * 1024));
    } else {
      cudaGetLastError();
    }

    const std::string dir = resolveModelDir(modelDir);
    manifest_ = loadManifest(dir);
    cfg_ = manifest_.config;
    const bool moe_arch = isMoeArch(cfg_.arch) || cfg_.numExperts > 0;
    if (cfg_.arch != "hunyuan-dense" && !moe_arch) {
      throw std::runtime_error("cuda_llm unsupported arch=" + cfg_.arch);
    }
    mapped_.open(dir + "/model.onnx.data");

    auto getHostSlice = [&](const std::string& name, const TensorSlice** out_ts = nullptr) -> const std::uint8_t* {
      auto it = manifest_.tensors.find(name);
      if (it == manifest_.tensors.end()) throw std::runtime_error("Missing tensor in manifest: " + name);
      if (out_ts) *out_ts = &it->second;
      return mapped_.slicePtr(it->second, name);
    };
    auto getOptHostSlice = [&](const std::string& name, const TensorSlice** out_ts = nullptr) -> const std::uint8_t* {
      auto it = manifest_.tensors.find(name);
      if (it == manifest_.tensors.end()) return nullptr;
      if (out_ts) *out_ts = &it->second;
      return mapped_.slicePtr(it->second, name);
    };

    // 1) Upload compact misc tensors (emb/lm_head, scales, norms, RoPE caches, router) deduplicated by file offset.
    struct MiscCopyJob {
      const std::uint8_t* src = nullptr;
      std::size_t bytes = 0;
      std::size_t dst_off = 0;
      bool convert_f32_to_f16 = false;
    };
    std::vector<MiscCopyJob> misc_jobs;
    std::unordered_map<std::uint64_t, std::size_t> misc_off_map;
    std::size_t misc_total_bytes = 0;
    std::size_t max_misc_f32_elems = 0;
    auto allocMiscSlice = [&](const std::string& name, bool as_half, bool required) -> std::size_t {
      const TensorSlice* ts = nullptr;
      const std::uint8_t* ptr = required ? getHostSlice(name, &ts) : getOptHostSlice(name, &ts);
      if (!ptr || !ts) return static_cast<std::size_t>(-1);
      auto mit = misc_off_map.find(ts->offset);
      if (mit != misc_off_map.end()) return mit->second;
      const bool conv = as_half && (ts->dtype != "float16");
      const std::size_t dst_off = misc_total_bytes;
      misc_off_map[ts->offset] = dst_off;
      misc_jobs.push_back(MiscCopyJob{ptr, static_cast<std::size_t>(ts->length), dst_off, conv});
      if (conv) max_misc_f32_elems = std::max(max_misc_f32_elems, static_cast<std::size_t>(ts->length) / sizeof(float));
      misc_total_bytes += alignUp64(static_cast<std::size_t>(ts->length));
      return dst_off;
    };

    const std::size_t off_emb_q4 = allocMiscSlice("emb_q4", false, true);
    const std::size_t off_emb_s = allocMiscSlice("emb_scales", true, true);
    const std::size_t off_cos = allocMiscSlice("cos_cache", true, true);
    const std::size_t off_sin = allocMiscSlice("sin_cache", true, true);
    const std::size_t off_final_ln = allocMiscSlice("final_ln", true, true);
    const std::size_t off_lm_q4 = allocMiscSlice("lm_head_q4", false, true);
    const std::size_t off_lm_s = allocMiscSlice("lm_head_scales", true, true);

    // 2) Resolve per-layer quant format + sizes and plan repacked arena + misc weights.
    auto detectDenseKind = [](const TensorSlice* ts, const std::string& qname, int rows, int cols) -> DenseQuantKind {
      if (ts && !ts->qformat.empty()) {
        if (ts->qformat == "q2_g16" || ts->qformat == "Q2_G16") return DenseQuantKind::Q2G16;
        if (ts->qformat.rfind("q2", 0) == 0 || ts->qformat.rfind("Q2", 0) == 0) return DenseQuantKind::Q2;
        if (ts->qformat.rfind("q3", 0) == 0 || ts->qformat.rfind("Q3", 0) == 0) return DenseQuantKind::Q3;
        if (ts->qformat.rfind("q4", 0) == 0 || ts->qformat.rfind("Q4", 0) == 0) return DenseQuantKind::Q4;
      }
      if (ts && rows > 0 && cols >= 64) {
        const std::size_t nb = static_cast<std::size_t>(cols) >> 6;
        if (ts->length == static_cast<std::size_t>(rows) * nb * 20) return DenseQuantKind::Q2G16;
        if (ts->length == static_cast<std::size_t>(rows) * nb * 16) return DenseQuantKind::Q2;
        if (ts->length == static_cast<std::size_t>(rows) * nb * 24) return DenseQuantKind::Q3;
        if (ts->length == static_cast<std::size_t>(rows) * nb * 32) return DenseQuantKind::Q4;
      }
      if (qname.size() >= 7 && qname.compare(qname.size() - 7, 7, "_q2_g16") == 0) return DenseQuantKind::Q2G16;
      if (qname.size() >= 3 && qname.compare(qname.size() - 3, 3, "_q2") == 0) return DenseQuantKind::Q2;
      if (qname.size() >= 3 && qname.compare(qname.size() - 3, 3, "_q3") == 0) return DenseQuantKind::Q3;
      return DenseQuantKind::Q4;
    };

    struct RawDenseRef {
      DenseQuantKind kind = DenseQuantKind::Q4;
      const std::uint8_t* host_q = nullptr;
      std::size_t raw_q_bytes = 0;
      const std::uint8_t* host_s = nullptr;
      std::size_t raw_s_bytes = 0;
      bool fp16_scales = false;
      int N = 0;
      int K = 0;
      std::size_t dst_q_off = 0;
      std::size_t dst_s_off = 0;
    };
    struct LayerMiscOffs {
      std::size_t ln1, ln2, qn, kn, qkv_bias, router_w, router_bias;
      RawDenseRef qkv, o, gu, d;
    };

    // Load experts.mtran.bin metadata if MoE.
    if (moe_arch && std::filesystem::exists(dir + "/experts.mtran.bin")) {
      moe_mapped_.open(dir + "/experts.mtran.bin");
      if (moe_mapped_.size() < sizeof(CudaMoeHeader)) throw std::runtime_error("Invalid experts.mtran.bin size");
      std::memcpy(&moe_hdr_, moe_mapped_.data(), sizeof(CudaMoeHeader));
      if (std::memcmp(moe_hdr_.magic, "MTMOE001", 8) != 0 || moe_hdr_.version != 1) {
        throw std::runtime_error("Invalid MTMOE001 header");
      }
      moe_fp16_scales_ = (moe_hdr_.flags & 1u) != 0;
      moe_fused_gu_ = (moe_hdr_.flags & 2u) != 0;
      moe_is_q2_g16_ = (moe_hdr_.bits == 2 && (moe_hdr_.flags & 4u) != 0);
      const std::size_t bpb = moe_is_q2_g16_ ? 20 : (moe_hdr_.bits == 4 ? 32 : 16);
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
#ifdef __linux__
      if (prop.integrated) {
        if (FILE* mf = std::fopen("/proc/meminfo", "r")) {
          char line[256];
          while (std::fgets(line, sizeof(line), mf)) {
            unsigned long long kb = 0;
            if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
              free_mem = std::max<std::size_t>(free_mem, static_cast<std::size_t>(kb) * 1024ULL);
              break;
            }
          }
          std::fclose(mf);
        }
      }
#endif
      const std::size_t headroom = 2ULL * 1024 * 1024 * 1024;
      if (free_mem >= total_moe_bytes + headroom && moe_mapped_.size() <= free_mem - headroom) {
        if (cudaMalloc(&d_moe_all_, moe_mapped_.size()) == cudaSuccess) {
          moe_in_vram_ = true;
          CUDA_CHECK(cudaMemcpyAsync(d_moe_all_, moe_mapped_.data(), moe_mapped_.size(), cudaMemcpyHostToDevice, stream_));
        } else {
          cudaGetLastError();
          d_moe_all_ = nullptr;
        }
      }
      if (!moe_in_vram_) {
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

    const int H = cfg_.hiddenSize;
    const int q_dim = cfg_.numAttentionHeads * cfg_.headDim;
    const int kv_dim = cfg_.numKeyValueHeads * cfg_.headDim;
    const int qkv_dim = q_dim + 2 * kv_dim;

    layers_.resize(cfg_.numHiddenLayers);
    std::vector<LayerMiscOffs> layer_plans(cfg_.numHiddenLayers);
    std::size_t arena_bytes = 0;
    std::size_t max_raw_mat_stage = 0;
    max_inter_ = cfg_.intermediateSize;

    auto planDenseMat = [&](const std::string& prefix, const std::string& op, int rows, int cols,
                            int* out_infer_rows = nullptr) -> RawDenseRef {
      RawDenseRef ref;
      const TensorSlice* qts = nullptr;
      std::string qname = prefix + op + "_q4";
      ref.host_q = getOptHostSlice(qname, &qts);
      if (!ref.host_q) { qname = prefix + op + "_q3"; ref.host_q = getOptHostSlice(qname, &qts); }
      if (!ref.host_q) { qname = prefix + op + "_q2"; ref.host_q = getOptHostSlice(qname, &qts); }
      if (!ref.host_q) { qname = prefix + op + "_q2_g16"; ref.host_q = getOptHostSlice(qname, &qts); }
      if (!ref.host_q || !qts) {
        throw std::runtime_error("Missing quantized weight tensor in manifest: " + prefix + op);
      }
      const int eff_rows = (out_infer_rows && !qts->dims.empty())
          ? static_cast<int>(qts->dims[0])
          : rows;
      if (out_infer_rows) *out_infer_rows = eff_rows;
      const TensorSlice* sts = nullptr;
      ref.host_s = getHostSlice(prefix + op + "_scales", &sts);
      ref.raw_q_bytes = static_cast<std::size_t>(qts->length);
      ref.raw_s_bytes = static_cast<std::size_t>(sts->length);
      ref.fp16_scales = (sts->dtype == "float16");
      ref.kind = detectDenseKind(qts, qname, eff_rows, cols);
      ref.N = eff_rows;
      ref.K = cols;

      const int nb = cols >> 6;
      const int n_tiles = (eff_rows + 15) >> 4;
      const bool is_q2_fam = (ref.kind == DenseQuantKind::Q2 || ref.kind == DenseQuantKind::Q2G16);
      const std::size_t rep_q_bytes = static_cast<std::size_t>(n_tiles) * nb * 32 *
                                      (is_q2_fam ? sizeof(uint2) : sizeof(uint4));
      const std::size_t rep_s_bytes = static_cast<std::size_t>(n_tiles) * nb *
                                      (is_q2_fam ? 64 : 16) * sizeof(__half);
      ref.dst_q_off = arena_bytes;
      arena_bytes += alignUp64(rep_q_bytes);
      ref.dst_s_off = arena_bytes;
      arena_bytes += alignUp64(rep_s_bytes);
      max_raw_mat_stage = std::max(max_raw_mat_stage, alignUp64(ref.raw_q_bytes) + alignUp64(ref.raw_s_bytes));
      return ref;
    };

    for (int i = 0; i < cfg_.numHiddenLayers; ++i) {
      const std::string p = "l" + std::to_string(i) + "_";
      auto& lp = layer_plans[i];
      auto& ly = layers_[i];
      lp.ln1 = allocMiscSlice(p + "ln1", true, true);
      lp.ln2 = allocMiscSlice(p + "ln2", true, true);
      lp.qn = allocMiscSlice(p + "qn", true, true);
      lp.kn = allocMiscSlice(p + "kn", true, true);
      lp.qkv_bias = allocMiscSlice(p + "qkv_bias", true, false);
      lp.qkv = planDenseMat(p, "qkv", qkv_dim, H);
      lp.o = planDenseMat(p, "o", H, q_dim);

      int gu_rows = 2 * cfg_.intermediateSize;
      lp.gu = planDenseMat(p, "gu", gu_rows, H, &gu_rows);
      ly.inter = gu_rows / 2;
      max_inter_ = std::max(max_inter_, ly.inter);
      lp.d = planDenseMat(p, "d", H, ly.inter);

      if (has_moe_ && i >= cfg_.firstMoeLayer &&
          static_cast<std::uint32_t>(i) < moe_hdr_.numLayers && moe_hdr_.layerOffsets[i] != 0) {
        lp.router_w = allocMiscSlice(p + "router_w", true, false);
        if (lp.router_w != static_cast<std::size_t>(-1)) {
          ly.is_moe = true;
          lp.router_bias = allocMiscSlice(p + "router_bias", true, false);
          if (d_moe_all_) {
            ly.d_moe_layer = d_moe_all_ + moe_hdr_.layerOffsets[i];
          } else if (d_moe_mapped_base_) {
            ly.d_moe_layer = d_moe_mapped_base_ + moe_hdr_.layerOffsets[i];
          } else {
            throw std::runtime_error("Cannot map or upload MoE experts into CUDA memory");
          }
        }
      } else {
        lp.router_w = static_cast<std::size_t>(-1);
        lp.router_bias = static_cast<std::size_t>(-1);
      }
    }

    const std::size_t stage_bytes = std::max<std::size_t>({
        64ULL * 1024 * 1024,
        max_raw_mat_stage,
        max_misc_f32_elems * sizeof(__half)});
    std::uint8_t* d_repack_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_repack_tmp, stage_bytes));
    CUDA_CHECK(cudaMalloc(&d_dense_weights_, std::max<std::size_t>(misc_total_bytes, 256)));
    if (arena_bytes > 0) {
      CUDA_CHECK(cudaMalloc(&d_repacked_arena_, arena_bytes));
    }

    for (const auto& job : misc_jobs) {
      std::uint8_t* dst_p = d_dense_weights_ + job.dst_off;
      CUDA_CHECK(cudaMemcpyAsync(dst_p, job.src, job.bytes, cudaMemcpyHostToDevice, stream_));
      if (job.convert_f32_to_f16 && job.bytes > 0) {
        const std::size_t cnt = job.bytes / sizeof(float);
        __half* tmp_h = reinterpret_cast<__half*>(d_repack_tmp);
        convertFloatToHalfKernel<<<(cnt + 255) / 256, 256, 0, stream_>>>(reinterpret_cast<const float*>(dst_p), cnt, tmp_h);
        CUDA_CHECK(cudaMemcpyAsync(dst_p, tmp_h, cnt * sizeof(__half), cudaMemcpyDeviceToDevice, stream_));
      }
    }

    auto miscHalf = [&](std::size_t off) -> __half* {
      return (off == static_cast<std::size_t>(-1)) ? nullptr : reinterpret_cast<__half*>(d_dense_weights_ + off);
    };
    d_emb_q4_ = d_dense_weights_ + off_emb_q4;
    d_emb_s_h_ = miscHalf(off_emb_s);
    d_cos_h_ = miscHalf(off_cos);
    d_sin_h_ = miscHalf(off_sin);
    d_final_ln_h_ = miscHalf(off_final_ln);
    d_lm_q4_ = d_dense_weights_ + off_lm_q4;
    d_lm_s_h_ = miscHalf(off_lm_s);

    auto uploadAndRepack = [&](const RawDenseRef& ref) -> DeviceMatrix {
      DeviceMatrix dm;
      dm.kind = ref.kind;
      const int nb = ref.K >> 6;
      const int n_tiles = (ref.N + 15) >> 4;
      const int total_warps = n_tiles * nb;
      std::uint8_t* raw_q_dev = d_repack_tmp;
      std::uint8_t* raw_s_dev = d_repack_tmp + alignUp64(ref.raw_q_bytes);
      CUDA_CHECK(cudaMemcpyAsync(raw_q_dev, ref.host_q, ref.raw_q_bytes, cudaMemcpyHostToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(raw_s_dev, ref.host_s, ref.raw_s_bytes, cudaMemcpyHostToDevice, stream_));

      dm.s = reinterpret_cast<__half*>(d_repacked_arena_ + ref.dst_s_off);
      if (ref.kind == DenseQuantKind::Q4) {
        dm.q4 = reinterpret_cast<uint4*>(d_repacked_arena_ + ref.dst_q_off);
        if (ref.fp16_scales) {
          repackQ4MmaKernel<true><<<dim3((total_warps * 32 + 255) / 256, 1), 256, 0, stream_>>>(
              raw_q_dev, raw_s_dev, ref.N, nb, dm.q4, dm.s, 1, 0, 0, 0);
        } else {
          repackQ4MmaKernel<false><<<dim3((total_warps * 32 + 255) / 256, 1), 256, 0, stream_>>>(
              raw_q_dev, raw_s_dev, ref.N, nb, dm.q4, dm.s, 1, 0, 0, 0);
        }
      } else if (ref.kind == DenseQuantKind::Q3) {
        dm.q4 = reinterpret_cast<uint4*>(d_repacked_arena_ + ref.dst_q_off);
        if (ref.fp16_scales) {
          repackQ3ToQ4MmaKernel<true><<<(total_warps * 32 + 255) / 256, 256, 0, stream_>>>(
              raw_q_dev, raw_s_dev, ref.N, nb, dm.q4, dm.s);
        } else {
          repackQ3ToQ4MmaKernel<false><<<(total_warps * 32 + 255) / 256, 256, 0, stream_>>>(
              raw_q_dev, raw_s_dev, ref.N, nb, dm.q4, dm.s);
        }
      } else {
        dm.q2 = reinterpret_cast<uint2*>(d_repacked_arena_ + ref.dst_q_off);
        const bool is_g16 = (ref.kind == DenseQuantKind::Q2G16);
        if (is_g16) {
          if (ref.fp16_scales) {
            repackQ2G16MmaKernel<true, true><<<(total_warps * 32 + 255) / 256, 256, 0, stream_>>>(
                raw_q_dev, raw_s_dev, ref.N, nb, dm.q2, dm.s);
          } else {
            repackQ2G16MmaKernel<true, false><<<(total_warps * 32 + 255) / 256, 256, 0, stream_>>>(
                raw_q_dev, raw_s_dev, ref.N, nb, dm.q2, dm.s);
          }
        } else {
          if (ref.fp16_scales) {
            repackQ2G16MmaKernel<false, true><<<(total_warps * 32 + 255) / 256, 256, 0, stream_>>>(
                raw_q_dev, raw_s_dev, ref.N, nb, dm.q2, dm.s);
          } else {
            repackQ2G16MmaKernel<false, false><<<(total_warps * 32 + 255) / 256, 256, 0, stream_>>>(
                raw_q_dev, raw_s_dev, ref.N, nb, dm.q2, dm.s);
          }
        }
      }
      return dm;
    };

    for (int i = 0; i < cfg_.numHiddenLayers; ++i) {
      const auto& lp = layer_plans[i];
      auto& ly = layers_[i];
      ly.ln1 = miscHalf(lp.ln1);
      ly.ln2 = miscHalf(lp.ln2);
      ly.qn = miscHalf(lp.qn);
      ly.kn = miscHalf(lp.kn);
      ly.qkv_bias = miscHalf(lp.qkv_bias);
      ly.router_w = miscHalf(lp.router_w);
      ly.router_bias = miscHalf(lp.router_bias);
      ly.qkv = uploadAndRepack(lp.qkv);
      ly.o = uploadAndRepack(lp.o);
      ly.gu = uploadAndRepack(lp.gu);
      ly.d = uploadAndRepack(lp.d);
    }

    // In-place repack MoE experts if in VRAM, non-Q2_G16, and dims divisible by 16
    if (has_moe_ && moe_in_vram_ && !moe_is_q2_g16_ && (moe_hdr_.moeInterSize % 16 == 0) && (H % 16 == 0)) {
      const int E = static_cast<int>(moe_hdr_.numExperts);
      const int moe_i = static_cast<int>(moe_hdr_.moeInterSize);
      const int nb_h = H >> 6;
      const int nb_i = moe_i >> 6;
      const int gu_rows = moe_fused_gu_ ? (2 * moe_i) : moe_i;
      const int d_rows = H;

      auto repackExpertBatch = [&](std::size_t q_off, std::size_t s_off, int N_m, int nb_m) {
        const std::size_t q_bytes = static_cast<std::size_t>(N_m >> 4) * nb_m * 32 * (moe_hdr_.bits == 4 ? sizeof(uint4) : sizeof(uint2));
        const std::size_t s_bytes = static_cast<std::size_t>(N_m >> 4) * nb_m * 16 * sizeof(__half);
        const std::size_t tmp_s_off = alignUp64(q_bytes);
        const std::size_t per_exp_stage = alignUp64(tmp_s_off + s_bytes);
        const int batch_e = std::max(1, std::min(E, static_cast<int>(stage_bytes / per_exp_stage)));
        const std::size_t dst_q_elems = static_cast<std::size_t>(N_m >> 4) * nb_m * 32;
        const std::size_t dst_s_elems = static_cast<std::size_t>(N_m >> 4) * nb_m * 16;
        const std::size_t tmp_q_step = per_exp_stage / (moe_hdr_.bits == 4 ? sizeof(uint4) : sizeof(uint2));
        const std::size_t tmp_s_step = per_exp_stage / sizeof(__half);
        const int total_warps = (N_m >> 4) * nb_m;
        const int blocks_x = (total_warps * 32 + 255) / 256;
        const std::size_t copy_words = std::max(q_bytes, s_bytes) >> 1;
        const int copy_bx = static_cast<int>(std::min<std::size_t>(1024, (copy_words + 255) / 256));

        for (int l = 0; l < cfg_.numHiddenLayers; ++l) {
          if (!layers_[l].is_moe) continue;
          std::uint8_t* l_base = d_moe_all_ + moe_hdr_.layerOffsets[l];
          for (int e0 = 0; e0 < E; e0 += batch_e) {
            const int cnt_e = std::min(batch_e, E - e0);
            std::uint8_t* q_ptr0 = l_base + static_cast<std::size_t>(e0) * moe_expert_stride_ + q_off;
            std::uint8_t* s_ptr0 = l_base + static_cast<std::size_t>(e0) * moe_expert_stride_ + s_off;
            if (moe_hdr_.bits == 4) {
              uint4* tmp_q = reinterpret_cast<uint4*>(d_repack_tmp);
              __half* tmp_s = reinterpret_cast<__half*>(d_repack_tmp + tmp_s_off);
              if (moe_fp16_scales_) {
                repackQ4MmaKernel<true><<<dim3(blocks_x, cnt_e), 256, 0, stream_>>>(
                    q_ptr0, s_ptr0, N_m, nb_m, tmp_q, tmp_s, cnt_e, moe_expert_stride_, tmp_q_step, tmp_s_step);
              } else {
                repackQ4MmaKernel<false><<<dim3(blocks_x, cnt_e), 256, 0, stream_>>>(
                    q_ptr0, s_ptr0, N_m, nb_m, tmp_q, tmp_s, cnt_e, moe_expert_stride_, tmp_q_step, tmp_s_step);
              }
            } else {
              uint2* tmp_q = reinterpret_cast<uint2*>(d_repack_tmp);
              __half* tmp_s = reinterpret_cast<__half*>(d_repack_tmp + tmp_s_off);
              if (moe_fp16_scales_) {
                repackQ2MmaKernel<true><<<dim3(blocks_x, cnt_e), 256, 0, stream_>>>(
                    q_ptr0, s_ptr0, N_m, nb_m, tmp_q, tmp_s, cnt_e, moe_expert_stride_, tmp_q_step, tmp_s_step);
              } else {
                repackQ2MmaKernel<false><<<dim3(blocks_x, cnt_e), 256, 0, stream_>>>(
                    q_ptr0, s_ptr0, N_m, nb_m, tmp_q, tmp_s, cnt_e, moe_expert_stride_, tmp_q_step, tmp_s_step);
              }
            }
            scatterMoeBatchKernel<<<dim3(copy_bx, cnt_e), 256, 0, stream_>>>(
                q_ptr0, s_ptr0, moe_expert_stride_, d_repack_tmp, tmp_s_off, per_exp_stage, q_bytes, s_bytes, cnt_e);
          }
        }
        (void)dst_q_elems; (void)dst_s_elems;
      };

      repackExpertBatch(0, moe_gate_q_bytes_, gu_rows, nb_h);
      if (!moe_fused_gu_) {
        repackExpertBatch(moe_gate_bytes_, moe_gate_bytes_ + moe_up_q_bytes_, moe_i, nb_h);
      }
      const std::size_t down_off = moe_gate_bytes_ + moe_up_bytes_;
      repackExpertBatch(down_off, down_off + moe_down_q_bytes_, d_rows, nb_i);
      moe_repacked_ = true;
    }

    CUDA_CHECK(cudaStreamSynchronize(stream_));
    cudaFree(d_repack_tmp);

    max_seq_ = std::min(std::max(cfg_.maxPositionEmbeddings, 2048), 8192);
    mapped_.close();
    if (moe_in_vram_ || h_moe_pinned_) moe_mapped_.close();
    ensureScratch(16, 16);
  }

  ~CudaLlmEngine() {
    invalidateGraphs();
    prefix_lru_.clear();
    for (auto& kv : shortlist_cache_) {
      if (kv.second.d_ptr) cudaFree(kv.second.d_ptr);
    }
    shortlist_cache_.clear();
    if (d_kv_slab_) cudaFree(d_kv_slab_);
    if (d_kv_scale_slab_) cudaFree(d_kv_scale_slab_);
    if (d_pref_k_ptrs_) cudaFree(d_pref_k_ptrs_);
    if (d_pref_v_ptrs_) cudaFree(d_pref_v_ptrs_);
    if (d_pref_ks_ptrs_) cudaFree(d_pref_ks_ptrs_);
    if (d_pref_vs_ptrs_) cudaFree(d_pref_vs_ptrs_);
    if (d_slot_pref_len_) cudaFree(d_slot_pref_len_);
    if (d_pen_bits_) cudaFree(d_pen_bits_);
    if (d_dense_weights_) cudaFree(d_dense_weights_);
    if (d_repacked_arena_) cudaFree(d_repacked_arena_);
    if (d_moe_all_) cudaFree(d_moe_all_);
    if (moe_host_registered_ && moe_mapped_.data()) cudaHostUnregister(const_cast<std::uint8_t*>(moe_mapped_.data()));
    if (h_moe_pinned_) cudaFreeHost(h_moe_pinned_);
    auto freePtr = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freePtr(d_in_ids_); freePtr(d_pos_ids_); freePtr(d_slot_ids_); freePtr(d_kv_wpos_);
    freePtr(d_next_tokens_); freePtr(d_next_logits_); freePtr(d_next_max_probs_);
    freePtr(d_draft_check_toks_); freePtr(d_draft_logits_);
    freePtr(d_lm_indices_); freePtr(d_lm_slots_); freePtr(d_perm_orig_); freePtr(d_perm_tokens_);
    freePtr(d_extra_pen_ids_); freePtr(d_extra_pen_offs_); freePtr(d_extra_pen_cnts_);
    freePtr(d_hidden_h_); freePtr(d_normed_h_); freePtr(d_lm_hidden_h_);
    freePtr(d_qkv_h_); freePtr(d_q_h_); freePtr(d_attn_h_);
    freePtr(d_split_m_); freePtr(d_split_l_); freePtr(d_split_o_);
    freePtr(d_branch_h_); freePtr(d_branch_f_); freePtr(d_act_h_);
    freePtr(d_moe_top_exp_); freePtr(d_moe_top_w_);
    freePtr(d_moe_tile_exp_); freePtr(d_moe_tile_m0_); freePtr(d_moe_tile_cnt_); freePtr(d_moe_num_tiles_);
    freePtr(d_moe_sorted_tok_); freePtr(d_moe_sorted_w_);
    freePtr(d_moe_act_h_);
    freePtr(d_router_probs_); freePtr(d_router_scores_); freePtr(d_moe_work_ctr_);
    freePtr(d_argmax_vals_); freePtr(d_argmax_idx_); freePtr(d_argmax_sums_);
    freePtr(d_stop_ids_); freePtr(d_multi_toks_); freePtr(d_multi_stopped_);
    if (stream_) cudaStreamDestroy(stream_);
  }

  const std::string& deviceName() const noexcept { return device_name_; }

  void translate(const FrameRequest& req, std::vector<std::int32_t>& out_tokens,
                 bool& prefix_hit, std::uint32_t& forward_calls,
                 std::uint32_t& accepted_drafts, float& prefill_ms, float& decode_ms,
                 float* out_min_prob = nullptr, float* out_mean_prob = nullptr) {
    BatchFrameRequest breq;
    breq.sharedPrefixIds = req.prefixIds;
    breq.shortlistIds = req.shortlistIds;
    breq.stopIds = req.stopIds;
    breq.eosTokenId = req.eosTokenId;
    breq.repetitionPenalty = req.repetitionPenalty;
    breq.ngramSpeculative = req.ngramSpeculative;
    breq.specDraftLen = req.specDraftLen;
    breq.specJudgeMargin = req.specJudgeMargin;
    breq.moeTopKThreshold = req.moeTopKThreshold;
    breq.moeMinTopK = req.moeMinTopK;
    breq.oneShotDraftPrefill = req.oneShotDraftPrefill;
    breq.specJudgeStrictMargin = req.specJudgeStrictMargin;
    breq.specJudgeUncertainMargin = req.specJudgeUncertainMargin;
    breq.specFullPassAccept = req.specFullPassAccept;
    breq.returnProbStats = req.returnProbStats;
    breq.items.push_back(BatchFrameItem{{}, req.suffixIds, {}, req.draftIds, req.maxNewTokens});
    std::vector<std::vector<std::int32_t>> batch_out;
    float min_p = 1.0f, mean_p = 0.0f;
    const bool want_stats = req.returnProbStats || (out_min_prob != nullptr) || (out_mean_prob != nullptr);
    translateBatch(breq, batch_out, prefix_hit, forward_calls, accepted_drafts, prefill_ms, decode_ms,
                   want_stats ? &min_p : nullptr, want_stats ? &mean_p : nullptr);
    out_tokens = std::move(batch_out[0]);
    if (out_min_prob) *out_min_prob = min_p;
    if (out_mean_prob) *out_mean_prob = mean_p;
  }

  void translateBatch(const BatchFrameRequest& req, std::vector<std::vector<std::int32_t>>& batch_out,
                      bool& prefix_hit, std::uint32_t& forward_calls,
                      std::uint32_t& accepted_drafts, float& prefill_ms, float& decode_ms,
                      float* out_item_min_probs = nullptr, float* out_item_mean_probs = nullptr) {
    if (req.items.empty()) throw std::runtime_error("Empty batch items");
    const std::size_t B = req.items.size();
    batch_out.assign(B, {});
    prefix_hit = false;
    forward_calls = 0;
    accepted_drafts = 0;
    prefill_ms = 0.0f;
    decode_ms = 0.0f;

    SpecJudgeVerifier verifier;
    verifier.init(B, req.specJudgeMargin, req.specJudgeStrictMargin, req.specJudgeUncertainMargin, req.specFullPassAccept);
    const bool track_item_probs = req.returnProbStats || (out_item_min_probs != nullptr) || (out_item_mean_probs != nullptr);
    const bool need_judge = verifier.enabled();
    const bool need_probs = verifier.needsProbs() || track_item_probs;
    const bool full_pass_accept = verifier.fullPassAccept();

    std::vector<float> item_min_probs(B, 1.0f);
    std::vector<double> item_prob_sums(B, 0.0);
    std::vector<std::uint32_t> item_prob_cnts(B, 0);
    std::vector<float> cur_probs(B, 1.0f);
    auto emitToken = [&](std::size_t idx, std::int32_t tok, float prob) {
      batch_out[idx].push_back(tok);
      if (track_item_probs) {
        if (prob < item_min_probs[idx]) item_min_probs[idx] = prob;
        item_prob_sums[idx] += static_cast<double>(prob);
        item_prob_cnts[idx]++;
      }
    };

    std::vector<std::vector<std::int32_t>> eff_prefixes(B);
    std::vector<std::vector<std::int32_t>> eff_suffixes(B);
    for (std::size_t i = 0; i < B; ++i) {
      eff_prefixes[i] = !req.items[i].prefixIds.empty() ? req.items[i].prefixIds : req.sharedPrefixIds;
      eff_suffixes[i] = req.items[i].suffixIds;
      if (eff_suffixes[i].empty() && eff_prefixes[i].empty()) {
        throw std::runtime_error("Empty input tokens");
      }
      if (eff_suffixes[i].empty()) {
        eff_suffixes[i].push_back(eff_prefixes[i].back());
        eff_prefixes[i].pop_back();
      }
    }

    bool any_bergamot_init = false;
    for (std::size_t i = 0; i < B; ++i) {
      if (!req.items[i].draftIds.empty()) { any_bergamot_init = true; break; }
    }
    const std::size_t adaptive_k = (B > 16) ? 0
        : (B >= 5 ? (any_bergamot_init ? std::min<std::size_t>(req.specDraftLen, 8) : 0)
                  : std::min<std::size_t>(req.specDraftLen, (B >= 4 ? 8 : 32)));
    const std::size_t spec_k_max = std::min<std::size_t>(adaptive_k, 32);
    int max_local_needed = 0;
    int max_prefix_len = 0;
    std::size_t sum_suf_and_draft = 0;
    std::vector<int> oneshot_draft_lens(B, 0);
    for (std::size_t i = 0; i < B; ++i) {
      int d_len = 0;
      const std::size_t max_d_cap = full_pass_accept
          ? static_cast<std::size_t>(req.items[i].maxNewTokens)
          : (req.items[i].maxNewTokens > 1 ? static_cast<std::size_t>(req.items[i].maxNewTokens - 1) : 0);
      if (req.oneShotDraftPrefill && !req.items[i].draftIds.empty() && max_d_cap > 0) {
        d_len = static_cast<int>(std::min<std::size_t>({
            req.items[i].draftIds.size(),
            max_d_cap,
            64}));
      }
      oneshot_draft_lens[i] = d_len;
      sum_suf_and_draft += eff_suffixes[i].size() + static_cast<std::size_t>(d_len);
      max_prefix_len = std::max(max_prefix_len, static_cast<int>(eff_prefixes[i].size()));
      const int total_need = static_cast<int>(eff_prefixes[i].size() + eff_suffixes[i].size() + req.items[i].maxNewTokens + spec_k_max + 4);
      if (total_need > max_seq_) {
        throw std::runtime_error("Prompt + generation exceeds allocated GPU max_seq");
      }
      const int local_need = static_cast<int>(eff_suffixes[i].size() + req.items[i].maxNewTokens + spec_k_max + 4);
      max_local_needed = std::max(max_local_needed, std::max(local_need, static_cast<int>(eff_prefixes[i].size())));
    }

    // Slot B is reserved as dummy scratch slot for CUDA graph bucket padding!
    ensureKvSlots(B + 1, max_local_needed);
    ensurePenBitsSlots(B + 1);

    const bool do_rep = (req.repetitionPenalty != 1.0f);
    if (do_rep) {
      CUDA_CHECK(cudaMemsetAsync(d_pen_bits_, 0, (B + 1) * pen_words_per_slot_ * sizeof(std::uint32_t), stream_));
    }

    std::vector<const std::int32_t*> item_d_sl(B, nullptr);
    std::vector<int> item_sl_cnt(B, cfg_.vocabSize);
    for (std::size_t i = 0; i < B; ++i) {
      const auto& sl_vec = !req.items[i].shortlistIds.empty() ? req.items[i].shortlistIds : req.shortlistIds;
      if (!sl_vec.empty()) {
        item_d_sl[i] = getOrUploadShortlist(sl_vec);
        item_sl_cnt[i] = static_cast<int>(sl_vec.size());
      }
    }

    const std::size_t max_m = std::max<std::size_t>({
        static_cast<std::size_t>(max_prefix_len),
        static_cast<std::size_t>(bucketM(static_cast<int>(sum_suf_and_draft))),
        static_cast<std::size_t>(bucketM(static_cast<int>(B * (1 + spec_k_max)))),
        16});
    const std::size_t max_lm = std::max<std::size_t>({sum_suf_and_draft, max_m, 16});
    ensureScratch(max_m, max_lm);

    std::unordered_set<std::int32_t> stop_set(req.stopIds.begin(), req.stopIds.end());
    auto is_stop = [&](std::int32_t tok) { return tok == req.eosTokenId || stop_set.count(tok) != 0; };

    const float moe_thresh = req.moeTopKThreshold;
    const int moe_min_k = req.moeMinTopK > 0 ? req.moeMinTopK : 2;
    const std::size_t prefix_cap = std::max<std::size_t>(128, B + 16);
    const std::size_t kv_elem_bytes = use_fp8_kv_ ? 1 : sizeof(__half);

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int> past_lens(B, 0);
    std::vector<const void*> h_pref_k(B + 1, nullptr), h_pref_v(B + 1, nullptr);
    std::vector<const __half*> h_pref_ks(B + 1, nullptr), h_pref_vs(B + 1, nullptr);
    std::vector<int> h_pref_len(B + 1, 0);

    // 1) Shared / Per-item Read-Only Prefix KV Lookup / Prefill
    for (std::size_t i = 0; i < B; ++i) {
      if (eff_prefixes[i].empty()) continue;
      const int plen = static_cast<int>(eff_prefixes[i].size());
      const std::uint64_t h = hashPrefix32(eff_prefixes[i]);
      CudaPrefixEntry* hit = lookupPrefix(eff_prefixes[i], h);
      if (hit) {
        if (i == 0) prefix_hit = true;
      } else {
        std::vector<std::int32_t> ppos(plen);
        std::vector<int> pslot(plen, 0), pwpos(plen);
        for (int k = 0; k < plen; ++k) { ppos[k] = k; pwpos[k] = k; }
        std::vector<const void*> zero_pk(B + 1, nullptr), zero_pv(B + 1, nullptr);
        std::vector<const __half*> zero_pks(B + 1, nullptr), zero_pvs(B + 1, nullptr);
        std::vector<int> zero_pl(B + 1, 0);
        uploadPrefixBindings(zero_pk, zero_pv, zero_pks, zero_pvs, zero_pl);

        std::vector<const std::int32_t*> dummy_sl(1, item_d_sl[i]);
        std::vector<int> dummy_cnt(1, item_sl_cnt[i]);
        forwardTokens(eff_prefixes[i].data(), ppos.data(), pslot.data(), pwpos.data(), plen,
                      nullptr, nullptr, dummy_sl.data(), dummy_cnt.data(),
                      nullptr, nullptr, nullptr, nullptr, 0,
                      req.repetitionPenalty, moe_thresh, moe_min_k, nullptr, nullptr, nullptr, nullptr, static_cast<int>(B));
        forward_calls++;

        CudaPrefixEntry entry;
        entry.hash = h;
        entry.prefixIds = eff_prefixes[i];
        entry.plen = plen;
        const std::size_t total_elems = static_cast<std::size_t>(cfg_.numHiddenLayers) * cfg_.numKeyValueHeads * plen * cfg_.headDim;
        CUDA_CHECK(cudaMalloc(&entry.d_k, total_elems * kv_elem_bytes));
        CUDA_CHECK(cudaMalloc(&entry.d_v, total_elems * kv_elem_bytes));
        if (use_fp8_kv_) {
          const std::size_t sc_groups = (cfg_.headDim == 128) ? 4 : 1;
          const std::size_t total_sc = static_cast<std::size_t>(cfg_.numHiddenLayers) * cfg_.numKeyValueHeads * plen * sc_groups;
          CUDA_CHECK(cudaMalloc(&entry.d_k_s, total_sc * sizeof(__half)));
          CUDA_CHECK(cudaMalloc(&entry.d_v_s, total_sc * sizeof(__half)));
        }
        const std::size_t layer_stride = static_cast<std::size_t>(cfg_.numKeyValueHeads) * kv_seq_cap_ * cfg_.headDim;
        const std::size_t sc_groups = (cfg_.headDim == 128) ? 4 : 1;
        const std::size_t layer_sc_stride = static_cast<std::size_t>(cfg_.numKeyValueHeads) * kv_seq_cap_ * sc_groups;
        for (int l = 0; l < cfg_.numHiddenLayers; ++l) {
          for (int kvh = 0; kvh < cfg_.numKeyValueHeads; ++kvh) {
            const std::size_t src_off = static_cast<std::size_t>(l) * layer_stride + static_cast<std::size_t>(kvh) * kv_seq_cap_ * cfg_.headDim;
            const std::size_t dst_off = (static_cast<std::size_t>(l) * cfg_.numKeyValueHeads + kvh) * plen * cfg_.headDim;
            const std::size_t bytes = static_cast<std::size_t>(plen) * cfg_.headDim * kv_elem_bytes;
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::uint8_t*>(entry.d_k) + dst_off * kv_elem_bytes,
                                       d_k_slab_ + src_off * kv_elem_bytes, bytes, cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::uint8_t*>(entry.d_v) + dst_off * kv_elem_bytes,
                                       d_v_slab_ + src_off * kv_elem_bytes, bytes, cudaMemcpyDeviceToDevice, stream_));
            if (use_fp8_kv_) {
              const std::size_t src_sc = static_cast<std::size_t>(l) * layer_sc_stride + static_cast<std::size_t>(kvh) * kv_seq_cap_ * sc_groups;
              const std::size_t dst_sc = (static_cast<std::size_t>(l) * cfg_.numKeyValueHeads + kvh) * plen * sc_groups;
              CUDA_CHECK(cudaMemcpyAsync(entry.d_k_s + dst_sc, d_k_scale_slab_ + src_sc,
                                         static_cast<std::size_t>(plen) * sc_groups * sizeof(__half), cudaMemcpyDeviceToDevice, stream_));
              CUDA_CHECK(cudaMemcpyAsync(entry.d_v_s + dst_sc, d_v_scale_slab_ + src_sc,
                                         static_cast<std::size_t>(plen) * sc_groups * sizeof(__half), cudaMemcpyDeviceToDevice, stream_));
            }
          }
        }
        while (prefix_lru_.size() >= prefix_cap) prefix_lru_.pop_back();
        prefix_lru_.push_front(std::move(entry));
        hit = &prefix_lru_.front();
      }
      h_pref_k[i] = hit->d_k;
      h_pref_v[i] = hit->d_v;
      h_pref_ks[i] = hit->d_k_s;
      h_pref_vs[i] = hit->d_v_s;
      h_pref_len[i] = plen;
      past_lens[i] = plen;
    }
    uploadPrefixBindings(h_pref_k, h_pref_v, h_pref_ks, h_pref_vs, h_pref_len);

    if (do_rep) {
      std::vector<std::int32_t> pref_toks;
      std::vector<int> pref_slots;
      for (std::size_t i = 0; i < B; ++i) {
        for (std::int32_t tok : eff_prefixes[i]) {
          pref_toks.push_back(tok);
          pref_slots.push_back(static_cast<int>(i));
        }
      }
      if (!pref_toks.empty()) {
        const std::size_t n = pref_toks.size();
        for (std::size_t off = 0; off < n; off += scratch_m_) {
          const int cnt = static_cast<int>(std::min(scratch_m_, n - off));
          CUDA_CHECK(cudaMemcpyAsync(d_in_ids_, pref_toks.data() + off, cnt * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_));
          CUDA_CHECK(cudaMemcpyAsync(d_slot_ids_, pref_slots.data() + off, cnt * sizeof(int), cudaMemcpyHostToDevice, stream_));
          markPenBitsBatchKernel<<<(cnt + 255) / 256, 256, 0, stream_>>>(
              d_in_ids_, d_slot_ids_, cnt, cfg_.vocabSize, pen_words_per_slot_, d_pen_bits_);
        }
      }
    }

    // 2) Packed Batched Suffix + 1-Shot Draft Prefill
    std::vector<std::int32_t> pack_toks, pack_pos, extra_pen_ids, pre_draft_checks;
    std::vector<int> pack_slots, pack_wpos, pack_lm_idx, pack_lm_slots, extra_pen_offs, extra_pen_cnts;
    std::vector<const std::int32_t*> pre_lm_sl;
    std::vector<int> pre_lm_sl_cnt;
    std::vector<int> item_lm_start(B), item_lm_count(B);

    for (std::size_t i = 0; i < B; ++i) {
      const auto& suf = eff_suffixes[i];
      const int slen = static_cast<int>(suf.size());
      const int d_len = oneshot_draft_lens[i];
      const int ex_off = static_cast<int>(extra_pen_ids.size());
      const int tok_off = static_cast<int>(pack_toks.size());

      for (int j = 0; j < slen; ++j) {
        pack_toks.push_back(suf[j]);
        pack_pos.push_back(past_lens[i] + j);
        pack_slots.push_back(static_cast<int>(i));
        pack_wpos.push_back(past_lens[i] + j);
        extra_pen_ids.push_back(suf[j]);
      }
      for (int j = 0; j < d_len; ++j) {
        const std::int32_t dt = static_cast<std::int32_t>(req.items[i].draftIds[j]);
        pack_toks.push_back(dt);
        pack_pos.push_back(past_lens[i] + slen + j);
        pack_slots.push_back(static_cast<int>(i));
        pack_wpos.push_back(past_lens[i] + slen + j);
        extra_pen_ids.push_back(dt);
      }

      item_lm_start[i] = static_cast<int>(pack_lm_idx.size());
      item_lm_count[i] = 1 + d_len;
      for (int j = 0; j <= d_len; ++j) {
        pack_lm_idx.push_back(tok_off + slen - 1 + j);
        pack_lm_slots.push_back(static_cast<int>(i));
        pre_lm_sl.push_back(item_d_sl[i]);
        pre_lm_sl_cnt.push_back(item_sl_cnt[i]);
        extra_pen_offs.push_back(ex_off);
        extra_pen_cnts.push_back(slen + j);
        pre_draft_checks.push_back((j < d_len && need_judge)
                                       ? static_cast<std::int32_t>(req.items[i].draftIds[j])
                                       : -1);
      }
    }

    const int M_pre_lm = static_cast<int>(pack_lm_idx.size());
    std::vector<std::int32_t> pre_preds(M_pre_lm, 0);
    std::vector<float> pre_pred_logits(M_pre_lm, 0.0f);
    std::vector<float> pre_draft_logits(M_pre_lm, -INFINITY);
    std::vector<float> pre_max_probs(M_pre_lm, 1.0f);

    forwardTokens(pack_toks.data(), pack_pos.data(), pack_slots.data(), pack_wpos.data(), static_cast<int>(pack_toks.size()),
                  pack_lm_idx.data(), pack_lm_slots.data(), pre_lm_sl.data(), pre_lm_sl_cnt.data(),
                  extra_pen_ids.data(), extra_pen_offs.data(), extra_pen_cnts.data(),
                  need_judge ? pre_draft_checks.data() : nullptr,
                  M_pre_lm, req.repetitionPenalty, moe_thresh, moe_min_k,
                  pre_preds.data(),
                  need_judge ? pre_pred_logits.data() : nullptr,
                  need_judge ? pre_draft_logits.data() : nullptr,
                  need_probs ? pre_max_probs.data() : nullptr,
                  static_cast<int>(B));
    forward_calls++;

    std::vector<DraftSubsequenceMatcher> matchers(B);
    for (std::size_t i = 0; i < B; ++i) matchers[i].reset(req.items[i].draftIds);

    std::vector<std::int32_t> cur_toks(B, 0);
    std::vector<std::int32_t> pre_acc_toks;
    std::vector<int> pre_acc_slots;
    for (std::size_t i = 0; i < B; ++i) {
      const int lm0 = item_lm_start[i];
      const int d_len = oneshot_draft_lens[i];
      const int slen = static_cast<int>(eff_suffixes[i].size());
      if (do_rep) {
        for (std::int32_t tok : eff_suffixes[i]) {
          pre_acc_toks.push_back(tok);
          pre_acc_slots.push_back(static_cast<int>(i));
        }
      }
      int accepted = 0;
      std::int32_t bonus_tok = pre_preds[lm0];
      for (int j = 0; j < d_len; ++j) {
        const std::int32_t d_tok = static_cast<std::int32_t>(req.items[i].draftIds[j]);
        const bool ok = verifier.verify(
            i, true, pre_preds[lm0 + j], d_tok,
            need_judge ? pre_pred_logits[lm0 + j] : 0.0f,
            need_judge ? pre_draft_logits[lm0 + j] : -INFINITY,
            need_probs ? pre_max_probs[lm0 + j] : 1.0f);
        if (ok) {
          accepted++;
          bonus_tok = pre_preds[lm0 + j + 1];
        } else {
          bonus_tok = pre_preds[lm0 + j];
          break;
        }
      }
      const bool full_pass_done = full_pass_accept && (d_len > 0) &&
          (accepted == d_len) &&
          (static_cast<std::size_t>(d_len) == req.items[i].draftIds.size());
      past_lens[i] += slen + accepted;
      bool hit_stop = false;
      for (int j = 0; j < accepted; ++j) {
        const std::int32_t dt = static_cast<std::int32_t>(req.items[i].draftIds[j]);
        if (do_rep) {
          pre_acc_toks.push_back(dt);
          pre_acc_slots.push_back(static_cast<int>(i));
        }
        if (is_stop(dt) || batch_out[i].size() >= req.items[i].maxNewTokens) {
          hit_stop = true;
          break;
        }
        emitToken(i, dt, need_probs ? pre_max_probs[lm0 + j] : 1.0f);
      }
      if (full_pass_done) {
        hit_stop = true;
      }
      accepted_drafts += static_cast<std::uint32_t>(accepted);
      if (accepted > 0) matchers[i].advance(static_cast<std::size_t>(accepted));
      cur_toks[i] = hit_stop ? req.eosTokenId : bonus_tok;
      cur_probs[i] = hit_stop ? 1.0f : (need_probs ? pre_max_probs[lm0 + accepted] : 1.0f);
      // Mark bonus_tok in d_pen_bits_ now so decode steps have ex_cnt == 0 (enabling CUDA Graphs)!
      if (do_rep && !hit_stop && !is_stop(cur_toks[i])) {
        pre_acc_toks.push_back(cur_toks[i]);
        pre_acc_slots.push_back(static_cast<int>(i));
      }
    }

    if (do_rep && !pre_acc_toks.empty()) {
      const std::size_t n = pre_acc_toks.size();
      for (std::size_t off = 0; off < n; off += scratch_m_) {
        const int cnt = static_cast<int>(std::min(scratch_m_, n - off));
        CUDA_CHECK(cudaMemcpyAsync(d_in_ids_, pre_acc_toks.data() + off, cnt * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_slot_ids_, pre_acc_slots.data() + off, cnt * sizeof(int), cudaMemcpyHostToDevice, stream_));
        markPenBitsBatchKernel<<<(cnt + 255) / 256, 256, 0, stream_>>>(
            d_in_ids_, d_slot_ids_, cnt, cfg_.vocabSize, pen_words_per_slot_, d_pen_bits_);
      }
    }

    const auto t_prefill = std::chrono::steady_clock::now();
    prefill_ms = std::chrono::duration<float, std::milli>(t_prefill - t0).count();

    // 3) Active-Slot Batched Speculative Decode
    std::vector<std::size_t> active_slots;
    for (std::size_t i = 0; i < B; ++i) {
      if (!is_stop(cur_toks[i]) && batch_out[i].size() < req.items[i].maxNewTokens) active_slots.push_back(i);
    }

    std::vector<std::vector<std::int32_t>> slot_drafts(B);
    std::vector<bool> slot_from_bergamot(B, false);
    std::vector<std::int32_t> step_toks, step_pos, step_next, step_draft_checks;
    std::vector<float> step_next_logits, step_draft_logits, step_max_probs;
    std::vector<int> step_slots, step_wpos, step_lm_idx, step_lm_slots, step_ex_offs, step_ex_cnts;
    std::vector<const std::int32_t*> step_lm_sl;
    std::vector<int> step_lm_sl_cnt;
    std::vector<int> slot_off(B), slot_len(B);

    // Pre-allocate multi-step GPU decode buffers & upload stopIds for B=1..128 persistent graph decode.
    const std::size_t need_multi_toks = std::max<std::size_t>(8 * B, 64);
    if (need_multi_toks > multi_toks_cap_) {
      if (d_multi_toks_) cudaFree(d_multi_toks_);
      multi_toks_cap_ = need_multi_toks;
      CUDA_CHECK(cudaMalloc(&d_multi_toks_, multi_toks_cap_ * sizeof(std::int32_t)));
    }
    if (B > multi_stopped_cap_) {
      if (d_multi_stopped_) cudaFree(d_multi_stopped_);
      multi_stopped_cap_ = std::max<std::size_t>(B, 16);
      CUDA_CHECK(cudaMalloc(&d_multi_stopped_, multi_stopped_cap_ * sizeof(int)));
    }
    const int num_stops = static_cast<int>(req.stopIds.size());
    if (num_stops > 0) {
      if (static_cast<std::size_t>(num_stops) > stop_ids_cap_) {
        if (d_stop_ids_) cudaFree(d_stop_ids_);
        stop_ids_cap_ = static_cast<std::size_t>(num_stops);
        CUDA_CHECK(cudaMalloc(&d_stop_ids_, stop_ids_cap_ * sizeof(std::int32_t)));
      }
      CUDA_CHECK(cudaMemcpyAsync(d_stop_ids_, req.stopIds.data(), num_stops * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_));
    }

    while (!active_slots.empty()) {
      const std::size_t cur_active = active_slots.size();
      bool any_bergamot = false;
      for (std::size_t s : active_slots) {
        if (!matchers[s].empty()) { any_bergamot = true; break; }
      }
      const std::size_t cur_k_cap = (cur_active > 16) ? 0
          : (cur_active >= 5 ? (any_bergamot ? std::min<std::size_t>(req.specDraftLen, 8) : 0)
                             : (cur_active >= 4 ? std::min<std::size_t>(req.specDraftLen, 8)
                                                : std::min<std::size_t>(req.specDraftLen, 32)));

      // Persistent Zero-Alloc Multi-Step GPU Decode Graph for B=1..128 when no drafts can run!
      const bool no_draft_mode = (cur_k_cap == 0) || (!any_bergamot && (!req.ngramSpeculative || cur_active >= 5));
      const int B_cur = static_cast<int>(cur_active);
      const int M_exec_multi = bucketM(B_cur);
      const std::int32_t* multi_common_sl = item_d_sl[active_slots[0]];
      const int multi_common_cnt = item_sl_cnt[active_slots[0]];
      bool multi_all_same_sl = true;
      for (int i = 1; i < B_cur; ++i) {
        const std::size_t s = active_slots[i];
        if (item_d_sl[s] != multi_common_sl || item_sl_cnt[s] != multi_common_cnt) { multi_all_same_sl = false; break; }
      }
      if (no_draft_mode && (!track_item_probs || multi_all_same_sl) && M_exec_multi <= 128) {
        std::size_t min_rem_after_push = 1;
        int max_wpos = 0;
        for (std::size_t s : active_slots) {
          const std::size_t rem_s = (req.items[s].maxNewTokens > batch_out[s].size() + 1)
                                        ? (req.items[s].maxNewTokens - (batch_out[s].size() + 1))
                                        : 0;
          min_rem_after_push = std::min(min_rem_after_push, rem_s);
          max_wpos = std::max(max_wpos, past_lens[s]);
        }
        if (min_rem_after_push >= 1 && (max_wpos + 1) < kv_seq_cap_) {
          auto calcSplits = [&](int wp) -> int {
            if (M_exec_multi == 1) return (wp >= 48) ? 8 : ((wp >= 16) ? 4 : ((wp >= 4) ? 2 : 1));
            if (M_exec_multi <= 2) return (wp >= 32) ? 8 : ((wp >= 8) ? 4 : 1);
            if (M_exec_multi <= 4) return (wp >= 32) ? 4 : ((wp >= 12) ? 2 : 1);
            if (M_exec_multi <= 8 && wp >= 48) return 4;
            if (M_exec_multi <= 16 && wp >= 96) return 2;
            return 1;
          };
          const int num_splits = calcSplits(max_wpos);

          const std::int32_t* common_sl = multi_common_sl;
          const int common_cnt = multi_common_cnt;
          const bool all_same_sl = multi_all_same_sl;

          std::vector<std::int32_t> h_in(M_exec_multi, 0), h_pos(M_exec_multi, 0);
          std::vector<int> h_slot(M_exec_multi, static_cast<int>(B)), h_wpos(M_exec_multi, 0);
          for (int i = 0; i < B_cur; ++i) {
            const std::size_t s = active_slots[i];
            h_in[i] = cur_toks[s];
            h_pos[i] = past_lens[s];
            h_slot[i] = static_cast<int>(s);
            h_wpos[i] = past_lens[s];
          }
          CUDA_CHECK(cudaMemcpyAsync(d_in_ids_, h_in.data(), M_exec_multi * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_));
          CUDA_CHECK(cudaMemcpyAsync(d_pos_ids_, h_pos.data(), M_exec_multi * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_));
          CUDA_CHECK(cudaMemcpyAsync(d_slot_ids_, h_slot.data(), M_exec_multi * sizeof(int), cudaMemcpyHostToDevice, stream_));
          CUDA_CHECK(cudaMemcpyAsync(d_kv_wpos_, h_wpos.data(), M_exec_multi * sizeof(int), cudaMemcpyHostToDevice, stream_));
          CUDA_CHECK(cudaMemsetAsync(d_multi_stopped_, 0, B_cur * sizeof(int), stream_));

          cudaGraphExec_t graph_exec = nullptr;
          if (all_same_sl) {
            CUDA_CHECK(cudaMemcpyAsync(d_lm_slots_, h_slot.data(), M_exec_multi * sizeof(int), cudaMemcpyHostToDevice, stream_));
            CudaGraphKey gk{0, M_exec_multi, M_exec_multi, common_cnt, num_splits, reinterpret_cast<std::uintptr_t>(common_sl), do_rep, moe_thresh < 1.0f, track_item_probs};
            auto git = graph_cache_.find(gk);
            if (git == graph_cache_.end()) {
              cudaGraph_t graph = nullptr;
              CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
              encodeTransformerPass(M_exec_multi, num_splits, moe_thresh, moe_min_k);
              encodeLmHeadPass(M_exec_multi, M_exec_multi, common_sl, common_cnt, req.repetitionPenalty,
                               false, false, false, track_item_probs,
                               d_next_tokens_, d_next_logits_, d_draft_logits_, d_next_max_probs_, -1);
              CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
              cudaGraphExec_t exec = nullptr;
#if CUDART_VERSION >= 12000
              CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
#else
              CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
#endif
              cudaGraphDestroy(graph);
              git = graph_cache_.emplace(gk, exec).first;
            }
            graph_exec = git->second;
          } else {
            struct SlGroup {
              const std::int32_t* d_sl;
              int cnt;
              std::vector<int> orig_rows;
            };
            std::vector<SlGroup> groups;
            std::uint64_t sl_hash = 14695981039346656037ULL;
            for (int i = 0; i < B_cur; ++i) {
              const std::size_t s = active_slots[i];
              const std::int32_t* d_sl = item_d_sl[s];
              const int cnt = item_sl_cnt[s];
              sl_hash ^= static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(d_sl)) + static_cast<std::uint64_t>(cnt) * 0x9e3779b97f4a7c15ULL;
              sl_hash *= 1099511628211ULL;
              bool found = false;
              for (auto& g : groups) {
                if (g.d_sl == d_sl && g.cnt == cnt) { g.orig_rows.push_back(i); found = true; break; }
              }
              if (!found) groups.push_back(SlGroup{d_sl, cnt, {i}});
            }
            std::vector<int> p_idx, p_slots, p_orig, group_offs;
            p_idx.reserve(B_cur); p_slots.reserve(B_cur); p_orig.reserve(B_cur); group_offs.reserve(groups.size());
            for (const auto& g : groups) {
              group_offs.push_back(static_cast<int>(p_orig.size()));
              for (int r : g.orig_rows) {
                p_orig.push_back(r);
                p_idx.push_back(r);
                p_slots.push_back(static_cast<int>(active_slots[r]));
              }
            }
            CUDA_CHECK(cudaMemcpyAsync(d_lm_indices_, p_idx.data(), B_cur * sizeof(int), cudaMemcpyHostToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(d_lm_slots_, p_slots.data(), B_cur * sizeof(int), cudaMemcpyHostToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(d_perm_orig_, p_orig.data(), B_cur * sizeof(int), cudaMemcpyHostToDevice, stream_));

            CudaGraphKey gk{2, M_exec_multi, B_cur, static_cast<int>(groups.size()), num_splits,
                            static_cast<std::uintptr_t>(sl_hash), do_rep, moe_thresh < 1.0f, false};
            auto git = graph_cache_.find(gk);
            if (git == graph_cache_.end()) {
              cudaGraph_t graph = nullptr;
              CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
              encodeTransformerPass(M_exec_multi, num_splits, moe_thresh, moe_min_k);
              const int H = cfg_.hiddenSize;
              for (std::size_t gi = 0; gi < groups.size(); ++gi) {
                const auto& g = groups[gi];
                const int g_off = group_offs[gi];
                const int gm = static_cast<int>(g.orig_rows.size());
                gatherRowsHalfKernel<<<(gm * (H >> 1) + 255) / 256, 256, 0, stream_>>>(
                    d_normed_h_, d_lm_indices_ + g_off, gm, H, d_lm_hidden_h_);
                launchShortlistLmHeadGroup(d_lm_hidden_h_, g.d_sl, g.cnt, gm, g_off,
                                           req.repetitionPenalty, false, false, false,
                                           d_perm_tokens_ + g_off, nullptr, nullptr, nullptr,
                                           -1);
              }
              scatterPermutedTokensKernel<<<(B_cur + 255) / 256, 256, 0, stream_>>>(
                  d_perm_tokens_, d_perm_orig_, B_cur, d_next_tokens_);
              CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
              cudaGraphExec_t exec = nullptr;
#if CUDART_VERSION >= 12000
              CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
#else
              CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
#endif
              cudaGraphDestroy(graph);
              git = graph_cache_.emplace(gk, exec).first;
            }
            graph_exec = git->second;
          }

          std::vector<std::int32_t> h_multi(B_cur);
          std::vector<float> h_multi_probs(track_item_probs ? B_cur : 0, 1.0f);
          while (true) {
            for (std::size_t s : active_slots) emitToken(s, cur_toks[s], cur_probs[s]);
            CUDA_CHECK(cudaGraphLaunch(graph_exec, stream_));
            advanceMultiBatchDecodeStepKernel<<<(B_cur + 255) / 256, 256, 0, stream_>>>(
                d_next_tokens_, B_cur, 0,
                (num_stops > 0) ? d_stop_ids_ : nullptr, num_stops,
                req.eosTokenId, do_rep ? 1 : 0, cfg_.vocabSize, pen_words_per_slot_,
                static_cast<int>(B), kv_seq_cap_,
                d_pen_bits_, d_multi_stopped_, d_multi_toks_,
                d_in_ids_, d_pos_ids_, d_kv_wpos_, d_slot_ids_);
            CUDA_CHECK(cudaMemcpyAsync(h_multi.data(), d_multi_toks_,
                                       static_cast<std::size_t>(B_cur) * sizeof(std::int32_t),
                                       cudaMemcpyDeviceToHost, stream_));
            if (track_item_probs) {
              CUDA_CHECK(cudaMemcpyAsync(h_multi_probs.data(), d_next_max_probs_,
                                         static_cast<std::size_t>(B_cur) * sizeof(float),
                                         cudaMemcpyDeviceToHost, stream_));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            forward_calls++;

            bool any_finished = false;
            int new_max_wpos = 0;
            for (int i = 0; i < B_cur; ++i) {
              const std::size_t s = active_slots[i];
              past_lens[s]++;
              new_max_wpos = std::max(new_max_wpos, past_lens[s]);
              const std::int32_t tok = h_multi[i];
              cur_toks[s] = tok;
              if (track_item_probs) cur_probs[s] = h_multi_probs[i];
              if (is_stop(tok) || (batch_out[s].size() + 1 >= req.items[s].maxNewTokens)) {
                any_finished = true;
              }
            }
            if (any_finished) {
              std::vector<std::size_t> next_active;
              next_active.reserve(cur_active);
              for (int i = 0; i < B_cur; ++i) {
                const std::size_t s = active_slots[i];
                const std::int32_t tok = cur_toks[s];
                if (is_stop(tok)) continue;
                if (batch_out[s].size() + 1 >= req.items[s].maxNewTokens) {
                  if (batch_out[s].size() < req.items[s].maxNewTokens) {
                    emitToken(s, tok, track_item_probs ? h_multi_probs[i] : 1.0f);
                  }
                  continue;
                }
                next_active.push_back(s);
              }
              active_slots.swap(next_active);
              break;
            }
            if ((new_max_wpos + 1) >= kv_seq_cap_ || calcSplits(new_max_wpos) != num_splits) {
              break;
            }
          }
          continue;
        }
      }

      step_toks.clear(); step_pos.clear(); step_slots.clear(); step_wpos.clear();
      step_lm_idx.clear(); step_lm_slots.clear(); step_ex_offs.clear(); step_ex_cnts.clear();
      step_lm_sl.clear(); step_lm_sl_cnt.clear(); step_draft_checks.clear();

      std::vector<std::size_t> run_slots;
      run_slots.reserve(cur_active);
      for (std::size_t s : active_slots) {
        const std::int32_t prev_tok = batch_out[s].empty() ? 0 : batch_out[s].back();
        const bool has_prev = !batch_out[s].empty();
        emitToken(s, cur_toks[s], cur_probs[s]);
        if (batch_out[s].size() >= req.items[s].maxNewTokens) continue;
        run_slots.push_back(s);

        const std::size_t rem = req.items[s].maxNewTokens - batch_out[s].size();
        const std::size_t k_budget = std::min(cur_k_cap, rem);
        slot_drafts[s].clear();
        slot_from_bergamot[s] = false;
        const bool allow_skip1 = (verifier.enabled() && cur_active <= 2 && rem >= 4);
        if (k_budget > 0 && !matchers[s].empty()) {
          slot_from_bergamot[s] = matchers[s].propose(prev_tok, has_prev, cur_toks[s], k_budget, is_stop, slot_drafts[s], allow_skip1);
        } else if (!matchers[s].empty()) {
          matchers[s].observeNoDraft(prev_tok, has_prev, cur_toks[s]);
        }
        if (slot_drafts[s].empty() && k_budget > 0 && req.ngramSpeculative && cur_active <= 4) {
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
        const int K = len - 1;
        for (int i = 0; i < len; ++i) {
          step_lm_idx.push_back(off + i);
          step_lm_slots.push_back(static_cast<int>(s));
          step_lm_sl.push_back(item_d_sl[s]);
          step_lm_sl_cnt.push_back(item_sl_cnt[s]);
          step_ex_offs.push_back(off + 1);
          // cur_toks[s] is already in d_pen_bits_, so i=0 needs 0 extra penalty checks!
          step_ex_cnts.push_back(i);
          step_draft_checks.push_back((i < K && need_judge && slot_from_bergamot[s]) ? slot_drafts[s][i] : -1);
        }
      }

      step_next.resize(M_step);
      step_next_logits.resize(M_step);
      step_draft_logits.assign(M_step, -INFINITY);
      step_max_probs.assign(M_step, 1.0f);
      forwardTokens(step_toks.data(), step_pos.data(), step_slots.data(), step_wpos.data(), M_step,
                    step_lm_idx.data(), step_lm_slots.data(), step_lm_sl.data(), step_lm_sl_cnt.data(),
                    step_toks.data(), step_ex_offs.data(), step_ex_cnts.data(),
                    need_judge ? step_draft_checks.data() : nullptr,
                    M_step, req.repetitionPenalty, moe_thresh, moe_min_k,
                    step_next.data(),
                    need_judge ? step_next_logits.data() : nullptr,
                    need_judge ? step_draft_logits.data() : nullptr,
                    need_probs ? step_max_probs.data() : nullptr,
                    static_cast<int>(B));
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
          const bool ok = verifier.verify(
              s, slot_from_bergamot[s], step_next[off + i], slot_drafts[s][i],
              need_judge ? step_next_logits[off + i] : 0.0f,
              need_judge ? step_draft_logits[off + i] : -INFINITY,
              need_probs ? step_max_probs[off + i] : 1.0f);
          if (ok) {
            accepted++;
            bonus_tok = step_next[off + i + 1];
          } else {
            bonus_tok = step_next[off + i];
            break;
          }
        }
        past_lens[s] += 1 + accepted;
        if (do_rep) {
          for (int i = 1; i <= accepted; ++i) {
            acc_toks.push_back(step_toks[off + i]);
            acc_slots.push_back(static_cast<int>(s));
          }
          if (!is_stop(bonus_tok)) {
            acc_toks.push_back(bonus_tok);
            acc_slots.push_back(static_cast<int>(s));
          }
        }
        for (int i = 0; i < accepted; ++i) {
          emitToken(s, slot_drafts[s][i], need_probs ? step_max_probs[off + i] : 1.0f);
        }
        accepted_drafts += static_cast<std::uint32_t>(accepted);
        if (slot_from_bergamot[s]) matchers[s].advance(static_cast<std::size_t>(accepted));
        cur_toks[s] = bonus_tok;
        cur_probs[s] = need_probs ? step_max_probs[off + accepted] : 1.0f;
        if (!is_stop(bonus_tok) && batch_out[s].size() < req.items[s].maxNewTokens) {
          active_slots.push_back(s);
        }
      }
      if (do_rep && !acc_toks.empty()) {
        CUDA_CHECK(cudaMemcpyAsync(d_in_ids_, acc_toks.data(), acc_toks.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_slot_ids_, acc_slots.data(), acc_slots.size() * sizeof(int), cudaMemcpyHostToDevice, stream_));
        markPenBitsBatchKernel<<<(acc_toks.size() + 255) / 256, 256, 0, stream_>>>(
            d_in_ids_, d_slot_ids_, static_cast<int>(acc_toks.size()), cfg_.vocabSize, pen_words_per_slot_, d_pen_bits_);
      }
    }

    if (out_item_min_probs || out_item_mean_probs) {
      for (std::size_t i = 0; i < B; ++i) {
        const std::uint32_t cnt = item_prob_cnts[i];
        if (out_item_min_probs) out_item_min_probs[i] = (cnt > 0) ? item_min_probs[i] : 1.0f;
        if (out_item_mean_probs) out_item_mean_probs[i] = (cnt > 0) ? static_cast<float>(item_prob_sums[i] / cnt) : 0.0f;
      }
    }

    const auto t_end = std::chrono::steady_clock::now();
    decode_ms = std::chrono::duration<float, std::milli>(t_end - t_prefill).count();
  }

 private:
  struct ShortlistDevEntry {
    std::int32_t* d_ptr = nullptr;
    std::size_t len = 0;
  };

  void invalidateGraphs() noexcept {
    for (auto& kv : graph_cache_) {
      if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    graph_cache_.clear();
  }

  CudaPrefixEntry* lookupPrefix(const std::vector<std::int32_t>& ids, std::uint64_t h) {
    for (auto it = prefix_lru_.begin(); it != prefix_lru_.end(); ++it) {
      if (it->hash == h && it->prefixIds == ids) {
        prefix_lru_.splice(prefix_lru_.begin(), prefix_lru_, it);
        return &prefix_lru_.front();
      }
    }
    return nullptr;
  }

  const std::int32_t* getOrUploadShortlist(const std::vector<std::int32_t>& sl) {
    const std::uint64_t h = hashPrefix32(sl) ^ (static_cast<std::uint64_t>(sl.size()) * 0x9e3779b97f4a7c15ULL);
    auto it = shortlist_cache_.find(h);
    if (it != shortlist_cache_.end() && it->second.len == sl.size()) {
      return it->second.d_ptr;
    }
    if (shortlist_cache_.size() >= 512) {
      for (auto& kv : shortlist_cache_) {
        if (kv.second.d_ptr) cudaFree(kv.second.d_ptr);
      }
      shortlist_cache_.clear();
      invalidateGraphs();
    }
    ShortlistDevEntry entry;
    entry.len = sl.size();
    CUDA_CHECK(cudaMalloc(&entry.d_ptr, sl.size() * sizeof(std::int32_t)));
    CUDA_CHECK(cudaMemcpyAsync(entry.d_ptr, sl.data(), sl.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_));
    shortlist_cache_[h] = entry;
    return entry.d_ptr;
  }

  void uploadPrefixBindings(
      const std::vector<const void*>& pk,
      const std::vector<const void*>& pv,
      const std::vector<const __half*>& pks,
      const std::vector<const __half*>& pvs,
      const std::vector<int>& plen) {
    const std::size_t n = pk.size();
    CUDA_CHECK(cudaMemcpyAsync(d_pref_k_ptrs_, pk.data(), n * sizeof(void*), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_pref_v_ptrs_, pv.data(), n * sizeof(void*), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_pref_ks_ptrs_, pks.data(), n * sizeof(__half*), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_pref_vs_ptrs_, pvs.data(), n * sizeof(__half*), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_slot_pref_len_, plen.data(), n * sizeof(int), cudaMemcpyHostToDevice, stream_));
  }

  void ensureKvSlots(std::size_t num_slots, int needed_local_seq) {
    const int target_seq = std::min(max_seq_, std::max(256, ((needed_local_seq + 255) / 256) * 256));
    if (num_slots <= kv_slot_cap_ && target_seq <= kv_seq_cap_) return;

    invalidateGraphs();
    const std::size_t new_slots = std::max(num_slots, kv_slot_cap_);
    const int new_seq = std::max(target_seq, kv_seq_cap_);
    const std::size_t half_elems = new_slots * static_cast<std::size_t>(cfg_.numHiddenLayers) *
                                   cfg_.numKeyValueHeads * new_seq * cfg_.headDim;

    if (d_kv_slab_) { cudaFree(d_kv_slab_); d_kv_slab_ = nullptr; }
    if (d_kv_scale_slab_) { cudaFree(d_kv_scale_slab_); d_kv_scale_slab_ = nullptr; }
    const std::size_t kv_elem_bytes = use_fp8_kv_ ? 1 : sizeof(__half);
    const std::size_t kv_bytes = 2 * half_elems * kv_elem_bytes;
    CUDA_CHECK(cudaMalloc(&d_kv_slab_, kv_bytes));
    d_k_slab_ = d_kv_slab_;
    d_v_slab_ = d_kv_slab_ + half_elems * kv_elem_bytes;
    if (use_fp8_kv_) {
      const std::size_t sc_groups = (cfg_.headDim == 128) ? 4 : 1;
      const std::size_t sc_elems = (half_elems / static_cast<std::size_t>(cfg_.headDim)) * sc_groups;
      CUDA_CHECK(cudaMalloc(&d_kv_scale_slab_, 2 * sc_elems * sizeof(__half)));
      d_k_scale_slab_ = d_kv_scale_slab_;
      d_v_scale_slab_ = d_kv_scale_slab_ + sc_elems;
    } else {
      d_k_scale_slab_ = nullptr;
      d_v_scale_slab_ = nullptr;
    }

    // Set L2 persistence window on KV slab where hardware/driver supports it (non-fatal if unsupported).
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess && prop.persistingL2CacheMaxSize > 0 && prop.accessPolicyMaxWindowSize > 0) {
      const std::size_t persist_bytes = std::min<std::size_t>(prop.persistingL2CacheMaxSize, 16ULL * 1024 * 1024);
      if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persist_bytes) == cudaSuccess) {
        cudaStreamAttrValue attr{};
        const std::size_t win_bytes = std::min<std::size_t>(kv_bytes, static_cast<std::size_t>(prop.accessPolicyMaxWindowSize));
        attr.accessPolicyWindow.base_ptr = static_cast<void*>(d_kv_slab_);
        attr.accessPolicyWindow.num_bytes = win_bytes;
        attr.accessPolicyWindow.hitRatio = (win_bytes > persist_bytes) ? std::max(0.1f, static_cast<float>(persist_bytes) / static_cast<float>(win_bytes)) : 1.0f;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        cudaStreamSetAttribute(stream_, cudaStreamAttributeAccessPolicyWindow, &attr);
      }
    }

    if (new_slots > kv_slot_cap_) {
      if (d_pref_k_ptrs_) cudaFree(d_pref_k_ptrs_);
      if (d_pref_v_ptrs_) cudaFree(d_pref_v_ptrs_);
      if (d_pref_ks_ptrs_) cudaFree(d_pref_ks_ptrs_);
      if (d_pref_vs_ptrs_) cudaFree(d_pref_vs_ptrs_);
      if (d_slot_pref_len_) cudaFree(d_slot_pref_len_);
      CUDA_CHECK(cudaMalloc(&d_pref_k_ptrs_, new_slots * sizeof(void*)));
      CUDA_CHECK(cudaMalloc(&d_pref_v_ptrs_, new_slots * sizeof(void*)));
      CUDA_CHECK(cudaMalloc(&d_pref_ks_ptrs_, new_slots * sizeof(__half*)));
      CUDA_CHECK(cudaMalloc(&d_pref_vs_ptrs_, new_slots * sizeof(__half*)));
      CUDA_CHECK(cudaMalloc(&d_slot_pref_len_, new_slots * sizeof(int)));
    }
    kv_slot_cap_ = new_slots;
    kv_seq_cap_ = new_seq;
  }

  void ensurePenBitsSlots(std::size_t num_slots) {
    pen_words_per_slot_ = (cfg_.vocabSize + 31) / 32;
    if (num_slots <= pen_bits_slots_) return;
    invalidateGraphs();
    if (d_pen_bits_) cudaFree(d_pen_bits_);
    const std::size_t total_words = num_slots * static_cast<std::size_t>(pen_words_per_slot_);
    CUDA_CHECK(cudaMalloc(&d_pen_bits_, total_words * sizeof(std::uint32_t)));
    CUDA_CHECK(cudaMemsetAsync(d_pen_bits_, 0, total_words * sizeof(std::uint32_t), stream_));
    pen_bits_slots_ = num_slots;
  }

  void ensureScratch(std::size_t M, std::size_t M_lm) {
    if (M > scratch_m_) {
      invalidateGraphs();
      const std::size_t new_m = std::max<std::size_t>(M, 16);
      auto reallocBuf = [](auto*& ptr, std::size_t bytes) {
        if (ptr) cudaFree(ptr);
        CUDA_CHECK(cudaMalloc(&ptr, bytes));
      };
      const int H = cfg_.hiddenSize;
      const int q_dim = cfg_.numAttentionHeads * cfg_.headDim;
      const int kv_dim = cfg_.numKeyValueHeads * cfg_.headDim;
      const int max_splits = 8;
      reallocBuf(d_in_ids_, new_m * sizeof(std::int32_t));
      reallocBuf(d_pos_ids_, new_m * sizeof(std::int32_t));
      reallocBuf(d_slot_ids_, new_m * sizeof(int));
      reallocBuf(d_kv_wpos_, new_m * sizeof(int));
      reallocBuf(d_hidden_h_, new_m * H * sizeof(__half));
      reallocBuf(d_normed_h_, new_m * H * sizeof(__half));
      reallocBuf(d_qkv_h_, new_m * (q_dim + 2 * kv_dim) * sizeof(__half));
      reallocBuf(d_q_h_, new_m * q_dim * sizeof(__half));
      reallocBuf(d_attn_h_, new_m * q_dim * sizeof(__half));
      reallocBuf(d_split_m_, new_m * cfg_.numAttentionHeads * max_splits * sizeof(float));
      reallocBuf(d_split_l_, new_m * cfg_.numAttentionHeads * max_splits * sizeof(float));
      reallocBuf(d_split_o_, new_m * cfg_.numAttentionHeads * max_splits * cfg_.headDim * sizeof(float));
      reallocBuf(d_branch_h_, new_m * H * sizeof(__half));
      reallocBuf(d_branch_f_, new_m * H * sizeof(float));
      reallocBuf(d_act_h_, new_m * max_inter_ * sizeof(__half));
      if (has_moe_) {
        const int top_k = std::max(1, cfg_.numExpertsPerTok > 0 ? cfg_.numExpertsPerTok : static_cast<int>(moe_hdr_.topK));
        const int E = static_cast<int>(moe_hdr_.numExperts);
        const int moe_i = static_cast<int>(moe_hdr_.moeInterSize);
        const std::size_t max_a = new_m * static_cast<std::size_t>(top_k);
        reallocBuf(d_moe_top_exp_, max_a * sizeof(int));
        reallocBuf(d_moe_top_w_, max_a * sizeof(float));
        reallocBuf(d_moe_tile_exp_, max_a * sizeof(int));
        reallocBuf(d_moe_tile_m0_, max_a * sizeof(int));
        reallocBuf(d_moe_tile_cnt_, max_a * sizeof(int));
        reallocBuf(d_moe_num_tiles_, sizeof(int));
        reallocBuf(d_moe_sorted_tok_, max_a * sizeof(int));
        reallocBuf(d_moe_sorted_w_, max_a * sizeof(float));
        reallocBuf(d_moe_act_h_, max_a * moe_i * sizeof(__half));
        reallocBuf(d_router_probs_, new_m * static_cast<std::size_t>(E) * sizeof(float));
        reallocBuf(d_router_scores_, new_m * static_cast<std::size_t>(E) * sizeof(float));
        reallocBuf(d_moe_work_ctr_, 2 * sizeof(int));
      }
      scratch_m_ = new_m;
    }
    if (M_lm > scratch_lm_) {
      invalidateGraphs();
      const std::size_t new_lm = std::max<std::size_t>(M_lm, 16);
      auto reallocBuf = [](auto*& ptr, std::size_t bytes) {
        if (ptr) cudaFree(ptr);
        CUDA_CHECK(cudaMalloc(&ptr, bytes));
      };
      const std::size_t max_n_chunks = static_cast<std::size_t>((cfg_.vocabSize + 15) / 16);
      reallocBuf(d_next_tokens_, new_lm * sizeof(std::int32_t));
      reallocBuf(d_next_logits_, new_lm * sizeof(float));
      reallocBuf(d_next_max_probs_, new_lm * sizeof(float));
      reallocBuf(d_draft_check_toks_, new_lm * sizeof(std::int32_t));
      reallocBuf(d_draft_logits_, new_lm * sizeof(float));
      reallocBuf(d_lm_indices_, new_lm * sizeof(int));
      reallocBuf(d_lm_slots_, new_lm * sizeof(int));
      reallocBuf(d_perm_orig_, new_lm * sizeof(int));
      reallocBuf(d_perm_tokens_, new_lm * sizeof(std::int32_t));
      reallocBuf(d_lm_hidden_h_, new_lm * cfg_.hiddenSize * sizeof(__half));
      reallocBuf(d_extra_pen_offs_, new_lm * sizeof(int));
      reallocBuf(d_extra_pen_cnts_, new_lm * sizeof(int));
      reallocBuf(d_argmax_vals_, new_lm * max_n_chunks * sizeof(float));
      reallocBuf(d_argmax_idx_, new_lm * max_n_chunks * sizeof(int));
      reallocBuf(d_argmax_sums_, new_lm * max_n_chunks * sizeof(float));
      scratch_lm_ = new_lm;
    }
    if (extra_pen_cap_ < M * 64) {
      invalidateGraphs();
      if (d_extra_pen_ids_) cudaFree(d_extra_pen_ids_);
      extra_pen_cap_ = std::max<std::size_t>(M * 64, 4096);
      CUDA_CHECK(cudaMalloc(&d_extra_pen_ids_, extra_pen_cap_ * sizeof(std::int32_t)));
    }
  }

  template <bool FusedSwiglu, typename OutT>
  void launchQ4Matmul(const __half* x, const uint4* wq, const __half* ws,
                      const __half* bias, int M, int N_out, int K, OutT* out) {
    if (M == 1) {
      const std::size_t smem_bytes = static_cast<std::size_t>(K) * sizeof(__half);
      q4GemvRepackedKernel<4, 1, FusedSwiglu, OutT><<<(N_out + 15) / 16, 128, smem_bytes, stream_>>>(
          x, wq, ws, bias, 1, N_out, K, out);
    } else if (M <= 3 && static_cast<std::size_t>(M) * K * sizeof(__half) <= 32768) {
      const std::size_t smem_bytes = static_cast<std::size_t>(M) * K * sizeof(__half);
      if (M == 2) {
        q4GemvRepackedKernel<4, 2, FusedSwiglu, OutT><<<(N_out + 15) / 16, 128, smem_bytes, stream_>>>(
            x, wq, ws, bias, 2, N_out, K, out);
      } else {
        q4GemvRepackedKernel<4, 3, FusedSwiglu, OutT><<<(N_out + 15) / 16, 128, smem_bytes, stream_>>>(
            x, wq, ws, bias, 3, N_out, K, out);
      }
    } else if (M <= 16) {
      constexpr int bn = FusedSwiglu ? 64 : 128;
      q4GemmMmaKernel<16, 1, 4, FusedSwiglu, OutT><<<dim3((N_out + bn - 1) / bn, (M + 15) / 16), 128, 0, stream_>>>(
          x, wq, ws, bias, M, N_out, K, out);
    } else if (M > 128 && use_mma_) {
      constexpr int bn = FusedSwiglu ? 64 : 128;
      q4GemmMma64x128Kernel<FusedSwiglu, OutT><<<dim3((N_out + bn - 1) / bn, (M + 63) / 64), 256, 0, stream_>>>(
          x, wq, ws, bias, M, N_out, K, out);
    } else {
      constexpr int bn = FusedSwiglu ? 32 : 64;
      q4GemmMmaKernel<32, 2, 2, FusedSwiglu, OutT><<<dim3((N_out + bn - 1) / bn, (M + 31) / 32), 128, 0, stream_>>>(
          x, wq, ws, bias, M, N_out, K, out);
    }
  }

  template <bool FusedSwiglu, typename OutT>
  void launchQ2G16Matmul(const __half* x, const uint2* wq, const __half* ws,
                         const __half* bias, int M, int N_out, int K, OutT* out) {
    if (M == 1) {
      const std::size_t smem_bytes = static_cast<std::size_t>(K) * sizeof(__half);
      q2G16GemvRepackedKernel<4, 1, FusedSwiglu, OutT><<<(N_out + 15) / 16, 128, smem_bytes, stream_>>>(
          x, wq, ws, bias, 1, N_out, K, out);
    } else if (M <= 3 && static_cast<std::size_t>(M) * K * sizeof(__half) <= 32768) {
      const std::size_t smem_bytes = static_cast<std::size_t>(M) * K * sizeof(__half);
      if (M == 2) {
        q2G16GemvRepackedKernel<4, 2, FusedSwiglu, OutT><<<(N_out + 15) / 16, 128, smem_bytes, stream_>>>(
            x, wq, ws, bias, 2, N_out, K, out);
      } else {
        q2G16GemvRepackedKernel<4, 3, FusedSwiglu, OutT><<<(N_out + 15) / 16, 128, smem_bytes, stream_>>>(
            x, wq, ws, bias, 3, N_out, K, out);
      }
    } else if (M <= 16) {
      constexpr int bn = FusedSwiglu ? 64 : 128;
      q2G16GemmMmaKernel<16, 1, 4, FusedSwiglu, OutT><<<dim3((N_out + bn - 1) / bn, (M + 15) / 16), 128, 0, stream_>>>(
          x, wq, ws, bias, M, N_out, K, out);
    } else {
      constexpr int bn = FusedSwiglu ? 32 : 64;
      q2G16GemmMmaKernel<32, 2, 2, FusedSwiglu, OutT><<<dim3((N_out + bn - 1) / bn, (M + 31) / 32), 128, 0, stream_>>>(
          x, wq, ws, bias, M, N_out, K, out);
    }
  }

  template <bool FusedSwiglu, typename OutT>
  void launchDenseMatmul(const __half* x, const DeviceMatrix& dm,
                         const __half* bias, int M, int N_out, int K, OutT* out) {
    if (dm.kind == DenseQuantKind::Q2 || dm.kind == DenseQuantKind::Q2G16) {
      launchQ2G16Matmul<FusedSwiglu, OutT>(x, dm.q2, dm.s, bias, M, N_out, K, out);
    } else {
      launchQ4Matmul<FusedSwiglu, OutT>(x, dm.q4, dm.s, bias, M, N_out, K, out);
    }
  }

  void launchRmsNorm(const __half* x, const __half* w, int M, int H, float eps, __half* out) {
    if (H == 2048) {
      rmsNormHalfWarpKernel<8><<<M, 32, 0, stream_>>>(x, w, H, eps, out);
    } else if (H <= 4096 && (H & 255) == 0) {
      rmsNormHalfWarpKernel<0><<<M, 32, 0, stream_>>>(x, w, H, eps, out);
    } else {
      rmsNormHalfKernel<<<M, 256, 0, stream_>>>(x, w, H, eps, out);
    }
  }

  template <typename BranchT>
  void launchSkipRmsNorm(__half* res, const BranchT* br, const __half* w, int M, int H, float eps, __half* out) {
    if (H == 2048) {
      skipRmsNormHalfWarpKernel<8, BranchT><<<M, 32, 0, stream_>>>(res, br, w, H, eps, out);
    } else if (H <= 4096 && (H & 255) == 0) {
      skipRmsNormHalfWarpKernel<0, BranchT><<<M, 32, 0, stream_>>>(res, br, w, H, eps, out);
    } else {
      skipRmsNormHalfKernel<BranchT><<<M, 256, 0, stream_>>>(res, br, w, H, eps, out);
    }
  }

  void encodeTransformerPass(int M, int num_splits, float moe_thresh, int moe_min_k) {
    const int H = cfg_.hiddenSize;
    const int q_dim = cfg_.numAttentionHeads * cfg_.headDim;
    const int kv_dim = cfg_.numKeyValueHeads * cfg_.headDim;
    const int qkv_dim = q_dim + 2 * kv_dim;
    const int total_heads = cfg_.numAttentionHeads + 2 * cfg_.numKeyValueHeads;
    const int rope_threads = std::max(32, cfg_.headDim / 2);

    gatherEmbQ4HalfKernel<<<dim3((H + 255) / 256, M), 256, 0, stream_>>>(
        d_emb_q4_, d_emb_s_h_, d_in_ids_, H, cfg_.vocabSize, M, d_hidden_h_);
    launchRmsNorm(d_hidden_h_, layers_[0].ln1, M, H, cfg_.rmsNormEps, d_normed_h_);

    for (int l = 0; l < cfg_.numHiddenLayers; ++l) {
      const auto& ly = layers_[l];
      const int inter = ly.inter;

      launchDenseMatmul<false>(d_normed_h_, ly.qkv, ly.qkv_bias, M, qkv_dim, H, d_qkv_h_);

      auto launchRopeGqa = [&](auto fp8_tag) {
        constexpr bool kFp8 = decltype(fp8_tag)::value;
        hunyuanRopeQkNormWriteKvHalfKernel<kFp8><<<dim3(total_heads, M), rope_threads, 0, stream_>>>(
            d_qkv_h_, d_pos_ids_, d_cos_h_, d_sin_h_, ly.qn, ly.kn,
            d_slot_ids_, d_kv_wpos_, d_slot_pref_len_,
            l, cfg_.numHiddenLayers, cfg_.numAttentionHeads, cfg_.numKeyValueHeads, cfg_.headDim, kv_seq_cap_,
            cfg_.rmsNormEps, cfg_.qkNormBeforeRope ? 1 : 0, M,
            d_q_h_, d_k_slab_, d_v_slab_, d_k_scale_slab_, d_v_scale_slab_);

        const int gqa_gs = cfg_.numAttentionHeads / std::max(1, cfg_.numKeyValueHeads);
        if (gqa_gs == 8) {
          gqaAttentionSplitHalfKernel<8, kFp8><<<dim3(cfg_.numKeyValueHeads, M, num_splits), cfg_.headDim, 0, stream_>>>(
              d_q_h_, d_k_slab_, d_v_slab_, d_k_scale_slab_, d_v_scale_slab_,
              d_pref_k_ptrs_, d_pref_v_ptrs_, d_pref_ks_ptrs_, d_pref_vs_ptrs_, d_slot_pref_len_,
              d_slot_ids_, d_kv_wpos_, l, cfg_.numHiddenLayers, M,
              cfg_.numAttentionHeads, cfg_.numKeyValueHeads, kv_seq_cap_, cfg_.headDim, num_splits,
              d_attn_h_, d_split_m_, d_split_l_, d_split_o_);
        } else if (gqa_gs == 4) {
          gqaAttentionSplitHalfKernel<4, kFp8><<<dim3(cfg_.numKeyValueHeads, M, num_splits), cfg_.headDim, 0, stream_>>>(
              d_q_h_, d_k_slab_, d_v_slab_, d_k_scale_slab_, d_v_scale_slab_,
              d_pref_k_ptrs_, d_pref_v_ptrs_, d_pref_ks_ptrs_, d_pref_vs_ptrs_, d_slot_pref_len_,
              d_slot_ids_, d_kv_wpos_, l, cfg_.numHiddenLayers, M,
              cfg_.numAttentionHeads, cfg_.numKeyValueHeads, kv_seq_cap_, cfg_.headDim, num_splits,
              d_attn_h_, d_split_m_, d_split_l_, d_split_o_);
        } else {
          gqaAttentionSplitHalfKernel<0, kFp8><<<dim3(cfg_.numKeyValueHeads, M, num_splits), cfg_.headDim, 0, stream_>>>(
              d_q_h_, d_k_slab_, d_v_slab_, d_k_scale_slab_, d_v_scale_slab_,
              d_pref_k_ptrs_, d_pref_v_ptrs_, d_pref_ks_ptrs_, d_pref_vs_ptrs_, d_slot_pref_len_,
              d_slot_ids_, d_kv_wpos_, l, cfg_.numHiddenLayers, M,
              cfg_.numAttentionHeads, cfg_.numKeyValueHeads, kv_seq_cap_, cfg_.headDim, num_splits,
              d_attn_h_, d_split_m_, d_split_l_, d_split_o_);
        }
      };
      if (use_fp8_kv_) launchRopeGqa(std::true_type{});
      else launchRopeGqa(std::false_type{});

      if (num_splits > 1) {
        gqaSplitReduceHalfKernel<<<dim3(cfg_.numAttentionHeads, M), cfg_.headDim, 0, stream_>>>(
            d_split_m_, d_split_l_, d_split_o_, M, cfg_.numAttentionHeads, cfg_.headDim, num_splits, d_attn_h_);
      }

      launchDenseMatmul<false>(d_attn_h_, ly.o, nullptr, M, H, q_dim, d_branch_h_);
      launchSkipRmsNorm<__half>(d_hidden_h_, d_branch_h_, ly.ln2, M, H, cfg_.rmsNormEps, d_normed_h_);

      // Fused Gate+Up+SwiGLU!
      launchDenseMatmul<true>(d_normed_h_, ly.gu, nullptr, M, inter, H, d_act_h_);

      if (ly.is_moe) {
        // Shared expert down writes float* d_branch_f_ directly (zero memset needed!)
        launchDenseMatmul<false>(d_act_h_, ly.d, nullptr, M, H, inter, d_branch_f_);

        const int E = static_cast<int>(moe_hdr_.numExperts);
        const int moe_i = static_cast<int>(moe_hdr_.moeInterSize);
        const int top_k = std::max(1, cfg_.numExpertsPerTok > 0 ? cfg_.numExpertsPerTok : static_cast<int>(moe_hdr_.topK));
        const float route_scale = cfg_.routerScalingFactor > 0.0f ? cfg_.routerScalingFactor : moe_hdr_.routeScale;
        const int num_assign = M * top_k;
        const int max_tiles = std::min(num_assign, E + (num_assign + 15) / 16);

        if (M >= 4 && use_mma_ && (H & 63) == 0 && H >= 64) {
          moeRouterGemmMmaKernel<<<dim3((E + 63) / 64, (M + 15) / 16), 128, 0, stream_>>>(
              d_normed_h_, ly.router_w, ly.router_bias, M, H, E, d_router_probs_, d_router_scores_);
        } else {
          moeRouterGemvHalfKernel<<<dim3((E + 3) / 4, M), 128, 0, stream_>>>(
              d_normed_h_, ly.router_w, ly.router_bias, M, H, E, d_router_probs_, d_router_scores_);
        }

        if (M == 1) {
          moeTopKAndScheduleSingleKernel<<<1, 32, 0, stream_>>>(
              d_router_probs_, d_router_scores_, E, top_k, route_scale, moe_thresh, moe_min_k,
              d_moe_tile_exp_, d_moe_tile_m0_, d_moe_tile_cnt_, d_moe_num_tiles_,
              d_moe_sorted_tok_, d_moe_sorted_w_, d_moe_work_ctr_);
        } else {
          moeTopKFromScoresKernel<<<M, 32, 0, stream_>>>(
              d_router_probs_, d_router_scores_, M, E, top_k, route_scale, moe_thresh, moe_min_k,
              d_moe_top_exp_, d_moe_top_w_);
          moeCountAndScheduleKernel<<<1, 256, 0, stream_>>>(
              d_moe_top_exp_, d_moe_top_w_, num_assign, E, top_k,
              d_moe_tile_exp_, d_moe_tile_m0_, d_moe_tile_cnt_, d_moe_num_tiles_,
              d_moe_sorted_tok_, d_moe_sorted_w_, d_moe_work_ctr_);
        }

        if (moe_repacked_) {
          auto launchRepSingle = [&](auto bits_tag, auto fused_tag) {
            constexpr int b_val = decltype(bits_tag)::value;
            constexpr bool f_val = decltype(fused_tag)::value;
            moeGateUpSwigluSingleKernel<b_val, f_val>
                <<<dim3((moe_i + 15) / 16, top_k), 128, 0, stream_>>>(
                    d_normed_h_, ly.d_moe_layer, moe_expert_stride_, moe_gate_q_bytes_, moe_gate_bytes_, moe_up_q_bytes_,
                    d_moe_tile_exp_, d_moe_num_tiles_, H, moe_i, d_moe_act_h_);
            moeDownAccumSingleKernel<b_val>
                <<<dim3((H + 63) / 64, top_k), 128, 0, stream_>>>(
                    d_moe_act_h_, ly.d_moe_layer, moe_expert_stride_, moe_gate_bytes_ + moe_up_bytes_, moe_down_q_bytes_,
                    d_moe_tile_exp_, d_moe_num_tiles_, d_moe_sorted_w_, H, moe_i, d_branch_f_);
          };
          auto launchRepWorkSteal = [&](auto bits_tag, auto fused_tag) {
            constexpr int b_val = decltype(bits_tag)::value;
            constexpr bool f_val = decltype(fused_tag)::value;
            const int gu_nx = (moe_i + 31) / 32;
            const int gu_workers = std::min(max_tiles * gu_nx, std::max(1, sm_count_ * 6));
            moeGroupedGateUpSwigluRepackedKernel<b_val, f_val>
                <<<gu_workers, 128, 0, stream_>>>(
                    d_normed_h_, ly.d_moe_layer, moe_expert_stride_, moe_gate_q_bytes_, moe_gate_bytes_, moe_up_q_bytes_,
                    d_moe_tile_exp_, d_moe_tile_m0_, d_moe_tile_cnt_, d_moe_num_tiles_, d_moe_sorted_tok_,
                    H, moe_i, gu_nx, &d_moe_work_ctr_[0], d_moe_act_h_);
            const int dn_nx = (H + 63) / 64;
            const int dn_workers = std::min(max_tiles * dn_nx, std::max(1, sm_count_ * 6));
            moeGroupedDownAccumRepackedKernel<b_val>
                <<<dn_workers, 128, 0, stream_>>>(
                    d_moe_act_h_, ly.d_moe_layer, moe_expert_stride_, moe_gate_bytes_ + moe_up_bytes_, moe_down_q_bytes_,
                    d_moe_tile_exp_, d_moe_tile_m0_, d_moe_tile_cnt_, d_moe_num_tiles_,
                    d_moe_sorted_tok_, d_moe_sorted_w_, H, moe_i, dn_nx, &d_moe_work_ctr_[1], d_branch_f_);
          };
          auto dispatchPair = [&](auto bits_tag, auto fused_tag) {
            if (M == 1 && moe_i <= 2048) launchRepSingle(bits_tag, fused_tag);
            else launchRepWorkSteal(bits_tag, fused_tag);
          };
          if (moe_hdr_.bits == 4) {
            if (moe_fused_gu_) dispatchPair(std::integral_constant<int, 4>{}, std::true_type{});
            else dispatchPair(std::integral_constant<int, 4>{}, std::false_type{});
          } else {
            if (moe_fused_gu_) dispatchPair(std::integral_constant<int, 2>{}, std::true_type{});
            else dispatchPair(std::integral_constant<int, 2>{}, std::false_type{});
          }
        } else {
          auto launchFbGu = [&](auto bits_tag, auto fp16_tag, auto fused_tag, auto g16_tag) {
            moeGroupedGateUpSwigluFallbackKernel<
                decltype(bits_tag)::value, decltype(fp16_tag)::value, decltype(fused_tag)::value, decltype(g16_tag)::value>
                <<<dim3((moe_i + 31) / 32, max_tiles), 128, 0, stream_>>>(
                    d_normed_h_, ly.d_moe_layer, moe_expert_stride_, moe_gate_q_bytes_, moe_gate_bytes_, moe_up_q_bytes_,
                    d_moe_tile_exp_, d_moe_tile_m0_, d_moe_tile_cnt_, d_moe_num_tiles_, d_moe_sorted_tok_,
                    H, moe_i, d_moe_act_h_);
          };
          auto launchFbDown = [&](auto bits_tag, auto fp16_tag, auto g16_tag) {
            moeGroupedDownAccumFallbackKernel<
                decltype(bits_tag)::value, decltype(fp16_tag)::value, decltype(g16_tag)::value>
                <<<dim3((H + 63) / 64, max_tiles), 128, 0, stream_>>>(
                    d_moe_act_h_, ly.d_moe_layer, moe_expert_stride_, moe_gate_bytes_ + moe_up_bytes_, moe_down_q_bytes_,
                    d_moe_tile_exp_, d_moe_tile_m0_, d_moe_tile_cnt_, d_moe_num_tiles_,
                    d_moe_sorted_tok_, d_moe_sorted_w_, H, moe_i, d_branch_f_);
          };
          auto dispatchFb = [&](auto bits_tag, auto fp16_tag, auto g16_tag) {
            if (moe_fused_gu_) launchFbGu(bits_tag, fp16_tag, std::true_type{}, g16_tag);
            else launchFbGu(bits_tag, fp16_tag, std::false_type{}, g16_tag);
            launchFbDown(bits_tag, fp16_tag, g16_tag);
          };
          if (moe_hdr_.bits == 4) {
            if (moe_fp16_scales_) dispatchFb(std::integral_constant<int, 4>{}, std::true_type{}, std::false_type{});
            else dispatchFb(std::integral_constant<int, 4>{}, std::false_type{}, std::false_type{});
          } else {
            if (moe_is_q2_g16_) {
              if (moe_fp16_scales_) dispatchFb(std::integral_constant<int, 2>{}, std::true_type{}, std::true_type{});
              else dispatchFb(std::integral_constant<int, 2>{}, std::false_type{}, std::true_type{});
            } else {
              if (moe_fp16_scales_) dispatchFb(std::integral_constant<int, 2>{}, std::true_type{}, std::false_type{});
              else dispatchFb(std::integral_constant<int, 2>{}, std::false_type{}, std::false_type{});
            }
          }
        }
        const __half* next_ln = (l + 1 < cfg_.numHiddenLayers) ? layers_[l + 1].ln1 : d_final_ln_h_;
        launchSkipRmsNorm<float>(d_hidden_h_, d_branch_f_, next_ln, M, H, cfg_.rmsNormEps, d_normed_h_);
      } else {
        launchDenseMatmul<false>(d_act_h_, ly.d, nullptr, M, H, inter, d_branch_h_);
        const __half* next_ln = (l + 1 < cfg_.numHiddenLayers) ? layers_[l + 1].ln1 : d_final_ln_h_;
        launchSkipRmsNorm<__half>(d_hidden_h_, d_branch_h_, next_ln, M, H, cfg_.rmsNormEps, d_normed_h_);
      }
    }
  }

  void launchShortlistLmHeadGroup(
      const __half* lm_x, const std::int32_t* d_sl, int count, int gm, int g_off,
      float rep_penalty, bool has_extra_pen, bool has_judge, bool need_probs,
      std::int32_t* d_out_toks, float* d_out_best_logits, float* d_out_draft_logits, float* d_out_max_probs,
      int single_slot = 0, const std::int32_t* single_extra_pen = nullptr, int single_ex_cnt = 0, int single_draft_tok = -1) {
    const int H = cfg_.hiddenSize;
    int argmax_chunks = 1;
    if (gm == 1) {
      argmax_chunks = (count + 15) / 16;
      const std::size_t smem_bytes = static_cast<std::size_t>(H) * sizeof(__half);
      shortlistLmHeadQ4HalfGemvArgmaxKernel<<<argmax_chunks, 256, smem_bytes, stream_>>>(
          lm_x, d_lm_q4_, d_lm_s_h_, d_sl,
          d_pen_bits_, (single_slot < 0) ? (d_lm_slots_ + g_off) : nullptr,
          pen_words_per_slot_, (single_slot < 0) ? 0 : single_slot,
          single_extra_pen, single_ex_cnt,
          rep_penalty, count, H, single_draft_tok,
          has_judge ? d_out_draft_logits : nullptr,
          d_argmax_vals_, d_argmax_idx_,
          need_probs ? d_argmax_sums_ : nullptr);
    } else if (gm >= 17 && use_mma_) {
      argmax_chunks = (count + 63) / 64;
      shortlistLmHeadQ4Mma64x64ArgmaxKernel<<<dim3(argmax_chunks, (gm + 63) / 64), 256, 0, stream_>>>(
          lm_x, d_lm_q4_, d_lm_s_h_, d_sl, d_pen_bits_, d_lm_slots_ + g_off,
          has_extra_pen ? d_extra_pen_ids_ : nullptr,
          has_extra_pen ? (d_extra_pen_offs_ + g_off) : nullptr,
          has_extra_pen ? (d_extra_pen_cnts_ + g_off) : nullptr,
          rep_penalty, gm, count, H, pen_words_per_slot_,
          has_judge ? (d_draft_check_toks_ + g_off) : nullptr,
          has_judge ? d_out_draft_logits : nullptr,
          d_argmax_vals_, d_argmax_idx_,
          need_probs ? d_argmax_sums_ : nullptr);
    } else {
      argmax_chunks = (count + 63) / 64;
      shortlistLmHeadQ4MmaArgmaxKernel<<<dim3(argmax_chunks, (gm + 15) / 16), 128, 0, stream_>>>(
          lm_x, d_lm_q4_, d_lm_s_h_, d_sl, d_pen_bits_, d_lm_slots_ + g_off,
          has_extra_pen ? d_extra_pen_ids_ : nullptr,
          has_extra_pen ? (d_extra_pen_offs_ + g_off) : nullptr,
          has_extra_pen ? (d_extra_pen_cnts_ + g_off) : nullptr,
          rep_penalty, gm, count, H, pen_words_per_slot_,
          has_judge ? (d_draft_check_toks_ + g_off) : nullptr,
          has_judge ? d_out_draft_logits : nullptr,
          d_argmax_vals_, d_argmax_idx_,
          need_probs ? d_argmax_sums_ : nullptr);
    }
    argmaxStage2Kernel<<<gm, 256, 0, stream_>>>(
        d_argmax_vals_, d_argmax_idx_, need_probs ? d_argmax_sums_ : nullptr,
        d_sl, argmax_chunks, gm,
        d_out_toks, has_judge ? d_out_best_logits : nullptr, need_probs ? d_out_max_probs : nullptr);
  }

  void encodeLmHeadPass(
      int M, int M_lm, const std::int32_t* d_sl, int count, float rep_penalty,
      bool has_lm_indices, bool has_extra_pen, bool has_judge, bool need_probs,
      std::int32_t* d_out_toks, float* d_out_best_logits, float* d_out_draft_logits, float* d_out_max_probs,
      int single_slot = 0) {
    const int H = cfg_.hiddenSize;
    const __half* lm_x = d_normed_h_;
    if (has_lm_indices) {
      gatherRowsHalfKernel<<<(M_lm * (H >> 1) + 255) / 256, 256, 0, stream_>>>(d_normed_h_, d_lm_indices_, M_lm, H, d_lm_hidden_h_);
      lm_x = d_lm_hidden_h_;
    }
    launchShortlistLmHeadGroup(lm_x, d_sl, count, M_lm, 0, rep_penalty, has_extra_pen, has_judge, need_probs,
                               d_out_toks, d_out_best_logits, d_out_draft_logits, d_out_max_probs, single_slot);
    (void)M;
  }

  void runTransformerGraphOrDirect(int M_exec, int num_splits, float moe_thresh, int moe_min_k) {
    if (M_exec <= 128) {
      CudaGraphKey gk{1, M_exec, 0, 0, num_splits, 0, false, moe_thresh < 1.0f, false};
      auto git = graph_cache_.find(gk);
      if (git == graph_cache_.end()) {
        cudaGraph_t graph = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
        encodeTransformerPass(M_exec, num_splits, moe_thresh, moe_min_k);
        CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
        cudaGraphExec_t exec = nullptr;
#if CUDART_VERSION >= 12000
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
#else
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
#endif
        cudaGraphDestroy(graph);
        git = graph_cache_.emplace(gk, exec).first;
      }
      CUDA_CHECK(cudaGraphLaunch(git->second, stream_));
    } else {
      encodeTransformerPass(M_exec, num_splits, moe_thresh, moe_min_k);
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
      const std::int32_t* const* lm_d_sls,
      const int* lm_sl_cnts,
      const std::int32_t* extra_pen_ids,
      const int* extra_pen_offs,
      const int* extra_pen_cnts,
      const std::int32_t* draft_check_toks,
      int M_lm,
      float rep_penalty,
      float moe_thresh,
      int moe_min_k,
      std::int32_t* out_next_tokens,
      float* out_next_logits,
      float* out_draft_logits,
      float* out_max_probs,
      int dummy_slot) {
    int max_wpos = 0;
    for (int i = 0; i < M; ++i) max_wpos = std::max(max_wpos, kv_write_pos[i]);
    const int num_splits =
        (M == 1) ? ((max_wpos >= 48) ? 8 : ((max_wpos >= 16) ? 4 : ((max_wpos >= 4) ? 2 : 1))) :
        (M <= 2) ? ((max_wpos >= 32) ? 8 : ((max_wpos >= 8) ? 4 : 1)) :
        (M <= 4) ? ((max_wpos >= 32) ? 4 : ((max_wpos >= 12) ? 2 : 1)) :
        (M <= 8 && max_wpos >= 48) ? 4 :
        (M <= 16 && max_wpos >= 96) ? 2 : 1;

    const int M_exec = (M <= 128 && M_lm > 0) ? bucketM(M) : M;

    if (M_exec > M) {
      std::vector<std::int32_t> p_toks(M_exec, 0), p_pos(M_exec, 0);
      std::vector<int> p_slots(M_exec, dummy_slot), p_wpos(M_exec, 0);
      std::memcpy(p_toks.data(), token_ids, M * sizeof(std::int32_t));
      std::memcpy(p_pos.data(), pos_ids, M * sizeof(std::int32_t));
      std::memcpy(p_slots.data(), slot_ids, M * sizeof(int));
      std::memcpy(p_wpos.data(), kv_write_pos, M * sizeof(int));
      CUDA_CHECK(cudaMemcpyAsync(d_in_ids_, p_toks.data(), M_exec * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(d_pos_ids_, p_pos.data(), M_exec * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(d_slot_ids_, p_slots.data(), M_exec * sizeof(int), cudaMemcpyHostToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(d_kv_wpos_, p_wpos.data(), M_exec * sizeof(int), cudaMemcpyHostToDevice, stream_));
    } else {
      CUDA_CHECK(cudaMemcpyAsync(d_in_ids_, token_ids, M * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(d_pos_ids_, pos_ids, M * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(d_slot_ids_, slot_ids, M * sizeof(int), cudaMemcpyHostToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(d_kv_wpos_, kv_write_pos, M * sizeof(int), cudaMemcpyHostToDevice, stream_));
    }

    if (M_lm <= 0 || !out_next_tokens) {
      encodeTransformerPass(M, num_splits, moe_thresh, moe_min_k);
      CUDA_CHECK(cudaStreamSynchronize(stream_));
      return;
    }

    const std::int32_t* common_sl = lm_d_sls[0];
    int common_cnt = lm_sl_cnts[0];
    bool same_sl = true;
    for (int i = 1; i < M_lm; ++i) {
      if (lm_d_sls[i] != common_sl || lm_sl_cnts[i] != common_cnt) { same_sl = false; break; }
    }

    const bool has_judge = (draft_check_toks != nullptr);
    const bool need_probs = (out_max_probs != nullptr);
    if (has_judge) {
      CUDA_CHECK(cudaMemcpyAsync(d_draft_check_toks_, draft_check_toks, M_lm * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_));
      std::vector<float> neg_inf(M_lm, -INFINITY);
      CUDA_CHECK(cudaMemcpyAsync(d_draft_logits_, neg_inf.data(), M_lm * sizeof(float), cudaMemcpyHostToDevice, stream_));
    }

    if (same_sl && M_lm == 1) {
      const int slot = lm_slots ? lm_slots[0] : 0;
      const int ex_cnt = extra_pen_cnts ? extra_pen_cnts[0] : 0;
      const int ex_off = extra_pen_offs ? extra_pen_offs[0] : 0;
      if (ex_cnt > 0 && extra_pen_ids) {
        if (static_cast<std::size_t>(ex_cnt) > extra_pen_cap_) {
          invalidateGraphs();
          cudaFree(d_extra_pen_ids_);
          extra_pen_cap_ = static_cast<std::size_t>(ex_cnt);
          CUDA_CHECK(cudaMalloc(&d_extra_pen_ids_, extra_pen_cap_ * sizeof(std::int32_t)));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_extra_pen_ids_, extra_pen_ids + ex_off, ex_cnt * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_));
      }

      const bool can_graph = (M == 1 && slot == 0 && ex_cnt == 0 && !has_judge && !need_probs);
      if (can_graph) {
        CudaGraphKey gk{0, 1, 1, common_cnt, num_splits, reinterpret_cast<std::uintptr_t>(common_sl), rep_penalty != 1.0f, moe_thresh < 1.0f};
        auto git = graph_cache_.find(gk);
        if (git == graph_cache_.end()) {
          cudaGraph_t graph = nullptr;
          CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
          encodeTransformerPass(1, num_splits, moe_thresh, moe_min_k);
          encodeLmHeadPass(1, 1, common_sl, common_cnt, rep_penalty, false, false, false, false,
                           d_next_tokens_, d_next_logits_, d_draft_logits_, d_next_max_probs_);
          CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
          cudaGraphExec_t exec = nullptr;
#if CUDART_VERSION >= 12000
          CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
#else
          CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
#endif
          cudaGraphDestroy(graph);
          git = graph_cache_.emplace(gk, exec).first;
        }
        CUDA_CHECK(cudaGraphLaunch(git->second, stream_));
      } else {
        runTransformerGraphOrDirect(M_exec, num_splits, moe_thresh, moe_min_k);
        const int H = cfg_.hiddenSize;
        const __half* lm_x = d_normed_h_;
        if (M_exec != 1 && lm_indices) {
          CUDA_CHECK(cudaMemcpyAsync(d_lm_indices_, lm_indices, sizeof(int), cudaMemcpyHostToDevice, stream_));
          gatherRowsHalfKernel<<<((H >> 1) + 255) / 256, 256, 0, stream_>>>(d_normed_h_, d_lm_indices_, 1, H, d_lm_hidden_h_);
          lm_x = d_lm_hidden_h_;
        }
        launchShortlistLmHeadGroup(lm_x, common_sl, common_cnt, 1, 0, rep_penalty, ex_cnt > 0, has_judge, need_probs,
                                   d_next_tokens_, d_next_logits_, d_draft_logits_, d_next_max_probs_,
                                   slot, (ex_cnt > 0) ? d_extra_pen_ids_ : nullptr, ex_cnt,
                                   has_judge ? draft_check_toks[0] : -1);
      }
    } else if (same_sl) {
      const bool need_gather = (M_lm != M) || [&]() {
        for (int i = 0; i < M_lm; ++i) if (lm_indices[i] != i) return true;
        return false;
      }();
      int total_ex = 0;
      for (int i = 0; i < M_lm; ++i) total_ex = std::max(total_ex, extra_pen_offs[i] + extra_pen_cnts[i]);

      if (!need_gather && total_ex == 0 && !has_judge && !need_probs && M_lm == M && M_exec <= 128) {
        if (M_exec > M_lm) {
          std::vector<int> p_slots(M_exec, dummy_slot);
          std::memcpy(p_slots.data(), lm_slots, M_lm * sizeof(int));
          CUDA_CHECK(cudaMemcpyAsync(d_lm_slots_, p_slots.data(), M_exec * sizeof(int), cudaMemcpyHostToDevice, stream_));
        } else {
          CUDA_CHECK(cudaMemcpyAsync(d_lm_slots_, lm_slots, M_lm * sizeof(int), cudaMemcpyHostToDevice, stream_));
        }
        CudaGraphKey gk{0, M_exec, M_exec, common_cnt, num_splits, reinterpret_cast<std::uintptr_t>(common_sl), rep_penalty != 1.0f, moe_thresh < 1.0f};
        auto git = graph_cache_.find(gk);
        if (git == graph_cache_.end()) {
          cudaGraph_t graph = nullptr;
          CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
          encodeTransformerPass(M_exec, num_splits, moe_thresh, moe_min_k);
          encodeLmHeadPass(M_exec, M_exec, common_sl, common_cnt, rep_penalty, false, false, false, false,
                           d_next_tokens_, d_next_logits_, d_draft_logits_, d_next_max_probs_);
          CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
          cudaGraphExec_t exec = nullptr;
#if CUDART_VERSION >= 12000
          CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
#else
          CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
#endif
          cudaGraphDestroy(graph);
          git = graph_cache_.emplace(gk, exec).first;
        }
        CUDA_CHECK(cudaGraphLaunch(git->second, stream_));
      } else {
        if (need_gather) {
          CUDA_CHECK(cudaMemcpyAsync(d_lm_indices_, lm_indices, M_lm * sizeof(int), cudaMemcpyHostToDevice, stream_));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_lm_slots_, lm_slots, M_lm * sizeof(int), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_extra_pen_offs_, extra_pen_offs, M_lm * sizeof(int), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_extra_pen_cnts_, extra_pen_cnts, M_lm * sizeof(int), cudaMemcpyHostToDevice, stream_));
        if (total_ex > 0 && extra_pen_ids) {
          if (static_cast<std::size_t>(total_ex) > extra_pen_cap_) {
            invalidateGraphs();
            cudaFree(d_extra_pen_ids_);
            extra_pen_cap_ = static_cast<std::size_t>(total_ex);
            CUDA_CHECK(cudaMalloc(&d_extra_pen_ids_, extra_pen_cap_ * sizeof(std::int32_t)));
          }
          CUDA_CHECK(cudaMemcpyAsync(d_extra_pen_ids_, extra_pen_ids, total_ex * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_));
        }
        runTransformerGraphOrDirect(M_exec, num_splits, moe_thresh, moe_min_k);
        encodeLmHeadPass(M_exec, M_lm, common_sl, common_cnt, rep_penalty, need_gather, total_ex > 0, has_judge, need_probs,
                         d_next_tokens_, d_next_logits_, d_draft_logits_, d_next_max_probs_);
      }
    } else {
      runTransformerGraphOrDirect(M_exec, num_splits, moe_thresh, moe_min_k);
      struct SlGroup {
        const std::int32_t* d_sl;
        int cnt;
        std::vector<int> orig_rows;
      };
      std::vector<SlGroup> groups;
      for (int i = 0; i < M_lm; ++i) {
        bool found = false;
        for (auto& g : groups) {
          if (g.d_sl == lm_d_sls[i] && g.cnt == lm_sl_cnts[i]) {
            g.orig_rows.push_back(i);
            found = true;
            break;
          }
        }
        if (!found) groups.push_back(SlGroup{lm_d_sls[i], lm_sl_cnts[i], {i}});
      }

      int total_ex = 0;
      for (int i = 0; i < M_lm; ++i) total_ex = std::max(total_ex, extra_pen_offs[i] + extra_pen_cnts[i]);
      if (total_ex > 0 && extra_pen_ids) {
        if (static_cast<std::size_t>(total_ex) > extra_pen_cap_) {
          cudaFree(d_extra_pen_ids_);
          extra_pen_cap_ = static_cast<std::size_t>(total_ex);
          CUDA_CHECK(cudaMalloc(&d_extra_pen_ids_, extra_pen_cap_ * sizeof(std::int32_t)));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_extra_pen_ids_, extra_pen_ids, total_ex * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_));
      }

      std::vector<int> p_idx, p_slots, p_ex_offs, p_ex_cnts, p_orig;
      std::vector<std::int32_t> p_checks;
      p_idx.reserve(M_lm); p_slots.reserve(M_lm); p_ex_offs.reserve(M_lm); p_ex_cnts.reserve(M_lm); p_orig.reserve(M_lm);
      if (has_judge) p_checks.reserve(M_lm);
      std::vector<int> group_offs;
      group_offs.reserve(groups.size());

      for (const auto& g : groups) {
        group_offs.push_back(static_cast<int>(p_orig.size()));
        for (int r : g.orig_rows) {
          p_orig.push_back(r);
          p_idx.push_back(lm_indices[r]);
          p_slots.push_back(lm_slots[r]);
          p_ex_offs.push_back(extra_pen_offs[r]);
          p_ex_cnts.push_back(extra_pen_cnts[r]);
          if (has_judge) p_checks.push_back(draft_check_toks[r]);
        }
      }

      CUDA_CHECK(cudaMemcpyAsync(d_lm_indices_, p_idx.data(), M_lm * sizeof(int), cudaMemcpyHostToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(d_lm_slots_, p_slots.data(), M_lm * sizeof(int), cudaMemcpyHostToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(d_extra_pen_offs_, p_ex_offs.data(), M_lm * sizeof(int), cudaMemcpyHostToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(d_extra_pen_cnts_, p_ex_cnts.data(), M_lm * sizeof(int), cudaMemcpyHostToDevice, stream_));
      if (has_judge) {
        CUDA_CHECK(cudaMemcpyAsync(d_draft_check_toks_, p_checks.data(), M_lm * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_));
      }

      const int H = cfg_.hiddenSize;
      for (std::size_t gi = 0; gi < groups.size(); ++gi) {
        const auto& g = groups[gi];
        const int g_off = group_offs[gi];
        const int gm = static_cast<int>(g.orig_rows.size());
        gatherRowsHalfKernel<<<(gm * (H >> 1) + 255) / 256, 256, 0, stream_>>>(
            d_normed_h_, d_lm_indices_ + g_off, gm, H, d_lm_hidden_h_);
        const int r0 = g.orig_rows[0];
        launchShortlistLmHeadGroup(
            d_lm_hidden_h_, g.d_sl, g.cnt, gm, g_off,
            rep_penalty, total_ex > 0, has_judge, need_probs,
            d_next_tokens_ + g_off,
            has_judge ? (d_next_logits_ + g_off) : nullptr,
            has_judge ? (d_draft_logits_ + g_off) : nullptr,
            need_probs ? (d_next_max_probs_ + g_off) : nullptr,
            lm_slots[r0],
            (total_ex > 0 && extra_pen_cnts[r0] > 0) ? (d_extra_pen_ids_ + extra_pen_offs[r0]) : nullptr,
            (total_ex > 0) ? extra_pen_cnts[r0] : 0,
            has_judge ? draft_check_toks[r0] : -1);
      }

      std::vector<std::int32_t> p_out_toks(M_lm);
      std::vector<float> p_out_logits(M_lm), p_out_draft(M_lm), p_out_probs(M_lm);
      CUDA_CHECK(cudaMemcpyAsync(p_out_toks.data(), d_next_tokens_, M_lm * sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream_));
      if (has_judge && out_next_logits && out_draft_logits) {
        CUDA_CHECK(cudaMemcpyAsync(p_out_logits.data(), d_next_logits_, M_lm * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(p_out_draft.data(), d_draft_logits_, M_lm * sizeof(float), cudaMemcpyDeviceToHost, stream_));
      }
      if (need_probs && out_max_probs) {
        CUDA_CHECK(cudaMemcpyAsync(p_out_probs.data(), d_next_max_probs_, M_lm * sizeof(float), cudaMemcpyDeviceToHost, stream_));
      }
      CUDA_CHECK(cudaStreamSynchronize(stream_));
      for (int k = 0; k < M_lm; ++k) {
        const int r = p_orig[k];
        out_next_tokens[r] = p_out_toks[k];
        if (has_judge && out_next_logits && out_draft_logits) {
          out_next_logits[r] = p_out_logits[k];
          out_draft_logits[r] = p_out_draft[k];
        }
        if (need_probs && out_max_probs) {
          out_max_probs[r] = p_out_probs[k];
        }
      }
      return;
    }

    CUDA_CHECK(cudaMemcpyAsync(out_next_tokens, d_next_tokens_, M_lm * sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream_));
    if (has_judge && out_next_logits && out_draft_logits) {
      CUDA_CHECK(cudaMemcpyAsync(out_next_logits, d_next_logits_, M_lm * sizeof(float), cudaMemcpyDeviceToHost, stream_));
      CUDA_CHECK(cudaMemcpyAsync(out_draft_logits, d_draft_logits_, M_lm * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    }
    if (need_probs && out_max_probs) {
      CUDA_CHECK(cudaMemcpyAsync(out_max_probs, d_next_max_probs_, M_lm * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
  }

  std::string device_name_;
  int sm_count_ = 16;
  bool use_mma_ = false;
  bool use_fp8_kv_ = false;
  cudaStream_t stream_ = nullptr;
  Manifest manifest_;
  ArchConfig cfg_;
  MappedDataFile mapped_;
  MappedDataFile moe_mapped_;
  CudaMoeHeader moe_hdr_{};
  bool has_moe_ = false;
  bool moe_fp16_scales_ = false;
  bool moe_fused_gu_ = false;
  bool moe_is_q2_g16_ = false;
  bool moe_in_vram_ = false;
  bool moe_repacked_ = false;
  bool moe_host_registered_ = false;
  void* h_moe_pinned_ = nullptr;
  const std::uint8_t* d_moe_mapped_base_ = nullptr;
  std::size_t moe_gate_q_bytes_ = 0, moe_gate_bytes_ = 0;
  std::size_t moe_up_q_bytes_ = 0, moe_up_bytes_ = 0;
  std::size_t moe_down_q_bytes_ = 0, moe_down_bytes_ = 0;
  std::size_t moe_expert_stride_ = 0, moe_layer_bytes_ = 0;
  int max_inter_ = 0;

  std::uint8_t* d_dense_weights_ = nullptr;
  std::uint8_t* d_repacked_arena_ = nullptr;
  std::uint8_t* d_moe_all_ = nullptr;
  std::uint8_t* d_emb_q4_ = nullptr;
  __half* d_emb_s_h_ = nullptr;
  __half* d_cos_h_ = nullptr;
  __half* d_sin_h_ = nullptr;
  __half* d_final_ln_h_ = nullptr;
  std::uint8_t* d_lm_q4_ = nullptr;
  __half* d_lm_s_h_ = nullptr;
  std::vector<DeviceLayer> layers_;

  int max_seq_ = 2048;
  int kv_seq_cap_ = 0;
  std::size_t kv_slot_cap_ = 0;
  std::uint8_t* d_kv_slab_ = nullptr;
  std::uint8_t* d_k_slab_ = nullptr;
  std::uint8_t* d_v_slab_ = nullptr;
  __half* d_kv_scale_slab_ = nullptr;
  __half* d_k_scale_slab_ = nullptr;
  __half* d_v_scale_slab_ = nullptr;
  const void** d_pref_k_ptrs_ = nullptr;
  const void** d_pref_v_ptrs_ = nullptr;
  const __half** d_pref_ks_ptrs_ = nullptr;
  const __half** d_pref_vs_ptrs_ = nullptr;
  int* d_slot_pref_len_ = nullptr;

  std::uint32_t* d_pen_bits_ = nullptr;
  int pen_words_per_slot_ = 0;
  std::size_t pen_bits_slots_ = 0;

  std::size_t scratch_m_ = 0, scratch_lm_ = 0, extra_pen_cap_ = 0;
  std::int32_t* d_in_ids_ = nullptr;
  std::int32_t* d_pos_ids_ = nullptr;
  int* d_slot_ids_ = nullptr;
  int* d_kv_wpos_ = nullptr;
  std::int32_t* d_next_tokens_ = nullptr;
  float* d_next_logits_ = nullptr;
  float* d_next_max_probs_ = nullptr;
  std::int32_t* d_draft_check_toks_ = nullptr;
  float* d_draft_logits_ = nullptr;
  int* d_lm_indices_ = nullptr;
  int* d_lm_slots_ = nullptr;
  int* d_perm_orig_ = nullptr;
  std::int32_t* d_perm_tokens_ = nullptr;
  std::int32_t* d_extra_pen_ids_ = nullptr;
  int* d_extra_pen_offs_ = nullptr;
  int* d_extra_pen_cnts_ = nullptr;

  __half* d_hidden_h_ = nullptr;
  __half* d_normed_h_ = nullptr;
  __half* d_lm_hidden_h_ = nullptr;
  __half* d_qkv_h_ = nullptr;
  __half* d_q_h_ = nullptr;
  __half* d_attn_h_ = nullptr;
  float* d_split_m_ = nullptr;
  float* d_split_l_ = nullptr;
  float* d_split_o_ = nullptr;
  __half* d_branch_h_ = nullptr;
  float* d_branch_f_ = nullptr;
  __half* d_act_h_ = nullptr;

  int* d_moe_top_exp_ = nullptr;
  float* d_moe_top_w_ = nullptr;
  int* d_moe_tile_exp_ = nullptr;
  int* d_moe_tile_m0_ = nullptr;
  int* d_moe_tile_cnt_ = nullptr;
  int* d_moe_num_tiles_ = nullptr;
  int* d_moe_sorted_tok_ = nullptr;
  float* d_moe_sorted_w_ = nullptr;
  __half* d_moe_act_h_ = nullptr;
  float* d_router_probs_ = nullptr;
  float* d_router_scores_ = nullptr;
  int* d_moe_work_ctr_ = nullptr;

  float* d_argmax_vals_ = nullptr;
  int* d_argmax_idx_ = nullptr;
  float* d_argmax_sums_ = nullptr;
  std::int32_t* d_stop_ids_ = nullptr;
  std::size_t stop_ids_cap_ = 0;
  std::int32_t* d_multi_toks_ = nullptr;
  std::size_t multi_toks_cap_ = 0;
  int* d_multi_stopped_ = nullptr;
  std::size_t multi_stopped_cap_ = 0;

  std::list<CudaPrefixEntry> prefix_lru_;
  std::unordered_map<std::uint64_t, ShortlistDevEntry> shortlist_cache_;
  std::unordered_map<CudaGraphKey, cudaGraphExec_t, CudaGraphKeyHash> graph_cache_;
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
        float min_prob = 1.0f, mean_prob = 0.0f;
        engine->translate(single_req, tokens, prefix_hit, forward_calls, accepted_drafts, prefill_ms, decode_ms,
                          single_req.returnProbStats ? &min_prob : nullptr,
                          single_req.returnProbStats ? &mean_prob : nullptr);
        sendFrameOk(tokens, prefix_hit, forward_calls, accepted_drafts, prefill_ms, decode_ms,
                    single_req.returnProbStats, min_prob, mean_prob);
      } else if (cmd == 3) {
        std::vector<float> item_min, item_mean;
        if (batch_req.returnProbStats) {
          item_min.assign(batch_req.items.size(), 1.0f);
          item_mean.assign(batch_req.items.size(), 0.0f);
        }
        engine->translateBatch(batch_req, batch_tokens, prefix_hit, forward_calls, accepted_drafts, prefill_ms, decode_ms,
                               batch_req.returnProbStats ? item_min.data() : nullptr,
                               batch_req.returnProbStats ? item_mean.data() : nullptr);
        sendBatchFrameOk(batch_tokens, prefix_hit, forward_calls, accepted_drafts, prefill_ms, decode_ms,
                         batch_req.returnProbStats,
                         batch_req.returnProbStats ? item_min.data() : nullptr,
                         batch_req.returnProbStats ? item_mean.data() : nullptr);
      }
    } catch (const std::exception& e) {
      sendFrameErr(e.what());
    }
  }
  return 0;
}
