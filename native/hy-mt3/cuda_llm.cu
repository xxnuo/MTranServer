#include "gpu_protocol.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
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

// --- CUDA Kernels ---

__global__ void gatherEmbQ4Kernel(
    const std::uint8_t* __restrict__ emb_q4,
    const float* __restrict__ emb_scales,
    const std::int32_t* __restrict__ input_ids,
    int H,
    int V,
    int S,
    float* __restrict__ out) {
  const int s = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= S || d >= H) return;
  const int tok = input_ids[s];
  if (tok < 0 || tok >= V) {
    out[s * H + d] = 0.0f;
    return;
  }
  const int nb = H >> 6;
  const int blk = d >> 6;
  const int in_blk = d & 63;
  const std::uint8_t byte_val = emb_q4[static_cast<std::size_t>(tok) * (H >> 1) + (blk << 5) + (in_blk >> 1)];
  const int nib = (in_blk & 1) ? (byte_val >> 4) : (byte_val & 0x0F);
  const float sc = emb_scales[static_cast<std::size_t>(tok) * nb + blk];
  out[s * H + d] = static_cast<float>(nib - 8) * sc;
}

__global__ void rmsNormKernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    int H,
    float eps,
    float* __restrict__ out) {
  const int s = blockIdx.x;
  const int tid = threadIdx.x;
  const float* xs = x + static_cast<std::size_t>(s) * H;
  float* os = out + static_cast<std::size_t>(s) * H;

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
  const int s = blockIdx.x;
  const int tid = threadIdx.x;
  float* rs = residual + static_cast<std::size_t>(s) * H;
  const float* bs = branch_out + static_cast<std::size_t>(s) * H;
  float* ns = normed_out + static_cast<std::size_t>(s) * H;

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

__device__ __forceinline__ float dotU4SharedXBankFree(uint4 packed, const float* __restrict__ sx_swiz) {
  float bsum = 0.0f;
  const std::uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
  #pragma unroll
  for (int w = 0; w < 4; ++w) {
    const std::uint32_t p = words[w];
    const float* s = sx_swiz + w * 8;
    bsum += static_cast<float>(static_cast<int>((p) & 0x0Fu) - 8) * s[0];
    bsum += static_cast<float>(static_cast<int>((p >> 4) & 0x0Fu) - 8) * s[1];
    bsum += static_cast<float>(static_cast<int>((p >> 8) & 0x0Fu) - 8) * s[2];
    bsum += static_cast<float>(static_cast<int>((p >> 12) & 0x0Fu) - 8) * s[3];
    bsum += static_cast<float>(static_cast<int>((p >> 16) & 0x0Fu) - 8) * s[4];
    bsum += static_cast<float>(static_cast<int>((p >> 20) & 0x0Fu) - 8) * s[5];
    bsum += static_cast<float>(static_cast<int>((p >> 24) & 0x0Fu) - 8) * s[6];
    bsum += static_cast<float>(static_cast<int>((p >> 28) & 0x0Fu) - 8) * s[7];
  }
  return bsum;
}

// Decode (S == 1) Q4_block64 GEMV: bank-conflict-free shared x cache + uint4 weight loads.
__global__ void q4GemvSharedXKernel(
    const float* __restrict__ x,
    const std::uint8_t* __restrict__ w_q4,
    const float* __restrict__ w_scales,
    const float* __restrict__ bias,
    int N,
    int K,
    float* __restrict__ out) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int row = blockIdx.x * 8 + warp_id;

  __shared__ float sx[2112];
  const int nb = K >> 6;
  const bool valid_row = (row < N);
  const uint4* row_u4 = valid_row
      ? reinterpret_cast<const uint4*>(w_q4 + static_cast<std::size_t>(row) * (nb << 5))
      : nullptr;
  const float* row_s = valid_row ? (w_scales + static_cast<std::size_t>(row) * nb) : nullptr;

  float acc = 0.0f;
  for (int k0 = 0; k0 < K; k0 += 2048) {
    const int chunk = min(2048, K - k0);
    const int chunk_f4 = chunk >> 2;
    const float4* xf4 = reinterpret_cast<const float4*>(x + k0);
    for (int i = tid; i < chunk_f4; i += blockDim.x) {
      const float4 v = xf4[i];
      const int k = i << 2;
      const int sidx = k + (k >> 5);
      sx[sidx] = v.x;
      sx[sidx + 1] = v.y;
      sx[sidx + 2] = v.z;
      sx[sidx + 3] = v.w;
    }
    __syncthreads();

    if (valid_row) {
      const int u4_base = k0 >> 5;
      const int blk_base = k0 >> 6;
      const int chunk_u4 = chunk >> 5;
      for (int idx = lane; idx < chunk_u4; idx += 32) {
        const uint4 packed = row_u4[u4_base + idx];
        const float sc = row_s[blk_base + (idx >> 1)];
        acc += dotU4SharedXBankFree(packed, sx + (idx << 5) + idx) * sc;
      }
    }
    __syncthreads();
  }

  if (valid_row) {
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
      out[row] = acc + (bias ? bias[row] : 0.0f);
    }
  }
}

// Prefill / Speculative (S > 1) Q4_block64 GEMM: warp-K-parallel across up to 8 tokens.
__global__ void q4GemmTiledS8Kernel(
    const float* __restrict__ x,
    const std::uint8_t* __restrict__ w_q4,
    const float* __restrict__ w_scales,
    const float* __restrict__ bias,
    int S,
    int N,
    int K,
    float* __restrict__ out) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int row = blockIdx.x * 8 + warp_id;
  const int s0 = blockIdx.y * 8;
  const int tile_s = min(8, S - s0);
  if (tile_s <= 0) return;

  __shared__ float sx[8][528];

  const int nb = K >> 6;
  const bool valid_row = (row < N);
  const std::uint32_t* row_q = valid_row
      ? reinterpret_cast<const std::uint32_t*>(w_q4 + static_cast<std::size_t>(row) * (nb << 5))
      : nullptr;
  const float* row_s = valid_row ? (w_scales + static_cast<std::size_t>(row) * nb) : nullptr;

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int k0 = 0; k0 < K; k0 += 512) {
    const int chunk = min(512, K - k0);
    const int chunk_f4 = chunk >> 2;
    const int total_f4 = tile_s * chunk_f4;
    for (int idx = tid; idx < total_f4; idx += blockDim.x) {
      const int ts = (chunk_f4 == 128) ? (idx >> 7) : (idx / chunk_f4);
      const int k4 = (chunk_f4 == 128) ? (idx & 127) : (idx % chunk_f4);
      const float4 v = *reinterpret_cast<const float4*>(x + static_cast<std::size_t>(s0 + ts) * K + k0 + (k4 << 2));
      const int k = k4 << 2;
      const int sidx = k + (k >> 5);
      sx[ts][sidx] = v.x;
      sx[ts][sidx + 1] = v.y;
      sx[ts][sidx + 2] = v.z;
      sx[ts][sidx + 3] = v.w;
    }
    __syncthreads();

    if (valid_row) {
      const int chunk_w = chunk >> 3;
      const int w_base = k0 >> 3;
      const int blk_base = k0 >> 6;
      for (int w = lane; w < chunk_w; w += 32) {
        const std::uint32_t packed = row_q[w_base + w];
        const float sc = row_s[blk_base + (w >> 3)];
        const int k = w << 3;
        const int sidx = k + (k >> 5);
        float qf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          qf[j] = static_cast<float>(static_cast<int>((packed >> (4 * j)) & 0x0Fu) - 8) * sc;
        }
        for (int ts = 0; ts < tile_s; ++ts) {
          const float* rsx = sx[ts] + sidx;
          float ps = 0.0f;
          #pragma unroll
          for (int j = 0; j < 8; ++j) ps += qf[j] * rsx[j];
          acc[ts] += ps;
        }
      }
    }
    __syncthreads();
  }

  if (valid_row) {
    const float bval = bias ? bias[row] : 0.0f;
    for (int ts = 0; ts < tile_s; ++ts) {
      float v = acc[ts];
      for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
      if (lane == 0) {
        out[static_cast<std::size_t>(s0 + ts) * N + row] = v + bval;
      }
    }
  }
}

// Fused HunyuanRoPEQKNorm: RoPE half-split FIRST, per-head RMSNorm(128) SECOND, V copied cleanly.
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
    int S,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out) {
  const int s = blockIdx.y;
  const int head = blockIdx.x;
  const int tid = threadIdx.x;  // 64 threads for head_dim=128
  if (s >= S) return;

  const int q_dim = num_q_heads * head_dim;
  const int kv_dim = num_kv_heads * head_dim;
  const int qkv_stride = q_dim + 2 * kv_dim;
  const int half = head_dim >> 1;
  const float* qkv_s = qkv + static_cast<std::size_t>(s) * qkv_stride;

  if (head >= num_q_heads + num_kv_heads) {
    // Copy V slice cleanly.
    const int v_head = head - (num_q_heads + num_kv_heads);
    if (v_head < num_kv_heads) {
      const float* vin = qkv_s + q_dim + kv_dim + v_head * head_dim;
      float* vout = v_out + static_cast<std::size_t>(s) * kv_dim + v_head * head_dim;
      if (tid < half) {
        vout[tid] = vin[tid];
        vout[tid + half] = vin[tid + half];
      }
    }
    return;
  }

  const int pos = pos_ids[s];
  const float* cos_r = cos_cache + static_cast<std::size_t>(pos) * half;
  const float* sin_r = sin_cache + static_cast<std::size_t>(pos) * half;

  const bool is_q = (head < num_q_heads);
  const float* x = is_q ? (qkv_s + head * head_dim) : (qkv_s + q_dim + (head - num_q_heads) * head_dim);
  const float* w = is_q ? q_w : k_w;
  float* dst = is_q
      ? (q_out + static_cast<std::size_t>(s) * q_dim + head * head_dim)
      : (k_out + static_cast<std::size_t>(s) * kv_dim + (head - num_q_heads) * head_dim);

  float r0 = 0.0f, r1 = 0.0f;
  float sq = 0.0f;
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
  __shared__ float warp_sq[4];
  if (tid < 4) warp_sq[tid] = 0.0f;
  __syncthreads();
  const int wid = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0 && wid < 4) warp_sq[wid] = sq;
  __syncthreads();
  if (tid == 0) {
    const float total_sq = warp_sq[0] + warp_sq[1] + warp_sq[2] + warp_sq[3];
    warp_sq[0] = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
  }
  __syncthreads();
  const float inv = warp_sq[0];
  if (tid < half) {
    dst[tid] = r0 * inv * w[tid];
    dst[tid + half] = r1 * inv * w[tid + half];
  }
}

__global__ void writeKvCacheKernel(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    int past_len,
    int S,
    int num_kv_heads,
    int max_seq,
    int head_dim,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int kv_dim = num_kv_heads * head_dim;
  const int total = S * kv_dim;
  if (idx >= total) return;
  const int s = idx / kv_dim;
  const int rem = idx % kv_dim;
  const int h = rem / head_dim;
  const int d = rem % head_dim;
  const std::size_t dst_off =
      (static_cast<std::size_t>(h) * max_seq + (past_len + s)) * head_dim + d;
  k_cache[dst_off] = k_in[idx];
  v_cache[dst_off] = v_in[idx];
}

// Causal GroupQueryAttention with 4-warp split across key steps (zero sync inside loop when head_dim==128).
__global__ void gqaAttentionKernel(
    const float* __restrict__ q_in,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    int past_len,
    int S,
    int num_q_heads,
    int num_kv_heads,
    int max_seq,
    int head_dim,
    float* __restrict__ attn_out) {
  const int s = blockIdx.y;
  const int qh = blockIdx.x;
  const int d = threadIdx.x;
  if (s >= S || qh >= num_q_heads) return;

  const int group_size = num_q_heads / num_kv_heads;
  const int kvh = qh / group_size;
  const int q_dim = num_q_heads * head_dim;
  const float scale = rsqrtf(static_cast<float>(head_dim));
  const float* q_base = q_in + static_cast<std::size_t>(s) * q_dim + qh * head_dim;
  const float* kh_base = k_cache + static_cast<std::size_t>(kvh) * max_seq * head_dim;
  const float* vh_base = v_cache + static_cast<std::size_t>(kvh) * max_seq * head_dim;
  const int valid_len = past_len + s + 1;

  if (head_dim == 128 && blockDim.x == 128) {
    const int wid = d >> 5;
    const int lane = d & 31;
    const int d0 = lane;
    const int d1 = lane + 32;
    const int d2 = lane + 64;
    const int d3 = lane + 96;
    const float q0 = q_base[d0];
    const float q1 = q_base[d1];
    const float q2 = q_base[d2];
    const float q3 = q_base[d3];

    float m = -1e30f;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = wid; t < valid_len; t += 4) {
      const float* kt = kh_base + static_cast<std::size_t>(t) * 128;
      float dot = q0 * kt[d0] + q1 * kt[d1] + q2 * kt[d2] + q3 * kt[d3];
      for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
      const float score = dot * scale;
      const float m_new = fmaxf(m, score);
      const float alpha = expf(m - m_new);
      const float beta = expf(score - m_new);
      l = l * alpha + beta;
      m = m_new;
      const float* vt = vh_base + static_cast<std::size_t>(t) * 128;
      o0 = o0 * alpha + beta * vt[d0];
      o1 = o1 * alpha + beta * vt[d1];
      o2 = o2 * alpha + beta * vt[d2];
      o3 = o3 * alpha + beta * vt[d3];
    }

    __shared__ float sm[4];
    __shared__ float sl[4];
    __shared__ float so[4][128];
    if (lane == 0) {
      sm[wid] = m;
      sl[wid] = l;
    }
    so[wid][d0] = o0;
    so[wid][d1] = o1;
    so[wid][d2] = o2;
    so[wid][d3] = o3;
    __syncthreads();

    if (wid == 0) {
      const float gm = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
      const float ws0 = (sl[0] > 0.0f) ? expf(sm[0] - gm) : 0.0f;
      const float ws1 = (sl[1] > 0.0f) ? expf(sm[1] - gm) : 0.0f;
      const float ws2 = (sl[2] > 0.0f) ? expf(sm[2] - gm) : 0.0f;
      const float ws3 = (sl[3] > 0.0f) ? expf(sm[3] - gm) : 0.0f;
      const float gl = sl[0] * ws0 + sl[1] * ws1 + sl[2] * ws2 + sl[3] * ws3;
      const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
      float* dst = attn_out + static_cast<std::size_t>(s) * q_dim + qh * 128;
      dst[d0] = (so[0][d0] * ws0 + so[1][d0] * ws1 + so[2][d0] * ws2 + so[3][d0] * ws3) * inv_l;
      dst[d1] = (so[0][d1] * ws0 + so[1][d1] * ws1 + so[2][d1] * ws2 + so[3][d1] * ws3) * inv_l;
      dst[d2] = (so[0][d2] * ws0 + so[1][d2] * ws1 + so[2][d2] * ws2 + so[3][d2] * ws3) * inv_l;
      dst[d3] = (so[0][d3] * ws0 + so[1][d3] * ws1 + so[2][d3] * ws2 + so[3][d3] * ws3) * inv_l;
    }
    return;
  }

  if (d >= head_dim) return;
  const float q_val = q_base[d];
  float m = -1e30f;
  float l = 0.0f;
  float o_acc = 0.0f;

  __shared__ float warp_dots[4];
  if (d < 4) warp_dots[d] = 0.0f;
  __shared__ float shared_alpha;
  __shared__ float shared_beta;

  const int wid = d >> 5;
  const int lane = d & 31;

  for (int t = 0; t < valid_len; ++t) {
    const float k_val = kh_base[static_cast<std::size_t>(t) * head_dim + d];
    float dot = q_val * k_val;
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
    if (lane == 0) warp_dots[wid] = dot;
    __syncthreads();

    if (d == 0) {
      float sum_dot = 0.0f;
      const int nwarps = (blockDim.x + 31) >> 5;
      for (int w = 0; w < nwarps; ++w) sum_dot += warp_dots[w];
      const float score = sum_dot * scale;
      const float m_new = fmaxf(m, score);
      const float alpha = expf(m - m_new);
      const float beta = expf(score - m_new);
      l = l * alpha + beta;
      m = m_new;
      shared_alpha = alpha;
      shared_beta = beta;
    }
    __syncthreads();

    const float v_val = vh_base[static_cast<std::size_t>(t) * head_dim + d];
    o_acc = o_acc * shared_alpha + shared_beta * v_val;
  }

  float inv_l = 0.0f;
  if (d == 0) shared_alpha = (l > 0.0f) ? (1.0f / l) : 0.0f;
  __syncthreads();
  inv_l = shared_alpha;
  attn_out[static_cast<std::size_t>(s) * q_dim + qh * head_dim + d] = o_acc * inv_l;
}

__global__ void swigluKernel(
    const float* __restrict__ gate_up,
    int inter,
    int S,
    float* __restrict__ out) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = S * inter;
  if (idx >= total) return;
  const int s = idx / inter;
  const int c = idx % inter;
  const float g = gate_up[static_cast<std::size_t>(s) * (2 * inter) + c];
  const float u = gate_up[static_cast<std::size_t>(s) * (2 * inter) + inter + c];
  out[idx] = (g / (1.0f + expf(-g))) * u;
}

__global__ void markPenFlagsKernel(
    const std::int32_t* __restrict__ ids,
    int count,
    int V,
    std::uint8_t* __restrict__ pen_flags) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int tok = ids[i];
  if (tok >= 0 && tok < V) pen_flags[tok] = 1;
}

__global__ void shortlistLmHeadQ4GemvKernel(
    const float* __restrict__ hidden,
    const std::uint8_t* __restrict__ lm_q4,
    const float* __restrict__ lm_scales,
    const std::int32_t* __restrict__ shortlist_ids,
    const std::uint8_t* __restrict__ pen_flags,
    const std::int32_t* __restrict__ step_inputs,
    float rep_penalty,
    int count,
    int H,
    int step_inputs_len,
    float* __restrict__ logits) {
  __shared__ float sx[2112];
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int k = blockIdx.x * 8 + warp_id;
  const bool valid_k = (k < count);
  const int v = valid_k ? (shortlist_ids ? shortlist_ids[k] : k) : 0;

  const int nb = H >> 6;
  const uint4* row_u4 = valid_k
      ? reinterpret_cast<const uint4*>(lm_q4 + static_cast<std::size_t>(v) * (nb << 5))
      : nullptr;
  const float* row_s = valid_k ? (lm_scales + static_cast<std::size_t>(v) * nb) : nullptr;

  float acc = 0.0f;
  for (int k0 = 0; k0 < H; k0 += 2048) {
    const int chunk = min(2048, H - k0);
    const int chunk_f4 = chunk >> 2;
    const float4* xf4 = reinterpret_cast<const float4*>(hidden + k0);
    for (int i = tid; i < chunk_f4; i += blockDim.x) {
      const float4 fv = xf4[i];
      const int kk = i << 2;
      const int sidx = kk + (kk >> 5);
      sx[sidx] = fv.x;
      sx[sidx + 1] = fv.y;
      sx[sidx + 2] = fv.z;
      sx[sidx + 3] = fv.w;
    }
    __syncthreads();

    if (valid_k) {
      const int u4_base = k0 >> 5;
      const int blk_base = k0 >> 6;
      const int chunk_u4 = chunk >> 5;
      for (int idx = lane; idx < chunk_u4; idx += 32) {
        const uint4 packed = row_u4[u4_base + idx];
        const float sc = row_s[blk_base + (idx >> 1)];
        acc += dotU4SharedXBankFree(packed, sx + (idx << 5) + idx) * sc;
      }
    }
    __syncthreads();
  }

  if (valid_k) {
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
      if (rep_penalty != 1.0f) {
        bool pen = (pen_flags[v] != 0);
        if (!pen) {
          for (int j = 0; j < step_inputs_len; ++j) {
            if (step_inputs[j] == v) { pen = true; break; }
          }
        }
        if (pen) {
          acc = (acc > 0.0f) ? (acc / rep_penalty) : (acc * rep_penalty);
        }
      }
      logits[k] = acc;
    }
  }
}

__global__ void shortlistLmHeadQ4TiledKernel(
    const float* __restrict__ hidden,
    const std::uint8_t* __restrict__ lm_q4,
    const float* __restrict__ lm_scales,
    const std::int32_t* __restrict__ shortlist_ids,
    const std::uint8_t* __restrict__ pen_flags,
    const std::int32_t* __restrict__ step_inputs,
    float rep_penalty,
    int S,
    int count,
    int H,
    float* __restrict__ logits) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int k = blockIdx.x * 8 + warp_id;
  const int s0 = blockIdx.y * 8;
  const int tile_s = min(8, S - s0);
  if (tile_s <= 0) return;

  __shared__ float sx[8][528];

  const int nb = H >> 6;
  const bool valid_k = (k < count);
  const int v = valid_k ? (shortlist_ids ? shortlist_ids[k] : k) : 0;
  const std::uint32_t* row_q = valid_k
      ? reinterpret_cast<const std::uint32_t*>(lm_q4 + static_cast<std::size_t>(v) * (nb << 5))
      : nullptr;
  const float* row_s = valid_k ? (lm_scales + static_cast<std::size_t>(v) * nb) : nullptr;

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int k0 = 0; k0 < H; k0 += 512) {
    const int chunk = min(512, H - k0);
    const int chunk_f4 = chunk >> 2;
    const int total_f4 = tile_s * chunk_f4;
    for (int idx = tid; idx < total_f4; idx += blockDim.x) {
      const int ts = (chunk_f4 == 128) ? (idx >> 7) : (idx / chunk_f4);
      const int k4 = (chunk_f4 == 128) ? (idx & 127) : (idx % chunk_f4);
      const float4 fv = *reinterpret_cast<const float4*>(hidden + static_cast<std::size_t>(s0 + ts) * H + k0 + (k4 << 2));
      const int kk = k4 << 2;
      const int sidx = kk + (kk >> 5);
      sx[ts][sidx] = fv.x;
      sx[ts][sidx + 1] = fv.y;
      sx[ts][sidx + 2] = fv.z;
      sx[ts][sidx + 3] = fv.w;
    }
    __syncthreads();

    if (valid_k) {
      const int chunk_w = chunk >> 3;
      const int w_base = k0 >> 3;
      const int blk_base = k0 >> 6;
      for (int w = lane; w < chunk_w; w += 32) {
        const std::uint32_t packed = row_q[w_base + w];
        const float sc = row_s[blk_base + (w >> 3)];
        const int kk = w << 3;
        const int sidx = kk + (kk >> 5);
        float qf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          qf[j] = static_cast<float>(static_cast<int>((packed >> (4 * j)) & 0x0Fu) - 8) * sc;
        }
        for (int ts = 0; ts < tile_s; ++ts) {
          const float* rsx = sx[ts] + sidx;
          float ps = 0.0f;
          #pragma unroll
          for (int j = 0; j < 8; ++j) ps += qf[j] * rsx[j];
          acc[ts] += ps;
        }
      }
    }
    __syncthreads();
  }

  if (valid_k) {
    const bool pen_base = (rep_penalty != 1.0f) && (pen_flags[v] != 0);
    for (int ts = 0; ts < tile_s; ++ts) {
      float val = acc[ts];
      for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, off);
      if (lane == 0) {
        if (rep_penalty != 1.0f) {
          bool pen = pen_base;
          if (!pen) {
            const int s_cur = s0 + ts;
            for (int j = 0; j <= s_cur; ++j) {
              if (step_inputs[j] == v) { pen = true; break; }
            }
          }
          if (pen) val = (val > 0.0f) ? (val / rep_penalty) : (val * rep_penalty);
        }
        logits[static_cast<std::size_t>(s0 + ts) * count + k] = val;
      }
    }
  }
}

__global__ void argmaxStage1Kernel(
    const float* __restrict__ logits,
    int S,
    int count,
    float* __restrict__ stage_vals,
    int* __restrict__ stage_keys) {
  const int chunk_id = blockIdx.x;
  const int s = blockIdx.y;
  const int tid = threadIdx.x;
  if (s >= S) return;
  const float* ls = logits + static_cast<std::size_t>(s) * count;

  float best_v = -INFINITY;
  int best_k = INT_MAX;
  const int stride = gridDim.x * blockDim.x;
  for (int k = chunk_id * blockDim.x + tid; k < count; k += stride) {
    const float val = ls[k];
    if (val > best_v || (val == best_v && k < best_k)) {
      best_v = val;
      best_k = k;
    }
  }

  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
    const int ok = __shfl_down_sync(0xFFFFFFFFu, best_k, off);
    if (ov > best_v || (ov == best_v && ok < best_k)) {
      best_v = ov;
      best_k = ok;
    }
  }

  __shared__ float s_vals[8];
  __shared__ int s_keys[8];
  const int wid = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) {
    s_vals[wid] = best_v;
    s_keys[wid] = best_k;
  }
  __syncthreads();
  if (tid == 0) {
    float fv = s_vals[0];
    int fk = s_keys[0];
    for (int w = 1; w < (blockDim.x >> 5); ++w) {
      if (s_vals[w] > fv || (s_vals[w] == fv && s_keys[w] < fk)) {
        fv = s_vals[w];
        fk = s_keys[w];
      }
    }
    const std::size_t out_off = static_cast<std::size_t>(s) * gridDim.x + chunk_id;
    stage_vals[out_off] = fv;
    stage_keys[out_off] = fk;
  }
}

__global__ void argmaxStage2Kernel(
    const float* __restrict__ stage_vals,
    const int* __restrict__ stage_keys,
    const std::int32_t* __restrict__ shortlist_ids,
    int nchunks,
    int S,
    std::int32_t* __restrict__ out_tokens) {
  const int s = blockIdx.x;
  const int tid = threadIdx.x;  // 128 threads
  if (s >= S) return;
  const float* sv = stage_vals + static_cast<std::size_t>(s) * nchunks;
  const int* sk = stage_keys + static_cast<std::size_t>(s) * nchunks;

  float best_v = (tid < nchunks) ? sv[tid] : -INFINITY;
  int best_k = (tid < nchunks) ? sk[tid] : INT_MAX;
  for (int i = tid + blockDim.x; i < nchunks; i += blockDim.x) {
    const float val = sv[i];
    const int key = sk[i];
    if (val > best_v || (val == best_v && key < best_k)) {
      best_v = val;
      best_k = key;
    }
  }

  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
    const int ok = __shfl_down_sync(0xFFFFFFFFu, best_k, off);
    if (ov > best_v || (ov == best_v && ok < best_k)) {
      best_v = ov;
      best_k = ok;
    }
  }

  __shared__ float s_vals[4];
  __shared__ int s_keys[4];
  const int wid = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) {
    s_vals[wid] = best_v;
    s_keys[wid] = best_k;
  }
  __syncthreads();
  if (tid == 0) {
    float fv = s_vals[0];
    int fk = s_keys[0];
    for (int w = 1; w < (blockDim.x >> 5); ++w) {
      if (s_vals[w] > fv || (s_vals[w] == fv && s_keys[w] < fk)) {
        fv = s_vals[w];
        fk = s_keys[w];
      }
    }
    out_tokens[s] = shortlist_ids ? shortlist_ids[fk] : fk;
  }
}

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
};

struct CudaPrefixEntry {
  std::uint64_t hash = 0;
  std::vector<std::int32_t> prefixIds;
  std::vector<float*> d_keys;
  std::vector<float*> d_values;
  ~CudaPrefixEntry() {
    for (float* p : d_keys) if (p) cudaFree(p);
    for (float* p : d_values) if (p) cudaFree(p);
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

class CudaLlmEngine {
 public:
  explicit CudaLlmEngine(const std::string& modelDir) {
    CUDA_CHECK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    device_name_ = prop.name;

    manifest_ = loadManifest(modelDir);
    cfg_ = manifest_.config;
    if (cfg_.arch != "hunyuan-dense") {
      throw std::runtime_error("cuda_llm currently supports dense models (arch=" + cfg_.arch + ")");
    }
    mapped_.open(modelDir + "/model.onnx.data");

    auto uploadBytes = [&](const std::string& name, std::size_t expected_min = 0) -> void* {
      auto it = manifest_.tensors.find(name);
      if (it == manifest_.tensors.end()) throw std::runtime_error("Missing tensor in manifest: " + name);
      const auto& ts = it->second;
      if (expected_min && ts.length < expected_min) {
        throw std::runtime_error("Tensor too small: " + name);
      }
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

    layers_.resize(cfg_.numHiddenLayers);
    for (int i = 0; i < cfg_.numHiddenLayers; ++i) {
      const std::string p = "l" + std::to_string(i) + "_";
      layers_[i].ln1 = static_cast<float*>(uploadBytes(p + "ln1"));
      layers_[i].ln2 = static_cast<float*>(uploadBytes(p + "ln2"));
      layers_[i].qn = static_cast<float*>(uploadBytes(p + "qn"));
      layers_[i].kn = static_cast<float*>(uploadBytes(p + "kn"));
      layers_[i].qkv_q4 = static_cast<std::uint8_t*>(uploadBytes(p + "qkv_q4"));
      layers_[i].qkv_s = static_cast<float*>(uploadBytes(p + "qkv_scales"));
      layers_[i].qkv_bias = static_cast<float*>(uploadOpt(p + "qkv_bias"));
      layers_[i].o_q4 = static_cast<std::uint8_t*>(uploadBytes(p + "o_q4"));
      layers_[i].o_s = static_cast<float*>(uploadBytes(p + "o_scales"));
      layers_[i].gu_q4 = static_cast<std::uint8_t*>(uploadBytes(p + "gu_q4"));
      layers_[i].gu_s = static_cast<float*>(uploadBytes(p + "gu_scales"));
      layers_[i].d_q4 = static_cast<std::uint8_t*>(uploadBytes(p + "d_q4"));
      layers_[i].d_s = static_cast<float*>(uploadBytes(p + "d_scales"));
    }

    max_seq_ = std::min(std::max(cfg_.maxPositionEmbeddings, 2048), 8192);
    const std::size_t kv_elems = static_cast<std::size_t>(cfg_.numKeyValueHeads) * max_seq_ * cfg_.headDim;
    d_k_caches_.resize(cfg_.numHiddenLayers, nullptr);
    d_v_caches_.resize(cfg_.numHiddenLayers, nullptr);
    for (int i = 0; i < cfg_.numHiddenLayers; ++i) {
      CUDA_CHECK(cudaMalloc(&d_k_caches_[i], kv_elems * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_v_caches_[i], kv_elems * sizeof(float)));
      owned_ptrs_.push_back(d_k_caches_[i]);
      owned_ptrs_.push_back(d_v_caches_[i]);
    }

    CUDA_CHECK(cudaMalloc(&d_pen_flags_, static_cast<std::size_t>(cfg_.vocabSize)));
    owned_ptrs_.push_back(d_pen_flags_);
    ensureScratch(16);
    mapped_.close();  // all weights are now in VRAM
  }

  ~CudaLlmEngine() {
    prefix_lru_.clear();
    for (void* p : owned_ptrs_) {
      if (p) cudaFree(p);
    }
    if (d_in_ids_) cudaFree(d_in_ids_);
    if (d_pos_ids_) cudaFree(d_pos_ids_);
    if (d_shortlist_) cudaFree(d_shortlist_);
    if (d_next_tokens_) cudaFree(d_next_tokens_);
    if (d_hidden_) cudaFree(d_hidden_);
    if (d_normed_) cudaFree(d_normed_);
    if (d_qkv_) cudaFree(d_qkv_);
    if (d_q_) cudaFree(d_q_);
    if (d_k_) cudaFree(d_k_);
    if (d_v_) cudaFree(d_v_);
    if (d_attn_) cudaFree(d_attn_);
    if (d_branch_) cudaFree(d_branch_);
    if (d_gu_) cudaFree(d_gu_);
    if (d_act_) cudaFree(d_act_);
    if (d_logits_) cudaFree(d_logits_);
    if (d_argmax_vals_) cudaFree(d_argmax_vals_);
    if (d_argmax_idx_) cudaFree(d_argmax_idx_);
  }

  const std::string& deviceName() const noexcept { return device_name_; }

  void translate(const FrameRequest& req, std::vector<std::int32_t>& out_tokens,
                 bool& prefix_hit, std::uint32_t& forward_calls,
                 std::uint32_t& accepted_drafts, float& prefill_ms, float& decode_ms) {
    out_tokens.clear();
    prefix_hit = false;
    forward_calls = 0;
    accepted_drafts = 0;
    prefill_ms = 0.0f;
    decode_ms = 0.0f;

    std::vector<std::int32_t> eff_prefix = req.prefixIds;
    std::vector<std::int32_t> eff_suffix = req.suffixIds;
    if (eff_suffix.empty()) {
      if (eff_prefix.empty()) throw std::runtime_error("Empty input tokens");
      eff_suffix.push_back(eff_prefix.back());
      eff_prefix.pop_back();
    }

    const int max_needed = static_cast<int>(eff_prefix.size() + eff_suffix.size() + req.maxNewTokens + 16);
    if (max_needed > max_seq_) {
      throw std::runtime_error("Prompt + generation exceeds allocated GPU max_seq");
    }

    CUDA_CHECK(cudaMemsetAsync(d_pen_flags_, 0, cfg_.vocabSize));

    int count = cfg_.vocabSize;
    std::int32_t* d_sl = nullptr;
    if (!req.shortlistIds.empty()) {
      ensureShortlistCap(req.shortlistIds.size());
      CUDA_CHECK(cudaMemcpy(d_shortlist_, req.shortlistIds.data(), req.shortlistIds.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
      d_sl = d_shortlist_;
      count = static_cast<int>(req.shortlistIds.size());
    }
    ensureScratch(std::max<std::size_t>(std::max(eff_prefix.size(), eff_suffix.size()), 16), count);

    std::unordered_set<std::int32_t> stop_set(req.stopIds.begin(), req.stopIds.end());
    auto is_stop = [&](std::int32_t tok) { return tok == req.eosTokenId || stop_set.count(tok) != 0; };

    const auto t0 = std::chrono::steady_clock::now();
    int past_len = 0;
    std::vector<std::int32_t> pos_buf;
    std::vector<std::int32_t> next_buf;

    // 1) Prefix KV Snapshot lookup / prefill.
    if (!eff_prefix.empty()) {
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
        const int plen = static_cast<int>(eff_prefix.size());
        for (int l = 0; l < cfg_.numHiddenLayers; ++l) {
          for (int kvh = 0; kvh < cfg_.numKeyValueHeads; ++kvh) {
            const std::size_t src_off = static_cast<std::size_t>(kvh) * plen * cfg_.headDim;
            const std::size_t dst_off = static_cast<std::size_t>(kvh) * max_seq_ * cfg_.headDim;
            const std::size_t bytes = static_cast<std::size_t>(plen) * cfg_.headDim * sizeof(float);
            CUDA_CHECK(cudaMemcpyAsync(d_k_caches_[l] + dst_off, hit->d_keys[l] + src_off, bytes, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpyAsync(d_v_caches_[l] + dst_off, hit->d_values[l] + src_off, bytes, cudaMemcpyDeviceToDevice));
          }
        }
        past_len = plen;
      } else {
        const int plen = static_cast<int>(eff_prefix.size());
        pos_buf.resize(plen);
        for (int i = 0; i < plen; ++i) pos_buf[i] = i;
        next_buf.resize(plen);
        forwardStep(eff_prefix.data(), pos_buf.data(), plen, 0, d_sl, count, req.repetitionPenalty, next_buf.data(), 0);
        forward_calls++;
        past_len = plen;

        CudaPrefixEntry entry;
        entry.hash = h;
        entry.prefixIds = eff_prefix;
        entry.d_keys.resize(cfg_.numHiddenLayers, nullptr);
        entry.d_values.resize(cfg_.numHiddenLayers, nullptr);
        const std::size_t slice_bytes = static_cast<std::size_t>(cfg_.numKeyValueHeads) * plen * cfg_.headDim * sizeof(float);
        for (int l = 0; l < cfg_.numHiddenLayers; ++l) {
          CUDA_CHECK(cudaMalloc(&entry.d_keys[l], slice_bytes));
          CUDA_CHECK(cudaMalloc(&entry.d_values[l], slice_bytes));
          for (int kvh = 0; kvh < cfg_.numKeyValueHeads; ++kvh) {
            const std::size_t src_off = static_cast<std::size_t>(kvh) * max_seq_ * cfg_.headDim;
            const std::size_t dst_off = static_cast<std::size_t>(kvh) * plen * cfg_.headDim;
            const std::size_t bytes = static_cast<std::size_t>(plen) * cfg_.headDim * sizeof(float);
            CUDA_CHECK(cudaMemcpyAsync(entry.d_keys[l] + dst_off, d_k_caches_[l] + src_off, bytes, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpyAsync(entry.d_values[l] + dst_off, d_v_caches_[l] + src_off, bytes, cudaMemcpyDeviceToDevice));
          }
        }
        if (prefix_lru_.size() >= 16) prefix_lru_.pop_back();
        prefix_lru_.push_front(std::move(entry));
      }
      // Mark prefix tokens in d_pen_flags_.
      CUDA_CHECK(cudaMemcpy(d_in_ids_, eff_prefix.data(), eff_prefix.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
      markPenFlagsKernel<<<(eff_prefix.size() + 255) / 256, 256>>>(d_in_ids_, static_cast<int>(eff_prefix.size()), cfg_.vocabSize, d_pen_flags_);
    }

    // 2) Suffix prefill.
    const int slen = static_cast<int>(eff_suffix.size());
    pos_buf.resize(slen);
    for (int i = 0; i < slen; ++i) pos_buf[i] = past_len + i;
    next_buf.resize(slen);
    forwardStep(eff_suffix.data(), pos_buf.data(), slen, past_len, d_sl, count, req.repetitionPenalty, next_buf.data(), 1);
    forward_calls++;
    past_len += slen;
    markPenFlagsKernel<<<(slen + 255) / 256, 256>>>(d_in_ids_, slen, cfg_.vocabSize, d_pen_flags_);

    const auto t_prefill = std::chrono::steady_clock::now();
    prefill_ms = std::chrono::duration<float, std::milli>(t_prefill - t0).count();

    // 3) Speculative decode loop.
    std::int32_t current_tok = next_buf[slen - 1];
    std::size_t draft_cursor = 0;
    const std::size_t spec_k_max = std::min<std::size_t>(req.specDraftLen, 16);
    std::vector<std::int32_t> draft_tokens;
    std::vector<std::int32_t> step_inputs;
    std::vector<std::int32_t> step_pos;

    while (!is_stop(current_tok) && out_tokens.size() < req.maxNewTokens) {
      out_tokens.push_back(current_tok);
      if (out_tokens.size() >= req.maxNewTokens) break;

      const std::size_t rem = req.maxNewTokens - out_tokens.size();
      const std::size_t k_budget = std::min(spec_k_max, rem);
      draft_tokens.clear();
      bool from_bergamot = false;

      if (k_budget > 0 && draft_cursor < req.draftIds.size()) {
        const std::size_t search_end = std::min(req.draftIds.size(), draft_cursor + 8);
        for (std::size_t j = draft_cursor; j < search_end; ++j) {
          if (req.draftIds[j] == current_tok) {
            draft_cursor = j + 1;
            const std::size_t avail = std::min(k_budget, req.draftIds.size() - draft_cursor);
            for (std::size_t d = 0; d < avail; ++d) {
              const std::int32_t dt = req.draftIds[draft_cursor + d];
              if (is_stop(dt)) break;
              draft_tokens.push_back(dt);
            }
            from_bergamot = !draft_tokens.empty();
            break;
          }
        }
      }
      if (draft_tokens.empty() && k_budget > 0 && req.ngramSpeculative) {
        findNgramDraft32(eff_suffix, out_tokens, k_budget, req.eosTokenId, stop_set, draft_tokens);
      }

      const int K = static_cast<int>(draft_tokens.size());
      const int S = 1 + K;
      step_inputs.resize(S);
      step_pos.resize(S);
      step_inputs[0] = current_tok;
      step_pos[0] = past_len;
      for (int i = 0; i < K; ++i) {
        step_inputs[1 + i] = draft_tokens[i];
        step_pos[1 + i] = past_len + 1 + i;
      }

      next_buf.resize(S);
      forwardStep(step_inputs.data(), step_pos.data(), S, past_len, d_sl, count, req.repetitionPenalty, next_buf.data());
      forward_calls++;

      int accepted = 0;
      std::int32_t bonus_tok = next_buf[0];
      for (int i = 0; i < K; ++i) {
        const std::int32_t pred = next_buf[i];
        if (pred == draft_tokens[i]) {
          accepted++;
          bonus_tok = next_buf[i + 1];
        } else {
          bonus_tok = pred;
          break;
        }
      }

      past_len += 1 + accepted;
      markPenFlagsKernel<<<1, 32>>>(d_in_ids_, 1 + accepted, cfg_.vocabSize, d_pen_flags_);
      for (int i = 0; i < accepted; ++i) out_tokens.push_back(draft_tokens[i]);
      accepted_drafts += static_cast<std::uint32_t>(accepted);
      if (from_bergamot) draft_cursor += static_cast<std::size_t>(accepted);
      if (out_tokens.size() >= req.maxNewTokens) break;
      current_tok = bonus_tok;
    }

    const auto t_end = std::chrono::steady_clock::now();
    decode_ms = std::chrono::duration<float, std::milli>(t_end - t_prefill).count();
  }

 private:
  void ensureShortlistCap(std::size_t n) {
    if (n <= shortlist_cap_) return;
    if (d_shortlist_) cudaFree(d_shortlist_);
    CUDA_CHECK(cudaMalloc(&d_shortlist_, n * sizeof(std::int32_t)));
    shortlist_cap_ = n;
  }

  void ensureScratch(std::size_t S, int count = 0) {
    if (S > scratch_s_) {
      const std::size_t new_s = std::max<std::size_t>(S, 16);
      auto reallocBuf = [](auto*& ptr, std::size_t bytes) {
        if (ptr) cudaFree(ptr);
        CUDA_CHECK(cudaMalloc(&ptr, bytes));
      };
      const int H = cfg_.hiddenSize;
      const int q_dim = cfg_.numAttentionHeads * cfg_.headDim;
      const int kv_dim = cfg_.numKeyValueHeads * cfg_.headDim;
      const int inter = cfg_.intermediateSize;
      reallocBuf(d_in_ids_, new_s * sizeof(std::int32_t));
      reallocBuf(d_pos_ids_, new_s * sizeof(std::int32_t));
      reallocBuf(d_next_tokens_, new_s * sizeof(std::int32_t));
      reallocBuf(d_hidden_, new_s * H * sizeof(float));
      reallocBuf(d_normed_, new_s * H * sizeof(float));
      reallocBuf(d_qkv_, new_s * (q_dim + 2 * kv_dim) * sizeof(float));
      reallocBuf(d_q_, new_s * q_dim * sizeof(float));
      reallocBuf(d_k_, new_s * kv_dim * sizeof(float));
      reallocBuf(d_v_, new_s * kv_dim * sizeof(float));
      reallocBuf(d_attn_, new_s * q_dim * sizeof(float));
      reallocBuf(d_branch_, new_s * H * sizeof(float));
      reallocBuf(d_gu_, new_s * 2 * inter * sizeof(float));
      reallocBuf(d_act_, new_s * inter * sizeof(float));
      reallocBuf(d_argmax_vals_, new_s * 128 * sizeof(float));
      reallocBuf(d_argmax_idx_, new_s * 128 * sizeof(int));
      scratch_s_ = new_s;
      logits_cap_ = 0;  // force logits resize below
    }
    const std::size_t need_logits = scratch_s_ * static_cast<std::size_t>(std::max(count, cfg_.vocabSize));
    if (need_logits > logits_cap_) {
      if (d_logits_) cudaFree(d_logits_);
      CUDA_CHECK(cudaMalloc(&d_logits_, need_logits * sizeof(float)));
      logits_cap_ = need_logits;
    }
  }

  void forwardStep(
      const std::int32_t* input_ids,
      const std::int32_t* pos_ids,
      int S,
      int past_len,
      const std::int32_t* d_sl,
      int count,
      float rep_penalty,
      std::int32_t* out_next_tokens,
      int lm_mode = 2) {
    const int H = cfg_.hiddenSize;
    const int q_dim = cfg_.numAttentionHeads * cfg_.headDim;
    const int kv_dim = cfg_.numKeyValueHeads * cfg_.headDim;
    const int qkv_dim = q_dim + 2 * kv_dim;
    const int inter = cfg_.intermediateSize;

    CUDA_CHECK(cudaMemcpyAsync(d_in_ids_, input_ids, S * sizeof(std::int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpyAsync(d_pos_ids_, pos_ids, S * sizeof(std::int32_t), cudaMemcpyHostToDevice));

    gatherEmbQ4Kernel<<<dim3((H + 255) / 256, S), 256>>>(d_emb_q4_, d_emb_s_, d_in_ids_, H, cfg_.vocabSize, S, d_hidden_);
    rmsNormKernel<<<S, 256>>>(d_hidden_, layers_[0].ln1, H, cfg_.rmsNormEps, d_normed_);

    auto launchQ4Matmul = [&](const float* x, const std::uint8_t* wq, const float* ws,
                              const float* bias, int N, int K, float* out) {
      if (S == 1) {
        q4GemvSharedXKernel<<<(N + 7) / 8, 256>>>(x, wq, ws, bias, N, K, out);
      } else {
        q4GemmTiledS8Kernel<<<dim3((N + 7) / 8, (S + 7) / 8), 256>>>(x, wq, ws, bias, S, N, K, out);
      }
    };

    for (int l = 0; l < cfg_.numHiddenLayers; ++l) {
      const auto& ly = layers_[l];

      launchQ4Matmul(d_normed_, ly.qkv_q4, ly.qkv_s, ly.qkv_bias, qkv_dim, H, d_qkv_);

      const int total_heads = cfg_.numAttentionHeads + 2 * cfg_.numKeyValueHeads;
      const int rope_threads = std::max(32, cfg_.headDim / 2);
      hunyuanRopeQkNormKernel<<<dim3(total_heads, S), rope_threads>>>(
          d_qkv_, d_pos_ids_, d_cos_, d_sin_, ly.qn, ly.kn,
          cfg_.numAttentionHeads, cfg_.numKeyValueHeads, cfg_.headDim, cfg_.rmsNormEps, S,
          d_q_, d_k_, d_v_);

      writeKvCacheKernel<<<(S * kv_dim + 255) / 256, 256>>>(
          d_k_, d_v_, past_len, S, cfg_.numKeyValueHeads, max_seq_, cfg_.headDim,
          d_k_caches_[l], d_v_caches_[l]);

      gqaAttentionKernel<<<dim3(cfg_.numAttentionHeads, S), cfg_.headDim>>>(
          d_q_, d_k_caches_[l], d_v_caches_[l],
          past_len, S, cfg_.numAttentionHeads, cfg_.numKeyValueHeads, max_seq_, cfg_.headDim, d_attn_);

      launchQ4Matmul(d_attn_, ly.o_q4, ly.o_s, nullptr, H, q_dim, d_branch_);

      skipRmsNormKernel<<<S, 256>>>(d_hidden_, d_branch_, ly.ln2, H, cfg_.rmsNormEps, d_normed_);

      launchQ4Matmul(d_normed_, ly.gu_q4, ly.gu_s, nullptr, 2 * inter, H, d_gu_);

      swigluKernel<<<(S * inter + 255) / 256, 256>>>(d_gu_, inter, S, d_act_);

      launchQ4Matmul(d_act_, ly.d_q4, ly.d_s, nullptr, H, inter, d_branch_);

      const float* next_ln = (l + 1 < cfg_.numHiddenLayers) ? layers_[l + 1].ln1 : d_final_ln_;
      skipRmsNormKernel<<<S, 256>>>(d_hidden_, d_branch_, next_ln, H, cfg_.rmsNormEps, d_normed_);
    }

    if (lm_mode == 0) return;

    const int argmax_chunks = std::min(128, std::max(1, (count + 255) / 256));
    if (lm_mode == 1) {
      shortlistLmHeadQ4GemvKernel<<<(count + 7) / 8, 256>>>(
          d_normed_ + static_cast<std::size_t>(S - 1) * H, d_lm_q4_, d_lm_s_, d_sl, d_pen_flags_, d_in_ids_,
          rep_penalty, count, H, S, d_logits_);
      argmaxStage1Kernel<<<dim3(argmax_chunks, 1), 256>>>(d_logits_, 1, count, d_argmax_vals_, d_argmax_idx_);
      argmaxStage2Kernel<<<1, 128>>>(d_argmax_vals_, d_argmax_idx_, d_sl, argmax_chunks, 1, d_next_tokens_);
      CUDA_CHECK(cudaMemcpy(out_next_tokens + (S - 1), d_next_tokens_, sizeof(std::int32_t), cudaMemcpyDeviceToHost));
      return;
    }

    if (S == 1) {
      shortlistLmHeadQ4GemvKernel<<<(count + 7) / 8, 256>>>(
          d_normed_, d_lm_q4_, d_lm_s_, d_sl, d_pen_flags_, d_in_ids_,
          rep_penalty, count, H, 1, d_logits_);
    } else {
      shortlistLmHeadQ4TiledKernel<<<dim3((count + 7) / 8, (S + 7) / 8), 256>>>(
          d_normed_, d_lm_q4_, d_lm_s_, d_sl, d_pen_flags_, d_in_ids_,
          rep_penalty, S, count, H, d_logits_);
    }

    argmaxStage1Kernel<<<dim3(argmax_chunks, S), 256>>>(d_logits_, S, count, d_argmax_vals_, d_argmax_idx_);
    argmaxStage2Kernel<<<S, 128>>>(d_argmax_vals_, d_argmax_idx_, d_sl, argmax_chunks, S, d_next_tokens_);
    CUDA_CHECK(cudaMemcpy(out_next_tokens, d_next_tokens_, S * sizeof(std::int32_t), cudaMemcpyDeviceToHost));
  }

  std::string device_name_;
  Manifest manifest_;
  ArchConfig cfg_;
  MappedDataFile mapped_;
  std::vector<void*> owned_ptrs_;

  std::uint8_t* d_emb_q4_ = nullptr;
  float* d_emb_s_ = nullptr;
  float* d_cos_ = nullptr;
  float* d_sin_ = nullptr;
  float* d_final_ln_ = nullptr;
  std::uint8_t* d_lm_q4_ = nullptr;
  float* d_lm_s_ = nullptr;
  std::vector<DeviceLayer> layers_;
  std::vector<float*> d_k_caches_;
  std::vector<float*> d_v_caches_;
  std::uint8_t* d_pen_flags_ = nullptr;

  int max_seq_ = 2048;
  std::size_t scratch_s_ = 0;
  std::size_t logits_cap_ = 0;
  std::size_t shortlist_cap_ = 0;
  std::int32_t* d_in_ids_ = nullptr;
  std::int32_t* d_pos_ids_ = nullptr;
  std::int32_t* d_shortlist_ = nullptr;
  std::int32_t* d_next_tokens_ = nullptr;
  float* d_hidden_ = nullptr;
  float* d_normed_ = nullptr;
  float* d_qkv_ = nullptr;
  float* d_q_ = nullptr;
  float* d_k_ = nullptr;
  float* d_v_ = nullptr;
  float* d_attn_ = nullptr;
  float* d_branch_ = nullptr;
  float* d_gu_ = nullptr;
  float* d_act_ = nullptr;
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

  FrameRequest req;
  std::vector<std::int32_t> tokens;
  while (readFrameRequest(req)) {
    if (req.cmd == 2) break;
    try {
      bool prefix_hit = false;
      std::uint32_t forward_calls = 0;
      std::uint32_t accepted_drafts = 0;
      float prefill_ms = 0.0f, decode_ms = 0.0f;
      engine->translate(req, tokens, prefix_hit, forward_calls, accepted_drafts, prefill_ms, decode_ms);
      sendFrameOk(tokens, prefix_hit, forward_calls, accepted_drafts, prefill_ms, decode_ms);
    } catch (const std::exception& e) {
      sendFrameErr(e.what());
    }
  }
  return 0;
}
