#include "gpu_protocol.h"

#include <cuda_fp16.h>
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

__device__ __forceinline__ float fastSilu(float g) {
  return g / (1.0f + __expf(-g));
}

// Subsequence draft matcher with local-window priority (bigram + unigram) and gated skip-1 resync.
class GpuDraftMatcher {
 public:
  template <typename T>
  void reset(const std::vector<T>& draft_ids) {
    draft_.clear();
    unigram_.clear();
    bigram_.clear();
    visited_.clear();
    cursor_ = 0;
    last_was_skip1_ = false;
    consec_zero_skip1_ = 0;
    backoff_steps_ = 0;
    if (draft_ids.empty()) return;
    draft_.reserve(draft_ids.size());
    for (const T& v : draft_ids) draft_.push_back(static_cast<std::int32_t>(v));
    visited_.assign(draft_.size(), 0);
    for (std::size_t i = 0; i < draft_.size(); ++i) {
      unigram_[draft_[i]].push_back(i);
      if (i > 0) {
        const std::uint64_t key =
            (static_cast<std::uint64_t>(static_cast<std::uint32_t>(draft_[i - 1])) << 32) |
            static_cast<std::uint64_t>(static_cast<std::uint32_t>(draft_[i]));
        bigram_[key].push_back(i);
      }
    }
  }

  bool empty() const noexcept { return draft_.empty(); }

  void advance(std::size_t accepted) noexcept {
    if (accepted > 0) {
      cursor_ = std::min(draft_.size(), cursor_ + accepted);
      last_was_skip1_ = false;
      consec_zero_skip1_ = 0;
    } else if (last_was_skip1_) {
      last_was_skip1_ = false;
      ++consec_zero_skip1_;
      if (consec_zero_skip1_ >= 2) {
        backoff_steps_ = 1;
        consec_zero_skip1_ = 0;
      }
    }
  }

  void observeNoDraft(std::int32_t prev_tok, bool has_prev, std::int32_t cur_tok) noexcept {
    if (draft_.size() < 2 || cursor_ >= draft_.size()) return;
    const std::size_t i = cursor_;
    const std::size_t win_end = std::min(draft_.size(), i + 6);
    std::size_t match_pos = draft_.size();
    if (has_prev) {
      for (std::size_t p = i; p < win_end; ++p) {
        if (p > 0 && draft_[p - 1] == prev_tok && draft_[p] == cur_tok && p + 1 < draft_.size()) {
          match_pos = p;
          break;
        }
      }
    }
    if (match_pos >= draft_.size()) {
      for (std::size_t p = i; p < win_end; ++p) {
        if (draft_[p] == cur_tok && p + 1 < draft_.size()) {
          match_pos = p;
          break;
        }
      }
    }
    if (match_pos < draft_.size()) {
      visited_[match_pos] = 1;
      cursor_ = match_pos + 1;
    } else {
      cursor_ = std::min(draft_.size(), i + 1);
    }
    last_was_skip1_ = false;
    consec_zero_skip1_ = 0;
    backoff_steps_ = 0;
  }

  template <typename StopFn, typename OutVec>
  bool propose(
      std::int32_t prev_tok,
      bool has_prev,
      std::int32_t cur_tok,
      std::size_t k_budget,
      bool allow_skip1,
      StopFn&& is_stop,
      OutVec& out_draft) {
    out_draft.clear();
    if (k_budget == 0 || draft_.size() < 2) return false;

    auto pickNearest = [&](const std::vector<std::size_t>& positions,
                           std::size_t max_fwd_dist,
                           bool allow_backward,
                           bool check_visited) -> std::size_t {
      auto it = std::lower_bound(positions.begin(), positions.end(), cursor_);
      for (auto fwd = it; fwd != positions.end(); ++fwd) {
        if (*fwd + 1 >= draft_.size()) break;
        if (max_fwd_dist > 0 && (*fwd - cursor_) > max_fwd_dist) break;
        if (check_visited && visited_[*fwd]) continue;
        return *fwd;
      }
      if (!allow_backward) return draft_.size();
      for (auto rev = it; rev != positions.begin();) {
        --rev;
        const std::size_t p = *rev;
        if (p + 1 >= draft_.size()) continue;
        if (check_visited && visited_[p]) continue;
        return p;
      }
      return draft_.size();
    };

    std::size_t match_pos = draft_.size();
    // 1. Prefer local forward 2-gram, then global 2-gram.
    if (has_prev) {
      const std::uint64_t key =
          (static_cast<std::uint64_t>(static_cast<std::uint32_t>(prev_tok)) << 32) |
          static_cast<std::uint64_t>(static_cast<std::uint32_t>(cur_tok));
      auto bit = bigram_.find(key);
      if (bit != bigram_.end()) {
        match_pos = pickNearest(bit->second, 32, false, false);
        if (match_pos >= draft_.size()) {
          match_pos = pickNearest(bit->second, 0, true, true);
        }
      }
    }
    // 2. Local unigram window (24) first, then forward/backward unvisited.
    if (match_pos >= draft_.size()) {
      auto uit = unigram_.find(cur_tok);
      if (uit != unigram_.end()) {
        match_pos = pickNearest(uit->second, 24, false, false);
        if (match_pos >= draft_.size()) {
          match_pos = pickNearest(uit->second, 0, false, true);
        }
        if (match_pos >= draft_.size()) {
          match_pos = pickNearest(uit->second, 0, true, true);
        }
      }
    }

    if (match_pos + 1 < draft_.size()) {
      visited_[match_pos] = 1;
      cursor_ = match_pos + 1;
      last_was_skip1_ = false;
      consec_zero_skip1_ = 0;
      backoff_steps_ = 0;
    } else {
      if (!allow_skip1 || cursor_ >= draft_.size()) return false;
      if (backoff_steps_ > 0) {
        --backoff_steps_;
        last_was_skip1_ = false;
        cursor_ = std::min(draft_.size(), cursor_ + 1);
        return false;
      }
      if (cursor_ + 1 >= draft_.size()) return false;
      cursor_ = cursor_ + 1;
      last_was_skip1_ = true;
    }

    const std::size_t avail = std::min(k_budget, draft_.size() - cursor_);
    for (std::size_t d = 0; d < avail; ++d) {
      const auto dt = draft_[cursor_ + d];
      if (is_stop(dt)) break;
      out_draft.push_back(static_cast<typename OutVec::value_type>(dt));
    }
    if (out_draft.empty()) {
      last_was_skip1_ = false;
      return false;
    }
    return true;
  }

 private:
  std::vector<std::int32_t> draft_;
  std::unordered_map<std::int32_t, std::vector<std::size_t>> unigram_;
  std::unordered_map<std::uint64_t, std::vector<std::size_t>> bigram_;
  std::vector<std::uint8_t> visited_;
  std::size_t cursor_ = 0;
  bool last_was_skip1_ = false;
  int consec_zero_skip1_ = 0;
  int backoff_steps_ = 0;
};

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

// --- Q8 Pre-Quantization Kernel for __dp4a ---

__global__ void quantizeQ8EvenOddKernel(
    const float* __restrict__ x,
    int M,
    int K,
    std::int32_t* __restrict__ x_q_eo_words,
    float* __restrict__ x_scales,
    std::int32_t* __restrict__ x_sums8) {
  const int b = blockIdx.x;
  const int m = blockIdx.y;
  const int lane = threadIdx.x;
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

// --- Pre-Quantized Hardware __dp4a Q4 GEMV (M == 1, 2 rows per warp) ---

template <bool Fp16Scales>
__global__ void q4GemvDp4aPreQuantKernel(
    const std::int32_t* __restrict__ x_q_eo_words,
    const float* __restrict__ x_scales,
    const std::int32_t* __restrict__ x_sums8,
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

  for (int blk_base = 0; blk_base < nb; blk_base += 32) {
    const int chunk_blocks = min(32, nb - blk_base);
    const int total_words = chunk_blocks * 8;
    for (int idx = tid; idx < total_words; idx += 256) {
      const int b = idx >> 3;
      const int w = idx & 7;
      const std::size_t wb = static_cast<std::size_t>(blk_base + b) * 16;
      sx_even[idx] = x_q_eo_words[wb + w];
      sx_odd[idx] = x_q_eo_words[wb + 8 + w];
    }
    if (tid < chunk_blocks) {
      sx_scale[tid] = x_scales[blk_base + tid];
      sx_sum8[tid] = x_sums8[blk_base + tid];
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

// --- Hardware __dp4a Q4 GEMM (2 <= M < 8 or SM < 8.0) ---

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
  const int row_sub = lane >> 2;
  const int b_sub = lane & 3;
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

// --- WMMA Q4 -> FP16 Tensor Core Batched GEMM (SM >= 8.0, M >= 8) ---

template <bool Fp16Scales>
__device__ __forceinline__ void dequantQ4Chunk64ToHalf(
    const std::uint8_t* __restrict__ w_q4,
    const void* __restrict__ w_scales,
    int row,
    int nb,
    int blk,
    int rq,
    __half* __restrict__ dst_row) {
  const float sc = readDevScale<Fp16Scales>(w_scales, static_cast<std::size_t>(row) * nb + blk);
  const std::uint8_t* p = w_q4 + static_cast<std::size_t>(row) * (nb << 5) + (blk << 5) + (rq << 3);
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const std::uint32_t words[2] = {u.x, u.y};
  const int col_base = rq << 4;
  #pragma unroll
  for (int wi = 0; wi < 2; ++wi) {
    const std::uint32_t pk = words[wi];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int nib = static_cast<int>((pk >> (4 * j)) & 0x0Fu);
      dst_row[col_base + wi * 8 + j] = __float2half(static_cast<float>(nib - 8) * sc);
    }
  }
}

template <bool Fp16Scales>
__global__ void q4GemmWmmaKernel(
    const float* __restrict__ x,
    const std::uint8_t* __restrict__ w_q4,
    const void* __restrict__ w_scales,
    const float* __restrict__ bias,
    int M,
    int N,
    int K,
    float* __restrict__ out) {
  const int n0 = blockIdx.x * 64;
  const int m0 = blockIdx.y * 32;
  const int tile_m = min(32, M - m0);
  if (tile_m <= 0 || n0 >= N) return;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int wm = wid >> 2;
  const int wn = wid & 3;
  const int nb = K >> 6;

  __shared__ union {
    struct {
      __half sx[32][72];
      __half sw[64][72];
    } h;
    float sc[32][68];
  } smem;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
  wmma::fill_fragment(c_frag, 0.0f);

  const int rn = tid >> 2;
  const int rq = tid & 3;
  const int w_row = n0 + rn;
  const bool valid_w = (w_row < N);

  for (int blk = 0; blk < nb; ++blk) {
    const int k0 = blk << 6;
    for (int i = tid; i < 512; i += 256) {
      const int ts = i >> 4;
      const int kk = (i & 15) << 2;
      float4 fv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (ts < tile_m) {
        fv = *reinterpret_cast<const float4*>(x + static_cast<std::size_t>(m0 + ts) * K + k0 + kk);
      }
      smem.h.sx[ts][kk + 0] = __float2half(fv.x);
      smem.h.sx[ts][kk + 1] = __float2half(fv.y);
      smem.h.sx[ts][kk + 2] = __float2half(fv.z);
      smem.h.sx[ts][kk + 3] = __float2half(fv.w);
    }

    if (valid_w) {
      dequantQ4Chunk64ToHalf<Fp16Scales>(w_q4, w_scales, w_row, nb, blk, rq, &smem.h.sw[rn][0]);
    } else {
      const int col_base = rq << 4;
      #pragma unroll
      for (int j = 0; j < 16; ++j) smem.h.sw[rn][col_base + j] = __float2half(0.0f);
    }
    __syncthreads();

    if (wm * 16 < tile_m) {
      #pragma unroll
      for (int ks = 0; ks < 64; ks += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
        wmma::load_matrix_sync(a_frag, &smem.h.sx[wm * 16][ks], 72);
        wmma::load_matrix_sync(b_frag, &smem.h.sw[wn * 16][ks], 72);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
      }
    }
    __syncthreads();
  }

  if (wm * 16 < tile_m) {
    wmma::store_matrix_sync(&smem.sc[wm * 16][wn * 16], c_frag, 68, wmma::mem_row_major);
  }
  __syncthreads();

  const int out_elems = tile_m * 64;
  for (int idx = tid; idx < out_elems; idx += 256) {
    const int ts = idx >> 6;
    const int r = idx & 63;
    const int out_row = n0 + r;
    if (out_row < N) {
      out[static_cast<std::size_t>(m0 + ts) * N + out_row] = smem.sc[ts][r] + (bias ? bias[out_row] : 0.0f);
    }
  }
#endif
}

// --- Fused QKNorm + RoPE + F16 KV Write + GQA KV-Shared Split-K FlashDecoding ---

__global__ void hunyuanRopeQkNormWriteKvKernel(
    const float* __restrict__ qkv,
    const std::int32_t* __restrict__ pos_ids,
    const float* __restrict__ cos_cache,
    const float* __restrict__ sin_cache,
    const float* __restrict__ q_w,
    const float* __restrict__ k_w,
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
    float* __restrict__ q_out,
    __half* __restrict__ k_slab,
    __half* __restrict__ v_slab) {
  const int m = blockIdx.y;
  const int head = blockIdx.x;
  const int tid = threadIdx.x;
  if (m >= M) return;

  const int q_dim = num_q_heads * head_dim;
  const int kv_dim = num_kv_heads * head_dim;
  const int qkv_stride = q_dim + 2 * kv_dim;
  const int half_d = head_dim >> 1;
  const float* qkv_m = qkv + static_cast<std::size_t>(m) * qkv_stride;

  const int slot = slot_ids[m];
  const int pref_len = slot_pref_len ? slot_pref_len[slot] : 0;
  const int local_wpos = kv_write_pos[m] - pref_len;

  auto kvDstOff = [&](int kvh) -> std::size_t {
    return (((static_cast<std::size_t>(slot) * num_layers + layer_idx) * num_kv_heads + kvh) * kv_seq_cap + local_wpos) * head_dim;
  };

  if (head >= num_q_heads + num_kv_heads) {
    const int vh = head - (num_q_heads + num_kv_heads);
    if (vh < num_kv_heads && tid < half_d) {
      const float* vin = qkv_m + q_dim + kv_dim + vh * head_dim;
      __half* vdst = v_slab + kvDstOff(vh);
      vdst[tid] = __float2half(vin[tid]);
      vdst[tid + half_d] = __float2half(vin[tid + half_d]);
    }
    return;
  }

  const int pos = pos_ids[m];
  const float* cos_r = cos_cache + static_cast<std::size_t>(pos) * half_d;
  const float* sin_r = sin_cache + static_cast<std::size_t>(pos) * half_d;
  const bool is_q = (head < num_q_heads);
  const int kvh = head - num_q_heads;
  const float* x = is_q ? (qkv_m + head * head_dim) : (qkv_m + q_dim + kvh * head_dim);
  const float* w = is_q ? q_w : k_w;

  __shared__ float warp_sq[4];
  if (tid < 4) warp_sq[tid] = 0.0f;
  __syncthreads();
  const int wid = tid >> 5;
  const int lane = tid & 31;

  float out0 = 0.0f, out1 = 0.0f;
  if (qk_norm_before_rope != 0) {
    float x0 = 0.0f, x1 = 0.0f, sq = 0.0f;
    if (tid < half_d) {
      x0 = x[tid];
      x1 = x[tid + half_d];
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
      const float n0 = x0 * inv * w[tid];
      const float n1 = x1 * inv * w[tid + half_d];
      const float c = cos_r[tid];
      const float sn = sin_r[tid];
      out0 = n0 * c - n1 * sn;
      out1 = n1 * c + n0 * sn;
    }
  } else {
    float r0 = 0.0f, r1 = 0.0f, sq = 0.0f;
    if (tid < half_d) {
      const float x0 = x[tid];
      const float x1 = x[tid + half_d];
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
    if (tid < half_d) {
      out0 = r0 * inv * w[tid];
      out1 = r1 * inv * w[tid + half_d];
    }
  }

  if (tid < half_d) {
    if (is_q) {
      float* qdst = q_out + static_cast<std::size_t>(m) * q_dim + head * head_dim;
      qdst[tid] = out0;
      qdst[tid + half_d] = out1;
    } else {
      __half* kdst = k_slab + kvDstOff(kvh);
      kdst[tid] = __float2half(out0);
      kdst[tid + half_d] = __float2half(out1);
    }
  }
}

__global__ void gqaAttentionSplitKernel(
    const float* __restrict__ q_in,
    const __half* __restrict__ k_slab,
    const __half* __restrict__ v_slab,
    const __half* const* __restrict__ pref_k_ptrs,
    const __half* const* __restrict__ pref_v_ptrs,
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
    float* __restrict__ attn_out,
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

  const __half* pk_base = (pref_len > 0 && pref_k_ptrs && pref_k_ptrs[slot])
      ? (pref_k_ptrs[slot] + (static_cast<std::size_t>(layer_idx) * num_kv_heads + kvh) * pref_len * head_dim)
      : nullptr;
  const __half* pv_base = (pref_len > 0 && pref_v_ptrs && pref_v_ptrs[slot])
      ? (pref_v_ptrs[slot] + (static_cast<std::size_t>(layer_idx) * num_kv_heads + kvh) * pref_len * head_dim)
      : nullptr;
  const std::size_t slab_off = ((static_cast<std::size_t>(slot) * num_layers + layer_idx) * num_kv_heads + kvh) * kv_seq_cap * head_dim;
  const __half* sk_base = k_slab + slab_off;
  const __half* sv_base = v_slab + slab_off;

  const int chunk = (valid_len + num_splits - 1) / num_splits;
  const int t_start = sp * chunk;
  const int t_end = min(valid_len, t_start + chunk);

  if (head_dim == 128 && blockDim.x == 128 && group_size <= 8) {
    const int wid = d >> 5;
    const int lane = d & 31;
    const int d0 = lane, d1 = lane + 32, d2 = lane + 64, d3 = lane + 96;

    float q0[8], q1[8], q2[8], q3[8];
    float mx[8], l[8], o0[8], o1[8], o2[8], o3[8];
    for (int g = 0; g < group_size; ++g) {
      const float* qb = q_in + static_cast<std::size_t>(m) * q_dim + (qh_base + g) * 128;
      q0[g] = qb[d0]; q1[g] = qb[d1]; q2[g] = qb[d2]; q3[g] = qb[d3];
      mx[g] = -1e30f; l[g] = 0.0f;
      o0[g] = 0.0f; o1[g] = 0.0f; o2[g] = 0.0f; o3[g] = 0.0f;
    }

    for (int t = t_start + wid; t < t_end; t += 4) {
      const __half* kt = (t < pref_len) ? (pk_base + static_cast<std::size_t>(t) * 128)
                                        : (sk_base + static_cast<std::size_t>(t - pref_len) * 128);
      const __half* vt = (t < pref_len) ? (pv_base + static_cast<std::size_t>(t) * 128)
                                        : (sv_base + static_cast<std::size_t>(t - pref_len) * 128);
      const float k0 = __half2float(kt[d0]);
      const float k1 = __half2float(kt[d1]);
      const float k2 = __half2float(kt[d2]);
      const float k3 = __half2float(kt[d3]);
      const float v0 = __half2float(vt[d0]);
      const float v1 = __half2float(vt[d1]);
      const float v2 = __half2float(vt[d2]);
      const float v3 = __half2float(vt[d3]);

      for (int g = 0; g < group_size; ++g) {
        float dot = q0[g] * k0 + q1[g] * k1 + q2[g] * k2 + q3[g] * k3;
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        const float score = dot * scale;
        const float m_new = fmaxf(mx[g], score);
        const float alpha = __expf(mx[g] - m_new);
        const float beta = __expf(score - m_new);
        l[g] = l[g] * alpha + beta;
        mx[g] = m_new;
        o0[g] = o0[g] * alpha + beta * v0;
        o1[g] = o1[g] * alpha + beta * v1;
        o2[g] = o2[g] * alpha + beta * v2;
        o3[g] = o3[g] * alpha + beta * v3;
      }
    }

    __shared__ float sm[4], sl[4], so[4][128];
    for (int g = 0; g < group_size; ++g) {
      if (lane == 0) { sm[wid] = mx[g]; sl[wid] = l[g]; }
      so[wid][d0] = o0[g]; so[wid][d1] = o1[g]; so[wid][d2] = o2[g]; so[wid][d3] = o3[g];
      __syncthreads();

      if (wid == 0) {
        const float gm = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        const float ws0 = (sl[0] > 0.0f) ? __expf(sm[0] - gm) : 0.0f;
        const float ws1 = (sl[1] > 0.0f) ? __expf(sm[1] - gm) : 0.0f;
        const float ws2 = (sl[2] > 0.0f) ? __expf(sm[2] - gm) : 0.0f;
        const float ws3 = (sl[3] > 0.0f) ? __expf(sm[3] - gm) : 0.0f;
        const float gl = sl[0] * ws0 + sl[1] * ws1 + sl[2] * ws2 + sl[3] * ws3;
        const int qh = qh_base + g;
        if (num_splits == 1) {
          const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
          float* dst = attn_out + static_cast<std::size_t>(m) * q_dim + qh * 128;
          dst[d0] = (so[0][d0] * ws0 + so[1][d0] * ws1 + so[2][d0] * ws2 + so[3][d0] * ws3) * inv_l;
          dst[d1] = (so[0][d1] * ws0 + so[1][d1] * ws1 + so[2][d1] * ws2 + so[3][d1] * ws3) * inv_l;
          dst[d2] = (so[0][d2] * ws0 + so[1][d2] * ws1 + so[2][d2] * ws2 + so[3][d2] * ws3) * inv_l;
          dst[d3] = (so[0][d3] * ws0 + so[1][d3] * ws1 + so[2][d3] * ws2 + so[3][d3] * ws3) * inv_l;
        } else {
          const std::size_t sp_idx = (static_cast<std::size_t>(m) * num_q_heads + qh) * num_splits + sp;
          if (lane == 0) {
            split_m[sp_idx] = gm;
            split_l[sp_idx] = gl;
          }
          float* od = split_o + sp_idx * 128;
          od[d0] = so[0][d0] * ws0 + so[1][d0] * ws1 + so[2][d0] * ws2 + so[3][d0] * ws3;
          od[d1] = so[0][d1] * ws0 + so[1][d1] * ws1 + so[2][d1] * ws2 + so[3][d1] * ws3;
          od[d2] = so[0][d2] * ws0 + so[1][d2] * ws1 + so[2][d2] * ws2 + so[3][d2] * ws3;
          od[d3] = so[0][d3] * ws0 + so[1][d3] * ws1 + so[2][d3] * ws2 + so[3][d3] * ws3;
        }
      }
      __syncthreads();
    }
    return;
  }

  // Generic fallback for non-128 head_dim or group_size > 8.
  if (d >= head_dim) return;
  __shared__ float warp_dots[4], shared_alpha, shared_beta;
  const int wid = d >> 5, lane = d & 31;
  for (int g = 0; g < group_size; ++g) {
    const int qh = qh_base + g;
    const float q_val = q_in[static_cast<std::size_t>(m) * q_dim + qh * head_dim + d];
    float mx = -1e30f, l = 0.0f, o_acc = 0.0f;
    for (int t = t_start; t < t_end; ++t) {
      if (d < 4) warp_dots[d] = 0.0f;
      __syncthreads();
      const __half* kt = (t < pref_len) ? (pk_base + static_cast<std::size_t>(t) * head_dim)
                                        : (sk_base + static_cast<std::size_t>(t - pref_len) * head_dim);
      float dot = q_val * __half2float(kt[d]);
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
      const __half* vt = (t < pref_len) ? (pv_base + static_cast<std::size_t>(t) * head_dim)
                                        : (sv_base + static_cast<std::size_t>(t - pref_len) * head_dim);
      o_acc = o_acc * shared_alpha + shared_beta * __half2float(vt[d]);
    }
    if (num_splits == 1) {
      if (d == 0) shared_alpha = (l > 0.0f) ? (1.0f / l) : 0.0f;
      __syncthreads();
      attn_out[static_cast<std::size_t>(m) * q_dim + qh * head_dim + d] = o_acc * shared_alpha;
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

__global__ void gqaSplitReduceKernel(
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    const float* __restrict__ split_o,
    int M,
    int num_q_heads,
    int head_dim,
    int num_splits,
    float* __restrict__ attn_out) {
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
  attn_out[(static_cast<std::size_t>(m) * num_q_heads + qh) * head_dim + d] = acc * inv;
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
  out[idx] = fastSilu(g) * u;
}

// --- MoE On-GPU Routing, Counting Sort & Token-Sorted Grouped GEMM ---

__global__ void moeRouterTopKKernel(
    const float* __restrict__ hidden,
    const float* __restrict__ router_w,
    const float* __restrict__ router_bias,
    int M,
    int H,
    int E,
    int top_k,
    float route_scale,
    float topk_threshold,
    int min_topk,
    int* __restrict__ out_experts,
    float* __restrict__ out_weights) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  if (m >= M) return;

  const float* x = hidden + static_cast<std::size_t>(m) * H;
  __shared__ float s_probs[512];
  __shared__ float s_scores[512];

  const int wid = tid >> 5;
  const int lane = tid & 31;
  for (int e = wid; e < E; e += 8) {
    const float* rw = router_w + static_cast<std::size_t>(e) * H;
    float d = 0.0f;
    for (int i = lane; i < H; i += 32) d += rw[i] * x[i];
    for (int off = 16; off > 0; off >>= 1) d += __shfl_down_sync(0xFFFFFFFFu, d, off);
    if (lane == 0) {
      const float p = 1.0f / (1.0f + __expf(-d));
      s_probs[e] = p;
      s_scores[e] = p + (router_bias ? router_bias[e] : 0.0f);
    }
  }
  __syncthreads();

  if (wid == 0) {
    int chosen_e[16];
    float chosen_p[16];
    float sum_all_p = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      float local_best = -1e30f;
      int local_idx = 0;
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
      for (int k = 0; k < top_k; ++k) {
        if (k < kept) {
          out_experts[m * top_k + k] = chosen_e[k];
          out_weights[m * top_k + k] = chosen_p[k] * norm;
        } else {
          out_experts[m * top_k + k] = -1;
          out_weights[m * top_k + k] = 0.0f;
        }
      }
    }
  }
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
    float* __restrict__ sorted_w) {
  const int tid = threadIdx.x;
  __shared__ int s_cnt[512];
  __shared__ int s_wr[512];

  for (int e = tid; e < E; e += 256) s_cnt[e] = 0;
  __syncthreads();

  for (int a = tid; a < num_assign; a += 256) {
    const int e = top_exp[a];
    if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();

  if (tid == 0) {
    int sum = 0;
    int nt = 0;
    for (int e = 0; e < E; ++e) {
      s_wr[e] = sum;
      const int c = s_cnt[e];
      for (int m0 = 0; m0 < c; m0 += 16) {
        tile_exp[nt] = e;
        tile_m0[nt] = sum + m0;
        tile_cnt[nt] = min(16, c - m0);
        ++nt;
      }
      sum += c;
    }
    *out_num_tiles = nt;
  }
  __syncthreads();

  for (int a = tid; a < num_assign; a += 256) {
    const int e = top_exp[a];
    if (e >= 0 && e < E) {
      const int pos = atomicAdd(&s_wr[e], 1);
      sorted_tok[pos] = a / top_k;
      sorted_w[pos] = top_w[a];
    }
  }
}

template <int Bits, bool Fp16Scales>
__device__ __forceinline__ void dequantMoeChunk64ToHalf(
    const std::uint8_t* __restrict__ q_ptr,
    const void* __restrict__ s_ptr,
    int row,
    int nb,
    int blk,
    int rh,
    __half* __restrict__ dst_row) {
  const float sc = readDevScale<Fp16Scales>(s_ptr, static_cast<std::size_t>(row) * nb + blk);
  const int col_base = rh << 5;
  if constexpr (Bits == 4) {
    const std::uint8_t* p = q_ptr + static_cast<std::size_t>(row) * (nb << 5) + (blk << 5) + (rh << 4);
    const uint4 u = *reinterpret_cast<const uint4*>(p);
    const std::uint32_t words[4] = {u.x, u.y, u.z, u.w};
    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
      const std::uint32_t pk = words[wi];
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int nib = static_cast<int>((pk >> (4 * j)) & 0x0Fu);
        dst_row[col_base + wi * 8 + j] = __float2half(static_cast<float>(nib - 8) * sc);
      }
    }
  } else {
    const std::uint8_t* p = q_ptr + static_cast<std::size_t>(row) * (nb << 4) + (blk << 4) + (rh << 3);
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const std::uint32_t words[2] = {u.x, u.y};
    #pragma unroll
    for (int wi = 0; wi < 2; ++wi) {
      const std::uint32_t pk = words[wi];
      #pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int nib = static_cast<int>((pk >> (2 * j)) & 0x03u);
        dst_row[col_base + wi * 16 + j] = __float2half(static_cast<float>(nib - 2) * sc);
      }
    }
  }
}

template <int Bits, bool Fp16Scales, bool FusedGu>
__global__ void moeGroupedGateUpSwigluKernel(
    const float* __restrict__ hidden,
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
    bool allow_wmma,
    __half* __restrict__ moe_act_h) {
  const int t = blockIdx.y;
  if (t >= *num_tiles) return;
  const int r0 = blockIdx.x * 32;
  if (r0 >= moe_i) return;

  const int tid = threadIdx.x;  // 128 threads = 4 warps
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int e = tile_exp[t];
  const int m0 = tile_m0[t];
  const int cnt = tile_cnt[t];
  const int nb = H >> 6;

  const std::uint8_t* e_base = layer_base + static_cast<std::size_t>(e) * expert_stride;
  const std::uint8_t* g_q = e_base;
  const void* g_s = e_base + gate_q_bytes;
  const std::uint8_t* u_q = FusedGu ? e_base : (e_base + gate_bytes);
  const void* u_s = FusedGu ? (e_base + gate_q_bytes) : (e_base + gate_bytes + up_q_bytes);

  __shared__ union {
    struct {
      __half sx[16][72];
      __half sw[64][72];
    } wmma;
    struct {
      float sx[3][264];
    } small;
    float sc[16][68];
  } smem;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if (allow_wmma && cnt >= 4) {
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    const int rn = tid >> 1;      // 0..63 (0..31 = gate, 32..63 = up)
    const int rh = tid & 1;       // 0..1 (half of block64)
    const bool is_up = (rn >= 32);
    const int local_r = r0 + (rn & 31);
    const bool valid_w = (local_r < moe_i);
    const std::uint8_t* wq_ptr = is_up ? u_q : g_q;
    const void* ws_ptr = is_up ? u_s : g_s;
    const int w_row = (is_up && FusedGu) ? (moe_i + local_r) : local_r;

    for (int blk = 0; blk < nb; ++blk) {
      const int k0 = blk << 6;
      for (int i = tid; i < 256; i += 128) {
        const int ts = i >> 4;
        const int kk = (i & 15) << 2;
        float4 fv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (ts < cnt) {
          const int tok = sorted_tok[m0 + ts];
          fv = *reinterpret_cast<const float4*>(hidden + static_cast<std::size_t>(tok) * H + k0 + kk);
        }
        smem.wmma.sx[ts][kk + 0] = __float2half(fv.x);
        smem.wmma.sx[ts][kk + 1] = __float2half(fv.y);
        smem.wmma.sx[ts][kk + 2] = __float2half(fv.z);
        smem.wmma.sx[ts][kk + 3] = __float2half(fv.w);
      }

      if (valid_w) {
        dequantMoeChunk64ToHalf<Bits, Fp16Scales>(wq_ptr, ws_ptr, w_row, nb, blk, rh, &smem.wmma.sw[rn][0]);
      } else {
        const int col_base = rh << 5;
        #pragma unroll
        for (int j = 0; j < 32; ++j) smem.wmma.sw[rn][col_base + j] = __float2half(0.0f);
      }
      __syncthreads();

      #pragma unroll
      for (int ks = 0; ks < 64; ks += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
        wmma::load_matrix_sync(a_frag, &smem.wmma.sx[0][ks], 72);
        wmma::load_matrix_sync(b_frag, &smem.wmma.sw[wid * 16][ks], 72);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
      }
      __syncthreads();
    }

    wmma::store_matrix_sync(&smem.sc[0][wid * 16], c_frag, 68, wmma::mem_row_major);
    __syncthreads();

    const int out_elems = cnt * 32;
    for (int idx = tid; idx < out_elems; idx += 128) {
      const int ts = idx >> 5;
      const int c = idx & 31;
      const int out_r = r0 + c;
      if (out_r < moe_i) {
        const float g = smem.sc[ts][c];
        const float u = smem.sc[ts][32 + c];
        moe_act_h[static_cast<std::size_t>(m0 + ts) * moe_i + out_r] = __float2half(fastSilu(g) * u);
      }
    }
    return;
  }
#endif

  // Small M_e (cnt < 4 or SM < 8.0) path: 128 threads, 4 warps, 8 rows per warp, 4 lanes per row (4 blocks/iter).
  const int row_sub = lane >> 2;  // 0..7
  const int b_sub = lane & 3;     // 0..3
  const int local_r = r0 + wid * 8 + row_sub;
  const bool valid = (local_r < moe_i);
  const int u_row = FusedGu ? (moe_i + local_r) : local_r;
  const std::size_t bpb = (Bits == 4) ? 32 : 16;

  for (int sub0 = 0; sub0 < cnt; sub0 += 3) {
    const int small_cnt = min(3, cnt - sub0);
    float ag[3] = {0.0f, 0.0f, 0.0f};
    float au[3] = {0.0f, 0.0f, 0.0f};

    for (int b0 = 0; b0 < nb; b0 += 4) {
      const int chunk_b = min(4, nb - b0);
      const int chunk_f4 = chunk_b * 16;
      const int total_f4 = small_cnt * chunk_f4;
      for (int idx = tid; idx < total_f4; idx += 128) {
        const int ts = idx / chunk_f4;
        const int kf4 = idx % chunk_f4;
        const int tok = sorted_tok[m0 + sub0 + ts];
        const float4 fv = *reinterpret_cast<const float4*>(hidden + static_cast<std::size_t>(tok) * H + (b0 << 6) + (kf4 << 2));
        const int kk = kf4 << 2;
        smem.small.sx[ts][kk + 0] = fv.x;
        smem.small.sx[ts][kk + 1] = fv.y;
        smem.small.sx[ts][kk + 2] = fv.z;
        smem.small.sx[ts][kk + 3] = fv.w;
      }
      __syncthreads();

      if (valid && b_sub < chunk_b) {
        const int gb = b0 + b_sub;
        const float gs = readDevScale<Fp16Scales>(g_s, static_cast<std::size_t>(local_r) * nb + gb);
        const float us = readDevScale<Fp16Scales>(u_s, static_cast<std::size_t>(u_row) * nb + gb);
        const int k_base = b_sub << 6;
        if constexpr (Bits == 4) {
          const std::uint32_t* gq = reinterpret_cast<const std::uint32_t*>(g_q + static_cast<std::size_t>(local_r) * nb * bpb) + gb * 8;
          const std::uint32_t* uq = reinterpret_cast<const std::uint32_t*>(u_q + static_cast<std::size_t>(u_row) * nb * bpb) + gb * 8;
          #pragma unroll
          for (int w = 0; w < 8; ++w) {
            const std::uint32_t pg = gq[w];
            const std::uint32_t pu = uq[w];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
              const float wg = static_cast<float>(static_cast<int>((pg >> (4 * j)) & 0x0Fu) - 8) * gs;
              const float wu = static_cast<float>(static_cast<int>((pu >> (4 * j)) & 0x0Fu) - 8) * us;
              const int kk = k_base + w * 8 + j;
              for (int ts = 0; ts < small_cnt; ++ts) {
                const float xv = smem.small.sx[ts][kk];
                ag[ts] += wg * xv;
                au[ts] += wu * xv;
              }
            }
          }
        } else {
          const std::uint32_t* gq = reinterpret_cast<const std::uint32_t*>(g_q + static_cast<std::size_t>(local_r) * nb * bpb) + gb * 4;
          const std::uint32_t* uq = reinterpret_cast<const std::uint32_t*>(u_q + static_cast<std::size_t>(u_row) * nb * bpb) + gb * 4;
          #pragma unroll
          for (int w = 0; w < 4; ++w) {
            const std::uint32_t pg = gq[w];
            const std::uint32_t pu = uq[w];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
              const float wg = static_cast<float>(static_cast<int>((pg >> (2 * j)) & 0x03u) - 2) * gs;
              const float wu = static_cast<float>(static_cast<int>((pu >> (2 * j)) & 0x03u) - 2) * us;
              const int kk = k_base + w * 16 + j;
              for (int ts = 0; ts < small_cnt; ++ts) {
                const float xv = smem.small.sx[ts][kk];
                ag[ts] += wg * xv;
                au[ts] += wu * xv;
              }
            }
          }
        }
      }
      __syncthreads();
    }

    for (int ts = 0; ts < small_cnt; ++ts) {
      float g = ag[ts], u = au[ts];
      g += __shfl_xor_sync(0xFFFFFFFFu, g, 2);
      g += __shfl_xor_sync(0xFFFFFFFFu, g, 1);
      u += __shfl_xor_sync(0xFFFFFFFFu, u, 2);
      u += __shfl_xor_sync(0xFFFFFFFFu, u, 1);
      if (valid && b_sub == 0) {
        moe_act_h[static_cast<std::size_t>(m0 + sub0 + ts) * moe_i + local_r] = __float2half(fastSilu(g) * u);
      }
    }
  }
}

template <int Bits, bool Fp16Scales>
__global__ void moeGroupedDownAccumKernel(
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
    bool allow_wmma,
    float* __restrict__ branch_out) {
  const int t = blockIdx.y;
  if (t >= *num_tiles) return;
  const int r0 = blockIdx.x * 64;
  if (r0 >= H) return;

  const int tid = threadIdx.x;  // 128 threads = 4 warps
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int e = tile_exp[t];
  const int m0 = tile_m0[t];
  const int cnt = tile_cnt[t];
  const int nb = moe_i >> 6;

  const std::uint8_t* d_base = layer_base + static_cast<std::size_t>(e) * expert_stride + down_off;
  const void* d_s = d_base + down_q_bytes;

  __shared__ union {
    struct {
      __half sx[16][72];
      __half sw[64][72];
    } wmma;
    struct {
      float sx[3][264];
    } small;
    float sc[16][68];
  } smem;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if (allow_wmma && cnt >= 4) {
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    const int rn = tid >> 1;
    const int rh = tid & 1;
    const int w_row = r0 + rn;
    const bool valid_w = (w_row < H);

    for (int blk = 0; blk < nb; ++blk) {
      const int k0 = blk << 6;
      for (int i = tid; i < 256; i += 128) {
        const int ts = i >> 4;
        const int kk = (i & 15) << 2;
        if (ts < cnt) {
          const __half* ap = moe_act_h + static_cast<std::size_t>(m0 + ts) * moe_i + k0 + kk;
          smem.wmma.sx[ts][kk + 0] = ap[0];
          smem.wmma.sx[ts][kk + 1] = ap[1];
          smem.wmma.sx[ts][kk + 2] = ap[2];
          smem.wmma.sx[ts][kk + 3] = ap[3];
        } else {
          smem.wmma.sx[ts][kk + 0] = __float2half(0.0f);
          smem.wmma.sx[ts][kk + 1] = __float2half(0.0f);
          smem.wmma.sx[ts][kk + 2] = __float2half(0.0f);
          smem.wmma.sx[ts][kk + 3] = __float2half(0.0f);
        }
      }

      if (valid_w) {
        dequantMoeChunk64ToHalf<Bits, Fp16Scales>(d_base, d_s, w_row, nb, blk, rh, &smem.wmma.sw[rn][0]);
      } else {
        const int col_base = rh << 5;
        #pragma unroll
        for (int j = 0; j < 32; ++j) smem.wmma.sw[rn][col_base + j] = __float2half(0.0f);
      }
      __syncthreads();

      #pragma unroll
      for (int ks = 0; ks < 64; ks += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
        wmma::load_matrix_sync(a_frag, &smem.wmma.sx[0][ks], 72);
        wmma::load_matrix_sync(b_frag, &smem.wmma.sw[wid * 16][ks], 72);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
      }
      __syncthreads();
    }

    wmma::store_matrix_sync(&smem.sc[0][wid * 16], c_frag, 68, wmma::mem_row_major);
    __syncthreads();

    const int out_elems = cnt * 64;
    for (int idx = tid; idx < out_elems; idx += 128) {
      const int ts = idx >> 6;
      const int c = idx & 63;
      const int out_r = r0 + c;
      if (out_r < H) {
        const int tok = sorted_tok[m0 + ts];
        const float w = sorted_w[m0 + ts];
        atomicAdd(&branch_out[static_cast<std::size_t>(tok) * H + out_r], smem.sc[ts][c] * w);
      }
    }
    return;
  }
#endif

  // Small M_e path: 2 passes of 32 rows (4 warps x 8 rows/warp) to cover 64 rows.
  const int row_sub = lane >> 2;
  const int b_sub = lane & 3;
  const std::size_t bpb = (Bits == 4) ? 32 : 16;
  const int row_a = r0 + wid * 8 + row_sub;
  const int row_b = r0 + 32 + wid * 8 + row_sub;

  for (int sub0 = 0; sub0 < cnt; sub0 += 3) {
    const int small_cnt = min(3, cnt - sub0);
    float acc0[3] = {0.0f, 0.0f, 0.0f};
    float acc1[3] = {0.0f, 0.0f, 0.0f};

    for (int b0 = 0; b0 < nb; b0 += 4) {
      const int chunk_b = min(4, nb - b0);
      const int chunk_f4 = chunk_b * 16;
      const int total_f4 = small_cnt * chunk_f4;
      for (int idx = tid; idx < total_f4; idx += 128) {
        const int ts = idx / chunk_f4;
        const int kf4 = idx % chunk_f4;
        const __half* ap = moe_act_h + static_cast<std::size_t>(m0 + sub0 + ts) * moe_i + (b0 << 6) + (kf4 << 2);
        const int kk = kf4 << 2;
        smem.small.sx[ts][kk + 0] = __half2float(ap[0]);
        smem.small.sx[ts][kk + 1] = __half2float(ap[1]);
        smem.small.sx[ts][kk + 2] = __half2float(ap[2]);
        smem.small.sx[ts][kk + 3] = __half2float(ap[3]);
      }
      __syncthreads();

      if (b_sub < chunk_b) {
        const int gb = b0 + b_sub;
        const int k_base = b_sub << 6;
        auto accumRow = [&](int rr, float* out_acc) {
          if (rr >= H) return;
          const float sc = readDevScale<Fp16Scales>(d_s, static_cast<std::size_t>(rr) * nb + gb);
          if constexpr (Bits == 4) {
            const std::uint32_t* rq = reinterpret_cast<const std::uint32_t*>(d_base + static_cast<std::size_t>(rr) * nb * bpb) + gb * 8;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
              const std::uint32_t pk = rq[w];
              #pragma unroll
              for (int j = 0; j < 8; ++j) {
                const float wv = static_cast<float>(static_cast<int>((pk >> (4 * j)) & 0x0Fu) - 8) * sc;
                const int kk = k_base + w * 8 + j;
                for (int ts = 0; ts < small_cnt; ++ts) out_acc[ts] += wv * smem.small.sx[ts][kk];
              }
            }
          } else {
            const std::uint32_t* rq = reinterpret_cast<const std::uint32_t*>(d_base + static_cast<std::size_t>(rr) * nb * bpb) + gb * 4;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
              const std::uint32_t pk = rq[w];
              #pragma unroll
              for (int j = 0; j < 16; ++j) {
                const float wv = static_cast<float>(static_cast<int>((pk >> (2 * j)) & 0x03u) - 2) * sc;
                const int kk = k_base + w * 16 + j;
                for (int ts = 0; ts < small_cnt; ++ts) out_acc[ts] += wv * smem.small.sx[ts][kk];
              }
            }
          }
        };
        accumRow(row_a, acc0);
        accumRow(row_b, acc1);
      }
      __syncthreads();
    }

    for (int ts = 0; ts < small_cnt; ++ts) {
      float v0 = acc0[ts], v1 = acc1[ts];
      v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 2);
      v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 1);
      v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 2);
      v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 1);
      if (b_sub == 0) {
        const int tok = sorted_tok[m0 + sub0 + ts];
        const float w = sorted_w[m0 + sub0 + ts];
        if (row_a < H) atomicAdd(&branch_out[static_cast<std::size_t>(tok) * H + row_a], v0 * w);
        if (row_b < H) atomicAdd(&branch_out[static_cast<std::size_t>(tok) * H + row_b], v1 * w);
      }
    }
  }
}

// --- Penalty Bitset & Fused Tile-Local Argmax LM Head ---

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

__global__ void shortlistLmHeadQ4Dp4aGemvArgmaxKernel(
    const std::int32_t* __restrict__ x_q_eo_words,
    const float* __restrict__ x_scales,
    const std::int32_t* __restrict__ x_sums8,
    const std::uint8_t* __restrict__ lm_q4,
    const float* __restrict__ lm_scales,
    const std::int32_t* __restrict__ shortlist_ids,
    const std::uint32_t* __restrict__ pen_bits_slot,
    const std::int32_t* __restrict__ extra_pen,
    int ex_cnt,
    float rep_penalty,
    int count,
    int H,
    int draft_check_tok,
    float* __restrict__ draft_logit_out,
    float* __restrict__ stage_vals,
    int* __restrict__ stage_keys) {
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
  for (int blk_base = 0; blk_base < nb; blk_base += 32) {
    const int chunk_blocks = min(32, nb - blk_base);
    const int total_words = chunk_blocks * 8;
    for (int idx = tid; idx < total_words; idx += 256) {
      const int b = idx >> 3;
      const int w = idx & 7;
      const std::size_t wb = static_cast<std::size_t>(blk_base + b) * 16;
      sx_even[idx] = x_q_eo_words[wb + w];
      sx_odd[idx] = x_q_eo_words[wb + 8 + w];
    }
    if (tid < chunk_blocks) {
      sx_scale[tid] = x_scales[blk_base + tid];
      sx_sum8[tid] = x_sums8[blk_base + tid];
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
  }
}

template <int TileM>
__global__ void shortlistLmHeadQ4Dp4aGemmArgmaxKernel(
    const std::int32_t* __restrict__ x_q_eo_words,
    const float* __restrict__ x_scales,
    const std::int32_t* __restrict__ x_sums8,
    const std::uint8_t* __restrict__ lm_q4,
    const float* __restrict__ lm_scales,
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
    int* __restrict__ stage_keys) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int row_sub = lane >> 2;
  const int b_sub = lane & 3;
  const int n0 = blockIdx.x * 64;
  const int k_row = n0 + warp_id * 8 + row_sub;
  const int m0 = blockIdx.y * TileM;
  const int tile_m = min(TileM, M_lm - m0);
  if (tile_m <= 0 || n0 >= count) return;

  const int v = (k_row < count) ? (shortlist_ids ? shortlist_ids[k_row] : k_row) : -1;
  const int nb = H >> 6;
  const std::uint8_t* row_q = (v >= 0) ? (lm_q4 + static_cast<std::size_t>(v) * (nb << 5)) : nullptr;

  __shared__ std::int32_t sx_even[TileM][32];
  __shared__ std::int32_t sx_odd[TileM][32];
  __shared__ float sx_scale[TileM][4];
  __shared__ std::int32_t sx_sum[TileM][4];
  __shared__ float s_tile[TileM][64];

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

  const int local_col = warp_id * 8 + row_sub;
  for (int ts = 0; ts < tile_m; ++ts) {
    float val = acc[ts];
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 2);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 1);
    if (b_sub == 0) {
      if (v >= 0) {
        const int m = m0 + ts;
        const int slot = lm_slots ? lm_slots[m] : 0;
        const std::uint32_t* pf = pen_bits + static_cast<std::size_t>(slot) * pen_words_per_slot;
        const std::int32_t* ex = extra_pen_counts ? (extra_pen_ids + extra_pen_offsets[m]) : nullptr;
        const int exc = extra_pen_counts ? extra_pen_counts[m] : 0;
        val = applyRepPenaltyBitset(val, v, pf, ex, exc, rep_penalty);
        if (draft_check_toks && draft_logits_out && v == draft_check_toks[m]) {
          draft_logits_out[m] = val;
        }
        s_tile[ts][local_col] = val;
      } else {
        s_tile[ts][local_col] = -INFINITY;
      }
    }
  }
  __syncthreads();

  if (tid < tile_m * 32) {
    const int ts = tid >> 5;
    const int c = tid & 31;
    const float v0 = s_tile[ts][c];
    const float v1 = s_tile[ts][c + 32];
    float bv = (v0 >= v1) ? v0 : v1;
    int bk = (v0 >= v1) ? (n0 + c) : (n0 + c + 32);
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
      const int ok = __shfl_xor_sync(0xFFFFFFFFu, bk, off);
      if (ov > bv || (ov == bv && ok < bk)) { bv = ov; bk = ok; }
    }
    if (c == 0) {
      const std::size_t out_off = static_cast<std::size_t>(m0 + ts) * gridDim.x + blockIdx.x;
      stage_vals[out_off] = bv;
      stage_keys[out_off] = bk;
    }
  }
}

__global__ void shortlistLmHeadQ4WmmaArgmaxKernel(
    const float* __restrict__ hidden,
    const std::uint8_t* __restrict__ lm_q4,
    const float* __restrict__ lm_scales,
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
    int* __restrict__ stage_keys) {
  const int n0 = blockIdx.x * 64;
  const int m0 = blockIdx.y * 32;
  const int tile_m = min(32, M_lm - m0);
  if (tile_m <= 0 || n0 >= count) return;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int wm = wid >> 2;
  const int wn = wid & 3;
  const int nb = H >> 6;

  __shared__ union {
    struct {
      __half sx[32][72];
      __half sw[64][72];
    } h;
    float sc[32][68];
  } smem;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
  wmma::fill_fragment(c_frag, 0.0f);

  const int rn = tid >> 2;
  const int rq = tid & 3;
  const int k_row = n0 + rn;
  const int v_row = (k_row < count) ? (shortlist_ids ? shortlist_ids[k_row] : k_row) : -1;

  for (int blk = 0; blk < nb; ++blk) {
    const int k0 = blk << 6;
    for (int i = tid; i < 512; i += 256) {
      const int ts = i >> 4;
      const int kk = (i & 15) << 2;
      float4 fv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (ts < tile_m) {
        fv = *reinterpret_cast<const float4*>(hidden + static_cast<std::size_t>(m0 + ts) * H + k0 + kk);
      }
      smem.h.sx[ts][kk + 0] = __float2half(fv.x);
      smem.h.sx[ts][kk + 1] = __float2half(fv.y);
      smem.h.sx[ts][kk + 2] = __float2half(fv.z);
      smem.h.sx[ts][kk + 3] = __float2half(fv.w);
    }

    if (v_row >= 0) {
      dequantQ4Chunk64ToHalf<false>(lm_q4, lm_scales, v_row, nb, blk, rq, &smem.h.sw[rn][0]);
    } else {
      const int col_base = rq << 4;
      #pragma unroll
      for (int j = 0; j < 16; ++j) smem.h.sw[rn][col_base + j] = __float2half(0.0f);
    }
    __syncthreads();

    if (wm * 16 < tile_m) {
      #pragma unroll
      for (int ks = 0; ks < 64; ks += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
        wmma::load_matrix_sync(a_frag, &smem.h.sx[wm * 16][ks], 72);
        wmma::load_matrix_sync(b_frag, &smem.h.sw[wn * 16][ks], 72);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
      }
    }
    __syncthreads();
  }

  if (wm * 16 < tile_m) {
    wmma::store_matrix_sync(&smem.sc[wm * 16][wn * 16], c_frag, 68, wmma::mem_row_major);
  }
  __syncthreads();

  const int out_elems = tile_m * 64;
  for (int idx = tid; idx < out_elems; idx += 256) {
    const int ts = idx >> 6;
    const int c = idx & 63;
    const int kr = n0 + c;
    if (kr < count) {
      const int m = m0 + ts;
      const int rv = shortlist_ids ? shortlist_ids[kr] : kr;
      const int slot = lm_slots ? lm_slots[m] : 0;
      const std::uint32_t* pf = pen_bits + static_cast<std::size_t>(slot) * pen_words_per_slot;
      const std::int32_t* ex = extra_pen_counts ? (extra_pen_ids + extra_pen_offsets[m]) : nullptr;
      const int exc = extra_pen_counts ? extra_pen_counts[m] : 0;
      const float val = applyRepPenaltyBitset(smem.sc[ts][c], rv, pf, ex, exc, rep_penalty);
      if (draft_check_toks && draft_logits_out && rv == draft_check_toks[m]) {
        draft_logits_out[m] = val;
      }
      smem.sc[ts][c] = val;
    } else {
      smem.sc[ts][c] = -INFINITY;
    }
  }
  __syncthreads();

  // Reduce 64 cols per row using 1 warp per row (8 rows at a time across 8 warps).
  for (int ts = wid; ts < tile_m; ts += 8) {
    const int lane_col = tid & 31;
    const float v0 = smem.sc[ts][lane_col];
    const float v1 = smem.sc[ts][lane_col + 32];
    float bv = (v0 >= v1) ? v0 : v1;
    int bk = (v0 >= v1) ? (n0 + lane_col) : (n0 + lane_col + 32);
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
      const int ok = __shfl_xor_sync(0xFFFFFFFFu, bk, off);
      if (ov > bv || (ov == bv && ok < bk)) { bv = ov; bk = ok; }
    }
    if (lane_col == 0) {
      const std::size_t out_off = static_cast<std::size_t>(m0 + ts) * gridDim.x + blockIdx.x;
      stage_vals[out_off] = bv;
      stage_keys[out_off] = bk;
    }
  }
#endif
}

__global__ void argmaxStage2Kernel(
    const float* __restrict__ stage_vals,
    const int* __restrict__ stage_keys,
    const std::int32_t* __restrict__ shortlist_ids,
    int nchunks,
    int M,
    std::int32_t* __restrict__ out_tokens,
    float* __restrict__ out_best_logits) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  if (m >= M) return;
  const float* sv = stage_vals + static_cast<std::size_t>(m) * nchunks;
  const int* sk = stage_keys + static_cast<std::size_t>(m) * nchunks;

  float best_v = -INFINITY;
  int best_k = INT_MAX;
  for (int i = tid; i < nchunks; i += blockDim.x) {
    const float val = sv[i];
    const int key = sk[i];
    if (val > best_v || (val == best_v && key < best_k)) { best_v = val; best_k = key; }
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
    out_tokens[m] = shortlist_ids ? shortlist_ids[fk] : fk;
    if (out_best_logits) out_best_logits[m] = fv;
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
  int plen = 0;
  __half* d_k = nullptr;
  __half* d_v = nullptr;
  ~CudaPrefixEntry() {
    if (d_k) cudaFree(d_k);
    if (d_v) cudaFree(d_v);
  }
  CudaPrefixEntry() = default;
  CudaPrefixEntry(CudaPrefixEntry&& o) noexcept
      : hash(o.hash), prefixIds(std::move(o.prefixIds)), plen(o.plen), d_k(o.d_k), d_v(o.d_v) {
    o.d_k = nullptr;
    o.d_v = nullptr;
    o.plen = 0;
  }
  CudaPrefixEntry(const CudaPrefixEntry&) = delete;
  CudaPrefixEntry& operator=(const CudaPrefixEntry&) = delete;
};

struct CudaGraphKey {
  int M;
  int M_lm;
  int count;
  int num_splits;
  std::uintptr_t d_sl;
  bool do_rep;
  bool has_judge;
  bool operator==(const CudaGraphKey& o) const noexcept {
    return M == o.M && M_lm == o.M_lm && count == o.count && num_splits == o.num_splits &&
           d_sl == o.d_sl && do_rep == o.do_rep && has_judge == o.has_judge;
  }
};

struct CudaGraphKeyHash {
  std::size_t operator()(const CudaGraphKey& k) const noexcept {
    std::size_t h = static_cast<std::size_t>(k.M) * 1099511628211ULL;
    h ^= static_cast<std::size_t>(k.M_lm) * 2654435761ULL;
    h ^= static_cast<std::size_t>(k.count) << 16;
    h ^= static_cast<std::size_t>(k.num_splits) << 3;
    h ^= static_cast<std::size_t>(k.d_sl);
    h ^= (k.do_rep ? 1ULL : 0ULL) | (k.has_judge ? 2ULL : 0ULL);
    return h;
  }
};

inline std::size_t alignUp64(std::size_t v) noexcept { return (v + 63) & ~std::size_t(63); }

class CudaLlmEngine {
 public:
  explicit CudaLlmEngine(const std::string& modelDir) {
    CUDA_CHECK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    device_name_ = prop.name;
    use_wmma_ = (prop.major >= 8);
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));

    const std::string dir = resolveModelDir(modelDir);
    manifest_ = loadManifest(dir);
    cfg_ = manifest_.config;
    const bool moe_arch = isMoeArch(cfg_.arch) || cfg_.numExperts > 0;
    if (cfg_.arch != "hunyuan-dense" && !moe_arch) {
      throw std::runtime_error("cuda_llm unsupported arch=" + cfg_.arch);
    }
    mapped_.open(dir + "/model.onnx.data");

    // Monolithic GPU allocation for all model.onnx.data dense tensors (1 cudaMalloc instead of ~630!).
    const std::size_t data_bytes = mapped_.size();
    CUDA_CHECK(cudaMalloc(&d_dense_weights_, data_bytes));
    CUDA_CHECK(cudaMemcpy(d_dense_weights_, mapped_.data(), data_bytes, cudaMemcpyHostToDevice));

    auto sliceDevPtr = [&](const std::string& name) -> void* {
      auto it = manifest_.tensors.find(name);
      if (it == manifest_.tensors.end()) throw std::runtime_error("Missing tensor in manifest: " + name);
      (void)mapped_.slicePtr(it->second, name);
      return d_dense_weights_ + it->second.offset;
    };
    auto sliceDevOpt = [&](const std::string& name) -> void* {
      auto it = manifest_.tensors.find(name);
      if (it == manifest_.tensors.end()) return nullptr;
      (void)mapped_.slicePtr(it->second, name);
      return d_dense_weights_ + it->second.offset;
    };

    d_emb_q4_ = static_cast<std::uint8_t*>(sliceDevPtr("emb_q4"));
    d_emb_s_ = static_cast<float*>(sliceDevPtr("emb_scales"));
    d_cos_ = static_cast<float*>(sliceDevPtr("cos_cache"));
    d_sin_ = static_cast<float*>(sliceDevPtr("sin_cache"));
    d_final_ln_ = static_cast<float*>(sliceDevPtr("final_ln"));
    d_lm_q4_ = static_cast<std::uint8_t*>(sliceDevPtr("lm_head_q4"));
    d_lm_s_ = static_cast<float*>(sliceDevPtr("lm_head_scales"));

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
      if (free_mem >= total_moe_bytes + headroom && moe_mapped_.size() <= free_mem - headroom) {
        moe_in_vram_ = true;
        CUDA_CHECK(cudaMalloc(&d_moe_all_, moe_mapped_.size()));
        CUDA_CHECK(cudaMemcpy(d_moe_all_, moe_mapped_.data(), moe_mapped_.size(), cudaMemcpyHostToDevice));
      } else {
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

    layers_.resize(cfg_.numHiddenLayers);
    max_inter_ = cfg_.intermediateSize;
    for (int i = 0; i < cfg_.numHiddenLayers; ++i) {
      const std::string p = "l" + std::to_string(i) + "_";
      auto& ly = layers_[i];
      ly.ln1 = static_cast<float*>(sliceDevPtr(p + "ln1"));
      ly.ln2 = static_cast<float*>(sliceDevPtr(p + "ln2"));
      ly.qn = static_cast<float*>(sliceDevPtr(p + "qn"));
      ly.kn = static_cast<float*>(sliceDevPtr(p + "kn"));
      ly.qkv_q4 = static_cast<std::uint8_t*>(sliceDevPtr(p + "qkv_q4"));
      ly.qkv_s = static_cast<float*>(sliceDevPtr(p + "qkv_scales"));
      ly.qkv_bias = static_cast<float*>(sliceDevOpt(p + "qkv_bias"));
      ly.o_q4 = static_cast<std::uint8_t*>(sliceDevPtr(p + "o_q4"));
      ly.o_s = static_cast<float*>(sliceDevPtr(p + "o_scales"));
      ly.gu_q4 = static_cast<std::uint8_t*>(sliceDevPtr(p + "gu_q4"));
      ly.gu_s = static_cast<float*>(sliceDevPtr(p + "gu_scales"));
      ly.d_q4 = static_cast<std::uint8_t*>(sliceDevPtr(p + "d_q4"));
      ly.d_s = static_cast<float*>(sliceDevPtr(p + "d_scales"));

      const auto& gu_ts = manifest_.tensors.at(p + "gu_q4");
      ly.inter = (!gu_ts.dims.empty()) ? static_cast<int>(gu_ts.dims[0] / 2) : cfg_.intermediateSize;
      max_inter_ = std::max(max_inter_, ly.inter);

      if (has_moe_ && i >= cfg_.firstMoeLayer &&
          static_cast<std::uint32_t>(i) < moe_hdr_.numLayers && moe_hdr_.layerOffsets[i] != 0) {
        ly.router_w = static_cast<float*>(sliceDevOpt(p + "router_w"));
        if (ly.router_w) {
          ly.is_moe = true;
          ly.router_bias = static_cast<float*>(sliceDevOpt(p + "router_bias"));
          if (d_moe_all_) {
            ly.d_moe_layer = d_moe_all_ + moe_hdr_.layerOffsets[i];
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
    if (d_pref_k_ptrs_) cudaFree(d_pref_k_ptrs_);
    if (d_pref_v_ptrs_) cudaFree(d_pref_v_ptrs_);
    if (d_slot_pref_len_) cudaFree(d_slot_pref_len_);
    if (d_pen_bits_) cudaFree(d_pen_bits_);
    if (d_dense_weights_) cudaFree(d_dense_weights_);
    if (d_moe_all_) cudaFree(d_moe_all_);
    if (moe_host_registered_ && moe_mapped_.data()) cudaHostUnregister(const_cast<std::uint8_t*>(moe_mapped_.data()));
    if (h_moe_pinned_) cudaFreeHost(h_moe_pinned_);
    auto freePtr = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freePtr(d_in_ids_); freePtr(d_pos_ids_); freePtr(d_slot_ids_); freePtr(d_kv_wpos_);
    freePtr(d_next_tokens_); freePtr(d_next_logits_); freePtr(d_draft_check_toks_); freePtr(d_draft_logits_);
    freePtr(d_lm_indices_); freePtr(d_lm_slots_);
    freePtr(d_extra_pen_ids_); freePtr(d_extra_pen_offs_); freePtr(d_extra_pen_cnts_);
    freePtr(d_hidden_); freePtr(d_normed_); freePtr(d_lm_hidden_);
    freePtr(d_qkv_); freePtr(d_q_); freePtr(d_attn_);
    freePtr(d_split_m_); freePtr(d_split_l_); freePtr(d_split_o_);
    freePtr(d_branch_); freePtr(d_gu_); freePtr(d_act_);
    freePtr(d_xq_words_); freePtr(d_x_scales_); freePtr(d_x_sums_);
    freePtr(d_moe_top_exp_); freePtr(d_moe_top_w_);
    freePtr(d_moe_tile_exp_); freePtr(d_moe_tile_m0_); freePtr(d_moe_tile_cnt_); freePtr(d_moe_num_tiles_);
    freePtr(d_moe_sorted_tok_); freePtr(d_moe_sorted_w_);
    freePtr(d_moe_act_h_);
    freePtr(d_argmax_vals_); freePtr(d_argmax_idx_);
    if (stream_) cudaStreamDestroy(stream_);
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
    breq.specJudgeMargin = req.specJudgeMargin;
    breq.moeTopKThreshold = req.moeTopKThreshold;
    breq.moeMinTopK = req.moeMinTopK;
    breq.oneShotDraftPrefill = req.oneShotDraftPrefill;
    breq.items.push_back(BatchFrameItem{{}, req.suffixIds, {}, req.draftIds, req.maxNewTokens});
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

    const std::size_t adaptive_k = (B >= 8) ? 0 : (B >= 4 ? std::min<std::size_t>(req.specDraftLen, 4) : std::min<std::size_t>(req.specDraftLen, 64));
    const std::size_t spec_k_max = std::min<std::size_t>(adaptive_k, 16);
    int max_local_needed = 0;
    int max_prefix_len = 0;
    std::size_t sum_suf_and_draft = 0;
    std::vector<int> oneshot_draft_lens(B, 0);
    for (std::size_t i = 0; i < B; ++i) {
      int d_len = 0;
      if (req.oneShotDraftPrefill && !req.items[i].draftIds.empty() && req.items[i].maxNewTokens > 1) {
        d_len = static_cast<int>(std::min<std::size_t>({
            req.items[i].draftIds.size(),
            static_cast<std::size_t>(req.items[i].maxNewTokens - 1),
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

    ensureKvSlots(B, max_local_needed);
    ensurePenBitsSlots(B);

    const bool do_rep = (req.repetitionPenalty != 1.0f);
    if (do_rep) {
      CUDA_CHECK(cudaMemsetAsync(d_pen_bits_, 0, B * pen_words_per_slot_ * sizeof(std::uint32_t), stream_));
    }

    // Resolve per-item shortlists onto device cache.
    std::vector<const std::int32_t*> item_d_sl(B, nullptr);
    std::vector<int> item_sl_cnt(B, cfg_.vocabSize);
    for (std::size_t i = 0; i < B; ++i) {
      const auto& sl_vec = !req.items[i].shortlistIds.empty() ? req.items[i].shortlistIds : req.shortlistIds;
      if (!sl_vec.empty()) {
        item_d_sl[i] = getOrUploadShortlist(sl_vec);
        item_sl_cnt[i] = static_cast<int>(sl_vec.size());
      }
    }

    const std::size_t max_m = std::max<std::size_t>({static_cast<std::size_t>(max_prefix_len), sum_suf_and_draft, B * (1 + spec_k_max)});
    const std::size_t max_lm = std::max<std::size_t>({sum_suf_and_draft, B * (1 + spec_k_max), 16});
    ensureScratch(max_m, max_lm);

    std::unordered_set<std::int32_t> stop_set(req.stopIds.begin(), req.stopIds.end());
    auto is_stop = [&](std::int32_t tok) { return tok == req.eosTokenId || stop_set.count(tok) != 0; };

    const float moe_thresh = req.moeTopKThreshold;
    const int moe_min_k = req.moeMinTopK > 0 ? req.moeMinTopK : 2;
    const std::size_t prefix_cap = std::max<std::size_t>(128, B + 16);

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int> past_lens(B, 0);
    std::vector<const __half*> h_pref_k(B, nullptr), h_pref_v(B, nullptr);
    std::vector<int> h_pref_len(B, 0);

    // 1) Shared / Per-item Read-Only Prefix KV Lookup / Prefill (Zero KV Copy on Hit & Broadcast!).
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
        std::vector<const __half*> zero_pk(B, nullptr), zero_pv(B, nullptr);
        std::vector<int> zero_pl(B, 0);
        uploadPrefixBindings(zero_pk, zero_pv, zero_pl);

        std::vector<const std::int32_t*> dummy_sl(1, item_d_sl[i]);
        std::vector<int> dummy_cnt(1, item_sl_cnt[i]);
        forwardTokens(eff_prefixes[i].data(), ppos.data(), pslot.data(), pwpos.data(), plen,
                      nullptr, nullptr, dummy_sl.data(), dummy_cnt.data(),
                      nullptr, nullptr, nullptr, nullptr, 0,
                      req.repetitionPenalty, moe_thresh, moe_min_k, nullptr, nullptr, nullptr);
        forward_calls++;

        CudaPrefixEntry entry;
        entry.hash = h;
        entry.prefixIds = eff_prefixes[i];
        entry.plen = plen;
        const std::size_t total_elems = static_cast<std::size_t>(cfg_.numHiddenLayers) * cfg_.numKeyValueHeads * plen * cfg_.headDim;
        CUDA_CHECK(cudaMalloc(&entry.d_k, total_elems * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&entry.d_v, total_elems * sizeof(__half)));
        const std::size_t layer_stride = static_cast<std::size_t>(cfg_.numKeyValueHeads) * kv_seq_cap_ * cfg_.headDim;
        for (int l = 0; l < cfg_.numHiddenLayers; ++l) {
          for (int kvh = 0; kvh < cfg_.numKeyValueHeads; ++kvh) {
            const std::size_t src_off = static_cast<std::size_t>(l) * layer_stride + static_cast<std::size_t>(kvh) * kv_seq_cap_ * cfg_.headDim;
            const std::size_t dst_off = (static_cast<std::size_t>(l) * cfg_.numKeyValueHeads + kvh) * plen * cfg_.headDim;
            const std::size_t bytes = static_cast<std::size_t>(plen) * cfg_.headDim * sizeof(__half);
            CUDA_CHECK(cudaMemcpyAsync(entry.d_k + dst_off, d_k_slab_ + src_off, bytes, cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(entry.d_v + dst_off, d_v_slab_ + src_off, bytes, cudaMemcpyDeviceToDevice, stream_));
          }
        }
        while (prefix_lru_.size() >= prefix_cap) prefix_lru_.pop_back();
        prefix_lru_.push_front(std::move(entry));
        hit = &prefix_lru_.front();
      }
      h_pref_k[i] = hit->d_k;
      h_pref_v[i] = hit->d_v;
      h_pref_len[i] = plen;
      past_lens[i] = plen;
    }
    uploadPrefixBindings(h_pref_k, h_pref_v, h_pref_len);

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

    // 2) Packed Batched Suffix + 1-Shot Draft Prefill.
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
        pre_draft_checks.push_back((j < d_len && req.specJudgeMargin > 0.0f)
                                       ? static_cast<std::int32_t>(req.items[i].draftIds[j])
                                       : -1);
      }
    }

    const int M_pre_lm = static_cast<int>(pack_lm_idx.size());
    std::vector<std::int32_t> pre_preds(M_pre_lm, 0);
    std::vector<float> pre_pred_logits(M_pre_lm, 0.0f);
    std::vector<float> pre_draft_logits(M_pre_lm, -INFINITY);

    forwardTokens(pack_toks.data(), pack_pos.data(), pack_slots.data(), pack_wpos.data(), static_cast<int>(pack_toks.size()),
                  pack_lm_idx.data(), pack_lm_slots.data(), pre_lm_sl.data(), pre_lm_sl_cnt.data(),
                  extra_pen_ids.data(), extra_pen_offs.data(), extra_pen_cnts.data(),
                  (req.specJudgeMargin > 0.0f) ? pre_draft_checks.data() : nullptr,
                  M_pre_lm, req.repetitionPenalty, moe_thresh, moe_min_k,
                  pre_preds.data(),
                  (req.specJudgeMargin > 0.0f) ? pre_pred_logits.data() : nullptr,
                  (req.specJudgeMargin > 0.0f) ? pre_draft_logits.data() : nullptr);
    forward_calls++;

    std::vector<GpuDraftMatcher> matchers(B);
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
        const bool ok = (pre_preds[lm0 + j] == d_tok) ||
                        (req.specJudgeMargin > 0.0f && (pre_pred_logits[lm0 + j] - pre_draft_logits[lm0 + j] <= req.specJudgeMargin));
        if (ok) {
          accepted++;
          bonus_tok = pre_preds[lm0 + j + 1];
        } else {
          bonus_tok = pre_preds[lm0 + j];
          break;
        }
      }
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
        batch_out[i].push_back(dt);
      }
      accepted_drafts += static_cast<std::uint32_t>(accepted);
      if (accepted > 0) matchers[i].advance(static_cast<std::size_t>(accepted));
      cur_toks[i] = hit_stop ? req.eosTokenId : bonus_tok;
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

    // 3) Active-Slot Batched Speculative Decode.
    std::vector<std::size_t> active_slots;
    for (std::size_t i = 0; i < B; ++i) {
      if (!is_stop(cur_toks[i]) && batch_out[i].size() < req.items[i].maxNewTokens) active_slots.push_back(i);
    }

    std::vector<std::vector<std::int32_t>> slot_drafts(B);
    std::vector<bool> slot_from_bergamot(B, false);
    std::vector<std::int32_t> step_toks, step_pos, step_next, step_draft_checks;
    std::vector<float> step_next_logits, step_draft_logits;
    std::vector<int> step_slots, step_wpos, step_lm_idx, step_lm_slots, step_ex_offs, step_ex_cnts;
    std::vector<const std::int32_t*> step_lm_sl;
    std::vector<int> step_lm_sl_cnt;
    std::vector<int> slot_off(B), slot_len(B);

    while (!active_slots.empty()) {
      step_toks.clear(); step_pos.clear(); step_slots.clear(); step_wpos.clear();
      step_lm_idx.clear(); step_lm_slots.clear(); step_ex_offs.clear(); step_ex_cnts.clear();
      step_lm_sl.clear(); step_lm_sl_cnt.clear(); step_draft_checks.clear();

      const std::size_t cur_active = active_slots.size();
      const std::size_t cur_k_cap = (cur_active >= 8) ? 0
                                  : (cur_active >= 4 ? std::min<std::size_t>(req.specDraftLen, 4)
                                                     : std::min<std::size_t>(req.specDraftLen, 16));

      std::vector<std::size_t> run_slots;
      run_slots.reserve(cur_active);
      for (std::size_t s : active_slots) {
        const std::int32_t prev_tok = batch_out[s].empty() ? 0 : batch_out[s].back();
        const bool has_prev = !batch_out[s].empty();
        batch_out[s].push_back(cur_toks[s]);
        if (batch_out[s].size() >= req.items[s].maxNewTokens) continue;
        run_slots.push_back(s);

        const std::size_t rem = req.items[s].maxNewTokens - batch_out[s].size();
        const std::size_t k_budget = std::min(cur_k_cap, rem);
        slot_drafts[s].clear();
        slot_from_bergamot[s] = false;
        const bool allow_skip1 = (req.specJudgeMargin >= 2.0f && !has_moe_);
        if (k_budget > 0 && !matchers[s].empty()) {
          slot_from_bergamot[s] = matchers[s].propose(prev_tok, has_prev, cur_toks[s], k_budget, allow_skip1, is_stop, slot_drafts[s]);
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
          step_ex_offs.push_back(off);
          step_ex_cnts.push_back(i + 1);
          step_draft_checks.push_back((i < K && req.specJudgeMargin > 0.0f) ? slot_drafts[s][i] : -1);
        }
      }

      step_next.resize(M_step);
      step_next_logits.resize(M_step);
      step_draft_logits.assign(M_step, -INFINITY);
      forwardTokens(step_toks.data(), step_pos.data(), step_slots.data(), step_wpos.data(), M_step,
                    step_lm_idx.data(), step_lm_slots.data(), step_lm_sl.data(), step_lm_sl_cnt.data(),
                    step_toks.data(), step_ex_offs.data(), step_ex_cnts.data(),
                    (req.specJudgeMargin > 0.0f) ? step_draft_checks.data() : nullptr,
                    M_step, req.repetitionPenalty, moe_thresh, moe_min_k,
                    step_next.data(),
                    (req.specJudgeMargin > 0.0f) ? step_next_logits.data() : nullptr,
                    (req.specJudgeMargin > 0.0f) ? step_draft_logits.data() : nullptr);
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
          const bool ok = (step_next[off + i] == slot_drafts[s][i]) ||
                          (req.specJudgeMargin > 0.0f && (step_next_logits[off + i] - step_draft_logits[off + i] <= req.specJudgeMargin));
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
          for (int i = 0; i < 1 + accepted; ++i) {
            acc_toks.push_back(step_toks[off + i]);
            acc_slots.push_back(static_cast<int>(s));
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
        CUDA_CHECK(cudaMemcpyAsync(d_in_ids_, acc_toks.data(), acc_toks.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_slot_ids_, acc_slots.data(), acc_slots.size() * sizeof(int), cudaMemcpyHostToDevice, stream_));
        markPenBitsBatchKernel<<<(acc_toks.size() + 255) / 256, 256, 0, stream_>>>(
            d_in_ids_, d_slot_ids_, static_cast<int>(acc_toks.size()), cfg_.vocabSize, pen_words_per_slot_, d_pen_bits_);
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
      const std::vector<const __half*>& pk,
      const std::vector<const __half*>& pv,
      const std::vector<int>& plen) {
    const std::size_t n = pk.size();
    CUDA_CHECK(cudaMemcpyAsync(d_pref_k_ptrs_, pk.data(), n * sizeof(__half*), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_pref_v_ptrs_, pv.data(), n * sizeof(__half*), cudaMemcpyHostToDevice, stream_));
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
    CUDA_CHECK(cudaMalloc(&d_kv_slab_, 2 * half_elems * sizeof(__half)));
    d_k_slab_ = d_kv_slab_;
    d_v_slab_ = d_kv_slab_ + half_elems;

    if (new_slots > kv_slot_cap_) {
      if (d_pref_k_ptrs_) cudaFree(d_pref_k_ptrs_);
      if (d_pref_v_ptrs_) cudaFree(d_pref_v_ptrs_);
      if (d_slot_pref_len_) cudaFree(d_slot_pref_len_);
      CUDA_CHECK(cudaMalloc(&d_pref_k_ptrs_, new_slots * sizeof(__half*)));
      CUDA_CHECK(cudaMalloc(&d_pref_v_ptrs_, new_slots * sizeof(__half*)));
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
    CUDA_CHECK(cudaMemset(d_pen_bits_, 0, total_words * sizeof(std::uint32_t)));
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
      const int max_k = std::max({H, q_dim, max_inter_});
      const int max_nb = max_k / 64;
      const int max_splits = 8;
      reallocBuf(d_in_ids_, new_m * sizeof(std::int32_t));
      reallocBuf(d_pos_ids_, new_m * sizeof(std::int32_t));
      reallocBuf(d_slot_ids_, new_m * sizeof(int));
      reallocBuf(d_kv_wpos_, new_m * sizeof(int));
      reallocBuf(d_hidden_, new_m * H * sizeof(float));
      reallocBuf(d_normed_, new_m * H * sizeof(float));
      reallocBuf(d_qkv_, new_m * (q_dim + 2 * kv_dim) * sizeof(float));
      reallocBuf(d_q_, new_m * q_dim * sizeof(float));
      reallocBuf(d_attn_, new_m * q_dim * sizeof(float));
      reallocBuf(d_split_m_, new_m * cfg_.numAttentionHeads * max_splits * sizeof(float));
      reallocBuf(d_split_l_, new_m * cfg_.numAttentionHeads * max_splits * sizeof(float));
      reallocBuf(d_split_o_, new_m * cfg_.numAttentionHeads * max_splits * cfg_.headDim * sizeof(float));
      reallocBuf(d_branch_, new_m * H * sizeof(float));
      reallocBuf(d_gu_, new_m * 2 * max_inter_ * sizeof(float));
      reallocBuf(d_act_, new_m * max_inter_ * sizeof(float));
      reallocBuf(d_xq_words_, new_m * max_nb * 16 * sizeof(std::int32_t));
      reallocBuf(d_x_scales_, new_m * max_nb * sizeof(float));
      reallocBuf(d_x_sums_, new_m * max_nb * sizeof(std::int32_t));
      if (has_moe_) {
        const int top_k = std::max(1, cfg_.numExpertsPerTok > 0 ? cfg_.numExpertsPerTok : static_cast<int>(moe_hdr_.topK));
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
      reallocBuf(d_draft_check_toks_, new_lm * sizeof(std::int32_t));
      reallocBuf(d_draft_logits_, new_lm * sizeof(float));
      reallocBuf(d_lm_indices_, new_lm * sizeof(int));
      reallocBuf(d_lm_slots_, new_lm * sizeof(int));
      reallocBuf(d_lm_hidden_, new_lm * cfg_.hiddenSize * sizeof(float));
      reallocBuf(d_extra_pen_offs_, new_lm * sizeof(int));
      reallocBuf(d_extra_pen_cnts_, new_lm * sizeof(int));
      reallocBuf(d_argmax_vals_, new_lm * max_n_chunks * sizeof(float));
      reallocBuf(d_argmax_idx_, new_lm * max_n_chunks * sizeof(int));
      scratch_lm_ = new_lm;
    }
    if (extra_pen_cap_ < M * 64) {
      invalidateGraphs();
      if (d_extra_pen_ids_) cudaFree(d_extra_pen_ids_);
      extra_pen_cap_ = std::max<std::size_t>(M * 64, 4096);
      CUDA_CHECK(cudaMalloc(&d_extra_pen_ids_, extra_pen_cap_ * sizeof(std::int32_t)));
    }
  }

  void launchQ4Matmul(const float* x, const std::uint8_t* wq, const float* ws,
                      const float* bias, int M, int N, int K, float* out) {
    if (M == 1) {
      quantizeQ8EvenOddKernel<<<dim3(K >> 6, 1), 32, 0, stream_>>>(x, 1, K, d_xq_words_, d_x_scales_, d_x_sums_);
      q4GemvDp4aPreQuantKernel<false><<<(N + 15) / 16, 256, 0, stream_>>>(
          d_xq_words_, d_x_scales_, d_x_sums_, wq, ws, bias, N, K, out);
    } else if (use_wmma_ && M >= 8) {
      q4GemmWmmaKernel<false><<<dim3((N + 63) / 64, (M + 31) / 32), 256, 0, stream_>>>(
          x, wq, ws, bias, M, N, K, out);
    } else {
      quantizeQ8EvenOddKernel<<<dim3(K >> 6, M), 32, 0, stream_>>>(x, M, K, d_xq_words_, d_x_scales_, d_x_sums_);
      q4GemmDp4aKernel<8, false><<<dim3((N + 63) / 64, (M + 7) / 8), 256, 0, stream_>>>(
          d_xq_words_, d_x_scales_, d_x_sums_, wq, ws, bias, M, N, K, out);
    }
  }

  void encodeTransformerPass(int M, int num_splits, float moe_thresh, int moe_min_k) {
    const int H = cfg_.hiddenSize;
    const int q_dim = cfg_.numAttentionHeads * cfg_.headDim;
    const int kv_dim = cfg_.numKeyValueHeads * cfg_.headDim;
    const int qkv_dim = q_dim + 2 * kv_dim;
    const int total_heads = cfg_.numAttentionHeads + 2 * cfg_.numKeyValueHeads;
    const int rope_threads = std::max(32, cfg_.headDim / 2);

    gatherEmbQ4Kernel<<<dim3((H + 255) / 256, M), 256, 0, stream_>>>(
        d_emb_q4_, d_emb_s_, d_in_ids_, H, cfg_.vocabSize, M, d_hidden_);
    rmsNormKernel<<<M, 256, 0, stream_>>>(d_hidden_, layers_[0].ln1, H, cfg_.rmsNormEps, d_normed_);

    for (int l = 0; l < cfg_.numHiddenLayers; ++l) {
      const auto& ly = layers_[l];
      const int inter = ly.inter;

      launchQ4Matmul(d_normed_, ly.qkv_q4, ly.qkv_s, ly.qkv_bias, M, qkv_dim, H, d_qkv_);

      hunyuanRopeQkNormWriteKvKernel<<<dim3(total_heads, M), rope_threads, 0, stream_>>>(
          d_qkv_, d_pos_ids_, d_cos_, d_sin_, ly.qn, ly.kn,
          d_slot_ids_, d_kv_wpos_, d_slot_pref_len_,
          l, cfg_.numHiddenLayers, cfg_.numAttentionHeads, cfg_.numKeyValueHeads, cfg_.headDim, kv_seq_cap_,
          cfg_.rmsNormEps, cfg_.qkNormBeforeRope ? 1 : 0, M,
          d_q_, d_k_slab_, d_v_slab_);

      gqaAttentionSplitKernel<<<dim3(cfg_.numKeyValueHeads, M, num_splits), cfg_.headDim, 0, stream_>>>(
          d_q_, d_k_slab_, d_v_slab_, d_pref_k_ptrs_, d_pref_v_ptrs_, d_slot_pref_len_,
          d_slot_ids_, d_kv_wpos_, l, cfg_.numHiddenLayers, M,
          cfg_.numAttentionHeads, cfg_.numKeyValueHeads, kv_seq_cap_, cfg_.headDim, num_splits,
          d_attn_, d_split_m_, d_split_l_, d_split_o_);

      if (num_splits > 1) {
        gqaSplitReduceKernel<<<dim3(cfg_.numAttentionHeads, M), cfg_.headDim, 0, stream_>>>(
            d_split_m_, d_split_l_, d_split_o_, M, cfg_.numAttentionHeads, cfg_.headDim, num_splits, d_attn_);
      }

      launchQ4Matmul(d_attn_, ly.o_q4, ly.o_s, nullptr, M, H, q_dim, d_branch_);
      skipRmsNormKernel<<<M, 256, 0, stream_>>>(d_hidden_, d_branch_, ly.ln2, H, cfg_.rmsNormEps, d_normed_);

      launchQ4Matmul(d_normed_, ly.gu_q4, ly.gu_s, nullptr, M, 2 * inter, H, d_gu_);
      swigluKernel<<<(M * inter + 255) / 256, 256, 0, stream_>>>(d_gu_, inter, M, d_act_);
      launchQ4Matmul(d_act_, ly.d_q4, ly.d_s, nullptr, M, H, inter, d_branch_);

      if (ly.is_moe) {
        const int E = static_cast<int>(moe_hdr_.numExperts);
        const int moe_i = static_cast<int>(moe_hdr_.moeInterSize);
        const int top_k = std::max(1, cfg_.numExpertsPerTok > 0 ? cfg_.numExpertsPerTok : static_cast<int>(moe_hdr_.topK));
        const float route_scale = cfg_.routerScalingFactor > 0.0f ? cfg_.routerScalingFactor : moe_hdr_.routeScale;
        const int num_assign = M * top_k;
        const int max_tiles = std::min(num_assign, E + (num_assign + 15) / 16);

        moeRouterTopKKernel<<<M, 256, 0, stream_>>>(
            d_normed_, ly.router_w, ly.router_bias, M, H, E, top_k, route_scale, moe_thresh, moe_min_k,
            d_moe_top_exp_, d_moe_top_w_);

        moeCountAndScheduleKernel<<<1, 256, 0, stream_>>>(
            d_moe_top_exp_, d_moe_top_w_, num_assign, E, top_k,
            d_moe_tile_exp_, d_moe_tile_m0_, d_moe_tile_cnt_, d_moe_num_tiles_,
            d_moe_sorted_tok_, d_moe_sorted_w_);

        auto launchGu = [&](auto bits_tag, auto fp16_tag, auto fused_tag) {
          moeGroupedGateUpSwigluKernel<decltype(bits_tag)::value, decltype(fp16_tag)::value, decltype(fused_tag)::value>
              <<<dim3((moe_i + 31) / 32, max_tiles), 128, 0, stream_>>>(
                  d_normed_, ly.d_moe_layer, moe_expert_stride_, moe_gate_q_bytes_, moe_gate_bytes_, moe_up_q_bytes_,
                  d_moe_tile_exp_, d_moe_tile_m0_, d_moe_tile_cnt_, d_moe_num_tiles_, d_moe_sorted_tok_,
                  H, moe_i, use_wmma_, d_moe_act_h_);
        };
        auto launchDown = [&](auto bits_tag, auto fp16_tag) {
          moeGroupedDownAccumKernel<decltype(bits_tag)::value, decltype(fp16_tag)::value>
              <<<dim3((H + 63) / 64, max_tiles), 128, 0, stream_>>>(
                  d_moe_act_h_, ly.d_moe_layer, moe_expert_stride_, moe_gate_bytes_ + moe_up_bytes_, moe_down_q_bytes_,
                  d_moe_tile_exp_, d_moe_tile_m0_, d_moe_tile_cnt_, d_moe_num_tiles_,
                  d_moe_sorted_tok_, d_moe_sorted_w_, H, moe_i, use_wmma_, d_branch_);
        };

        if (moe_hdr_.bits == 4) {
          if (moe_fp16_scales_) {
            if (moe_fused_gu_) launchGu(std::integral_constant<int, 4>{}, std::true_type{}, std::true_type{});
            else launchGu(std::integral_constant<int, 4>{}, std::true_type{}, std::false_type{});
            launchDown(std::integral_constant<int, 4>{}, std::true_type{});
          } else {
            if (moe_fused_gu_) launchGu(std::integral_constant<int, 4>{}, std::false_type{}, std::true_type{});
            else launchGu(std::integral_constant<int, 4>{}, std::false_type{}, std::false_type{});
            launchDown(std::integral_constant<int, 4>{}, std::false_type{});
          }
        } else {
          if (moe_fp16_scales_) {
            if (moe_fused_gu_) launchGu(std::integral_constant<int, 2>{}, std::true_type{}, std::true_type{});
            else launchGu(std::integral_constant<int, 2>{}, std::true_type{}, std::false_type{});
            launchDown(std::integral_constant<int, 2>{}, std::true_type{});
          } else {
            if (moe_fused_gu_) launchGu(std::integral_constant<int, 2>{}, std::false_type{}, std::true_type{});
            else launchGu(std::integral_constant<int, 2>{}, std::false_type{}, std::false_type{});
            launchDown(std::integral_constant<int, 2>{}, std::false_type{});
          }
        }
      }

      const float* next_ln = (l + 1 < cfg_.numHiddenLayers) ? layers_[l + 1].ln1 : d_final_ln_;
      skipRmsNormKernel<<<M, 256, 0, stream_>>>(d_hidden_, d_branch_, next_ln, H, cfg_.rmsNormEps, d_normed_);
    }
  }

  void encodeLmHeadPass(
      int M, int M_lm, const std::int32_t* d_sl, int count, float rep_penalty,
      bool has_lm_indices, bool has_extra_pen, bool has_judge,
      std::int32_t* d_out_toks, float* d_out_best_logits, float* d_out_draft_logits) {
    const int H = cfg_.hiddenSize;
    const float* lm_x = d_normed_;
    if (has_lm_indices) {
      gatherRowsKernel<<<(M_lm * H + 255) / 256, 256, 0, stream_>>>(d_normed_, d_lm_indices_, M_lm, H, d_lm_hidden_);
      lm_x = d_lm_hidden_;
    }

    int argmax_chunks = 1;
    if (M_lm == 1) {
      argmax_chunks = (count + 15) / 16;
      quantizeQ8EvenOddKernel<<<dim3(H >> 6, 1), 32, 0, stream_>>>(lm_x, 1, H, d_xq_words_, d_x_scales_, d_x_sums_);
      shortlistLmHeadQ4Dp4aGemvArgmaxKernel<<<argmax_chunks, 256, 0, stream_>>>(
          d_xq_words_, d_x_scales_, d_x_sums_, d_lm_q4_, d_lm_s_, d_sl,
          d_pen_bits_, has_extra_pen ? d_extra_pen_ids_ : nullptr, 0,
          rep_penalty, count, H, 0, nullptr, d_argmax_vals_, d_argmax_idx_);
    } else if (use_wmma_ && M_lm >= 8) {
      argmax_chunks = (count + 63) / 64;
      shortlistLmHeadQ4WmmaArgmaxKernel<<<dim3(argmax_chunks, (M_lm + 31) / 32), 256, 0, stream_>>>(
          lm_x, d_lm_q4_, d_lm_s_, d_sl, d_pen_bits_, d_lm_slots_,
          has_extra_pen ? d_extra_pen_ids_ : nullptr,
          has_extra_pen ? d_extra_pen_offs_ : nullptr,
          has_extra_pen ? d_extra_pen_cnts_ : nullptr,
          rep_penalty, M_lm, count, H, pen_words_per_slot_,
          has_judge ? d_draft_check_toks_ : nullptr,
          has_judge ? d_out_draft_logits : nullptr,
          d_argmax_vals_, d_argmax_idx_);
    } else {
      argmax_chunks = (count + 63) / 64;
      quantizeQ8EvenOddKernel<<<dim3(H >> 6, M_lm), 32, 0, stream_>>>(lm_x, M_lm, H, d_xq_words_, d_x_scales_, d_x_sums_);
      shortlistLmHeadQ4Dp4aGemmArgmaxKernel<8><<<dim3(argmax_chunks, (M_lm + 7) / 8), 256, 0, stream_>>>(
          d_xq_words_, d_x_scales_, d_x_sums_, d_lm_q4_, d_lm_s_, d_sl, d_pen_bits_, d_lm_slots_,
          has_extra_pen ? d_extra_pen_ids_ : nullptr,
          has_extra_pen ? d_extra_pen_offs_ : nullptr,
          has_extra_pen ? d_extra_pen_cnts_ : nullptr,
          rep_penalty, M_lm, count, H, pen_words_per_slot_,
          has_judge ? d_draft_check_toks_ : nullptr,
          has_judge ? d_out_draft_logits : nullptr,
          d_argmax_vals_, d_argmax_idx_);
    }

    argmaxStage2Kernel<<<M_lm, 256, 0, stream_>>>(
        d_argmax_vals_, d_argmax_idx_, d_sl, argmax_chunks, M_lm,
        d_out_toks, has_judge ? d_out_best_logits : nullptr);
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
      float* out_draft_logits) {
    int max_wpos = 0;
    for (int i = 0; i < M; ++i) max_wpos = std::max(max_wpos, kv_write_pos[i]);
    const int num_splits = (M == 1 && max_wpos >= 256) ? 8 : ((M <= 8 && max_wpos >= 128) ? 4 : 1);

    CUDA_CHECK(cudaMemcpyAsync(d_in_ids_, token_ids, M * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_pos_ids_, pos_ids, M * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_slot_ids_, slot_ids, M * sizeof(int), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_kv_wpos_, kv_write_pos, M * sizeof(int), cudaMemcpyHostToDevice, stream_));

    if (M_lm <= 0 || !out_next_tokens) {
      encodeTransformerPass(M, num_splits, moe_thresh, moe_min_k);
      CUDA_CHECK(cudaStreamSynchronize(stream_));
      return;
    }

    // Check if all LM rows share a single shortlist (common case -> eligible for CUDA Graph!).
    const std::int32_t* common_sl = lm_d_sls[0];
    int common_cnt = lm_sl_cnts[0];
    bool same_sl = true;
    for (int i = 1; i < M_lm; ++i) {
      if (lm_d_sls[i] != common_sl || lm_sl_cnts[i] != common_cnt) { same_sl = false; break; }
    }

    const bool has_judge = (draft_check_toks != nullptr);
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

      // CUDA Graph capture for M==1 && M_lm==1 when fixed parameters match (no extra_pen / no judge / slot==0).
      const bool can_graph = (M == 1 && slot == 0 && ex_cnt == 0 && !has_judge && moe_thresh >= 1.0f);
      if (can_graph) {
        CudaGraphKey gk{M, M_lm, common_cnt, num_splits, reinterpret_cast<std::uintptr_t>(common_sl), rep_penalty != 1.0f, false};
        auto git = graph_cache_.find(gk);
        if (git == graph_cache_.end()) {
          cudaGraph_t graph = nullptr;
          CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
          encodeTransformerPass(1, num_splits, moe_thresh, moe_min_k);
          encodeLmHeadPass(1, 1, common_sl, common_cnt, rep_penalty, false, false, false,
                           d_next_tokens_, d_next_logits_, d_draft_logits_);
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
        encodeTransformerPass(M, num_splits, moe_thresh, moe_min_k);
        const int H = cfg_.hiddenSize;
        const float* lm_x = d_normed_;
        if (M != 1 && lm_indices) {
          CUDA_CHECK(cudaMemcpyAsync(d_lm_indices_, lm_indices, sizeof(int), cudaMemcpyHostToDevice, stream_));
          gatherRowsKernel<<<(H + 255) / 256, 256, 0, stream_>>>(d_normed_, d_lm_indices_, 1, H, d_lm_hidden_);
          lm_x = d_lm_hidden_;
        }
        const int argmax_chunks = (common_cnt + 15) / 16;
        quantizeQ8EvenOddKernel<<<dim3(H >> 6, 1), 32, 0, stream_>>>(lm_x, 1, H, d_xq_words_, d_x_scales_, d_x_sums_);
        shortlistLmHeadQ4Dp4aGemvArgmaxKernel<<<argmax_chunks, 256, 0, stream_>>>(
            d_xq_words_, d_x_scales_, d_x_sums_, d_lm_q4_, d_lm_s_, common_sl,
            d_pen_bits_ + static_cast<std::size_t>(slot) * pen_words_per_slot_,
            (ex_cnt > 0) ? d_extra_pen_ids_ : nullptr, ex_cnt, rep_penalty, common_cnt, H,
            has_judge ? draft_check_toks[0] : -1, has_judge ? d_draft_logits_ : nullptr,
            d_argmax_vals_, d_argmax_idx_);
        argmaxStage2Kernel<<<1, 256, 0, stream_>>>(
            d_argmax_vals_, d_argmax_idx_, common_sl, argmax_chunks, 1,
            d_next_tokens_, has_judge ? d_next_logits_ : nullptr);
      }
    } else if (same_sl) {
      const bool need_gather = (M_lm != M) || [&]() {
        for (int i = 0; i < M_lm; ++i) if (lm_indices[i] != i) return true;
        return false;
      }();
      if (need_gather) {
        CUDA_CHECK(cudaMemcpyAsync(d_lm_indices_, lm_indices, M_lm * sizeof(int), cudaMemcpyHostToDevice, stream_));
      }
      CUDA_CHECK(cudaMemcpyAsync(d_lm_slots_, lm_slots, M_lm * sizeof(int), cudaMemcpyHostToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(d_extra_pen_offs_, extra_pen_offs, M_lm * sizeof(int), cudaMemcpyHostToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(d_extra_pen_cnts_, extra_pen_cnts, M_lm * sizeof(int), cudaMemcpyHostToDevice, stream_));
      int total_ex = 0;
      for (int i = 0; i < M_lm; ++i) total_ex = std::max(total_ex, extra_pen_offs[i] + extra_pen_cnts[i]);
      if (total_ex > 0 && extra_pen_ids) {
        if (static_cast<std::size_t>(total_ex) > extra_pen_cap_) {
          invalidateGraphs();
          cudaFree(d_extra_pen_ids_);
          extra_pen_cap_ = static_cast<std::size_t>(total_ex);
          CUDA_CHECK(cudaMalloc(&d_extra_pen_ids_, extra_pen_cap_ * sizeof(std::int32_t)));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_extra_pen_ids_, extra_pen_ids, total_ex * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_));
      }
      encodeTransformerPass(M, num_splits, moe_thresh, moe_min_k);
      encodeLmHeadPass(M, M_lm, common_sl, common_cnt, rep_penalty, need_gather, total_ex > 0, has_judge,
                       d_next_tokens_, d_next_logits_, d_draft_logits_);
    } else {
      // Mixed-shortlist batch: group LM rows by unique shortlist pointer!
      encodeTransformerPass(M, num_splits, moe_thresh, moe_min_k);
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

      for (const auto& g : groups) {
        const int gm = static_cast<int>(g.orig_rows.size());
        std::vector<int> g_idx(gm), g_slots(gm), g_ex_offs(gm), g_ex_cnts(gm);
        std::vector<std::int32_t> g_checks(gm, -1);
        for (int j = 0; j < gm; ++j) {
          const int r = g.orig_rows[j];
          g_idx[j] = lm_indices[r];
          g_slots[j] = lm_slots[r];
          g_ex_offs[j] = extra_pen_offs[r];
          g_ex_cnts[j] = extra_pen_cnts[r];
          if (has_judge) g_checks[j] = draft_check_toks[r];
        }
        CUDA_CHECK(cudaMemcpyAsync(d_lm_indices_, g_idx.data(), gm * sizeof(int), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_lm_slots_, g_slots.data(), gm * sizeof(int), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_extra_pen_offs_, g_ex_offs.data(), gm * sizeof(int), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_extra_pen_cnts_, g_ex_cnts.data(), gm * sizeof(int), cudaMemcpyHostToDevice, stream_));
        if (has_judge) {
          CUDA_CHECK(cudaMemcpyAsync(d_draft_check_toks_, g_checks.data(), gm * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_));
          std::vector<float> neg_inf(gm, -INFINITY);
          CUDA_CHECK(cudaMemcpyAsync(d_draft_logits_, neg_inf.data(), gm * sizeof(float), cudaMemcpyHostToDevice, stream_));
        }
        encodeLmHeadPass(M, gm, g.d_sl, g.cnt, rep_penalty, true, total_ex > 0, has_judge,
                         d_next_tokens_, d_next_logits_, d_draft_logits_);
        std::vector<std::int32_t> gt(gm);
        std::vector<float> gl(gm), gd(gm);
        CUDA_CHECK(cudaMemcpyAsync(gt.data(), d_next_tokens_, gm * sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream_));
        if (has_judge) {
          CUDA_CHECK(cudaMemcpyAsync(gl.data(), d_next_logits_, gm * sizeof(float), cudaMemcpyDeviceToHost, stream_));
          CUDA_CHECK(cudaMemcpyAsync(gd.data(), d_draft_logits_, gm * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        for (int j = 0; j < gm; ++j) {
          const int r = g.orig_rows[j];
          out_next_tokens[r] = gt[j];
          if (has_judge && out_next_logits && out_draft_logits) {
            out_next_logits[r] = gl[j];
            out_draft_logits[r] = gd[j];
          }
        }
      }
      return;
    }

    CUDA_CHECK(cudaMemcpyAsync(out_next_tokens, d_next_tokens_, M_lm * sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream_));
    if (has_judge && out_next_logits && out_draft_logits) {
      CUDA_CHECK(cudaMemcpyAsync(out_next_logits, d_next_logits_, M_lm * sizeof(float), cudaMemcpyDeviceToHost, stream_));
      CUDA_CHECK(cudaMemcpyAsync(out_draft_logits, d_draft_logits_, M_lm * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
  }

  std::string device_name_;
  bool use_wmma_ = false;
  cudaStream_t stream_ = nullptr;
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

  std::uint8_t* d_dense_weights_ = nullptr;
  std::uint8_t* d_moe_all_ = nullptr;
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
  std::size_t kv_slot_cap_ = 0;
  __half* d_kv_slab_ = nullptr;
  __half* d_k_slab_ = nullptr;
  __half* d_v_slab_ = nullptr;
  const __half** d_pref_k_ptrs_ = nullptr;
  const __half** d_pref_v_ptrs_ = nullptr;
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
  std::int32_t* d_draft_check_toks_ = nullptr;
  float* d_draft_logits_ = nullptr;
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
  float* d_attn_ = nullptr;
  float* d_split_m_ = nullptr;
  float* d_split_l_ = nullptr;
  float* d_split_o_ = nullptr;
  float* d_branch_ = nullptr;
  float* d_gu_ = nullptr;
  float* d_act_ = nullptr;
  std::int32_t* d_xq_words_ = nullptr;
  float* d_x_scales_ = nullptr;
  std::int32_t* d_x_sums_ = nullptr;

  int* d_moe_top_exp_ = nullptr;
  float* d_moe_top_w_ = nullptr;
  int* d_moe_tile_exp_ = nullptr;
  int* d_moe_tile_m0_ = nullptr;
  int* d_moe_tile_cnt_ = nullptr;
  int* d_moe_num_tiles_ = nullptr;
  int* d_moe_sorted_tok_ = nullptr;
  float* d_moe_sorted_w_ = nullptr;
  __half* d_moe_act_h_ = nullptr;

  float* d_argmax_vals_ = nullptr;
  int* d_argmax_idx_ = nullptr;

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
