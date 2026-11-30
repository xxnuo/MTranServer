#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "gpu_protocol.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <list>
#include <memory>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <unordered_set>
#include <vector>

namespace {

using namespace mtran::hy_mt3::gpu;

static const char* kMetalSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct StepParams {
  int S;
  int H;
  int V;
  int N;
  int K;
  int num_q_heads;
  int num_kv_heads;
  int head_dim;
  int max_seq;
  int past_len;
  int count;
  int has_bias;
  int has_shortlist;
  float eps;
  float rep_penalty;
};

kernel void gather_emb_q4(
    device const uchar* emb_q4 [[buffer(0)]],
    device const float* emb_scales [[buffer(1)]],
    device const int* input_ids [[buffer(2)]],
    constant StepParams& p [[buffer(3)]],
    device float* out [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int d = int(gid.x);
  const int s = int(gid.y);
  if (s >= p.S || d >= p.H) return;
  const int tok = input_ids[s];
  if (tok < 0 || tok >= p.V) {
    out[s * p.H + d] = 0.0f;
    return;
  }
  const int nb = p.H >> 6;
  const int blk = d >> 6;
  const int in_blk = d & 63;
  const uchar b = emb_q4[ulong(tok) * ulong(p.H >> 1) + ulong(blk << 5) + ulong(in_blk >> 1)];
  const int nib = (in_blk & 1) ? int(b >> 4) : int(b & 0x0F);
  const float sc = emb_scales[ulong(tok) * ulong(nb) + ulong(blk)];
  out[s * p.H + d] = float(nib - 8) * sc;
}

kernel void rmsnorm(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    constant StepParams& p [[buffer(2)]],
    device float* out [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int s = int(tg_id);
  if (s >= p.S) return;
  device const float* xs = x + ulong(s) * ulong(p.H);
  device float* os = out + ulong(s) * ulong(p.H);

  float sq = 0.0f;
  for (int i = int(tid); i < p.H; i += int(tg_size)) {
    const float v = xs[i];
    sq += v * v;
  }
  sq = simd_sum(sq);
  threadgroup float warp_sums[8];
  if (tid < 8) warp_sums[tid] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0 && simd_id < 8) warp_sums[simd_id] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0) {
    float total = 0.0f;
    for (uint i = 0; i < 8; ++i) total += warp_sums[i];
    warp_sums[0] = rsqrt(total / float(p.H) + p.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = warp_sums[0];
  for (int i = int(tid); i < p.H; i += int(tg_size)) {
    os[i] = xs[i] * inv * w[i];
  }
}

kernel void skip_rmsnorm(
    device float* residual [[buffer(0)]],
    device const float* branch_out [[buffer(1)]],
    device const float* w [[buffer(2)]],
    constant StepParams& p [[buffer(3)]],
    device float* normed_out [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int s = int(tg_id);
  if (s >= p.S) return;
  device float* rs = residual + ulong(s) * ulong(p.H);
  device const float* bs = branch_out + ulong(s) * ulong(p.H);
  device float* ns = normed_out + ulong(s) * ulong(p.H);

  float sq = 0.0f;
  for (int i = int(tid); i < p.H; i += int(tg_size)) {
    const float sum = rs[i] + bs[i];
    rs[i] = sum;
    sq += sum * sum;
  }
  sq = simd_sum(sq);
  threadgroup float warp_sums[8];
  if (tid < 8) warp_sums[tid] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0 && simd_id < 8) warp_sums[simd_id] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0) {
    float total = 0.0f;
    for (uint i = 0; i < 8; ++i) total += warp_sums[i];
    warp_sums[0] = rsqrt(total / float(p.H) + p.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = warp_sums[0];
  for (int i = int(tid); i < p.H; i += int(tg_size)) {
    ns[i] = rs[i] * inv * w[i];
  }
}

kernel void q4_matmul_tile4(
    device const float* x [[buffer(0)]],
    device const uint* w_q4 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    constant StepParams& p [[buffer(4)]],
    device float* out [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int row = int(tg_id.x) * 4 + int(simd_id);
  const int s0 = int(tg_id.y) * 4;
  if (row >= p.N || s0 >= p.S) return;
  const int s_count = min(4, p.S - s0);

  const int nb = p.K >> 6;
  const int total_words = nb << 3;
  device const uint* row_q = w_q4 + ulong(row) * ulong(total_words);
  device const float* row_s = w_scales + ulong(row) * ulong(nb);

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (int w = int(lane); w < total_words; w += 32) {
    const uint packed = row_q[w];
    const int blk = w >> 3;
    const int col = (blk << 6) + ((w & 7) << 3);
    const float sc = row_s[blk];
    float qf[8];
    for (int j = 0; j < 8; ++j) {
      qf[j] = float(int((packed >> (4 * j)) & 0x0Fu) - 8) * sc;
    }
    if (s_count >= 1) {
      device const float* xk = x + ulong(s0) * ulong(p.K) + ulong(col);
      float ps = 0.0f;
      for (int j = 0; j < 8; ++j) ps += qf[j] * xk[j];
      acc0 += ps;
    }
    if (s_count >= 2) {
      device const float* xk = x + ulong(s0 + 1) * ulong(p.K) + ulong(col);
      float ps = 0.0f;
      for (int j = 0; j < 8; ++j) ps += qf[j] * xk[j];
      acc1 += ps;
    }
    if (s_count >= 3) {
      device const float* xk = x + ulong(s0 + 2) * ulong(p.K) + ulong(col);
      float ps = 0.0f;
      for (int j = 0; j < 8; ++j) ps += qf[j] * xk[j];
      acc2 += ps;
    }
    if (s_count >= 4) {
      device const float* xk = x + ulong(s0 + 3) * ulong(p.K) + ulong(col);
      float ps = 0.0f;
      for (int j = 0; j < 8; ++j) ps += qf[j] * xk[j];
      acc3 += ps;
    }
  }
  const float bval = p.has_bias ? bias[row] : 0.0f;
  acc0 = simd_sum(acc0);
  if (s_count >= 2) acc1 = simd_sum(acc1);
  if (s_count >= 3) acc2 = simd_sum(acc2);
  if (s_count >= 4) acc3 = simd_sum(acc3);
  if (lane == 0) {
    out[ulong(s0) * ulong(p.N) + ulong(row)] = acc0 + bval;
    if (s_count >= 2) out[ulong(s0 + 1) * ulong(p.N) + ulong(row)] = acc1 + bval;
    if (s_count >= 3) out[ulong(s0 + 2) * ulong(p.N) + ulong(row)] = acc2 + bval;
    if (s_count >= 4) out[ulong(s0 + 3) * ulong(p.N) + ulong(row)] = acc3 + bval;
  }
}

kernel void hunyuan_rope_qk_norm(
    device const float* qkv [[buffer(0)]],
    device const int* pos_ids [[buffer(1)]],
    device const float* cos_cache [[buffer(2)]],
    device const float* sin_cache [[buffer(3)]],
    device const float* q_w [[buffer(4)]],
    device const float* k_w [[buffer(5)]],
    constant StepParams& p [[buffer(6)]],
    device float* q_out [[buffer(7)]],
    device float* k_out [[buffer(8)]],
    device float* v_out [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int head = int(tg_id.x);
  const int s = int(tg_id.y);
  if (s >= p.S) return;

  const int q_dim = p.num_q_heads * p.head_dim;
  const int kv_dim = p.num_kv_heads * p.head_dim;
  const int qkv_stride = q_dim + 2 * kv_dim;
  const int half_dim = p.head_dim >> 1;
  device const float* qkv_s = qkv + ulong(s) * ulong(qkv_stride);

  if (head >= p.num_q_heads + p.num_kv_heads) {
    const int vh = head - (p.num_q_heads + p.num_kv_heads);
    if (vh < p.num_kv_heads && int(tid) < half_dim) {
      device const float* vin = qkv_s + q_dim + kv_dim + vh * p.head_dim;
      device float* vout = v_out + ulong(s) * ulong(kv_dim) + ulong(vh * p.head_dim);
      vout[tid] = vin[tid];
      vout[tid + half_dim] = vin[tid + half_dim];
    }
    return;
  }

  const int pos = pos_ids[s];
  device const float* cos_r = cos_cache + ulong(pos) * ulong(half_dim);
  device const float* sin_r = sin_cache + ulong(pos) * ulong(half_dim);

  const bool is_q = (head < p.num_q_heads);
  device const float* x = is_q ? (qkv_s + head * p.head_dim) : (qkv_s + q_dim + (head - p.num_q_heads) * p.head_dim);
  device const float* w = is_q ? q_w : k_w;
  device float* dst = is_q
      ? (q_out + ulong(s) * ulong(q_dim) + ulong(head * p.head_dim))
      : (k_out + ulong(s) * ulong(kv_dim) + ulong((head - p.num_q_heads) * p.head_dim));

  float r0 = 0.0f, r1 = 0.0f, sq = 0.0f;
  if (int(tid) < half_dim) {
    const float x0 = x[tid];
    const float x1 = x[tid + half_dim];
    const float c = cos_r[tid];
    const float sn = sin_r[tid];
    r0 = x0 * c - x1 * sn;
    r1 = x1 * c + x0 * sn;
    sq = r0 * r0 + r1 * r1;
  }
  sq = simd_sum(sq);
  threadgroup float warp_sq[4];
  if (tid < 4) warp_sq[tid] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0 && simd_id < 4) warp_sq[simd_id] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    warp_sq[0] = rsqrt((warp_sq[0] + warp_sq[1] + warp_sq[2] + warp_sq[3]) / float(p.head_dim) + p.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = warp_sq[0];
  if (int(tid) < half_dim) {
    dst[tid] = r0 * inv * w[tid];
    dst[tid + half_dim] = r1 * inv * w[tid + half_dim];
  }
}

kernel void write_kv_cache(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    constant StepParams& p [[buffer(2)]],
    device float* k_cache [[buffer(3)]],
    device float* v_cache [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  const int idx = int(gid);
  const int kv_dim = p.num_kv_heads * p.head_dim;
  const int total = p.S * kv_dim;
  if (idx >= total) return;
  const int s = idx / kv_dim;
  const int rem = idx % kv_dim;
  const int h = rem / p.head_dim;
  const int d = rem % p.head_dim;
  const ulong dst_off = (ulong(h) * ulong(p.max_seq) + ulong(p.past_len + s)) * ulong(p.head_dim) + ulong(d);
  k_cache[dst_off] = k_in[idx];
  v_cache[dst_off] = v_in[idx];
}

kernel void gqa_attention(
    device const float* q_in [[buffer(0)]],
    device const float* k_cache [[buffer(1)]],
    device const float* v_cache [[buffer(2)]],
    constant StepParams& p [[buffer(3)]],
    device float* attn_out [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int qh = int(tg_id.x);
  const int s = int(tg_id.y);
  const int d = int(tid);
  if (s >= p.S || qh >= p.num_q_heads || d >= p.head_dim) return;

  const int group_size = p.num_q_heads / p.num_kv_heads;
  const int kvh = qh / group_size;
  const int q_dim = p.num_q_heads * p.head_dim;
  const float scale = rsqrt(float(p.head_dim));
  const float q_val = q_in[ulong(s) * ulong(q_dim) + ulong(qh * p.head_dim + d)];

  device const float* kh_base = k_cache + ulong(kvh) * ulong(p.max_seq) * ulong(p.head_dim);
  device const float* vh_base = v_cache + ulong(kvh) * ulong(p.max_seq) * ulong(p.head_dim);

  const int valid_len = p.past_len + s + 1;
  float m = -1e30f;
  float l = 0.0f;
  float o_acc = 0.0f;

  threadgroup float warp_dots[8];
  threadgroup float shared_alpha;
  threadgroup float shared_beta;

  for (int t = 0; t < valid_len; ++t) {
    if (d < 8) warp_dots[d] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float dot = q_val * kh_base[ulong(t) * ulong(p.head_dim) + ulong(d)];
    dot = simd_sum(dot);
    if (lane == 0 && simd_id < 8) warp_dots[simd_id] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (d == 0) {
      float sum_dot = 0.0f;
      const int nwarps = (p.head_dim + 31) >> 5;
      for (int w = 0; w < nwarps; ++w) sum_dot += warp_dots[w];
      const float score = sum_dot * scale;
      const float m_new = fmax(m, score);
      const float alpha = exp(m - m_new);
      const float beta = exp(score - m_new);
      l = l * alpha + beta;
      m = m_new;
      shared_alpha = alpha;
      shared_beta = beta;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float v_val = vh_base[ulong(t) * ulong(p.head_dim) + ulong(d)];
    o_acc = o_acc * shared_alpha + shared_beta * v_val;
  }

  if (d == 0) shared_alpha = (l > 0.0f) ? (1.0f / l) : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  attn_out[ulong(s) * ulong(q_dim) + ulong(qh * p.head_dim + d)] = o_acc * shared_alpha;
}

kernel void swiglu_kernel(
    device const float* gate_up [[buffer(0)]],
    constant StepParams& p [[buffer(1)]],
    device float* out [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  const int idx = int(gid);
  const int inter = p.N;
  const int total = p.S * inter;
  if (idx >= total) return;
  const int s = idx / inter;
  const int c = idx % inter;
  const float g = gate_up[ulong(s) * ulong(2 * inter) + ulong(c)];
  const float u = gate_up[ulong(s) * ulong(2 * inter) + ulong(inter + c)];
  out[idx] = (g / (1.0f + exp(-g))) * u;
}

kernel void mark_pen_flags(
    device const int* ids [[buffer(0)]],
    constant StepParams& p [[buffer(1)]],
    device uchar* pen_flags [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  const int i = int(gid);
  if (i >= p.count) return;
  const int tok = ids[i];
  if (tok >= 0 && tok < p.V) pen_flags[tok] = 1;
}

kernel void shortlist_lm_head_q4(
    device const float* hidden [[buffer(0)]],
    device const uint* lm_q4 [[buffer(1)]],
    device const float* lm_scales [[buffer(2)]],
    device const int* shortlist_ids [[buffer(3)]],
    device const uchar* pen_flags [[buffer(4)]],
    device const int* step_inputs [[buffer(5)]],
    constant StepParams& p [[buffer(6)]],
    device float* logits [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int k = int(tg_id.x) * 4 + int(simd_id);
  const int s0 = int(tg_id.y) * 4;
  if (k >= p.count || s0 >= p.S) return;
  const int s_count = min(4, p.S - s0);
  const int v = p.has_shortlist ? shortlist_ids[k] : k;

  const int nb = p.H >> 6;
  const int total_words = nb << 3;
  device const uint* row_q = lm_q4 + ulong(v) * ulong(total_words);
  device const float* row_s = lm_scales + ulong(v) * ulong(nb);

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int w = int(lane); w < total_words; w += 32) {
    const uint packed = row_q[w];
    const int blk = w >> 3;
    const int col = (blk << 6) + ((w & 7) << 3);
    const float sc = row_s[blk];
    float qf[8];
    for (int j = 0; j < 8; ++j) {
      qf[j] = float(int((packed >> (4 * j)) & 0x0Fu) - 8) * sc;
    }
    for (int t = 0; t < s_count; ++t) {
      device const float* xk = hidden + ulong(s0 + t) * ulong(p.H) + ulong(col);
      float ps = 0.0f;
      for (int j = 0; j < 8; ++j) ps += qf[j] * xk[j];
      acc[t] += ps;
    }
  }
  for (int t = 0; t < s_count; ++t) {
    float val = simd_sum(acc[t]);
    if (lane == 0) {
      if (p.rep_penalty != 1.0f) {
        bool pen = (pen_flags[v] != 0);
        if (!pen) {
          const int s_cur = s0 + t;
          for (int j = 0; j <= s_cur; ++j) {
            if (step_inputs[j] == v) { pen = true; break; }
          }
        }
        if (pen) val = (val > 0.0f) ? (val / p.rep_penalty) : (val * p.rep_penalty);
      }
      logits[ulong(s0 + t) * ulong(p.count) + ulong(k)] = val;
    }
  }
}

kernel void argmax_kernel(
    device const float* logits [[buffer(0)]],
    device const int* shortlist_ids [[buffer(1)]],
    constant StepParams& p [[buffer(2)]],
    device int* out_tokens [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int s = int(tg_id);
  if (s >= p.S) return;
  device const float* ls = logits + ulong(s) * ulong(p.count);

  float best_v = -INFINITY;
  int best_k = INT_MAX;
  for (int k = int(tid); k < p.count; k += int(tg_size)) {
    const float val = ls[k];
    if (val > best_v || (val == best_v && k < best_k)) {
      best_v = val;
      best_k = k;
    }
  }
  threadgroup float s_vals[256];
  threadgroup int s_keys[256];
  s_vals[tid] = best_v;
  s_keys[tid] = best_k;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint stride = tg_size >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) {
      const float ov = s_vals[tid + stride];
      const int ok = s_keys[tid + stride];
      if (ov > s_vals[tid] || (ov == s_vals[tid] && ok < s_keys[tid])) {
        s_vals[tid] = ov;
        s_keys[tid] = ok;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) {
    const int fk = s_keys[0];
    out_tokens[s] = p.has_shortlist ? shortlist_ids[fk] : fk;
  }
}
)MSL";

struct StepParamsHost {
  int S;
  int H;
  int V;
  int N;
  int K;
  int num_q_heads;
  int num_kv_heads;
  int head_dim;
  int max_seq;
  int past_len;
  int count;
  int has_bias;
  int has_shortlist;
  float eps;
  float rep_penalty;
};

struct MetalLayerSlices {
  std::uint64_t ln1 = 0, ln2 = 0, qn = 0, kn = 0;
  std::uint64_t qkv_q4 = 0, qkv_s = 0, qkv_bias = 0;
  bool has_qkv_bias = false;
  std::uint64_t o_q4 = 0, o_s = 0;
  std::uint64_t gu_q4 = 0, gu_s = 0;
  std::uint64_t d_q4 = 0, d_s = 0;
};

struct MetalPrefixEntry {
  std::uint64_t hash = 0;
  std::vector<std::int32_t> prefixIds;
  std::vector<id<MTLBuffer>> keys;
  std::vector<id<MTLBuffer>> values;
};

class MetalLlmEngine {
 public:
  explicit MetalLlmEngine(const std::string& modelDir) {
    device_ = MTLCreateSystemDefaultDevice();
    if (!device_) throw std::runtime_error("No Metal GPU device available");
    device_name_ = [[device_ name] UTF8String];
    queue_ = [device_ newCommandQueue];
    if (!queue_) throw std::runtime_error("Cannot create Metal command queue");

    NSError* err = nil;
    NSString* src = [NSString stringWithUTF8String:kMetalSource];
    MTLCompileOptions* opts = [MTLCompileOptions new];
    library_ = [device_ newLibraryWithSource:src options:opts error:&err];
    if (!library_) {
      throw std::runtime_error(std::string("Metal shader compile failed: ") +
                               (err ? [[err localizedDescription] UTF8String] : "unknown"));
    }

    auto makePso = [&](const char* name) -> id<MTLComputePipelineState> {
      id<MTLFunction> fn = [library_ newFunctionWithName:[NSString stringWithUTF8String:name]];
      if (!fn) throw std::runtime_error(std::string("Missing Metal kernel: ") + name);
      NSError* perr = nil;
      id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithFunction:fn error:&perr];
      if (!pso) {
        throw std::runtime_error(std::string("Pipeline error for ") + name + ": " +
                                 (perr ? [[perr localizedDescription] UTF8String] : "unknown"));
      }
      return pso;
    };

    pso_gather_ = makePso("gather_emb_q4");
    pso_rmsnorm_ = makePso("rmsnorm");
    pso_skip_rmsnorm_ = makePso("skip_rmsnorm");
    pso_q4_matmul_ = makePso("q4_matmul_tile4");
    pso_rope_ = makePso("hunyuan_rope_qk_norm");
    pso_write_kv_ = makePso("write_kv_cache");
    pso_gqa_ = makePso("gqa_attention");
    pso_swiglu_ = makePso("swiglu_kernel");
    pso_mark_pen_ = makePso("mark_pen_flags");
    pso_lm_head_ = makePso("shortlist_lm_head_q4");
    pso_argmax_ = makePso("argmax_kernel");

    manifest_ = loadManifest(modelDir);
    cfg_ = manifest_.config;
    if (cfg_.arch != "hunyuan-dense") {
      throw std::runtime_error("metal_llm currently supports dense models (arch=" + cfg_.arch + ")");
    }
    mapped_.open(modelDir + "/model.onnx.data");

    const long page_sz = sysconf(_SC_PAGESIZE);
    const std::size_t align_len = page_sz > 0
        ? ((mapped_.size() + static_cast<std::size_t>(page_sz) - 1) & ~(static_cast<std::size_t>(page_sz) - 1))
        : mapped_.size();
    weights_buf_ = [device_ newBufferWithBytesNoCopy:const_cast<std::uint8_t*>(mapped_.data())
                                              length:align_len
                                             options:MTLResourceStorageModeShared
                                         deallocator:nil];
    if (!weights_buf_) {
      weights_buf_ = [device_ newBufferWithBytes:mapped_.data()
                                          length:mapped_.size()
                                         options:MTLResourceStorageModeShared];
      if (!weights_buf_) throw std::runtime_error("Cannot create Metal weights buffer");
    }

    auto getOffset = [&](const std::string& name) -> std::uint64_t {
      auto it = manifest_.tensors.find(name);
      if (it == manifest_.tensors.end()) throw std::runtime_error("Missing tensor in manifest: " + name);
      (void)mapped_.slicePtr(it->second, name);
      return it->second.offset;
    };

    off_emb_q4_ = getOffset("emb_q4");
    off_emb_s_ = getOffset("emb_scales");
    off_cos_ = getOffset("cos_cache");
    off_sin_ = getOffset("sin_cache");
    off_final_ln_ = getOffset("final_ln");
    off_lm_q4_ = getOffset("lm_head_q4");
    off_lm_s_ = getOffset("lm_head_scales");

    layers_.resize(cfg_.numHiddenLayers);
    for (int i = 0; i < cfg_.numHiddenLayers; ++i) {
      const std::string p = "l" + std::to_string(i) + "_";
      layers_[i].ln1 = getOffset(p + "ln1");
      layers_[i].ln2 = getOffset(p + "ln2");
      layers_[i].qn = getOffset(p + "qn");
      layers_[i].kn = getOffset(p + "kn");
      layers_[i].qkv_q4 = getOffset(p + "qkv_q4");
      layers_[i].qkv_s = getOffset(p + "qkv_scales");
      auto bit = manifest_.tensors.find(p + "qkv_bias");
      if (bit != manifest_.tensors.end()) {
        layers_[i].has_qkv_bias = true;
        layers_[i].qkv_bias = bit->second.offset;
      }
      layers_[i].o_q4 = getOffset(p + "o_q4");
      layers_[i].o_s = getOffset(p + "o_scales");
      layers_[i].gu_q4 = getOffset(p + "gu_q4");
      layers_[i].gu_s = getOffset(p + "gu_scales");
      layers_[i].d_q4 = getOffset(p + "d_q4");
      layers_[i].d_s = getOffset(p + "d_scales");
    }

    max_seq_ = std::min(std::max(cfg_.maxPositionEmbeddings, 2048), 8192);
    const std::size_t kv_bytes = static_cast<std::size_t>(cfg_.numKeyValueHeads) * max_seq_ * cfg_.headDim * sizeof(float);
    k_caches_.resize(cfg_.numHiddenLayers);
    v_caches_.resize(cfg_.numHiddenLayers);
    for (int i = 0; i < cfg_.numHiddenLayers; ++i) {
      k_caches_[i] = [device_ newBufferWithLength:kv_bytes options:MTLResourceStorageModeShared];
      v_caches_[i] = [device_ newBufferWithLength:kv_bytes options:MTLResourceStorageModeShared];
    }

    pen_flags_buf_ = [device_ newBufferWithLength:static_cast<std::size_t>(cfg_.vocabSize) options:MTLResourceStorageModeShared];
    dummy_buf_ = [device_ newBufferWithLength:16 options:MTLResourceStorageModeShared];
    ensureScratch(16);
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
      throw std::runtime_error("Prompt + generation exceeds allocated Metal max_seq");
    }

    std::memset([pen_flags_buf_ contents], 0, cfg_.vocabSize);

    int count = cfg_.vocabSize;
    bool has_shortlist = false;
    if (!req.shortlistIds.empty()) {
      ensureShortlistCap(req.shortlistIds.size());
      std::memcpy([shortlist_buf_ contents], req.shortlistIds.data(), req.shortlistIds.size() * sizeof(std::int32_t));
      has_shortlist = true;
      count = static_cast<int>(req.shortlistIds.size());
    }
    ensureScratch(std::max<std::size_t>(std::max(eff_prefix.size(), eff_suffix.size()), 16), count);

    std::unordered_set<std::int32_t> stop_set(req.stopIds.begin(), req.stopIds.end());
    auto is_stop = [&](std::int32_t tok) { return tok == req.eosTokenId || stop_set.count(tok) != 0; };

    const auto t0 = std::chrono::steady_clock::now();
    int past_len = 0;
    std::vector<std::int32_t> pos_buf;
    std::vector<std::int32_t> next_buf;
    auto* pen_host = static_cast<std::uint8_t*>([pen_flags_buf_ contents]);

    if (!eff_prefix.empty()) {
      const std::uint64_t h = hashPrefix32(eff_prefix);
      MetalPrefixEntry* hit = nullptr;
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
          const float* sk = static_cast<const float*>([hit->keys[l] contents]);
          const float* sv = static_cast<const float*>([hit->values[l] contents]);
          float* dk = static_cast<float*>([k_caches_[l] contents]);
          float* dv = static_cast<float*>([v_caches_[l] contents]);
          for (int kvh = 0; kvh < cfg_.numKeyValueHeads; ++kvh) {
            std::memcpy(dk + kvh * max_seq_ * cfg_.headDim, sk + kvh * plen * cfg_.headDim, plen * cfg_.headDim * sizeof(float));
            std::memcpy(dv + kvh * max_seq_ * cfg_.headDim, sv + kvh * plen * cfg_.headDim, plen * cfg_.headDim * sizeof(float));
          }
        }
        past_len = plen;
      } else {
        const int plen = static_cast<int>(eff_prefix.size());
        pos_buf.resize(plen);
        for (int i = 0; i < plen; ++i) pos_buf[i] = i;
        next_buf.resize(plen);
        forwardStep(eff_prefix.data(), pos_buf.data(), plen, 0, has_shortlist, count, req.repetitionPenalty, next_buf.data());
        forward_calls++;
        past_len = plen;

        MetalPrefixEntry entry;
        entry.hash = h;
        entry.prefixIds = eff_prefix;
        entry.keys.resize(cfg_.numHiddenLayers);
        entry.values.resize(cfg_.numHiddenLayers);
        const std::size_t slice_bytes = static_cast<std::size_t>(cfg_.numKeyValueHeads) * plen * cfg_.headDim * sizeof(float);
        for (int l = 0; l < cfg_.numHiddenLayers; ++l) {
          entry.keys[l] = [device_ newBufferWithLength:slice_bytes options:MTLResourceStorageModeShared];
          entry.values[l] = [device_ newBufferWithLength:slice_bytes options:MTLResourceStorageModeShared];
          const float* sk = static_cast<const float*>([k_caches_[l] contents]);
          const float* sv = static_cast<const float*>([v_caches_[l] contents]);
          float* dk = static_cast<float*>([entry.keys[l] contents]);
          float* dv = static_cast<float*>([entry.values[l] contents]);
          for (int kvh = 0; kvh < cfg_.numKeyValueHeads; ++kvh) {
            std::memcpy(dk + kvh * plen * cfg_.headDim, sk + kvh * max_seq_ * cfg_.headDim, plen * cfg_.headDim * sizeof(float));
            std::memcpy(dv + kvh * plen * cfg_.headDim, sv + kvh * max_seq_ * cfg_.headDim, plen * cfg_.headDim * sizeof(float));
          }
        }
        if (prefix_lru_.size() >= 16) prefix_lru_.pop_back();
        prefix_lru_.push_front(std::move(entry));
      }
      for (std::int32_t tok : eff_prefix) {
        if (tok >= 0 && tok < cfg_.vocabSize) pen_host[tok] = 1;
      }
    }

    const int slen = static_cast<int>(eff_suffix.size());
    pos_buf.resize(slen);
    for (int i = 0; i < slen; ++i) pos_buf[i] = past_len + i;
    next_buf.resize(slen);
    forwardStep(eff_suffix.data(), pos_buf.data(), slen, past_len, has_shortlist, count, req.repetitionPenalty, next_buf.data());
    forward_calls++;
    past_len += slen;
    for (std::int32_t tok : eff_suffix) {
      if (tok >= 0 && tok < cfg_.vocabSize) pen_host[tok] = 1;
    }

    const auto t_prefill = std::chrono::steady_clock::now();
    prefill_ms = std::chrono::duration<float, std::milli>(t_prefill - t0).count();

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
      forwardStep(step_inputs.data(), step_pos.data(), S, past_len, has_shortlist, count, req.repetitionPenalty, next_buf.data());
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
      for (int i = 0; i < 1 + accepted; ++i) {
        const std::int32_t tok = step_inputs[i];
        if (tok >= 0 && tok < cfg_.vocabSize) pen_host[tok] = 1;
      }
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
    shortlist_buf_ = [device_ newBufferWithLength:n * sizeof(std::int32_t) options:MTLResourceStorageModeShared];
    shortlist_cap_ = n;
  }

  void ensureScratch(std::size_t S, int count = 0) {
    if (S > scratch_s_) {
      const std::size_t new_s = std::max<std::size_t>(S, 16);
      const int H = cfg_.hiddenSize;
      const int q_dim = cfg_.numAttentionHeads * cfg_.headDim;
      const int kv_dim = cfg_.numKeyValueHeads * cfg_.headDim;
      const int inter = cfg_.intermediateSize;
      auto mk = [&](std::size_t bytes) {
        return [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
      };
      in_ids_buf_ = mk(new_s * sizeof(std::int32_t));
      pos_ids_buf_ = mk(new_s * sizeof(std::int32_t));
      next_tokens_buf_ = mk(new_s * sizeof(std::int32_t));
      hidden_buf_ = mk(new_s * H * sizeof(float));
      normed_buf_ = mk(new_s * H * sizeof(float));
      qkv_buf_ = mk(new_s * (q_dim + 2 * kv_dim) * sizeof(float));
      q_buf_ = mk(new_s * q_dim * sizeof(float));
      k_buf_ = mk(new_s * kv_dim * sizeof(float));
      v_buf_ = mk(new_s * kv_dim * sizeof(float));
      attn_buf_ = mk(new_s * q_dim * sizeof(float));
      branch_buf_ = mk(new_s * H * sizeof(float));
      gu_buf_ = mk(new_s * 2 * inter * sizeof(float));
      act_buf_ = mk(new_s * inter * sizeof(float));
      scratch_s_ = new_s;
      logits_cap_ = 0;
    }
    const std::size_t need_logits = scratch_s_ * static_cast<std::size_t>(std::max(count, cfg_.vocabSize));
    if (need_logits > logits_cap_) {
      logits_buf_ = [device_ newBufferWithLength:need_logits * sizeof(float) options:MTLResourceStorageModeShared];
      logits_cap_ = need_logits;
    }
  }

  void forwardStep(
      const std::int32_t* input_ids,
      const std::int32_t* pos_ids,
      int S,
      int past_len,
      bool has_shortlist,
      int count,
      float rep_penalty,
      std::int32_t* out_next_tokens) {
    const int H = cfg_.hiddenSize;
    const int q_dim = cfg_.numAttentionHeads * cfg_.headDim;
    const int kv_dim = cfg_.numKeyValueHeads * cfg_.headDim;
    const int qkv_dim = q_dim + 2 * kv_dim;
    const int inter = cfg_.intermediateSize;

    std::memcpy([in_ids_buf_ contents], input_ids, S * sizeof(std::int32_t));
    std::memcpy([pos_ids_buf_ contents], pos_ids, S * sizeof(std::int32_t));

    StepParamsHost sp{};
    sp.S = S;
    sp.H = H;
    sp.V = cfg_.vocabSize;
    sp.num_q_heads = cfg_.numAttentionHeads;
    sp.num_kv_heads = cfg_.numKeyValueHeads;
    sp.head_dim = cfg_.headDim;
    sp.max_seq = max_seq_;
    sp.past_len = past_len;
    sp.count = count;
    sp.has_shortlist = has_shortlist ? 1 : 0;
    sp.eps = cfg_.rmsNormEps;
    sp.rep_penalty = rep_penalty;

    @autoreleasepool {
      id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

      // 1. Gather embedding Q4.
      [enc setComputePipelineState:pso_gather_];
      [enc setBuffer:weights_buf_ offset:off_emb_q4_ atIndex:0];
      [enc setBuffer:weights_buf_ offset:off_emb_s_ atIndex:1];
      [enc setBuffer:in_ids_buf_ offset:0 atIndex:2];
      [enc setBytes:&sp length:sizeof(sp) atIndex:3];
      [enc setBuffer:hidden_buf_ offset:0 atIndex:4];
      [enc dispatchThreads:MTLSizeMake(H, S, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256, H), 1, 1)];

      // 2. Layer 0 input norm.
      [enc setComputePipelineState:pso_rmsnorm_];
      [enc setBuffer:hidden_buf_ offset:0 atIndex:0];
      [enc setBuffer:weights_buf_ offset:layers_[0].ln1 atIndex:1];
      [enc setBytes:&sp length:sizeof(sp) atIndex:2];
      [enc setBuffer:normed_buf_ offset:0 atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      id<MTLBuffer> sl_buf = has_shortlist ? shortlist_buf_ : dummy_buf_;

      for (int l = 0; l < cfg_.numHiddenLayers; ++l) {
        const auto& ly = layers_[l];

        // QKV Q4 matmul
        sp.N = qkv_dim;
        sp.K = H;
        sp.has_bias = ly.has_qkv_bias ? 1 : 0;
        [enc setComputePipelineState:pso_q4_matmul_];
        [enc setBuffer:normed_buf_ offset:0 atIndex:0];
        [enc setBuffer:weights_buf_ offset:ly.qkv_q4 atIndex:1];
        [enc setBuffer:weights_buf_ offset:ly.qkv_s atIndex:2];
        [enc setBuffer:(ly.has_qkv_bias ? weights_buf_ : dummy_buf_) offset:(ly.has_qkv_bias ? ly.qkv_bias : 0) atIndex:3];
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        [enc setBuffer:qkv_buf_ offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((qkv_dim + 3) / 4, (S + 3) / 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // RoPE + QK Norm
        const int total_heads = cfg_.numAttentionHeads + 2 * cfg_.numKeyValueHeads;
        const int rope_threads = std::max(32, cfg_.headDim / 2);
        [enc setComputePipelineState:pso_rope_];
        [enc setBuffer:qkv_buf_ offset:0 atIndex:0];
        [enc setBuffer:pos_ids_buf_ offset:0 atIndex:1];
        [enc setBuffer:weights_buf_ offset:off_cos_ atIndex:2];
        [enc setBuffer:weights_buf_ offset:off_sin_ atIndex:3];
        [enc setBuffer:weights_buf_ offset:ly.qn atIndex:4];
        [enc setBuffer:weights_buf_ offset:ly.kn atIndex:5];
        [enc setBytes:&sp length:sizeof(sp) atIndex:6];
        [enc setBuffer:q_buf_ offset:0 atIndex:7];
        [enc setBuffer:k_buf_ offset:0 atIndex:8];
        [enc setBuffer:v_buf_ offset:0 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(total_heads, S, 1) threadsPerThreadgroup:MTLSizeMake(rope_threads, 1, 1)];

        // Write KV cache
        [enc setComputePipelineState:pso_write_kv_];
        [enc setBuffer:k_buf_ offset:0 atIndex:0];
        [enc setBuffer:v_buf_ offset:0 atIndex:1];
        [enc setBytes:&sp length:sizeof(sp) atIndex:2];
        [enc setBuffer:k_caches_[l] offset:0 atIndex:3];
        [enc setBuffer:v_caches_[l] offset:0 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(S * kv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256, S * kv_dim), 1, 1)];

        // Causal GQA
        [enc setComputePipelineState:pso_gqa_];
        [enc setBuffer:q_buf_ offset:0 atIndex:0];
        [enc setBuffer:k_caches_[l] offset:0 atIndex:1];
        [enc setBuffer:v_caches_[l] offset:0 atIndex:2];
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        [enc setBuffer:attn_buf_ offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(cfg_.numAttentionHeads, S, 1) threadsPerThreadgroup:MTLSizeMake(cfg_.headDim, 1, 1)];

        // O proj
        sp.N = H;
        sp.K = q_dim;
        sp.has_bias = 0;
        [enc setComputePipelineState:pso_q4_matmul_];
        [enc setBuffer:attn_buf_ offset:0 atIndex:0];
        [enc setBuffer:weights_buf_ offset:ly.o_q4 atIndex:1];
        [enc setBuffer:weights_buf_ offset:ly.o_s atIndex:2];
        [enc setBuffer:dummy_buf_ offset:0 atIndex:3];
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        [enc setBuffer:branch_buf_ offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((H + 3) / 4, (S + 3) / 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // SkipRMSNorm -> ln2
        [enc setComputePipelineState:pso_skip_rmsnorm_];
        [enc setBuffer:hidden_buf_ offset:0 atIndex:0];
        [enc setBuffer:branch_buf_ offset:0 atIndex:1];
        [enc setBuffer:weights_buf_ offset:ly.ln2 atIndex:2];
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        [enc setBuffer:normed_buf_ offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // Gate+Up proj
        sp.N = 2 * inter;
        sp.K = H;
        [enc setComputePipelineState:pso_q4_matmul_];
        [enc setBuffer:normed_buf_ offset:0 atIndex:0];
        [enc setBuffer:weights_buf_ offset:ly.gu_q4 atIndex:1];
        [enc setBuffer:weights_buf_ offset:ly.gu_s atIndex:2];
        [enc setBuffer:dummy_buf_ offset:0 atIndex:3];
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        [enc setBuffer:gu_buf_ offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((2 * inter + 3) / 4, (S + 3) / 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // SwiGLU
        sp.N = inter;
        [enc setComputePipelineState:pso_swiglu_];
        [enc setBuffer:gu_buf_ offset:0 atIndex:0];
        [enc setBytes:&sp length:sizeof(sp) atIndex:1];
        [enc setBuffer:act_buf_ offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(S * inter, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256, S * inter), 1, 1)];

        // Down proj
        sp.N = H;
        sp.K = inter;
        [enc setComputePipelineState:pso_q4_matmul_];
        [enc setBuffer:act_buf_ offset:0 atIndex:0];
        [enc setBuffer:weights_buf_ offset:ly.d_q4 atIndex:1];
        [enc setBuffer:weights_buf_ offset:ly.d_s atIndex:2];
        [enc setBuffer:dummy_buf_ offset:0 atIndex:3];
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        [enc setBuffer:branch_buf_ offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((H + 3) / 4, (S + 3) / 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // SkipRMSNorm -> next layer ln1 or final_ln
        const std::uint64_t next_ln_off = (l + 1 < cfg_.numHiddenLayers) ? layers_[l + 1].ln1 : off_final_ln_;
        [enc setComputePipelineState:pso_skip_rmsnorm_];
        [enc setBuffer:hidden_buf_ offset:0 atIndex:0];
        [enc setBuffer:branch_buf_ offset:0 atIndex:1];
        [enc setBuffer:weights_buf_ offset:next_ln_off atIndex:2];
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        [enc setBuffer:normed_buf_ offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }

      // Shortlist LM head Q4 + Argmax
      [enc setComputePipelineState:pso_lm_head_];
      [enc setBuffer:normed_buf_ offset:0 atIndex:0];
      [enc setBuffer:weights_buf_ offset:off_lm_q4_ atIndex:1];
      [enc setBuffer:weights_buf_ offset:off_lm_s_ atIndex:2];
      [enc setBuffer:sl_buf offset:0 atIndex:3];
      [enc setBuffer:pen_flags_buf_ offset:0 atIndex:4];
      [enc setBuffer:in_ids_buf_ offset:0 atIndex:5];
      [enc setBytes:&sp length:sizeof(sp) atIndex:6];
      [enc setBuffer:logits_buf_ offset:0 atIndex:7];
      [enc dispatchThreadgroups:MTLSizeMake((count + 3) / 4, (S + 3) / 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      [enc setComputePipelineState:pso_argmax_];
      [enc setBuffer:logits_buf_ offset:0 atIndex:0];
      [enc setBuffer:sl_buf offset:0 atIndex:1];
      [enc setBytes:&sp length:sizeof(sp) atIndex:2];
      [enc setBuffer:next_tokens_buf_ offset:0 atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      if ([cmd status] != MTLCommandBufferStatusCompleted) {
        NSError* cerr = [cmd error];
        throw std::runtime_error(std::string("Metal execution failed: ") +
                                 (cerr ? [[cerr localizedDescription] UTF8String] : "unknown"));
      }
    }

    std::memcpy(out_next_tokens, [next_tokens_buf_ contents], S * sizeof(std::int32_t));
  }

  std::string device_name_;
  id<MTLDevice> device_ = nil;
  id<MTLCommandQueue> queue_ = nil;
  id<MTLLibrary> library_ = nil;
  id<MTLComputePipelineState> pso_gather_ = nil;
  id<MTLComputePipelineState> pso_rmsnorm_ = nil;
  id<MTLComputePipelineState> pso_skip_rmsnorm_ = nil;
  id<MTLComputePipelineState> pso_q4_matmul_ = nil;
  id<MTLComputePipelineState> pso_rope_ = nil;
  id<MTLComputePipelineState> pso_write_kv_ = nil;
  id<MTLComputePipelineState> pso_gqa_ = nil;
  id<MTLComputePipelineState> pso_swiglu_ = nil;
  id<MTLComputePipelineState> pso_mark_pen_ = nil;
  id<MTLComputePipelineState> pso_lm_head_ = nil;
  id<MTLComputePipelineState> pso_argmax_ = nil;

  Manifest manifest_;
  ArchConfig cfg_;
  MappedDataFile mapped_;
  id<MTLBuffer> weights_buf_ = nil;
  id<MTLBuffer> dummy_buf_ = nil;
  id<MTLBuffer> pen_flags_buf_ = nil;

  std::uint64_t off_emb_q4_ = 0, off_emb_s_ = 0;
  std::uint64_t off_cos_ = 0, off_sin_ = 0, off_final_ln_ = 0;
  std::uint64_t off_lm_q4_ = 0, off_lm_s_ = 0;
  std::vector<MetalLayerSlices> layers_;
  std::vector<id<MTLBuffer>> k_caches_;
  std::vector<id<MTLBuffer>> v_caches_;

  int max_seq_ = 2048;
  std::size_t scratch_s_ = 0;
  std::size_t logits_cap_ = 0;
  std::size_t shortlist_cap_ = 0;
  id<MTLBuffer> in_ids_buf_ = nil;
  id<MTLBuffer> pos_ids_buf_ = nil;
  id<MTLBuffer> shortlist_buf_ = nil;
  id<MTLBuffer> next_tokens_buf_ = nil;
  id<MTLBuffer> hidden_buf_ = nil;
  id<MTLBuffer> normed_buf_ = nil;
  id<MTLBuffer> qkv_buf_ = nil;
  id<MTLBuffer> q_buf_ = nil;
  id<MTLBuffer> k_buf_ = nil;
  id<MTLBuffer> v_buf_ = nil;
  id<MTLBuffer> attn_buf_ = nil;
  id<MTLBuffer> branch_buf_ = nil;
  id<MTLBuffer> gu_buf_ = nil;
  id<MTLBuffer> act_buf_ = nil;
  id<MTLBuffer> logits_buf_ = nil;

  std::list<MetalPrefixEntry> prefix_lru_;
};

}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    if (argc >= 2 && std::strcmp(argv[1], "--check") == 0) {
      id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
      if (!dev) {
        std::cerr << "No Metal device available\n";
        return 1;
      }
      id<MTLCommandQueue> q = [dev newCommandQueue];
      if (!q) {
        std::cerr << "Metal command queue creation failed\n";
        return 1;
      }
      std::cout << "GPU_RUNTIME_OK " << [[dev name] UTF8String] << "\n";
      return 0;
    }

    initBinaryStdio();
    if (argc < 2) {
      sendStartupStatus(1, "Usage: hy-mt3-metal-worker <model-dir> [memLimitMb]");
      return 1;
    }

    std::unique_ptr<MetalLlmEngine> engine;
    try {
      engine = std::make_unique<MetalLlmEngine>(argv[1]);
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
}
