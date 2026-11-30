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
  int argmax_chunks;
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

inline float dot_u4_shared_x_bf(uint4 packed, threadgroup const float* sx_swiz) {
  float bsum = 0.0f;
  const uint words[4] = {packed.x, packed.y, packed.z, packed.w};
  for (int w = 0; w < 4; ++w) {
    const uint p = words[w];
    threadgroup const float* s = sx_swiz + w * 8;
    bsum += float(int((p) & 0x0Fu) - 8) * s[0];
    bsum += float(int((p >> 4) & 0x0Fu) - 8) * s[1];
    bsum += float(int((p >> 8) & 0x0Fu) - 8) * s[2];
    bsum += float(int((p >> 12) & 0x0Fu) - 8) * s[3];
    bsum += float(int((p >> 16) & 0x0Fu) - 8) * s[4];
    bsum += float(int((p >> 20) & 0x0Fu) - 8) * s[5];
    bsum += float(int((p >> 24) & 0x0Fu) - 8) * s[6];
    bsum += float(int((p >> 28) & 0x0Fu) - 8) * s[7];
  }
  return bsum;
}

kernel void q4_gemv_shared_x(
    device const float* x [[buffer(0)]],
    device const uint* w_q4 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    constant StepParams& p [[buffer(4)]],
    device float* out [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int row = int(tg_id) * 8 + int(simd_id);
  threadgroup float sx[2112];

  const int nb = p.K >> 6;
  const int total_words = nb << 3;
  const bool valid_row = (row < p.N);
  device const uint* row_q = valid_row ? (w_q4 + ulong(row) * ulong(total_words)) : nullptr;
  device const float* row_s = valid_row ? (w_scales + ulong(row) * ulong(nb)) : nullptr;

  float acc = 0.0f;
  for (int k0 = 0; k0 < p.K; k0 += 2048) {
    const int chunk = min(2048, p.K - k0);
    const int chunk_f4 = chunk >> 2;
    device const float4* xf4 = reinterpret_cast<device const float4*>(x + k0);
    for (int i = int(tid); i < chunk_f4; i += int(tg_size)) {
      const float4 fv = xf4[i];
      const int kk = i << 2;
      const int sidx = kk + (kk >> 5);
      sx[sidx] = fv.x;
      sx[sidx + 1] = fv.y;
      sx[sidx + 2] = fv.z;
      sx[sidx + 3] = fv.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_row) {
      const int u4_base = k0 >> 5;
      const int blk_base = k0 >> 6;
      const int chunk_u4 = chunk >> 5;
      for (int idx = int(lane); idx < chunk_u4; idx += 32) {
        const int uoff = (u4_base + idx) << 2;
        const uint4 packed = uint4(row_q[uoff], row_q[uoff + 1], row_q[uoff + 2], row_q[uoff + 3]);
        const float sc = row_s[blk_base + (idx >> 1)];
        acc += dot_u4_shared_x_bf(packed, sx + (idx << 5) + idx) * sc;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (valid_row) {
    acc = simd_sum(acc);
    if (lane == 0) {
      out[row] = acc + (p.has_bias ? bias[row] : 0.0f);
    }
  }
}

kernel void q4_gemm_tiled_s8(
    device const float* x [[buffer(0)]],
    device const uint* w_q4 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    constant StepParams& p [[buffer(4)]],
    device float* out [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int row = int(tg_id.x) * 8 + int(simd_id);
  const int s0 = int(tg_id.y) * 8;
  const int tile_s = min(8, p.S - s0);
  if (tile_s <= 0) return;

  threadgroup float sx[8][264];

  const int nb = p.K >> 6;
  const int total_words = nb << 3;
  const bool valid_row = (row < p.N);
  device const uint* row_q = valid_row ? (w_q4 + ulong(row) * ulong(total_words)) : nullptr;
  device const float* row_s = valid_row ? (w_scales + ulong(row) * ulong(nb)) : nullptr;

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int k0 = 0; k0 < p.K; k0 += 256) {
    const int chunk = min(256, p.K - k0);
    const int chunk_f4 = chunk >> 2;
    const int total_f4 = tile_s * chunk_f4;
    for (int idx = int(tid); idx < total_f4; idx += 256) {
      const int ts = (chunk_f4 == 64) ? (idx >> 6) : (idx / chunk_f4);
      const int k4 = (chunk_f4 == 64) ? (idx & 63) : (idx % chunk_f4);
      const float4 fv = *reinterpret_cast<device const float4*>(x + ulong(s0 + ts) * ulong(p.K) + ulong(k0 + (k4 << 2)));
      const int kk = k4 << 2;
      const int sidx = kk + (kk >> 5);
      sx[ts][sidx] = fv.x;
      sx[ts][sidx + 1] = fv.y;
      sx[ts][sidx + 2] = fv.z;
      sx[ts][sidx + 3] = fv.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_row) {
      const int chunk_w = chunk >> 3;
      const int w_base = k0 >> 3;
      const int blk_base = k0 >> 6;
      for (int w = int(lane); w < chunk_w; w += 32) {
        const uint packed = row_q[w_base + w];
        const float sc = row_s[blk_base + (w >> 3)];
        const int kk = w << 3;
        const int sidx = kk + (kk >> 5);
        float qf[8];
        for (int j = 0; j < 8; ++j) {
          qf[j] = float(int((packed >> (4 * j)) & 0x0Fu) - 8) * sc;
        }
        for (int ts = 0; ts < tile_s; ++ts) {
          threadgroup const float* rsx = sx[ts] + sidx;
          float ps = 0.0f;
          for (int j = 0; j < 8; ++j) ps += qf[j] * rsx[j];
          acc[ts] += ps;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (valid_row) {
    const float bval = p.has_bias ? bias[row] : 0.0f;
    for (int ts = 0; ts < tile_s; ++ts) {
      const float v = simd_sum(acc[ts]);
      if (lane == 0) {
        out[ulong(s0 + ts) * ulong(p.N) + ulong(row)] = v + bval;
      }
    }
  }
}

kernel void q4_gemm_simd16x32(
    device const float* x [[buffer(0)]],
    device const uint* w_q4 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    constant StepParams& p [[buffer(4)]],
    device float* out [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
  const int n0 = int(tg_id.x) * 32;
  const int s0 = int(tg_id.y) * 16;
  const int tile_s = min(16, p.S - s0);
  if (tile_s <= 0 || n0 >= p.N) return;

  threadgroup float sx[16][68];
  threadgroup float sw[32][68];

  const int nb = p.K >> 6;
  const int total_words = nb << 3;
  const int rn = int(tid) >> 2;
  const int rq = int(tid) & 3;
  const int row = n0 + rn;
  const bool valid_row = (row < p.N);
  device const uint* row_q = valid_row ? (w_q4 + ulong(row) * ulong(total_words)) : nullptr;
  device const float* row_s = valid_row ? (w_scales + ulong(row) * ulong(nb)) : nullptr;

  simdgroup_float8x8 mc0(0.0f);
  simdgroup_float8x8 mc1(0.0f);

  for (int blk = 0; blk < nb; ++blk) {
    const int k0 = blk << 6;
    for (int i = int(tid); i < 256; i += 128) {
      const int ts = i >> 4;
      const int kk = (i & 15) << 2;
      float4 fv = float4(0.0f);
      if (ts < tile_s) {
        fv = *reinterpret_cast<device const float4*>(x + ulong(s0 + ts) * ulong(p.K) + ulong(k0 + kk));
      }
      sx[ts][kk] = fv.x;
      sx[ts][kk + 1] = fv.y;
      sx[ts][kk + 2] = fv.z;
      sx[ts][kk + 3] = fv.w;
    }

    const int col_base = rq << 4;
    if (valid_row) {
      const float sc = row_s[blk];
      const int woff = (blk << 3) + (rq << 1);
      const uint p0 = row_q[woff];
      const uint p1 = row_q[woff + 1];
      for (int j = 0; j < 8; ++j) {
        sw[rn][col_base + j] = float(int((p0 >> (4 * j)) & 0x0Fu) - 8) * sc;
        sw[rn][col_base + 8 + j] = float(int((p1 >> (4 * j)) & 0x0Fu) - 8) * sc;
      }
    } else {
      for (int j = 0; j < 16; ++j) sw[rn][col_base + j] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k_sub = 0; k_sub < 64; k_sub += 8) {
      simdgroup_float8x8 ma0, mb;
      simdgroup_load(ma0, &sx[0][k_sub], 68, ulong2(0, 0), false);
      simdgroup_load(mb, &sw[simd_id * 8][k_sub], 68, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(mc0, ma0, mb, mc0);
      if (tile_s > 8) {
        simdgroup_float8x8 ma1;
        simdgroup_load(ma1, &sx[8][k_sub], 68, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(mc1, ma1, mb, mc1);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(mc0, &sx[0][simd_id * 8], 68, ulong2(0, 0), false);
  if (tile_s > 8) {
    simdgroup_store(mc1, &sx[8][simd_id * 8], 68, ulong2(0, 0), false);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int out_elems = tile_s * 32;
  for (int idx = int(tid); idx < out_elems; idx += 128) {
    const int ts = idx >> 5;
    const int r = idx & 31;
    const int out_row = n0 + r;
    if (out_row < p.N) {
      const float bval = p.has_bias ? bias[out_row] : 0.0f;
      out[ulong(s0 + ts) * ulong(p.N) + ulong(out_row)] = sx[ts][r] + bval;
    }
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
  if (s >= p.S || qh >= p.num_q_heads) return;

  const int group_size = p.num_q_heads / p.num_kv_heads;
  const int kvh = qh / group_size;
  const int q_dim = p.num_q_heads * p.head_dim;
  const float scale = rsqrt(float(p.head_dim));
  device const float* q_base = q_in + ulong(s) * ulong(q_dim) + ulong(qh * p.head_dim);
  device const float* kh_base = k_cache + ulong(kvh) * ulong(p.max_seq) * ulong(p.head_dim);
  device const float* vh_base = v_cache + ulong(kvh) * ulong(p.max_seq) * ulong(p.head_dim);
  const int valid_len = p.past_len + s + 1;

  if (p.head_dim == 128) {
    const int d0 = int(lane);
    const int d1 = d0 + 32;
    const int d2 = d0 + 64;
    const int d3 = d0 + 96;
    const float q0 = q_base[d0];
    const float q1 = q_base[d1];
    const float q2 = q_base[d2];
    const float q3 = q_base[d3];

    float m = -1e30f;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = int(simd_id); t < valid_len; t += 4) {
      device const float* kt = kh_base + ulong(t) * 128ul;
      const float dot = simd_sum(q0 * kt[d0] + q1 * kt[d1] + q2 * kt[d2] + q3 * kt[d3]);
      const float score = dot * scale;
      const float m_new = fmax(m, score);
      const float alpha = exp(m - m_new);
      const float beta = exp(score - m_new);
      l = l * alpha + beta;
      m = m_new;
      device const float* vt = vh_base + ulong(t) * 128ul;
      o0 = o0 * alpha + beta * vt[d0];
      o1 = o1 * alpha + beta * vt[d1];
      o2 = o2 * alpha + beta * vt[d2];
      o3 = o3 * alpha + beta * vt[d3];
    }

    threadgroup float sm[4];
    threadgroup float sl[4];
    threadgroup float so[4][128];
    if (lane == 0 && simd_id < 4) {
      sm[simd_id] = m;
      sl[simd_id] = l;
    }
    if (simd_id < 4) {
      so[simd_id][d0] = o0;
      so[simd_id][d1] = o1;
      so[simd_id][d2] = o2;
      so[simd_id][d3] = o3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
      const float gm = fmax(fmax(sm[0], sm[1]), fmax(sm[2], sm[3]));
      const float ws0 = (sl[0] > 0.0f) ? exp(sm[0] - gm) : 0.0f;
      const float ws1 = (sl[1] > 0.0f) ? exp(sm[1] - gm) : 0.0f;
      const float ws2 = (sl[2] > 0.0f) ? exp(sm[2] - gm) : 0.0f;
      const float ws3 = (sl[3] > 0.0f) ? exp(sm[3] - gm) : 0.0f;
      const float gl = sl[0] * ws0 + sl[1] * ws1 + sl[2] * ws2 + sl[3] * ws3;
      const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
      device float* dst = attn_out + ulong(s) * ulong(q_dim) + ulong(qh * 128);
      dst[d0] = (so[0][d0] * ws0 + so[1][d0] * ws1 + so[2][d0] * ws2 + so[3][d0] * ws3) * inv_l;
      dst[d1] = (so[0][d1] * ws0 + so[1][d1] * ws1 + so[2][d1] * ws2 + so[3][d1] * ws3) * inv_l;
      dst[d2] = (so[0][d2] * ws0 + so[1][d2] * ws1 + so[2][d2] * ws2 + so[3][d2] * ws3) * inv_l;
      dst[d3] = (so[0][d3] * ws0 + so[1][d3] * ws1 + so[2][d3] * ws2 + so[3][d3] * ws3) * inv_l;
    }
    return;
  }

  if (d >= p.head_dim) return;
  const float q_val = q_base[d];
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

kernel void shortlist_lm_head_q4_gemv(
    device const float* hidden [[buffer(0)]],
    device const uint* lm_q4 [[buffer(1)]],
    device const float* lm_scales [[buffer(2)]],
    device const int* shortlist_ids [[buffer(3)]],
    device const uchar* pen_flags [[buffer(4)]],
    device const int* step_inputs [[buffer(5)]],
    constant StepParams& p [[buffer(6)]],
    device float* logits [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int k = int(tg_id) * 8 + int(simd_id);
  threadgroup float sx[2112];

  const bool valid_k = (k < p.count);
  const int v = valid_k ? (p.has_shortlist ? shortlist_ids[k] : k) : 0;
  const int nb = p.H >> 6;
  const int total_words = nb << 3;
  device const uint* row_q = valid_k ? (lm_q4 + ulong(v) * ulong(total_words)) : nullptr;
  device const float* row_s = valid_k ? (lm_scales + ulong(v) * ulong(nb)) : nullptr;

  float acc = 0.0f;
  for (int k0 = 0; k0 < p.H; k0 += 2048) {
    const int chunk = min(2048, p.H - k0);
    const int chunk_f4 = chunk >> 2;
    device const float4* xf4 = reinterpret_cast<device const float4*>(hidden + k0);
    for (int i = int(tid); i < chunk_f4; i += int(tg_size)) {
      const float4 fv = xf4[i];
      const int kk = i << 2;
      const int sidx = kk + (kk >> 5);
      sx[sidx] = fv.x;
      sx[sidx + 1] = fv.y;
      sx[sidx + 2] = fv.z;
      sx[sidx + 3] = fv.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_k) {
      const int u4_base = k0 >> 5;
      const int blk_base = k0 >> 6;
      const int chunk_u4 = chunk >> 5;
      for (int idx = int(lane); idx < chunk_u4; idx += 32) {
        const int uoff = (u4_base + idx) << 2;
        const uint4 packed = uint4(row_q[uoff], row_q[uoff + 1], row_q[uoff + 2], row_q[uoff + 3]);
        const float sc = row_s[blk_base + (idx >> 1)];
        acc += dot_u4_shared_x_bf(packed, sx + (idx << 5) + idx) * sc;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (valid_k) {
    float val = simd_sum(acc);
    if (lane == 0) {
      if (p.rep_penalty != 1.0f) {
        bool pen = (pen_flags[v] != 0);
        if (!pen) {
          for (int j = 0; j < p.S; ++j) {
            if (step_inputs[j] == v) { pen = true; break; }
          }
        }
        if (pen) {
          val = (val > 0.0f) ? (val / p.rep_penalty) : (val * p.rep_penalty);
        }
      }
      logits[k] = val;
    }
  }
}

kernel void shortlist_lm_head_q4_tiled(
    device const float* hidden [[buffer(0)]],
    device const uint* lm_q4 [[buffer(1)]],
    device const float* lm_scales [[buffer(2)]],
    device const int* shortlist_ids [[buffer(3)]],
    device const uchar* pen_flags [[buffer(4)]],
    device const int* step_inputs [[buffer(5)]],
    constant StepParams& p [[buffer(6)]],
    device float* logits [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int k = int(tg_id.x) * 8 + int(simd_id);
  const int s0 = int(tg_id.y) * 8;
  const int tile_s = min(8, p.S - s0);
  if (tile_s <= 0) return;

  threadgroup float sx[8][264];

  const bool valid_k = (k < p.count);
  const int v = valid_k ? (p.has_shortlist ? shortlist_ids[k] : k) : 0;
  const int nb = p.H >> 6;
  const int total_words = nb << 3;
  device const uint* row_q = valid_k ? (lm_q4 + ulong(v) * ulong(total_words)) : nullptr;
  device const float* row_s = valid_k ? (lm_scales + ulong(v) * ulong(nb)) : nullptr;

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int k0 = 0; k0 < p.H; k0 += 256) {
    const int chunk = min(256, p.H - k0);
    const int chunk_f4 = chunk >> 2;
    const int total_f4 = tile_s * chunk_f4;
    for (int idx = int(tid); idx < total_f4; idx += 256) {
      const int ts = (chunk_f4 == 64) ? (idx >> 6) : (idx / chunk_f4);
      const int k4 = (chunk_f4 == 64) ? (idx & 63) : (idx % chunk_f4);
      const float4 fv = *reinterpret_cast<device const float4*>(hidden + ulong(s0 + ts) * ulong(p.H) + ulong(k0 + (k4 << 2)));
      const int kk = k4 << 2;
      const int sidx = kk + (kk >> 5);
      sx[ts][sidx] = fv.x;
      sx[ts][sidx + 1] = fv.y;
      sx[ts][sidx + 2] = fv.z;
      sx[ts][sidx + 3] = fv.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_k) {
      const int chunk_w = chunk >> 3;
      const int w_base = k0 >> 3;
      const int blk_base = k0 >> 6;
      for (int w = int(lane); w < chunk_w; w += 32) {
        const uint packed = row_q[w_base + w];
        const float sc = row_s[blk_base + (w >> 3)];
        const int kk = w << 3;
        const int sidx = kk + (kk >> 5);
        float qf[8];
        for (int j = 0; j < 8; ++j) {
          qf[j] = float(int((packed >> (4 * j)) & 0x0Fu) - 8) * sc;
        }
        for (int ts = 0; ts < tile_s; ++ts) {
          threadgroup const float* rsx = sx[ts] + sidx;
          float ps = 0.0f;
          for (int j = 0; j < 8; ++j) ps += qf[j] * rsx[j];
          acc[ts] += ps;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (valid_k) {
    const bool pen_base = (p.rep_penalty != 1.0f) && (pen_flags[v] != 0);
    for (int ts = 0; ts < tile_s; ++ts) {
      float val = simd_sum(acc[ts]);
      if (lane == 0) {
        if (p.rep_penalty != 1.0f) {
          bool pen = pen_base;
          if (!pen) {
            const int s_cur = s0 + ts;
            for (int j = 0; j <= s_cur; ++j) {
              if (step_inputs[j] == v) { pen = true; break; }
            }
          }
          if (pen) val = (val > 0.0f) ? (val / p.rep_penalty) : (val * p.rep_penalty);
        }
        logits[ulong(s0 + ts) * ulong(p.count) + ulong(k)] = val;
      }
    }
  }
}

kernel void argmax_stage1(
    device const float* logits [[buffer(0)]],
    constant StepParams& p [[buffer(1)]],
    device float* stage_vals [[buffer(2)]],
    device int* stage_keys [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const int chunk_id = int(tg_id.x);
  const int s = int(tg_id.y);
  if (s >= p.S || chunk_id >= p.argmax_chunks) return;
  device const float* ls = logits + ulong(s) * ulong(p.count);

  float best_v = -INFINITY;
  int best_k = INT_MAX;
  const int stride = p.argmax_chunks * 256;
  for (int k = chunk_id * 256 + int(tid); k < p.count; k += stride) {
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

  for (uint st = 128u; st > 0u; st >>= 1) {
    if (tid < st) {
      const float ov = s_vals[tid + st];
      const int ok = s_keys[tid + st];
      if (ov > s_vals[tid] || (ov == s_vals[tid] && ok < s_keys[tid])) {
        s_vals[tid] = ov;
        s_keys[tid] = ok;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) {
    const ulong out_off = ulong(s) * ulong(p.argmax_chunks) + ulong(chunk_id);
    stage_vals[out_off] = s_vals[0];
    stage_keys[out_off] = s_keys[0];
  }
}

kernel void argmax_stage2(
    device const float* stage_vals [[buffer(0)]],
    device const int* stage_keys [[buffer(1)]],
    device const int* shortlist_ids [[buffer(2)]],
    constant StepParams& p [[buffer(3)]],
    device int* out_tokens [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
  const int s = int(tg_id);
  if (s >= p.S) return;
  device const float* sv = stage_vals + ulong(s) * ulong(p.argmax_chunks);
  device const int* sk = stage_keys + ulong(s) * ulong(p.argmax_chunks);

  float best_v = (int(tid) < p.argmax_chunks) ? sv[tid] : -INFINITY;
  int best_k = (int(tid) < p.argmax_chunks) ? sk[tid] : INT_MAX;
  for (int i = int(tid) + int(tg_size); i < p.argmax_chunks; i += int(tg_size)) {
    const float val = sv[i];
    const int key = sk[i];
    if (val > best_v || (val == best_v && key < best_k)) {
      best_v = val;
      best_k = key;
    }
  }
  threadgroup float s_vals[128];
  threadgroup int s_keys[128];
  s_vals[tid] = best_v;
  s_keys[tid] = best_k;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint st = tg_size >> 1; st > 0; st >>= 1) {
    if (tid < st) {
      const float ov = s_vals[tid + st];
      const int ok = s_keys[tid + st];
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
  int argmax_chunks;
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
    pso_q4_gemv_ = makePso("q4_gemv_shared_x");
    pso_q4_gemm_ = makePso("q4_gemm_tiled_s8");
    pso_q4_simd_ = makePso("q4_gemm_simd16x32");
    pso_rope_ = makePso("hunyuan_rope_qk_norm");
    pso_write_kv_ = makePso("write_kv_cache");
    pso_gqa_ = makePso("gqa_attention");
    pso_swiglu_ = makePso("swiglu_kernel");
    pso_mark_pen_ = makePso("mark_pen_flags");
    pso_lm_head_gemv_ = makePso("shortlist_lm_head_q4_gemv");
    pso_lm_head_tiled_ = makePso("shortlist_lm_head_q4_tiled");
    pso_argmax_s1_ = makePso("argmax_stage1");
    pso_argmax_s2_ = makePso("argmax_stage2");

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
        forwardStep(eff_prefix.data(), pos_buf.data(), plen, 0, has_shortlist, count, req.repetitionPenalty, next_buf.data(), 0);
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
    forwardStep(eff_suffix.data(), pos_buf.data(), slen, past_len, has_shortlist, count, req.repetitionPenalty, next_buf.data(), 1);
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
      argmax_vals_buf_ = mk(new_s * 128 * sizeof(float));
      argmax_idx_buf_ = mk(new_s * 128 * sizeof(int));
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
      std::int32_t* out_next_tokens,
      int lm_mode = 2) {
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
      auto encodeQ4 = [&](id<MTLBuffer> xbuf, std::uint64_t wq_off, std::uint64_t ws_off,
                          id<MTLBuffer> bias_buf, std::uint64_t bias_off, int has_bias,
                          int N, int K, id<MTLBuffer> outbuf) {
        sp.N = N;
        sp.K = K;
        sp.has_bias = has_bias;
        if (S == 1) {
          [enc setComputePipelineState:pso_q4_gemv_];
        } else if (S >= 8) {
          [enc setComputePipelineState:pso_q4_simd_];
        } else {
          [enc setComputePipelineState:pso_q4_gemm_];
        }
        [enc setBuffer:xbuf offset:0 atIndex:0];
        [enc setBuffer:weights_buf_ offset:wq_off atIndex:1];
        [enc setBuffer:weights_buf_ offset:ws_off atIndex:2];
        [enc setBuffer:bias_buf offset:bias_off atIndex:3];
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        [enc setBuffer:outbuf offset:0 atIndex:5];
        if (S == 1) {
          [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (S >= 8) {
          [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, (S + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
          [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, (S + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
      };

      for (int l = 0; l < cfg_.numHiddenLayers; ++l) {
        const auto& ly = layers_[l];

        // QKV Q4 matmul
        encodeQ4(normed_buf_, ly.qkv_q4, ly.qkv_s,
                 (ly.has_qkv_bias ? weights_buf_ : dummy_buf_),
                 (ly.has_qkv_bias ? ly.qkv_bias : 0),
                 (ly.has_qkv_bias ? 1 : 0),
                 qkv_dim, H, qkv_buf_);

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
        encodeQ4(attn_buf_, ly.o_q4, ly.o_s, dummy_buf_, 0, 0, H, q_dim, branch_buf_);

        // SkipRMSNorm -> ln2
        [enc setComputePipelineState:pso_skip_rmsnorm_];
        [enc setBuffer:hidden_buf_ offset:0 atIndex:0];
        [enc setBuffer:branch_buf_ offset:0 atIndex:1];
        [enc setBuffer:weights_buf_ offset:ly.ln2 atIndex:2];
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        [enc setBuffer:normed_buf_ offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // Gate+Up proj
        encodeQ4(normed_buf_, ly.gu_q4, ly.gu_s, dummy_buf_, 0, 0, 2 * inter, H, gu_buf_);

        // SwiGLU
        sp.N = inter;
        [enc setComputePipelineState:pso_swiglu_];
        [enc setBuffer:gu_buf_ offset:0 atIndex:0];
        [enc setBytes:&sp length:sizeof(sp) atIndex:1];
        [enc setBuffer:act_buf_ offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(S * inter, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256, S * inter), 1, 1)];

        // Down proj
        encodeQ4(act_buf_, ly.d_q4, ly.d_s, dummy_buf_, 0, 0, H, inter, branch_buf_);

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

      // Shortlist LM head Q4 + 2-stage Argmax
      if (lm_mode != 0) {
        const int argmax_chunks = std::min(128, std::max(1, (count + 255) / 256));
        sp.argmax_chunks = argmax_chunks;
        if (lm_mode == 1) {
          const std::size_t last_off = static_cast<std::size_t>(S - 1) * H * sizeof(float);
          [enc setComputePipelineState:pso_lm_head_gemv_];
          [enc setBuffer:normed_buf_ offset:last_off atIndex:0];
          [enc setBuffer:weights_buf_ offset:off_lm_q4_ atIndex:1];
          [enc setBuffer:weights_buf_ offset:off_lm_s_ atIndex:2];
          [enc setBuffer:sl_buf offset:0 atIndex:3];
          [enc setBuffer:pen_flags_buf_ offset:0 atIndex:4];
          [enc setBuffer:in_ids_buf_ offset:0 atIndex:5];
          [enc setBytes:&sp length:sizeof(sp) atIndex:6];
          [enc setBuffer:logits_buf_ offset:0 atIndex:7];
          [enc dispatchThreadgroups:MTLSizeMake((count + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

          sp.S = 1;
          [enc setComputePipelineState:pso_argmax_s1_];
          [enc setBuffer:logits_buf_ offset:0 atIndex:0];
          [enc setBytes:&sp length:sizeof(sp) atIndex:1];
          [enc setBuffer:argmax_vals_buf_ offset:0 atIndex:2];
          [enc setBuffer:argmax_idx_buf_ offset:0 atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(argmax_chunks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

          [enc setComputePipelineState:pso_argmax_s2_];
          [enc setBuffer:argmax_vals_buf_ offset:0 atIndex:0];
          [enc setBuffer:argmax_idx_buf_ offset:0 atIndex:1];
          [enc setBuffer:sl_buf offset:0 atIndex:2];
          [enc setBytes:&sp length:sizeof(sp) atIndex:3];
          [enc setBuffer:next_tokens_buf_ offset:0 atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
          if (S == 1) {
            [enc setComputePipelineState:pso_lm_head_gemv_];
          } else {
            [enc setComputePipelineState:pso_lm_head_tiled_];
          }
          [enc setBuffer:normed_buf_ offset:0 atIndex:0];
          [enc setBuffer:weights_buf_ offset:off_lm_q4_ atIndex:1];
          [enc setBuffer:weights_buf_ offset:off_lm_s_ atIndex:2];
          [enc setBuffer:sl_buf offset:0 atIndex:3];
          [enc setBuffer:pen_flags_buf_ offset:0 atIndex:4];
          [enc setBuffer:in_ids_buf_ offset:0 atIndex:5];
          [enc setBytes:&sp length:sizeof(sp) atIndex:6];
          [enc setBuffer:logits_buf_ offset:0 atIndex:7];
          if (S == 1) {
            [enc dispatchThreadgroups:MTLSizeMake((count + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          } else {
            [enc dispatchThreadgroups:MTLSizeMake((count + 7) / 8, (S + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }

          [enc setComputePipelineState:pso_argmax_s1_];
          [enc setBuffer:logits_buf_ offset:0 atIndex:0];
          [enc setBytes:&sp length:sizeof(sp) atIndex:1];
          [enc setBuffer:argmax_vals_buf_ offset:0 atIndex:2];
          [enc setBuffer:argmax_idx_buf_ offset:0 atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(argmax_chunks, S, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

          [enc setComputePipelineState:pso_argmax_s2_];
          [enc setBuffer:argmax_vals_buf_ offset:0 atIndex:0];
          [enc setBuffer:argmax_idx_buf_ offset:0 atIndex:1];
          [enc setBuffer:sl_buf offset:0 atIndex:2];
          [enc setBytes:&sp length:sizeof(sp) atIndex:3];
          [enc setBuffer:next_tokens_buf_ offset:0 atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
      }

      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      if ([cmd status] != MTLCommandBufferStatusCompleted) {
        NSError* cerr = [cmd error];
        throw std::runtime_error(std::string("Metal execution failed: ") +
                                 (cerr ? [[cerr localizedDescription] UTF8String] : "unknown"));
      }
    }

    if (lm_mode == 1) {
      out_next_tokens[S - 1] = static_cast<const std::int32_t*>([next_tokens_buf_ contents])[0];
    } else if (lm_mode == 2) {
      std::memcpy(out_next_tokens, [next_tokens_buf_ contents], S * sizeof(std::int32_t));
    }
  }

  std::string device_name_;
  id<MTLDevice> device_ = nil;
  id<MTLCommandQueue> queue_ = nil;
  id<MTLLibrary> library_ = nil;
  id<MTLComputePipelineState> pso_gather_ = nil;
  id<MTLComputePipelineState> pso_rmsnorm_ = nil;
  id<MTLComputePipelineState> pso_skip_rmsnorm_ = nil;
  id<MTLComputePipelineState> pso_q4_gemv_ = nil;
  id<MTLComputePipelineState> pso_q4_gemm_ = nil;
  id<MTLComputePipelineState> pso_q4_simd_ = nil;
  id<MTLComputePipelineState> pso_rope_ = nil;
  id<MTLComputePipelineState> pso_write_kv_ = nil;
  id<MTLComputePipelineState> pso_gqa_ = nil;
  id<MTLComputePipelineState> pso_swiglu_ = nil;
  id<MTLComputePipelineState> pso_mark_pen_ = nil;
  id<MTLComputePipelineState> pso_lm_head_gemv_ = nil;
  id<MTLComputePipelineState> pso_lm_head_tiled_ = nil;
  id<MTLComputePipelineState> pso_argmax_s1_ = nil;
  id<MTLComputePipelineState> pso_argmax_s2_ = nil;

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
  id<MTLBuffer> argmax_vals_buf_ = nil;
  id<MTLBuffer> argmax_idx_buf_ = nil;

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
