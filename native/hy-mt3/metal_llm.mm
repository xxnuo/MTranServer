#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "gpu_protocol.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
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
  ulong moe_expert_stride;
  ulong moe_gu_q_bytes;
  ulong moe_gu_bytes;
  ulong moe_up_q_bytes;
  ulong moe_down_q_bytes;
  ulong moe_down_off;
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
  int argmax_chunks;
  int multi_step;
  int M_lm;
  int num_experts;
  int moe_inter;
  int moe_top_k;
  int moe_bits;
  int moe_fp16_scales;
  int moe_fused_gu;
  int norm_topk_prob;
  int has_slot_arrays;
  float eps;
  float rep_penalty;
  float routed_scaling_factor;
  int qk_norm_before_rope;
};

struct GpuDecodeState {
  int past_len;
  int cur_tok;
  int step_count;
  int stop_reached;
  int stop_count;
  int max_steps;
  int rep_enable;
  int eos_token_id;
  int out_tokens[4];
  int stop_ids[16];
};

inline float read_moe_scale(device const uchar* base, ulong idx, int fp16) {
  if (fp16 != 0) {
    device const half* hp = reinterpret_cast<device const half*>(base);
    return float(hp[idx]);
  }
  device const float* fp = reinterpret_cast<device const float*>(base);
  return fp[idx];
}

kernel void prep_decode_step(
    device GpuDecodeState* st [[buffer(0)]],
    device int* in_ids [[buffer(1)]],
    device int* pos_ids [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid != 0 || st->stop_reached != 0) return;
  in_ids[0] = st->cur_tok;
  pos_ids[0] = st->past_len;
}

kernel void finish_decode_step(
    device GpuDecodeState* st [[buffer(0)]],
    device const int* next_tokens [[buffer(1)]],
    device uchar* pen_flags [[buffer(2)]],
    constant StepParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid != 0 || st->stop_reached != 0) return;
  const int cur = st->cur_tok;
  if (st->rep_enable != 0 && cur >= 0 && cur < p.V) {
    pen_flags[cur] = 1;
  }
  const int nxt = next_tokens[0];
  st->out_tokens[st->step_count] = nxt;
  st->step_count += 1;
  st->past_len += 1;
  st->cur_tok = nxt;
  bool stop = (nxt == st->eos_token_id);
  for (int i = 0; i < st->stop_count; ++i) {
    if (st->stop_ids[i] == nxt) stop = true;
  }
  if (stop || st->step_count >= st->max_steps) {
    st->stop_reached = 1;
  }
}

kernel void gather_emb_q4(
    device const uchar* emb_q4 [[buffer(0)]],
    device const float* emb_scales [[buffer(1)]],
    device const int* input_ids [[buffer(2)]],
    constant StepParams& p [[buffer(3)]],
    device float* out [[buffer(4)]],
    device const GpuDecodeState* st [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (p.multi_step != 0 && st->stop_reached != 0) return;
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
    device const GpuDecodeState* st [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (p.multi_step != 0 && st->stop_reached != 0) return;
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
    device const GpuDecodeState* st [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (p.multi_step != 0 && st->stop_reached != 0) return;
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

inline void dot_u4_2rows_shared_x_bf(
    uint4 p0,
    uint4 p1,
    threadgroup const float* sx_swiz,
    thread float& d0,
    thread float& d1) {
  const uint w0[4] = {p0.x, p0.y, p0.z, p0.w};
  const uint w1[4] = {p1.x, p1.y, p1.z, p1.w};
  float b0 = 0.0f, b1 = 0.0f;
  for (int w = 0; w < 4; ++w) {
    const uint q0 = w0[w];
    const uint q1 = w1[w];
    threadgroup const float* s = sx_swiz + w * 8;
    for (int j = 0; j < 8; ++j) {
      const float sv = s[j];
      b0 += float(int((q0 >> (4 * j)) & 0x0Fu) - 8) * sv;
      b1 += float(int((q1 >> (4 * j)) & 0x0Fu) - 8) * sv;
    }
  }
  d0 = b0;
  d1 = b1;
}

inline float dot_u2_shared_x_bf(uint2 packed, threadgroup const float* sx_swiz) {
  const uint words[2] = {packed.x, packed.y};
  float bsum = 0.0f;
  for (int w = 0; w < 2; ++w) {
    const uint p = words[w];
    threadgroup const float* s = sx_swiz + w * 16;
    for (int j = 0; j < 16; ++j) {
      bsum += float(int((p >> (2 * j)) & 0x03u) - 2) * s[j];
    }
  }
  return bsum;
}

// 2 rows per simdgroup (16 rows per threadgroup of 256 threads).
kernel void q4_gemv_shared_x(
    device const float* x [[buffer(0)]],
    device const uint* w_q4 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    constant StepParams& p [[buffer(4)]],
    device float* out [[buffer(5)]],
    device const GpuDecodeState* st [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (p.multi_step != 0 && st->stop_reached != 0) return;
  const int row0 = int(tg_id) * 16 + int(simd_id) * 2;
  const int row1 = row0 + 1;
  threadgroup float sx[2112];

  const int nb = p.K >> 6;
  const int total_words = nb << 3;
  const bool v0 = (row0 < p.N);
  const bool v1 = (row1 < p.N);
  device const uint* rq0 = v0 ? (w_q4 + ulong(row0) * ulong(total_words)) : nullptr;
  device const uint* rq1 = v1 ? (w_q4 + ulong(row1) * ulong(total_words)) : nullptr;
  device const float* rs0 = v0 ? (w_scales + ulong(row0) * ulong(nb)) : nullptr;
  device const float* rs1 = v1 ? (w_scales + ulong(row1) * ulong(nb)) : nullptr;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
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

    if (v0) {
      const int u4_base = k0 >> 5;
      const int blk_base = k0 >> 6;
      const int chunk_u4 = chunk >> 5;
      for (int idx = int(lane); idx < chunk_u4; idx += 32) {
        const int uoff = (u4_base + idx) << 2;
        const int blk = blk_base + (idx >> 1);
        threadgroup const float* sxp = sx + (idx << 5) + idx;
        const uint4 p0 = uint4(rq0[uoff], rq0[uoff + 1], rq0[uoff + 2], rq0[uoff + 3]);
        if (v1) {
          const uint4 p1 = uint4(rq1[uoff], rq1[uoff + 1], rq1[uoff + 2], rq1[uoff + 3]);
          float d0, d1;
          dot_u4_2rows_shared_x_bf(p0, p1, sxp, d0, d1);
          acc0 += d0 * rs0[blk];
          acc1 += d1 * rs1[blk];
        } else {
          acc0 += dot_u4_shared_x_bf(p0, sxp) * rs0[blk];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (v0) {
    acc0 = simd_sum(acc0);
    if (lane == 0) out[row0] = acc0 + (p.has_bias ? bias[row0] : 0.0f);
  }
  if (v1) {
    acc1 = simd_sum(acc1);
    if (lane == 0) out[row1] = acc1 + (p.has_bias ? bias[row1] : 0.0f);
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

  threadgroup half sx[16][68];
  threadgroup half sw[32][68];
  threadgroup float sc_out[16][36];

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
      sx[ts][kk] = half(fv.x);
      sx[ts][kk + 1] = half(fv.y);
      sx[ts][kk + 2] = half(fv.z);
      sx[ts][kk + 3] = half(fv.w);
    }

    const int col_base = rq << 4;
    if (valid_row) {
      const float sc = row_s[blk];
      const int woff = (blk << 3) + (rq << 1);
      const uint p0 = row_q[woff];
      const uint p1 = row_q[woff + 1];
      for (int j = 0; j < 8; ++j) {
        sw[rn][col_base + j] = half(float(int((p0 >> (4 * j)) & 0x0Fu) - 8) * sc);
        sw[rn][col_base + 8 + j] = half(float(int((p1 >> (4 * j)) & 0x0Fu) - 8) * sc);
      }
    } else {
      for (int j = 0; j < 16; ++j) sw[rn][col_base + j] = half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k_sub = 0; k_sub < 64; k_sub += 8) {
      simdgroup_half8x8 ma0, mb;
      simdgroup_load(ma0, &sx[0][k_sub], 68, ulong2(0, 0), false);
      simdgroup_load(mb, &sw[simd_id * 8][k_sub], 68, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(mc0, ma0, mb, mc0);
      if (tile_s > 8) {
        simdgroup_half8x8 ma1;
        simdgroup_load(ma1, &sx[8][k_sub], 68, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(mc1, ma1, mb, mc1);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(mc0, &sc_out[0][simd_id * 8], 36, ulong2(0, 0), false);
  if (tile_s > 8) {
    simdgroup_store(mc1, &sc_out[8][simd_id * 8], 36, ulong2(0, 0), false);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int out_elems = tile_s * 32;
  for (int idx = int(tid); idx < out_elems; idx += 128) {
    const int ts = idx >> 5;
    const int r = idx & 31;
    const int out_row = n0 + r;
    if (out_row < p.N) {
      const float bval = p.has_bias ? bias[out_row] : 0.0f;
      out[ulong(s0 + ts) * ulong(p.N) + ulong(out_row)] = sc_out[ts][r] + bval;
    }
  }
}

kernel void q4_gemm_simd32x64(
    device const float* x [[buffer(0)]],
    device const uint* w_q4 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    constant StepParams& p [[buffer(4)]],
    device float* out [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
  const int n0 = int(tg_id.x) * 64;
  const int s0 = int(tg_id.y) * 32;
  const int tile_s = min(32, p.S - s0);
  if (tile_s <= 0 || n0 >= p.N) return;

  threadgroup union {
    struct {
      half sx[32][68];
      half sw[64][68];
    } h;
    float sc[32][68];
  } tg;

  const int nb = p.K >> 6;
  const int total_words = nb << 3;
  const int rn = int(tid) >> 1;   // 0..63 rows
  const int rh = int(tid) & 1;    // 0..1 half-block (32 weights = 1 uint4)
  const int row = n0 + rn;
  const bool valid_row = (row < p.N);
  device const uint* row_q = valid_row ? (w_q4 + ulong(row) * ulong(total_words)) : nullptr;
  device const float* row_s = valid_row ? (w_scales + ulong(row) * ulong(nb)) : nullptr;

  const int sg_m = int(simd_id) >> 1;
  const int sg_n = int(simd_id) & 1;
  const int m_base = sg_m * 16;
  const int n_base = sg_n * 32;

  simdgroup_float8x8 mc00(0.0f), mc01(0.0f), mc02(0.0f), mc03(0.0f);
  simdgroup_float8x8 mc10(0.0f), mc11(0.0f), mc12(0.0f), mc13(0.0f);

  for (int blk = 0; blk < nb; ++blk) {
    const int k0 = blk << 6;
    for (int i = int(tid); i < 512; i += 128) {
      const int ts = i >> 4;
      const int kk = (i & 15) << 2;
      float4 fv = float4(0.0f);
      if (ts < tile_s) {
        fv = *reinterpret_cast<device const float4*>(x + ulong(s0 + ts) * ulong(p.K) + ulong(k0 + kk));
      }
      *reinterpret_cast<threadgroup half4*>(&tg.h.sx[ts][kk]) = half4(fv);
    }

    const int col_base = rh << 5;
    if (valid_row) {
      const half sc_h = half(row_s[blk]);
      const uint4 u = *reinterpret_cast<device const uint4*>(row_q + ulong(blk << 3) + ulong(rh << 2));
      const uint words[4] = {u.x, u.y, u.z, u.w};
      for (int wi = 0; wi < 4; ++wi) {
        const uint pk = words[wi];
        const half4 lo = (half4(half(int(pk & 0x0Fu)), half(int((pk >> 4) & 0x0Fu)),
                                half(int((pk >> 8) & 0x0Fu)), half(int((pk >> 12) & 0x0Fu))) - 8.0h) * sc_h;
        const half4 hi = (half4(half(int((pk >> 16) & 0x0Fu)), half(int((pk >> 20) & 0x0Fu)),
                                half(int((pk >> 24) & 0x0Fu)), half(int((pk >> 28) & 0x0Fu))) - 8.0h) * sc_h;
        *reinterpret_cast<threadgroup half4*>(&tg.h.sw[rn][col_base + wi * 8]) = lo;
        *reinterpret_cast<threadgroup half4*>(&tg.h.sw[rn][col_base + wi * 8 + 4]) = hi;
      }
    } else {
      for (int j = 0; j < 32; j += 4) {
        *reinterpret_cast<threadgroup half4*>(&tg.h.sw[rn][col_base + j]) = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tile_s > m_base) {
      const bool has_m1 = (tile_s > m_base + 8);
      for (int k_sub = 0; k_sub < 64; k_sub += 8) {
        simdgroup_half8x8 ma0, mb0, mb1, mb2, mb3;
        simdgroup_load(ma0, &tg.h.sx[m_base][k_sub], 68, ulong2(0, 0), false);
        simdgroup_load(mb0, &tg.h.sw[n_base + 0][k_sub], 68, ulong2(0, 0), true);
        simdgroup_load(mb1, &tg.h.sw[n_base + 8][k_sub], 68, ulong2(0, 0), true);
        simdgroup_load(mb2, &tg.h.sw[n_base + 16][k_sub], 68, ulong2(0, 0), true);
        simdgroup_load(mb3, &tg.h.sw[n_base + 24][k_sub], 68, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(mc00, ma0, mb0, mc00);
        simdgroup_multiply_accumulate(mc01, ma0, mb1, mc01);
        simdgroup_multiply_accumulate(mc02, ma0, mb2, mc02);
        simdgroup_multiply_accumulate(mc03, ma0, mb3, mc03);
        if (has_m1) {
          simdgroup_half8x8 ma1;
          simdgroup_load(ma1, &tg.h.sx[m_base + 8][k_sub], 68, ulong2(0, 0), false);
          simdgroup_multiply_accumulate(mc10, ma1, mb0, mc10);
          simdgroup_multiply_accumulate(mc11, ma1, mb1, mc11);
          simdgroup_multiply_accumulate(mc12, ma1, mb2, mc12);
          simdgroup_multiply_accumulate(mc13, ma1, mb3, mc13);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tile_s > m_base) {
    simdgroup_store(mc00, &tg.sc[m_base][n_base + 0], 68, ulong2(0, 0), false);
    simdgroup_store(mc01, &tg.sc[m_base][n_base + 8], 68, ulong2(0, 0), false);
    simdgroup_store(mc02, &tg.sc[m_base][n_base + 16], 68, ulong2(0, 0), false);
    simdgroup_store(mc03, &tg.sc[m_base][n_base + 24], 68, ulong2(0, 0), false);
    if (tile_s > m_base + 8) {
      simdgroup_store(mc10, &tg.sc[m_base + 8][n_base + 0], 68, ulong2(0, 0), false);
      simdgroup_store(mc11, &tg.sc[m_base + 8][n_base + 8], 68, ulong2(0, 0), false);
      simdgroup_store(mc12, &tg.sc[m_base + 8][n_base + 16], 68, ulong2(0, 0), false);
      simdgroup_store(mc13, &tg.sc[m_base + 8][n_base + 24], 68, ulong2(0, 0), false);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int out_elems = tile_s * 64;
  for (int idx = int(tid); idx < out_elems; idx += 128) {
    const int ts = idx >> 6;
    const int r = idx & 63;
    const int out_row = n0 + r;
    if (out_row < p.N) {
      const float bval = p.has_bias ? bias[out_row] : 0.0f;
      out[ulong(s0 + ts) * ulong(p.N) + ulong(out_row)] = tg.sc[ts][r] + bval;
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
    device const GpuDecodeState* st [[buffer(10)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (p.multi_step != 0 && st->stop_reached != 0) return;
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

  threadgroup float warp_sq[4];
  if (tid < 4) warp_sq[tid] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (p.qk_norm_before_rope != 0) {
    float x0 = 0.0f, x1 = 0.0f, sq = 0.0f;
    if (int(tid) < half_dim) {
      x0 = x[tid];
      x1 = x[tid + half_dim];
      sq = x0 * x0 + x1 * x1;
    }
    sq = simd_sum(sq);
    if (lane == 0 && simd_id < 4) warp_sq[simd_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      warp_sq[0] = rsqrt((warp_sq[0] + warp_sq[1] + warp_sq[2] + warp_sq[3]) / float(p.head_dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = warp_sq[0];
    if (int(tid) < half_dim) {
      const float n0 = x0 * inv * w[tid];
      const float n1 = x1 * inv * w[tid + half_dim];
      const float c = cos_r[tid];
      const float sn = sin_r[tid];
      dst[tid] = n0 * c - n1 * sn;
      dst[tid + half_dim] = n1 * c + n0 * sn;
    }
    return;
  }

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

kernel void write_kv_cache_f16(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device const int* slot_ids [[buffer(2)]],
    device const int* kv_wpos [[buffer(3)]],
    constant StepParams& p [[buffer(4)]],
    device half* k_cache [[buffer(5)]],
    device half* v_cache [[buffer(6)]],
    device const GpuDecodeState* st [[buffer(7)]],
    uint gid [[thread_position_in_grid]]) {
  if (p.multi_step != 0 && st->stop_reached != 0) return;
  const int idx = int(gid);
  const int kv_dim = p.num_kv_heads * p.head_dim;
  const int total = p.S * kv_dim;
  if (idx >= total) return;
  const int s = idx / kv_dim;
  const int rem = idx % kv_dim;
  const int h = rem / p.head_dim;
  const int d = rem % p.head_dim;
  const int slot = p.has_slot_arrays ? slot_ids[s] : 0;
  const int wpos = p.multi_step != 0 ? st->past_len : (p.has_slot_arrays ? kv_wpos[s] : (p.past_len + s));
  const ulong dst_off = ((ulong(slot) * ulong(p.num_kv_heads) + ulong(h)) * ulong(p.max_seq) + ulong(wpos)) * ulong(p.head_dim) + ulong(d);
  k_cache[dst_off] = half(k_in[idx]);
  v_cache[dst_off] = half(v_in[idx]);
}

kernel void gqa_attention_f16(
    device const float* q_in [[buffer(0)]],
    device const half* k_cache [[buffer(1)]],
    device const half* v_cache [[buffer(2)]],
    device const int* slot_ids [[buffer(3)]],
    device const int* kv_wpos [[buffer(4)]],
    constant StepParams& p [[buffer(5)]],
    device float* attn_out [[buffer(6)]],
    device const GpuDecodeState* st [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (p.multi_step != 0 && st->stop_reached != 0) return;
  const int qh = int(tg_id.x);
  const int s = int(tg_id.y);
  const int d = int(tid);
  if (s >= p.S || qh >= p.num_q_heads) return;

  const int group_size = p.num_q_heads / p.num_kv_heads;
  const int kvh = qh / group_size;
  const int q_dim = p.num_q_heads * p.head_dim;
  const float scale = rsqrt(float(p.head_dim));
  const int slot = p.has_slot_arrays ? slot_ids[s] : 0;
  const int valid_len = (p.multi_step != 0 ? st->past_len : (p.has_slot_arrays ? kv_wpos[s] : (p.past_len + s))) + 1;
  device const float* q_base = q_in + ulong(s) * ulong(q_dim) + ulong(qh * p.head_dim);
  const ulong kv_head_off = (ulong(slot) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(p.max_seq) * ulong(p.head_dim);
  device const half* kh_base = k_cache + kv_head_off;
  device const half* vh_base = v_cache + kv_head_off;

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
      device const half* kt = kh_base + ulong(t) * 128ul;
      const float dot = simd_sum(q0 * float(kt[d0]) + q1 * float(kt[d1]) + q2 * float(kt[d2]) + q3 * float(kt[d3]));
      const float score = dot * scale;
      const float m_new = fmax(m, score);
      const float alpha = exp(m - m_new);
      const float beta = exp(score - m_new);
      l = l * alpha + beta;
      m = m_new;
      device const half* vt = vh_base + ulong(t) * 128ul;
      o0 = o0 * alpha + beta * float(vt[d0]);
      o1 = o1 * alpha + beta * float(vt[d1]);
      o2 = o2 * alpha + beta * float(vt[d2]);
      o3 = o3 * alpha + beta * float(vt[d3]);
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

    float dot = q_val * float(kh_base[ulong(t) * ulong(p.head_dim) + ulong(d)]);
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

    const float v_val = float(vh_base[ulong(t) * ulong(p.head_dim) + ulong(d)]);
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
    device const GpuDecodeState* st [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  if (p.multi_step != 0 && st->stop_reached != 0) return;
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

// --- MoE Kernels (Router + Fused GateUp SwiGLU + Down + Reduce) ---

kernel void moe_router_topk(
    device const float* hidden [[buffer(0)]],
    device const float* router_w [[buffer(1)]],
    device const float* router_bias [[buffer(2)]],
    constant StepParams& p [[buffer(3)]],
    device int* out_exp [[buffer(4)]],
    device float* out_w [[buffer(5)]],
    device const GpuDecodeState* st [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (p.multi_step != 0 && st->stop_reached != 0) return;
  const int m = int(tg_id);
  if (m >= p.S) return;
  device const float* xm = hidden + ulong(m) * ulong(p.H);

  threadgroup float sx[2048];
  const int h_copy = min(p.H, 2048);
  for (int d = int(tid); d < h_copy; d += 256) sx[d] = xm[d];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup float scores[512];
  threadgroup float probs[512];
  const int E = min(p.num_experts, 512);
  const int warp_e = int(simd_id);
  for (int e = warp_e; e < E; e += 8) {
    device const float* rw = router_w + ulong(e) * ulong(p.H);
    float acc = 0.0f;
    for (int d = int(lane); d < p.H; d += 32) {
      acc += (d < 2048 ? sx[d] : xm[d]) * rw[d];
    }
    acc = simd_sum(acc);
    if (lane == 0) {
      const float prob = 1.0f / (1.0f + exp(-acc));
      probs[e] = prob;
      scores[e] = prob + (p.has_bias ? router_bias[e] : 0.0f);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0) {
    const int K_top = p.moe_top_k;
    int top_idx[16];
    float top_p[16];
    float p_sum = 0.0f;
    for (int k = 0; k < K_top; ++k) {
      int best_e = 0;
      float best_s = -1e30f;
      for (int e = 0; e < E; ++e) {
        if (scores[e] > best_s) {
          best_s = scores[e];
          best_e = e;
        }
      }
      scores[best_e] = -1e30f;
      top_idx[k] = best_e;
      top_p[k] = probs[best_e];
      p_sum += probs[best_e];
    }
    const float inv_sum = (p.norm_topk_prob != 0 && p_sum > 1e-20f) ? (1.0f / p_sum) : 1.0f;
    const int base = m * K_top;
    for (int k = 0; k < K_top; ++k) {
      out_exp[base + k] = top_idx[k];
      out_w[base + k] = top_p[k] * inv_sum * p.routed_scaling_factor;
    }
  }
}

kernel void moe_experts_gate_up_swiglu(
    device const float* x [[buffer(0)]],
    device const uchar* layer_moe [[buffer(1)]],
    device const int* top_exp [[buffer(2)]],
    constant StepParams& p [[buffer(3)]],
    device float* moe_act [[buffer(4)]],
    device const GpuDecodeState* st [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (p.multi_step != 0 && st->stop_reached != 0) return;
  const int row0 = int(tg_id.x) * 8 + int(simd_id);
  const int slot = int(tg_id.y);
  const int num_assign = p.S * p.moe_top_k;
  if (slot >= num_assign) return;

  const int m = slot / p.moe_top_k;
  const int exp_id = top_exp[slot];
  const int H = p.H;
  const int moe_i = p.moe_inter;
  const int nb_h = H >> 6;
  const bool valid = (row0 < moe_i);

  threadgroup float sx[2112];
  device const float* xm = x + ulong(m) * ulong(H);
  for (int k0 = 0; k0 < H; k0 += 2048) {
    const int chunk = min(2048, H - k0);
    const int chunk_f4 = chunk >> 2;
    device const float4* xf4 = reinterpret_cast<device const float4*>(xm + k0);
    for (int i = int(tid); i < chunk_f4; i += 256) {
      const float4 fv = xf4[i];
      const int kk = i << 2;
      const int sidx = kk + (kk >> 5);
      sx[sidx] = fv.x;
      sx[sidx + 1] = fv.y;
      sx[sidx + 2] = fv.z;
      sx[sidx + 3] = fv.w;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (!valid) return;

  device const uchar* exp_base = layer_moe + ulong(exp_id) * p.moe_expert_stride;
  device const uchar* g_q = exp_base;
  device const uchar* g_sc = exp_base + p.moe_gu_q_bytes;
  device const uchar* u_q = p.moe_fused_gu ? exp_base : (exp_base + p.moe_gu_bytes);
  device const uchar* u_sc = p.moe_fused_gu ? (exp_base + p.moe_gu_q_bytes) : (exp_base + p.moe_gu_bytes + p.moe_up_q_bytes);
  const ulong u_row_base = p.moe_fused_gu ? ulong(moe_i + row0) : ulong(row0);
  const ulong sc_stride = p.moe_fp16_scales ? 2ul : 4ul;
  (void)sc_stride;

  float ag = 0.0f, au = 0.0f;
  if (p.moe_bits == 4) {
    const int row_words = nb_h << 3;
    device const uint* gq32 = reinterpret_cast<device const uint*>(g_q) + ulong(row0) * ulong(row_words);
    device const uint* uq32 = reinterpret_cast<device const uint*>(u_q) + u_row_base * ulong(row_words);
    const int chunk_u4 = H >> 5;
    for (int idx = int(lane); idx < chunk_u4; idx += 32) {
      const int uoff = idx << 2;
      const int blk = idx >> 1;
      threadgroup const float* sxp = sx + (idx << 5) + idx;
      const uint4 pg = uint4(gq32[uoff], gq32[uoff + 1], gq32[uoff + 2], gq32[uoff + 3]);
      const uint4 pu = uint4(uq32[uoff], uq32[uoff + 1], uq32[uoff + 2], uq32[uoff + 3]);
      float dg, du;
      dot_u4_2rows_shared_x_bf(pg, pu, sxp, dg, du);
      ag += dg * read_moe_scale(g_sc, ulong(row0) * ulong(nb_h) + ulong(blk), p.moe_fp16_scales);
      au += du * read_moe_scale(u_sc, u_row_base * ulong(nb_h) + ulong(blk), p.moe_fp16_scales);
    }
  } else {
    const int row_words = nb_h << 2;
    device const uint* gq32 = reinterpret_cast<device const uint*>(g_q) + ulong(row0) * ulong(row_words);
    device const uint* uq32 = reinterpret_cast<device const uint*>(u_q) + u_row_base * ulong(row_words);
    const int chunk_u2 = H >> 5;  // 32 weights = 2 uint32 words
    for (int idx = int(lane); idx < chunk_u2; idx += 32) {
      const int uoff = idx << 1;
      const int blk = idx >> 1;
      threadgroup const float* sxp = sx + (idx << 5) + idx;
      const uint2 pg = uint2(gq32[uoff], gq32[uoff + 1]);
      const uint2 pu = uint2(uq32[uoff], uq32[uoff + 1]);
      ag += dot_u2_shared_x_bf(pg, sxp) * read_moe_scale(g_sc, ulong(row0) * ulong(nb_h) + ulong(blk), p.moe_fp16_scales);
      au += dot_u2_shared_x_bf(pu, sxp) * read_moe_scale(u_sc, u_row_base * ulong(nb_h) + ulong(blk), p.moe_fp16_scales);
    }
  }
  ag = simd_sum(ag);
  au = simd_sum(au);
  if (lane == 0) {
    moe_act[ulong(slot) * ulong(moe_i) + ulong(row0)] = (ag / (1.0f + exp(-ag))) * au;
  }
}

kernel void moe_experts_down(
    device const float* moe_act [[buffer(0)]],
    device const uchar* layer_moe [[buffer(1)]],
    device const int* top_exp [[buffer(2)]],
    device const float* top_w [[buffer(3)]],
    constant StepParams& p [[buffer(4)]],
    device float* moe_down [[buffer(5)]],
    device const GpuDecodeState* st [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (p.multi_step != 0 && st->stop_reached != 0) return;
  const int row0 = int(tg_id.x) * 8 + int(simd_id);
  const int slot = int(tg_id.y);
  const int num_assign = p.S * p.moe_top_k;
  if (slot >= num_assign) return;

  const int H = p.H;
  const int moe_i = p.moe_inter;
  const int nb_i = moe_i >> 6;
  const int exp_id = top_exp[slot];
  const float w = top_w[slot];
  const bool valid = (row0 < H);

  threadgroup float sx[2112];
  device const float* xm = moe_act + ulong(slot) * ulong(moe_i);
  device const uchar* down_base = layer_moe + ulong(exp_id) * p.moe_expert_stride + p.moe_down_off;
  device const uchar* d_sc = down_base + p.moe_down_q_bytes;

  float acc = 0.0f;
  for (int k0 = 0; k0 < moe_i; k0 += 2048) {
    const int chunk = min(2048, moe_i - k0);
    const int chunk_f4 = chunk >> 2;
    device const float4* xf4 = reinterpret_cast<device const float4*>(xm + k0);
    for (int i = int(tid); i < chunk_f4; i += 256) {
      const float4 fv = xf4[i];
      const int kk = i << 2;
      const int sidx = kk + (kk >> 5);
      sx[sidx] = fv.x;
      sx[sidx + 1] = fv.y;
      sx[sidx + 2] = fv.z;
      sx[sidx + 3] = fv.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid) {
      const int blk_base = k0 >> 6;
      if (p.moe_bits == 4) {
        const int row_words = nb_i << 3;
        device const uint* dq32 = reinterpret_cast<device const uint*>(down_base) + ulong(row0) * ulong(row_words);
        const int u4_base = k0 >> 5;
        const int chunk_u4 = chunk >> 5;
        for (int idx = int(lane); idx < chunk_u4; idx += 32) {
          const int uoff = (u4_base + idx) << 2;
          const int blk = blk_base + (idx >> 1);
          const uint4 pd = uint4(dq32[uoff], dq32[uoff + 1], dq32[uoff + 2], dq32[uoff + 3]);
          acc += dot_u4_shared_x_bf(pd, sx + (idx << 5) + idx) * read_moe_scale(d_sc, ulong(row0) * ulong(nb_i) + ulong(blk), p.moe_fp16_scales);
        }
      } else {
        const int row_words = nb_i << 2;
        device const uint* dq32 = reinterpret_cast<device const uint*>(down_base) + ulong(row0) * ulong(row_words);
        const int u2_base = k0 >> 5;
        const int chunk_u2 = chunk >> 5;
        for (int idx = int(lane); idx < chunk_u2; idx += 32) {
          const int uoff = (u2_base + idx) << 1;
          const int blk = blk_base + (idx >> 1);
          const uint2 pd = uint2(dq32[uoff], dq32[uoff + 1]);
          acc += dot_u2_shared_x_bf(pd, sx + (idx << 5) + idx) * read_moe_scale(d_sc, ulong(row0) * ulong(nb_i) + ulong(blk), p.moe_fp16_scales);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (valid) {
    acc = simd_sum(acc);
    if (lane == 0) {
      moe_down[ulong(slot) * ulong(H) + ulong(row0)] = acc * w;
    }
  }
}

kernel void moe_reduce_add(
    device const float* moe_down [[buffer(0)]],
    constant StepParams& p [[buffer(1)]],
    device float* branch [[buffer(2)]],
    device const GpuDecodeState* st [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  if (p.multi_step != 0 && st->stop_reached != 0) return;
  const int idx = int(gid);
  if (idx >= p.S * p.H) return;
  const int m = idx / p.H;
  const int d = idx % p.H;
  float sum = 0.0f;
  const ulong base = ulong(m) * ulong(p.moe_top_k) * ulong(p.H) + ulong(d);
  for (int k = 0; k < p.moe_top_k; ++k) {
    sum += moe_down[base + ulong(k) * ulong(p.H)];
  }
  branch[idx] += sum;
}

kernel void gather_rows(
    device const float* src [[buffer(0)]],
    device const int* indices [[buffer(1)]],
    constant StepParams& p [[buffer(2)]],
    device float* dst [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  const int idx = int(gid);
  if (idx >= p.M_lm * p.H) return;
  const int m = idx / p.H;
  const int d = idx % p.H;
  dst[idx] = src[ulong(indices[m]) * ulong(p.H) + ulong(d)];
}

kernel void shortlist_lm_head_q4_gemv(
    device const float* hidden [[buffer(0)]],
    device const uint* lm_q4 [[buffer(1)]],
    device const float* lm_scales [[buffer(2)]],
    device const int* shortlist_ids [[buffer(3)]],
    device const uchar* pen_flags [[buffer(4)]],
    device const int* lm_slots [[buffer(5)]],
    device const int* extra_pen_ids [[buffer(6)]],
    device const int* extra_pen_offs [[buffer(7)]],
    device const int* extra_pen_cnts [[buffer(8)]],
    constant StepParams& p [[buffer(9)]],
    device float* logits [[buffer(10)]],
    device const GpuDecodeState* st [[buffer(11)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (p.multi_step != 0 && st->stop_reached != 0) return;
  const int k0_row = int(tg_id) * 16 + int(simd_id) * 2;
  const int k1_row = k0_row + 1;
  threadgroup float sx[2112];

  const bool vk0 = (k0_row < p.count);
  const bool vk1 = (k1_row < p.count);
  const int v0 = vk0 ? (p.has_shortlist ? shortlist_ids[k0_row] : k0_row) : 0;
  const int v1 = vk1 ? (p.has_shortlist ? shortlist_ids[k1_row] : k1_row) : 0;
  const int nb = p.H >> 6;
  const int total_words = nb << 3;
  device const uint* rq0 = vk0 ? (lm_q4 + ulong(v0) * ulong(total_words)) : nullptr;
  device const uint* rq1 = vk1 ? (lm_q4 + ulong(v1) * ulong(total_words)) : nullptr;
  device const float* rs0 = vk0 ? (lm_scales + ulong(v0) * ulong(nb)) : nullptr;
  device const float* rs1 = vk1 ? (lm_scales + ulong(v1) * ulong(nb)) : nullptr;

  float acc0 = 0.0f, acc1 = 0.0f;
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

    if (vk0) {
      const int u4_base = k0 >> 5;
      const int blk_base = k0 >> 6;
      const int chunk_u4 = chunk >> 5;
      for (int idx = int(lane); idx < chunk_u4; idx += 32) {
        const int uoff = (u4_base + idx) << 2;
        const int blk = blk_base + (idx >> 1);
        threadgroup const float* sxp = sx + (idx << 5) + idx;
        const uint4 p0 = uint4(rq0[uoff], rq0[uoff + 1], rq0[uoff + 2], rq0[uoff + 3]);
        if (vk1) {
          const uint4 p1 = uint4(rq1[uoff], rq1[uoff + 1], rq1[uoff + 2], rq1[uoff + 3]);
          float d0, d1;
          dot_u4_2rows_shared_x_bf(p0, p1, sxp, d0, d1);
          acc0 += d0 * rs0[blk];
          acc1 += d1 * rs1[blk];
        } else {
          acc0 += dot_u4_shared_x_bf(p0, sxp) * rs0[blk];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int slot = (p.has_slot_arrays && p.multi_step == 0) ? lm_slots[0] : 0;
  device const uchar* pf = pen_flags + ulong(slot) * ulong(p.V);
  const int ex_off = (p.has_slot_arrays && p.multi_step == 0) ? extra_pen_offs[0] : 0;
  const int ex_cnt = (p.multi_step != 0) ? 1 : (p.has_slot_arrays ? extra_pen_cnts[0] : p.S);

  auto finish = [&](bool valid, int k, int v, float acc) {
    if (!valid) return;
    float val = simd_sum(acc);
    if (lane == 0) {
      if (p.rep_penalty != 1.0f) {
        bool pen = (pf[v] != 0);
        if (!pen && ex_cnt > 0) {
          for (int j = 0; j < ex_cnt; ++j) {
            if (extra_pen_ids[ex_off + j] == v) { pen = true; break; }
          }
        }
        if (pen) val = (val > 0.0f) ? (val / p.rep_penalty) : (val * p.rep_penalty);
      }
      logits[k] = val;
    }
  };
  finish(vk0, k0_row, v0, acc0);
  finish(vk1, k1_row, v1, acc1);
}

kernel void shortlist_lm_head_q4_tiled(
    device const float* hidden [[buffer(0)]],
    device const uint* lm_q4 [[buffer(1)]],
    device const float* lm_scales [[buffer(2)]],
    device const int* shortlist_ids [[buffer(3)]],
    device const uchar* pen_flags [[buffer(4)]],
    device const int* lm_slots [[buffer(5)]],
    device const int* extra_pen_ids [[buffer(6)]],
    device const int* extra_pen_offs [[buffer(7)]],
    device const int* extra_pen_cnts [[buffer(8)]],
    constant StepParams& p [[buffer(9)]],
    device float* logits [[buffer(10)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int k = int(tg_id.x) * 8 + int(simd_id);
  const int m0 = int(tg_id.y) * 8;
  const int tile_m = min(8, p.M_lm - m0);
  if (tile_m <= 0) return;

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
    const int total_f4 = tile_m * chunk_f4;
    for (int idx = int(tid); idx < total_f4; idx += 256) {
      const int ts = (chunk_f4 == 64) ? (idx >> 6) : (idx / chunk_f4);
      const int k4 = (chunk_f4 == 64) ? (idx & 63) : (idx % chunk_f4);
      const float4 fv = *reinterpret_cast<device const float4*>(hidden + ulong(m0 + ts) * ulong(p.H) + ulong(k0 + (k4 << 2)));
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
        for (int ts = 0; ts < tile_m; ++ts) {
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
    for (int ts = 0; ts < tile_m; ++ts) {
      float val = simd_sum(acc[ts]);
      if (lane == 0) {
        const int m = m0 + ts;
        if (p.rep_penalty != 1.0f) {
          const int slot = p.has_slot_arrays ? lm_slots[m] : 0;
          device const uchar* pf = pen_flags + ulong(slot) * ulong(p.V);
          bool pen = (pf[v] != 0);
          if (!pen && p.has_slot_arrays) {
            const int ex_off = extra_pen_offs[m];
            const int ex_cnt = extra_pen_cnts[m];
            for (int j = 0; j < ex_cnt; ++j) {
              if (extra_pen_ids[ex_off + j] == v) { pen = true; break; }
            }
          } else if (!pen && !p.has_slot_arrays) {
            for (int j = 0; j <= m; ++j) {
              if (extra_pen_ids[j] == v) { pen = true; break; }
            }
          }
          if (pen) val = (val > 0.0f) ? (val / p.rep_penalty) : (val * p.rep_penalty);
        }
        logits[ulong(m) * ulong(p.count) + ulong(k)] = val;
      }
    }
  }
}

kernel void lm_head_simd32x64(
    device const float* hidden [[buffer(0)]],
    device const uint* lm_q4 [[buffer(1)]],
    device const float* lm_scales [[buffer(2)]],
    device const int* shortlist_ids [[buffer(3)]],
    device const uchar* pen_flags [[buffer(4)]],
    device const int* lm_slots [[buffer(5)]],
    device const int* extra_pen_ids [[buffer(6)]],
    device const int* extra_pen_offs [[buffer(7)]],
    device const int* extra_pen_cnts [[buffer(8)]],
    constant StepParams& p [[buffer(9)]],
    device float* logits [[buffer(10)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
  const int n0 = int(tg_id.x) * 64;
  const int m0 = int(tg_id.y) * 32;
  const int tile_m = min(32, p.M_lm - m0);
  if (tile_m <= 0 || n0 >= p.count) return;

  threadgroup union {
    struct {
      half sx[32][68];
      half sw[64][68];
    } h;
    float sc_out[32][68];
  } tg;

  const int nb = p.H >> 6;
  const int total_words = nb << 3;
  const int rn = int(tid) >> 1;   // 0..63 vocab rows
  const int rh = int(tid) & 1;    // 0..1 half-block (32 weights = 1 uint4)
  const int k_row = n0 + rn;
  const bool valid_k = (k_row < p.count);
  const int v = valid_k ? (p.has_shortlist ? shortlist_ids[k_row] : k_row) : 0;
  device const uint* row_q = valid_k ? (lm_q4 + ulong(v) * ulong(total_words)) : nullptr;
  device const float* row_s = valid_k ? (lm_scales + ulong(v) * ulong(nb)) : nullptr;

  const int sg_m = int(simd_id) >> 1;
  const int sg_n = int(simd_id) & 1;
  const int m_base = sg_m * 16;
  const int n_base = sg_n * 32;

  simdgroup_float8x8 mc00(0.0f), mc01(0.0f), mc02(0.0f), mc03(0.0f);
  simdgroup_float8x8 mc10(0.0f), mc11(0.0f), mc12(0.0f), mc13(0.0f);

  for (int blk = 0; blk < nb; ++blk) {
    const int k0 = blk << 6;
    for (int i = int(tid); i < 512; i += 128) {
      const int ts = i >> 4;
      const int kk = (i & 15) << 2;
      float4 fv = float4(0.0f);
      if (ts < tile_m) {
        fv = *reinterpret_cast<device const float4*>(hidden + ulong(m0 + ts) * ulong(p.H) + ulong(k0 + kk));
      }
      *reinterpret_cast<threadgroup half4*>(&tg.h.sx[ts][kk]) = half4(fv);
    }

    const int col_base = rh << 5;
    if (valid_k) {
      const half sc_h = half(row_s[blk]);
      const uint4 u = *reinterpret_cast<device const uint4*>(row_q + ulong(blk << 3) + ulong(rh << 2));
      const uint words[4] = {u.x, u.y, u.z, u.w};
      for (int wi = 0; wi < 4; ++wi) {
        const uint pk = words[wi];
        const half4 lo = (half4(half(int(pk & 0x0Fu)), half(int((pk >> 4) & 0x0Fu)),
                                half(int((pk >> 8) & 0x0Fu)), half(int((pk >> 12) & 0x0Fu))) - 8.0h) * sc_h;
        const half4 hi = (half4(half(int((pk >> 16) & 0x0Fu)), half(int((pk >> 20) & 0x0Fu)),
                                half(int((pk >> 24) & 0x0Fu)), half(int((pk >> 28) & 0x0Fu))) - 8.0h) * sc_h;
        *reinterpret_cast<threadgroup half4*>(&tg.h.sw[rn][col_base + wi * 8]) = lo;
        *reinterpret_cast<threadgroup half4*>(&tg.h.sw[rn][col_base + wi * 8 + 4]) = hi;
      }
    } else {
      for (int j = 0; j < 32; j += 4) {
        *reinterpret_cast<threadgroup half4*>(&tg.h.sw[rn][col_base + j]) = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tile_m > m_base) {
      const bool has_m1 = (tile_m > m_base + 8);
      for (int k_sub = 0; k_sub < 64; k_sub += 8) {
        simdgroup_half8x8 ma0, mb0, mb1, mb2, mb3;
        simdgroup_load(ma0, &tg.h.sx[m_base][k_sub], 68, ulong2(0, 0), false);
        simdgroup_load(mb0, &tg.h.sw[n_base + 0][k_sub], 68, ulong2(0, 0), true);
        simdgroup_load(mb1, &tg.h.sw[n_base + 8][k_sub], 68, ulong2(0, 0), true);
        simdgroup_load(mb2, &tg.h.sw[n_base + 16][k_sub], 68, ulong2(0, 0), true);
        simdgroup_load(mb3, &tg.h.sw[n_base + 24][k_sub], 68, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(mc00, ma0, mb0, mc00);
        simdgroup_multiply_accumulate(mc01, ma0, mb1, mc01);
        simdgroup_multiply_accumulate(mc02, ma0, mb2, mc02);
        simdgroup_multiply_accumulate(mc03, ma0, mb3, mc03);
        if (has_m1) {
          simdgroup_half8x8 ma1;
          simdgroup_load(ma1, &tg.h.sx[m_base + 8][k_sub], 68, ulong2(0, 0), false);
          simdgroup_multiply_accumulate(mc10, ma1, mb0, mc10);
          simdgroup_multiply_accumulate(mc11, ma1, mb1, mc11);
          simdgroup_multiply_accumulate(mc12, ma1, mb2, mc12);
          simdgroup_multiply_accumulate(mc13, ma1, mb3, mc13);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tile_m > m_base) {
    simdgroup_store(mc00, &tg.sc_out[m_base][n_base + 0], 68, ulong2(0, 0), false);
    simdgroup_store(mc01, &tg.sc_out[m_base][n_base + 8], 68, ulong2(0, 0), false);
    simdgroup_store(mc02, &tg.sc_out[m_base][n_base + 16], 68, ulong2(0, 0), false);
    simdgroup_store(mc03, &tg.sc_out[m_base][n_base + 24], 68, ulong2(0, 0), false);
    if (tile_m > m_base + 8) {
      simdgroup_store(mc10, &tg.sc_out[m_base + 8][n_base + 0], 68, ulong2(0, 0), false);
      simdgroup_store(mc11, &tg.sc_out[m_base + 8][n_base + 8], 68, ulong2(0, 0), false);
      simdgroup_store(mc12, &tg.sc_out[m_base + 8][n_base + 16], 68, ulong2(0, 0), false);
      simdgroup_store(mc13, &tg.sc_out[m_base + 8][n_base + 24], 68, ulong2(0, 0), false);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int out_elems = tile_m * 64;
  for (int idx = int(tid); idx < out_elems; idx += 128) {
    const int ts = idx >> 6;
    const int r = idx & 63;
    const int kr = n0 + r;
    if (kr < p.count) {
      const int m = m0 + ts;
      float val = tg.sc_out[ts][r];
      if (p.rep_penalty != 1.0f) {
        const int rv = p.has_shortlist ? shortlist_ids[kr] : kr;
        const int slot = p.has_slot_arrays ? lm_slots[m] : 0;
        device const uchar* pf = pen_flags + ulong(slot) * ulong(p.V);
        bool pen = (pf[rv] != 0);
        if (!pen && p.has_slot_arrays) {
          const int ex_off = extra_pen_offs[m];
          const int ex_cnt = extra_pen_cnts[m];
          for (int j = 0; j < ex_cnt; ++j) {
            if (extra_pen_ids[ex_off + j] == rv) { pen = true; break; }
          }
        } else if (!pen && !p.has_slot_arrays) {
          for (int j = 0; j <= m; ++j) {
            if (extra_pen_ids[j] == rv) { pen = true; break; }
          }
        }
        if (pen) val = (val > 0.0f) ? (val / p.rep_penalty) : (val * p.rep_penalty);
      }
      logits[ulong(m) * ulong(p.count) + ulong(kr)] = val;
    }
  }
}

kernel void argmax_stage1(
    device const float* logits [[buffer(0)]],
    constant StepParams& p [[buffer(1)]],
    device float* stage_vals [[buffer(2)]],
    device int* stage_keys [[buffer(3)]],
    device const GpuDecodeState* st [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (p.multi_step != 0 && st->stop_reached != 0) return;
  const int chunk_id = int(tg_id.x);
  const int s = int(tg_id.y);
  if (s >= p.M_lm || chunk_id >= p.argmax_chunks) return;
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

  for (uint st_step = 128u; st_step > 0u; st_step >>= 1) {
    if (tid < st_step) {
      const float ov = s_vals[tid + st_step];
      const int ok = s_keys[tid + st_step];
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
    device const GpuDecodeState* st [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
  if (p.multi_step != 0 && st->stop_reached != 0) return;
  const int s = int(tg_id);
  if (s >= p.M_lm) return;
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

  for (uint st_step = tg_size >> 1; st_step > 0; st_step >>= 1) {
    if (tid < st_step) {
      const float ov = s_vals[tid + st_step];
      const int ok = s_keys[tid + st_step];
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
  std::uint64_t moe_expert_stride;
  std::uint64_t moe_gu_q_bytes;
  std::uint64_t moe_gu_bytes;
  std::uint64_t moe_up_q_bytes;
  std::uint64_t moe_down_q_bytes;
  std::uint64_t moe_down_off;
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
  int argmax_chunks;
  int multi_step;
  int M_lm;
  int num_experts;
  int moe_inter;
  int moe_top_k;
  int moe_bits;
  int moe_fp16_scales;
  int moe_fused_gu;
  int norm_topk_prob;
  int has_slot_arrays;
  float eps;
  float rep_penalty;
  float routed_scaling_factor;
  int qk_norm_before_rope;
};
static_assert(sizeof(StepParamsHost) == 160, "StepParamsHost size mismatch");

struct GpuDecodeStateHost {
  int past_len;
  int cur_tok;
  int step_count;
  int stop_reached;
  int stop_count;
  int max_steps;
  int rep_enable;
  int eos_token_id;
  int out_tokens[4];
  int stop_ids[16];
};
static_assert(sizeof(GpuDecodeStateHost) == 112, "GpuDecodeStateHost size mismatch");

#pragma pack(push, 1)
struct MetalMoeHeader {
  char magic[8];
  std::uint32_t version;
  std::uint32_t numLayers;
  std::uint32_t numExperts;
  std::uint32_t hiddenSize;
  std::uint32_t moeInterSize;
  std::uint32_t bits;
  std::uint32_t groupSize;
  std::uint32_t topK;
  float routeScale;
  std::uint32_t flags;
  std::uint32_t reserved[3];
  std::uint64_t layerOffsets[64];
};
#pragma pack(pop)

struct MetalLayerSlices {
  std::uint64_t ln1 = 0, ln2 = 0, qn = 0, kn = 0;
  std::uint64_t qkv_q4 = 0, qkv_s = 0, qkv_bias = 0;
  bool has_qkv_bias = false;
  std::uint64_t o_q4 = 0, o_s = 0;
  std::uint64_t gu_q4 = 0, gu_s = 0;
  std::uint64_t d_q4 = 0, d_s = 0;
  int inter = 0;
  bool is_moe = false;
  std::uint64_t router_w = 0, router_bias = 0;
  id<MTLBuffer> moe_buf = nil;
  std::uint64_t moe_off = 0;
};

struct MetalPrefixEntry {
  std::uint64_t hash = 0;
  std::vector<std::int32_t> prefixIds;
  std::vector<id<MTLBuffer>> keys;
  std::vector<id<MTLBuffer>> values;
};

inline std::size_t alignUp64(std::size_t v) noexcept { return (v + 63) & ~std::size_t(63); }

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

    pso_prep_step_ = makePso("prep_decode_step");
    pso_finish_step_ = makePso("finish_decode_step");
    pso_gather_ = makePso("gather_emb_q4");
    pso_rmsnorm_ = makePso("rmsnorm");
    pso_skip_rmsnorm_ = makePso("skip_rmsnorm");
    pso_q4_gemv_ = makePso("q4_gemv_shared_x");
    pso_q4_gemm_ = makePso("q4_gemm_tiled_s8");
    pso_q4_simd_ = makePso("q4_gemm_simd16x32");
    pso_q4_simd32_ = makePso("q4_gemm_simd32x64");
    pso_rope_ = makePso("hunyuan_rope_qk_norm");
    pso_write_kv_ = makePso("write_kv_cache_f16");
    pso_gqa_ = makePso("gqa_attention_f16");
    pso_swiglu_ = makePso("swiglu_kernel");
    pso_moe_router_ = makePso("moe_router_topk");
    pso_moe_gu_ = makePso("moe_experts_gate_up_swiglu");
    pso_moe_down_ = makePso("moe_experts_down");
    pso_moe_reduce_ = makePso("moe_reduce_add");
    pso_gather_rows_ = makePso("gather_rows");
    pso_lm_head_gemv_ = makePso("shortlist_lm_head_q4_gemv");
    pso_lm_head_tiled_ = makePso("shortlist_lm_head_q4_tiled");
    pso_lm_head_simd32_ = makePso("lm_head_simd32x64");
    pso_argmax_s1_ = makePso("argmax_stage1");
    pso_argmax_s2_ = makePso("argmax_stage2");

    const std::string dir = resolveModelDir(modelDir);
    manifest_ = loadManifest(dir);
    cfg_ = manifest_.config;
    const bool moe_arch = isMoeArch(cfg_.arch) || cfg_.numExperts > 0;
    if (cfg_.arch != "hunyuan-dense" && !moe_arch) {
      throw std::runtime_error("metal_llm unsupported arch=" + cfg_.arch);
    }
    mapped_.open(dir + "/model.onnx.data");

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

    if (moe_arch && std::filesystem::exists(dir + "/experts.mtran.bin")) {
      moe_mapped_.open(dir + "/experts.mtran.bin");
      if (moe_mapped_.size() < sizeof(MetalMoeHeader)) throw std::runtime_error("Invalid experts.mtran.bin size");
      std::memcpy(&moe_hdr_, moe_mapped_.data(), sizeof(MetalMoeHeader));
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
        moe_gu_q_bytes_ = 2 * static_cast<std::size_t>(moe_hdr_.moeInterSize) * nb_h * bpb;
        moe_gu_bytes_ = moe_gu_q_bytes_ + 2 * static_cast<std::size_t>(moe_hdr_.moeInterSize) * nb_h * sc_bytes;
        moe_up_q_bytes_ = 0;
        moe_up_bytes_ = 0;
      } else {
        moe_gu_q_bytes_ = static_cast<std::size_t>(moe_hdr_.moeInterSize) * nb_h * bpb;
        moe_gu_bytes_ = moe_gu_q_bytes_ + static_cast<std::size_t>(moe_hdr_.moeInterSize) * nb_h * sc_bytes;
        moe_up_q_bytes_ = moe_gu_q_bytes_;
        moe_up_bytes_ = moe_gu_bytes_;
      }
      moe_down_q_bytes_ = static_cast<std::size_t>(moe_hdr_.hiddenSize) * nb_i * bpb;
      moe_down_bytes_ = moe_down_q_bytes_ + static_cast<std::size_t>(moe_hdr_.hiddenSize) * nb_i * sc_bytes;
      moe_expert_stride_ = alignUp64(moe_gu_bytes_ + moe_up_bytes_ + moe_down_bytes_);
      moe_layer_bytes_ = static_cast<std::size_t>(moe_hdr_.numExperts) * moe_expert_stride_;
      has_moe_ = true;

      const NSUInteger max_buf_len = [device_ maxBufferLength];
      if (moe_mapped_.size() <= max_buf_len) {
        const std::size_t moe_align = page_sz > 0
            ? ((moe_mapped_.size() + static_cast<std::size_t>(page_sz) - 1) & ~(static_cast<std::size_t>(page_sz) - 1))
            : moe_mapped_.size();
        moe_single_buf_ = [device_ newBufferWithBytesNoCopy:const_cast<std::uint8_t*>(moe_mapped_.data())
                                                     length:moe_align
                                                    options:MTLResourceStorageModeShared
                                                deallocator:nil];
      }
    }

    auto getOffset = [&](const std::string& name) -> std::uint64_t {
      auto it = manifest_.tensors.find(name);
      if (it == manifest_.tensors.end()) throw std::runtime_error("Missing tensor in manifest: " + name);
      (void)mapped_.slicePtr(it->second, name);
      return it->second.offset;
    };
    auto getOptOffset = [&](const std::string& name, std::uint64_t& out_off) -> bool {
      auto it = manifest_.tensors.find(name);
      if (it == manifest_.tensors.end()) return false;
      (void)mapped_.slicePtr(it->second, name);
      out_off = it->second.offset;
      return true;
    };

    off_emb_q4_ = getOffset("emb_q4");
    off_emb_s_ = getOffset("emb_scales");
    off_cos_ = getOffset("cos_cache");
    off_sin_ = getOffset("sin_cache");
    off_final_ln_ = getOffset("final_ln");
    off_lm_q4_ = getOffset("lm_head_q4");
    off_lm_s_ = getOffset("lm_head_scales");

    max_inter_ = cfg_.intermediateSize;
    layers_.resize(cfg_.numHiddenLayers);
    for (int i = 0; i < cfg_.numHiddenLayers; ++i) {
      const std::string p = "l" + std::to_string(i) + "_";
      auto& ly = layers_[i];
      ly.ln1 = getOffset(p + "ln1");
      ly.ln2 = getOffset(p + "ln2");
      ly.qn = getOffset(p + "qn");
      ly.kn = getOffset(p + "kn");
      ly.qkv_q4 = getOffset(p + "qkv_q4");
      ly.qkv_s = getOffset(p + "qkv_scales");
      ly.has_qkv_bias = getOptOffset(p + "qkv_bias", ly.qkv_bias);
      ly.o_q4 = getOffset(p + "o_q4");
      ly.o_s = getOffset(p + "o_scales");
      ly.gu_q4 = getOffset(p + "gu_q4");
      ly.gu_s = getOffset(p + "gu_scales");
      ly.d_q4 = getOffset(p + "d_q4");
      ly.d_s = getOffset(p + "d_scales");

      const auto& gu_ts = manifest_.tensors.at(p + "gu_q4");
      ly.inter = (gu_ts.dims.size() >= 1 && gu_ts.dims[0] >= 2) ? static_cast<int>(gu_ts.dims[0] / 2) : cfg_.intermediateSize;
      max_inter_ = std::max(max_inter_, ly.inter);

      if (has_moe_ && i >= cfg_.firstMoeLayer &&
          static_cast<std::uint32_t>(i) < moe_hdr_.numLayers && moe_hdr_.layerOffsets[i] != 0) {
        if (getOptOffset(p + "router_w", ly.router_w)) {
          ly.is_moe = true;
          getOptOffset(p + "router_bias", ly.router_bias);
          if (moe_single_buf_) {
            ly.moe_buf = moe_single_buf_;
            ly.moe_off = moe_hdr_.layerOffsets[i];
          } else {
            const std::uint8_t* lptr = moe_mapped_.data() + moe_hdr_.layerOffsets[i];
            const std::size_t pg = page_sz > 0 ? static_cast<std::size_t>(page_sz) : 4096;
            const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(lptr);
            const std::uintptr_t aligned_addr = addr & ~(pg - 1);
            const std::size_t delta = static_cast<std::size_t>(addr - aligned_addr);
            const std::size_t aligned_sz = ((moe_layer_bytes_ + delta + pg - 1) & ~(pg - 1));
            ly.moe_buf = [device_ newBufferWithBytesNoCopy:reinterpret_cast<void*>(aligned_addr)
                                                    length:aligned_sz
                                                   options:MTLResourceStorageModeShared
                                               deallocator:nil];
            ly.moe_off = delta;
            if (!ly.moe_buf) {
              ly.moe_buf = [device_ newBufferWithBytes:lptr length:moe_layer_bytes_ options:MTLResourceStorageModeShared];
              ly.moe_off = 0;
            }
          }
        }
      }
    }

    max_seq_ = std::min(std::max(cfg_.maxPositionEmbeddings, 2048), 8192);
    dummy_buf_ = [device_ newBufferWithLength:64 options:MTLResourceStorageModeShared];
    dec_state_buf_ = [device_ newBufferWithLength:sizeof(GpuDecodeStateHost) options:MTLResourceStorageModeShared];
    std::memset([dec_state_buf_ contents], 0, sizeof(GpuDecodeStateHost));
    ensureKvSlots(1, 256);
    ensurePenFlagsSlots(1);
    ensureScratch(16, 16, 0);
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
    int max_needed_seq = 0;
    std::size_t sum_suffix = 0;
    for (std::size_t i = 0; i < B; ++i) {
      sum_suffix += eff_suffixes[i].size();
      max_needed_seq = std::max(max_needed_seq, static_cast<int>(eff_prefix.size() + eff_suffixes[i].size() + req.items[i].maxNewTokens + spec_k_max + 16));
    }
    if (max_needed_seq > max_seq_) throw std::runtime_error("Prompt + generation exceeds allocated Metal max_seq");

    ensureKvSlots(B, max_needed_seq);
    const bool do_rep = (req.repetitionPenalty != 1.0f);
    ensurePenFlagsSlots(do_rep ? B : 1);
    auto* pen_host = static_cast<std::uint8_t*>([pen_flags_buf_ contents]);
    if (do_rep) {
      std::memset(pen_host, 0, B * static_cast<std::size_t>(cfg_.vocabSize));
    }

    int count = cfg_.vocabSize;
    bool has_shortlist = false;
    if (!req.shortlistIds.empty()) {
      ensureShortlistCap(req.shortlistIds.size());
      std::memcpy([shortlist_buf_ contents], req.shortlistIds.data(), req.shortlistIds.size() * sizeof(std::int32_t));
      has_shortlist = true;
      count = static_cast<int>(req.shortlistIds.size());
    }
    const std::size_t max_step_m = std::max({eff_prefix.size(), sum_suffix, B * (1 + spec_k_max), std::size_t(16)});
    ensureScratch(max_step_m, std::max(B * (1 + spec_k_max), std::size_t(16)), count);

    std::unordered_set<std::int32_t> stop_set(req.stopIds.begin(), req.stopIds.end());
    auto is_stop = [&](std::int32_t tok) { return tok == req.eosTokenId || stop_set.count(tok) != 0; };

    const auto t0 = std::chrono::steady_clock::now();
    int prefix_len = 0;

    if (!eff_prefix.empty()) {
      prefix_len = static_cast<int>(eff_prefix.size());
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
        const std::size_t kv_slot_stride = static_cast<std::size_t>(cfg_.numKeyValueHeads) * kv_seq_cap_ * cfg_.headDim;
        for (int l = 0; l < cfg_.numHiddenLayers; ++l) {
          const std::uint16_t* sk = static_cast<const std::uint16_t*>([hit->keys[l] contents]);
          const std::uint16_t* sv = static_cast<const std::uint16_t*>([hit->values[l] contents]);
          std::uint16_t* dk_base = static_cast<std::uint16_t*>([k_caches_[l] contents]);
          std::uint16_t* dv_base = static_cast<std::uint16_t*>([v_caches_[l] contents]);
          for (std::size_t s = 0; s < B; ++s) {
            std::uint16_t* dk = dk_base + s * kv_slot_stride;
            std::uint16_t* dv = dv_base + s * kv_slot_stride;
            for (int kvh = 0; kvh < cfg_.numKeyValueHeads; ++kvh) {
              std::memcpy(dk + static_cast<std::size_t>(kvh) * kv_seq_cap_ * cfg_.headDim,
                          sk + static_cast<std::size_t>(kvh) * prefix_len * cfg_.headDim,
                          prefix_len * cfg_.headDim * sizeof(std::uint16_t));
              std::memcpy(dv + static_cast<std::size_t>(kvh) * kv_seq_cap_ * cfg_.headDim,
                          sv + static_cast<std::size_t>(kvh) * prefix_len * cfg_.headDim,
                          prefix_len * cfg_.headDim * sizeof(std::uint16_t));
            }
          }
        }
      } else {
        std::vector<std::int32_t> pos_buf(prefix_len);
        std::vector<int> slot_buf(prefix_len, 0);
        std::vector<int> wpos_buf(prefix_len);
        for (int i = 0; i < prefix_len; ++i) { pos_buf[i] = i; wpos_buf[i] = i; }
        forwardTokens(eff_prefix.data(), pos_buf.data(), slot_buf.data(), wpos_buf.data(), prefix_len,
                      nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                      has_shortlist, count, req.repetitionPenalty, nullptr);
        forward_calls++;

        MetalPrefixEntry entry;
        entry.hash = h;
        entry.prefixIds = eff_prefix;
        entry.keys.resize(cfg_.numHiddenLayers);
        entry.values.resize(cfg_.numHiddenLayers);
        const std::size_t slice_elems = static_cast<std::size_t>(cfg_.numKeyValueHeads) * prefix_len * cfg_.headDim;
        const std::size_t kv_slot_stride = static_cast<std::size_t>(cfg_.numKeyValueHeads) * kv_seq_cap_ * cfg_.headDim;
        for (int l = 0; l < cfg_.numHiddenLayers; ++l) {
          entry.keys[l] = [device_ newBufferWithLength:slice_elems * sizeof(std::uint16_t) options:MTLResourceStorageModeShared];
          entry.values[l] = [device_ newBufferWithLength:slice_elems * sizeof(std::uint16_t) options:MTLResourceStorageModeShared];
          const std::uint16_t* sk = static_cast<const std::uint16_t*>([k_caches_[l] contents]);
          const std::uint16_t* sv = static_cast<const std::uint16_t*>([v_caches_[l] contents]);
          std::uint16_t* ek = static_cast<std::uint16_t*>([entry.keys[l] contents]);
          std::uint16_t* ev = static_cast<std::uint16_t*>([entry.values[l] contents]);
          for (int kvh = 0; kvh < cfg_.numKeyValueHeads; ++kvh) {
            std::memcpy(ek + static_cast<std::size_t>(kvh) * prefix_len * cfg_.headDim,
                        sk + static_cast<std::size_t>(kvh) * kv_seq_cap_ * cfg_.headDim,
                        prefix_len * cfg_.headDim * sizeof(std::uint16_t));
            std::memcpy(ev + static_cast<std::size_t>(kvh) * prefix_len * cfg_.headDim,
                        sv + static_cast<std::size_t>(kvh) * kv_seq_cap_ * cfg_.headDim,
                        prefix_len * cfg_.headDim * sizeof(std::uint16_t));
          }
          std::uint16_t* dk_base = static_cast<std::uint16_t*>([k_caches_[l] contents]);
          std::uint16_t* dv_base = static_cast<std::uint16_t*>([v_caches_[l] contents]);
          for (std::size_t s = 1; s < B; ++s) {
            std::uint16_t* dk = dk_base + s * kv_slot_stride;
            std::uint16_t* dv = dv_base + s * kv_slot_stride;
            for (int kvh = 0; kvh < cfg_.numKeyValueHeads; ++kvh) {
              std::memcpy(dk + static_cast<std::size_t>(kvh) * kv_seq_cap_ * cfg_.headDim,
                          sk + static_cast<std::size_t>(kvh) * kv_seq_cap_ * cfg_.headDim,
                          prefix_len * cfg_.headDim * sizeof(std::uint16_t));
              std::memcpy(dv + static_cast<std::size_t>(kvh) * kv_seq_cap_ * cfg_.headDim,
                          sv + static_cast<std::size_t>(kvh) * kv_seq_cap_ * cfg_.headDim,
                          prefix_len * cfg_.headDim * sizeof(std::uint16_t));
            }
          }
        }
        if (prefix_lru_.size() >= 16) prefix_lru_.pop_back();
        prefix_lru_.push_front(std::move(entry));
      }
      if (do_rep) {
        for (std::size_t s = 0; s < B; ++s) {
          std::uint8_t* pf = pen_host + s * static_cast<std::size_t>(cfg_.vocabSize);
          for (std::int32_t tok : eff_prefix) if (tok >= 0 && tok < cfg_.vocabSize) pf[tok] = 1;
        }
      }
    }

    // Packed batched suffix prefill.
    std::vector<int> past_lens(B, prefix_len);
    std::vector<std::int32_t> pack_toks;
    std::vector<std::int32_t> pack_pos;
    std::vector<int> pack_slots;
    std::vector<int> pack_wpos;
    std::vector<int> lm_indices(B);
    std::vector<int> lm_slots(B);
    std::vector<int> ex_offs(B);
    std::vector<int> ex_cnts(B);
    pack_toks.reserve(sum_suffix);
    pack_pos.reserve(sum_suffix);
    pack_slots.reserve(sum_suffix);
    pack_wpos.reserve(sum_suffix);

    for (std::size_t s = 0; s < B; ++s) {
      const int off = static_cast<int>(pack_toks.size());
      const int slen = static_cast<int>(eff_suffixes[s].size());
      for (int i = 0; i < slen; ++i) {
        pack_toks.push_back(eff_suffixes[s][i]);
        pack_pos.push_back(prefix_len + i);
        pack_slots.push_back(static_cast<int>(s));
        pack_wpos.push_back(prefix_len + i);
      }
      lm_indices[s] = off + slen - 1;
      lm_slots[s] = static_cast<int>(s);
      ex_offs[s] = off;
      ex_cnts[s] = slen;
      past_lens[s] += slen;
    }

    std::vector<std::int32_t> cur_toks(B, 0);
    forwardTokens(pack_toks.data(), pack_pos.data(), pack_slots.data(), pack_wpos.data(), static_cast<int>(pack_toks.size()),
                  lm_indices.data(), lm_slots.data(), pack_toks.data(), ex_offs.data(), ex_cnts.data(), static_cast<int>(B),
                  has_shortlist, count, req.repetitionPenalty, cur_toks.data());
    forward_calls++;
    if (do_rep) {
      for (std::size_t s = 0; s < B; ++s) {
        std::uint8_t* pf = pen_host + s * static_cast<std::size_t>(cfg_.vocabSize);
        for (std::int32_t tok : eff_suffixes[s]) if (tok >= 0 && tok < cfg_.vocabSize) pf[tok] = 1;
      }
    }

    const auto t_prefill = std::chrono::steady_clock::now();
    prefill_ms = std::chrono::duration<float, std::milli>(t_prefill - t0).count();

    // Multi-step fast path for B == 1 when no draft tokens & !ngramSpeculative & !has_moe_ (or any layer!).
    std::vector<DraftSubsequenceMatcher> matchers(B);
    for (std::size_t s = 0; s < B; ++s) {
      if (!req.items[s].draftIds.empty()) matchers[s].reset(req.items[s].draftIds);
    }

    if (B == 1 && !req.ngramSpeculative && req.items[0].draftIds.empty() && req.items[0].maxNewTokens > 0) {
      std::int32_t cur_tok = cur_toks[0];
      int past_len = past_lens[0];
      while (!is_stop(cur_tok) && batch_out[0].size() < req.items[0].maxNewTokens) {
        batch_out[0].push_back(cur_tok);
        if (batch_out[0].size() >= req.items[0].maxNewTokens) break;
        const int rem = static_cast<int>(req.items[0].maxNewTokens - batch_out[0].size());
        const int steps = std::min(4, rem);
        const int produced = forwardMultiStepB1(cur_tok, past_len, steps, req.eosTokenId, req.stopIds,
                                                has_shortlist, count, req.repetitionPenalty);
        forward_calls += static_cast<std::uint32_t>(produced);
        const auto* st_host = static_cast<const GpuDecodeStateHost*>([dec_state_buf_ contents]);
        bool stopped = false;
        for (int k = 0; k < produced - 1; ++k) {
          const std::int32_t tk = st_host->out_tokens[k];
          if (is_stop(tk) || batch_out[0].size() >= req.items[0].maxNewTokens) { stopped = true; break; }
          batch_out[0].push_back(tk);
        }
        if (stopped || produced == 0 || batch_out[0].size() >= req.items[0].maxNewTokens) break;
        cur_tok = st_host->out_tokens[produced - 1];
        past_len = st_host->past_len;
      }
      const auto t_end = std::chrono::steady_clock::now();
      decode_ms = std::chrono::duration<float, std::milli>(t_end - t_prefill).count();
      return;
    }

    std::vector<std::size_t> active_slots;
    active_slots.reserve(B);
    for (std::size_t s = 0; s < B; ++s) {
      if (!is_stop(cur_toks[s]) && batch_out[s].size() < req.items[s].maxNewTokens) active_slots.push_back(s);
    }

    std::vector<std::vector<std::int32_t>> slot_drafts(B);
    std::vector<bool> slot_from_bergamot(B, false);
    std::vector<int> slot_off(B, 0);
    std::vector<int> slot_len(B, 0);
    std::vector<std::int32_t> step_toks, step_pos, step_next;
    std::vector<int> step_slots, step_wpos, step_lm_idx, step_lm_slots, step_ex_offs, step_ex_cnts;

    while (!active_slots.empty()) {
      step_toks.clear();
      step_pos.clear();
      step_slots.clear();
      step_wpos.clear();
      step_lm_idx.clear();
      step_lm_slots.clear();
      step_ex_offs.clear();
      step_ex_cnts.clear();

      std::vector<std::size_t> run_slots;
      run_slots.reserve(active_slots.size());
      for (std::size_t s : active_slots) {
        batch_out[s].push_back(cur_toks[s]);
        if (batch_out[s].size() >= req.items[s].maxNewTokens) continue;
        run_slots.push_back(s);

        const std::size_t rem = req.items[s].maxNewTokens - batch_out[s].size();
        const std::size_t k_budget = std::min(spec_k_max, rem);
        slot_drafts[s].clear();
        slot_from_bergamot[s] = false;
        if (k_budget > 0 && !req.items[s].draftIds.empty()) {
          const bool has_prev = batch_out[s].size() >= 2;
          const std::int32_t prev_tok = has_prev ? batch_out[s][batch_out[s].size() - 2] : 0;
          slot_from_bergamot[s] = matchers[s].propose(prev_tok, has_prev, cur_toks[s], k_budget, is_stop, slot_drafts[s]);
        }
        if (slot_drafts[s].empty() && k_budget > 0 && req.ngramSpeculative) {
          findNgramDraft32(eff_suffixes[s], batch_out[s], k_budget, req.eosTokenId, stop_set, slot_drafts[s]);
        }

        const int K = static_cast<int>(slot_drafts[s].size());
        slot_off[s] = static_cast<int>(step_toks.size());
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
      if (run_slots.empty()) break;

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
                    M_step, has_shortlist, count, req.repetitionPenalty, step_next.data());
      forward_calls++;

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
          std::uint8_t* pf = pen_host + s * static_cast<std::size_t>(cfg_.vocabSize);
          for (int i = 0; i < 1 + accepted; ++i) {
            const std::int32_t tok = step_toks[off + i];
            if (tok >= 0 && tok < cfg_.vocabSize) pf[tok] = 1;
          }
        }
        for (int i = 0; i < accepted; ++i) batch_out[s].push_back(slot_drafts[s][i]);
        accepted_drafts += static_cast<std::uint32_t>(accepted);
        if (slot_from_bergamot[s]) matchers[s].advance(static_cast<std::size_t>(accepted));
        cur_toks[s] = bonus_tok;
        if (!is_stop(bonus_tok) && batch_out[s].size() < req.items[s].maxNewTokens) active_slots.push_back(s);
      }
    }

    const auto t_end = std::chrono::steady_clock::now();
    decode_ms = std::chrono::duration<float, std::milli>(t_end - t_prefill).count();
  }

 private:
  void ensureKvSlots(std::size_t num_slots, int needed_seq) {
    const int target_seq = std::min(max_seq_, std::max(256, ((needed_seq + 255) / 256) * 256));
    if (num_slots <= kv_slot_cap_ && target_seq <= kv_seq_cap_) return;
    const std::size_t new_slots = std::max(num_slots, kv_slot_cap_);
    const int new_seq = std::max(target_seq, kv_seq_cap_);
    const int L = cfg_.numHiddenLayers;
    const std::size_t new_bytes = new_slots * static_cast<std::size_t>(cfg_.numKeyValueHeads) * new_seq * cfg_.headDim * sizeof(std::uint16_t);
    if (k_caches_.empty()) {
      k_caches_.resize(L);
      v_caches_.resize(L);
    }
    for (int l = 0; l < L; ++l) {
      id<MTLBuffer> nk = [device_ newBufferWithLength:new_bytes options:MTLResourceStorageModeShared];
      id<MTLBuffer> nv = [device_ newBufferWithLength:new_bytes options:MTLResourceStorageModeShared];
      if (!nk || !nv) throw std::runtime_error("Metal out of memory allocating FP16 KV cache");
      if (kv_slot_cap_ > 0 && kv_seq_cap_ > 0) {
        const std::uint16_t* ok = static_cast<const std::uint16_t*>([k_caches_[l] contents]);
        const std::uint16_t* ov = static_cast<const std::uint16_t*>([v_caches_[l] contents]);
        std::uint16_t* dk = static_cast<std::uint16_t*>([nk contents]);
        std::uint16_t* dv = static_cast<std::uint16_t*>([nv contents]);
        for (std::size_t s = 0; s < kv_slot_cap_; ++s) {
          for (int h = 0; h < cfg_.numKeyValueHeads; ++h) {
            const std::size_t src_off = (s * cfg_.numKeyValueHeads + h) * kv_seq_cap_ * cfg_.headDim;
            const std::size_t dst_off = (s * cfg_.numKeyValueHeads + h) * new_seq * cfg_.headDim;
            std::memcpy(dk + dst_off, ok + src_off, kv_seq_cap_ * cfg_.headDim * sizeof(std::uint16_t));
            std::memcpy(dv + dst_off, ov + src_off, kv_seq_cap_ * cfg_.headDim * sizeof(std::uint16_t));
          }
        }
      }
      k_caches_[l] = nk;
      v_caches_[l] = nv;
    }
    kv_slot_cap_ = new_slots;
    kv_seq_cap_ = new_seq;
  }

  void ensurePenFlagsSlots(std::size_t num_slots) {
    if (num_slots <= pen_flags_cap_) return;
    pen_flags_buf_ = [device_ newBufferWithLength:num_slots * static_cast<std::size_t>(cfg_.vocabSize) options:MTLResourceStorageModeShared];
    std::memset([pen_flags_buf_ contents], 0, num_slots * static_cast<std::size_t>(cfg_.vocabSize));
    pen_flags_cap_ = num_slots;
  }

  void ensureShortlistCap(std::size_t n) {
    if (n <= shortlist_cap_) return;
    shortlist_buf_ = [device_ newBufferWithLength:n * sizeof(std::int32_t) options:MTLResourceStorageModeShared];
    shortlist_cap_ = n;
  }

  void ensureExtraPenCap(std::size_t n) {
    if (n <= extra_pen_cap_) return;
    extra_pen_ids_buf_ = [device_ newBufferWithLength:n * sizeof(std::int32_t) options:MTLResourceStorageModeShared];
    extra_pen_cap_ = n;
  }

  void ensureScratch(std::size_t S, std::size_t M_lm, int count = 0) {
    if (S > scratch_s_) {
      const std::size_t new_s = std::max<std::size_t>(S, 16);
      const int H = cfg_.hiddenSize;
      const int q_dim = cfg_.numAttentionHeads * cfg_.headDim;
      const int kv_dim = cfg_.numKeyValueHeads * cfg_.headDim;
      auto mk = [&](std::size_t bytes) {
        return [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
      };
      in_ids_buf_ = mk(new_s * sizeof(std::int32_t));
      pos_ids_buf_ = mk(new_s * sizeof(std::int32_t));
      slot_ids_buf_ = mk(new_s * sizeof(int));
      kv_wpos_buf_ = mk(new_s * sizeof(int));
      hidden_buf_ = mk(new_s * H * sizeof(float));
      normed_buf_ = mk(new_s * H * sizeof(float));
      qkv_buf_ = mk(new_s * (q_dim + 2 * kv_dim) * sizeof(float));
      q_buf_ = mk(new_s * q_dim * sizeof(float));
      k_buf_ = mk(new_s * kv_dim * sizeof(float));
      v_buf_ = mk(new_s * kv_dim * sizeof(float));
      attn_buf_ = mk(new_s * q_dim * sizeof(float));
      branch_buf_ = mk(new_s * H * sizeof(float));
      gu_buf_ = mk(new_s * 2 * max_inter_ * sizeof(float));
      act_buf_ = mk(new_s * max_inter_ * sizeof(float));
      if (has_moe_) {
        const int top_k = std::max(1, cfg_.numExpertsPerTok > 0 ? cfg_.numExpertsPerTok : static_cast<int>(moe_hdr_.topK));
        const int max_assign = static_cast<int>(new_s) * top_k;
        moe_top_exp_buf_ = mk(max_assign * sizeof(int));
        moe_top_w_buf_ = mk(max_assign * sizeof(float));
        moe_act_buf_ = mk(static_cast<std::size_t>(max_assign) * moe_hdr_.moeInterSize * sizeof(float));
        moe_down_buf_ = mk(static_cast<std::size_t>(max_assign) * H * sizeof(float));
      }
      scratch_s_ = new_s;
    }
    if (M_lm > scratch_lm_) {
      const std::size_t new_lm = std::max<std::size_t>(M_lm, 16);
      auto mk = [&](std::size_t bytes) {
        return [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
      };
      lm_indices_buf_ = mk(new_lm * sizeof(int));
      lm_slots_buf_ = mk(new_lm * sizeof(int));
      extra_pen_offs_buf_ = mk(new_lm * sizeof(int));
      extra_pen_cnts_buf_ = mk(new_lm * sizeof(int));
      lm_hidden_buf_ = mk(new_lm * cfg_.hiddenSize * sizeof(float));
      next_tokens_buf_ = mk(new_lm * sizeof(std::int32_t));
      argmax_vals_buf_ = mk(new_lm * 128 * sizeof(float));
      argmax_idx_buf_ = mk(new_lm * 128 * sizeof(int));
      scratch_lm_ = new_lm;
      logits_cap_ = 0;
    }
    const std::size_t need_logits = scratch_lm_ * static_cast<std::size_t>(std::max(count, cfg_.vocabSize));
    if (need_logits > logits_cap_) {
      logits_buf_ = [device_ newBufferWithLength:need_logits * sizeof(float) options:MTLResourceStorageModeShared];
      logits_cap_ = need_logits;
    }
  }

  StepParamsHost makeBaseParams(int M, int M_lm, bool has_shortlist, int count, float rep_penalty, int multi_step, bool has_slot_arrays) {
    StepParamsHost sp{};
    sp.moe_expert_stride = moe_expert_stride_;
    sp.moe_gu_q_bytes = moe_gu_q_bytes_;
    sp.moe_gu_bytes = moe_gu_bytes_;
    sp.moe_up_q_bytes = moe_up_q_bytes_;
    sp.moe_down_q_bytes = moe_down_q_bytes_;
    sp.moe_down_off = moe_gu_bytes_ + moe_up_bytes_;
    sp.S = M;
    sp.H = cfg_.hiddenSize;
    sp.V = cfg_.vocabSize;
    sp.num_q_heads = cfg_.numAttentionHeads;
    sp.num_kv_heads = cfg_.numKeyValueHeads;
    sp.head_dim = cfg_.headDim;
    sp.max_seq = kv_seq_cap_;
    sp.count = count;
    sp.has_shortlist = has_shortlist ? 1 : 0;
    sp.argmax_chunks = std::min(128, std::max(1, (count + 255) / 256));
    sp.multi_step = multi_step;
    sp.M_lm = M_lm;
    if (has_moe_) {
      sp.num_experts = static_cast<int>(moe_hdr_.numExperts);
      sp.moe_inter = static_cast<int>(moe_hdr_.moeInterSize);
      sp.moe_top_k = std::max(1, cfg_.numExpertsPerTok > 0 ? cfg_.numExpertsPerTok : static_cast<int>(moe_hdr_.topK));
      sp.moe_bits = static_cast<int>(moe_hdr_.bits);
      sp.moe_fp16_scales = moe_fp16_scales_ ? 1 : 0;
      sp.moe_fused_gu = moe_fused_gu_ ? 1 : 0;
      sp.norm_topk_prob = 1;
      sp.routed_scaling_factor = cfg_.routerScalingFactor > 0.0f ? cfg_.routerScalingFactor : moe_hdr_.routeScale;
    }
    sp.has_slot_arrays = has_slot_arrays ? 1 : 0;
    sp.eps = cfg_.rmsNormEps;
    sp.rep_penalty = rep_penalty;
    sp.qk_norm_before_rope = cfg_.qkNormBeforeRope ? 1 : 0;
    return sp;
  }

  void encodeTransformerPass(id<MTLComputeCommandEncoder> enc, StepParamsHost& sp, int M) {
    const int H = cfg_.hiddenSize;
    const int q_dim = cfg_.numAttentionHeads * cfg_.headDim;
    const int kv_dim = cfg_.numKeyValueHeads * cfg_.headDim;
    const int qkv_dim = q_dim + 2 * kv_dim;

    // 1. Gather embedding Q4.
    [enc setComputePipelineState:pso_gather_];
    [enc setBuffer:weights_buf_ offset:off_emb_q4_ atIndex:0];
    [enc setBuffer:weights_buf_ offset:off_emb_s_ atIndex:1];
    [enc setBuffer:in_ids_buf_ offset:0 atIndex:2];
    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
    [enc setBuffer:hidden_buf_ offset:0 atIndex:4];
    [enc setBuffer:dec_state_buf_ offset:0 atIndex:5];
    [enc dispatchThreads:MTLSizeMake(H, M, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256, H), 1, 1)];

    // 2. Layer 0 input norm.
    [enc setComputePipelineState:pso_rmsnorm_];
    [enc setBuffer:hidden_buf_ offset:0 atIndex:0];
    [enc setBuffer:weights_buf_ offset:layers_[0].ln1 atIndex:1];
    [enc setBytes:&sp length:sizeof(sp) atIndex:2];
    [enc setBuffer:normed_buf_ offset:0 atIndex:3];
    [enc setBuffer:dec_state_buf_ offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    auto encodeQ4 = [&](id<MTLBuffer> xbuf, std::uint64_t wq_off, std::uint64_t ws_off,
                        id<MTLBuffer> bias_buf, std::uint64_t bias_off, int has_bias,
                        int N, int K, id<MTLBuffer> outbuf) {
      sp.N = N;
      sp.K = K;
      sp.has_bias = has_bias;
      if (M == 1) {
        [enc setComputePipelineState:pso_q4_gemv_];
      } else if (M >= 17) {
        [enc setComputePipelineState:pso_q4_simd32_];
      } else if (M >= 8) {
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
      if (M == 1) {
        [enc setBuffer:dec_state_buf_ offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((N + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      } else if (M >= 17) {
        [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      } else if (M >= 8) {
        [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, (M + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      } else {
        [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, (M + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
    };

    for (int l = 0; l < cfg_.numHiddenLayers; ++l) {
      const auto& ly = layers_[l];
      const int inter = ly.inter;

      encodeQ4(normed_buf_, ly.qkv_q4, ly.qkv_s,
               (ly.has_qkv_bias ? weights_buf_ : dummy_buf_),
               (ly.has_qkv_bias ? ly.qkv_bias : 0),
               (ly.has_qkv_bias ? 1 : 0), qkv_dim, H, qkv_buf_);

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
      [enc setBuffer:dec_state_buf_ offset:0 atIndex:10];
      [enc dispatchThreadgroups:MTLSizeMake(total_heads, M, 1) threadsPerThreadgroup:MTLSizeMake(rope_threads, 1, 1)];

      [enc setComputePipelineState:pso_write_kv_];
      [enc setBuffer:k_buf_ offset:0 atIndex:0];
      [enc setBuffer:v_buf_ offset:0 atIndex:1];
      [enc setBuffer:slot_ids_buf_ offset:0 atIndex:2];
      [enc setBuffer:kv_wpos_buf_ offset:0 atIndex:3];
      [enc setBytes:&sp length:sizeof(sp) atIndex:4];
      [enc setBuffer:k_caches_[l] offset:0 atIndex:5];
      [enc setBuffer:v_caches_[l] offset:0 atIndex:6];
      [enc setBuffer:dec_state_buf_ offset:0 atIndex:7];
      [enc dispatchThreads:MTLSizeMake(M * kv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256, M * kv_dim), 1, 1)];

      [enc setComputePipelineState:pso_gqa_];
      [enc setBuffer:q_buf_ offset:0 atIndex:0];
      [enc setBuffer:k_caches_[l] offset:0 atIndex:1];
      [enc setBuffer:v_caches_[l] offset:0 atIndex:2];
      [enc setBuffer:slot_ids_buf_ offset:0 atIndex:3];
      [enc setBuffer:kv_wpos_buf_ offset:0 atIndex:4];
      [enc setBytes:&sp length:sizeof(sp) atIndex:5];
      [enc setBuffer:attn_buf_ offset:0 atIndex:6];
      [enc setBuffer:dec_state_buf_ offset:0 atIndex:7];
      [enc dispatchThreadgroups:MTLSizeMake(cfg_.numAttentionHeads, M, 1) threadsPerThreadgroup:MTLSizeMake(cfg_.headDim, 1, 1)];

      encodeQ4(attn_buf_, ly.o_q4, ly.o_s, dummy_buf_, 0, 0, H, q_dim, branch_buf_);

      [enc setComputePipelineState:pso_skip_rmsnorm_];
      [enc setBuffer:hidden_buf_ offset:0 atIndex:0];
      [enc setBuffer:branch_buf_ offset:0 atIndex:1];
      [enc setBuffer:weights_buf_ offset:ly.ln2 atIndex:2];
      [enc setBytes:&sp length:sizeof(sp) atIndex:3];
      [enc setBuffer:normed_buf_ offset:0 atIndex:4];
      [enc setBuffer:dec_state_buf_ offset:0 atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      encodeQ4(normed_buf_, ly.gu_q4, ly.gu_s, dummy_buf_, 0, 0, 2 * inter, H, gu_buf_);
      sp.N = inter;
      [enc setComputePipelineState:pso_swiglu_];
      [enc setBuffer:gu_buf_ offset:0 atIndex:0];
      [enc setBytes:&sp length:sizeof(sp) atIndex:1];
      [enc setBuffer:act_buf_ offset:0 atIndex:2];
      [enc setBuffer:dec_state_buf_ offset:0 atIndex:3];
      [enc dispatchThreads:MTLSizeMake(M * inter, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256, M * inter), 1, 1)];
      encodeQ4(act_buf_, ly.d_q4, ly.d_s, dummy_buf_, 0, 0, H, inter, branch_buf_);

      if (ly.is_moe) {
        const int top_k = sp.moe_top_k;
        const int moe_i = sp.moe_inter;
        const int num_assign = M * top_k;
        sp.has_bias = (ly.router_bias != 0) ? 1 : 0;
        [enc setComputePipelineState:pso_moe_router_];
        [enc setBuffer:normed_buf_ offset:0 atIndex:0];
        [enc setBuffer:weights_buf_ offset:ly.router_w atIndex:1];
        [enc setBuffer:(ly.router_bias ? weights_buf_ : dummy_buf_) offset:ly.router_bias atIndex:2];
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        [enc setBuffer:moe_top_exp_buf_ offset:0 atIndex:4];
        [enc setBuffer:moe_top_w_buf_ offset:0 atIndex:5];
        [enc setBuffer:dec_state_buf_ offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:pso_moe_gu_];
        [enc setBuffer:normed_buf_ offset:0 atIndex:0];
        [enc setBuffer:ly.moe_buf offset:ly.moe_off atIndex:1];
        [enc setBuffer:moe_top_exp_buf_ offset:0 atIndex:2];
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        [enc setBuffer:moe_act_buf_ offset:0 atIndex:4];
        [enc setBuffer:dec_state_buf_ offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((moe_i + 7) / 8, num_assign, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:pso_moe_down_];
        [enc setBuffer:moe_act_buf_ offset:0 atIndex:0];
        [enc setBuffer:ly.moe_buf offset:ly.moe_off atIndex:1];
        [enc setBuffer:moe_top_exp_buf_ offset:0 atIndex:2];
        [enc setBuffer:moe_top_w_buf_ offset:0 atIndex:3];
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        [enc setBuffer:moe_down_buf_ offset:0 atIndex:5];
        [enc setBuffer:dec_state_buf_ offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((H + 7) / 8, num_assign, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:pso_moe_reduce_];
        [enc setBuffer:moe_down_buf_ offset:0 atIndex:0];
        [enc setBytes:&sp length:sizeof(sp) atIndex:1];
        [enc setBuffer:branch_buf_ offset:0 atIndex:2];
        [enc setBuffer:dec_state_buf_ offset:0 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(M * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256, M * H), 1, 1)];
      }

      const std::uint64_t next_ln_off = (l + 1 < cfg_.numHiddenLayers) ? layers_[l + 1].ln1 : off_final_ln_;
      [enc setComputePipelineState:pso_skip_rmsnorm_];
      [enc setBuffer:hidden_buf_ offset:0 atIndex:0];
      [enc setBuffer:branch_buf_ offset:0 atIndex:1];
      [enc setBuffer:weights_buf_ offset:next_ln_off atIndex:2];
      [enc setBytes:&sp length:sizeof(sp) atIndex:3];
      [enc setBuffer:normed_buf_ offset:0 atIndex:4];
      [enc setBuffer:dec_state_buf_ offset:0 atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
  }

  void forwardTokens(
      const std::int32_t* input_ids,
      const std::int32_t* pos_ids,
      const int* slot_ids,
      const int* kv_wpos,
      int M,
      const int* lm_indices,
      const int* lm_slots,
      const std::int32_t* extra_pen_ids,
      const int* extra_pen_offs,
      const int* extra_pen_cnts,
      int M_lm,
      bool has_shortlist,
      int count,
      float rep_penalty,
      std::int32_t* out_next_tokens) {
    const int H = cfg_.hiddenSize;
    std::memcpy([in_ids_buf_ contents], input_ids, M * sizeof(std::int32_t));
    std::memcpy([pos_ids_buf_ contents], pos_ids, M * sizeof(std::int32_t));
    std::memcpy([slot_ids_buf_ contents], slot_ids, M * sizeof(int));
    std::memcpy([kv_wpos_buf_ contents], kv_wpos, M * sizeof(int));

    int total_ex = 0;
    if (M_lm > 0 && extra_pen_offs && extra_pen_cnts) {
      std::memcpy([lm_indices_buf_ contents], lm_indices, M_lm * sizeof(int));
      std::memcpy([lm_slots_buf_ contents], lm_slots, M_lm * sizeof(int));
      std::memcpy([extra_pen_offs_buf_ contents], extra_pen_offs, M_lm * sizeof(int));
      std::memcpy([extra_pen_cnts_buf_ contents], extra_pen_cnts, M_lm * sizeof(int));
      for (int i = 0; i < M_lm; ++i) total_ex = std::max(total_ex, extra_pen_offs[i] + extra_pen_cnts[i]);
      if (total_ex > 0 && extra_pen_ids) {
        ensureExtraPenCap(total_ex);
        std::memcpy([extra_pen_ids_buf_ contents], extra_pen_ids, total_ex * sizeof(std::int32_t));
      }
    }

    StepParamsHost sp = makeBaseParams(M, M_lm, has_shortlist, count, rep_penalty, 0, true);
    id<MTLBuffer> sl_buf = has_shortlist ? shortlist_buf_ : dummy_buf_;
    id<MTLBuffer> ex_buf = (total_ex > 0 && extra_pen_ids_buf_) ? extra_pen_ids_buf_ : dummy_buf_;

    @autoreleasepool {
      id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

      encodeTransformerPass(enc, sp, M);

      if (M_lm > 0 && out_next_tokens) {
        id<MTLBuffer> lm_x = normed_buf_;
        if (M_lm != M) {
          [enc setComputePipelineState:pso_gather_rows_];
          [enc setBuffer:normed_buf_ offset:0 atIndex:0];
          [enc setBuffer:lm_indices_buf_ offset:0 atIndex:1];
          [enc setBytes:&sp length:sizeof(sp) atIndex:2];
          [enc setBuffer:lm_hidden_buf_ offset:0 atIndex:3];
          [enc dispatchThreads:MTLSizeMake(M_lm * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256, M_lm * H), 1, 1)];
          lm_x = lm_hidden_buf_;
        }

        if (M_lm == 1) {
          [enc setComputePipelineState:pso_lm_head_gemv_];
          [enc setBuffer:lm_x offset:0 atIndex:0];
          [enc setBuffer:weights_buf_ offset:off_lm_q4_ atIndex:1];
          [enc setBuffer:weights_buf_ offset:off_lm_s_ atIndex:2];
          [enc setBuffer:sl_buf offset:0 atIndex:3];
          [enc setBuffer:pen_flags_buf_ offset:0 atIndex:4];
          [enc setBuffer:lm_slots_buf_ offset:0 atIndex:5];
          [enc setBuffer:ex_buf offset:0 atIndex:6];
          [enc setBuffer:extra_pen_offs_buf_ offset:0 atIndex:7];
          [enc setBuffer:extra_pen_cnts_buf_ offset:0 atIndex:8];
          [enc setBytes:&sp length:sizeof(sp) atIndex:9];
          [enc setBuffer:logits_buf_ offset:0 atIndex:10];
          [enc setBuffer:dec_state_buf_ offset:0 atIndex:11];
          [enc dispatchThreadgroups:MTLSizeMake((count + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (M_lm >= 8) {
          [enc setComputePipelineState:pso_lm_head_simd32_];
          [enc setBuffer:lm_x offset:0 atIndex:0];
          [enc setBuffer:weights_buf_ offset:off_lm_q4_ atIndex:1];
          [enc setBuffer:weights_buf_ offset:off_lm_s_ atIndex:2];
          [enc setBuffer:sl_buf offset:0 atIndex:3];
          [enc setBuffer:pen_flags_buf_ offset:0 atIndex:4];
          [enc setBuffer:lm_slots_buf_ offset:0 atIndex:5];
          [enc setBuffer:ex_buf offset:0 atIndex:6];
          [enc setBuffer:extra_pen_offs_buf_ offset:0 atIndex:7];
          [enc setBuffer:extra_pen_cnts_buf_ offset:0 atIndex:8];
          [enc setBytes:&sp length:sizeof(sp) atIndex:9];
          [enc setBuffer:logits_buf_ offset:0 atIndex:10];
          [enc dispatchThreadgroups:MTLSizeMake((count + 63) / 64, (M_lm + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
          [enc setComputePipelineState:pso_lm_head_tiled_];
          [enc setBuffer:lm_x offset:0 atIndex:0];
          [enc setBuffer:weights_buf_ offset:off_lm_q4_ atIndex:1];
          [enc setBuffer:weights_buf_ offset:off_lm_s_ atIndex:2];
          [enc setBuffer:sl_buf offset:0 atIndex:3];
          [enc setBuffer:pen_flags_buf_ offset:0 atIndex:4];
          [enc setBuffer:lm_slots_buf_ offset:0 atIndex:5];
          [enc setBuffer:ex_buf offset:0 atIndex:6];
          [enc setBuffer:extra_pen_offs_buf_ offset:0 atIndex:7];
          [enc setBuffer:extra_pen_cnts_buf_ offset:0 atIndex:8];
          [enc setBytes:&sp length:sizeof(sp) atIndex:9];
          [enc setBuffer:logits_buf_ offset:0 atIndex:10];
          [enc dispatchThreadgroups:MTLSizeMake((count + 7) / 8, (M_lm + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc setComputePipelineState:pso_argmax_s1_];
        [enc setBuffer:logits_buf_ offset:0 atIndex:0];
        [enc setBytes:&sp length:sizeof(sp) atIndex:1];
        [enc setBuffer:argmax_vals_buf_ offset:0 atIndex:2];
        [enc setBuffer:argmax_idx_buf_ offset:0 atIndex:3];
        [enc setBuffer:dec_state_buf_ offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(sp.argmax_chunks, M_lm, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:pso_argmax_s2_];
        [enc setBuffer:argmax_vals_buf_ offset:0 atIndex:0];
        [enc setBuffer:argmax_idx_buf_ offset:0 atIndex:1];
        [enc setBuffer:sl_buf offset:0 atIndex:2];
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        [enc setBuffer:next_tokens_buf_ offset:0 atIndex:4];
        [enc setBuffer:dec_state_buf_ offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(M_lm, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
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

    if (M_lm > 0 && out_next_tokens) {
      std::memcpy(out_next_tokens, [next_tokens_buf_ contents], M_lm * sizeof(std::int32_t));
    }
  }

  int forwardMultiStepB1(
      std::int32_t cur_tok,
      int past_len,
      int steps,
      std::int32_t eos_token_id,
      const std::vector<std::int32_t>& stop_ids,
      bool has_shortlist,
      int count,
      float rep_penalty) {
    auto* st = static_cast<GpuDecodeStateHost*>([dec_state_buf_ contents]);
    std::memset(st, 0, sizeof(GpuDecodeStateHost));
    st->past_len = past_len;
    st->cur_tok = cur_tok;
    st->max_steps = steps;
    st->rep_enable = (rep_penalty != 1.0f) ? 1 : 0;
    st->eos_token_id = eos_token_id;
    st->stop_count = static_cast<int>(std::min<std::size_t>(stop_ids.size(), 16));
    for (int i = 0; i < st->stop_count; ++i) st->stop_ids[i] = stop_ids[i];

    int zero_slot = 0;
    std::memcpy([slot_ids_buf_ contents], &zero_slot, sizeof(int));

    StepParamsHost sp = makeBaseParams(1, 1, has_shortlist, count, rep_penalty, 1, false);
    id<MTLBuffer> sl_buf = has_shortlist ? shortlist_buf_ : dummy_buf_;

    @autoreleasepool {
      id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

      for (int s = 0; s < steps; ++s) {
        [enc setComputePipelineState:pso_prep_step_];
        [enc setBuffer:dec_state_buf_ offset:0 atIndex:0];
        [enc setBuffer:in_ids_buf_ offset:0 atIndex:1];
        [enc setBuffer:pos_ids_buf_ offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

        encodeTransformerPass(enc, sp, 1);

        [enc setComputePipelineState:pso_lm_head_gemv_];
        [enc setBuffer:normed_buf_ offset:0 atIndex:0];
        [enc setBuffer:weights_buf_ offset:off_lm_q4_ atIndex:1];
        [enc setBuffer:weights_buf_ offset:off_lm_s_ atIndex:2];
        [enc setBuffer:sl_buf offset:0 atIndex:3];
        [enc setBuffer:pen_flags_buf_ offset:0 atIndex:4];
        [enc setBuffer:lm_slots_buf_ offset:0 atIndex:5];
        [enc setBuffer:in_ids_buf_ offset:0 atIndex:6];
        [enc setBuffer:extra_pen_offs_buf_ offset:0 atIndex:7];
        [enc setBuffer:extra_pen_cnts_buf_ offset:0 atIndex:8];
        [enc setBytes:&sp length:sizeof(sp) atIndex:9];
        [enc setBuffer:logits_buf_ offset:0 atIndex:10];
        [enc setBuffer:dec_state_buf_ offset:0 atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake((count + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:pso_argmax_s1_];
        [enc setBuffer:logits_buf_ offset:0 atIndex:0];
        [enc setBytes:&sp length:sizeof(sp) atIndex:1];
        [enc setBuffer:argmax_vals_buf_ offset:0 atIndex:2];
        [enc setBuffer:argmax_idx_buf_ offset:0 atIndex:3];
        [enc setBuffer:dec_state_buf_ offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(sp.argmax_chunks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:pso_argmax_s2_];
        [enc setBuffer:argmax_vals_buf_ offset:0 atIndex:0];
        [enc setBuffer:argmax_idx_buf_ offset:0 atIndex:1];
        [enc setBuffer:sl_buf offset:0 atIndex:2];
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        [enc setBuffer:next_tokens_buf_ offset:0 atIndex:4];
        [enc setBuffer:dec_state_buf_ offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:pso_finish_step_];
        [enc setBuffer:dec_state_buf_ offset:0 atIndex:0];
        [enc setBuffer:next_tokens_buf_ offset:0 atIndex:1];
        [enc setBuffer:pen_flags_buf_ offset:0 atIndex:2];
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
      }

      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      if ([cmd status] != MTLCommandBufferStatusCompleted) {
        NSError* cerr = [cmd error];
        throw std::runtime_error(std::string("Metal multi-step execution failed: ") +
                                 (cerr ? [[cerr localizedDescription] UTF8String] : "unknown"));
      }
    }
    return st->step_count;
  }

  std::string device_name_;
  id<MTLDevice> device_ = nil;
  id<MTLCommandQueue> queue_ = nil;
  id<MTLLibrary> library_ = nil;
  id<MTLComputePipelineState> pso_prep_step_ = nil;
  id<MTLComputePipelineState> pso_finish_step_ = nil;
  id<MTLComputePipelineState> pso_gather_ = nil;
  id<MTLComputePipelineState> pso_rmsnorm_ = nil;
  id<MTLComputePipelineState> pso_skip_rmsnorm_ = nil;
  id<MTLComputePipelineState> pso_q4_gemv_ = nil;
  id<MTLComputePipelineState> pso_q4_gemm_ = nil;
  id<MTLComputePipelineState> pso_q4_simd_ = nil;
  id<MTLComputePipelineState> pso_q4_simd32_ = nil;
  id<MTLComputePipelineState> pso_rope_ = nil;
  id<MTLComputePipelineState> pso_write_kv_ = nil;
  id<MTLComputePipelineState> pso_gqa_ = nil;
  id<MTLComputePipelineState> pso_swiglu_ = nil;
  id<MTLComputePipelineState> pso_moe_router_ = nil;
  id<MTLComputePipelineState> pso_moe_gu_ = nil;
  id<MTLComputePipelineState> pso_moe_down_ = nil;
  id<MTLComputePipelineState> pso_moe_reduce_ = nil;
  id<MTLComputePipelineState> pso_gather_rows_ = nil;
  id<MTLComputePipelineState> pso_lm_head_gemv_ = nil;
  id<MTLComputePipelineState> pso_lm_head_tiled_ = nil;
  id<MTLComputePipelineState> pso_lm_head_simd32_ = nil;
  id<MTLComputePipelineState> pso_argmax_s1_ = nil;
  id<MTLComputePipelineState> pso_argmax_s2_ = nil;

  Manifest manifest_;
  ArchConfig cfg_;
  MappedDataFile mapped_;
  MappedDataFile moe_mapped_;
  MetalMoeHeader moe_hdr_{};
  bool has_moe_ = false;
  bool moe_fp16_scales_ = false;
  bool moe_fused_gu_ = false;
  std::size_t moe_gu_q_bytes_ = 0, moe_gu_bytes_ = 0, moe_up_q_bytes_ = 0, moe_up_bytes_ = 0;
  std::size_t moe_down_q_bytes_ = 0, moe_down_bytes_ = 0, moe_expert_stride_ = 0, moe_layer_bytes_ = 0;
  int max_inter_ = 0;

  id<MTLBuffer> weights_buf_ = nil;
  id<MTLBuffer> moe_single_buf_ = nil;
  id<MTLBuffer> dummy_buf_ = nil;
  id<MTLBuffer> dec_state_buf_ = nil;
  id<MTLBuffer> pen_flags_buf_ = nil;
  std::size_t pen_flags_cap_ = 0;

  std::uint64_t off_emb_q4_ = 0, off_emb_s_ = 0;
  std::uint64_t off_cos_ = 0, off_sin_ = 0, off_final_ln_ = 0;
  std::uint64_t off_lm_q4_ = 0, off_lm_s_ = 0;
  std::vector<MetalLayerSlices> layers_;

  int max_seq_ = 2048;
  int kv_seq_cap_ = 0;
  std::size_t kv_slot_cap_ = 0;
  std::vector<id<MTLBuffer>> k_caches_;
  std::vector<id<MTLBuffer>> v_caches_;

  std::size_t scratch_s_ = 0;
  std::size_t scratch_lm_ = 0;
  std::size_t logits_cap_ = 0;
  std::size_t shortlist_cap_ = 0;
  std::size_t extra_pen_cap_ = 0;

  id<MTLBuffer> in_ids_buf_ = nil;
  id<MTLBuffer> pos_ids_buf_ = nil;
  id<MTLBuffer> slot_ids_buf_ = nil;
  id<MTLBuffer> kv_wpos_buf_ = nil;
  id<MTLBuffer> shortlist_buf_ = nil;
  id<MTLBuffer> lm_indices_buf_ = nil;
  id<MTLBuffer> lm_slots_buf_ = nil;
  id<MTLBuffer> extra_pen_ids_buf_ = nil;
  id<MTLBuffer> extra_pen_offs_buf_ = nil;
  id<MTLBuffer> extra_pen_cnts_buf_ = nil;
  id<MTLBuffer> next_tokens_buf_ = nil;
  id<MTLBuffer> hidden_buf_ = nil;
  id<MTLBuffer> normed_buf_ = nil;
  id<MTLBuffer> lm_hidden_buf_ = nil;
  id<MTLBuffer> qkv_buf_ = nil;
  id<MTLBuffer> q_buf_ = nil;
  id<MTLBuffer> k_buf_ = nil;
  id<MTLBuffer> v_buf_ = nil;
  id<MTLBuffer> attn_buf_ = nil;
  id<MTLBuffer> branch_buf_ = nil;
  id<MTLBuffer> gu_buf_ = nil;
  id<MTLBuffer> act_buf_ = nil;
  id<MTLBuffer> moe_top_exp_buf_ = nil;
  id<MTLBuffer> moe_top_w_buf_ = nil;
  id<MTLBuffer> moe_act_buf_ = nil;
  id<MTLBuffer> moe_down_buf_ = nil;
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

    std::uint32_t cmd = 0;
    FrameRequest req;
    BatchFrameRequest breq;
    std::vector<std::int32_t> tokens;
    std::vector<std::vector<std::int32_t>> batch_tokens;
    while (readAnyFrameRequest(cmd, req, breq)) {
      if (cmd == 2) break;
      try {
        bool prefix_hit = false;
        std::uint32_t forward_calls = 0;
        std::uint32_t accepted_drafts = 0;
        float prefill_ms = 0.0f, decode_ms = 0.0f;
        if (cmd == 1) {
          engine->translate(req, tokens, prefix_hit, forward_calls, accepted_drafts, prefill_ms, decode_ms);
          sendFrameOk(tokens, prefix_hit, forward_calls, accepted_drafts, prefill_ms, decode_ms);
        } else if (cmd == 3) {
          engine->translateBatch(breq, batch_tokens, prefix_hit, forward_calls, accepted_drafts, prefill_ms, decode_ms);
          sendBatchFrameOk(batch_tokens, prefix_hit, forward_calls, accepted_drafts, prefill_ms, decode_ms);
        } else {
          sendFrameErr("Unknown command");
        }
      } catch (const std::exception& e) {
        sendFrameErr(e.what());
      }
    }
    return 0;
  }
}
