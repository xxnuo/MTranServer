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
#include <unordered_map>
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
  int num_layers;
  int layer_idx;
  int num_q_heads;
  int num_kv_heads;
  int head_dim;
  int max_seq;
  int past_len;
  int shared_pref_len;
  int num_splits;
  int count;
  int has_bias;
  int has_shortlist;
  int argmax_chunks;
  int multi_step;
  int M_lm;
  int pen_words_per_slot;
  int num_experts;
  int moe_inter;
  int moe_top_k;
  int moe_bits;
  int moe_fp16_scales;
  int moe_fused_gu;
  int moe_min_topk;
  int norm_topk_prob;
  int has_slot_arrays;
  int has_judge;
  int qk_norm_before_rope;
  float eps;
  float rep_penalty;
  float routed_scaling_factor;
  float moe_topk_threshold;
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

inline float apply_rep_penalty_bits(
    float val,
    int v,
    device const uint* pen_bits_slot,
    device const int* extra_pen,
    int ex_cnt,
    float rep_penalty) {
  if (rep_penalty == 1.0f) return val;
  bool pen = ((pen_bits_slot[v >> 5] >> (v & 31)) & 1u) != 0;
  if (!pen && ex_cnt > 0) {
    for (int j = 0; j < ex_cnt; ++j) {
      if (extra_pen[j] == v) { pen = true; break; }
    }
  }
  return pen ? ((val > 0.0f) ? (val / rep_penalty) : (val * rep_penalty)) : val;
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
    device uint* pen_bits [[buffer(2)]],
    constant StepParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid != 0 || st->stop_reached != 0) return;
  const int cur = st->cur_tok;
  if (st->rep_enable != 0 && cur >= 0 && cur < p.V) {
    pen_bits[cur >> 5] |= (1u << (cur & 31));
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
      *reinterpret_cast<threadgroup half4*>(&sx[ts][kk]) = half4(fv);
    }

    const int col_base = rq << 4;
    if (valid_row) {
      const half sc_h = half(row_s[blk]);
      const int woff = (blk << 3) + (rq << 1);
      const uint p0 = row_q[woff];
      const uint p1 = row_q[woff + 1];
      for (int j = 0; j < 8; ++j) {
        sw[rn][col_base + j] = half(int((p0 >> (4 * j)) & 0x0Fu) - 8) * sc_h;
        sw[rn][col_base + 8 + j] = half(int((p1 >> (4 * j)) & 0x0Fu) - 8) * sc_h;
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
  const int rn = int(tid) >> 1;
  const int rh = int(tid) & 1;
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

// --- Fused QKNorm + RoPE + F16 KV Write + GQA KV-Shared Split-K Attention ---

kernel void hunyuan_rope_qk_norm_write_kv(
    device const float* qkv [[buffer(0)]],
    device const int* pos_ids [[buffer(1)]],
    device const float* cos_cache [[buffer(2)]],
    device const float* sin_cache [[buffer(3)]],
    device const float* q_w [[buffer(4)]],
    device const float* k_w [[buffer(5)]],
    device const int* slot_ids [[buffer(6)]],
    device const int* kv_wpos [[buffer(7)]],
    device const int* slot_pref_lens [[buffer(8)]],
    constant StepParams& p [[buffer(9)]],
    device float* q_out [[buffer(10)]],
    device half* k_cache [[buffer(11)]],
    device half* v_cache [[buffer(12)]],
    device const GpuDecodeState* st [[buffer(13)]],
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

  const int slot = p.has_slot_arrays ? slot_ids[s] : 0;
  const int pref_len = (p.shared_pref_len >= 0) ? p.shared_pref_len : slot_pref_lens[slot];
  const int abs_wpos = (p.multi_step != 0) ? st->past_len : (p.has_slot_arrays ? kv_wpos[s] : (p.past_len + s));
  const int local_wpos = abs_wpos - pref_len;

  if (head >= p.num_q_heads + p.num_kv_heads) {
    const int vh = head - (p.num_q_heads + p.num_kv_heads);
    if (vh < p.num_kv_heads && int(tid) < half_dim) {
      device const float* vin = qkv_s + q_dim + kv_dim + vh * p.head_dim;
      const ulong dst_off = ((ulong(slot) * ulong(p.num_kv_heads) + ulong(vh)) * ulong(p.max_seq) + ulong(local_wpos)) * ulong(p.head_dim);
      v_cache[dst_off + ulong(tid)] = half(vin[tid]);
      v_cache[dst_off + ulong(tid + half_dim)] = half(vin[tid + half_dim]);
    }
    return;
  }

  const int pos = pos_ids[s];
  device const float* cos_r = cos_cache + ulong(pos) * ulong(half_dim);
  device const float* sin_r = sin_cache + ulong(pos) * ulong(half_dim);

  const bool is_q = (head < p.num_q_heads);
  const int kvh = head - p.num_q_heads;
  device const float* x = is_q ? (qkv_s + head * p.head_dim) : (qkv_s + q_dim + kvh * p.head_dim);
  device const float* w = is_q ? q_w : k_w;

  threadgroup float warp_sq[4];
  if (tid < 4) warp_sq[tid] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float out0 = 0.0f, out1 = 0.0f;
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
      out0 = n0 * c - n1 * sn;
      out1 = n1 * c + n0 * sn;
    }
  } else {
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
      out0 = r0 * inv * w[tid];
      out1 = r1 * inv * w[tid + half_dim];
    }
  }

  if (int(tid) < half_dim) {
    if (is_q) {
      device float* qdst = q_out + ulong(s) * ulong(q_dim) + ulong(head * p.head_dim);
      qdst[tid] = out0;
      qdst[tid + half_dim] = out1;
    } else {
      const ulong dst_off = ((ulong(slot) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(p.max_seq) + ulong(local_wpos)) * ulong(p.head_dim);
      k_cache[dst_off + ulong(tid)] = half(out0);
      k_cache[dst_off + ulong(tid + half_dim)] = half(out1);
    }
  }
}

kernel void gqa_attention_f16_split(
    device const float* q_in [[buffer(0)]],
    device const half* k_cache [[buffer(1)]],
    device const half* v_cache [[buffer(2)]],
    device const half* pref_k [[buffer(3)]],
    device const half* pref_v [[buffer(4)]],
    device const int* slot_pref_offs [[buffer(5)]],
    device const int* slot_pref_lens [[buffer(6)]],
    device const int* slot_ids [[buffer(7)]],
    device const int* kv_wpos [[buffer(8)]],
    constant StepParams& p [[buffer(9)]],
    device float* attn_out [[buffer(10)]],
    device float* split_m [[buffer(11)]],
    device float* split_l [[buffer(12)]],
    device float* split_o [[buffer(13)]],
    device const GpuDecodeState* st [[buffer(14)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (p.multi_step != 0 && st->stop_reached != 0) return;
  const int kvh = int(tg_id.x);
  const int s = int(tg_id.y);
  const int sp = int(tg_id.z);
  const int d = int(tid);
  if (s >= p.S || kvh >= p.num_kv_heads || sp >= p.num_splits) return;

  const int group_size = p.num_q_heads / p.num_kv_heads;
  const int qh_base = kvh * group_size;
  const int q_dim = p.num_q_heads * p.head_dim;
  const float scale = rsqrt(float(p.head_dim));
  const int slot = p.has_slot_arrays ? slot_ids[s] : 0;
  const int valid_len = (p.multi_step != 0 ? st->past_len : (p.has_slot_arrays ? kv_wpos[s] : (p.past_len + s))) + 1;

  const int pref_len = (p.shared_pref_len >= 0) ? p.shared_pref_len : slot_pref_lens[slot];
  const int pref_off_tok = (p.shared_pref_len >= 0) ? 0 : slot_pref_offs[slot];
  device const half* pk_base = (pref_len > 0)
      ? (pref_k + (ulong(pref_off_tok) * ulong(p.num_layers) * ulong(p.num_kv_heads) +
                   (ulong(p.layer_idx) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(pref_len)) * ulong(p.head_dim))
      : nullptr;
  device const half* pv_base = (pref_len > 0)
      ? (pref_v + (ulong(pref_off_tok) * ulong(p.num_layers) * ulong(p.num_kv_heads) +
                   (ulong(p.layer_idx) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(pref_len)) * ulong(p.head_dim))
      : nullptr;

  const ulong kv_head_off = (ulong(slot) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(p.max_seq) * ulong(p.head_dim);
  device const half* kh_base = k_cache + kv_head_off;
  device const half* vh_base = v_cache + kv_head_off;

  const int chunk = (valid_len + p.num_splits - 1) / p.num_splits;
  const int t_start = sp * chunk;
  const int t_end = min(valid_len, t_start + chunk);

  if (p.head_dim == 128 && group_size <= 8) {
    const int d0 = int(lane), d1 = d0 + 32, d2 = d0 + 64, d3 = d0 + 96;
    float q0[8], q1[8], q2[8], q3[8];
    float mx[8], l[8], o0[8], o1[8], o2[8], o3[8];
    for (int g = 0; g < group_size; ++g) {
      device const float* qb = q_in + ulong(s) * ulong(q_dim) + ulong((qh_base + g) * 128);
      q0[g] = qb[d0]; q1[g] = qb[d1]; q2[g] = qb[d2]; q3[g] = qb[d3];
      mx[g] = -1e30f; l[g] = 0.0f;
      o0[g] = 0.0f; o1[g] = 0.0f; o2[g] = 0.0f; o3[g] = 0.0f;
    }

    for (int t = t_start + int(simd_id); t < t_end; t += 4) {
      device const half* kt = (t < pref_len) ? (pk_base + ulong(t) * 128ul)
                                             : (kh_base + ulong(t - pref_len) * 128ul);
      device const half* vt = (t < pref_len) ? (pv_base + ulong(t) * 128ul)
                                             : (vh_base + ulong(t - pref_len) * 128ul);
      const float k0 = float(kt[d0]), k1 = float(kt[d1]), k2 = float(kt[d2]), k3 = float(kt[d3]);
      const float v0 = float(vt[d0]), v1 = float(vt[d1]), v2 = float(vt[d2]), v3 = float(vt[d3]);
      for (int g = 0; g < group_size; ++g) {
        const float dot = simd_sum(q0[g] * k0 + q1[g] * k1 + q2[g] * k2 + q3[g] * k3);
        const float score = dot * scale;
        const float m_new = fmax(mx[g], score);
        const float alpha = exp(mx[g] - m_new);
        const float beta = exp(score - m_new);
        l[g] = l[g] * alpha + beta;
        mx[g] = m_new;
        o0[g] = o0[g] * alpha + beta * v0;
        o1[g] = o1[g] * alpha + beta * v1;
        o2[g] = o2[g] * alpha + beta * v2;
        o3[g] = o3[g] * alpha + beta * v3;
      }
    }

    threadgroup float sm[4], sl[4], so[4][128];
    for (int g = 0; g < group_size; ++g) {
      if (lane == 0 && simd_id < 4) { sm[simd_id] = mx[g]; sl[simd_id] = l[g]; }
      if (simd_id < 4) {
        so[simd_id][d0] = o0[g]; so[simd_id][d1] = o1[g]; so[simd_id][d2] = o2[g]; so[simd_id][d3] = o3[g];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (simd_id == 0) {
        const float gm = fmax(fmax(sm[0], sm[1]), fmax(sm[2], sm[3]));
        const float ws0 = (sl[0] > 0.0f) ? exp(sm[0] - gm) : 0.0f;
        const float ws1 = (sl[1] > 0.0f) ? exp(sm[1] - gm) : 0.0f;
        const float ws2 = (sl[2] > 0.0f) ? exp(sm[2] - gm) : 0.0f;
        const float ws3 = (sl[3] > 0.0f) ? exp(sm[3] - gm) : 0.0f;
        const float gl = sl[0] * ws0 + sl[1] * ws1 + sl[2] * ws2 + sl[3] * ws3;
        const int qh = qh_base + g;
        if (p.num_splits == 1) {
          const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
          device float* dst = attn_out + ulong(s) * ulong(q_dim) + ulong(qh * 128);
          dst[d0] = (so[0][d0] * ws0 + so[1][d0] * ws1 + so[2][d0] * ws2 + so[3][d0] * ws3) * inv_l;
          dst[d1] = (so[0][d1] * ws0 + so[1][d1] * ws1 + so[2][d1] * ws2 + so[3][d1] * ws3) * inv_l;
          dst[d2] = (so[0][d2] * ws0 + so[1][d2] * ws1 + so[2][d2] * ws2 + so[3][d2] * ws3) * inv_l;
          dst[d3] = (so[0][d3] * ws0 + so[1][d3] * ws1 + so[2][d3] * ws2 + so[3][d3] * ws3) * inv_l;
        } else {
          const ulong sp_idx = (ulong(s) * ulong(p.num_q_heads) + ulong(qh)) * ulong(p.num_splits) + ulong(sp);
          if (lane == 0) { split_m[sp_idx] = gm; split_l[sp_idx] = gl; }
          device float* od = split_o + sp_idx * 128ul;
          od[d0] = so[0][d0] * ws0 + so[1][d0] * ws1 + so[2][d0] * ws2 + so[3][d0] * ws3;
          od[d1] = so[0][d1] * ws0 + so[1][d1] * ws1 + so[2][d1] * ws2 + so[3][d1] * ws3;
          od[d2] = so[0][d2] * ws0 + so[1][d2] * ws1 + so[2][d2] * ws2 + so[3][d2] * ws3;
          od[d3] = so[0][d3] * ws0 + so[1][d3] * ws1 + so[2][d3] * ws2 + so[3][d3] * ws3;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return;
  }

  if (d >= p.head_dim) return;
  threadgroup float warp_dots[8], shared_alpha, shared_beta;
  for (int g = 0; g < group_size; ++g) {
    const int qh = qh_base + g;
    const float q_val = q_in[ulong(s) * ulong(q_dim) + ulong(qh * p.head_dim + d)];
    float mx = -1e30f, l = 0.0f, o_acc = 0.0f;
    for (int t = t_start; t < t_end; ++t) {
      if (d < 8) warp_dots[d] = 0.0f;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      device const half* kt = (t < pref_len) ? (pk_base + ulong(t) * ulong(p.head_dim))
                                             : (kh_base + ulong(t - pref_len) * ulong(p.head_dim));
      float dot = simd_sum(q_val * float(kt[d]));
      if (lane == 0 && simd_id < 8) warp_dots[simd_id] = dot;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (d == 0) {
        float sum_dot = 0.0f;
        const int nwarps = (p.head_dim + 31) >> 5;
        for (int w = 0; w < nwarps; ++w) sum_dot += warp_dots[w];
        const float score = sum_dot * scale;
        const float m_new = fmax(mx, score);
        const float alpha = exp(mx - m_new);
        const float beta = exp(score - m_new);
        l = l * alpha + beta;
        mx = m_new;
        shared_alpha = alpha;
        shared_beta = beta;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      device const half* vt = (t < pref_len) ? (pv_base + ulong(t) * ulong(p.head_dim))
                                             : (vh_base + ulong(t - pref_len) * ulong(p.head_dim));
      o_acc = o_acc * shared_alpha + shared_beta * float(vt[d]);
    }
    if (p.num_splits == 1) {
      if (d == 0) shared_alpha = (l > 0.0f) ? (1.0f / l) : 0.0f;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      attn_out[ulong(s) * ulong(q_dim) + ulong(qh * p.head_dim + d)] = o_acc * shared_alpha;
    } else {
      const ulong sp_idx = (ulong(s) * ulong(p.num_q_heads) + ulong(qh)) * ulong(p.num_splits) + ulong(sp);
      if (d == 0) { split_m[sp_idx] = mx; split_l[sp_idx] = l; }
      split_o[sp_idx * ulong(p.head_dim) + ulong(d)] = o_acc;
    }
  }
}

kernel void gqa_split_reduce(
    device const float* split_m [[buffer(0)]],
    device const float* split_l [[buffer(1)]],
    device const float* split_o [[buffer(2)]],
    constant StepParams& p [[buffer(3)]],
    device float* attn_out [[buffer(4)]],
    device const GpuDecodeState* st [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (p.multi_step != 0 && st->stop_reached != 0) return;
  const int qh = int(tg_id.x);
  const int s = int(tg_id.y);
  const int d = int(tid);
  if (s >= p.S || qh >= p.num_q_heads || d >= p.head_dim) return;

  const ulong base = (ulong(s) * ulong(p.num_q_heads) + ulong(qh)) * ulong(p.num_splits);
  float gm = -1e30f;
  for (int sp = 0; sp < p.num_splits; ++sp) {
    if (split_l[base + ulong(sp)] > 0.0f) gm = fmax(gm, split_m[base + ulong(sp)]);
  }
  float gl = 0.0f;
  float acc = 0.0f;
  for (int sp = 0; sp < p.num_splits; ++sp) {
    const float ls = split_l[base + ulong(sp)];
    if (ls > 0.0f) {
      const float ws = exp(split_m[base + ulong(sp)] - gm);
      gl += ls * ws;
      acc += split_o[(base + ulong(sp)) * ulong(p.head_dim) + ulong(d)] * ws;
    }
  }
  const float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
  attn_out[(ulong(s) * ulong(p.num_q_heads) + ulong(qh)) * ulong(p.head_dim) + ulong(d)] = acc * inv;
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

// --- MoE Kernels (Parallel Top-K + Counting Sort + M_e-Tiled Grouped GEMM) ---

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
  for (int e = int(simd_id); e < E; e += 8) {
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

  if (simd_id == 0) {
    const int K_top = p.moe_top_k;
    int top_idx[16];
    float top_p[16];
    float p_sum = 0.0f;
    for (int k = 0; k < K_top; ++k) {
      float lb = -1e30f;
      int li = 0x7FFFFFFF;
      for (int e = int(lane); e < E; e += 32) {
        const float sc = scores[e];
        if (sc > lb || (sc == lb && e < li)) { lb = sc; li = e; }
      }
      const float gb = simd_max(lb);
      const int win_e = simd_min((lb == gb) ? li : 0x7FFFFFFF);
      if (lane == 0) {
        scores[win_e] = -1e30f;
        top_idx[k] = win_e;
        top_p[k] = probs[win_e];
        p_sum += probs[win_e];
      }
    }
    if (lane == 0) {
      int kept = K_top;
      float kept_sum = p_sum;
      if (p.moe_topk_threshold < 1.0f && p_sum > 1e-20f) {
        const int min_k = max(1, min(K_top, p.moe_min_topk));
        const float cutoff = p.moe_topk_threshold * p_sum;
        float cum = 0.0f;
        kept_sum = 0.0f;
        kept = 0;
        for (int k = 0; k < K_top; ++k) {
          cum += top_p[k];
          kept_sum += top_p[k];
          kept = k + 1;
          if (kept >= min_k && cum >= cutoff) break;
        }
      }
      const float inv_sum = (p.norm_topk_prob != 0 && kept_sum > 1e-20f) ? (1.0f / kept_sum) : 1.0f;
      const int base = m * K_top;
      for (int k = 0; k < K_top; ++k) {
        if (k < kept) {
          out_exp[base + k] = top_idx[k];
          out_w[base + k] = top_p[k] * inv_sum * p.routed_scaling_factor;
        } else {
          out_exp[base + k] = -1;
          out_w[base + k] = 0.0f;
        }
      }
    }
  }
}

kernel void moe_count_and_schedule(
    device const int* top_exp [[buffer(0)]],
    device const float* top_w [[buffer(1)]],
    constant StepParams& p [[buffer(2)]],
    device int* tile_exp [[buffer(3)]],
    device int* tile_m0 [[buffer(4)]],
    device int* tile_cnt [[buffer(5)]],
    device int* num_tiles_out [[buffer(6)]],
    device int* sorted_tok [[buffer(7)]],
    device float* sorted_w [[buffer(8)]],
    device int* tok_sorted_pos [[buffer(9)]],
    device const GpuDecodeState* st [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (p.multi_step != 0 && st->stop_reached != 0) return;
  const int E = min(p.num_experts, 512);
  const int num_assign = p.S * p.moe_top_k;

  threadgroup atomic_int s_cnt[512];
  threadgroup atomic_int s_wr[512];

  for (int e = int(tid); e < E; e += 256) {
    atomic_store_explicit(&s_cnt[e], 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int a = int(tid); a < num_assign; a += 256) {
    const int e = top_exp[a];
    if (e >= 0 && e < E) {
      atomic_fetch_add_explicit(&s_cnt[e], 1, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0) {
    int sum = 0;
    int nt = 0;
    for (int e = 0; e < E; ++e) {
      atomic_store_explicit(&s_wr[e], sum, memory_order_relaxed);
      const int c = atomic_load_explicit(&s_cnt[e], memory_order_relaxed);
      for (int m0 = 0; m0 < c; m0 += 16) {
        tile_exp[nt] = e;
        tile_m0[nt] = sum + m0;
        tile_cnt[nt] = min(16, c - m0);
        ++nt;
      }
      sum += c;
    }
    num_tiles_out[0] = nt;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int a = int(tid); a < num_assign; a += 256) {
    const int e = top_exp[a];
    if (e >= 0 && e < E) {
      const int pos = atomic_fetch_add_explicit(&s_wr[e], 1, memory_order_relaxed);
      sorted_tok[pos] = a / p.moe_top_k;
      sorted_w[pos] = top_w[a];
      tok_sorted_pos[a] = pos;
    } else {
      tok_sorted_pos[a] = -1;
    }
  }
}

inline void dequant_moe_chunk64_half(
    device const uchar* q_ptr,
    device const uchar* s_ptr,
    ulong row,
    int nb,
    int blk,
    int rh,
    int bits,
    int fp16_scales,
    threadgroup half* dst_row) {
  const half sc = half(read_moe_scale(s_ptr, row * ulong(nb) + ulong(blk), fp16_scales));
  const int col_base = rh << 5;
  if (bits == 4) {
    device const uint4* qp = reinterpret_cast<device const uint4*>(q_ptr + row * ulong(nb << 5) + ulong(blk << 5) + ulong(rh << 4));
    const uint4 u = qp[0];
    const uint words[4] = {u.x, u.y, u.z, u.w};
    for (int wi = 0; wi < 4; ++wi) {
      const uint pk = words[wi];
      const half4 lo = (half4(half(int(pk & 0x0Fu)), half(int((pk >> 4) & 0x0Fu)),
                              half(int((pk >> 8) & 0x0Fu)), half(int((pk >> 12) & 0x0Fu))) - 8.0h) * sc;
      const half4 hi = (half4(half(int((pk >> 16) & 0x0Fu)), half(int((pk >> 20) & 0x0Fu)),
                              half(int((pk >> 24) & 0x0Fu)), half(int((pk >> 28) & 0x0Fu))) - 8.0h) * sc;
      *reinterpret_cast<threadgroup half4*>(dst_row + col_base + wi * 8) = lo;
      *reinterpret_cast<threadgroup half4*>(dst_row + col_base + wi * 8 + 4) = hi;
    }
  } else {
    device const uint2* qp = reinterpret_cast<device const uint2*>(q_ptr + row * ulong(nb << 4) + ulong(blk << 4) + ulong(rh << 3));
    const uint2 u = qp[0];
    const uint words[2] = {u.x, u.y};
    for (int wi = 0; wi < 2; ++wi) {
      const uint pk = words[wi];
      for (int j = 0; j < 16; ++j) {
        dst_row[col_base + wi * 16 + j] = half(int((pk >> (2 * j)) & 0x03u) - 2) * sc;
      }
    }
  }
}

kernel void moe_grouped_gate_up_swiglu(
    device const float* x [[buffer(0)]],
    device const uchar* layer_moe [[buffer(1)]],
    device const int* tile_exp [[buffer(2)]],
    device const int* tile_m0 [[buffer(3)]],
    device const int* tile_cnt [[buffer(4)]],
    device const int* num_tiles [[buffer(5)]],
    device const int* sorted_tok [[buffer(6)]],
    constant StepParams& p [[buffer(7)]],
    device half* moe_act_h [[buffer(8)]],
    device const GpuDecodeState* st [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (p.multi_step != 0 && st->stop_reached != 0) return;
  const int t = int(tg_id.y);
  if (t >= num_tiles[0]) return;
  const int r0 = int(tg_id.x) * 32;
  const int moe_i = p.moe_inter;
  if (r0 >= moe_i) return;

  const int e = tile_exp[t];
  const int m0 = tile_m0[t];
  const int cnt = tile_cnt[t];
  const int H = p.H;
  const int nb_h = H >> 6;

  device const uchar* exp_base = layer_moe + ulong(e) * p.moe_expert_stride;
  device const uchar* g_q = exp_base;
  device const uchar* g_sc = exp_base + p.moe_gu_q_bytes;
  device const uchar* u_q = p.moe_fused_gu ? exp_base : (exp_base + p.moe_gu_bytes);
  device const uchar* u_sc = p.moe_fused_gu ? (exp_base + p.moe_gu_q_bytes) : (exp_base + p.moe_gu_bytes + p.moe_up_q_bytes);

  threadgroup union {
    struct {
      half sx[16][68];
      half sw[64][68];
    } h;
    float sc[16][68];
    float small_sx[3][264];
  } tg;

  if (cnt >= 4) {
    const int rn = int(tid) >> 1;
    const int rh = int(tid) & 1;
    const bool is_up = (rn >= 32);
    const int local_r = r0 + (rn & 31);
    const bool valid_w = (local_r < moe_i);
    device const uchar* wq_ptr = is_up ? u_q : g_q;
    device const uchar* ws_ptr = is_up ? u_sc : g_sc;
    const ulong w_row = (is_up && p.moe_fused_gu != 0) ? ulong(moe_i + local_r) : ulong(local_r);

    const int n_base = int(simd_id) * 16;
    simdgroup_float8x8 mc00(0.0f), mc01(0.0f), mc10(0.0f), mc11(0.0f);

    for (int blk = 0; blk < nb_h; ++blk) {
      const int k0 = blk << 6;
      for (int i = int(tid); i < 256; i += 128) {
        const int ts = i >> 4;
        const int kk = (i & 15) << 2;
        float4 fv = float4(0.0f);
        if (ts < cnt) {
          const int tok = sorted_tok[m0 + ts];
          fv = *reinterpret_cast<device const float4*>(x + ulong(tok) * ulong(H) + ulong(k0 + kk));
        }
        *reinterpret_cast<threadgroup half4*>(&tg.h.sx[ts][kk]) = half4(fv);
      }
      if (valid_w) {
        dequant_moe_chunk64_half(wq_ptr, ws_ptr, w_row, nb_h, blk, rh, p.moe_bits, p.moe_fp16_scales, &tg.h.sw[rn][0]);
      } else {
        const int col_base = rh << 5;
        for (int j = 0; j < 32; j += 4) {
          *reinterpret_cast<threadgroup half4*>(&tg.h.sw[rn][col_base + j]) = half4(0.0h);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const bool has_m1 = (cnt > 8);
      for (int k_sub = 0; k_sub < 64; k_sub += 8) {
        simdgroup_half8x8 ma0, mb0, mb1;
        simdgroup_load(ma0, &tg.h.sx[0][k_sub], 68, ulong2(0, 0), false);
        simdgroup_load(mb0, &tg.h.sw[n_base + 0][k_sub], 68, ulong2(0, 0), true);
        simdgroup_load(mb1, &tg.h.sw[n_base + 8][k_sub], 68, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(mc00, ma0, mb0, mc00);
        simdgroup_multiply_accumulate(mc01, ma0, mb1, mc01);
        if (has_m1) {
          simdgroup_half8x8 ma1;
          simdgroup_load(ma1, &tg.h.sx[8][k_sub], 68, ulong2(0, 0), false);
          simdgroup_multiply_accumulate(mc10, ma1, mb0, mc10);
          simdgroup_multiply_accumulate(mc11, ma1, mb1, mc11);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(mc00, &tg.sc[0][n_base + 0], 68, ulong2(0, 0), false);
    simdgroup_store(mc01, &tg.sc[0][n_base + 8], 68, ulong2(0, 0), false);
    if (cnt > 8) {
      simdgroup_store(mc10, &tg.sc[8][n_base + 0], 68, ulong2(0, 0), false);
      simdgroup_store(mc11, &tg.sc[8][n_base + 8], 68, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int out_elems = cnt * 32;
    for (int idx = int(tid); idx < out_elems; idx += 128) {
      const int ts = idx >> 5;
      const int c = idx & 31;
      const int out_r = r0 + c;
      if (out_r < moe_i) {
        const float g = tg.sc[ts][c];
        const float u = tg.sc[ts][32 + c];
        moe_act_h[ulong(m0 + ts) * ulong(moe_i) + ulong(out_r)] = half((g / (1.0f + exp(-g))) * u);
      }
    }
    return;
  }

  // Small M_e (cnt = 1..3) fast path: 4 simdgroups x 8 rows/simdgroup = 32 rows, 4 lanes per row.
  const int row_sub = int(lane) >> 2;
  const int b_sub = int(lane) & 3;
  const int local_r = r0 + int(simd_id) * 8 + row_sub;
  const bool valid = (local_r < moe_i);
  const ulong u_row = p.moe_fused_gu ? ulong(moe_i + local_r) : ulong(local_r);

  float ag[3] = {0.0f, 0.0f, 0.0f};
  float au[3] = {0.0f, 0.0f, 0.0f};
  for (int b0 = 0; b0 < nb_h; b0 += 4) {
    const int chunk_b = min(4, nb_h - b0);
    const int chunk_f4 = chunk_b * 16;
    const int total_f4 = cnt * chunk_f4;
    for (int idx = int(tid); idx < total_f4; idx += 128) {
      const int ts = idx / chunk_f4;
      const int kf4 = idx % chunk_f4;
      const int tok = sorted_tok[m0 + ts];
      const float4 fv = *reinterpret_cast<device const float4*>(x + ulong(tok) * ulong(H) + ulong((b0 << 6) + (kf4 << 2)));
      const int kk = kf4 << 2;
      tg.small_sx[ts][kk + 0] = fv.x;
      tg.small_sx[ts][kk + 1] = fv.y;
      tg.small_sx[ts][kk + 2] = fv.z;
      tg.small_sx[ts][kk + 3] = fv.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid && b_sub < chunk_b) {
      const int gb = b0 + b_sub;
      const float gs = read_moe_scale(g_sc, ulong(local_r) * ulong(nb_h) + ulong(gb), p.moe_fp16_scales);
      const float us = read_moe_scale(u_sc, u_row * ulong(nb_h) + ulong(gb), p.moe_fp16_scales);
      const int k_base = b_sub << 6;
      if (p.moe_bits == 4) {
        const int rw = nb_h << 3;
        device const uint* gq = reinterpret_cast<device const uint*>(g_q) + ulong(local_r) * ulong(rw) + ulong(gb * 8);
        device const uint* uq = reinterpret_cast<device const uint*>(u_q) + u_row * ulong(rw) + ulong(gb * 8);
        for (int w = 0; w < 8; ++w) {
          const uint pg = gq[w], pu = uq[w];
          for (int j = 0; j < 8; ++j) {
            const float wg = float(int((pg >> (4 * j)) & 0x0Fu) - 8) * gs;
            const float wu = float(int((pu >> (4 * j)) & 0x0Fu) - 8) * us;
            const int kk = k_base + w * 8 + j;
            for (int ts = 0; ts < cnt; ++ts) {
              const float xv = tg.small_sx[ts][kk];
              ag[ts] += wg * xv;
              au[ts] += wu * xv;
            }
          }
        }
      } else {
        const int rw = nb_h << 2;
        device const uint* gq = reinterpret_cast<device const uint*>(g_q) + ulong(local_r) * ulong(rw) + ulong(gb * 4);
        device const uint* uq = reinterpret_cast<device const uint*>(u_q) + u_row * ulong(rw) + ulong(gb * 4);
        for (int w = 0; w < 4; ++w) {
          const uint pg = gq[w], pu = uq[w];
          for (int j = 0; j < 16; ++j) {
            const float wg = float(int((pg >> (2 * j)) & 0x03u) - 2) * gs;
            const float wu = float(int((pu >> (2 * j)) & 0x03u) - 2) * us;
            const int kk = k_base + w * 16 + j;
            for (int ts = 0; ts < cnt; ++ts) {
              const float xv = tg.small_sx[ts][kk];
              ag[ts] += wg * xv;
              au[ts] += wu * xv;
            }
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int ts = 0; ts < cnt; ++ts) {
    float g = ag[ts], u = au[ts];
    g += simd_shuffle_xor(g, 2);
    g += simd_shuffle_xor(g, 1);
    u += simd_shuffle_xor(u, 2);
    u += simd_shuffle_xor(u, 1);
    if (valid && b_sub == 0) {
      moe_act_h[ulong(m0 + ts) * ulong(moe_i) + ulong(local_r)] = half((g / (1.0f + exp(-g))) * u);
    }
  }
}

kernel void moe_grouped_down(
    device const half* moe_act_h [[buffer(0)]],
    device const uchar* layer_moe [[buffer(1)]],
    device const int* tile_exp [[buffer(2)]],
    device const int* tile_m0 [[buffer(3)]],
    device const int* tile_cnt [[buffer(4)]],
    device const int* num_tiles [[buffer(5)]],
    device const float* sorted_w [[buffer(6)]],
    constant StepParams& p [[buffer(7)]],
    device float* moe_down [[buffer(8)]],
    device const GpuDecodeState* st [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (p.multi_step != 0 && st->stop_reached != 0) return;
  const int t = int(tg_id.y);
  if (t >= num_tiles[0]) return;
  const int r0 = int(tg_id.x) * 64;
  const int H = p.H;
  if (r0 >= H) return;

  const int e = tile_exp[t];
  const int m0 = tile_m0[t];
  const int cnt = tile_cnt[t];
  const int moe_i = p.moe_inter;
  const int nb_i = moe_i >> 6;

  device const uchar* down_base = layer_moe + ulong(e) * p.moe_expert_stride + p.moe_down_off;
  device const uchar* d_sc = down_base + p.moe_down_q_bytes;

  threadgroup union {
    struct {
      half sx[16][68];
      half sw[64][68];
    } h;
    float sc[16][68];
    float small_sx[3][264];
  } tg;

  if (cnt >= 4) {
    const int rn = int(tid) >> 1;
    const int rh = int(tid) & 1;
    const int w_row = r0 + rn;
    const bool valid_w = (w_row < H);
    const int n_base = int(simd_id) * 16;
    simdgroup_float8x8 mc00(0.0f), mc01(0.0f), mc10(0.0f), mc11(0.0f);

    for (int blk = 0; blk < nb_i; ++blk) {
      const int k0 = blk << 6;
      for (int i = int(tid); i < 256; i += 128) {
        const int ts = i >> 4;
        const int kk = (i & 15) << 2;
        if (ts < cnt) {
          *reinterpret_cast<threadgroup half4*>(&tg.h.sx[ts][kk]) =
              *reinterpret_cast<device const half4*>(moe_act_h + ulong(m0 + ts) * ulong(moe_i) + ulong(k0 + kk));
        } else {
          *reinterpret_cast<threadgroup half4*>(&tg.h.sx[ts][kk]) = half4(0.0h);
        }
      }
      if (valid_w) {
        dequant_moe_chunk64_half(down_base, d_sc, ulong(w_row), nb_i, blk, rh, p.moe_bits, p.moe_fp16_scales, &tg.h.sw[rn][0]);
      } else {
        const int col_base = rh << 5;
        for (int j = 0; j < 32; j += 4) {
          *reinterpret_cast<threadgroup half4*>(&tg.h.sw[rn][col_base + j]) = half4(0.0h);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const bool has_m1 = (cnt > 8);
      for (int k_sub = 0; k_sub < 64; k_sub += 8) {
        simdgroup_half8x8 ma0, mb0, mb1;
        simdgroup_load(ma0, &tg.h.sx[0][k_sub], 68, ulong2(0, 0), false);
        simdgroup_load(mb0, &tg.h.sw[n_base + 0][k_sub], 68, ulong2(0, 0), true);
        simdgroup_load(mb1, &tg.h.sw[n_base + 8][k_sub], 68, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(mc00, ma0, mb0, mc00);
        simdgroup_multiply_accumulate(mc01, ma0, mb1, mc01);
        if (has_m1) {
          simdgroup_half8x8 ma1;
          simdgroup_load(ma1, &tg.h.sx[8][k_sub], 68, ulong2(0, 0), false);
          simdgroup_multiply_accumulate(mc10, ma1, mb0, mc10);
          simdgroup_multiply_accumulate(mc11, ma1, mb1, mc11);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(mc00, &tg.sc[0][n_base + 0], 68, ulong2(0, 0), false);
    simdgroup_store(mc01, &tg.sc[0][n_base + 8], 68, ulong2(0, 0), false);
    if (cnt > 8) {
      simdgroup_store(mc10, &tg.sc[8][n_base + 0], 68, ulong2(0, 0), false);
      simdgroup_store(mc11, &tg.sc[8][n_base + 8], 68, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int out_elems = cnt * 64;
    for (int idx = int(tid); idx < out_elems; idx += 128) {
      const int ts = idx >> 6;
      const int c = idx & 63;
      const int out_r = r0 + c;
      if (out_r < H) {
        moe_down[ulong(m0 + ts) * ulong(H) + ulong(out_r)] = tg.sc[ts][c] * sorted_w[m0 + ts];
      }
    }
    return;
  }

  // Small M_e (cnt = 1..3) path: 2 passes of 32 rows.
  const int row_sub = int(lane) >> 2;
  const int b_sub = int(lane) & 3;
  const int row_a = r0 + int(simd_id) * 8 + row_sub;
  const int row_b = r0 + 32 + int(simd_id) * 8 + row_sub;
  float acc0[3] = {0.0f, 0.0f, 0.0f};
  float acc1[3] = {0.0f, 0.0f, 0.0f};

  for (int b0 = 0; b0 < nb_i; b0 += 4) {
    const int chunk_b = min(4, nb_i - b0);
    const int chunk_f4 = chunk_b * 16;
    const int total_f4 = cnt * chunk_f4;
    for (int idx = int(tid); idx < total_f4; idx += 128) {
      const int ts = idx / chunk_f4;
      const int kf4 = idx % chunk_f4;
      const half4 hv = *reinterpret_cast<device const half4*>(moe_act_h + ulong(m0 + ts) * ulong(moe_i) + ulong((b0 << 6) + (kf4 << 2)));
      const int kk = kf4 << 2;
      tg.small_sx[ts][kk + 0] = float(hv.x);
      tg.small_sx[ts][kk + 1] = float(hv.y);
      tg.small_sx[ts][kk + 2] = float(hv.z);
      tg.small_sx[ts][kk + 3] = float(hv.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (b_sub < chunk_b) {
      const int gb = b0 + b_sub;
      const int k_base = b_sub << 6;
      auto accumRow = [&](int rr, thread float* out_acc) {
        if (rr >= H) return;
        const float sc = read_moe_scale(d_sc, ulong(rr) * ulong(nb_i) + ulong(gb), p.moe_fp16_scales);
        if (p.moe_bits == 4) {
          const int rw = nb_i << 3;
          device const uint* rq = reinterpret_cast<device const uint*>(down_base) + ulong(rr) * ulong(rw) + ulong(gb * 8);
          for (int w = 0; w < 8; ++w) {
            const uint pk = rq[w];
            for (int j = 0; j < 8; ++j) {
              const float wv = float(int((pk >> (4 * j)) & 0x0Fu) - 8) * sc;
              const int kk = k_base + w * 8 + j;
              for (int ts = 0; ts < cnt; ++ts) out_acc[ts] += wv * tg.small_sx[ts][kk];
            }
          }
        } else {
          const int rw = nb_i << 2;
          device const uint* rq = reinterpret_cast<device const uint*>(down_base) + ulong(rr) * ulong(rw) + ulong(gb * 4);
          for (int w = 0; w < 4; ++w) {
            const uint pk = rq[w];
            for (int j = 0; j < 16; ++j) {
              const float wv = float(int((pk >> (2 * j)) & 0x03u) - 2) * sc;
              const int kk = k_base + w * 16 + j;
              for (int ts = 0; ts < cnt; ++ts) out_acc[ts] += wv * tg.small_sx[ts][kk];
            }
          }
        }
      };
      accumRow(row_a, acc0);
      accumRow(row_b, acc1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int ts = 0; ts < cnt; ++ts) {
    float v0 = acc0[ts], v1 = acc1[ts];
    v0 += simd_shuffle_xor(v0, 2);
    v0 += simd_shuffle_xor(v0, 1);
    v1 += simd_shuffle_xor(v1, 2);
    v1 += simd_shuffle_xor(v1, 1);
    if (b_sub == 0) {
      const float w = sorted_w[m0 + ts];
      if (row_a < H) moe_down[ulong(m0 + ts) * ulong(H) + ulong(row_a)] = v0 * w;
      if (row_b < H) moe_down[ulong(m0 + ts) * ulong(H) + ulong(row_b)] = v1 * w;
    }
  }
}

kernel void moe_reduce_add(
    device const float* moe_down [[buffer(0)]],
    device const int* tok_sorted_pos [[buffer(1)]],
    constant StepParams& p [[buffer(2)]],
    device float* branch [[buffer(3)]],
    device const GpuDecodeState* st [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  if (p.multi_step != 0 && st->stop_reached != 0) return;
  const int idx = int(gid);
  if (idx >= p.S * p.H) return;
  const int m = idx / p.H;
  const int d = idx % p.H;
  float sum = 0.0f;
  const int base_a = m * p.moe_top_k;
  for (int k = 0; k < p.moe_top_k; ++k) {
    const int spos = tok_sorted_pos[base_a + k];
    if (spos >= 0) {
      sum += moe_down[ulong(spos) * ulong(p.H) + ulong(d)];
    }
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

// --- Fused Online Argmax LM Head (Zero [M_lm, V] Logits Allocation) ---

kernel void shortlist_lm_head_q4_gemv_argmax(
    device const float* hidden [[buffer(0)]],
    device const uint* lm_q4 [[buffer(1)]],
    device const float* lm_scales [[buffer(2)]],
    device const int* shortlist_ids [[buffer(3)]],
    device const uint* pen_bits [[buffer(4)]],
    device const int* lm_slots [[buffer(5)]],
    device const int* extra_pen_ids [[buffer(6)]],
    device const int* extra_pen_offs [[buffer(7)]],
    device const int* extra_pen_cnts [[buffer(8)]],
    device const int* draft_check_toks [[buffer(9)]],
    device float* draft_logits_out [[buffer(10)]],
    constant StepParams& p [[buffer(11)]],
    device float* stage_vals [[buffer(12)]],
    device int* stage_keys [[buffer(13)]],
    device const GpuDecodeState* st [[buffer(14)]],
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
  device const uint* pf = pen_bits + ulong(slot) * ulong(p.pen_words_per_slot);
  const int ex_off = (p.has_slot_arrays && p.multi_step == 0) ? extra_pen_offs[0] : 0;
  const int ex_cnt = (p.multi_step != 0) ? 1 : (p.has_slot_arrays ? extra_pen_cnts[0] : p.S);
  const int d_chk = (p.has_judge != 0) ? draft_check_toks[0] : -1;

  acc0 = simd_sum(acc0);
  acc1 = simd_sum(acc1);

  threadgroup float s_vals[16];
  threadgroup int s_keys[16];
  if (lane == 0) {
    if (vk0) {
      const float v = apply_rep_penalty_bits(acc0, v0, pf, extra_pen_ids + ex_off, ex_cnt, p.rep_penalty);
      if (p.has_judge != 0 && v0 == d_chk) draft_logits_out[0] = v;
      s_vals[simd_id * 2] = v;
      s_keys[simd_id * 2] = k0_row;
    } else {
      s_vals[simd_id * 2] = -INFINITY;
      s_keys[simd_id * 2] = INT_MAX;
    }
    if (vk1) {
      const float v = apply_rep_penalty_bits(acc1, v1, pf, extra_pen_ids + ex_off, ex_cnt, p.rep_penalty);
      if (p.has_judge != 0 && v1 == d_chk) draft_logits_out[0] = v;
      s_vals[simd_id * 2 + 1] = v;
      s_keys[simd_id * 2 + 1] = k1_row;
    } else {
      s_vals[simd_id * 2 + 1] = -INFINITY;
      s_keys[simd_id * 2 + 1] = INT_MAX;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0) {
    float bv = s_vals[0];
    int bk = s_keys[0];
    for (int i = 1; i < 16; ++i) {
      if (s_vals[i] > bv || (s_vals[i] == bv && s_keys[i] < bk)) { bv = s_vals[i]; bk = s_keys[i]; }
    }
    stage_vals[tg_id] = bv;
    stage_keys[tg_id] = bk;
  }
}

kernel void lm_head_simd32x64_argmax(
    device const float* hidden [[buffer(0)]],
    device const uint* lm_q4 [[buffer(1)]],
    device const float* lm_scales [[buffer(2)]],
    device const int* shortlist_ids [[buffer(3)]],
    device const uint* pen_bits [[buffer(4)]],
    device const int* lm_slots [[buffer(5)]],
    device const int* extra_pen_ids [[buffer(6)]],
    device const int* extra_pen_offs [[buffer(7)]],
    device const int* extra_pen_cnts [[buffer(8)]],
    device const int* draft_check_toks [[buffer(9)]],
    device float* draft_logits_out [[buffer(10)]],
    constant StepParams& p [[buffer(11)]],
    device float* stage_vals [[buffer(12)]],
    device int* stage_keys [[buffer(13)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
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
  const int rn = int(tid) >> 1;
  const int rh = int(tid) & 1;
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
      const int rv = p.has_shortlist ? shortlist_ids[kr] : kr;
      const int slot = p.has_slot_arrays ? lm_slots[m] : 0;
      device const uint* pf = pen_bits + ulong(slot) * ulong(p.pen_words_per_slot);
      const int ex_off = p.has_slot_arrays ? extra_pen_offs[m] : 0;
      const int ex_cnt = p.has_slot_arrays ? extra_pen_cnts[m] : (m + 1);
      const float val = apply_rep_penalty_bits(tg.sc_out[ts][r], rv, pf, extra_pen_ids + ex_off, ex_cnt, p.rep_penalty);
      if (p.has_judge != 0 && rv == draft_check_toks[m]) draft_logits_out[m] = val;
      tg.sc_out[ts][r] = val;
    } else {
      tg.sc_out[ts][r] = -INFINITY;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int ts = int(simd_id); ts < tile_m; ts += 4) {
    const float v0 = tg.sc_out[ts][lane];
    const float v1 = tg.sc_out[ts][lane + 32];
    const float bv = (v0 >= v1) ? v0 : v1;
    const int bk = (v0 >= v1) ? (n0 + int(lane)) : (n0 + int(lane) + 32);
    const float gb = simd_max(bv);
    const int win_k = simd_min((bv == gb) ? bk : INT_MAX);
    if (lane == 0) {
      const ulong out_off = ulong(m0 + ts) * ulong(p.argmax_chunks) + ulong(tg_id.x);
      stage_vals[out_off] = gb;
      stage_keys[out_off] = win_k;
    }
  }
}

kernel void argmax_stage2(
    device const float* stage_vals [[buffer(0)]],
    device const int* stage_keys [[buffer(1)]],
    device const int* shortlist_ids [[buffer(2)]],
    constant StepParams& p [[buffer(3)]],
    device int* out_tokens [[buffer(4)]],
    device float* out_best_logits [[buffer(5)]],
    device const GpuDecodeState* st [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
  if (p.multi_step != 0 && st->stop_reached != 0) return;
  const int s = int(tg_id);
  if (s >= p.M_lm) return;
  device const float* sv = stage_vals + ulong(s) * ulong(p.argmax_chunks);
  device const int* sk = stage_keys + ulong(s) * ulong(p.argmax_chunks);

  float best_v = -INFINITY;
  int best_k = INT_MAX;
  for (int i = int(tid); i < p.argmax_chunks; i += int(tg_size)) {
    const float val = sv[i];
    const int key = sk[i];
    if (val > best_v || (val == best_v && key < best_k)) {
      best_v = val;
      best_k = key;
    }
  }
  threadgroup float s_vals[256];
  threadgroup int s_keys[256];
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
    if (p.has_judge != 0) out_best_logits[s] = s_vals[0];
  }
}
)MSL";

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
  int num_layers;
  int layer_idx;
  int num_q_heads;
  int num_kv_heads;
  int head_dim;
  int max_seq;
  int past_len;
  int shared_pref_len;
  int num_splits;
  int count;
  int has_bias;
  int has_shortlist;
  int argmax_chunks;
  int multi_step;
  int M_lm;
  int pen_words_per_slot;
  int num_experts;
  int moe_inter;
  int moe_top_k;
  int moe_bits;
  int moe_fp16_scales;
  int moe_fused_gu;
  int moe_min_topk;
  int norm_topk_prob;
  int has_slot_arrays;
  int has_judge;
  int qk_norm_before_rope;
  float eps;
  float rep_penalty;
  float routed_scaling_factor;
  float moe_topk_threshold;
};
static_assert(sizeof(StepParamsHost) == 192, "StepParamsHost size mismatch");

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

struct MetalMoeHeader {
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
static_assert(sizeof(MetalMoeHeader) == 4096, "MetalMoeHeader must be 4096 bytes");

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
  int plen = 0;
  id<MTLBuffer> k_buf = nil;
  id<MTLBuffer> v_buf = nil;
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
    pso_q4_simd_ = makePso("q4_gemm_simd16x32");
    pso_q4_simd32_ = makePso("q4_gemm_simd32x64");
    pso_rope_write_kv_ = makePso("hunyuan_rope_qk_norm_write_kv");
    pso_gqa_split_ = makePso("gqa_attention_f16_split");
    pso_gqa_reduce_ = makePso("gqa_split_reduce");
    pso_swiglu_ = makePso("swiglu_kernel");
    pso_moe_router_ = makePso("moe_router_topk");
    pso_moe_sched_ = makePso("moe_count_and_schedule");
    pso_moe_gu_ = makePso("moe_grouped_gate_up_swiglu");
    pso_moe_down_ = makePso("moe_grouped_down");
    pso_moe_reduce_ = makePso("moe_reduce_add");
    pso_gather_rows_ = makePso("gather_rows");
    pso_lm_head_gemv_ = makePso("shortlist_lm_head_q4_gemv_argmax");
    pso_lm_head_simd32_ = makePso("lm_head_simd32x64_argmax");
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
    dummy_buf_ = [device_ newBufferWithLength:256 options:MTLResourceStorageModeShared];
    dec_state_buf_ = [device_ newBufferWithLength:sizeof(GpuDecodeStateHost) options:MTLResourceStorageModeShared];
    std::memset([dec_state_buf_ contents], 0, sizeof(GpuDecodeStateHost));
    ensureKvSlots(1, 256);
    ensurePenBitsSlots(1);
    ensureScratch(16, 16);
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
    int max_local_seq = 0;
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
      const int total_need = static_cast<int>(eff_prefixes[i].size() + eff_suffixes[i].size() + req.items[i].maxNewTokens + spec_k_max + 16);
      if (total_need > max_seq_) throw std::runtime_error("Prompt + generation exceeds allocated Metal max_seq");
      const int local_need = static_cast<int>(eff_suffixes[i].size() + req.items[i].maxNewTokens + spec_k_max + 16);
      max_local_seq = std::max(max_local_seq, std::max(local_need, static_cast<int>(eff_prefixes[i].size())));
    }

    ensureKvSlots(B, max_local_seq);
    const bool do_rep = (req.repetitionPenalty != 1.0f);
    ensurePenBitsSlots(do_rep ? B : 1);
    auto* pen_host = static_cast<std::uint32_t*>([pen_bits_buf_ contents]);
    if (do_rep) {
      std::memset(pen_host, 0, B * static_cast<std::size_t>(pen_words_per_slot_) * sizeof(std::uint32_t));
    }

    std::vector<id<MTLBuffer>> item_sl_buf(B, dummy_buf_);
    std::vector<int> item_sl_cnt(B, cfg_.vocabSize);
    std::vector<std::uint8_t> item_has_sl(B, 0);
    for (std::size_t i = 0; i < B; ++i) {
      const auto& sl_vec = !req.items[i].shortlistIds.empty() ? req.items[i].shortlistIds : req.shortlistIds;
      if (!sl_vec.empty()) {
        item_sl_buf[i] = getOrUploadShortlist(sl_vec);
        item_sl_cnt[i] = static_cast<int>(sl_vec.size());
        item_has_sl[i] = 1;
      }
    }

    const std::size_t max_step_m = std::max({static_cast<std::size_t>(max_prefix_len), sum_suf_and_draft, B * (1 + spec_k_max), std::size_t(16)});
    ensureScratch(max_step_m, max_step_m);

    std::unordered_set<std::int32_t> stop_set(req.stopIds.begin(), req.stopIds.end());
    auto is_stop = [&](std::int32_t tok) { return tok == req.eosTokenId || stop_set.count(tok) != 0; };

    const float moe_thresh = req.moeTopKThreshold;
    const int moe_min_k = req.moeMinTopK > 0 ? req.moeMinTopK : 2;
    const std::size_t prefix_cap = std::max<std::size_t>(128, B + 16);

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int> past_lens(B, 0);
    std::vector<MetalPrefixEntry*> slot_entries(B, nullptr);

    // 1) Shared / Per-item Read-Only Prefix KV Lookup / Prefill.
    for (std::size_t i = 0; i < B; ++i) {
      if (eff_prefixes[i].empty()) continue;
      const int plen = static_cast<int>(eff_prefixes[i].size());
      const std::uint64_t h = hashPrefix32(eff_prefixes[i]);
      MetalPrefixEntry* hit = lookupPrefix(eff_prefixes[i], h);
      if (hit) {
        if (i == 0) prefix_hit = true;
      } else {
        std::vector<std::int32_t> pos_buf(plen);
        std::vector<int> slot_buf(plen, 0);
        std::vector<int> wpos_buf(plen);
        for (int k = 0; k < plen; ++k) { pos_buf[k] = k; wpos_buf[k] = k; }

        forwardTokens(eff_prefixes[i].data(), pos_buf.data(), slot_buf.data(), wpos_buf.data(), plen,
                      nullptr, nullptr, nullptr, nullptr, nullptr,
                      nullptr, nullptr, nullptr, nullptr, 0,
                      req.repetitionPenalty, moe_thresh, moe_min_k,
                      dummy_buf_, dummy_buf_, 0, nullptr, nullptr, nullptr);
        forward_calls++;

        MetalPrefixEntry entry;
        entry.hash = h;
        entry.prefixIds = eff_prefixes[i];
        entry.plen = plen;
        const std::size_t kv_bytes = static_cast<std::size_t>(cfg_.numHiddenLayers) * cfg_.numKeyValueHeads * plen * cfg_.headDim * sizeof(std::uint16_t);
        entry.k_buf = [device_ newBufferWithLength:kv_bytes options:MTLResourceStorageModeShared];
        entry.v_buf = [device_ newBufferWithLength:kv_bytes options:MTLResourceStorageModeShared];
        auto* ek = static_cast<std::uint16_t*>([entry.k_buf contents]);
        auto* ev = static_cast<std::uint16_t*>([entry.v_buf contents]);
        for (int l = 0; l < cfg_.numHiddenLayers; ++l) {
          const auto* sk = static_cast<const std::uint16_t*>([k_caches_[l] contents]);
          const auto* sv = static_cast<const std::uint16_t*>([v_caches_[l] contents]);
          for (int kvh = 0; kvh < cfg_.numKeyValueHeads; ++kvh) {
            const std::size_t src_off = static_cast<std::size_t>(kvh) * kv_seq_cap_ * cfg_.headDim;
            const std::size_t dst_off = (static_cast<std::size_t>(l) * cfg_.numKeyValueHeads + kvh) * plen * cfg_.headDim;
            std::memcpy(ek + dst_off, sk + src_off, static_cast<std::size_t>(plen) * cfg_.headDim * sizeof(std::uint16_t));
            std::memcpy(ev + dst_off, sv + src_off, static_cast<std::size_t>(plen) * cfg_.headDim * sizeof(std::uint16_t));
          }
        }
        while (prefix_lru_.size() >= prefix_cap) prefix_lru_.pop_back();
        prefix_lru_.push_front(std::move(entry));
        hit = &prefix_lru_.front();
      }
      slot_entries[i] = hit;
      past_lens[i] = plen;
      if (do_rep) {
        std::uint32_t* pf = pen_host + i * static_cast<std::size_t>(pen_words_per_slot_);
        for (std::int32_t tok : eff_prefixes[i]) {
          if (tok >= 0 && tok < cfg_.vocabSize) pf[tok >> 5] |= (1u << (tok & 31));
        }
      }
    }

    // Bind shared prefix zero-copy if all slots share the exact same prefix entry; else pack unique prefixes once.
    id<MTLBuffer> active_pref_k = dummy_buf_;
    id<MTLBuffer> active_pref_v = dummy_buf_;
    int shared_pref_len = -1;
    {
      bool all_same = true;
      for (std::size_t i = 1; i < B; ++i) {
        if (slot_entries[i] != slot_entries[0]) { all_same = false; break; }
      }
      if (all_same) {
        if (slot_entries[0]) {
          active_pref_k = slot_entries[0]->k_buf;
          active_pref_v = slot_entries[0]->v_buf;
          shared_pref_len = slot_entries[0]->plen;
        } else {
          shared_pref_len = 0;
        }
      } else {
        std::unordered_map<MetalPrefixEntry*, int> uniq_tok_off;
        int total_pref_toks = 0;
        for (std::size_t i = 0; i < B; ++i) {
          if (slot_entries[i] && uniq_tok_off.find(slot_entries[i]) == uniq_tok_off.end()) {
            uniq_tok_off[slot_entries[i]] = total_pref_toks;
            total_pref_toks += slot_entries[i]->plen;
          }
        }
        const std::size_t pack_bytes = std::max<std::size_t>(1, total_pref_toks) * cfg_.numHiddenLayers * cfg_.numKeyValueHeads * cfg_.headDim * sizeof(std::uint16_t);
        ensureBatchPrefCap(pack_bytes, B);
        auto* bk = static_cast<std::uint16_t*>([batch_pref_k_buf_ contents]);
        auto* bv = static_cast<std::uint16_t*>([batch_pref_v_buf_ contents]);
        const std::size_t layer_kv_stride = static_cast<std::size_t>(cfg_.numHiddenLayers) * cfg_.numKeyValueHeads * cfg_.headDim;
        for (const auto& kv : uniq_tok_off) {
          const MetalPrefixEntry* e = kv.first;
          const std::size_t off_elems = static_cast<std::size_t>(kv.second) * layer_kv_stride;
          const std::size_t copy_bytes = static_cast<std::size_t>(e->plen) * layer_kv_stride * sizeof(std::uint16_t);
          std::memcpy(bk + off_elems, [e->k_buf contents], copy_bytes);
          std::memcpy(bv + off_elems, [e->v_buf contents], copy_bytes);
        }
        auto* h_offs = static_cast<int*>([slot_pref_offs_buf_ contents]);
        auto* h_lens = static_cast<int*>([slot_pref_lens_buf_ contents]);
        for (std::size_t i = 0; i < B; ++i) {
          h_offs[i] = slot_entries[i] ? uniq_tok_off[slot_entries[i]] : 0;
          h_lens[i] = slot_entries[i] ? slot_entries[i]->plen : 0;
        }
        active_pref_k = batch_pref_k_buf_;
        active_pref_v = batch_pref_v_buf_;
        shared_pref_len = -1;
      }
    }

    // 2) Packed Batched Suffix + 1-Shot Draft Prefill.
    std::vector<std::int32_t> pack_toks, pack_pos, extra_pen_ids, pre_draft_checks;
    std::vector<int> pack_slots, pack_wpos, pack_lm_idx, pack_lm_slots, ex_offs, ex_cnts;
    std::vector<id<MTLBuffer>> pre_lm_sl_buf;
    std::vector<int> pre_lm_sl_cnt;
    std::vector<std::uint8_t> pre_lm_has_sl;
    std::vector<int> item_lm_start(B), item_lm_count(B);

    for (std::size_t s = 0; s < B; ++s) {
      const int tok_off = static_cast<int>(pack_toks.size());
      const int ex_off = static_cast<int>(extra_pen_ids.size());
      const int slen = static_cast<int>(eff_suffixes[s].size());
      const int d_len = oneshot_draft_lens[s];
      for (int i = 0; i < slen; ++i) {
        pack_toks.push_back(eff_suffixes[s][i]);
        pack_pos.push_back(past_lens[s] + i);
        pack_slots.push_back(static_cast<int>(s));
        pack_wpos.push_back(past_lens[s] + i);
        extra_pen_ids.push_back(eff_suffixes[s][i]);
      }
      for (int i = 0; i < d_len; ++i) {
        const std::int32_t dt = static_cast<std::int32_t>(req.items[s].draftIds[i]);
        pack_toks.push_back(dt);
        pack_pos.push_back(past_lens[s] + slen + i);
        pack_slots.push_back(static_cast<int>(s));
        pack_wpos.push_back(past_lens[s] + slen + i);
        extra_pen_ids.push_back(dt);
      }

      item_lm_start[s] = static_cast<int>(pack_lm_idx.size());
      item_lm_count[s] = 1 + d_len;
      for (int j = 0; j <= d_len; ++j) {
        pack_lm_idx.push_back(tok_off + slen - 1 + j);
        pack_lm_slots.push_back(static_cast<int>(s));
        pre_lm_sl_buf.push_back(item_sl_buf[s]);
        pre_lm_sl_cnt.push_back(item_sl_cnt[s]);
        pre_lm_has_sl.push_back(item_has_sl[s]);
        ex_offs.push_back(ex_off);
        ex_cnts.push_back(slen + j);
        pre_draft_checks.push_back((j < d_len && req.specJudgeMargin > 0.0f)
                                       ? static_cast<std::int32_t>(req.items[s].draftIds[j])
                                       : -1);
      }
    }

    const int M_pre_lm = static_cast<int>(pack_lm_idx.size());
    std::vector<std::int32_t> pre_preds(M_pre_lm, 0);
    std::vector<float> pre_pred_logits(M_pre_lm, 0.0f);
    std::vector<float> pre_draft_logits(M_pre_lm, -INFINITY);

    forwardTokens(pack_toks.data(), pack_pos.data(), pack_slots.data(), pack_wpos.data(), static_cast<int>(pack_toks.size()),
                  pack_lm_idx.data(), pack_lm_slots.data(), pre_lm_sl_buf.data(), pre_lm_sl_cnt.data(), pre_lm_has_sl.data(),
                  extra_pen_ids.data(), ex_offs.data(), ex_cnts.data(),
                  (req.specJudgeMargin > 0.0f) ? pre_draft_checks.data() : nullptr,
                  M_pre_lm, req.repetitionPenalty, moe_thresh, moe_min_k,
                  active_pref_k, active_pref_v, shared_pref_len,
                  pre_preds.data(),
                  (req.specJudgeMargin > 0.0f) ? pre_pred_logits.data() : nullptr,
                  (req.specJudgeMargin > 0.0f) ? pre_draft_logits.data() : nullptr);
    forward_calls++;

    std::vector<GpuDraftMatcher> matchers(B);
    for (std::size_t s = 0; s < B; ++s) {
      if (!req.items[s].draftIds.empty()) matchers[s].reset(req.items[s].draftIds);
    }

    std::vector<std::int32_t> cur_toks(B, 0);
    for (std::size_t s = 0; s < B; ++s) {
      const int lm0 = item_lm_start[s];
      const int d_len = oneshot_draft_lens[s];
      const int slen = static_cast<int>(eff_suffixes[s].size());
      if (do_rep) {
        std::uint32_t* pf = pen_host + s * static_cast<std::size_t>(pen_words_per_slot_);
        for (std::int32_t tok : eff_suffixes[s]) {
          if (tok >= 0 && tok < cfg_.vocabSize) pf[tok >> 5] |= (1u << (tok & 31));
        }
      }
      int accepted = 0;
      std::int32_t bonus_tok = pre_preds[lm0];
      for (int j = 0; j < d_len; ++j) {
        const std::int32_t d_tok = static_cast<std::int32_t>(req.items[s].draftIds[j]);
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
      past_lens[s] += slen + accepted;
      bool hit_stop = false;
      for (int j = 0; j < accepted; ++j) {
        const std::int32_t dt = static_cast<std::int32_t>(req.items[s].draftIds[j]);
        if (do_rep && dt >= 0 && dt < cfg_.vocabSize) {
          pen_host[s * static_cast<std::size_t>(pen_words_per_slot_) + (dt >> 5)] |= (1u << (dt & 31));
        }
        if (is_stop(dt) || batch_out[s].size() >= req.items[s].maxNewTokens) {
          hit_stop = true;
          break;
        }
        batch_out[s].push_back(dt);
      }
      accepted_drafts += static_cast<std::uint32_t>(accepted);
      if (accepted > 0) matchers[s].advance(static_cast<std::size_t>(accepted));
      cur_toks[s] = hit_stop ? req.eosTokenId : bonus_tok;
    }

    const auto t_prefill = std::chrono::steady_clock::now();
    prefill_ms = std::chrono::duration<float, std::milli>(t_prefill - t0).count();

    // 3) Multi-step B=1 fast path when no external draft is active (and no n-gram hit / no judge).
    if (B == 1 && req.items[0].draftIds.empty() && req.items[0].maxNewTokens > 0 && req.specJudgeMargin <= 0.0f) {
      std::int32_t cur_tok = cur_toks[0];
      int past_len = past_lens[0];
      std::vector<std::int32_t> ng_draft;
      while (!is_stop(cur_tok) && batch_out[0].size() < req.items[0].maxNewTokens) {
        batch_out[0].push_back(cur_tok);
        if (batch_out[0].size() >= req.items[0].maxNewTokens) break;
        const std::size_t rem = req.items[0].maxNewTokens - batch_out[0].size();
        bool has_ng = false;
        if (req.ngramSpeculative && spec_k_max > 0) {
          findNgramDraft32(eff_suffixes[0], batch_out[0], std::min(spec_k_max, rem), req.eosTokenId, stop_set, ng_draft);
          has_ng = !ng_draft.empty();
        }
        if (has_ng) {
          const int K = static_cast<int>(ng_draft.size());
          std::vector<std::int32_t> stoks(1 + K), spos(1 + K), snext(1 + K);
          std::vector<int> sslots(1 + K, 0), swpos(1 + K), slm_idx(1 + K), sex_off(1 + K, 0), sex_cnt(1 + K);
          std::vector<id<MTLBuffer>> ssl_buf(1 + K, item_sl_buf[0]);
          std::vector<int> ssl_cnt(1 + K, item_sl_cnt[0]);
          std::vector<std::uint8_t> shas_sl(1 + K, item_has_sl[0]);
          stoks[0] = cur_tok; spos[0] = past_len; swpos[0] = past_len; slm_idx[0] = 0; sex_cnt[0] = 1;
          for (int i = 0; i < K; ++i) {
            stoks[1 + i] = ng_draft[i];
            spos[1 + i] = past_len + 1 + i;
            swpos[1 + i] = past_len + 1 + i;
            slm_idx[1 + i] = 1 + i;
            sex_cnt[1 + i] = 2 + i;
          }
          forwardTokens(stoks.data(), spos.data(), sslots.data(), swpos.data(), 1 + K,
                        slm_idx.data(), sslots.data(), ssl_buf.data(), ssl_cnt.data(), shas_sl.data(),
                        stoks.data(), sex_off.data(), sex_cnt.data(), nullptr, 1 + K,
                        req.repetitionPenalty, moe_thresh, moe_min_k,
                        active_pref_k, active_pref_v, shared_pref_len,
                        snext.data(), nullptr, nullptr);
          forward_calls++;
          int accepted = 0;
          std::int32_t bonus = snext[0];
          for (int i = 0; i < K; ++i) {
            if (snext[i] == ng_draft[i]) { accepted++; bonus = snext[i + 1]; }
            else { bonus = snext[i]; break; }
          }
          past_len += 1 + accepted;
          if (do_rep) {
            for (int i = 0; i < 1 + accepted; ++i) {
              const std::int32_t tk = stoks[i];
              if (tk >= 0 && tk < cfg_.vocabSize) pen_host[tk >> 5] |= (1u << (tk & 31));
            }
          }
          for (int i = 0; i < accepted; ++i) batch_out[0].push_back(ng_draft[i]);
          accepted_drafts += static_cast<std::uint32_t>(accepted);
          cur_tok = bonus;
        } else {
          const int steps = static_cast<int>(std::min<std::size_t>(4, rem));
          const int produced = forwardMultiStepB1(cur_tok, past_len, steps, req.eosTokenId, req.stopIds,
                                                  item_sl_buf[0], item_has_sl[0], item_sl_cnt[0],
                                                  req.repetitionPenalty, moe_thresh, moe_min_k,
                                                  active_pref_k, active_pref_v, shared_pref_len);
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
      }
      const auto t_end = std::chrono::steady_clock::now();
      decode_ms = std::chrono::duration<float, std::milli>(t_end - t_prefill).count();
      return;
    }

    // 4) General Active-Slot Batched Speculative Decode.
    std::vector<std::size_t> active_slots;
    active_slots.reserve(B);
    for (std::size_t s = 0; s < B; ++s) {
      if (!is_stop(cur_toks[s]) && batch_out[s].size() < req.items[s].maxNewTokens) active_slots.push_back(s);
    }

    std::vector<std::vector<std::int32_t>> slot_drafts(B);
    std::vector<bool> slot_from_bergamot(B, false);
    std::vector<int> slot_off(B, 0);
    std::vector<int> slot_len(B, 0);
    std::vector<std::int32_t> step_toks, step_pos, step_next, step_draft_checks;
    std::vector<float> step_next_logits, step_draft_logits;
    std::vector<int> step_slots, step_wpos, step_lm_idx, step_lm_slots, step_ex_offs, step_ex_cnts;
    std::vector<id<MTLBuffer>> step_lm_sl_buf;
    std::vector<int> step_lm_sl_cnt;
    std::vector<std::uint8_t> step_lm_has_sl;

    while (!active_slots.empty()) {
      step_toks.clear(); step_pos.clear(); step_slots.clear(); step_wpos.clear();
      step_lm_idx.clear(); step_lm_slots.clear(); step_ex_offs.clear(); step_ex_cnts.clear();
      step_lm_sl_buf.clear(); step_lm_sl_cnt.clear(); step_lm_has_sl.clear(); step_draft_checks.clear();

      const std::size_t cur_active = active_slots.size();
      const std::size_t cur_k_cap = (cur_active >= 8) ? 0
                                  : (cur_active >= 4 ? std::min<std::size_t>(req.specDraftLen, 4)
                                                     : std::min<std::size_t>(req.specDraftLen, 16));

      std::vector<std::size_t> run_slots;
      run_slots.reserve(cur_active);
      for (std::size_t s : active_slots) {
        batch_out[s].push_back(cur_toks[s]);
        if (batch_out[s].size() >= req.items[s].maxNewTokens) continue;
        run_slots.push_back(s);

        const std::size_t rem = req.items[s].maxNewTokens - batch_out[s].size();
        const std::size_t k_budget = std::min(cur_k_cap, rem);
        slot_drafts[s].clear();
        slot_from_bergamot[s] = false;
        if (!req.items[s].draftIds.empty()) {
          const bool has_prev = batch_out[s].size() >= 2;
          const std::int32_t prev_tok = has_prev ? batch_out[s][batch_out[s].size() - 2] : 0;
          const bool allow_skip1 = (req.specJudgeMargin >= 2.0f && !has_moe_);
          if (k_budget > 0) {
            slot_from_bergamot[s] = matchers[s].propose(prev_tok, has_prev, cur_toks[s], k_budget, allow_skip1, is_stop, slot_drafts[s]);
          } else {
            matchers[s].observeNoDraft(prev_tok, has_prev, cur_toks[s]);
          }
        }
        if (slot_drafts[s].empty() && k_budget > 0 && req.ngramSpeculative && cur_active <= 4) {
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
        const int K = len - 1;
        for (int i = 0; i < len; ++i) {
          step_lm_idx.push_back(off + i);
          step_lm_slots.push_back(static_cast<int>(s));
          step_lm_sl_buf.push_back(item_sl_buf[s]);
          step_lm_sl_cnt.push_back(item_sl_cnt[s]);
          step_lm_has_sl.push_back(item_has_sl[s]);
          step_ex_offs.push_back(off);
          step_ex_cnts.push_back(i + 1);
          step_draft_checks.push_back((i < K && req.specJudgeMargin > 0.0f) ? slot_drafts[s][i] : -1);
        }
      }

      step_next.resize(M_step);
      step_next_logits.resize(M_step);
      step_draft_logits.assign(M_step, -INFINITY);
      forwardTokens(step_toks.data(), step_pos.data(), step_slots.data(), step_wpos.data(), M_step,
                    step_lm_idx.data(), step_lm_slots.data(), step_lm_sl_buf.data(), step_lm_sl_cnt.data(), step_lm_has_sl.data(),
                    step_toks.data(), step_ex_offs.data(), step_ex_cnts.data(),
                    (req.specJudgeMargin > 0.0f) ? step_draft_checks.data() : nullptr,
                    M_step, req.repetitionPenalty, moe_thresh, moe_min_k,
                    active_pref_k, active_pref_v, shared_pref_len,
                    step_next.data(),
                    (req.specJudgeMargin > 0.0f) ? step_next_logits.data() : nullptr,
                    (req.specJudgeMargin > 0.0f) ? step_draft_logits.data() : nullptr);
      forward_calls++;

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
          std::uint32_t* pf = pen_host + s * static_cast<std::size_t>(pen_words_per_slot_);
          for (int i = 0; i < 1 + accepted; ++i) {
            const std::int32_t tok = step_toks[off + i];
            if (tok >= 0 && tok < cfg_.vocabSize) pf[tok >> 5] |= (1u << (tok & 31));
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
  MetalPrefixEntry* lookupPrefix(const std::vector<std::int32_t>& ids, std::uint64_t h) {
    for (auto it = prefix_lru_.begin(); it != prefix_lru_.end(); ++it) {
      if (it->hash == h && it->prefixIds == ids) {
        prefix_lru_.splice(prefix_lru_.begin(), prefix_lru_, it);
        return &prefix_lru_.front();
      }
    }
    return nullptr;
  }

  id<MTLBuffer> getOrUploadShortlist(const std::vector<std::int32_t>& sl) {
    const std::uint64_t h = hashPrefix32(sl) ^ (static_cast<std::uint64_t>(sl.size()) * 0x9e3779b97f4a7c15ULL);
    auto it = shortlist_cache_.find(h);
    if (it != shortlist_cache_.end() && [it->second length] >= sl.size() * sizeof(std::int32_t)) {
      return it->second;
    }
    if (shortlist_cache_.size() >= 512) shortlist_cache_.clear();
    id<MTLBuffer> buf = [device_ newBufferWithBytes:sl.data()
                                            length:sl.size() * sizeof(std::int32_t)
                                           options:MTLResourceStorageModeShared];
    shortlist_cache_[h] = buf;
    return buf;
  }

  void ensureBatchPrefCap(std::size_t bytes, std::size_t slots) {
    if (bytes > batch_pref_bytes_cap_) {
      batch_pref_k_buf_ = [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
      batch_pref_v_buf_ = [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
      batch_pref_bytes_cap_ = bytes;
    }
    if (slots > batch_pref_slots_cap_) {
      slot_pref_offs_buf_ = [device_ newBufferWithLength:slots * sizeof(int) options:MTLResourceStorageModeShared];
      slot_pref_lens_buf_ = [device_ newBufferWithLength:slots * sizeof(int) options:MTLResourceStorageModeShared];
      batch_pref_slots_cap_ = slots;
    }
  }

  void ensureKvSlots(std::size_t num_slots, int needed_local_seq) {
    const int target_seq = std::min(max_seq_, std::max(256, ((needed_local_seq + 255) / 256) * 256));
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
      k_caches_[l] = [device_ newBufferWithLength:new_bytes options:MTLResourceStorageModeShared];
      v_caches_[l] = [device_ newBufferWithLength:new_bytes options:MTLResourceStorageModeShared];
      if (!k_caches_[l] || !v_caches_[l]) throw std::runtime_error("Metal out of memory allocating FP16 KV cache");
    }
    if (new_slots > batch_pref_slots_cap_) {
      ensureBatchPrefCap(std::max<std::size_t>(batch_pref_bytes_cap_, 4096), new_slots);
    }
    kv_slot_cap_ = new_slots;
    kv_seq_cap_ = new_seq;
  }

  void ensurePenBitsSlots(std::size_t num_slots) {
    pen_words_per_slot_ = (cfg_.vocabSize + 31) / 32;
    if (num_slots <= pen_bits_cap_) return;
    const std::size_t bytes = num_slots * static_cast<std::size_t>(pen_words_per_slot_) * sizeof(std::uint32_t);
    pen_bits_buf_ = [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    std::memset([pen_bits_buf_ contents], 0, bytes);
    pen_bits_cap_ = num_slots;
  }

  void ensureExtraPenCap(std::size_t n) {
    if (n <= extra_pen_cap_) return;
    extra_pen_ids_buf_ = [device_ newBufferWithLength:n * sizeof(std::int32_t) options:MTLResourceStorageModeShared];
    extra_pen_cap_ = n;
  }

  void ensureScratch(std::size_t S, std::size_t M_lm) {
    if (S > scratch_s_) {
      const std::size_t new_s = std::max<std::size_t>(S, 16);
      const int H = cfg_.hiddenSize;
      const int q_dim = cfg_.numAttentionHeads * cfg_.headDim;
      const int kv_dim = cfg_.numKeyValueHeads * cfg_.headDim;
      const int max_splits = 8;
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
      attn_buf_ = mk(new_s * q_dim * sizeof(float));
      split_m_buf_ = mk(new_s * cfg_.numAttentionHeads * max_splits * sizeof(float));
      split_l_buf_ = mk(new_s * cfg_.numAttentionHeads * max_splits * sizeof(float));
      split_o_buf_ = mk(new_s * cfg_.numAttentionHeads * max_splits * cfg_.headDim * sizeof(float));
      branch_buf_ = mk(new_s * H * sizeof(float));
      gu_buf_ = mk(new_s * 2 * max_inter_ * sizeof(float));
      act_buf_ = mk(new_s * max_inter_ * sizeof(float));
      if (has_moe_) {
        const int top_k = std::max(1, cfg_.numExpertsPerTok > 0 ? cfg_.numExpertsPerTok : static_cast<int>(moe_hdr_.topK));
        const int max_assign = static_cast<int>(new_s) * top_k;
        moe_top_exp_buf_ = mk(max_assign * sizeof(int));
        moe_top_w_buf_ = mk(max_assign * sizeof(float));
        moe_tile_exp_buf_ = mk(max_assign * sizeof(int));
        moe_tile_m0_buf_ = mk(max_assign * sizeof(int));
        moe_tile_cnt_buf_ = mk(max_assign * sizeof(int));
        moe_num_tiles_buf_ = mk(sizeof(int));
        moe_sorted_tok_buf_ = mk(max_assign * sizeof(int));
        moe_sorted_w_buf_ = mk(max_assign * sizeof(float));
        moe_tok_spos_buf_ = mk(max_assign * sizeof(int));
        moe_act_h_buf_ = mk(static_cast<std::size_t>(max_assign) * moe_hdr_.moeInterSize * sizeof(std::uint16_t));
        moe_down_buf_ = mk(static_cast<std::size_t>(max_assign) * H * sizeof(float));
      }
      scratch_s_ = new_s;
    }
    if (M_lm > scratch_lm_) {
      const std::size_t new_lm = std::max<std::size_t>(M_lm, 16);
      const std::size_t max_n_chunks = static_cast<std::size_t>((cfg_.vocabSize + 15) / 16);
      auto mk = [&](std::size_t bytes) {
        return [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
      };
      lm_indices_buf_ = mk(new_lm * sizeof(int));
      lm_slots_buf_ = mk(new_lm * sizeof(int));
      extra_pen_offs_buf_ = mk(new_lm * sizeof(int));
      extra_pen_cnts_buf_ = mk(new_lm * sizeof(int));
      lm_hidden_buf_ = mk(new_lm * cfg_.hiddenSize * sizeof(float));
      next_tokens_buf_ = mk(new_lm * sizeof(std::int32_t));
      next_logits_buf_ = mk(new_lm * sizeof(float));
      draft_check_toks_buf_ = mk(new_lm * sizeof(std::int32_t));
      draft_logits_buf_ = mk(new_lm * sizeof(float));
      argmax_vals_buf_ = mk(new_lm * max_n_chunks * sizeof(float));
      argmax_idx_buf_ = mk(new_lm * max_n_chunks * sizeof(int));
      scratch_lm_ = new_lm;
    }
  }

  StepParamsHost makeBaseParams(
      int M, int M_lm, bool has_shortlist, int count, float rep_penalty,
      float moe_thresh, int moe_min_k, int shared_pref_len, int num_splits,
      int multi_step, bool has_slot_arrays, bool has_judge) {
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
    sp.num_layers = cfg_.numHiddenLayers;
    sp.num_q_heads = cfg_.numAttentionHeads;
    sp.num_kv_heads = cfg_.numKeyValueHeads;
    sp.head_dim = cfg_.headDim;
    sp.max_seq = kv_seq_cap_;
    sp.shared_pref_len = shared_pref_len;
    sp.num_splits = num_splits;
    sp.count = count;
    sp.has_shortlist = has_shortlist ? 1 : 0;
    sp.argmax_chunks = (M_lm == 1) ? ((count + 15) / 16) : ((count + 63) / 64);
    sp.multi_step = multi_step;
    sp.M_lm = M_lm;
    sp.pen_words_per_slot = pen_words_per_slot_;
    if (has_moe_) {
      sp.num_experts = static_cast<int>(moe_hdr_.numExperts);
      sp.moe_inter = static_cast<int>(moe_hdr_.moeInterSize);
      sp.moe_top_k = std::max(1, cfg_.numExpertsPerTok > 0 ? cfg_.numExpertsPerTok : static_cast<int>(moe_hdr_.topK));
      sp.moe_bits = static_cast<int>(moe_hdr_.bits);
      sp.moe_fp16_scales = moe_fp16_scales_ ? 1 : 0;
      sp.moe_fused_gu = moe_fused_gu_ ? 1 : 0;
      sp.moe_min_topk = moe_min_k;
      sp.norm_topk_prob = 1;
      sp.routed_scaling_factor = cfg_.routerScalingFactor > 0.0f ? cfg_.routerScalingFactor : moe_hdr_.routeScale;
      sp.moe_topk_threshold = moe_thresh;
    }
    sp.has_slot_arrays = has_slot_arrays ? 1 : 0;
    sp.has_judge = has_judge ? 1 : 0;
    sp.qk_norm_before_rope = cfg_.qkNormBeforeRope ? 1 : 0;
    sp.eps = cfg_.rmsNormEps;
    sp.rep_penalty = rep_penalty;
    return sp;
  }

  void encodeTransformerPass(
      id<MTLComputeCommandEncoder> enc, StepParamsHost& sp, int M,
      id<MTLBuffer> pref_k_buf, id<MTLBuffer> pref_v_buf) {
    const int H = cfg_.hiddenSize;
    const int q_dim = cfg_.numAttentionHeads * cfg_.headDim;
    const int kv_dim = cfg_.numKeyValueHeads * cfg_.headDim;
    const int qkv_dim = q_dim + 2 * kv_dim;

    [enc setComputePipelineState:pso_gather_];
    [enc setBuffer:weights_buf_ offset:off_emb_q4_ atIndex:0];
    [enc setBuffer:weights_buf_ offset:off_emb_s_ atIndex:1];
    [enc setBuffer:in_ids_buf_ offset:0 atIndex:2];
    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
    [enc setBuffer:hidden_buf_ offset:0 atIndex:4];
    [enc setBuffer:dec_state_buf_ offset:0 atIndex:5];
    [enc dispatchThreads:MTLSizeMake(H, M, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256, H), 1, 1)];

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
      } else {
        // M = 2..16 all route through simdgroup_half8x8 (no scalar fallback!).
        [enc setComputePipelineState:pso_q4_simd_];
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
      } else {
        [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, (M + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
    };

    for (int l = 0; l < cfg_.numHiddenLayers; ++l) {
      const auto& ly = layers_[l];
      const int inter = ly.inter;
      sp.layer_idx = l;

      encodeQ4(normed_buf_, ly.qkv_q4, ly.qkv_s,
               (ly.has_qkv_bias ? weights_buf_ : dummy_buf_),
               (ly.has_qkv_bias ? ly.qkv_bias : 0),
               (ly.has_qkv_bias ? 1 : 0), qkv_dim, H, qkv_buf_);

      const int total_heads = cfg_.numAttentionHeads + 2 * cfg_.numKeyValueHeads;
      const int rope_threads = std::max(32, cfg_.headDim / 2);
      [enc setComputePipelineState:pso_rope_write_kv_];
      [enc setBuffer:qkv_buf_ offset:0 atIndex:0];
      [enc setBuffer:pos_ids_buf_ offset:0 atIndex:1];
      [enc setBuffer:weights_buf_ offset:off_cos_ atIndex:2];
      [enc setBuffer:weights_buf_ offset:off_sin_ atIndex:3];
      [enc setBuffer:weights_buf_ offset:ly.qn atIndex:4];
      [enc setBuffer:weights_buf_ offset:ly.kn atIndex:5];
      [enc setBuffer:slot_ids_buf_ offset:0 atIndex:6];
      [enc setBuffer:kv_wpos_buf_ offset:0 atIndex:7];
      [enc setBuffer:slot_pref_lens_buf_ offset:0 atIndex:8];
      [enc setBytes:&sp length:sizeof(sp) atIndex:9];
      [enc setBuffer:q_buf_ offset:0 atIndex:10];
      [enc setBuffer:k_caches_[l] offset:0 atIndex:11];
      [enc setBuffer:v_caches_[l] offset:0 atIndex:12];
      [enc setBuffer:dec_state_buf_ offset:0 atIndex:13];
      [enc dispatchThreadgroups:MTLSizeMake(total_heads, M, 1) threadsPerThreadgroup:MTLSizeMake(rope_threads, 1, 1)];

      [enc setComputePipelineState:pso_gqa_split_];
      [enc setBuffer:q_buf_ offset:0 atIndex:0];
      [enc setBuffer:k_caches_[l] offset:0 atIndex:1];
      [enc setBuffer:v_caches_[l] offset:0 atIndex:2];
      [enc setBuffer:pref_k_buf offset:0 atIndex:3];
      [enc setBuffer:pref_v_buf offset:0 atIndex:4];
      [enc setBuffer:slot_pref_offs_buf_ offset:0 atIndex:5];
      [enc setBuffer:slot_pref_lens_buf_ offset:0 atIndex:6];
      [enc setBuffer:slot_ids_buf_ offset:0 atIndex:7];
      [enc setBuffer:kv_wpos_buf_ offset:0 atIndex:8];
      [enc setBytes:&sp length:sizeof(sp) atIndex:9];
      [enc setBuffer:attn_buf_ offset:0 atIndex:10];
      [enc setBuffer:split_m_buf_ offset:0 atIndex:11];
      [enc setBuffer:split_l_buf_ offset:0 atIndex:12];
      [enc setBuffer:split_o_buf_ offset:0 atIndex:13];
      [enc setBuffer:dec_state_buf_ offset:0 atIndex:14];
      [enc dispatchThreadgroups:MTLSizeMake(cfg_.numKeyValueHeads, M, sp.num_splits) threadsPerThreadgroup:MTLSizeMake(cfg_.headDim, 1, 1)];

      if (sp.num_splits > 1) {
        [enc setComputePipelineState:pso_gqa_reduce_];
        [enc setBuffer:split_m_buf_ offset:0 atIndex:0];
        [enc setBuffer:split_l_buf_ offset:0 atIndex:1];
        [enc setBuffer:split_o_buf_ offset:0 atIndex:2];
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        [enc setBuffer:attn_buf_ offset:0 atIndex:4];
        [enc setBuffer:dec_state_buf_ offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(cfg_.numAttentionHeads, M, 1) threadsPerThreadgroup:MTLSizeMake(cfg_.headDim, 1, 1)];
      }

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
        const int E = sp.num_experts;
        const int top_k = sp.moe_top_k;
        const int moe_i = sp.moe_inter;
        const int num_assign = M * top_k;
        const int max_tiles = std::min(num_assign, E + (num_assign + 15) / 16);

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

        [enc setComputePipelineState:pso_moe_sched_];
        [enc setBuffer:moe_top_exp_buf_ offset:0 atIndex:0];
        [enc setBuffer:moe_top_w_buf_ offset:0 atIndex:1];
        [enc setBytes:&sp length:sizeof(sp) atIndex:2];
        [enc setBuffer:moe_tile_exp_buf_ offset:0 atIndex:3];
        [enc setBuffer:moe_tile_m0_buf_ offset:0 atIndex:4];
        [enc setBuffer:moe_tile_cnt_buf_ offset:0 atIndex:5];
        [enc setBuffer:moe_num_tiles_buf_ offset:0 atIndex:6];
        [enc setBuffer:moe_sorted_tok_buf_ offset:0 atIndex:7];
        [enc setBuffer:moe_sorted_w_buf_ offset:0 atIndex:8];
        [enc setBuffer:moe_tok_spos_buf_ offset:0 atIndex:9];
        [enc setBuffer:dec_state_buf_ offset:0 atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:pso_moe_gu_];
        [enc setBuffer:normed_buf_ offset:0 atIndex:0];
        [enc setBuffer:ly.moe_buf offset:ly.moe_off atIndex:1];
        [enc setBuffer:moe_tile_exp_buf_ offset:0 atIndex:2];
        [enc setBuffer:moe_tile_m0_buf_ offset:0 atIndex:3];
        [enc setBuffer:moe_tile_cnt_buf_ offset:0 atIndex:4];
        [enc setBuffer:moe_num_tiles_buf_ offset:0 atIndex:5];
        [enc setBuffer:moe_sorted_tok_buf_ offset:0 atIndex:6];
        [enc setBytes:&sp length:sizeof(sp) atIndex:7];
        [enc setBuffer:moe_act_h_buf_ offset:0 atIndex:8];
        [enc setBuffer:dec_state_buf_ offset:0 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake((moe_i + 31) / 32, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:pso_moe_down_];
        [enc setBuffer:moe_act_h_buf_ offset:0 atIndex:0];
        [enc setBuffer:ly.moe_buf offset:ly.moe_off atIndex:1];
        [enc setBuffer:moe_tile_exp_buf_ offset:0 atIndex:2];
        [enc setBuffer:moe_tile_m0_buf_ offset:0 atIndex:3];
        [enc setBuffer:moe_tile_cnt_buf_ offset:0 atIndex:4];
        [enc setBuffer:moe_num_tiles_buf_ offset:0 atIndex:5];
        [enc setBuffer:moe_sorted_w_buf_ offset:0 atIndex:6];
        [enc setBytes:&sp length:sizeof(sp) atIndex:7];
        [enc setBuffer:moe_down_buf_ offset:0 atIndex:8];
        [enc setBuffer:dec_state_buf_ offset:0 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake((H + 63) / 64, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:pso_moe_reduce_];
        [enc setBuffer:moe_down_buf_ offset:0 atIndex:0];
        [enc setBuffer:moe_tok_spos_buf_ offset:0 atIndex:1];
        [enc setBytes:&sp length:sizeof(sp) atIndex:2];
        [enc setBuffer:branch_buf_ offset:0 atIndex:3];
        [enc setBuffer:dec_state_buf_ offset:0 atIndex:4];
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

  void encodeLmHeadPass(
      id<MTLComputeCommandEncoder> enc, StepParamsHost& sp, int M_lm,
      id<MTLBuffer> lm_x, id<MTLBuffer> sl_buf, id<MTLBuffer> ex_buf) {
    if (M_lm == 1) {
      [enc setComputePipelineState:pso_lm_head_gemv_];
      [enc setBuffer:lm_x offset:0 atIndex:0];
      [enc setBuffer:weights_buf_ offset:off_lm_q4_ atIndex:1];
      [enc setBuffer:weights_buf_ offset:off_lm_s_ atIndex:2];
      [enc setBuffer:sl_buf offset:0 atIndex:3];
      [enc setBuffer:pen_bits_buf_ offset:0 atIndex:4];
      [enc setBuffer:lm_slots_buf_ offset:0 atIndex:5];
      [enc setBuffer:ex_buf offset:0 atIndex:6];
      [enc setBuffer:extra_pen_offs_buf_ offset:0 atIndex:7];
      [enc setBuffer:extra_pen_cnts_buf_ offset:0 atIndex:8];
      [enc setBuffer:draft_check_toks_buf_ offset:0 atIndex:9];
      [enc setBuffer:draft_logits_buf_ offset:0 atIndex:10];
      [enc setBytes:&sp length:sizeof(sp) atIndex:11];
      [enc setBuffer:argmax_vals_buf_ offset:0 atIndex:12];
      [enc setBuffer:argmax_idx_buf_ offset:0 atIndex:13];
      [enc setBuffer:dec_state_buf_ offset:0 atIndex:14];
      [enc dispatchThreadgroups:MTLSizeMake(sp.argmax_chunks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
      // M_lm >= 2 all route through simdgroup_half8x8 (no scalar fallback!).
      [enc setComputePipelineState:pso_lm_head_simd32_];
      [enc setBuffer:lm_x offset:0 atIndex:0];
      [enc setBuffer:weights_buf_ offset:off_lm_q4_ atIndex:1];
      [enc setBuffer:weights_buf_ offset:off_lm_s_ atIndex:2];
      [enc setBuffer:sl_buf offset:0 atIndex:3];
      [enc setBuffer:pen_bits_buf_ offset:0 atIndex:4];
      [enc setBuffer:lm_slots_buf_ offset:0 atIndex:5];
      [enc setBuffer:ex_buf offset:0 atIndex:6];
      [enc setBuffer:extra_pen_offs_buf_ offset:0 atIndex:7];
      [enc setBuffer:extra_pen_cnts_buf_ offset:0 atIndex:8];
      [enc setBuffer:draft_check_toks_buf_ offset:0 atIndex:9];
      [enc setBuffer:draft_logits_buf_ offset:0 atIndex:10];
      [enc setBytes:&sp length:sizeof(sp) atIndex:11];
      [enc setBuffer:argmax_vals_buf_ offset:0 atIndex:12];
      [enc setBuffer:argmax_idx_buf_ offset:0 atIndex:13];
      [enc dispatchThreadgroups:MTLSizeMake(sp.argmax_chunks, (M_lm + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc setComputePipelineState:pso_argmax_s2_];
    [enc setBuffer:argmax_vals_buf_ offset:0 atIndex:0];
    [enc setBuffer:argmax_idx_buf_ offset:0 atIndex:1];
    [enc setBuffer:sl_buf offset:0 atIndex:2];
    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
    [enc setBuffer:next_tokens_buf_ offset:0 atIndex:4];
    [enc setBuffer:next_logits_buf_ offset:0 atIndex:5];
    [enc setBuffer:dec_state_buf_ offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(M_lm, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  void forwardTokens(
      const std::int32_t* input_ids,
      const std::int32_t* pos_ids,
      const int* slot_ids,
      const int* kv_wpos,
      int M,
      const int* lm_indices,
      const int* lm_slots,
      const id<MTLBuffer>* lm_sl_bufs,
      const int* lm_sl_cnts,
      const std::uint8_t* lm_has_sls,
      const std::int32_t* extra_pen_ids,
      const int* extra_pen_offs,
      const int* extra_pen_cnts,
      const std::int32_t* draft_check_toks,
      int M_lm,
      float rep_penalty,
      float moe_thresh,
      int moe_min_k,
      id<MTLBuffer> pref_k_buf,
      id<MTLBuffer> pref_v_buf,
      int shared_pref_len,
      std::int32_t* out_next_tokens,
      float* out_next_logits,
      float* out_draft_logits) {
    const int H = cfg_.hiddenSize;
    std::memcpy([in_ids_buf_ contents], input_ids, M * sizeof(std::int32_t));
    std::memcpy([pos_ids_buf_ contents], pos_ids, M * sizeof(std::int32_t));
    std::memcpy([slot_ids_buf_ contents], slot_ids, M * sizeof(int));
    std::memcpy([kv_wpos_buf_ contents], kv_wpos, M * sizeof(int));

    int max_wpos = 0;
    for (int i = 0; i < M; ++i) max_wpos = std::max(max_wpos, kv_wpos[i]);
    const int num_splits = (M == 1 && max_wpos >= 256) ? 8 : ((M <= 8 && max_wpos >= 128) ? 4 : 1);

    if (M_lm <= 0 || !out_next_tokens) {
      StepParamsHost sp = makeBaseParams(M, 0, false, cfg_.vocabSize, rep_penalty,
                                         moe_thresh, moe_min_k, shared_pref_len, num_splits, 0, true, false);
      @autoreleasepool {
        id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        encodeTransformerPass(enc, sp, M, pref_k_buf, pref_v_buf);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] != MTLCommandBufferStatusCompleted) {
          NSError* cerr = [cmd error];
          throw std::runtime_error(std::string("Metal execution failed: ") +
                                   (cerr ? [[cerr localizedDescription] UTF8String] : "unknown"));
        }
      }
      return;
    }

    int total_ex = 0;
    if (extra_pen_offs && extra_pen_cnts) {
      for (int i = 0; i < M_lm; ++i) total_ex = std::max(total_ex, extra_pen_offs[i] + extra_pen_cnts[i]);
      if (total_ex > 0 && extra_pen_ids) {
        ensureExtraPenCap(total_ex);
        std::memcpy([extra_pen_ids_buf_ contents], extra_pen_ids, total_ex * sizeof(std::int32_t));
      }
    }
    id<MTLBuffer> ex_buf = (total_ex > 0 && extra_pen_ids_buf_) ? extra_pen_ids_buf_ : dummy_buf_;
    const bool has_judge = (draft_check_toks != nullptr);

    // Check if all LM rows share one shortlist.
    id<MTLBuffer> common_sl_buf = lm_sl_bufs[0];
    int common_cnt = lm_sl_cnts[0];
    bool common_has_sl = (lm_has_sls[0] != 0);
    bool same_sl = true;
    for (int i = 1; i < M_lm; ++i) {
      if (lm_sl_bufs[i] != common_sl_buf || lm_sl_cnts[i] != common_cnt || (lm_has_sls[i] != 0) != common_has_sl) {
        same_sl = false;
        break;
      }
    }

    if (same_sl) {
      std::memcpy([lm_indices_buf_ contents], lm_indices, M_lm * sizeof(int));
      std::memcpy([lm_slots_buf_ contents], lm_slots, M_lm * sizeof(int));
      std::memcpy([extra_pen_offs_buf_ contents], extra_pen_offs, M_lm * sizeof(int));
      std::memcpy([extra_pen_cnts_buf_ contents], extra_pen_cnts, M_lm * sizeof(int));
      if (has_judge) {
        std::memcpy([draft_check_toks_buf_ contents], draft_check_toks, M_lm * sizeof(std::int32_t));
        auto* dl = static_cast<float*>([draft_logits_buf_ contents]);
        for (int i = 0; i < M_lm; ++i) dl[i] = -INFINITY;
      }
      StepParamsHost sp = makeBaseParams(M, M_lm, common_has_sl, common_cnt, rep_penalty,
                                         moe_thresh, moe_min_k, shared_pref_len, num_splits, 0, true, has_judge);
      @autoreleasepool {
        id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        encodeTransformerPass(enc, sp, M, pref_k_buf, pref_v_buf);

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
        encodeLmHeadPass(enc, sp, M_lm, lm_x, common_sl_buf, ex_buf);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] != MTLCommandBufferStatusCompleted) {
          NSError* cerr = [cmd error];
          throw std::runtime_error(std::string("Metal execution failed: ") +
                                   (cerr ? [[cerr localizedDescription] UTF8String] : "unknown"));
        }
      }
      std::memcpy(out_next_tokens, [next_tokens_buf_ contents], M_lm * sizeof(std::int32_t));
      if (has_judge && out_next_logits && out_draft_logits) {
        std::memcpy(out_next_logits, [next_logits_buf_ contents], M_lm * sizeof(float));
        std::memcpy(out_draft_logits, [draft_logits_buf_ contents], M_lm * sizeof(float));
      }
      return;
    }

    // Mixed-shortlist batch: run transformer pass once, then evaluate each shortlist group.
    StepParamsHost sp_t = makeBaseParams(M, 0, false, cfg_.vocabSize, rep_penalty,
                                         moe_thresh, moe_min_k, shared_pref_len, num_splits, 0, true, false);
    @autoreleasepool {
      id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      encodeTransformerPass(enc, sp_t, M, pref_k_buf, pref_v_buf);
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      if ([cmd status] != MTLCommandBufferStatusCompleted) {
        NSError* cerr = [cmd error];
        throw std::runtime_error(std::string("Metal execution failed: ") +
                                 (cerr ? [[cerr localizedDescription] UTF8String] : "unknown"));
      }
    }

    struct SlGroup {
      id<MTLBuffer> sl_buf;
      int cnt;
      bool has_sl;
      std::vector<int> orig_rows;
    };
    std::vector<SlGroup> groups;
    for (int i = 0; i < M_lm; ++i) {
      bool found = false;
      for (auto& g : groups) {
        if (g.sl_buf == lm_sl_bufs[i] && g.cnt == lm_sl_cnts[i] && g.has_sl == (lm_has_sls[i] != 0)) {
          g.orig_rows.push_back(i);
          found = true;
          break;
        }
      }
      if (!found) groups.push_back(SlGroup{lm_sl_bufs[i], lm_sl_cnts[i], (lm_has_sls[i] != 0), {i}});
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
      std::memcpy([lm_indices_buf_ contents], g_idx.data(), gm * sizeof(int));
      std::memcpy([lm_slots_buf_ contents], g_slots.data(), gm * sizeof(int));
      std::memcpy([extra_pen_offs_buf_ contents], g_ex_offs.data(), gm * sizeof(int));
      std::memcpy([extra_pen_cnts_buf_ contents], g_ex_cnts.data(), gm * sizeof(int));
      if (has_judge) {
        std::memcpy([draft_check_toks_buf_ contents], g_checks.data(), gm * sizeof(std::int32_t));
        auto* dl = static_cast<float*>([draft_logits_buf_ contents]);
        for (int j = 0; j < gm; ++j) dl[j] = -INFINITY;
      }
      StepParamsHost sp_g = makeBaseParams(M, gm, g.has_sl, g.cnt, rep_penalty,
                                           moe_thresh, moe_min_k, shared_pref_len, num_splits, 0, true, has_judge);
      @autoreleasepool {
        id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso_gather_rows_];
        [enc setBuffer:normed_buf_ offset:0 atIndex:0];
        [enc setBuffer:lm_indices_buf_ offset:0 atIndex:1];
        [enc setBytes:&sp_g length:sizeof(sp_g) atIndex:2];
        [enc setBuffer:lm_hidden_buf_ offset:0 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(gm * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256, gm * H), 1, 1)];
        encodeLmHeadPass(enc, sp_g, gm, lm_hidden_buf_, g.sl_buf, ex_buf);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] != MTLCommandBufferStatusCompleted) {
          NSError* cerr = [cmd error];
          throw std::runtime_error(std::string("Metal execution failed: ") +
                                   (cerr ? [[cerr localizedDescription] UTF8String] : "unknown"));
        }
      }
      const auto* gt = static_cast<const std::int32_t*>([next_tokens_buf_ contents]);
      const auto* gl = static_cast<const float*>([next_logits_buf_ contents]);
      const auto* gd = static_cast<const float*>([draft_logits_buf_ contents]);
      for (int j = 0; j < gm; ++j) {
        const int r = g.orig_rows[j];
        out_next_tokens[r] = gt[j];
        if (has_judge && out_next_logits && out_draft_logits) {
          out_next_logits[r] = gl[j];
          out_draft_logits[r] = gd[j];
        }
      }
    }
  }

  int forwardMultiStepB1(
      std::int32_t cur_tok,
      int past_len,
      int steps,
      std::int32_t eos_token_id,
      const std::vector<std::int32_t>& stop_ids,
      id<MTLBuffer> sl_buf,
      bool has_shortlist,
      int count,
      float rep_penalty,
      float moe_thresh,
      int moe_min_k,
      id<MTLBuffer> pref_k_buf,
      id<MTLBuffer> pref_v_buf,
      int shared_pref_len) {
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
    const int num_splits = (past_len >= 256) ? 8 : ((past_len >= 128) ? 4 : 1);

    StepParamsHost sp = makeBaseParams(1, 1, has_shortlist, count, rep_penalty,
                                       moe_thresh, moe_min_k, shared_pref_len, num_splits, 1, false, false);

    @autoreleasepool {
      id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

      for (int s = 0; s < steps; ++s) {
        [enc setComputePipelineState:pso_prep_step_];
        [enc setBuffer:dec_state_buf_ offset:0 atIndex:0];
        [enc setBuffer:in_ids_buf_ offset:0 atIndex:1];
        [enc setBuffer:pos_ids_buf_ offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

        encodeTransformerPass(enc, sp, 1, pref_k_buf, pref_v_buf);

        encodeLmHeadPass(enc, sp, 1, normed_buf_, sl_buf, in_ids_buf_);

        [enc setComputePipelineState:pso_finish_step_];
        [enc setBuffer:dec_state_buf_ offset:0 atIndex:0];
        [enc setBuffer:next_tokens_buf_ offset:0 atIndex:1];
        [enc setBuffer:pen_bits_buf_ offset:0 atIndex:2];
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
  id<MTLComputePipelineState> pso_q4_simd_ = nil;
  id<MTLComputePipelineState> pso_q4_simd32_ = nil;
  id<MTLComputePipelineState> pso_rope_write_kv_ = nil;
  id<MTLComputePipelineState> pso_gqa_split_ = nil;
  id<MTLComputePipelineState> pso_gqa_reduce_ = nil;
  id<MTLComputePipelineState> pso_swiglu_ = nil;
  id<MTLComputePipelineState> pso_moe_router_ = nil;
  id<MTLComputePipelineState> pso_moe_sched_ = nil;
  id<MTLComputePipelineState> pso_moe_gu_ = nil;
  id<MTLComputePipelineState> pso_moe_down_ = nil;
  id<MTLComputePipelineState> pso_moe_reduce_ = nil;
  id<MTLComputePipelineState> pso_gather_rows_ = nil;
  id<MTLComputePipelineState> pso_lm_head_gemv_ = nil;
  id<MTLComputePipelineState> pso_lm_head_simd32_ = nil;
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
  id<MTLBuffer> pen_bits_buf_ = nil;
  int pen_words_per_slot_ = 0;
  std::size_t pen_bits_cap_ = 0;

  std::uint64_t off_emb_q4_ = 0, off_emb_s_ = 0;
  std::uint64_t off_cos_ = 0, off_sin_ = 0, off_final_ln_ = 0;
  std::uint64_t off_lm_q4_ = 0, off_lm_s_ = 0;
  std::vector<MetalLayerSlices> layers_;

  int max_seq_ = 2048;
  int kv_seq_cap_ = 0;
  std::size_t kv_slot_cap_ = 0;
  std::vector<id<MTLBuffer>> k_caches_;
  std::vector<id<MTLBuffer>> v_caches_;
  id<MTLBuffer> batch_pref_k_buf_ = nil;
  id<MTLBuffer> batch_pref_v_buf_ = nil;
  id<MTLBuffer> slot_pref_offs_buf_ = nil;
  id<MTLBuffer> slot_pref_lens_buf_ = nil;
  std::size_t batch_pref_bytes_cap_ = 0;
  std::size_t batch_pref_slots_cap_ = 0;

  std::size_t scratch_s_ = 0;
  std::size_t scratch_lm_ = 0;
  std::size_t extra_pen_cap_ = 0;

  id<MTLBuffer> in_ids_buf_ = nil;
  id<MTLBuffer> pos_ids_buf_ = nil;
  id<MTLBuffer> slot_ids_buf_ = nil;
  id<MTLBuffer> kv_wpos_buf_ = nil;
  id<MTLBuffer> lm_indices_buf_ = nil;
  id<MTLBuffer> lm_slots_buf_ = nil;
  id<MTLBuffer> extra_pen_ids_buf_ = nil;
  id<MTLBuffer> extra_pen_offs_buf_ = nil;
  id<MTLBuffer> extra_pen_cnts_buf_ = nil;
  id<MTLBuffer> next_tokens_buf_ = nil;
  id<MTLBuffer> next_logits_buf_ = nil;
  id<MTLBuffer> draft_check_toks_buf_ = nil;
  id<MTLBuffer> draft_logits_buf_ = nil;
  id<MTLBuffer> hidden_buf_ = nil;
  id<MTLBuffer> normed_buf_ = nil;
  id<MTLBuffer> lm_hidden_buf_ = nil;
  id<MTLBuffer> qkv_buf_ = nil;
  id<MTLBuffer> q_buf_ = nil;
  id<MTLBuffer> attn_buf_ = nil;
  id<MTLBuffer> split_m_buf_ = nil;
  id<MTLBuffer> split_l_buf_ = nil;
  id<MTLBuffer> split_o_buf_ = nil;
  id<MTLBuffer> branch_buf_ = nil;
  id<MTLBuffer> gu_buf_ = nil;
  id<MTLBuffer> act_buf_ = nil;
  id<MTLBuffer> moe_top_exp_buf_ = nil;
  id<MTLBuffer> moe_top_w_buf_ = nil;
  id<MTLBuffer> moe_tile_exp_buf_ = nil;
  id<MTLBuffer> moe_tile_m0_buf_ = nil;
  id<MTLBuffer> moe_tile_cnt_buf_ = nil;
  id<MTLBuffer> moe_num_tiles_buf_ = nil;
  id<MTLBuffer> moe_sorted_tok_buf_ = nil;
  id<MTLBuffer> moe_sorted_w_buf_ = nil;
  id<MTLBuffer> moe_tok_spos_buf_ = nil;
  id<MTLBuffer> moe_act_h_buf_ = nil;
  id<MTLBuffer> moe_down_buf_ = nil;
  id<MTLBuffer> argmax_vals_buf_ = nil;
  id<MTLBuffer> argmax_idx_buf_ = nil;

  std::list<MetalPrefixEntry> prefix_lru_;
  std::unordered_map<std::uint64_t, id<MTLBuffer>> shortlist_cache_;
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
