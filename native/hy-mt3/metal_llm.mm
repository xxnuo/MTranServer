#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ane_accel.h"
#include "gpu_protocol.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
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
  int batch_multi_step;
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
  int use_kv_int8;
  int moe_is_q2_g16;
  int has_probs;
  int pad0;
  float eps;
  float rep_penalty;
  float routed_scaling_factor;
  float moe_topk_threshold;
  float residual_scale;
  float qk_eps;
  float branch_scale;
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
  int out_tokens[16];
  int stop_ids[16];
};

struct GpuBatchState {
  int B;
  int step_count;
  int any_active;
  int stop_count;
  int max_steps;
  int rep_enable;
  int eos_token_id;
  int V;
  int pen_words_per_slot;
  int pad0;
  int stop_ids[16];
  int active_slots[256];
  int slot_past_len[256];
  int slot_cur_tok[256];
  int slot_rem_tokens[256];
  int slot_stopped[256];
  int out_tokens[8 * 256];
};

inline bool should_skip(constant StepParams& p, device const GpuDecodeState* st, device const GpuBatchState* bst) {
  return (p.multi_step != 0 && st->stop_reached != 0) || (p.batch_multi_step != 0 && bst->any_active == 0);
}

inline half4 unpack_lo4_magic(uint w) {
  const ushort4 u = ushort4(w & 0xFu, (w >> 4) & 0xFu, (w >> 8) & 0xFu, (w >> 12) & 0xFu) | 0x6400u;
  return as_type<half4>(u) - 1032.0h;
}

inline half4 unpack_hi4_magic(uint w) {
  const ushort4 u = ushort4((w >> 16) & 0xFu, (w >> 20) & 0xFu, (w >> 24) & 0xFu, (w >> 28) & 0xFu) | 0x6400u;
  return as_type<half4>(u) - 1032.0h;
}

inline half4 unpack_q2_magic4(uint w, int bit_shift) {
  const uint s = w >> bit_shift;
  const ushort4 u = ushort4(s & 3u, (s >> 2) & 3u, (s >> 4) & 3u, (s >> 6) & 3u) | 0x6400u;
  return as_type<half4>(u) - 1026.0h;
}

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

inline float read_dense_scale(device const uchar* base, ulong idx, int fp16) {
  if (fp16 != 0) {
    return float(reinterpret_cast<device const half*>(base)[idx]);
  }
  return reinterpret_cast<device const float*>(base)[idx];
}

// --- Init Repack Kernel: Q4 [N, nb*8 uints] + FP32/FP16 scales [N, nb] -> sg8x8 uint2 + half2 scales ---
kernel void repack_q4_sg8x8_2d(
    device const uint* src_q4 [[buffer(0)]],
    device const uchar* src_sc [[buffer(1)]],
    device uint2* dst_sg [[buffer(2)]],
    device half2* dst_sc2 [[buffer(3)]],
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    constant float& sc_mult [[buffer(6)]],
    constant int& fp16_sc [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int rg8 = int(tg_id.x);
  const int blk = int(tg_id.y);
  const int nb = K >> 6;
  const int r0 = ((int(lane) & 1) << 1) + ((int(lane) & 8) >> 1);
  const int r1 = r0 + 1;
  const int c = ((int(lane) >> 1) & 3) + ((int(lane) & 16) >> 2);
  const int gr0 = rg8 * 8 + r0;
  const int gr1 = rg8 * 8 + r1;

  uint p0 = 0u, p1 = 0u;
  const int rw = nb << 3;
  for (int ks = 0; ks < 8; ++ks) {
    const int col = ks * 8 + c;
    const int w_idx = (blk << 3) + (col >> 3);
    const int shift = (col & 7) << 2;
    if (gr0 < N) {
      const uint nib0 = (src_q4[ulong(gr0) * ulong(rw) + ulong(w_idx)] >> shift) & 0x0Fu;
      p0 |= (nib0 << (ks << 2));
    }
    if (gr1 < N) {
      const uint nib1 = (src_q4[ulong(gr1) * ulong(rw) + ulong(w_idx)] >> shift) & 0x0Fu;
      p1 |= (nib1 << (ks << 2));
    }
  }
  dst_sg[(ulong(rg8) * ulong(nb) + ulong(blk)) * 32ul + ulong(lane)] = uint2(p0, p1);
  if (lane < 4) {
    const int rr = int(lane) * 2;
    const half s0 = (rg8 * 8 + rr < N)
        ? half(read_dense_scale(src_sc, ulong(rg8 * 8 + rr) * ulong(nb) + ulong(blk), fp16_sc) * sc_mult) : 0.0h;
    const half s1 = (rg8 * 8 + rr + 1 < N)
        ? half(read_dense_scale(src_sc, ulong(rg8 * 8 + rr + 1) * ulong(nb) + ulong(blk), fp16_sc) * sc_mult) : 0.0h;
    dst_sc2[(ulong(rg8) * ulong(nb) + ulong(blk)) * 4ul + ulong(lane)] = half2(s0, s1);
  }
}

// Repack Q3_B64 (24 bytes/block -> q4 = q3 + 4 in sg8x8 uint2 layout)
kernel void repack_q3_sg8x8_2d(
    device const uchar* src_q3 [[buffer(0)]],
    device const uchar* src_sc [[buffer(1)]],
    device uint2* dst_sg [[buffer(2)]],
    device half2* dst_sc2 [[buffer(3)]],
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    constant float& sc_mult [[buffer(6)]],
    constant int& fp16_sc [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int rg8 = int(tg_id.x);
  const int blk = int(tg_id.y);
  const int nb = K >> 6;
  const int r0 = ((int(lane) & 1) << 1) + ((int(lane) & 8) >> 1);
  const int r1 = r0 + 1;
  const int c = ((int(lane) >> 1) & 3) + ((int(lane) & 16) >> 2);
  const int gr0 = rg8 * 8 + r0;
  const int gr1 = rg8 * 8 + r1;

  device const uchar* bp0 = (gr0 < N) ? (src_q3 + (ulong(gr0) * ulong(nb) + ulong(blk)) * 24ul) : nullptr;
  device const uchar* bp1 = (gr1 < N) ? (src_q3 + (ulong(gr1) * ulong(nb) + ulong(blk)) * 24ul) : nullptr;

  uint p0 = 0u, p1 = 0u;
  for (int ks = 0; ks < 8; ++ks) {
    const int col = ks * 8 + c;
    const int j = col >> 2;
    const int l2 = col & 3;
    if (bp0) {
      const uint lo2 = (uint(bp0[j]) >> (2 * l2)) & 3u;
      const uint hi16 = uint(bp0[16 + 2 * l2]) | (uint(bp0[16 + 2 * l2 + 1]) << 8);
      const uint q4 = (lo2 | (((hi16 >> j) & 1u) << 2)) + 4u;
      p0 |= (q4 << (ks << 2));
    }
    if (bp1) {
      const uint lo2 = (uint(bp1[j]) >> (2 * l2)) & 3u;
      const uint hi16 = uint(bp1[16 + 2 * l2]) | (uint(bp1[16 + 2 * l2 + 1]) << 8);
      const uint q4 = (lo2 | (((hi16 >> j) & 1u) << 2)) + 4u;
      p1 |= (q4 << (ks << 2));
    }
  }
  dst_sg[(ulong(rg8) * ulong(nb) + ulong(blk)) * 32ul + ulong(lane)] = uint2(p0, p1);
  if (lane < 4) {
    const int rr = int(lane) * 2;
    const half s0 = (rg8 * 8 + rr < N)
        ? half(read_dense_scale(src_sc, ulong(rg8 * 8 + rr) * ulong(nb) + ulong(blk), fp16_sc) * sc_mult) : 0.0h;
    const half s1 = (rg8 * 8 + rr + 1 < N)
        ? half(read_dense_scale(src_sc, ulong(rg8 * 8 + rr + 1) * ulong(nb) + ulong(blk), fp16_sc) * sc_mult) : 0.0h;
    dst_sc2[(ulong(rg8) * ulong(nb) + ulong(blk)) * 4ul + ulong(lane)] = half2(s0, s1);
  }
}

// Repack Q2_B64 / Q2_G16 -> sg8x8 compact uint ((p1 << 16) | p0) + half2 group-16 scales [rg8, nb, 4 sc_idx, 4 g]
kernel void repack_q2g16_sg8x8_2d(
    device const uchar* src_q2 [[buffer(0)]],
    device const uchar* src_sc [[buffer(1)]],
    device uint* dst_sg [[buffer(2)]],
    device half2* dst_sc2 [[buffer(3)]],
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    constant float& sc_mult [[buffer(6)]],
    constant int& is_g16 [[buffer(7)]],
    constant int& fp16_sc [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int rg8 = int(tg_id.x);
  const int blk = int(tg_id.y);
  const int nb = K >> 6;
  const int r0 = ((int(lane) & 1) << 1) + ((int(lane) & 8) >> 1);
  const int r1 = r0 + 1;
  const int c = ((int(lane) >> 1) & 3) + ((int(lane) & 16) >> 2);
  const int gr0 = rg8 * 8 + r0;
  const int gr1 = rg8 * 8 + r1;
  const ulong bpb = (is_g16 != 0) ? 20ul : 16ul;

  device const uchar* bp0 = (gr0 < N) ? (src_q2 + (ulong(gr0) * ulong(nb) + ulong(blk)) * bpb) : nullptr;
  device const uchar* bp1 = (gr1 < N) ? (src_q2 + (ulong(gr1) * ulong(nb) + ulong(blk)) * bpb) : nullptr;

  uint p0 = 0u, p1 = 0u;
  for (int ks = 0; ks < 8; ++ks) {
    const int col = ks * 8 + c;
    const int j = col >> 2;
    const int l2 = col & 3;
    if (bp0) {
      const uint q2 = (uint(bp0[j]) >> (2 * l2)) & 3u;
      p0 |= (q2 << (ks * 2));
    }
    if (bp1) {
      const uint q2 = (uint(bp1[j]) >> (2 * l2)) & 3u;
      p1 |= (q2 << (ks * 2));
    }
  }
  dst_sg[(ulong(rg8) * ulong(nb) + ulong(blk)) * 32ul + ulong(lane)] = (p1 << 16) | p0;

  if (lane < 16) {
    const int sc_idx = int(lane) >> 2;
    const int g = int(lane) & 3;
    const int rr = sc_idx * 2;
    const int row_a = rg8 * 8 + rr;
    const int row_b = row_a + 1;
    float s0_f = (row_a < N) ? read_dense_scale(src_sc, ulong(row_a) * ulong(nb) + ulong(blk), fp16_sc) * sc_mult : 0.0f;
    float s1_f = (row_b < N) ? read_dense_scale(src_sc, ulong(row_b) * ulong(nb) + ulong(blk), fp16_sc) * sc_mult : 0.0f;
    if (is_g16 != 0) {
      if (row_a < N) {
        device const char* sub0 = reinterpret_cast<device const char*>(src_q2 + (ulong(row_a) * ulong(nb) + ulong(blk)) * 20ul + 16ul);
        s0_f *= float(sub0[g]);
      }
      if (row_b < N) {
        device const char* sub1 = reinterpret_cast<device const char*>(src_q2 + (ulong(row_b) * ulong(nb) + ulong(blk)) * 20ul + 16ul);
        s1_f *= float(sub1[g]);
      }
    }
    dst_sc2[(ulong(rg8) * ulong(nb) + ulong(blk)) * 16ul + ulong(sc_idx) * 4ul + ulong(g)] = half2(half(s0_f), half(s1_f));
  }
}

// --- Multi-Step Control Kernels ---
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

kernel void prep_batch_step(
    device GpuBatchState* bst [[buffer(0)]],
    device int* in_ids [[buffer(1)]],
    device int* pos_ids [[buffer(2)]],
    device int* slot_ids [[buffer(3)]],
    device int* kv_wpos [[buffer(4)]],
    device int* lm_slots [[buffer(5)]],
    device int* extra_pen_offs [[buffer(6)]],
    device int* extra_pen_cnts [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (bst->any_active == 0) return;
  const int B = bst->B;
  if (int(tid) < B) {
    const int i = int(tid);
    const int slot = bst->active_slots[i];
    in_ids[i] = bst->slot_cur_tok[i];
    pos_ids[i] = bst->slot_past_len[i];
    slot_ids[i] = slot;
    kv_wpos[i] = bst->slot_past_len[i];
    lm_slots[i] = slot;
    extra_pen_offs[i] = i;
    extra_pen_cnts[i] = (bst->slot_stopped[i] == 0) ? 1 : 0;
  }
}

kernel void finish_batch_step(
    device GpuBatchState* bst [[buffer(0)]],
    device const int* next_tokens [[buffer(1)]],
    device uint* pen_bits [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (bst->any_active == 0) return;
  const int B = bst->B;
  threadgroup atomic_int any_rem;
  if (tid == 0) atomic_store_explicit(&any_rem, 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (int(tid) < B) {
    const int i = int(tid);
    const int step = bst->step_count;
    if (bst->slot_stopped[i] != 0) {
      bst->out_tokens[step * B + i] = bst->eos_token_id;
    } else {
      const int slot = bst->active_slots[i];
      const int cur = bst->slot_cur_tok[i];
      if (bst->rep_enable != 0 && cur >= 0 && cur < bst->V) {
        pen_bits[ulong(slot) * ulong(bst->pen_words_per_slot) + ulong(cur >> 5)] |= (1u << (cur & 31));
      }
      const int nxt = next_tokens[i];
      bst->out_tokens[step * B + i] = nxt;
      bst->slot_past_len[i] += 1;
      bst->slot_rem_tokens[i] -= 1;
      bst->slot_cur_tok[i] = nxt;
      bool stop = (nxt == bst->eos_token_id) || (bst->slot_rem_tokens[i] <= 0);
      if (!stop) {
        for (int k = 0; k < bst->stop_count; ++k) {
          if (bst->stop_ids[k] == nxt) { stop = true; break; }
        }
      }
      if (stop) {
        bst->slot_stopped[i] = 1;
      } else {
        atomic_store_explicit(&any_rem, 1, memory_order_relaxed);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    bst->step_count += 1;
    if (bst->step_count >= bst->max_steps || atomic_load_explicit(&any_rem, memory_order_relaxed) == 0) {
      bst->any_active = 0;
    }
  }
}

// --- FP16 End-to-End Embedding & Norms ---
kernel void gather_emb_q4_h(
    device const uchar* emb_q4 [[buffer(0)]],
    device const float* emb_scales [[buffer(1)]],
    device const int* input_ids [[buffer(2)]],
    constant StepParams& p [[buffer(3)]],
    device half* out [[buffer(4)]],
    device const GpuDecodeState* st [[buffer(5)]],
    device const GpuBatchState* bst [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (should_skip(p, st, bst)) return;
  const int d = int(gid.x);
  const int s = int(gid.y);
  if (s >= p.S || d >= p.H) return;
  const int tok = input_ids[s];
  if (tok < 0 || tok >= p.V) {
    out[ulong(s) * ulong(p.H) + ulong(d)] = 0.0h;
    return;
  }
  const int nb = p.H >> 6;
  const int blk = d >> 6;
  const int in_blk = d & 63;
  const uchar b = emb_q4[ulong(tok) * ulong(p.H >> 1) + ulong(blk << 5) + ulong(in_blk >> 1)];
  const int nib = (in_blk & 1) ? int(b >> 4) : int(b & 0x0F);
  const float sc = emb_scales[ulong(tok) * ulong(nb) + ulong(blk)];
  out[ulong(s) * ulong(p.H) + ulong(d)] = half(float(nib - 8) * sc * p.residual_scale);
}

kernel void rmsnorm_h(
    device const half* x [[buffer(0)]],
    device const half* w [[buffer(1)]],
    constant StepParams& p [[buffer(2)]],
    device half* out [[buffer(3)]],
    device const GpuDecodeState* st [[buffer(4)]],
    device const GpuBatchState* bst [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (should_skip(p, st, bst)) return;
  const int s = int(tg_id);
  if (s >= p.S) return;
  device const half4* xs4 = reinterpret_cast<device const half4*>(x + ulong(s) * ulong(p.H));
  device const half4* ws4 = reinterpret_cast<device const half4*>(w);
  device half4* os4 = reinterpret_cast<device half4*>(out + ulong(s) * ulong(p.H));
  const int h4 = p.H >> 2;

  float sq = 0.0f;
  for (int i = int(tid); i < h4; i += int(tg_size)) {
    const float4 v = float4(xs4[i]);
    sq += dot(v, v);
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
  for (int i = int(tid); i < h4; i += int(tg_size)) {
    const float4 v = float4(xs4[i]) * inv * float4(ws4[i]);
    os4[i] = half4(v);
  }
}

kernel void skip_rmsnorm_h(
    device half* residual [[buffer(0)]],
    device const half* branch_out [[buffer(1)]],
    device const half* w [[buffer(2)]],
    constant StepParams& p [[buffer(3)]],
    device half* normed_out [[buffer(4)]],
    device const GpuDecodeState* st [[buffer(5)]],
    device const GpuBatchState* bst [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (should_skip(p, st, bst)) return;
  const int s = int(tg_id);
  if (s >= p.S) return;
  device half4* rs4 = reinterpret_cast<device half4*>(residual + ulong(s) * ulong(p.H));
  device const half4* bs4 = reinterpret_cast<device const half4*>(branch_out + ulong(s) * ulong(p.H));
  device const half4* ws4 = reinterpret_cast<device const half4*>(w);
  device half4* ns4 = reinterpret_cast<device half4*>(normed_out + ulong(s) * ulong(p.H));
  const int h4 = p.H >> 2;

  float sq = 0.0f;
  const float bscale = p.branch_scale;
  for (int i = int(tid); i < h4; i += int(tg_size)) {
    const float4 sum = float4(rs4[i]) + float4(bs4[i]) * bscale;
    rs4[i] = half4(sum);
    sq += dot(sum, sum);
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
  for (int i = int(tid); i < h4; i += int(tg_size)) {
    const float4 v = float4(rs4[i]) * inv * float4(ws4[i]);
    ns4[i] = half4(v);
  }
}

// --- Unified-Repacked Q4 GEMV & Multi-M & Register-Dequant SIMDGroup GEMM ---
// M=1: 64 rows/TG (4 simdgroups x 16 rows), 104 GB/s on M4!
kernel void q4_gemv_unified_2rg_h(
    device const half* x [[buffer(0)]],
    device const uint2* w_sg [[buffer(1)]],
    device const half2* w_sc2 [[buffer(2)]],
    device const half* bias [[buffer(3)]],
    constant StepParams& p [[buffer(4)]],
    device half* out [[buffer(5)]],
    device const GpuDecodeState* st [[buffer(6)]],
    device const GpuBatchState* bst [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (should_skip(p, st, bst)) return;
  const int rg8_0 = int(tg_id) * 8 + int(simd_id) * 2;
  const int rg8_1 = rg8_0 + 1;
  const int r0 = ((int(lane) & 1) << 1) + ((int(lane) & 8) >> 1);
  const int c = ((int(lane) >> 1) & 3) + ((int(lane) & 16) >> 2);
  const int sc_idx = (int(lane) & 1) + ((int(lane) & 8) >> 2);
  const int nb = p.K >> 6;
  const int N = p.N;

  float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
  if (rg8_0 * 8 < N) {
    for (int blk = 0; blk < nb; ++blk) {
      const ulong idx0 = ulong(rg8_0) * ulong(nb) + ulong(blk);
      const ulong idx1 = ulong(rg8_1) * ulong(nb) + ulong(blk);
      const uint2 pk0 = w_sg[idx0 * 32ul + ulong(lane)];
      const half2 sc0 = w_sc2[idx0 * 4ul + ulong(sc_idx)];
      const uint2 pk1 = w_sg[idx1 * 32ul + ulong(lane)];
      const half2 sc1 = w_sc2[idx1 * 4ul + ulong(sc_idx)];
      device const half* xp = x + (blk << 6) + c;
      half s0 = 0.0h, s1 = 0.0h, t0 = 0.0h, t1 = 0.0h;
      #pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int sh = ks << 2;
        const half xv = xp[ks * 8];
        s0 += (as_type<half>(ushort(((pk0.x >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * xv;
        s1 += (as_type<half>(ushort(((pk0.y >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * xv;
        t0 += (as_type<half>(ushort(((pk1.x >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * xv;
        t1 += (as_type<half>(ushort(((pk1.y >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * xv;
      }
      a0 += float(s0) * float(sc0.x); a1 += float(s1) * float(sc0.y);
      b0 += float(t0) * float(sc1.x); b1 += float(t1) * float(sc1.y);
    }
  }
  a0 += simd_shuffle_xor(a0, 16); a0 += simd_shuffle_xor(a0, 4); a0 += simd_shuffle_xor(a0, 2);
  a1 += simd_shuffle_xor(a1, 16); a1 += simd_shuffle_xor(a1, 4); a1 += simd_shuffle_xor(a1, 2);
  b0 += simd_shuffle_xor(b0, 16); b0 += simd_shuffle_xor(b0, 4); b0 += simd_shuffle_xor(b0, 2);
  b1 += simd_shuffle_xor(b1, 16); b1 += simd_shuffle_xor(b1, 4); b1 += simd_shuffle_xor(b1, 2);
  if (c == 0) {
    const int row_a = rg8_0 * 8 + r0;
    const int row_b = rg8_1 * 8 + r0;
    if (row_a < N) out[row_a] = half(a0 + (p.has_bias ? float(bias[row_a]) : 0.0f));
    if (row_a + 1 < N) out[row_a + 1] = half(a1 + (p.has_bias ? float(bias[row_a + 1]) : 0.0f));
    if (row_b < N) out[row_b] = half(b0 + (p.has_bias ? float(bias[row_b]) : 0.0f));
    if (row_b + 1 < N) out[row_b + 1] = half(b1 + (p.has_bias ? float(bias[row_b + 1]) : 0.0f));
  }
}

// M=1 small-N large-K split-K GEMV (8 rows/TG, 4 simdgroups split K -> 8x higher TG occupancy for D)
kernel void q4_gemv_splitk_8r_h(
    device const half* x [[buffer(0)]],
    device const uint2* w_sg [[buffer(1)]],
    device const half2* w_sc2 [[buffer(2)]],
    device const half* bias [[buffer(3)]],
    constant StepParams& p [[buffer(4)]],
    device half* out [[buffer(5)]],
    device const GpuDecodeState* st [[buffer(6)]],
    device const GpuBatchState* bst [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (should_skip(p, st, bst)) return;
  const int rg8 = int(tg_id);
  const int N = p.N;
  if (rg8 * 8 >= N) return;
  const int r0 = ((int(lane) & 1) << 1) + ((int(lane) & 8) >> 1);
  const int c = ((int(lane) >> 1) & 3) + ((int(lane) & 16) >> 2);
  const int sc_idx = (int(lane) & 1) + ((int(lane) & 8) >> 2);
  const int nb = p.K >> 6;

  float a0 = 0.0f, a1 = 0.0f;
  for (int blk = int(simd_id); blk < nb; blk += 4) {
    const ulong idx = ulong(rg8) * ulong(nb) + ulong(blk);
    const uint2 pk = w_sg[idx * 32ul + ulong(lane)];
    const half2 sc = w_sc2[idx * 4ul + ulong(sc_idx)];
    device const half* xp = x + (blk << 6) + c;
    half s0 = 0.0h, s1 = 0.0h;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int sh = ks << 2;
      const half xv = xp[ks * 8];
      s0 += (as_type<half>(ushort(((pk.x >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * xv;
      s1 += (as_type<half>(ushort(((pk.y >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * xv;
    }
    a0 += float(s0 * sc.x);
    a1 += float(s1 * sc.y);
  }
  a0 += simd_shuffle_xor(a0, 16); a0 += simd_shuffle_xor(a0, 4); a0 += simd_shuffle_xor(a0, 2);
  a1 += simd_shuffle_xor(a1, 16); a1 += simd_shuffle_xor(a1, 4); a1 += simd_shuffle_xor(a1, 2);

  threadgroup float partials[4][8];
  if (c == 0) {
    partials[simd_id][r0] = a0;
    partials[simd_id][r0 + 1] = a1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 8) {
    const int row = rg8 * 8 + int(tid);
    if (row < N) {
      float sum = partials[0][tid] + partials[1][tid] + partials[2][tid] + partials[3][tid];
      if (p.has_bias) sum += float(bias[row]);
      out[row] = half(sum);
    }
  }
}

// M=2..3: weight reuse across M tokens in registers
kernel void q4_gemv_unified_multi_m_h(
    device const half* x [[buffer(0)]],
    device const uint2* w_sg [[buffer(1)]],
    device const half2* w_sc2 [[buffer(2)]],
    device const half* bias [[buffer(3)]],
    constant StepParams& p [[buffer(4)]],
    device half* out [[buffer(5)]],
    device const GpuDecodeState* st [[buffer(6)]],
    device const GpuBatchState* bst [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (should_skip(p, st, bst)) return;
  const int rg8 = int(tg_id) * 4 + int(simd_id);
  const int r0 = ((int(lane) & 1) << 1) + ((int(lane) & 8) >> 1);
  const int c = ((int(lane) >> 1) & 3) + ((int(lane) & 16) >> 2);
  const int sc_idx = (int(lane) & 1) + ((int(lane) & 8) >> 2);
  const int nb = p.K >> 6;
  const int row0 = rg8 * 8 + r0;
  const int row1 = row0 + 1;
  const int M = min(p.S, 4);

  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (rg8 * 8 < p.N) {
    for (int blk = 0; blk < nb; ++blk) {
      const ulong b_idx = ulong(rg8) * ulong(nb) + ulong(blk);
      const uint2 pk = w_sg[b_idx * 32ul + ulong(lane)];
      const half2 sc = w_sc2[b_idx * 4ul + ulong(sc_idx)];
      half w0[8], w1[8];
      #pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int sh = ks << 2;
        w0[ks] = (as_type<half>(ushort(((pk.x >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc.x;
        w1[ks] = (as_type<half>(ushort(((pk.y >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc.y;
      }
      const int k_base = (blk << 6) + c;
      for (int m = 0; m < M; ++m) {
        device const half* xp = x + ulong(m) * ulong(p.K) + ulong(k_base);
        half s0 = 0.0h, s1 = 0.0h;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          const half xv = xp[ks * 8];
          s0 += w0[ks] * xv;
          s1 += w1[ks] * xv;
        }
        acc0[m] += float(s0);
        acc1[m] += float(s1);
      }
    }
  }
  const float b0 = (p.has_bias && row0 < p.N) ? float(bias[row0]) : 0.0f;
  const float b1 = (p.has_bias && row1 < p.N) ? float(bias[row1]) : 0.0f;
  for (int m = 0; m < M; ++m) {
    float a0 = acc0[m], a1 = acc1[m];
    a0 += simd_shuffle_xor(a0, 16); a0 += simd_shuffle_xor(a0, 4); a0 += simd_shuffle_xor(a0, 2);
    a1 += simd_shuffle_xor(a1, 16); a1 += simd_shuffle_xor(a1, 4); a1 += simd_shuffle_xor(a1, 2);
    if (c == 0) {
      if (row0 < p.N) out[ulong(m) * ulong(p.N) + ulong(row0)] = half(a0 + b0);
      if (row1 < p.N) out[ulong(m) * ulong(p.N) + ulong(row1)] = half(a1 + b1);
    }
  }
}

// M=4..16: 16x64 tile, ZERO threadgroup sw, ZERO double barrier
kernel void q4_gemm_sg_reg_16x64_h(
    device const half* x [[buffer(0)]],
    device const uint2* w_sg [[buffer(1)]],
    device const half2* w_sc2 [[buffer(2)]],
    device const half* bias [[buffer(3)]],
    constant StepParams& p [[buffer(4)]],
    device half* out [[buffer(5)]],
    device const GpuDecodeState* st [[buffer(6)]],
    device const GpuBatchState* bst [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (should_skip(p, st, bst)) return;
  const int n0 = int(tg_id.x) * 64;
  const int s0 = int(tg_id.y) * 16;
  const int tile_s = min(16, p.S - s0);
  if (tile_s <= 0 || n0 >= p.N) return;

  threadgroup half sx[16][68];
  const int nb = p.K >> 6;
  const int rg8_base = (n0 >> 3) + int(simd_id) * 2;
  const int sc_idx = (int(lane) & 1) + ((int(lane) & 8) >> 2);

  simdgroup_float8x8 mc00(0.0f), mc01(0.0f), mc10(0.0f), mc11(0.0f);

  for (int blk = 0; blk < nb; ++blk) {
    const int k0 = blk << 6;
    for (int i = int(tid); i < 256; i += 128) {
      const int ts = i >> 4, kk = (i & 15) << 2;
      half4 hv = (ts < tile_s) ? *reinterpret_cast<device const half4*>(x + ulong(s0 + ts) * ulong(p.K) + ulong(k0 + kk)) : half4(0.0h);
      *reinterpret_cast<threadgroup half4*>(&sx[ts][kk]) = hv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong b0 = ulong(rg8_base + 0) * ulong(nb) + ulong(blk);
    const ulong b1 = ulong(rg8_base + 1) * ulong(nb) + ulong(blk);
    const uint2 pk0 = w_sg[b0 * 32ul + ulong(lane)];
    const uint2 pk1 = w_sg[b1 * 32ul + ulong(lane)];
    const half2 sc0 = w_sc2[b0 * 4ul + ulong(sc_idx)];
    const half2 sc1 = w_sc2[b1 * 4ul + ulong(sc_idx)];
    const bool has_m1 = (tile_s > 8);

    for (int ks = 0; ks < 8; ++ks) {
      const int sh = ks << 2;
      simdgroup_half8x8 ma0, mb0, mb1;
      simdgroup_load(ma0, &sx[0][ks << 3], 68, ulong2(0, 0), false);
      mb0.thread_elements()[0] = (as_type<half>(ushort(((pk0.x >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc0.x;
      mb0.thread_elements()[1] = (as_type<half>(ushort(((pk0.y >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc0.y;
      mb1.thread_elements()[0] = (as_type<half>(ushort(((pk1.x >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc1.x;
      mb1.thread_elements()[1] = (as_type<half>(ushort(((pk1.y >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc1.y;
      simdgroup_multiply_accumulate(mc00, ma0, mb0, mc00);
      simdgroup_multiply_accumulate(mc01, ma0, mb1, mc01);
      if (has_m1) {
        simdgroup_half8x8 ma1;
        simdgroup_load(ma1, &sx[8][ks << 3], 68, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(mc10, ma1, mb0, mc10);
        simdgroup_multiply_accumulate(mc11, ma1, mb1, mc11);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  auto to_half = [](simdgroup_float8x8 f) {
    simdgroup_half8x8 h;
    h.thread_elements()[0] = half(f.thread_elements()[0]);
    h.thread_elements()[1] = half(f.thread_elements()[1]);
    return h;
  };
  simdgroup_store(to_half(mc00), &sx[0][int(simd_id) * 16 + 0], 68, ulong2(0, 0), false);
  simdgroup_store(to_half(mc01), &sx[0][int(simd_id) * 16 + 8], 68, ulong2(0, 0), false);
  if (tile_s > 8) {
    simdgroup_store(to_half(mc10), &sx[8][int(simd_id) * 16 + 0], 68, ulong2(0, 0), false);
    simdgroup_store(to_half(mc11), &sx[8][int(simd_id) * 16 + 8], 68, ulong2(0, 0), false);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int out_elems = tile_s * 64;
  for (int idx = int(tid); idx < out_elems; idx += 128) {
    const int ts = idx >> 6, r = idx & 63;
    const int out_row = n0 + r;
    if (out_row < p.N) {
      const half bval = p.has_bias ? bias[out_row] : 0.0h;
      out[ulong(s0 + ts) * ulong(p.N) + ulong(out_row)] = sx[ts][r] + bval;
    }
  }
}

// M=17..48: 32x64 tile, ZERO threadgroup sw, ZERO double barrier
kernel void q4_gemm_sg_reg_32x64_h(
    device const half* x [[buffer(0)]],
    device const uint2* w_sg [[buffer(1)]],
    device const half2* w_sc2 [[buffer(2)]],
    device const half* bias [[buffer(3)]],
    constant StepParams& p [[buffer(4)]],
    device half* out [[buffer(5)]],
    device const GpuDecodeState* st [[buffer(6)]],
    device const GpuBatchState* bst [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (should_skip(p, st, bst)) return;
  const int n0 = int(tg_id.x) * 64;
  const int s0 = int(tg_id.y) * 32;
  const int tile_s = min(32, p.S - s0);
  if (tile_s <= 0 || n0 >= p.N) return;

  threadgroup half sx[32][68];
  const int nb = p.K >> 6;
  const int sg_m = int(simd_id) >> 1;
  const int sg_n = int(simd_id) & 1;
  const int m_base = sg_m * 16;
  const int rg8_base = (n0 >> 3) + sg_n * 4;
  const int sc_idx = (int(lane) & 1) + ((int(lane) & 8) >> 2);

  simdgroup_float8x8 mc00(0.0f), mc01(0.0f), mc02(0.0f), mc03(0.0f);
  simdgroup_float8x8 mc10(0.0f), mc11(0.0f), mc12(0.0f), mc13(0.0f);

  for (int blk = 0; blk < nb; ++blk) {
    const int k0 = blk << 6;
    for (int i = int(tid); i < 512; i += 128) {
      const int ts = i >> 4, kk = (i & 15) << 2;
      half4 hv = (ts < tile_s) ? *reinterpret_cast<device const half4*>(x + ulong(s0 + ts) * ulong(p.K) + ulong(k0 + kk)) : half4(0.0h);
      *reinterpret_cast<threadgroup half4*>(&sx[ts][kk]) = hv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tile_s > m_base) {
      const bool has_m1 = (tile_s > m_base + 8);
      const ulong b0 = ulong(rg8_base + 0) * ulong(nb) + ulong(blk);
      const ulong b1 = ulong(rg8_base + 1) * ulong(nb) + ulong(blk);
      const ulong b2 = ulong(rg8_base + 2) * ulong(nb) + ulong(blk);
      const ulong b3 = ulong(rg8_base + 3) * ulong(nb) + ulong(blk);
      const uint2 pk0 = w_sg[b0 * 32ul + ulong(lane)];
      const uint2 pk1 = w_sg[b1 * 32ul + ulong(lane)];
      const uint2 pk2 = w_sg[b2 * 32ul + ulong(lane)];
      const uint2 pk3 = w_sg[b3 * 32ul + ulong(lane)];
      const half2 sc0 = w_sc2[b0 * 4ul + ulong(sc_idx)];
      const half2 sc1 = w_sc2[b1 * 4ul + ulong(sc_idx)];
      const half2 sc2 = w_sc2[b2 * 4ul + ulong(sc_idx)];
      const half2 sc3 = w_sc2[b3 * 4ul + ulong(sc_idx)];

      for (int ks = 0; ks < 8; ++ks) {
        const int sh = ks << 2;
        simdgroup_half8x8 ma0, mb0, mb1, mb2, mb3;
        simdgroup_load(ma0, &sx[m_base][ks << 3], 68, ulong2(0, 0), false);
        mb0.thread_elements()[0] = (as_type<half>(ushort(((pk0.x >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc0.x;
        mb0.thread_elements()[1] = (as_type<half>(ushort(((pk0.y >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc0.y;
        mb1.thread_elements()[0] = (as_type<half>(ushort(((pk1.x >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc1.x;
        mb1.thread_elements()[1] = (as_type<half>(ushort(((pk1.y >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc1.y;
        mb2.thread_elements()[0] = (as_type<half>(ushort(((pk2.x >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc2.x;
        mb2.thread_elements()[1] = (as_type<half>(ushort(((pk2.y >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc2.y;
        mb3.thread_elements()[0] = (as_type<half>(ushort(((pk3.x >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc3.x;
        mb3.thread_elements()[1] = (as_type<half>(ushort(((pk3.y >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc3.y;
        simdgroup_multiply_accumulate(mc00, ma0, mb0, mc00);
        simdgroup_multiply_accumulate(mc01, ma0, mb1, mc01);
        simdgroup_multiply_accumulate(mc02, ma0, mb2, mc02);
        simdgroup_multiply_accumulate(mc03, ma0, mb3, mc03);
        if (has_m1) {
          simdgroup_half8x8 ma1;
          simdgroup_load(ma1, &sx[m_base + 8][ks << 3], 68, ulong2(0, 0), false);
          simdgroup_multiply_accumulate(mc10, ma1, mb0, mc10);
          simdgroup_multiply_accumulate(mc11, ma1, mb1, mc11);
          simdgroup_multiply_accumulate(mc12, ma1, mb2, mc12);
          simdgroup_multiply_accumulate(mc13, ma1, mb3, mc13);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  auto to_half = [](simdgroup_float8x8 f) {
    simdgroup_half8x8 h;
    h.thread_elements()[0] = half(f.thread_elements()[0]);
    h.thread_elements()[1] = half(f.thread_elements()[1]);
    return h;
  };
  if (tile_s > m_base) {
    simdgroup_store(to_half(mc00), &sx[m_base][sg_n * 32 + 0], 68, ulong2(0, 0), false);
    simdgroup_store(to_half(mc01), &sx[m_base][sg_n * 32 + 8], 68, ulong2(0, 0), false);
    simdgroup_store(to_half(mc02), &sx[m_base][sg_n * 32 + 16], 68, ulong2(0, 0), false);
    simdgroup_store(to_half(mc03), &sx[m_base][sg_n * 32 + 24], 68, ulong2(0, 0), false);
    if (tile_s > m_base + 8) {
      simdgroup_store(to_half(mc10), &sx[m_base + 8][sg_n * 32 + 0], 68, ulong2(0, 0), false);
      simdgroup_store(to_half(mc11), &sx[m_base + 8][sg_n * 32 + 8], 68, ulong2(0, 0), false);
      simdgroup_store(to_half(mc12), &sx[m_base + 8][sg_n * 32 + 16], 68, ulong2(0, 0), false);
      simdgroup_store(to_half(mc13), &sx[m_base + 8][sg_n * 32 + 24], 68, ulong2(0, 0), false);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int out_elems = tile_s * 64;
  for (int idx = int(tid); idx < out_elems; idx += 128) {
    const int ts = idx >> 6, r = idx & 63;
    const int out_row = n0 + r;
    if (out_row < p.N) {
      const half bval = p.has_bias ? bias[out_row] : 0.0h;
      out[ulong(s0 + ts) * ulong(p.N) + ulong(out_row)] = sx[ts][r] + bval;
    }
  }
}

// M>=49: 64x64 tile, ZERO threadgroup sw, ZERO double barrier
kernel void q4_gemm_sg_reg_64x64_h(
    device const half* x [[buffer(0)]],
    device const uint2* w_sg [[buffer(1)]],
    device const half2* w_sc2 [[buffer(2)]],
    device const half* bias [[buffer(3)]],
    constant StepParams& p [[buffer(4)]],
    device half* out [[buffer(5)]],
    device const GpuDecodeState* st [[buffer(6)]],
    device const GpuBatchState* bst [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (should_skip(p, st, bst)) return;
  const int n0 = int(tg_id.x) * 64;
  const int s0 = int(tg_id.y) * 64;
  const int tile_s = min(64, p.S - s0);
  if (tile_s <= 0 || n0 >= p.N) return;

  threadgroup half sx[64][68];
  const int nb = p.K >> 6;
  const int sg_m = int(simd_id) >> 1;
  const int sg_n = int(simd_id) & 1;
  const int m_base = sg_m * 32;
  const int rg8_base = (n0 >> 3) + sg_n * 4;
  const int sc_idx = (int(lane) & 1) + ((int(lane) & 8) >> 2);

  simdgroup_float8x8 mc[4][4];
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j)
      mc[i][j] = simdgroup_float8x8(0.0f);

  for (int blk = 0; blk < nb; ++blk) {
    const int k0 = blk << 6;
    for (int i = int(tid); i < 1024; i += 128) {
      const int ts = i >> 4, kk = (i & 15) << 2;
      half4 hv = (ts < tile_s) ? *reinterpret_cast<device const half4*>(x + ulong(s0 + ts) * ulong(p.K) + ulong(k0 + kk)) : half4(0.0h);
      *reinterpret_cast<threadgroup half4*>(&sx[ts][kk]) = hv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tile_s > m_base) {
      const ulong b0 = ulong(rg8_base + 0) * ulong(nb) + ulong(blk);
      const ulong b1 = ulong(rg8_base + 1) * ulong(nb) + ulong(blk);
      const ulong b2 = ulong(rg8_base + 2) * ulong(nb) + ulong(blk);
      const ulong b3 = ulong(rg8_base + 3) * ulong(nb) + ulong(blk);
      const uint2 pk0 = w_sg[b0 * 32ul + ulong(lane)];
      const uint2 pk1 = w_sg[b1 * 32ul + ulong(lane)];
      const uint2 pk2 = w_sg[b2 * 32ul + ulong(lane)];
      const uint2 pk3 = w_sg[b3 * 32ul + ulong(lane)];
      const half2 sc0 = w_sc2[b0 * 4ul + ulong(sc_idx)];
      const half2 sc1 = w_sc2[b1 * 4ul + ulong(sc_idx)];
      const half2 sc2 = w_sc2[b2 * 4ul + ulong(sc_idx)];
      const half2 sc3 = w_sc2[b3 * 4ul + ulong(sc_idx)];

      for (int ks = 0; ks < 8; ++ks) {
        const int sh = ks << 2;
        simdgroup_half8x8 ma0, ma1, ma2, ma3, mb0, mb1, mb2, mb3;
        mb0.thread_elements()[0] = (as_type<half>(ushort(((pk0.x >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc0.x;
        mb0.thread_elements()[1] = (as_type<half>(ushort(((pk0.y >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc0.y;
        mb1.thread_elements()[0] = (as_type<half>(ushort(((pk1.x >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc1.x;
        mb1.thread_elements()[1] = (as_type<half>(ushort(((pk1.y >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc1.y;
        mb2.thread_elements()[0] = (as_type<half>(ushort(((pk2.x >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc2.x;
        mb2.thread_elements()[1] = (as_type<half>(ushort(((pk2.y >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc2.y;
        mb3.thread_elements()[0] = (as_type<half>(ushort(((pk3.x >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc3.x;
        mb3.thread_elements()[1] = (as_type<half>(ushort(((pk3.y >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc3.y;

        simdgroup_load(ma0, &sx[m_base + 0][ks << 3], 68, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(mc[0][0], ma0, mb0, mc[0][0]);
        simdgroup_multiply_accumulate(mc[0][1], ma0, mb1, mc[0][1]);
        simdgroup_multiply_accumulate(mc[0][2], ma0, mb2, mc[0][2]);
        simdgroup_multiply_accumulate(mc[0][3], ma0, mb3, mc[0][3]);
        if (tile_s > m_base + 8) {
          simdgroup_load(ma1, &sx[m_base + 8][ks << 3], 68, ulong2(0, 0), false);
          simdgroup_multiply_accumulate(mc[1][0], ma1, mb0, mc[1][0]);
          simdgroup_multiply_accumulate(mc[1][1], ma1, mb1, mc[1][1]);
          simdgroup_multiply_accumulate(mc[1][2], ma1, mb2, mc[1][2]);
          simdgroup_multiply_accumulate(mc[1][3], ma1, mb3, mc[1][3]);
        }
        if (tile_s > m_base + 16) {
          simdgroup_load(ma2, &sx[m_base + 16][ks << 3], 68, ulong2(0, 0), false);
          simdgroup_multiply_accumulate(mc[2][0], ma2, mb0, mc[2][0]);
          simdgroup_multiply_accumulate(mc[2][1], ma2, mb1, mc[2][1]);
          simdgroup_multiply_accumulate(mc[2][2], ma2, mb2, mc[2][2]);
          simdgroup_multiply_accumulate(mc[2][3], ma2, mb3, mc[2][3]);
        }
        if (tile_s > m_base + 24) {
          simdgroup_load(ma3, &sx[m_base + 24][ks << 3], 68, ulong2(0, 0), false);
          simdgroup_multiply_accumulate(mc[3][0], ma3, mb0, mc[3][0]);
          simdgroup_multiply_accumulate(mc[3][1], ma3, mb1, mc[3][1]);
          simdgroup_multiply_accumulate(mc[3][2], ma3, mb2, mc[3][2]);
          simdgroup_multiply_accumulate(mc[3][3], ma3, mb3, mc[3][3]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  auto to_half = [](simdgroup_float8x8 f) {
    simdgroup_half8x8 h;
    h.thread_elements()[0] = half(f.thread_elements()[0]);
    h.thread_elements()[1] = half(f.thread_elements()[1]);
    return h;
  };
  for (int mi = 0; mi < 4; ++mi) {
    if (tile_s > m_base + mi * 8) {
      for (int nj = 0; nj < 4; ++nj) {
        simdgroup_store(to_half(mc[mi][nj]), &sx[m_base + mi * 8][sg_n * 32 + nj * 8], 68, ulong2(0, 0), false);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int out_elems = tile_s * 64;
  for (int idx = int(tid); idx < out_elems; idx += 128) {
    const int ts = idx >> 6, r = idx & 63;
    const int out_row = n0 + r;
    if (out_row < p.N) {
      const half bval = p.has_bias ? bias[out_row] : 0.0h;
      out[ulong(s0 + ts) * ulong(p.N) + ulong(out_row)] = sx[ts][r] + bval;
    }
  }
}

// --- Unified-Repacked Q2_B64 / Q2_G16 GEMV, Multi-M, and Register-Dequant SIMDGroup GEMM ---
kernel void q2g16_gemv_unified_2rg_h(
    device const half* x [[buffer(0)]],
    device const uint* w_sg [[buffer(1)]],
    device const half2* w_sc2 [[buffer(2)]],
    device const half* bias [[buffer(3)]],
    constant StepParams& p [[buffer(4)]],
    device half* out [[buffer(5)]],
    device const GpuDecodeState* st [[buffer(6)]],
    device const GpuBatchState* bst [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (should_skip(p, st, bst)) return;
  const int rg8_0 = int(tg_id) * 8 + int(simd_id) * 2;
  const int rg8_1 = rg8_0 + 1;
  const int r0 = ((int(lane) & 1) << 1) + ((int(lane) & 8) >> 1);
  const int c = ((int(lane) >> 1) & 3) + ((int(lane) & 16) >> 2);
  const int sc_idx = (int(lane) & 1) + ((int(lane) & 8) >> 2);
  const int nb = p.K >> 6;
  const int N = p.N;

  float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
  if (rg8_0 * 8 < N) {
    for (int blk = 0; blk < nb; ++blk) {
      const ulong idx0 = ulong(rg8_0) * ulong(nb) + ulong(blk);
      const ulong idx1 = ulong(rg8_1) * ulong(nb) + ulong(blk);
      const uint pk0 = w_sg[idx0 * 32ul + ulong(lane)];
      const uint pk1 = w_sg[idx1 * 32ul + ulong(lane)];
      device const half* xp = x + (blk << 6) + c;
      device const half2* gp0 = w_sc2 + idx0 * 16ul + ulong(sc_idx) * 4ul;
      device const half2* gp1 = w_sc2 + idx1 * 16ul + ulong(sc_idx) * 4ul;
      #pragma unroll
      for (int g = 0; g < 4; ++g) {
        const half2 sc0 = gp0[g];
        const half2 sc1 = gp1[g];
        const int ks0 = g * 2;
        const int sh0_a = ks0 * 2, sh0_b = ks0 * 2 + 2;
        const half xv0 = xp[ks0 * 8], xv1 = xp[(ks0 + 1) * 8];
        const half s0 = (as_type<half>(ushort(((pk0 >> sh0_a) & 3u) | 0x6400u)) - 1026.0h) * xv0
                      + (as_type<half>(ushort(((pk0 >> sh0_b) & 3u) | 0x6400u)) - 1026.0h) * xv1;
        const half s1 = (as_type<half>(ushort(((pk0 >> (16 + sh0_a)) & 3u) | 0x6400u)) - 1026.0h) * xv0
                      + (as_type<half>(ushort(((pk0 >> (16 + sh0_b)) & 3u) | 0x6400u)) - 1026.0h) * xv1;
        const half t0 = (as_type<half>(ushort(((pk1 >> sh0_a) & 3u) | 0x6400u)) - 1026.0h) * xv0
                      + (as_type<half>(ushort(((pk1 >> sh0_b) & 3u) | 0x6400u)) - 1026.0h) * xv1;
        const half t1 = (as_type<half>(ushort(((pk1 >> (16 + sh0_a)) & 3u) | 0x6400u)) - 1026.0h) * xv0
                      + (as_type<half>(ushort(((pk1 >> (16 + sh0_b)) & 3u) | 0x6400u)) - 1026.0h) * xv1;
        a0 += float(s0) * float(sc0.x); a1 += float(s1) * float(sc0.y);
        b0 += float(t0) * float(sc1.x); b1 += float(t1) * float(sc1.y);
      }
    }
  }
  a0 += simd_shuffle_xor(a0, 16); a0 += simd_shuffle_xor(a0, 4); a0 += simd_shuffle_xor(a0, 2);
  a1 += simd_shuffle_xor(a1, 16); a1 += simd_shuffle_xor(a1, 4); a1 += simd_shuffle_xor(a1, 2);
  b0 += simd_shuffle_xor(b0, 16); b0 += simd_shuffle_xor(b0, 4); b0 += simd_shuffle_xor(b0, 2);
  b1 += simd_shuffle_xor(b1, 16); b1 += simd_shuffle_xor(b1, 4); b1 += simd_shuffle_xor(b1, 2);
  if (c == 0) {
    const int row_a = rg8_0 * 8 + r0;
    const int row_b = rg8_1 * 8 + r0;
    if (row_a < N) out[row_a] = half(a0 + (p.has_bias ? float(bias[row_a]) : 0.0f));
    if (row_a + 1 < N) out[row_a + 1] = half(a1 + (p.has_bias ? float(bias[row_a + 1]) : 0.0f));
    if (row_b < N) out[row_b] = half(b0 + (p.has_bias ? float(bias[row_b]) : 0.0f));
    if (row_b + 1 < N) out[row_b + 1] = half(b1 + (p.has_bias ? float(bias[row_b + 1]) : 0.0f));
  }
}

kernel void q2g16_gemv_unified_multi_m_h(
    device const half* x [[buffer(0)]],
    device const uint* w_sg [[buffer(1)]],
    device const half2* w_sc2 [[buffer(2)]],
    device const half* bias [[buffer(3)]],
    constant StepParams& p [[buffer(4)]],
    device half* out [[buffer(5)]],
    device const GpuDecodeState* st [[buffer(6)]],
    device const GpuBatchState* bst [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (should_skip(p, st, bst)) return;
  const int rg8 = int(tg_id) * 4 + int(simd_id);
  const int r0 = ((int(lane) & 1) << 1) + ((int(lane) & 8) >> 1);
  const int c = ((int(lane) >> 1) & 3) + ((int(lane) & 16) >> 2);
  const int sc_idx = (int(lane) & 1) + ((int(lane) & 8) >> 2);
  const int nb = p.K >> 6;
  const int row0 = rg8 * 8 + r0;
  const int row1 = row0 + 1;
  const int M = min(p.S, 4);

  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (rg8 * 8 < p.N) {
    for (int blk = 0; blk < nb; ++blk) {
      const ulong b_idx = ulong(rg8) * ulong(nb) + ulong(blk);
      const uint pk = w_sg[b_idx * 32ul + ulong(lane)];
      device const half2* gp = w_sc2 + b_idx * 16ul + ulong(sc_idx) * 4ul;
      half w0[8], w1[8];
      #pragma unroll
      for (int g = 0; g < 4; ++g) {
        const half2 sc = gp[g];
        const int ks0 = g * 2;
        const int sh0 = ks0 * 2, sh1 = ks0 * 2 + 2;
        w0[ks0]     = (as_type<half>(ushort(((pk >> sh0) & 3u) | 0x6400u)) - 1026.0h) * sc.x;
        w0[ks0 + 1] = (as_type<half>(ushort(((pk >> sh1) & 3u) | 0x6400u)) - 1026.0h) * sc.x;
        w1[ks0]     = (as_type<half>(ushort(((pk >> (16 + sh0)) & 3u) | 0x6400u)) - 1026.0h) * sc.y;
        w1[ks0 + 1] = (as_type<half>(ushort(((pk >> (16 + sh1)) & 3u) | 0x6400u)) - 1026.0h) * sc.y;
      }
      const int k_base = (blk << 6) + c;
      for (int m = 0; m < M; ++m) {
        device const half* xp = x + ulong(m) * ulong(p.K) + ulong(k_base);
        half s0 = 0.0h, s1 = 0.0h;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          const half xv = xp[ks * 8];
          s0 += w0[ks] * xv;
          s1 += w1[ks] * xv;
        }
        acc0[m] += float(s0);
        acc1[m] += float(s1);
      }
    }
  }
  const float b0 = (p.has_bias && row0 < p.N) ? float(bias[row0]) : 0.0f;
  const float b1 = (p.has_bias && row1 < p.N) ? float(bias[row1]) : 0.0f;
  for (int m = 0; m < M; ++m) {
    float a0 = acc0[m], a1 = acc1[m];
    a0 += simd_shuffle_xor(a0, 16); a0 += simd_shuffle_xor(a0, 4); a0 += simd_shuffle_xor(a0, 2);
    a1 += simd_shuffle_xor(a1, 16); a1 += simd_shuffle_xor(a1, 4); a1 += simd_shuffle_xor(a1, 2);
    if (c == 0) {
      if (row0 < p.N) out[ulong(m) * ulong(p.N) + ulong(row0)] = half(a0 + b0);
      if (row1 < p.N) out[ulong(m) * ulong(p.N) + ulong(row1)] = half(a1 + b1);
    }
  }
}

kernel void q2g16_gemm_sg_reg_16x64_h(
    device const half* x [[buffer(0)]],
    device const uint* w_sg [[buffer(1)]],
    device const half2* w_sc2 [[buffer(2)]],
    device const half* bias [[buffer(3)]],
    constant StepParams& p [[buffer(4)]],
    device half* out [[buffer(5)]],
    device const GpuDecodeState* st [[buffer(6)]],
    device const GpuBatchState* bst [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (should_skip(p, st, bst)) return;
  const int n0 = int(tg_id.x) * 64;
  const int s0 = int(tg_id.y) * 16;
  const int tile_s = min(16, p.S - s0);
  if (tile_s <= 0 || n0 >= p.N) return;

  threadgroup half sx[16][68];
  const int nb = p.K >> 6;
  const int rg8_base = (n0 >> 3) + int(simd_id) * 2;
  const int sc_idx = (int(lane) & 1) + ((int(lane) & 8) >> 2);
  simdgroup_float8x8 mc00(0.0f), mc01(0.0f), mc10(0.0f), mc11(0.0f);

  for (int blk = 0; blk < nb; ++blk) {
    const int k0 = blk << 6;
    for (int i = int(tid); i < 256; i += 128) {
      const int ts = i >> 4, kk = (i & 15) << 2;
      half4 hv = (ts < tile_s) ? *reinterpret_cast<device const half4*>(x + ulong(s0 + ts) * ulong(p.K) + ulong(k0 + kk)) : half4(0.0h);
      *reinterpret_cast<threadgroup half4*>(&sx[ts][kk]) = hv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong b0 = ulong(rg8_base + 0) * ulong(nb) + ulong(blk);
    const ulong b1 = ulong(rg8_base + 1) * ulong(nb) + ulong(blk);
    const uint pk0 = w_sg[b0 * 32ul + ulong(lane)];
    const uint pk1 = w_sg[b1 * 32ul + ulong(lane)];
    device const half2* gp0 = w_sc2 + b0 * 16ul + ulong(sc_idx) * 4ul;
    device const half2* gp1 = w_sc2 + b1 * 16ul + ulong(sc_idx) * 4ul;
    const bool has_m1 = (tile_s > 8);

    for (int g = 0; g < 4; ++g) {
      const half2 sc0 = gp0[g];
      const half2 sc1 = gp1[g];
      for (int sub = 0; sub < 2; ++sub) {
        const int ks = g * 2 + sub;
        const int sh = ks * 2;
        simdgroup_half8x8 ma0, mb0, mb1;
        simdgroup_load(ma0, &sx[0][ks << 3], 68, ulong2(0, 0), false);
        mb0.thread_elements()[0] = (as_type<half>(ushort(((pk0 >> sh) & 3u) | 0x6400u)) - 1026.0h) * sc0.x;
        mb0.thread_elements()[1] = (as_type<half>(ushort(((pk0 >> (16 + sh)) & 3u) | 0x6400u)) - 1026.0h) * sc0.y;
        mb1.thread_elements()[0] = (as_type<half>(ushort(((pk1 >> sh) & 3u) | 0x6400u)) - 1026.0h) * sc1.x;
        mb1.thread_elements()[1] = (as_type<half>(ushort(((pk1 >> (16 + sh)) & 3u) | 0x6400u)) - 1026.0h) * sc1.y;
        simdgroup_multiply_accumulate(mc00, ma0, mb0, mc00);
        simdgroup_multiply_accumulate(mc01, ma0, mb1, mc01);
        if (has_m1) {
          simdgroup_half8x8 ma1;
          simdgroup_load(ma1, &sx[8][ks << 3], 68, ulong2(0, 0), false);
          simdgroup_multiply_accumulate(mc10, ma1, mb0, mc10);
          simdgroup_multiply_accumulate(mc11, ma1, mb1, mc11);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  auto to_half = [](simdgroup_float8x8 f) {
    simdgroup_half8x8 h;
    h.thread_elements()[0] = half(f.thread_elements()[0]);
    h.thread_elements()[1] = half(f.thread_elements()[1]);
    return h;
  };
  simdgroup_store(to_half(mc00), &sx[0][int(simd_id) * 16 + 0], 68, ulong2(0, 0), false);
  simdgroup_store(to_half(mc01), &sx[0][int(simd_id) * 16 + 8], 68, ulong2(0, 0), false);
  if (tile_s > 8) {
    simdgroup_store(to_half(mc10), &sx[8][int(simd_id) * 16 + 0], 68, ulong2(0, 0), false);
    simdgroup_store(to_half(mc11), &sx[8][int(simd_id) * 16 + 8], 68, ulong2(0, 0), false);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int out_elems = tile_s * 64;
  for (int idx = int(tid); idx < out_elems; idx += 128) {
    const int ts = idx >> 6, r = idx & 63;
    const int out_row = n0 + r;
    if (out_row < p.N) {
      const half bval = p.has_bias ? bias[out_row] : 0.0h;
      out[ulong(s0 + ts) * ulong(p.N) + ulong(out_row)] = sx[ts][r] + bval;
    }
  }
}

kernel void q2g16_gemm_sg_reg_32x64_h(
    device const half* x [[buffer(0)]],
    device const uint* w_sg [[buffer(1)]],
    device const half2* w_sc2 [[buffer(2)]],
    device const half* bias [[buffer(3)]],
    constant StepParams& p [[buffer(4)]],
    device half* out [[buffer(5)]],
    device const GpuDecodeState* st [[buffer(6)]],
    device const GpuBatchState* bst [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (should_skip(p, st, bst)) return;
  const int n0 = int(tg_id.x) * 64;
  const int s0 = int(tg_id.y) * 32;
  const int tile_s = min(32, p.S - s0);
  if (tile_s <= 0 || n0 >= p.N) return;

  threadgroup half sx[32][68];
  const int nb = p.K >> 6;
  const int sg_m = int(simd_id) >> 1;
  const int sg_n = int(simd_id) & 1;
  const int m_base = sg_m * 16;
  const int rg8_base = (n0 >> 3) + sg_n * 4;
  const int sc_idx = (int(lane) & 1) + ((int(lane) & 8) >> 2);

  simdgroup_float8x8 mc00(0.0f), mc01(0.0f), mc02(0.0f), mc03(0.0f);
  simdgroup_float8x8 mc10(0.0f), mc11(0.0f), mc12(0.0f), mc13(0.0f);

  for (int blk = 0; blk < nb; ++blk) {
    const int k0 = blk << 6;
    for (int i = int(tid); i < 512; i += 128) {
      const int ts = i >> 4, kk = (i & 15) << 2;
      half4 hv = (ts < tile_s) ? *reinterpret_cast<device const half4*>(x + ulong(s0 + ts) * ulong(p.K) + ulong(k0 + kk)) : half4(0.0h);
      *reinterpret_cast<threadgroup half4*>(&sx[ts][kk]) = hv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tile_s > m_base) {
      const bool has_m1 = (tile_s > m_base + 8);
      const ulong b0 = ulong(rg8_base + 0) * ulong(nb) + ulong(blk);
      const ulong b1 = ulong(rg8_base + 1) * ulong(nb) + ulong(blk);
      const ulong b2 = ulong(rg8_base + 2) * ulong(nb) + ulong(blk);
      const ulong b3 = ulong(rg8_base + 3) * ulong(nb) + ulong(blk);
      const uint pk0 = w_sg[b0 * 32ul + ulong(lane)];
      const uint pk1 = w_sg[b1 * 32ul + ulong(lane)];
      const uint pk2 = w_sg[b2 * 32ul + ulong(lane)];
      const uint pk3 = w_sg[b3 * 32ul + ulong(lane)];
      device const half2* gp0 = w_sc2 + b0 * 16ul + ulong(sc_idx) * 4ul;
      device const half2* gp1 = w_sc2 + b1 * 16ul + ulong(sc_idx) * 4ul;
      device const half2* gp2 = w_sc2 + b2 * 16ul + ulong(sc_idx) * 4ul;
      device const half2* gp3 = w_sc2 + b3 * 16ul + ulong(sc_idx) * 4ul;

      for (int g = 0; g < 4; ++g) {
        const half2 sc0 = gp0[g], sc1 = gp1[g], sc2 = gp2[g], sc3 = gp3[g];
        for (int sub = 0; sub < 2; ++sub) {
          const int ks = g * 2 + sub;
          const int sh = ks * 2;
          simdgroup_half8x8 ma0, mb0, mb1, mb2, mb3;
          simdgroup_load(ma0, &sx[m_base][ks << 3], 68, ulong2(0, 0), false);
          mb0.thread_elements()[0] = (as_type<half>(ushort(((pk0 >> sh) & 3u) | 0x6400u)) - 1026.0h) * sc0.x;
          mb0.thread_elements()[1] = (as_type<half>(ushort(((pk0 >> (16 + sh)) & 3u) | 0x6400u)) - 1026.0h) * sc0.y;
          mb1.thread_elements()[0] = (as_type<half>(ushort(((pk1 >> sh) & 3u) | 0x6400u)) - 1026.0h) * sc1.x;
          mb1.thread_elements()[1] = (as_type<half>(ushort(((pk1 >> (16 + sh)) & 3u) | 0x6400u)) - 1026.0h) * sc1.y;
          mb2.thread_elements()[0] = (as_type<half>(ushort(((pk2 >> sh) & 3u) | 0x6400u)) - 1026.0h) * sc2.x;
          mb2.thread_elements()[1] = (as_type<half>(ushort(((pk2 >> (16 + sh)) & 3u) | 0x6400u)) - 1026.0h) * sc2.y;
          mb3.thread_elements()[0] = (as_type<half>(ushort(((pk3 >> sh) & 3u) | 0x6400u)) - 1026.0h) * sc3.x;
          mb3.thread_elements()[1] = (as_type<half>(ushort(((pk3 >> (16 + sh)) & 3u) | 0x6400u)) - 1026.0h) * sc3.y;
          simdgroup_multiply_accumulate(mc00, ma0, mb0, mc00);
          simdgroup_multiply_accumulate(mc01, ma0, mb1, mc01);
          simdgroup_multiply_accumulate(mc02, ma0, mb2, mc02);
          simdgroup_multiply_accumulate(mc03, ma0, mb3, mc03);
          if (has_m1) {
            simdgroup_half8x8 ma1;
            simdgroup_load(ma1, &sx[m_base + 8][ks << 3], 68, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(mc10, ma1, mb0, mc10);
            simdgroup_multiply_accumulate(mc11, ma1, mb1, mc11);
            simdgroup_multiply_accumulate(mc12, ma1, mb2, mc12);
            simdgroup_multiply_accumulate(mc13, ma1, mb3, mc13);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  auto to_half = [](simdgroup_float8x8 f) {
    simdgroup_half8x8 h;
    h.thread_elements()[0] = half(f.thread_elements()[0]);
    h.thread_elements()[1] = half(f.thread_elements()[1]);
    return h;
  };
  if (tile_s > m_base) {
    simdgroup_store(to_half(mc00), &sx[m_base][sg_n * 32 + 0], 68, ulong2(0, 0), false);
    simdgroup_store(to_half(mc01), &sx[m_base][sg_n * 32 + 8], 68, ulong2(0, 0), false);
    simdgroup_store(to_half(mc02), &sx[m_base][sg_n * 32 + 16], 68, ulong2(0, 0), false);
    simdgroup_store(to_half(mc03), &sx[m_base][sg_n * 32 + 24], 68, ulong2(0, 0), false);
    if (tile_s > m_base + 8) {
      simdgroup_store(to_half(mc10), &sx[m_base + 8][sg_n * 32 + 0], 68, ulong2(0, 0), false);
      simdgroup_store(to_half(mc11), &sx[m_base + 8][sg_n * 32 + 8], 68, ulong2(0, 0), false);
      simdgroup_store(to_half(mc12), &sx[m_base + 8][sg_n * 32 + 16], 68, ulong2(0, 0), false);
      simdgroup_store(to_half(mc13), &sx[m_base + 8][sg_n * 32 + 24], 68, ulong2(0, 0), false);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int out_elems = tile_s * 64;
  for (int idx = int(tid); idx < out_elems; idx += 128) {
    const int ts = idx >> 6, r = idx & 63;
    const int out_row = n0 + r;
    if (out_row < p.N) {
      const half bval = p.has_bias ? bias[out_row] : 0.0h;
      out[ulong(s0 + ts) * ulong(p.N) + ulong(out_row)] = sx[ts][r] + bval;
    }
  }
}

kernel void q2g16_gemm_sg_reg_64x64_h(
    device const half* x [[buffer(0)]],
    device const uint* w_sg [[buffer(1)]],
    device const half2* w_sc2 [[buffer(2)]],
    device const half* bias [[buffer(3)]],
    constant StepParams& p [[buffer(4)]],
    device half* out [[buffer(5)]],
    device const GpuDecodeState* st [[buffer(6)]],
    device const GpuBatchState* bst [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (should_skip(p, st, bst)) return;
  const int n0 = int(tg_id.x) * 64;
  const int s0 = int(tg_id.y) * 64;
  const int tile_s = min(64, p.S - s0);
  if (tile_s <= 0 || n0 >= p.N) return;

  threadgroup half sx[64][68];
  const int nb = p.K >> 6;
  const int sg_m = int(simd_id) >> 1;
  const int sg_n = int(simd_id) & 1;
  const int m_base = sg_m * 32;
  const int rg8_base = (n0 >> 3) + sg_n * 4;
  const int sc_idx = (int(lane) & 1) + ((int(lane) & 8) >> 2);

  simdgroup_float8x8 mc[4][4];
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j)
      mc[i][j] = simdgroup_float8x8(0.0f);

  for (int blk = 0; blk < nb; ++blk) {
    const int k0 = blk << 6;
    for (int i = int(tid); i < 1024; i += 128) {
      const int ts = i >> 4, kk = (i & 15) << 2;
      half4 hv = (ts < tile_s) ? *reinterpret_cast<device const half4*>(x + ulong(s0 + ts) * ulong(p.K) + ulong(k0 + kk)) : half4(0.0h);
      *reinterpret_cast<threadgroup half4*>(&sx[ts][kk]) = hv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tile_s > m_base) {
      const ulong b0 = ulong(rg8_base + 0) * ulong(nb) + ulong(blk);
      const ulong b1 = ulong(rg8_base + 1) * ulong(nb) + ulong(blk);
      const ulong b2 = ulong(rg8_base + 2) * ulong(nb) + ulong(blk);
      const ulong b3 = ulong(rg8_base + 3) * ulong(nb) + ulong(blk);
      const uint pk0 = w_sg[b0 * 32ul + ulong(lane)];
      const uint pk1 = w_sg[b1 * 32ul + ulong(lane)];
      const uint pk2 = w_sg[b2 * 32ul + ulong(lane)];
      const uint pk3 = w_sg[b3 * 32ul + ulong(lane)];
      device const half2* gp0 = w_sc2 + b0 * 16ul + ulong(sc_idx) * 4ul;
      device const half2* gp1 = w_sc2 + b1 * 16ul + ulong(sc_idx) * 4ul;
      device const half2* gp2 = w_sc2 + b2 * 16ul + ulong(sc_idx) * 4ul;
      device const half2* gp3 = w_sc2 + b3 * 16ul + ulong(sc_idx) * 4ul;

      for (int g = 0; g < 4; ++g) {
        const half2 sc0 = gp0[g], sc1 = gp1[g], sc2 = gp2[g], sc3 = gp3[g];
        for (int sub = 0; sub < 2; ++sub) {
          const int ks = g * 2 + sub;
          const int sh = ks * 2;
          simdgroup_half8x8 ma0, ma1, ma2, ma3, mb0, mb1, mb2, mb3;
          mb0.thread_elements()[0] = (as_type<half>(ushort(((pk0 >> sh) & 3u) | 0x6400u)) - 1026.0h) * sc0.x;
          mb0.thread_elements()[1] = (as_type<half>(ushort(((pk0 >> (16 + sh)) & 3u) | 0x6400u)) - 1026.0h) * sc0.y;
          mb1.thread_elements()[0] = (as_type<half>(ushort(((pk1 >> sh) & 3u) | 0x6400u)) - 1026.0h) * sc1.x;
          mb1.thread_elements()[1] = (as_type<half>(ushort(((pk1 >> (16 + sh)) & 3u) | 0x6400u)) - 1026.0h) * sc1.y;
          mb2.thread_elements()[0] = (as_type<half>(ushort(((pk2 >> sh) & 3u) | 0x6400u)) - 1026.0h) * sc2.x;
          mb2.thread_elements()[1] = (as_type<half>(ushort(((pk2 >> (16 + sh)) & 3u) | 0x6400u)) - 1026.0h) * sc2.y;
          mb3.thread_elements()[0] = (as_type<half>(ushort(((pk3 >> sh) & 3u) | 0x6400u)) - 1026.0h) * sc3.x;
          mb3.thread_elements()[1] = (as_type<half>(ushort(((pk3 >> (16 + sh)) & 3u) | 0x6400u)) - 1026.0h) * sc3.y;

          simdgroup_load(ma0, &sx[m_base + 0][ks << 3], 68, ulong2(0, 0), false);
          simdgroup_multiply_accumulate(mc[0][0], ma0, mb0, mc[0][0]);
          simdgroup_multiply_accumulate(mc[0][1], ma0, mb1, mc[0][1]);
          simdgroup_multiply_accumulate(mc[0][2], ma0, mb2, mc[0][2]);
          simdgroup_multiply_accumulate(mc[0][3], ma0, mb3, mc[0][3]);
          if (tile_s > m_base + 8) {
            simdgroup_load(ma1, &sx[m_base + 8][ks << 3], 68, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(mc[1][0], ma1, mb0, mc[1][0]);
            simdgroup_multiply_accumulate(mc[1][1], ma1, mb1, mc[1][1]);
            simdgroup_multiply_accumulate(mc[1][2], ma1, mb2, mc[1][2]);
            simdgroup_multiply_accumulate(mc[1][3], ma1, mb3, mc[1][3]);
          }
          if (tile_s > m_base + 16) {
            simdgroup_load(ma2, &sx[m_base + 16][ks << 3], 68, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(mc[2][0], ma2, mb0, mc[2][0]);
            simdgroup_multiply_accumulate(mc[2][1], ma2, mb1, mc[2][1]);
            simdgroup_multiply_accumulate(mc[2][2], ma2, mb2, mc[2][2]);
            simdgroup_multiply_accumulate(mc[2][3], ma2, mb3, mc[2][3]);
          }
          if (tile_s > m_base + 24) {
            simdgroup_load(ma3, &sx[m_base + 24][ks << 3], 68, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(mc[3][0], ma3, mb0, mc[3][0]);
            simdgroup_multiply_accumulate(mc[3][1], ma3, mb1, mc[3][1]);
            simdgroup_multiply_accumulate(mc[3][2], ma3, mb2, mc[3][2]);
            simdgroup_multiply_accumulate(mc[3][3], ma3, mb3, mc[3][3]);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  auto to_half = [](simdgroup_float8x8 f) {
    simdgroup_half8x8 h;
    h.thread_elements()[0] = half(f.thread_elements()[0]);
    h.thread_elements()[1] = half(f.thread_elements()[1]);
    return h;
  };
  for (int mi = 0; mi < 4; ++mi) {
    if (tile_s > m_base + mi * 8) {
      for (int nj = 0; nj < 4; ++nj) {
        simdgroup_store(to_half(mc[mi][nj]), &sx[m_base + mi * 8][sg_n * 32 + nj * 8], 68, ulong2(0, 0), false);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int out_elems = tile_s * 64;
  for (int idx = int(tid); idx < out_elems; idx += 128) {
    const int ts = idx >> 6, r = idx & 63;
    const int out_row = n0 + r;
    if (out_row < p.N) {
      const half bval = p.has_bias ? bias[out_row] : 0.0h;
      out[ulong(s0 + ts) * ulong(p.N) + ulong(out_row)] = sx[ts][r] + bval;
    }
  }
}

// --- Fused QKNorm + RoPE + F16/INT8 KV Write + Half4/Char4 GQA KV-Shared Split-K Attention ---
kernel void hunyuan_rope_qk_norm_write_kv_h(
    device const half* qkv [[buffer(0)]],
    device const int* pos_ids [[buffer(1)]],
    device const half* cos_cache [[buffer(2)]],
    device const half* sin_cache [[buffer(3)]],
    device const half* q_w [[buffer(4)]],
    device const half* k_w [[buffer(5)]],
    device const int* slot_ids [[buffer(6)]],
    device const int* kv_wpos [[buffer(7)]],
    device const int* slot_pref_lens [[buffer(8)]],
    constant StepParams& p [[buffer(9)]],
    device half* q_out [[buffer(10)]],
    device uchar* k_cache [[buffer(11)]],
    device uchar* v_cache [[buffer(12)]],
    device const GpuDecodeState* st [[buffer(13)]],
    device const GpuBatchState* bst [[buffer(14)]],
    device half* k_scales [[buffer(15)]],
    device half* v_scales [[buffer(16)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (should_skip(p, st, bst)) return;
  const int head = int(tg_id.x);
  const int s = int(tg_id.y);
  if (s >= p.S) return;
  if (p.batch_multi_step != 0 && bst->slot_stopped[s] != 0) return;

  const int q_dim = p.num_q_heads * p.head_dim;
  const int kv_dim = p.num_kv_heads * p.head_dim;
  const int qkv_stride = q_dim + 2 * kv_dim;
  const int half_dim = p.head_dim >> 1;
  device const half* qkv_s = qkv + ulong(s) * ulong(qkv_stride);

  const int slot = p.has_slot_arrays ? slot_ids[s] : 0;
  const int pref_len = (p.shared_pref_len >= 0) ? p.shared_pref_len : slot_pref_lens[slot];
  const int abs_wpos = (p.multi_step != 0) ? st->past_len
                     : (p.batch_multi_step != 0 ? bst->slot_past_len[s]
                                                : (p.has_slot_arrays ? kv_wpos[s] : (p.past_len + s)));
  const int local_wpos = abs_wpos - pref_len;

  if (head >= p.num_q_heads + p.num_kv_heads) {
    const int vh = head - (p.num_q_heads + p.num_kv_heads);
    if (vh < p.num_kv_heads) {
      device const half* vin = qkv_s + q_dim + kv_dim + vh * p.head_dim;
      const ulong tok_idx = (ulong(slot) * ulong(p.num_kv_heads) + ulong(vh)) * ulong(p.max_seq) + ulong(local_wpos);
      const ulong dst_off = tok_idx * ulong(p.head_dim);
      if (p.use_kv_int8 == 0) {
        if (int(tid) < half_dim) {
          device half* v_h = reinterpret_cast<device half*>(v_cache);
          v_h[dst_off + ulong(tid)] = vin[tid];
          v_h[dst_off + ulong(tid + half_dim)] = vin[tid + half_dim];
        }
      } else {
        float v0 = 0.0f, v1 = 0.0f;
        if (int(tid) < half_dim) {
          v0 = float(vin[tid]);
          v1 = float(vin[tid + half_dim]);
        }
        float am = simd_max(fmax(fabs(v0), fabs(v1)));
        threadgroup float vmax[4];
        if (tid < 4) vmax[tid] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0 && simd_id < 4) vmax[simd_id] = am;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
          float gm = fmax(fmax(vmax[0], vmax[1]), fmax(vmax[2], vmax[3]));
          vmax[0] = fmax(gm / 127.0f, 1e-8f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float sc = vmax[0];
        const float inv_sc = 1.0f / sc;
        if (int(tid) < half_dim) {
          device char* v_i8 = reinterpret_cast<device char*>(v_cache);
          v_i8[dst_off + ulong(tid)] = char(clamp(int(rint(v0 * inv_sc)), -127, 127));
          v_i8[dst_off + ulong(tid + half_dim)] = char(clamp(int(rint(v1 * inv_sc)), -127, 127));
          if (tid == 0) v_scales[tok_idx] = half(sc);
        }
      }
    }
    return;
  }

  const int pos = pos_ids[s];
  device const half* cos_r = cos_cache + ulong(pos) * ulong(half_dim);
  device const half* sin_r = sin_cache + ulong(pos) * ulong(half_dim);

  const bool is_q = (head < p.num_q_heads);
  const int kvh = head - p.num_q_heads;
  device const half* x = is_q ? (qkv_s + head * p.head_dim) : (qkv_s + q_dim + kvh * p.head_dim);
  device const half* w = is_q ? q_w : k_w;

  threadgroup float warp_sq[4];
  if (tid < 4) warp_sq[tid] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float out0 = 0.0f, out1 = 0.0f;
  if (p.qk_norm_before_rope != 0) {
    float x0 = 0.0f, x1 = 0.0f, sq = 0.0f;
    if (int(tid) < half_dim) {
      x0 = float(x[tid]);
      x1 = float(x[tid + half_dim]);
      sq = x0 * x0 + x1 * x1;
    }
    sq = simd_sum(sq);
    if (lane == 0 && simd_id < 4) warp_sq[simd_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      warp_sq[0] = rsqrt((warp_sq[0] + warp_sq[1] + warp_sq[2] + warp_sq[3]) / float(p.head_dim) + p.qk_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = warp_sq[0];
    if (int(tid) < half_dim) {
      const float n0 = x0 * inv * float(w[tid]);
      const float n1 = x1 * inv * float(w[tid + half_dim]);
      const float c = float(cos_r[tid]);
      const float sn = float(sin_r[tid]);
      out0 = n0 * c - n1 * sn;
      out1 = n1 * c + n0 * sn;
    }
  } else {
    float r0 = 0.0f, r1 = 0.0f, sq = 0.0f;
    if (int(tid) < half_dim) {
      const float x0 = float(x[tid]);
      const float x1 = float(x[tid + half_dim]);
      const float c = float(cos_r[tid]);
      const float sn = float(sin_r[tid]);
      r0 = x0 * c - x1 * sn;
      r1 = x1 * c + x0 * sn;
      sq = r0 * r0 + r1 * r1;
    }
    sq = simd_sum(sq);
    if (lane == 0 && simd_id < 4) warp_sq[simd_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      warp_sq[0] = rsqrt((warp_sq[0] + warp_sq[1] + warp_sq[2] + warp_sq[3]) / float(p.head_dim) + p.qk_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = warp_sq[0];
    if (int(tid) < half_dim) {
      out0 = r0 * inv * float(w[tid]);
      out1 = r1 * inv * float(w[tid + half_dim]);
    }
  }

  if (is_q) {
    if (int(tid) < half_dim) {
      device half* qdst = q_out + ulong(s) * ulong(q_dim) + ulong(head * p.head_dim);
      qdst[tid] = half(out0);
      qdst[tid + half_dim] = half(out1);
    }
  } else {
    const ulong tok_idx = (ulong(slot) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(p.max_seq) + ulong(local_wpos);
    const ulong dst_off = tok_idx * ulong(p.head_dim);
    if (p.use_kv_int8 == 0) {
      if (int(tid) < half_dim) {
        device half* k_h = reinterpret_cast<device half*>(k_cache);
        k_h[dst_off + ulong(tid)] = half(out0);
        k_h[dst_off + ulong(tid + half_dim)] = half(out1);
      }
    } else {
      float am = simd_max(fmax(fabs(out0), fabs(out1)));
      if (tid < 4) warp_sq[tid] = 0.0f;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (lane == 0 && simd_id < 4) warp_sq[simd_id] = am;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0) {
        float gm = fmax(fmax(warp_sq[0], warp_sq[1]), fmax(warp_sq[2], warp_sq[3]));
        warp_sq[0] = fmax(gm / 127.0f, 1e-8f);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float sc = warp_sq[0];
      const float inv_sc = 1.0f / sc;
      if (int(tid) < half_dim) {
        device char* k_i8 = reinterpret_cast<device char*>(k_cache);
        k_i8[dst_off + ulong(tid)] = char(clamp(int(rint(out0 * inv_sc)), -127, 127));
        k_i8[dst_off + ulong(tid + half_dim)] = char(clamp(int(rint(out1 * inv_sc)), -127, 127));
        if (tid == 0) k_scales[tok_idx] = half(sc);
      }
    }
  }
}

kernel void gqa_attention_f16_split_h(
    device const half* q_in [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const uchar* pref_k [[buffer(3)]],
    device const uchar* pref_v [[buffer(4)]],
    device const int* slot_pref_offs [[buffer(5)]],
    device const int* slot_pref_lens [[buffer(6)]],
    device const int* slot_ids [[buffer(7)]],
    device const int* kv_wpos [[buffer(8)]],
    constant StepParams& p [[buffer(9)]],
    device half* attn_out [[buffer(10)]],
    device float* split_m [[buffer(11)]],
    device float* split_l [[buffer(12)]],
    device float* split_o [[buffer(13)]],
    device const GpuDecodeState* st [[buffer(14)]],
    device const GpuBatchState* bst [[buffer(15)]],
    device const half* k_scales [[buffer(16)]],
    device const half* v_scales [[buffer(17)]],
    device const half* pref_ks [[buffer(18)]],
    device const half* pref_vs [[buffer(19)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (should_skip(p, st, bst)) return;
  const int kvh = int(tg_id.x);
  const int s = int(tg_id.y);
  const int sp = int(tg_id.z);
  const int d = int(tid);
  if (s >= p.S || kvh >= p.num_kv_heads || sp >= p.num_splits) return;
  if (p.batch_multi_step != 0 && bst->slot_stopped[s] != 0) return;

  const int group_size = p.num_q_heads / p.num_kv_heads;
  const int qh_base = kvh * group_size;
  const int q_dim = p.num_q_heads * p.head_dim;
  const float scale = rsqrt(float(p.head_dim));
  const int slot = p.has_slot_arrays ? slot_ids[s] : 0;
  const int valid_len = ((p.multi_step != 0) ? st->past_len
                       : (p.batch_multi_step != 0 ? bst->slot_past_len[s]
                                                  : (p.has_slot_arrays ? kv_wpos[s] : (p.past_len + s)))) + 1;

  const int pref_len = (p.shared_pref_len >= 0) ? p.shared_pref_len : slot_pref_lens[slot];
  const int pref_off_tok = (p.shared_pref_len >= 0) ? 0 : slot_pref_offs[slot];
  const ulong pref_tok_base = ulong(pref_off_tok) * ulong(p.num_layers) * ulong(p.num_kv_heads) +
                              (ulong(p.layer_idx) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(pref_len);
  const ulong kv_tok_base = (ulong(slot) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(p.max_seq);

  const int chunk = (valid_len + p.num_splits - 1) / p.num_splits;
  const int t_start = sp * chunk;
  const int t_end = min(valid_len, t_start + chunk);

  if (p.head_dim == 128 && group_size <= 8) {
    float4 q4[8], o4[8];
    float mx[8], l[8];
    for (int g = 0; g < group_size; ++g) {
      device const half4* qb4 = reinterpret_cast<device const half4*>(q_in + ulong(s) * ulong(q_dim) + ulong((qh_base + g) * 128));
      q4[g] = float4(qb4[lane]);
      mx[g] = -1e30f; l[g] = 0.0f;
      o4[g] = float4(0.0f);
    }

    if (p.use_kv_int8 == 0) {
      device const half* pk_base = (pref_len > 0) ? (reinterpret_cast<device const half*>(pref_k) + pref_tok_base * 128ul) : nullptr;
      device const half* pv_base = (pref_len > 0) ? (reinterpret_cast<device const half*>(pref_v) + pref_tok_base * 128ul) : nullptr;
      device const half* kh_base = reinterpret_cast<device const half*>(k_cache) + kv_tok_base * 128ul;
      device const half* vh_base = reinterpret_cast<device const half*>(v_cache) + kv_tok_base * 128ul;
      for (int t = t_start + int(simd_id); t < t_end; t += 4) {
        device const half* kt = (t < pref_len) ? (pk_base + ulong(t) * 128ul) : (kh_base + ulong(t - pref_len) * 128ul);
        device const half* vt = (t < pref_len) ? (pv_base + ulong(t) * 128ul) : (vh_base + ulong(t - pref_len) * 128ul);
        const float4 k4 = float4(reinterpret_cast<device const half4*>(kt)[lane]);
        const float4 v4 = float4(reinterpret_cast<device const half4*>(vt)[lane]);
        for (int g = 0; g < group_size; ++g) {
          const float dval = simd_sum(dot(q4[g], k4));
          const float score = dval * scale;
          const float m_new = fmax(mx[g], score);
          const float alpha = exp(mx[g] - m_new);
          const float beta = exp(score - m_new);
          l[g] = l[g] * alpha + beta;
          mx[g] = m_new;
          o4[g] = o4[g] * alpha + beta * v4;
        }
      }
    } else {
      device const char* pk_i8 = (pref_len > 0) ? (reinterpret_cast<device const char*>(pref_k) + pref_tok_base * 128ul) : nullptr;
      device const char* pv_i8 = (pref_len > 0) ? (reinterpret_cast<device const char*>(pref_v) + pref_tok_base * 128ul) : nullptr;
      device const half* pks = (pref_len > 0) ? (pref_ks + pref_tok_base) : nullptr;
      device const half* pvs = (pref_len > 0) ? (pref_vs + pref_tok_base) : nullptr;
      device const char* kh_i8 = reinterpret_cast<device const char*>(k_cache) + kv_tok_base * 128ul;
      device const char* vh_i8 = reinterpret_cast<device const char*>(v_cache) + kv_tok_base * 128ul;
      device const half* ksh = k_scales + kv_tok_base;
      device const half* vsh = v_scales + kv_tok_base;
      for (int t = t_start + int(simd_id); t < t_end; t += 4) {
        const bool in_pref = (t < pref_len);
        const ulong off128 = in_pref ? (ulong(t) * 128ul) : (ulong(t - pref_len) * 128ul);
        const float ksc = in_pref ? float(pks[t]) : float(ksh[t - pref_len]);
        const float vsc = in_pref ? float(pvs[t]) : float(vsh[t - pref_len]);
        device const char* kt = (in_pref ? pk_i8 : kh_i8) + off128;
        device const char* vt = (in_pref ? pv_i8 : vh_i8) + off128;
        const float4 k4 = float4(reinterpret_cast<device const char4*>(kt)[lane]) * ksc;
        const float4 v4 = float4(reinterpret_cast<device const char4*>(vt)[lane]) * vsc;
        for (int g = 0; g < group_size; ++g) {
          const float dval = simd_sum(dot(q4[g], k4));
          const float score = dval * scale;
          const float m_new = fmax(mx[g], score);
          const float alpha = exp(mx[g] - m_new);
          const float beta = exp(score - m_new);
          l[g] = l[g] * alpha + beta;
          mx[g] = m_new;
          o4[g] = o4[g] * alpha + beta * v4;
        }
      }
    }

    threadgroup float sm[4], sl[4];
    threadgroup float4 so4[4][32];
    for (int g = 0; g < group_size; ++g) {
      if (lane == 0 && simd_id < 4) { sm[simd_id] = mx[g]; sl[simd_id] = l[g]; }
      if (simd_id < 4) so4[simd_id][lane] = o4[g];
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (simd_id == 0) {
        const float gm = fmax(fmax(sm[0], sm[1]), fmax(sm[2], sm[3]));
        const float ws0 = (sl[0] > 0.0f) ? exp(sm[0] - gm) : 0.0f;
        const float ws1 = (sl[1] > 0.0f) ? exp(sm[1] - gm) : 0.0f;
        const float ws2 = (sl[2] > 0.0f) ? exp(sm[2] - gm) : 0.0f;
        const float ws3 = (sl[3] > 0.0f) ? exp(sm[3] - gm) : 0.0f;
        const float gl = sl[0] * ws0 + sl[1] * ws1 + sl[2] * ws2 + sl[3] * ws3;
        const float4 acc4 = so4[0][lane] * ws0 + so4[1][lane] * ws1 + so4[2][lane] * ws2 + so4[3][lane] * ws3;
        const int qh = qh_base + g;
        if (p.num_splits == 1) {
          const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
          device half4* dst4 = reinterpret_cast<device half4*>(attn_out + ulong(s) * ulong(q_dim) + ulong(qh * 128));
          dst4[lane] = half4(acc4 * inv_l);
        } else {
          const ulong sp_idx = (ulong(s) * ulong(p.num_q_heads) + ulong(qh)) * ulong(p.num_splits) + ulong(sp);
          if (lane == 0) { split_m[sp_idx] = gm; split_l[sp_idx] = gl; }
          reinterpret_cast<device float4*>(split_o + sp_idx * 128ul)[lane] = acc4;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return;
  }

  if (d >= p.head_dim) return;
  device const half* pk_base = (pref_len > 0) ? (reinterpret_cast<device const half*>(pref_k) + pref_tok_base * ulong(p.head_dim)) : nullptr;
  device const half* pv_base = (pref_len > 0) ? (reinterpret_cast<device const half*>(pref_v) + pref_tok_base * ulong(p.head_dim)) : nullptr;
  device const half* kh_base = reinterpret_cast<device const half*>(k_cache) + kv_tok_base * ulong(p.head_dim);
  device const half* vh_base = reinterpret_cast<device const half*>(v_cache) + kv_tok_base * ulong(p.head_dim);
  device const char* pk_i8 = (pref_len > 0) ? (reinterpret_cast<device const char*>(pref_k) + pref_tok_base * ulong(p.head_dim)) : nullptr;
  device const char* pv_i8 = (pref_len > 0) ? (reinterpret_cast<device const char*>(pref_v) + pref_tok_base * ulong(p.head_dim)) : nullptr;
  device const char* kh_i8 = reinterpret_cast<device const char*>(k_cache) + kv_tok_base * ulong(p.head_dim);
  device const char* vh_i8 = reinterpret_cast<device const char*>(v_cache) + kv_tok_base * ulong(p.head_dim);
  threadgroup float warp_dots[8], shared_alpha, shared_beta;
  for (int g = 0; g < group_size; ++g) {
    const int qh = qh_base + g;
    const float q_val = float(q_in[ulong(s) * ulong(q_dim) + ulong(qh * p.head_dim + d)]);
    float mx = -1e30f, l = 0.0f, o_acc = 0.0f;
    for (int t = t_start; t < t_end; ++t) {
      if (d < 8) warp_dots[d] = 0.0f;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float kval = (p.use_kv_int8 == 0)
          ? float((t < pref_len) ? pk_base[ulong(t) * ulong(p.head_dim) + ulong(d)] : kh_base[ulong(t - pref_len) * ulong(p.head_dim) + ulong(d)])
          : (float((t < pref_len) ? pk_i8[ulong(t) * ulong(p.head_dim) + ulong(d)] : kh_i8[ulong(t - pref_len) * ulong(p.head_dim) + ulong(d)]) *
             float((t < pref_len) ? pref_ks[pref_tok_base + ulong(t)] : k_scales[kv_tok_base + ulong(t - pref_len)]));
      float dot_v = simd_sum(q_val * kval);
      if (lane == 0 && simd_id < 8) warp_dots[simd_id] = dot_v;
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
      const float vval = (p.use_kv_int8 == 0)
          ? float((t < pref_len) ? pv_base[ulong(t) * ulong(p.head_dim) + ulong(d)] : vh_base[ulong(t - pref_len) * ulong(p.head_dim) + ulong(d)])
          : (float((t < pref_len) ? pv_i8[ulong(t) * ulong(p.head_dim) + ulong(d)] : vh_i8[ulong(t - pref_len) * ulong(p.head_dim) + ulong(d)]) *
             float((t < pref_len) ? pref_vs[pref_tok_base + ulong(t)] : v_scales[kv_tok_base + ulong(t - pref_len)]));
      o_acc = o_acc * shared_alpha + shared_beta * vval;
    }
    if (p.num_splits == 1) {
      if (d == 0) shared_alpha = (l > 0.0f) ? (1.0f / l) : 0.0f;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      attn_out[ulong(s) * ulong(q_dim) + ulong(qh * p.head_dim + d)] = half(o_acc * shared_alpha);
    } else {
      const ulong sp_idx = (ulong(s) * ulong(p.num_q_heads) + ulong(qh)) * ulong(p.num_splits) + ulong(sp);
      if (d == 0) { split_m[sp_idx] = mx; split_l[sp_idx] = l; }
      split_o[sp_idx * ulong(p.head_dim) + ulong(d)] = o_acc;
    }
  }
}

kernel void gqa_split_reduce_h(
    device const float* split_m [[buffer(0)]],
    device const float* split_l [[buffer(1)]],
    device const float* split_o [[buffer(2)]],
    constant StepParams& p [[buffer(3)]],
    device half* attn_out [[buffer(4)]],
    device const GpuDecodeState* st [[buffer(5)]],
    device const GpuBatchState* bst [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (should_skip(p, st, bst)) return;
  const int qh = int(tg_id.x);
  const int s = int(tg_id.y);
  const int d = int(tid);
  if (s >= p.S || qh >= p.num_q_heads || d >= p.head_dim) return;
  if (p.batch_multi_step != 0 && bst->slot_stopped[s] != 0) return;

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
  attn_out[(ulong(s) * ulong(p.num_q_heads) + ulong(qh)) * ulong(p.head_dim) + ulong(d)] = half(acc * inv);
}

kernel void swiglu_kernel_h4(
    device const half* gate_up [[buffer(0)]],
    constant StepParams& p [[buffer(1)]],
    device half* out [[buffer(2)]],
    device const GpuDecodeState* st [[buffer(3)]],
    device const GpuBatchState* bst [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  if (should_skip(p, st, bst)) return;
  const int idx4 = int(gid);
  const int inter = p.N;
  const int inter4 = inter >> 2;
  const int total4 = p.S * inter4;
  if (idx4 >= total4) return;
  const int s = idx4 / inter4;
  const int c4 = idx4 % inter4;
  const float4 g = float4(reinterpret_cast<device const half4*>(gate_up + ulong(s) * ulong(2 * inter))[c4]);
  const float4 u = float4(reinterpret_cast<device const half4*>(gate_up + ulong(s) * ulong(2 * inter) + ulong(inter))[c4]);
  reinterpret_cast<device half4*>(out)[idx4] = half4((g / (1.0f + exp(-g))) * u);
}

// --- MoE Kernels (FP16 Activations End-to-End) ---
kernel void moe_router_topk_h(
    device const half* hidden [[buffer(0)]],
    device const half* router_w [[buffer(1)]],
    device const half* router_bias [[buffer(2)]],
    constant StepParams& p [[buffer(3)]],
    device int* out_exp [[buffer(4)]],
    device float* out_w [[buffer(5)]],
    device const GpuDecodeState* st [[buffer(6)]],
    device const GpuBatchState* bst [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (should_skip(p, st, bst)) return;
  const int m = int(tg_id);
  if (m >= p.S) return;
  device const half* xm = hidden + ulong(m) * ulong(p.H);

  threadgroup half sx[2048];
  const int h_copy = min(p.H, 2048);
  for (int d = int(tid); d < (h_copy >> 2); d += 256) {
    reinterpret_cast<threadgroup half4*>(sx)[d] = reinterpret_cast<device const half4*>(xm)[d];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup float scores[512];
  threadgroup float probs[512];
  const int E = min(p.num_experts, 512);
  for (int e = int(simd_id); e < E; e += 8) {
    device const half* rw = router_w + ulong(e) * ulong(p.H);
    float acc = 0.0f;
    for (int d = int(lane); d < p.H; d += 32) {
      acc += float(d < 2048 ? sx[d] : xm[d]) * float(rw[d]);
    }
    acc = simd_sum(acc);
    if (lane == 0) {
      const float prob = 1.0f / (1.0f + exp(-acc));
      probs[e] = prob;
      scores[e] = prob + (p.has_bias ? float(router_bias[e]) : 0.0f);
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
      if (lane == 0 && win_e < E) {
        scores[win_e] = -1e30f;
        top_idx[k] = win_e;
        top_p[k] = probs[win_e];
        p_sum += probs[win_e];
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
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
    device const GpuBatchState* bst [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (should_skip(p, st, bst)) return;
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

  if (num_assign <= 1024) {
    if (tid == 0) {
      for (int a = 0; a < num_assign; ++a) {
        const int e = top_exp[a];
        if (e >= 0 && e < E) {
          const int pos = atomic_load_explicit(&s_wr[e], memory_order_relaxed);
          atomic_store_explicit(&s_wr[e], pos + 1, memory_order_relaxed);
          sorted_tok[pos] = a / p.moe_top_k;
          sorted_w[pos] = top_w[a];
          tok_sorted_pos[a] = pos;
        } else {
          tok_sorted_pos[a] = -1;
        }
      }
    }
  } else {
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
    int is_q2_g16,
    threadgroup half* dst_row) {
  const half sc = half(read_moe_scale(s_ptr, row * ulong(nb) + ulong(blk), fp16_scales));
  const int col_base = rh << 5;
  if (bits == 4) {
    device const uint4* qp = reinterpret_cast<device const uint4*>(q_ptr + row * ulong(nb << 5) + ulong(blk << 5) + ulong(rh << 4));
    const uint4 u = qp[0];
    *reinterpret_cast<threadgroup half4*>(dst_row + col_base + 0) = unpack_lo4_magic(u.x) * sc;
    *reinterpret_cast<threadgroup half4*>(dst_row + col_base + 4) = unpack_hi4_magic(u.x) * sc;
    *reinterpret_cast<threadgroup half4*>(dst_row + col_base + 8) = unpack_lo4_magic(u.y) * sc;
    *reinterpret_cast<threadgroup half4*>(dst_row + col_base + 12) = unpack_hi4_magic(u.y) * sc;
    *reinterpret_cast<threadgroup half4*>(dst_row + col_base + 16) = unpack_lo4_magic(u.z) * sc;
    *reinterpret_cast<threadgroup half4*>(dst_row + col_base + 20) = unpack_hi4_magic(u.z) * sc;
    *reinterpret_cast<threadgroup half4*>(dst_row + col_base + 24) = unpack_lo4_magic(u.w) * sc;
    *reinterpret_cast<threadgroup half4*>(dst_row + col_base + 28) = unpack_hi4_magic(u.w) * sc;
  } else {
    const ulong bpb = (is_q2_g16 != 0) ? 20ul : 16ul;
    device const uchar* bp = q_ptr + (row * ulong(nb) + ulong(blk)) * bpb;
    device const uint2* qp = reinterpret_cast<device const uint2*>(bp + ulong(rh << 3));
    const uint2 u = qp[0];
    half sc0 = sc, sc1 = sc;
    if (is_q2_g16 != 0) {
      device const char* sub = reinterpret_cast<device const char*>(bp + 16ul);
      sc0 = sc * half(sub[rh * 2]);
      sc1 = sc * half(sub[rh * 2 + 1]);
    }
    *reinterpret_cast<threadgroup half4*>(dst_row + col_base + 0) = unpack_q2_magic4(u.x, 0) * sc0;
    *reinterpret_cast<threadgroup half4*>(dst_row + col_base + 4) = unpack_q2_magic4(u.x, 8) * sc0;
    *reinterpret_cast<threadgroup half4*>(dst_row + col_base + 8) = unpack_q2_magic4(u.x, 16) * sc0;
    *reinterpret_cast<threadgroup half4*>(dst_row + col_base + 12) = unpack_q2_magic4(u.x, 24) * sc0;
    *reinterpret_cast<threadgroup half4*>(dst_row + col_base + 16) = unpack_q2_magic4(u.y, 0) * sc1;
    *reinterpret_cast<threadgroup half4*>(dst_row + col_base + 20) = unpack_q2_magic4(u.y, 8) * sc1;
    *reinterpret_cast<threadgroup half4*>(dst_row + col_base + 24) = unpack_q2_magic4(u.y, 16) * sc1;
    *reinterpret_cast<threadgroup half4*>(dst_row + col_base + 28) = unpack_q2_magic4(u.y, 24) * sc1;
  }
}

kernel void moe_grouped_gate_up_swiglu_h(
    device const half* x [[buffer(0)]],
    device const uchar* layer_moe [[buffer(1)]],
    device const int* tile_exp [[buffer(2)]],
    device const int* tile_m0 [[buffer(3)]],
    device const int* tile_cnt [[buffer(4)]],
    device const int* num_tiles [[buffer(5)]],
    device const int* sorted_tok [[buffer(6)]],
    constant StepParams& p [[buffer(7)]],
    device half* moe_act_h [[buffer(8)]],
    device const GpuDecodeState* st [[buffer(9)]],
    device const GpuBatchState* bst [[buffer(10)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (should_skip(p, st, bst)) return;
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
    half small_sx[3][264];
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
        const int ts = i >> 4, kk = (i & 15) << 2;
        half4 hv = half4(0.0h);
        if (ts < cnt) {
          const int tok = sorted_tok[m0 + ts];
          hv = *reinterpret_cast<device const half4*>(x + ulong(tok) * ulong(H) + ulong(k0 + kk));
        }
        *reinterpret_cast<threadgroup half4*>(&tg.h.sx[ts][kk]) = hv;
      }
      if (valid_w) {
        dequant_moe_chunk64_half(wq_ptr, ws_ptr, w_row, nb_h, blk, rh, p.moe_bits, p.moe_fp16_scales, p.moe_is_q2_g16, &tg.h.sw[rn][0]);
      } else {
        const int col_base = rh << 5;
        for (int j = 0; j < 32; j += 4) *reinterpret_cast<threadgroup half4*>(&tg.h.sw[rn][col_base + j]) = half4(0.0h);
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
      const int ts = idx >> 5, c = idx & 31;
      const int out_r = r0 + c;
      if (out_r < moe_i) {
        const float g = tg.sc[ts][c];
        const float u = tg.sc[ts][32 + c];
        moe_act_h[ulong(m0 + ts) * ulong(moe_i) + ulong(out_r)] = half((g / (1.0f + exp(-g))) * u);
      }
    }
    return;
  }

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
      *reinterpret_cast<threadgroup half4*>(&tg.small_sx[ts][kf4 << 2]) =
          *reinterpret_cast<device const half4*>(x + ulong(tok) * ulong(H) + ulong((b0 << 6) + (kf4 << 2)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid && b_sub < chunk_b) {
      const int gb = b0 + b_sub;
      const half gs = half(read_moe_scale(g_sc, ulong(local_r) * ulong(nb_h) + ulong(gb), p.moe_fp16_scales));
      const half us = half(read_moe_scale(u_sc, u_row * ulong(nb_h) + ulong(gb), p.moe_fp16_scales));
      const int k_base = b_sub << 6;
      if (p.moe_bits == 4) {
        const int rw = nb_h << 3;
        device const uint4* gq4 = reinterpret_cast<device const uint4*>(reinterpret_cast<device const uint*>(g_q) + ulong(local_r) * ulong(rw) + ulong(gb * 8));
        device const uint4* uq4 = reinterpret_cast<device const uint4*>(reinterpret_cast<device const uint*>(u_q) + u_row * ulong(rw) + ulong(gb * 8));
        for (int u2 = 0; u2 < 2; ++u2) {
          const uint4 pg = gq4[u2], pu = uq4[u2];
          const half4 wg[8] = {
            unpack_lo4_magic(pg.x) * gs, unpack_hi4_magic(pg.x) * gs,
            unpack_lo4_magic(pg.y) * gs, unpack_hi4_magic(pg.y) * gs,
            unpack_lo4_magic(pg.z) * gs, unpack_hi4_magic(pg.z) * gs,
            unpack_lo4_magic(pg.w) * gs, unpack_hi4_magic(pg.w) * gs
          };
          const half4 wu[8] = {
            unpack_lo4_magic(pu.x) * us, unpack_hi4_magic(pu.x) * us,
            unpack_lo4_magic(pu.y) * us, unpack_hi4_magic(pu.y) * us,
            unpack_lo4_magic(pu.z) * us, unpack_hi4_magic(pu.z) * us,
            unpack_lo4_magic(pu.w) * us, unpack_hi4_magic(pu.w) * us
          };
          const int kk = k_base + (u2 << 5);
          for (int ts = 0; ts < cnt; ++ts) {
            threadgroup const half4* xs = reinterpret_cast<threadgroup const half4*>(&tg.small_sx[ts][kk]);
            half sg = 0.0h, su = 0.0h;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
              const half4 xv = xs[j];
              sg += dot(wg[j], xv);
              su += dot(wu[j], xv);
            }
            ag[ts] += float(sg);
            au[ts] += float(su);
          }
        }
      } else {
        const ulong bpb = (p.moe_is_q2_g16 != 0) ? 20ul : 16ul;
        device const uchar* bg = g_q + (ulong(local_r) * ulong(nb_h) + ulong(gb)) * bpb;
        device const uchar* bu = u_q + (u_row * ulong(nb_h) + ulong(gb)) * bpb;
        const uint4 pg = *reinterpret_cast<device const uint4*>(bg);
        const uint4 pu = *reinterpret_cast<device const uint4*>(bu);
        const half4 wg[16] = {
          unpack_q2_magic4(pg.x, 0), unpack_q2_magic4(pg.x, 8), unpack_q2_magic4(pg.x, 16), unpack_q2_magic4(pg.x, 24),
          unpack_q2_magic4(pg.y, 0), unpack_q2_magic4(pg.y, 8), unpack_q2_magic4(pg.y, 16), unpack_q2_magic4(pg.y, 24),
          unpack_q2_magic4(pg.z, 0), unpack_q2_magic4(pg.z, 8), unpack_q2_magic4(pg.z, 16), unpack_q2_magic4(pg.z, 24),
          unpack_q2_magic4(pg.w, 0), unpack_q2_magic4(pg.w, 8), unpack_q2_magic4(pg.w, 16), unpack_q2_magic4(pg.w, 24)
        };
        const half4 wu[16] = {
          unpack_q2_magic4(pu.x, 0), unpack_q2_magic4(pu.x, 8), unpack_q2_magic4(pu.x, 16), unpack_q2_magic4(pu.x, 24),
          unpack_q2_magic4(pu.y, 0), unpack_q2_magic4(pu.y, 8), unpack_q2_magic4(pu.y, 16), unpack_q2_magic4(pu.y, 24),
          unpack_q2_magic4(pu.z, 0), unpack_q2_magic4(pu.z, 8), unpack_q2_magic4(pu.z, 16), unpack_q2_magic4(pu.z, 24),
          unpack_q2_magic4(pu.w, 0), unpack_q2_magic4(pu.w, 8), unpack_q2_magic4(pu.w, 16), unpack_q2_magic4(pu.w, 24)
        };
        const float gs_f = float(gs), us_f = float(us);
        if (p.moe_is_q2_g16 != 0) {
          device const char* gsub = reinterpret_cast<device const char*>(bg + 16ul);
          device const char* usub = reinterpret_cast<device const char*>(bu + 16ul);
          const float gf[4] = {gs_f * float(gsub[0]), gs_f * float(gsub[1]), gs_f * float(gsub[2]), gs_f * float(gsub[3])};
          const float uf[4] = {us_f * float(usub[0]), us_f * float(usub[1]), us_f * float(usub[2]), us_f * float(usub[3])};
          for (int ts = 0; ts < cnt; ++ts) {
            threadgroup const half4* xs = reinterpret_cast<threadgroup const half4*>(&tg.small_sx[ts][k_base]);
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
              const int b4 = g * 4;
              const half sg = dot(wg[b4 + 0], xs[b4 + 0]) + dot(wg[b4 + 1], xs[b4 + 1])
                            + dot(wg[b4 + 2], xs[b4 + 2]) + dot(wg[b4 + 3], xs[b4 + 3]);
              const half su = dot(wu[b4 + 0], xs[b4 + 0]) + dot(wu[b4 + 1], xs[b4 + 1])
                            + dot(wu[b4 + 2], xs[b4 + 2]) + dot(wu[b4 + 3], xs[b4 + 3]);
              ag[ts] += float(sg) * gf[g];
              au[ts] += float(su) * uf[g];
            }
          }
        } else {
          for (int ts = 0; ts < cnt; ++ts) {
            threadgroup const half4* xs = reinterpret_cast<threadgroup const half4*>(&tg.small_sx[ts][k_base]);
            half sg = 0.0h, su = 0.0h;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
              const half4 xv = xs[j];
              sg += dot(wg[j], xv);
              su += dot(wu[j], xv);
            }
            ag[ts] += float(sg) * gs_f;
            au[ts] += float(su) * us_f;
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int ts = 0; ts < cnt; ++ts) {
    float g = ag[ts], u = au[ts];
    g += simd_shuffle_xor(g, 2); g += simd_shuffle_xor(g, 1);
    u += simd_shuffle_xor(u, 2); u += simd_shuffle_xor(u, 1);
    if (valid && b_sub == 0) {
      moe_act_h[ulong(m0 + ts) * ulong(moe_i) + ulong(local_r)] = half((g / (1.0f + exp(-g))) * u);
    }
  }
}

kernel void moe_grouped_down_h(
    device const half* moe_act_h [[buffer(0)]],
    device const uchar* layer_moe [[buffer(1)]],
    device const int* tile_exp [[buffer(2)]],
    device const int* tile_m0 [[buffer(3)]],
    device const int* tile_cnt [[buffer(4)]],
    device const int* num_tiles [[buffer(5)]],
    device const float* sorted_w [[buffer(6)]],
    constant StepParams& p [[buffer(7)]],
    device half* moe_down [[buffer(8)]],
    device const GpuDecodeState* st [[buffer(9)]],
    device const GpuBatchState* bst [[buffer(10)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (should_skip(p, st, bst)) return;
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
    half small_sx[3][264];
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
        const int ts = i >> 4, kk = (i & 15) << 2;
        if (ts < cnt) {
          *reinterpret_cast<threadgroup half4*>(&tg.h.sx[ts][kk]) =
              *reinterpret_cast<device const half4*>(moe_act_h + ulong(m0 + ts) * ulong(moe_i) + ulong(k0 + kk));
        } else {
          *reinterpret_cast<threadgroup half4*>(&tg.h.sx[ts][kk]) = half4(0.0h);
        }
      }
      if (valid_w) {
        dequant_moe_chunk64_half(down_base, d_sc, ulong(w_row), nb_i, blk, rh, p.moe_bits, p.moe_fp16_scales, p.moe_is_q2_g16, &tg.h.sw[rn][0]);
      } else {
        const int col_base = rh << 5;
        for (int j = 0; j < 32; j += 4) *reinterpret_cast<threadgroup half4*>(&tg.h.sw[rn][col_base + j]) = half4(0.0h);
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
      const int ts = idx >> 6, c = idx & 63;
      const int out_r = r0 + c;
      if (out_r < H) {
        moe_down[ulong(m0 + ts) * ulong(H) + ulong(out_r)] = half(tg.sc[ts][c] * sorted_w[m0 + ts] * p.residual_scale);
      }
    }
    return;
  }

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
      *reinterpret_cast<threadgroup half4*>(&tg.small_sx[ts][kf4 << 2]) =
          *reinterpret_cast<device const half4*>(moe_act_h + ulong(m0 + ts) * ulong(moe_i) + ulong((b0 << 6) + (kf4 << 2)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (b_sub < chunk_b) {
      const int gb = b0 + b_sub;
      const int k_base = b_sub << 6;
      auto accumRow = [&](int rr, thread float* out_acc) {
        if (rr >= H) return;
        const half sc = half(read_moe_scale(d_sc, ulong(rr) * ulong(nb_i) + ulong(gb), p.moe_fp16_scales));
        if (p.moe_bits == 4) {
          const int rw = nb_i << 3;
          device const uint4* rq4 = reinterpret_cast<device const uint4*>(reinterpret_cast<device const uint*>(down_base) + ulong(rr) * ulong(rw) + ulong(gb * 8));
          for (int u2 = 0; u2 < 2; ++u2) {
            const uint4 pk = rq4[u2];
            const half4 wv[8] = {
              unpack_lo4_magic(pk.x) * sc, unpack_hi4_magic(pk.x) * sc,
              unpack_lo4_magic(pk.y) * sc, unpack_hi4_magic(pk.y) * sc,
              unpack_lo4_magic(pk.z) * sc, unpack_hi4_magic(pk.z) * sc,
              unpack_lo4_magic(pk.w) * sc, unpack_hi4_magic(pk.w) * sc
            };
            const int kk = k_base + (u2 << 5);
            for (int ts = 0; ts < cnt; ++ts) {
              threadgroup const half4* xs = reinterpret_cast<threadgroup const half4*>(&tg.small_sx[ts][kk]);
              half s = 0.0h;
              #pragma unroll
              for (int j = 0; j < 8; ++j) s += dot(wv[j], xs[j]);
              out_acc[ts] += float(s);
            }
          }
        } else {
          const ulong bpb = (p.moe_is_q2_g16 != 0) ? 20ul : 16ul;
          device const uchar* bp = down_base + (ulong(rr) * ulong(nb_i) + ulong(gb)) * bpb;
          const uint4 pk = *reinterpret_cast<device const uint4*>(bp);
          const half4 wv[16] = {
            unpack_q2_magic4(pk.x, 0), unpack_q2_magic4(pk.x, 8), unpack_q2_magic4(pk.x, 16), unpack_q2_magic4(pk.x, 24),
            unpack_q2_magic4(pk.y, 0), unpack_q2_magic4(pk.y, 8), unpack_q2_magic4(pk.y, 16), unpack_q2_magic4(pk.y, 24),
            unpack_q2_magic4(pk.z, 0), unpack_q2_magic4(pk.z, 8), unpack_q2_magic4(pk.z, 16), unpack_q2_magic4(pk.z, 24),
            unpack_q2_magic4(pk.w, 0), unpack_q2_magic4(pk.w, 8), unpack_q2_magic4(pk.w, 16), unpack_q2_magic4(pk.w, 24)
          };
          const float sc_f = float(sc);
          if (p.moe_is_q2_g16 != 0) {
            device const char* sub = reinterpret_cast<device const char*>(bp + 16ul);
            const float sf[4] = {sc_f * float(sub[0]), sc_f * float(sub[1]), sc_f * float(sub[2]), sc_f * float(sub[3])};
            for (int ts = 0; ts < cnt; ++ts) {
              threadgroup const half4* xs = reinterpret_cast<threadgroup const half4*>(&tg.small_sx[ts][k_base]);
              #pragma unroll
              for (int g = 0; g < 4; ++g) {
                const int b4 = g * 4;
                const half s = dot(wv[b4 + 0], xs[b4 + 0]) + dot(wv[b4 + 1], xs[b4 + 1])
                             + dot(wv[b4 + 2], xs[b4 + 2]) + dot(wv[b4 + 3], xs[b4 + 3]);
                out_acc[ts] += float(s) * sf[g];
              }
            }
          } else {
            for (int ts = 0; ts < cnt; ++ts) {
              threadgroup const half4* xs = reinterpret_cast<threadgroup const half4*>(&tg.small_sx[ts][k_base]);
              half s = 0.0h;
              #pragma unroll
              for (int j = 0; j < 16; ++j) s += dot(wv[j], xs[j]);
              out_acc[ts] += float(s) * sc_f;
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
    v0 += simd_shuffle_xor(v0, 2); v0 += simd_shuffle_xor(v0, 1);
    v1 += simd_shuffle_xor(v1, 2); v1 += simd_shuffle_xor(v1, 1);
    if (b_sub == 0) {
      const float w = sorted_w[m0 + ts] * p.residual_scale;
      if (row_a < H) moe_down[ulong(m0 + ts) * ulong(H) + ulong(row_a)] = half(v0 * w);
      if (row_b < H) moe_down[ulong(m0 + ts) * ulong(H) + ulong(row_b)] = half(v1 * w);
    }
  }
}

kernel void moe_reduce_add_h(
    device const half* moe_down [[buffer(0)]],
    device const int* tok_sorted_pos [[buffer(1)]],
    constant StepParams& p [[buffer(2)]],
    device half* branch [[buffer(3)]],
    device const GpuDecodeState* st [[buffer(4)]],
    device const GpuBatchState* bst [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
  if (should_skip(p, st, bst)) return;
  const int idx = int(gid);
  if (idx >= p.S * p.H) return;
  const int m = idx / p.H;
  const int d = idx % p.H;
  float sum = 0.0f;
  const int base_a = m * p.moe_top_k;
  for (int k = 0; k < p.moe_top_k; ++k) {
    const int spos = tok_sorted_pos[base_a + k];
    if (spos >= 0) {
      sum += float(moe_down[ulong(spos) * ulong(p.H) + ulong(d)]);
    }
  }
  branch[idx] = half(float(branch[idx]) + sum);
}

kernel void gather_rows_h(
    device const half* src [[buffer(0)]],
    device const int* indices [[buffer(1)]],
    constant StepParams& p [[buffer(2)]],
    device half* dst [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  const int idx = int(gid);
  if (idx >= p.M_lm * p.H) return;
  const int m = idx / p.H;
  const int d = idx % p.H;
  dst[idx] = src[ulong(indices[m]) * ulong(p.H) + ulong(d)];
}

// --- Fused Online Argmax LM Heads (Full-Vocab Repacked + Shortlist FP16) ---

// Full-vocab M_lm == 1 on repacked lm_sg + lm_sc2 (64 rows/TG -> 104 GB/s)
kernel void lm_head_unified_gemv_argmax_h(
    device const half* hidden [[buffer(0)]],
    device const uint2* lm_sg [[buffer(1)]],
    device const half2* lm_sc2 [[buffer(2)]],
    device const uint* pen_bits [[buffer(3)]],
    device const int* lm_slots [[buffer(4)]],
    device const int* extra_pen_ids [[buffer(5)]],
    device const int* extra_pen_offs [[buffer(6)]],
    device const int* extra_pen_cnts [[buffer(7)]],
    device const int* draft_check_toks [[buffer(8)]],
    device float* draft_logits_out [[buffer(9)]],
    constant StepParams& p [[buffer(10)]],
    device float* stage_vals [[buffer(11)]],
    device int* stage_keys [[buffer(12)]],
    device const GpuDecodeState* st [[buffer(13)]],
    device float* stage_sums [[buffer(14)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (p.multi_step != 0 && st->stop_reached != 0) return;
  const int rg8_0 = int(tg_id) * 8 + int(simd_id) * 2;
  const int rg8_1 = rg8_0 + 1;
  const int r0 = ((int(lane) & 1) << 1) + ((int(lane) & 8) >> 1);
  const int c = ((int(lane) >> 1) & 3) + ((int(lane) & 16) >> 2);
  const int sc_idx = (int(lane) & 1) + ((int(lane) & 8) >> 2);
  const int nb = p.H >> 6;
  const int N = p.count;

  float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
  if (rg8_0 * 8 < N) {
    for (int blk = 0; blk < nb; ++blk) {
      const ulong idx0 = ulong(rg8_0) * ulong(nb) + ulong(blk);
      const ulong idx1 = ulong(rg8_1) * ulong(nb) + ulong(blk);
      const uint2 pk0 = lm_sg[idx0 * 32ul + ulong(lane)];
      const half2 sc0 = lm_sc2[idx0 * 4ul + ulong(sc_idx)];
      const uint2 pk1 = lm_sg[idx1 * 32ul + ulong(lane)];
      const half2 sc1 = lm_sc2[idx1 * 4ul + ulong(sc_idx)];
      device const half* xp = hidden + (blk << 6) + c;
      half s0 = 0.0h, s1 = 0.0h, t0 = 0.0h, t1 = 0.0h;
      #pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int sh = ks << 2;
        const half xv = xp[ks * 8];
        s0 += (as_type<half>(ushort(((pk0.x >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * xv;
        s1 += (as_type<half>(ushort(((pk0.y >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * xv;
        t0 += (as_type<half>(ushort(((pk1.x >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * xv;
        t1 += (as_type<half>(ushort(((pk1.y >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * xv;
      }
      a0 += float(s0) * float(sc0.x); a1 += float(s1) * float(sc0.y);
      b0 += float(t0) * float(sc1.x); b1 += float(t1) * float(sc1.y);
    }
  }
  a0 += simd_shuffle_xor(a0, 16); a0 += simd_shuffle_xor(a0, 4); a0 += simd_shuffle_xor(a0, 2);
  a1 += simd_shuffle_xor(a1, 16); a1 += simd_shuffle_xor(a1, 4); a1 += simd_shuffle_xor(a1, 2);
  b0 += simd_shuffle_xor(b0, 16); b0 += simd_shuffle_xor(b0, 4); b0 += simd_shuffle_xor(b0, 2);
  b1 += simd_shuffle_xor(b1, 16); b1 += simd_shuffle_xor(b1, 4); b1 += simd_shuffle_xor(b1, 2);

  float lbv = -INFINITY;
  int lbk = INT_MAX;
  float pvals[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  if (c == 0) {
    const int slot = (p.has_slot_arrays && p.multi_step == 0) ? lm_slots[0] : 0;
    device const uint* pf = pen_bits + ulong(slot) * ulong(p.pen_words_per_slot);
    const int ex_off = (p.has_slot_arrays && p.multi_step == 0) ? extra_pen_offs[0] : 0;
    const int ex_cnt = (p.multi_step != 0) ? 1 : (p.has_slot_arrays ? extra_pen_cnts[0] : p.S);
    const int d_chk = (p.has_judge != 0) ? draft_check_toks[0] : -1;
    const int rows[4] = {rg8_0 * 8 + r0, rg8_0 * 8 + r0 + 1, rg8_1 * 8 + r0, rg8_1 * 8 + r0 + 1};
    const float vals[4] = {a0, a1, b0, b1};
    for (int i = 0; i < 4; ++i) {
      const int kr = rows[i];
      if (kr < N) {
        const float pv = apply_rep_penalty_bits(vals[i], kr, pf, extra_pen_ids + ex_off, ex_cnt, p.rep_penalty);
        pvals[i] = pv;
        if (p.has_judge != 0 && kr == d_chk) draft_logits_out[0] = pv;
        if (pv > lbv || (pv == lbv && kr < lbk)) { lbv = pv; lbk = kr; }
      }
    }
  }
  const float sgb = simd_max(lbv);
  const int sgk = simd_min((lbv == sgb) ? lbk : INT_MAX);
  threadgroup float s_vals[4];
  threadgroup int s_keys[4];
  threadgroup float s_sums[4];
  if (lane == 0) { s_vals[simd_id] = sgb; s_keys[simd_id] = sgk; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float bv = s_vals[0]; int bk = s_keys[0];
    for (int i = 1; i < 4; ++i) {
      if (s_vals[i] > bv || (s_vals[i] == bv && s_keys[i] < bk)) { bv = s_vals[i]; bk = s_keys[i]; }
    }
    s_vals[0] = bv;
    stage_vals[tg_id] = bv;
    stage_keys[tg_id] = bk;
  }
  if (p.has_probs != 0) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float cm = s_vals[0];
    float lsum = 0.0f;
    if (c == 0 && cm > -1e20f) {
      for (int i = 0; i < 4; ++i) {
        if (pvals[i] > cm - 10.0f) lsum += exp(pvals[i] - cm);
      }
    }
    const float sg_sum = simd_sum(lsum);
    if (lane == 0) s_sums[simd_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) stage_sums[tg_id] = s_sums[0] + s_sums[1] + s_sums[2] + s_sums[3];
  }
}

// Full-vocab M_lm >= 2 on repacked lm_sg + lm_sc2 (register-dequant 32x64 + float logit argmax)
kernel void lm_head_sg_reg_32x64_argmax_h(
    device const half* hidden [[buffer(0)]],
    device const uint2* lm_sg [[buffer(1)]],
    device const half2* lm_sc2 [[buffer(2)]],
    device const uint* pen_bits [[buffer(3)]],
    device const int* lm_slots [[buffer(4)]],
    device const int* extra_pen_ids [[buffer(5)]],
    device const int* extra_pen_offs [[buffer(6)]],
    device const int* extra_pen_cnts [[buffer(7)]],
    device const int* draft_check_toks [[buffer(8)]],
    device float* draft_logits_out [[buffer(9)]],
    constant StepParams& p [[buffer(10)]],
    device float* stage_vals [[buffer(11)]],
    device int* stage_keys [[buffer(12)]],
    device const GpuBatchState* bst [[buffer(13)]],
    device float* stage_sums [[buffer(14)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (p.batch_multi_step != 0 && bst->any_active == 0) return;
  const int n0 = int(tg_id.x) * 64;
  const int m0 = int(tg_id.y) * 32;
  const int tile_m = min(32, p.M_lm - m0);
  if (tile_m <= 0 || n0 >= p.count) return;

  threadgroup union {
    half sx[32][68];
    float sc_out[32][68];
  } tg;

  const int nb = p.H >> 6;
  const int sg_m = int(simd_id) >> 1;
  const int sg_n = int(simd_id) & 1;
  const int m_base = sg_m * 16;
  const int rg8_base = (n0 >> 3) + sg_n * 4;
  const int sc_idx = (int(lane) & 1) + ((int(lane) & 8) >> 2);

  simdgroup_float8x8 mc00(0.0f), mc01(0.0f), mc02(0.0f), mc03(0.0f);
  simdgroup_float8x8 mc10(0.0f), mc11(0.0f), mc12(0.0f), mc13(0.0f);

  for (int blk = 0; blk < nb; ++blk) {
    const int k0 = blk << 6;
    for (int i = int(tid); i < 512; i += 128) {
      const int ts = i >> 4, kk = (i & 15) << 2;
      half4 hv = (ts < tile_m) ? *reinterpret_cast<device const half4*>(hidden + ulong(m0 + ts) * ulong(p.H) + ulong(k0 + kk)) : half4(0.0h);
      *reinterpret_cast<threadgroup half4*>(&tg.sx[ts][kk]) = hv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tile_m > m_base) {
      const bool has_m1 = (tile_m > m_base + 8);
      const ulong b0 = ulong(rg8_base + 0) * ulong(nb) + ulong(blk);
      const ulong b1 = ulong(rg8_base + 1) * ulong(nb) + ulong(blk);
      const ulong b2 = ulong(rg8_base + 2) * ulong(nb) + ulong(blk);
      const ulong b3 = ulong(rg8_base + 3) * ulong(nb) + ulong(blk);
      const uint2 pk0 = lm_sg[b0 * 32ul + ulong(lane)];
      const uint2 pk1 = lm_sg[b1 * 32ul + ulong(lane)];
      const uint2 pk2 = lm_sg[b2 * 32ul + ulong(lane)];
      const uint2 pk3 = lm_sg[b3 * 32ul + ulong(lane)];
      const half2 sc0 = lm_sc2[b0 * 4ul + ulong(sc_idx)];
      const half2 sc1 = lm_sc2[b1 * 4ul + ulong(sc_idx)];
      const half2 sc2 = lm_sc2[b2 * 4ul + ulong(sc_idx)];
      const half2 sc3 = lm_sc2[b3 * 4ul + ulong(sc_idx)];

      for (int ks = 0; ks < 8; ++ks) {
        const int sh = ks << 2;
        simdgroup_half8x8 ma0, mb0, mb1, mb2, mb3;
        simdgroup_load(ma0, &tg.sx[m_base][ks << 3], 68, ulong2(0, 0), false);
        mb0.thread_elements()[0] = (as_type<half>(ushort(((pk0.x >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc0.x;
        mb0.thread_elements()[1] = (as_type<half>(ushort(((pk0.y >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc0.y;
        mb1.thread_elements()[0] = (as_type<half>(ushort(((pk1.x >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc1.x;
        mb1.thread_elements()[1] = (as_type<half>(ushort(((pk1.y >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc1.y;
        mb2.thread_elements()[0] = (as_type<half>(ushort(((pk2.x >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc2.x;
        mb2.thread_elements()[1] = (as_type<half>(ushort(((pk2.y >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc2.y;
        mb3.thread_elements()[0] = (as_type<half>(ushort(((pk3.x >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc3.x;
        mb3.thread_elements()[1] = (as_type<half>(ushort(((pk3.y >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc3.y;
        simdgroup_multiply_accumulate(mc00, ma0, mb0, mc00);
        simdgroup_multiply_accumulate(mc01, ma0, mb1, mc01);
        simdgroup_multiply_accumulate(mc02, ma0, mb2, mc02);
        simdgroup_multiply_accumulate(mc03, ma0, mb3, mc03);
        if (has_m1) {
          simdgroup_half8x8 ma1;
          simdgroup_load(ma1, &tg.sx[m_base + 8][ks << 3], 68, ulong2(0, 0), false);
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
    simdgroup_store(mc00, &tg.sc_out[m_base][sg_n * 32 + 0], 68, ulong2(0, 0), false);
    simdgroup_store(mc01, &tg.sc_out[m_base][sg_n * 32 + 8], 68, ulong2(0, 0), false);
    simdgroup_store(mc02, &tg.sc_out[m_base][sg_n * 32 + 16], 68, ulong2(0, 0), false);
    simdgroup_store(mc03, &tg.sc_out[m_base][sg_n * 32 + 24], 68, ulong2(0, 0), false);
    if (tile_m > m_base + 8) {
      simdgroup_store(mc10, &tg.sc_out[m_base + 8][sg_n * 32 + 0], 68, ulong2(0, 0), false);
      simdgroup_store(mc11, &tg.sc_out[m_base + 8][sg_n * 32 + 8], 68, ulong2(0, 0), false);
      simdgroup_store(mc12, &tg.sc_out[m_base + 8][sg_n * 32 + 16], 68, ulong2(0, 0), false);
      simdgroup_store(mc13, &tg.sc_out[m_base + 8][sg_n * 32 + 24], 68, ulong2(0, 0), false);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int out_elems = tile_m * 64;
  for (int idx = int(tid); idx < out_elems; idx += 128) {
    const int ts = idx >> 6, r = idx & 63;
    const int kr = n0 + r;
    if (kr < p.count) {
      const int m = m0 + ts;
      const int slot = p.has_slot_arrays ? lm_slots[m] : 0;
      device const uint* pf = pen_bits + ulong(slot) * ulong(p.pen_words_per_slot);
      const int ex_off = p.has_slot_arrays ? extra_pen_offs[m] : 0;
      const int ex_cnt = p.has_slot_arrays ? extra_pen_cnts[m] : (m + 1);
      const float val = apply_rep_penalty_bits(tg.sc_out[ts][r], kr, pf, extra_pen_ids + ex_off, ex_cnt, p.rep_penalty);
      if (p.has_judge != 0 && kr == draft_check_toks[m]) draft_logits_out[m] = val;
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
    float csum = 0.0f;
    if (p.has_probs != 0) {
      const float e0 = (gb > -1e20f && v0 > gb - 10.0f) ? exp(v0 - gb) : 0.0f;
      const float e1 = (gb > -1e20f && v1 > gb - 10.0f) ? exp(v1 - gb) : 0.0f;
      csum = simd_sum(e0 + e1);
    }
    if (lane == 0) {
      const ulong out_off = ulong(m0 + ts) * ulong(p.argmax_chunks) + ulong(tg_id.x);
      stage_vals[out_off] = gb;
      stage_keys[out_off] = win_k;
      if (p.has_probs != 0) stage_sums[out_off] = csum;
    }
  }
}

// Full-vocab M_lm >= 33 on repacked lm_sg + lm_sc2 (register-dequant 64x64 + two 32-row epilogues -> reads LM head ONCE at B=64!)
kernel void lm_head_sg_reg_64x64_argmax_h(
    device const half* hidden [[buffer(0)]],
    device const uint2* lm_sg [[buffer(1)]],
    device const half2* lm_sc2 [[buffer(2)]],
    device const uint* pen_bits [[buffer(3)]],
    device const int* lm_slots [[buffer(4)]],
    device const int* extra_pen_ids [[buffer(5)]],
    device const int* extra_pen_offs [[buffer(6)]],
    device const int* extra_pen_cnts [[buffer(7)]],
    device const int* draft_check_toks [[buffer(8)]],
    device float* draft_logits_out [[buffer(9)]],
    constant StepParams& p [[buffer(10)]],
    device float* stage_vals [[buffer(11)]],
    device int* stage_keys [[buffer(12)]],
    device const GpuBatchState* bst [[buffer(13)]],
    device float* stage_sums [[buffer(14)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (p.batch_multi_step != 0 && bst->any_active == 0) return;
  const int n0 = int(tg_id.x) * 64;
  const int m0 = int(tg_id.y) * 64;
  const int tile_m = min(64, p.M_lm - m0);
  if (tile_m <= 0 || n0 >= p.count) return;

  threadgroup union {
    half sx[64][68];
    float sc_out[32][68];
  } tg;

  const int nb = p.H >> 6;
  const int sg_m = int(simd_id) >> 1;
  const int sg_n = int(simd_id) & 1;
  const int m_base = sg_m * 32;
  const int rg8_base = (n0 >> 3) + sg_n * 4;
  const int sc_idx = (int(lane) & 1) + ((int(lane) & 8) >> 2);

  simdgroup_float8x8 mc[4][4];
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j)
      mc[i][j] = simdgroup_float8x8(0.0f);

  for (int blk = 0; blk < nb; ++blk) {
    const int k0 = blk << 6;
    for (int i = int(tid); i < 1024; i += 128) {
      const int ts = i >> 4, kk = (i & 15) << 2;
      half4 hv = (ts < tile_m) ? *reinterpret_cast<device const half4*>(hidden + ulong(m0 + ts) * ulong(p.H) + ulong(k0 + kk)) : half4(0.0h);
      *reinterpret_cast<threadgroup half4*>(&tg.sx[ts][kk]) = hv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tile_m > m_base) {
      const ulong b0 = ulong(rg8_base + 0) * ulong(nb) + ulong(blk);
      const ulong b1 = ulong(rg8_base + 1) * ulong(nb) + ulong(blk);
      const ulong b2 = ulong(rg8_base + 2) * ulong(nb) + ulong(blk);
      const ulong b3 = ulong(rg8_base + 3) * ulong(nb) + ulong(blk);
      const uint2 pk0 = lm_sg[b0 * 32ul + ulong(lane)];
      const uint2 pk1 = lm_sg[b1 * 32ul + ulong(lane)];
      const uint2 pk2 = lm_sg[b2 * 32ul + ulong(lane)];
      const uint2 pk3 = lm_sg[b3 * 32ul + ulong(lane)];
      const half2 sc0 = lm_sc2[b0 * 4ul + ulong(sc_idx)];
      const half2 sc1 = lm_sc2[b1 * 4ul + ulong(sc_idx)];
      const half2 sc2 = lm_sc2[b2 * 4ul + ulong(sc_idx)];
      const half2 sc3 = lm_sc2[b3 * 4ul + ulong(sc_idx)];

      for (int ks = 0; ks < 8; ++ks) {
        const int sh = ks << 2;
        simdgroup_half8x8 ma0, ma1, ma2, ma3, mb0, mb1, mb2, mb3;
        mb0.thread_elements()[0] = (as_type<half>(ushort(((pk0.x >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc0.x;
        mb0.thread_elements()[1] = (as_type<half>(ushort(((pk0.y >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc0.y;
        mb1.thread_elements()[0] = (as_type<half>(ushort(((pk1.x >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc1.x;
        mb1.thread_elements()[1] = (as_type<half>(ushort(((pk1.y >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc1.y;
        mb2.thread_elements()[0] = (as_type<half>(ushort(((pk2.x >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc2.x;
        mb2.thread_elements()[1] = (as_type<half>(ushort(((pk2.y >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc2.y;
        mb3.thread_elements()[0] = (as_type<half>(ushort(((pk3.x >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc3.x;
        mb3.thread_elements()[1] = (as_type<half>(ushort(((pk3.y >> sh) & 0x0Fu) | 0x6400u)) - 1032.0h) * sc3.y;
        simdgroup_load(ma0, &tg.sx[m_base + 0][ks << 3], 68, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(mc[0][0], ma0, mb0, mc[0][0]);
        simdgroup_multiply_accumulate(mc[0][1], ma0, mb1, mc[0][1]);
        simdgroup_multiply_accumulate(mc[0][2], ma0, mb2, mc[0][2]);
        simdgroup_multiply_accumulate(mc[0][3], ma0, mb3, mc[0][3]);
        if (tile_m > m_base + 8) {
          simdgroup_load(ma1, &tg.sx[m_base + 8][ks << 3], 68, ulong2(0, 0), false);
          simdgroup_multiply_accumulate(mc[1][0], ma1, mb0, mc[1][0]);
          simdgroup_multiply_accumulate(mc[1][1], ma1, mb1, mc[1][1]);
          simdgroup_multiply_accumulate(mc[1][2], ma1, mb2, mc[1][2]);
          simdgroup_multiply_accumulate(mc[1][3], ma1, mb3, mc[1][3]);
        }
        if (tile_m > m_base + 16) {
          simdgroup_load(ma2, &tg.sx[m_base + 16][ks << 3], 68, ulong2(0, 0), false);
          simdgroup_multiply_accumulate(mc[2][0], ma2, mb0, mc[2][0]);
          simdgroup_multiply_accumulate(mc[2][1], ma2, mb1, mc[2][1]);
          simdgroup_multiply_accumulate(mc[2][2], ma2, mb2, mc[2][2]);
          simdgroup_multiply_accumulate(mc[2][3], ma2, mb3, mc[2][3]);
        }
        if (tile_m > m_base + 24) {
          simdgroup_load(ma3, &tg.sx[m_base + 24][ks << 3], 68, ulong2(0, 0), false);
          simdgroup_multiply_accumulate(mc[3][0], ma3, mb0, mc[3][0]);
          simdgroup_multiply_accumulate(mc[3][1], ma3, mb1, mc[3][1]);
          simdgroup_multiply_accumulate(mc[3][2], ma3, mb2, mc[3][2]);
          simdgroup_multiply_accumulate(mc[3][3], ma3, mb3, mc[3][3]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Two 32-row epilogues sharing sc_out[32][68] (sg_m == 0 for rows 0..31, sg_m == 1 for rows 32..63)
  for (int half_idx = 0; half_idx < 2; ++half_idx) {
    const int h_m0 = half_idx * 32;
    const int sub_m = min(32, tile_m - h_m0);
    if (sub_m <= 0) break;
    if (sg_m == half_idx) {
      for (int mi = 0; mi < 4; ++mi) {
        if (sub_m > mi * 8) {
          for (int nj = 0; nj < 4; ++nj) {
            simdgroup_store(mc[mi][nj], &tg.sc_out[mi * 8][sg_n * 32 + nj * 8], 68, ulong2(0, 0), false);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int out_elems = sub_m * 64;
    for (int idx = int(tid); idx < out_elems; idx += 128) {
      const int ts = idx >> 6, r = idx & 63;
      const int kr = n0 + r;
      if (kr < p.count) {
        const int m = m0 + h_m0 + ts;
        const int slot = p.has_slot_arrays ? lm_slots[m] : 0;
        device const uint* pf = pen_bits + ulong(slot) * ulong(p.pen_words_per_slot);
        const int ex_off = p.has_slot_arrays ? extra_pen_offs[m] : 0;
        const int ex_cnt = p.has_slot_arrays ? extra_pen_cnts[m] : (m + 1);
        const float val = apply_rep_penalty_bits(tg.sc_out[ts][r], kr, pf, extra_pen_ids + ex_off, ex_cnt, p.rep_penalty);
        if (p.has_judge != 0 && kr == draft_check_toks[m]) draft_logits_out[m] = val;
        tg.sc_out[ts][r] = val;
      } else {
        tg.sc_out[ts][r] = -INFINITY;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int ts = int(simd_id); ts < sub_m; ts += 4) {
      const float v0 = tg.sc_out[ts][lane];
      const float v1 = tg.sc_out[ts][lane + 32];
      const float bv = (v0 >= v1) ? v0 : v1;
      const int bk = (v0 >= v1) ? (n0 + int(lane)) : (n0 + int(lane) + 32);
      const float gb = simd_max(bv);
      const int win_k = simd_min((bv == gb) ? bk : INT_MAX);
      float csum = 0.0f;
      if (p.has_probs != 0) {
        const float e0 = (gb > -1e20f && v0 > gb - 10.0f) ? exp(v0 - gb) : 0.0f;
        const float e1 = (gb > -1e20f && v1 > gb - 10.0f) ? exp(v1 - gb) : 0.0f;
        csum = simd_sum(e0 + e1);
      }
      if (lane == 0) {
        const ulong out_off = ulong(m0 + h_m0 + ts) * ulong(p.argmax_chunks) + ulong(tg_id.x);
        stage_vals[out_off] = gb;
        stage_keys[out_off] = win_k;
        if (p.has_probs != 0) stage_sums[out_off] = csum;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Shortlist M_lm == 1 (sparse shortlist rows, half hidden + half scales, 2 rows/simdgroup, no shmem)
kernel void shortlist_lm_head_q4_gemv_argmax_h(
    device const half* hidden [[buffer(0)]],
    device const uint4* lm_q4 [[buffer(1)]],
    device const half* lm_scales_h [[buffer(2)]],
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
    device float* stage_sums [[buffer(15)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (p.multi_step != 0 && st->stop_reached != 0) return;
  const int k0_row = int(tg_id) * 16 + int(simd_id) * 2;
  const int k1_row = k0_row + 1;
  const bool vk0 = (k0_row < p.count);
  const bool vk1 = (k1_row < p.count);
  const int v0 = vk0 ? (p.has_shortlist ? shortlist_ids[k0_row] : k0_row) : 0;
  const int v1 = vk1 ? (p.has_shortlist ? shortlist_ids[k1_row] : k1_row) : 0;
  const int nb = p.H >> 6;
  const int total_u4 = nb << 1;
  device const uint4* rq0 = vk0 ? (lm_q4 + ulong(v0) * ulong(total_u4)) : nullptr;
  device const uint4* rq1 = vk1 ? (lm_q4 + ulong(v1) * ulong(total_u4)) : nullptr;
  device const half* rs0 = vk0 ? (lm_scales_h + ulong(v0) * ulong(nb)) : nullptr;
  device const half* rs1 = vk1 ? (lm_scales_h + ulong(v1) * ulong(nb)) : nullptr;

  float acc0 = 0.0f, acc1 = 0.0f;
  if (vk0) {
    for (int u = int(lane); u < total_u4; u += 32) {
      const int blk = u >> 1;
      device const half4* xp = reinterpret_cast<device const half4*>(hidden + (u << 5));
      const half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
      const half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
      const uint4 p0 = rq0[u];
      const half s0 = dot(unpack_lo4_magic(p0.x), x0) + dot(unpack_hi4_magic(p0.x), x1)
                    + dot(unpack_lo4_magic(p0.y), x2) + dot(unpack_hi4_magic(p0.y), x3)
                    + dot(unpack_lo4_magic(p0.z), x4) + dot(unpack_hi4_magic(p0.z), x5)
                    + dot(unpack_lo4_magic(p0.w), x6) + dot(unpack_hi4_magic(p0.w), x7);
      acc0 += float(s0 * rs0[blk]);
      if (vk1) {
        const uint4 p1 = rq1[u];
        const half s1 = dot(unpack_lo4_magic(p1.x), x0) + dot(unpack_hi4_magic(p1.x), x1)
                      + dot(unpack_lo4_magic(p1.y), x2) + dot(unpack_hi4_magic(p1.y), x3)
                      + dot(unpack_lo4_magic(p1.z), x4) + dot(unpack_hi4_magic(p1.z), x5)
                      + dot(unpack_lo4_magic(p1.w), x6) + dot(unpack_hi4_magic(p1.w), x7);
        acc1 += float(s1 * rs1[blk]);
      }
    }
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
  threadgroup float s_bv;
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
    float bv = s_vals[0]; int bk = s_keys[0];
    for (int i = 1; i < 16; ++i) {
      if (s_vals[i] > bv || (s_vals[i] == bv && s_keys[i] < bk)) { bv = s_vals[i]; bk = s_keys[i]; }
    }
    s_bv = bv;
    stage_vals[tg_id] = bv;
    stage_keys[tg_id] = bk;
  }
  if (p.has_probs != 0) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
      const float cm = s_bv;
      const float e = (lane < 16 && cm > -1e20f && s_vals[lane] > cm - 10.0f) ? exp(s_vals[lane] - cm) : 0.0f;
      const float csum = simd_sum(e);
      if (lane == 0) stage_sums[tg_id] = csum;
    }
  }
}

// Shortlist M_lm >= 2 (sparse shortlist rows, half hidden + half scales + magic dequant)
kernel void lm_head_simd32x64_argmax_h(
    device const half* hidden [[buffer(0)]],
    device const uint* lm_q4 [[buffer(1)]],
    device const half* lm_scales_h [[buffer(2)]],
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
    device const GpuBatchState* bst [[buffer(14)]],
    device float* stage_sums [[buffer(15)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (p.batch_multi_step != 0 && bst->any_active == 0) return;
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
  device const half* row_s = valid_k ? (lm_scales_h + ulong(v) * ulong(nb)) : nullptr;

  const int sg_m = int(simd_id) >> 1;
  const int sg_n = int(simd_id) & 1;
  const int m_base = sg_m * 16;
  const int n_base = sg_n * 32;

  simdgroup_float8x8 mc00(0.0f), mc01(0.0f), mc02(0.0f), mc03(0.0f);
  simdgroup_float8x8 mc10(0.0f), mc11(0.0f), mc12(0.0f), mc13(0.0f);

  for (int blk = 0; blk < nb; ++blk) {
    const int k0 = blk << 6;
    for (int i = int(tid); i < 512; i += 128) {
      const int ts = i >> 4, kk = (i & 15) << 2;
      half4 hv = (ts < tile_m) ? *reinterpret_cast<device const half4*>(hidden + ulong(m0 + ts) * ulong(p.H) + ulong(k0 + kk)) : half4(0.0h);
      *reinterpret_cast<threadgroup half4*>(&tg.h.sx[ts][kk]) = hv;
    }

    const int col_base = rh << 5;
    if (valid_k) {
      const half sc_h = row_s[blk];
      const uint4 u = *reinterpret_cast<device const uint4*>(row_q + ulong(blk << 3) + ulong(rh << 2));
      *reinterpret_cast<threadgroup half4*>(&tg.h.sw[rn][col_base + 0]) = unpack_lo4_magic(u.x) * sc_h;
      *reinterpret_cast<threadgroup half4*>(&tg.h.sw[rn][col_base + 4]) = unpack_hi4_magic(u.x) * sc_h;
      *reinterpret_cast<threadgroup half4*>(&tg.h.sw[rn][col_base + 8]) = unpack_lo4_magic(u.y) * sc_h;
      *reinterpret_cast<threadgroup half4*>(&tg.h.sw[rn][col_base + 12]) = unpack_hi4_magic(u.y) * sc_h;
      *reinterpret_cast<threadgroup half4*>(&tg.h.sw[rn][col_base + 16]) = unpack_lo4_magic(u.z) * sc_h;
      *reinterpret_cast<threadgroup half4*>(&tg.h.sw[rn][col_base + 20]) = unpack_hi4_magic(u.z) * sc_h;
      *reinterpret_cast<threadgroup half4*>(&tg.h.sw[rn][col_base + 24]) = unpack_lo4_magic(u.w) * sc_h;
      *reinterpret_cast<threadgroup half4*>(&tg.h.sw[rn][col_base + 28]) = unpack_hi4_magic(u.w) * sc_h;
    } else {
      for (int j = 0; j < 32; j += 4) *reinterpret_cast<threadgroup half4*>(&tg.h.sw[rn][col_base + j]) = half4(0.0h);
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
    const int ts = idx >> 6, r = idx & 63;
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
    float csum = 0.0f;
    if (p.has_probs != 0) {
      const float e0 = (gb > -1e20f && v0 > gb - 10.0f) ? exp(v0 - gb) : 0.0f;
      const float e1 = (gb > -1e20f && v1 > gb - 10.0f) ? exp(v1 - gb) : 0.0f;
      csum = simd_sum(e0 + e1);
    }
    if (lane == 0) {
      const ulong out_off = ulong(m0 + ts) * ulong(p.argmax_chunks) + ulong(tg_id.x);
      stage_vals[out_off] = gb;
      stage_keys[out_off] = win_k;
      if (p.has_probs != 0) stage_sums[out_off] = csum;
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
    device const GpuBatchState* bst [[buffer(7)]],
    device const float* stage_sums [[buffer(8)]],
    device float* out_max_probs [[buffer(9)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
  if (should_skip(p, st, bst)) return;
  const int s = int(tg_id);
  if (s >= p.M_lm) return;
  device const float* sv = stage_vals + ulong(s) * ulong(p.argmax_chunks);
  device const int* sk = stage_keys + ulong(s) * ulong(p.argmax_chunks);
  device const float* ss = (p.has_probs != 0) ? (stage_sums + ulong(s) * ulong(p.argmax_chunks)) : nullptr;

  float best_v = -INFINITY;
  int best_k = INT_MAX;
  float best_sum = 0.0f;
  for (int i = int(tid); i < p.argmax_chunks; i += int(tg_size)) {
    const float val = sv[i];
    const int key = sk[i];
    if (p.has_probs != 0) {
      const float sm = ss[i];
      if (val > -1e20f) {
        if (best_v <= -1e20f) {
          best_v = val;
          best_k = key;
          best_sum = sm;
        } else {
          const float nm = fmax(best_v, val);
          best_sum = best_sum * exp(best_v - nm) + sm * exp(val - nm);
          if (val > best_v || (val == best_v && key < best_k)) {
            best_k = key;
          }
          best_v = nm;
        }
      }
    } else {
      if (val > best_v || (val == best_v && key < best_k)) {
        best_v = val;
        best_k = key;
      }
    }
  }
  threadgroup float s_vals[256];
  threadgroup int s_keys[256];
  threadgroup float s_sums[256];
  s_vals[tid] = best_v;
  s_keys[tid] = best_k;
  s_sums[tid] = best_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint st_step = tg_size >> 1; st_step > 0; st_step >>= 1) {
    if (tid < st_step) {
      const float ov = s_vals[tid + st_step];
      const int ok = s_keys[tid + st_step];
      if (p.has_probs != 0) {
        const float os = s_sums[tid + st_step];
        const float cur_v = s_vals[tid];
        if (ov > -1e20f) {
          if (cur_v <= -1e20f) {
            s_vals[tid] = ov;
            s_keys[tid] = ok;
            s_sums[tid] = os;
          } else {
            const float nm = fmax(cur_v, ov);
            s_sums[tid] = s_sums[tid] * exp(cur_v - nm) + os * exp(ov - nm);
            if (ov > cur_v || (ov == cur_v && ok < s_keys[tid])) {
              s_keys[tid] = ok;
            }
            s_vals[tid] = nm;
          }
        }
      } else {
        if (ov > s_vals[tid] || (ov == s_vals[tid] && ok < s_keys[tid])) {
          s_vals[tid] = ov;
          s_keys[tid] = ok;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) {
    const int fk = s_keys[0];
    out_tokens[s] = p.has_shortlist ? shortlist_ids[fk] : fk;
    if (p.has_judge != 0) {
      out_best_logits[s] = s_vals[0];
    }
    if (p.has_probs != 0) {
      out_max_probs[s] = (s_sums[0] > 0.0f) ? (1.0f / s_sums[0]) : 1.0f;
    }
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
  int batch_multi_step;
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
  int use_kv_int8;
  int moe_is_q2_g16;
  int has_probs;
  int pad0;
  float eps;
  float rep_penalty;
  float routed_scaling_factor;
  float moe_topk_threshold;
  float residual_scale;
  float qk_eps;
  float branch_scale;
};
static_assert(sizeof(StepParamsHost) == 224, "StepParamsHost size mismatch");

struct GpuDecodeStateHost {
  int past_len;
  int cur_tok;
  int step_count;
  int stop_reached;
  int stop_count;
  int max_steps;
  int rep_enable;
  int eos_token_id;
  int out_tokens[16];
  int stop_ids[16];
};
static_assert(sizeof(GpuDecodeStateHost) == 160, "GpuDecodeStateHost size mismatch");

struct GpuBatchStateHost {
  int B;
  int step_count;
  int any_active;
  int stop_count;
  int max_steps;
  int rep_enable;
  int eos_token_id;
  int V;
  int pen_words_per_slot;
  int pad0;
  int stop_ids[16];
  int active_slots[256];
  int slot_past_len[256];
  int slot_cur_tok[256];
  int slot_rem_tokens[256];
  int slot_stopped[256];
  int out_tokens[8 * 256];
};
static_assert(sizeof(GpuBatchStateHost) == 13416, "GpuBatchStateHost size mismatch");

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

enum class DenseQuantKind { Q4, Q3, Q2, Q2G16 };

struct RepackedSlice {
  DenseQuantKind kind = DenseQuantKind::Q4;
  std::uint64_t q_off = 0;
  std::uint64_t sc_off = 0;
};

struct MetalLayerSlices {
  std::uint64_t ln1_h = 0, ln2_h = 0, qn_h = 0, kn_h = 0, qkv_bias_h = 0;
  bool has_qkv_bias = false;
  RepackedSlice qkv, o, gu, d;
  int inter = 0;
  bool is_moe = false;
  std::uint64_t router_w_h = 0, router_bias_h = 0;
  bool has_router_bias = false;
  id<MTLBuffer> moe_buf = nil;
  std::uint64_t moe_off = 0;
};

struct MetalPrefixEntry {
  std::uint64_t hash = 0;
  std::vector<std::int32_t> prefixIds;
  int plen = 0;
  id<MTLBuffer> k_buf = nil;
  id<MTLBuffer> v_buf = nil;
  id<MTLBuffer> ks_buf = nil;
  id<MTLBuffer> vs_buf = nil;
};

inline std::size_t alignUp64(std::size_t v) noexcept { return (v + 63) & ~std::size_t(63); }
inline std::size_t alignUp256(std::size_t v) noexcept { return (v + 255) & ~std::size_t(255); }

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

    pso_repack_ = makePso("repack_q4_sg8x8_2d");
    pso_repack_q3_ = makePso("repack_q3_sg8x8_2d");
    pso_repack_q2g16_ = makePso("repack_q2g16_sg8x8_2d");
    pso_prep_step_ = makePso("prep_decode_step");
    pso_finish_step_ = makePso("finish_decode_step");
    pso_prep_batch_step_ = makePso("prep_batch_step");
    pso_finish_batch_step_ = makePso("finish_batch_step");
    pso_gather_ = makePso("gather_emb_q4_h");
    pso_rmsnorm_ = makePso("rmsnorm_h");
    pso_skip_rmsnorm_ = makePso("skip_rmsnorm_h");
    pso_q4_gemv_ = makePso("q4_gemv_unified_2rg_h");
    pso_q4_splitk_8r_ = makePso("q4_gemv_splitk_8r_h");
    pso_q4_multi_m_ = makePso("q4_gemv_unified_multi_m_h");
    pso_q4_simd16_ = makePso("q4_gemm_sg_reg_16x64_h");
    pso_q4_simd32_ = makePso("q4_gemm_sg_reg_32x64_h");
    pso_q4_simd64_ = makePso("q4_gemm_sg_reg_64x64_h");
    pso_q2g16_gemv_ = makePso("q2g16_gemv_unified_2rg_h");
    pso_q2g16_multi_m_ = makePso("q2g16_gemv_unified_multi_m_h");
    pso_q2g16_simd16_ = makePso("q2g16_gemm_sg_reg_16x64_h");
    pso_q2g16_simd32_ = makePso("q2g16_gemm_sg_reg_32x64_h");
    pso_q2g16_simd64_ = makePso("q2g16_gemm_sg_reg_64x64_h");
    pso_rope_write_kv_ = makePso("hunyuan_rope_qk_norm_write_kv_h");
    pso_gqa_split_ = makePso("gqa_attention_f16_split_h");
    pso_gqa_reduce_ = makePso("gqa_split_reduce_h");
    pso_swiglu_ = makePso("swiglu_kernel_h4");
    pso_moe_router_ = makePso("moe_router_topk_h");
    pso_moe_sched_ = makePso("moe_count_and_schedule");
    pso_moe_gu_ = makePso("moe_grouped_gate_up_swiglu_h");
    pso_moe_down_ = makePso("moe_grouped_down_h");
    pso_moe_reduce_ = makePso("moe_reduce_add_h");
    pso_gather_rows_ = makePso("gather_rows_h");
    pso_lm_head_gemv_full_ = makePso("lm_head_unified_gemv_argmax_h");
    pso_lm_head_simd32_full_ = makePso("lm_head_sg_reg_32x64_argmax_h");
    pso_lm_head_simd64_full_ = makePso("lm_head_sg_reg_64x64_argmax_h");
    pso_lm_head_gemv_sl_ = makePso("shortlist_lm_head_q4_gemv_argmax_h");
    pso_lm_head_simd32_sl_ = makePso("lm_head_simd32x64_argmax_h");
    pso_argmax_s2_ = makePso("argmax_stage2");

    const std::string dir = resolveModelDir(modelDir);
    model_dir_ = dir;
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
      moe_is_q2_g16_ = (moe_hdr_.bits == 2 && (moe_hdr_.flags & 4u) != 0);
      const std::size_t bpb = (moe_hdr_.bits == 4) ? 32 : (moe_is_q2_g16_ ? 20 : 16);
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

    auto getSlice = [&](const std::string& name) -> const TensorSlice& {
      auto it = manifest_.tensors.find(name);
      if (it == manifest_.tensors.end()) throw std::runtime_error("Missing tensor in manifest: " + name);
      (void)mapped_.slicePtr(it->second, name);
      return it->second;
    };
    auto getOptSlice = [&](const std::string& name) -> const TensorSlice* {
      auto it = manifest_.tensors.find(name);
      if (it == manifest_.tensors.end()) return nullptr;
      (void)mapped_.slicePtr(it->second, name);
      return &it->second;
    };

    off_emb_q4_ = getSlice("emb_q4").offset;
    off_emb_s_ = getSlice("emb_scales").offset;
    const auto& sl_cos = getSlice("cos_cache");
    const auto& sl_sin = getSlice("sin_cache");
    const auto& sl_fln = getSlice("final_ln");
    const auto& sl_lm_q = getSlice("lm_head_q4");
    const auto& sl_lm_s = getSlice("lm_head_scales");
    off_lm_q4_ = sl_lm_q.offset;

    // 1) Collect FP32 -> FP16 misc conversions (norms, RoPE tables, biases, router, shortlist lm scales).
    struct Fp16CopyJob {
      const std::uint8_t* src = nullptr;
      std::size_t elems = 0;
      std::uint64_t dst_off = 0;
      bool already_fp16 = false;
    };
    std::vector<Fp16CopyJob> fp16_jobs;
    std::size_t fp16_misc_bytes = 0;
    auto allocFp16 = [&](const TensorSlice& ts) -> std::uint64_t {
      const bool is_f16 = (ts.dtype == "float16");
      const std::size_t elems = is_f16 ? (ts.length / sizeof(std::uint16_t)) : (ts.length / sizeof(float));
      const std::uint64_t off = fp16_misc_bytes;
      fp16_jobs.push_back(Fp16CopyJob{mapped_.data() + ts.offset, elems, off, is_f16});
      fp16_misc_bytes += alignUp256(elems * sizeof(std::uint16_t));
      return off;
    };

    off_cos_h_ = allocFp16(sl_cos);
    off_sin_h_ = allocFp16(sl_sin);
    off_final_ln_h_ = allocFp16(sl_fln);
    off_lm_s_h_ = allocFp16(sl_lm_s);

    // 2) Collect dense repack jobs (Q4/Q3/Q2/Q2G16 dense layers + full lm_head) into unified sg8x8 layout.
    struct RepackJob {
      DenseQuantKind kind;
      std::uint64_t src_q_off;
      std::uint64_t src_s_off;
      std::uint64_t dst_q_off;
      std::uint64_t dst_s_off;
      int N;
      int K;
      bool is_res_branch;
      bool fp16_sc;
    };
    std::vector<RepackJob> repack_jobs;
    std::size_t repack_q_bytes = 0;
    std::size_t repack_s_bytes = 0;
    float max_od_scale = 0.0f;
    const bool full_scale_scan = (mapped_.size() <= 16u * 1024u * 1024u);
    auto checkScales = [&](const TensorSlice& ts) {
      if (ts.dtype == "float16") {
        const auto* hp = reinterpret_cast<const std::uint16_t*>(mapped_.data() + ts.offset);
        const std::size_t n = ts.length / sizeof(std::uint16_t);
        const std::size_t stride = full_scale_scan ? 1 : std::max<std::size_t>(1, n / 256);
        for (std::size_t k = 0; k < n; k += stride) {
          __fp16 hv{};
          std::memcpy(&hv, hp + k, sizeof(std::uint16_t));
          max_od_scale = std::max(max_od_scale, std::fabs(static_cast<float>(hv)));
        }
      } else {
        const float* fp = reinterpret_cast<const float*>(mapped_.data() + ts.offset);
        const std::size_t n = ts.length / sizeof(float);
        const std::size_t stride = full_scale_scan ? 1 : std::max<std::size_t>(1, n / 256);
        for (std::size_t k = 0; k < n; k += stride) {
          max_od_scale = std::max(max_od_scale, std::fabs(fp[k]));
        }
      }
    };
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
    auto detectMatrix = [&](const std::string& pfx, const std::string& base,
                            int rows, int cols,
                            DenseQuantKind& out_kind, const TensorSlice*& out_q, const TensorSlice*& out_s) {
      std::string qname = pfx + base + "_q4";
      const TensorSlice* qs = getOptSlice(qname);
      if (!qs) { qname = pfx + base + "_q3"; qs = getOptSlice(qname); }
      if (!qs) { qname = pfx + base + "_q2g16"; qs = getOptSlice(qname); }
      if (!qs) { qname = pfx + base + "_q2_g16"; qs = getOptSlice(qname); }
      if (!qs) { qname = pfx + base + "_q2"; qs = getOptSlice(qname); }
      if (!qs) throw std::runtime_error("Missing matrix tensor for " + pfx + base);
      out_q = qs;
      out_s = &getSlice(pfx + base + "_scales");
      const int eff_rows = (rows > 0) ? rows : ((qs->dims.size() >= 1) ? static_cast<int>(qs->dims[0]) : 0);
      out_kind = detectDenseKind(qs, qname, eff_rows, cols);
    };
    auto allocRepack = [&](DenseQuantKind kind, std::uint64_t q_off, std::uint64_t s_off,
                           int N, int K, bool is_res_branch, bool fp16_sc) -> RepackedSlice {
      if ((K & 63) != 0) throw std::runtime_error("Repack requires K multiple of 64");
      const int n_rg8 = ((N + 63) / 64) * 8;
      const int nb = K / 64;
      const bool is_q2 = (kind == DenseQuantKind::Q2 || kind == DenseQuantKind::Q2G16);
      const std::size_t q_sz = alignUp256(static_cast<std::size_t>(n_rg8) * nb * 32 * (is_q2 ? 4 : 8));
      const std::size_t s_sz = alignUp256(static_cast<std::size_t>(n_rg8) * nb * (is_q2 ? 16 : 4) * 4);
      RepackedSlice rs{kind, repack_q_bytes, repack_s_bytes};
      repack_jobs.push_back(RepackJob{kind, q_off, s_off, rs.q_off, rs.sc_off, N, K, is_res_branch, fp16_sc});
      repack_q_bytes += q_sz;
      repack_s_bytes += s_sz;
      return rs;
    };

    const int H = cfg_.hiddenSize;
    const int q_dim = cfg_.numAttentionHeads * cfg_.headDim;
    const int kv_dim = cfg_.numKeyValueHeads * cfg_.headDim;
    const int qkv_dim = q_dim + 2 * kv_dim;

    lm_repacked_ = allocRepack(DenseQuantKind::Q4, sl_lm_q.offset, sl_lm_s.offset,
                               cfg_.vocabSize, H, false, sl_lm_s.dtype == "float16");

    max_inter_ = cfg_.intermediateSize;
    layers_.resize(cfg_.numHiddenLayers);
    ane_layer_refs_.resize(cfg_.numHiddenLayers);
    bool all_same_inter = true;
    bool all_ane_q4_fp32 = true;
    int first_inter = -1;
    for (int i = 0; i < cfg_.numHiddenLayers; ++i) {
      const std::string p = "l" + std::to_string(i) + "_";
      auto& ly = layers_[i];
      ly.ln1_h = allocFp16(getSlice(p + "ln1"));
      ly.ln2_h = allocFp16(getSlice(p + "ln2"));
      ly.qn_h = allocFp16(getSlice(p + "qn"));
      ly.kn_h = allocFp16(getSlice(p + "kn"));
      if (const TensorSlice* qb = getOptSlice(p + "qkv_bias")) {
        ly.has_qkv_bias = true;
        ly.qkv_bias_h = allocFp16(*qb);
      }

      DenseQuantKind qkv_k{}, o_k{}, gu_k{}, d_k{};
      const TensorSlice *qkv_q = nullptr, *qkv_s = nullptr;
      const TensorSlice *o_q = nullptr, *o_s = nullptr;
      const TensorSlice *gu_q = nullptr, *gu_s = nullptr;
      const TensorSlice *d_q = nullptr, *d_s = nullptr;
      detectMatrix(p, "qkv", qkv_dim, H, qkv_k, qkv_q, qkv_s);
      detectMatrix(p, "o", H, q_dim, o_k, o_q, o_s);
      detectMatrix(p, "gu", 0, H, gu_k, gu_q, gu_s);
      ly.inter = (gu_q->dims.size() >= 1 && gu_q->dims[0] >= 2) ? static_cast<int>(gu_q->dims[0] / 2) : cfg_.intermediateSize;
      detectMatrix(p, "d", H, ly.inter, d_k, d_q, d_s);
      checkScales(*o_s);
      checkScales(*d_s);
      max_inter_ = std::max(max_inter_, ly.inter);
      if (first_inter < 0) first_inter = ly.inter;
      else if (ly.inter != first_inter) all_same_inter = false;

      if (gu_k == DenseQuantKind::Q4 && d_k == DenseQuantKind::Q4 &&
          gu_s->dtype != "float16" && d_s->dtype != "float16") {
        ane_layer_refs_[i].gu_q4 = mapped_.data() + gu_q->offset;
        ane_layer_refs_[i].gu_scales = reinterpret_cast<const float*>(mapped_.data() + gu_s->offset);
        ane_layer_refs_[i].d_q4 = mapped_.data() + d_q->offset;
        ane_layer_refs_[i].d_scales = reinterpret_cast<const float*>(mapped_.data() + d_s->offset);
      } else {
        all_ane_q4_fp32 = false;
      }

      ly.qkv = allocRepack(qkv_k, qkv_q->offset, qkv_s->offset, qkv_dim, H, false, qkv_s->dtype == "float16");
      ly.o = allocRepack(o_k, o_q->offset, o_s->offset, H, q_dim, true, o_s->dtype == "float16");
      ly.gu = allocRepack(gu_k, gu_q->offset, gu_s->offset, 2 * ly.inter, H, false, gu_s->dtype == "float16");
      ly.d = allocRepack(d_k, d_q->offset, d_s->offset, H, ly.inter, true, d_s->dtype == "float16");

      if (has_moe_ && i >= cfg_.firstMoeLayer &&
          static_cast<std::uint32_t>(i) < moe_hdr_.numLayers && moe_hdr_.layerOffsets[i] != 0) {
        if (const TensorSlice* rw = getOptSlice(p + "router_w")) {
          ly.is_moe = true;
          ly.router_w_h = allocFp16(*rw);
          if (const TensorSlice* rb = getOptSlice(p + "router_bias")) {
            ly.has_router_bias = true;
            ly.router_bias_h = allocFp16(*rb);
          }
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

    fp16_misc_buf_ = [device_ newBufferWithLength:std::max<std::size_t>(fp16_misc_bytes, 256)
                                          options:MTLResourceStorageModeShared];
    auto* misc_base = static_cast<std::uint8_t*>([fp16_misc_buf_ contents]);
    for (const auto& j : fp16_jobs) {
      auto* dst = reinterpret_cast<std::uint16_t*>(misc_base + j.dst_off);
      if (j.already_fp16) {
        std::memcpy(dst, j.src, j.elems * sizeof(std::uint16_t));
      } else {
        const auto* src_f = reinterpret_cast<const float*>(j.src);
        for (std::size_t k = 0; k < j.elems; ++k) {
          const __fp16 hv = static_cast<__fp16>(src_f[k]);
          std::memcpy(dst + k, &hv, sizeof(std::uint16_t));
        }
      }
    }

    repacked_q4_buf_ = [device_ newBufferWithLength:repack_q_bytes options:MTLResourceStorageModeShared];
    repacked_sc2_buf_ = [device_ newBufferWithLength:repack_s_bytes options:MTLResourceStorageModeShared];
    if (!repacked_q4_buf_ || !repacked_sc2_buf_) {
      throw std::runtime_error("Metal out of memory allocating repacked weight buffers");
    }

    if (max_od_scale > 0.5f) {
      float pow2 = 256.0f;
      while (pow2 < max_od_scale * 256.0f) pow2 *= 2.0f;
      residual_inv_scale_ = 1.0f / pow2;
    }

    @autoreleasepool {
      id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      for (const auto& rj : repack_jobs) {
        const float sc_mult = rj.is_res_branch ? residual_inv_scale_ : 1.0f;
        const int fp16_flag = rj.fp16_sc ? 1 : 0;
        const int n_rg8_pad = ((rj.N + 63) / 64) * 8;
        if (rj.kind == DenseQuantKind::Q2 || rj.kind == DenseQuantKind::Q2G16) {
          const int is_g16 = (rj.kind == DenseQuantKind::Q2G16) ? 1 : 0;
          [enc setComputePipelineState:pso_repack_q2g16_];
          [enc setBuffer:weights_buf_ offset:rj.src_q_off atIndex:0];
          [enc setBuffer:weights_buf_ offset:rj.src_s_off atIndex:1];
          [enc setBuffer:repacked_q4_buf_ offset:rj.dst_q_off atIndex:2];
          [enc setBuffer:repacked_sc2_buf_ offset:rj.dst_s_off atIndex:3];
          [enc setBytes:&rj.N length:sizeof(int) atIndex:4];
          [enc setBytes:&rj.K length:sizeof(int) atIndex:5];
          [enc setBytes:&sc_mult length:sizeof(float) atIndex:6];
          [enc setBytes:&is_g16 length:sizeof(int) atIndex:7];
          [enc setBytes:&fp16_flag length:sizeof(int) atIndex:8];
        } else {
          [enc setComputePipelineState:(rj.kind == DenseQuantKind::Q3 ? pso_repack_q3_ : pso_repack_)];
          [enc setBuffer:weights_buf_ offset:rj.src_q_off atIndex:0];
          [enc setBuffer:weights_buf_ offset:rj.src_s_off atIndex:1];
          [enc setBuffer:repacked_q4_buf_ offset:rj.dst_q_off atIndex:2];
          [enc setBuffer:repacked_sc2_buf_ offset:rj.dst_s_off atIndex:3];
          [enc setBytes:&rj.N length:sizeof(int) atIndex:4];
          [enc setBytes:&rj.K length:sizeof(int) atIndex:5];
          [enc setBytes:&sc_mult length:sizeof(float) atIndex:6];
          [enc setBytes:&fp16_flag length:sizeof(int) atIndex:7];
        }
        [enc dispatchThreadgroups:MTLSizeMake(n_rg8_pad, rj.K / 64, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      }
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      if ([cmd status] != MTLCommandBufferStatusCompleted) {
        throw std::runtime_error("Metal init repack failed");
      }
    }

    // CoreML 16-Core ANE Hybrid FFN/Prefill offload (lazy-initialized on first M >= 48 dense pass; MTRAN_METAL_ANE=0 disables).
    const char* ane_env = std::getenv("MTRAN_METAL_ANE");
    const bool ane_disabled = (ane_env && std::strcmp(ane_env, "0") == 0);
    ane_eligible_ = !ane_disabled && !has_moe_ && all_same_inter && all_ane_q4_fp32 &&
                    cfg_.numHiddenLayers > 0 && (H & 63) == 0 && (first_inter > 0) && ((first_inter & 63) == 0) &&
                    mtran::hy_mt3::ane::probeAneDevice().available;
    if (ane_env && std::strcmp(ane_env, "1") == 0 && ane_eligible_) {
      (void)ensureAneBank();
    }

    // INT8 per-head-token KV cache (halves KV memory & doubles GQA KV BW; MTRAN_METAL_KV_INT8=0 uses FP16).
    const char* kv8_env = std::getenv("MTRAN_METAL_KV_INT8");
    use_kv_int8_ = !(kv8_env && std::strcmp(kv8_env, "0") == 0);

    max_seq_ = std::min(std::max(cfg_.maxPositionEmbeddings, 2048), 8192);
    dummy_buf_ = [device_ newBufferWithLength:256 options:MTLResourceStorageModeShared];
    dec_state_buf_ = [device_ newBufferWithLength:sizeof(GpuDecodeStateHost) options:MTLResourceStorageModeShared];
    batch_state_buf_ = [device_ newBufferWithLength:sizeof(GpuBatchStateHost) options:MTLResourceStorageModeShared];
    std::memset([dec_state_buf_ contents], 0, sizeof(GpuDecodeStateHost));
    std::memset([batch_state_buf_ contents], 0, sizeof(GpuBatchStateHost));
    ensureKvSlots(1, 256);
    ensurePenBitsSlots(1);
    ensureScratch(16, 16);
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

    bool any_draft = false;
    for (std::size_t i = 0; i < B; ++i) {
      if (!req.items[i].draftIds.empty()) { any_draft = true; break; }
    }

    SpecJudgeVerifier verifier;
    verifier.init(B, req.specJudgeMargin, req.specJudgeStrictMargin, req.specJudgeUncertainMargin, req.specFullPassAccept);
    const bool track_item_probs = req.returnProbStats || (out_item_min_probs != nullptr) || (out_item_mean_probs != nullptr);
    const bool judge_enabled = any_draft && verifier.enabled();
    const bool need_probs = (any_draft && verifier.needsProbs()) || track_item_probs;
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
    const std::size_t adaptive_k = (B > (any_draft ? 16u : 7u)) ? 0
        : (B >= 9 ? std::min<std::size_t>(req.specDraftLen, 8)
                  : (B >= 4 ? std::min<std::size_t>(req.specDraftLen, any_draft ? 16 : 4)
                            : std::min<std::size_t>(req.specDraftLen, 64)));
    const std::size_t spec_k_max = std::min<std::size_t>(adaptive_k, 32);
    int max_local_seq = 0;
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
                      dummy_buf_, dummy_buf_, dummy_buf_, dummy_buf_, 0,
                      nullptr, nullptr, nullptr, nullptr);
        forward_calls++;

        MetalPrefixEntry entry;
        entry.hash = h;
        entry.prefixIds = eff_prefixes[i];
        entry.plen = plen;
        const std::size_t kv_elem_bytes = use_kv_int8_ ? sizeof(std::int8_t) : sizeof(std::uint16_t);
        const std::size_t kv_bytes = static_cast<std::size_t>(cfg_.numHiddenLayers) * cfg_.numKeyValueHeads * plen * cfg_.headDim * kv_elem_bytes;
        entry.k_buf = [device_ newBufferWithLength:kv_bytes options:MTLResourceStorageModeShared];
        entry.v_buf = [device_ newBufferWithLength:kv_bytes options:MTLResourceStorageModeShared];
        auto* ek = static_cast<std::uint8_t*>([entry.k_buf contents]);
        auto* ev = static_cast<std::uint8_t*>([entry.v_buf contents]);
        const std::size_t tok_bytes = static_cast<std::size_t>(cfg_.headDim) * kv_elem_bytes;
        for (int l = 0; l < cfg_.numHiddenLayers; ++l) {
          const auto* sk = static_cast<const std::uint8_t*>([k_caches_[l] contents]);
          const auto* sv = static_cast<const std::uint8_t*>([v_caches_[l] contents]);
          for (int kvh = 0; kvh < cfg_.numKeyValueHeads; ++kvh) {
            const std::size_t src_off = static_cast<std::size_t>(kvh) * kv_seq_cap_ * tok_bytes;
            const std::size_t dst_off = (static_cast<std::size_t>(l) * cfg_.numKeyValueHeads + kvh) * plen * tok_bytes;
            std::memcpy(ek + dst_off, sk + src_off, static_cast<std::size_t>(plen) * tok_bytes);
            std::memcpy(ev + dst_off, sv + src_off, static_cast<std::size_t>(plen) * tok_bytes);
          }
        }
        if (use_kv_int8_) {
          const std::size_t sc_bytes = static_cast<std::size_t>(cfg_.numHiddenLayers) * cfg_.numKeyValueHeads * plen * sizeof(std::uint16_t);
          entry.ks_buf = [device_ newBufferWithLength:sc_bytes options:MTLResourceStorageModeShared];
          entry.vs_buf = [device_ newBufferWithLength:sc_bytes options:MTLResourceStorageModeShared];
          auto* eks = static_cast<std::uint16_t*>([entry.ks_buf contents]);
          auto* evs = static_cast<std::uint16_t*>([entry.vs_buf contents]);
          for (int l = 0; l < cfg_.numHiddenLayers; ++l) {
            const auto* sks = static_cast<const std::uint16_t*>([k_scales_[l] contents]);
            const auto* svs = static_cast<const std::uint16_t*>([v_scales_[l] contents]);
            for (int kvh = 0; kvh < cfg_.numKeyValueHeads; ++kvh) {
              const std::size_t src_off = static_cast<std::size_t>(kvh) * kv_seq_cap_;
              const std::size_t dst_off = (static_cast<std::size_t>(l) * cfg_.numKeyValueHeads + kvh) * plen;
              std::memcpy(eks + dst_off, sks + src_off, static_cast<std::size_t>(plen) * sizeof(std::uint16_t));
              std::memcpy(evs + dst_off, svs + src_off, static_cast<std::size_t>(plen) * sizeof(std::uint16_t));
            }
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

    id<MTLBuffer> active_pref_k = dummy_buf_;
    id<MTLBuffer> active_pref_v = dummy_buf_;
    id<MTLBuffer> active_pref_ks = dummy_buf_;
    id<MTLBuffer> active_pref_vs = dummy_buf_;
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
          if (use_kv_int8_ && slot_entries[0]->ks_buf) {
            active_pref_ks = slot_entries[0]->ks_buf;
            active_pref_vs = slot_entries[0]->vs_buf;
          }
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
        const std::size_t kv_elem_bytes = use_kv_int8_ ? sizeof(std::int8_t) : sizeof(std::uint16_t);
        const std::size_t pack_bytes = std::max<std::size_t>(1, total_pref_toks) * cfg_.numHiddenLayers * cfg_.numKeyValueHeads * cfg_.headDim * kv_elem_bytes;
        const std::size_t pack_sc_bytes = std::max<std::size_t>(1, total_pref_toks) * cfg_.numHiddenLayers * cfg_.numKeyValueHeads * sizeof(std::uint16_t);
        ensureBatchPrefCap(pack_bytes, use_kv_int8_ ? pack_sc_bytes : 0, B);
        auto* bk = static_cast<std::uint8_t*>([batch_pref_k_buf_ contents]);
        auto* bv = static_cast<std::uint8_t*>([batch_pref_v_buf_ contents]);
        const std::size_t layer_kv_bytes = static_cast<std::size_t>(cfg_.numHiddenLayers) * cfg_.numKeyValueHeads * cfg_.headDim * kv_elem_bytes;
        for (const auto& kv : uniq_tok_off) {
          const MetalPrefixEntry* e = kv.first;
          const std::size_t off_bytes = static_cast<std::size_t>(kv.second) * layer_kv_bytes;
          const std::size_t copy_bytes = static_cast<std::size_t>(e->plen) * layer_kv_bytes;
          std::memcpy(bk + off_bytes, [e->k_buf contents], copy_bytes);
          std::memcpy(bv + off_bytes, [e->v_buf contents], copy_bytes);
        }
        if (use_kv_int8_) {
          auto* bks = static_cast<std::uint16_t*>([batch_pref_ks_buf_ contents]);
          auto* bvs = static_cast<std::uint16_t*>([batch_pref_vs_buf_ contents]);
          const std::size_t layer_sc_stride = static_cast<std::size_t>(cfg_.numHiddenLayers) * cfg_.numKeyValueHeads;
          for (const auto& kv : uniq_tok_off) {
            const MetalPrefixEntry* e = kv.first;
            const std::size_t off_elems = static_cast<std::size_t>(kv.second) * layer_sc_stride;
            const std::size_t copy_bytes = static_cast<std::size_t>(e->plen) * layer_sc_stride * sizeof(std::uint16_t);
            std::memcpy(bks + off_elems, [e->ks_buf contents], copy_bytes);
            std::memcpy(bvs + off_elems, [e->vs_buf contents], copy_bytes);
          }
          active_pref_ks = batch_pref_ks_buf_;
          active_pref_vs = batch_pref_vs_buf_;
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
        pre_draft_checks.push_back((j < d_len && judge_enabled)
                                       ? static_cast<std::int32_t>(req.items[s].draftIds[j])
                                       : -1);
      }
    }

    const int M_pre_lm = static_cast<int>(pack_lm_idx.size());
    std::vector<std::int32_t> pre_preds(M_pre_lm, 0);
    std::vector<float> pre_pred_logits(M_pre_lm, 0.0f);
    std::vector<float> pre_draft_logits(M_pre_lm, -INFINITY);
    std::vector<float> pre_max_probs(M_pre_lm, 1.0f);

    forwardTokens(pack_toks.data(), pack_pos.data(), pack_slots.data(), pack_wpos.data(), static_cast<int>(pack_toks.size()),
                  pack_lm_idx.data(), pack_lm_slots.data(), pre_lm_sl_buf.data(), pre_lm_sl_cnt.data(), pre_lm_has_sl.data(),
                  extra_pen_ids.data(), ex_offs.data(), ex_cnts.data(),
                  judge_enabled ? pre_draft_checks.data() : nullptr,
                  M_pre_lm, req.repetitionPenalty, moe_thresh, moe_min_k,
                  active_pref_k, active_pref_v, active_pref_ks, active_pref_vs, shared_pref_len,
                  pre_preds.data(),
                  judge_enabled ? pre_pred_logits.data() : nullptr,
                  judge_enabled ? pre_draft_logits.data() : nullptr,
                  need_probs ? pre_max_probs.data() : nullptr);
    forward_calls++;

    std::vector<DraftSubsequenceMatcher> matchers(B);
    for (std::size_t s = 0; s < B; ++s) {
      if (!req.items[s].draftIds.empty()) matchers[s].reset(req.items[s].draftIds);
    }

    std::vector<std::int32_t> cur_toks(B, 0);
    std::vector<bool> slot_done(B, false);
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
        const bool ok = verifier.verify(
            s, true, pre_preds[lm0 + j], d_tok,
            judge_enabled ? pre_pred_logits[lm0 + j] : 0.0f,
            judge_enabled ? pre_draft_logits[lm0 + j] : -INFINITY,
            need_probs ? pre_max_probs[lm0 + j] : 1.0f);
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
        emitToken(s, dt, need_probs ? pre_max_probs[lm0 + j] : 1.0f);
      }
      accepted_drafts += static_cast<std::uint32_t>(accepted);
      if (accepted > 0) matchers[s].advance(static_cast<std::size_t>(accepted));
      if (full_pass_accept && accepted == d_len && d_len > 0 &&
          static_cast<std::size_t>(d_len) == req.items[s].draftIds.size()) {
        slot_done[s] = true;
      }
      cur_toks[s] = (hit_stop || slot_done[s]) ? req.eosTokenId : bonus_tok;
      cur_probs[s] = (hit_stop || slot_done[s]) ? 1.0f : (need_probs ? pre_max_probs[lm0 + accepted] : 1.0f);
    }

    const auto t_prefill = std::chrono::steady_clock::now();
    prefill_ms = std::chrono::duration<float, std::milli>(t_prefill - t0).count();

    // 3) Multi-step B=1 fast path (8 steps per MTLCommandBuffer when no external draft and no prob tracking).
    if (B == 1 && req.items[0].draftIds.empty() && req.items[0].maxNewTokens > 0 && !judge_enabled && !track_item_probs) {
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
                        active_pref_k, active_pref_v, active_pref_ks, active_pref_vs, shared_pref_len,
                        snext.data(), nullptr, nullptr, nullptr);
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
          const int steps = static_cast<int>(std::min<std::size_t>(8, rem));
          const int produced = forwardMultiStepB1(cur_tok, past_len, steps, req.eosTokenId, req.stopIds,
                                                  item_sl_buf[0], item_has_sl[0], item_sl_cnt[0],
                                                  req.repetitionPenalty, moe_thresh, moe_min_k,
                                                  active_pref_k, active_pref_v, active_pref_ks, active_pref_vs, shared_pref_len);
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

    // 4) General Active-Slot Batched Speculative Decode + Zero-Sync Multi-Step Batch Fast Path.
    std::vector<std::size_t> active_slots;
    active_slots.reserve(B);
    for (std::size_t s = 0; s < B; ++s) {
      if (!slot_done[s] && !is_stop(cur_toks[s]) && batch_out[s].size() < req.items[s].maxNewTokens) active_slots.push_back(s);
    }

    std::vector<std::vector<std::int32_t>> slot_drafts(B);
    std::vector<bool> slot_from_bergamot(B, false);
    std::vector<int> slot_off(B, 0);
    std::vector<int> slot_len(B, 0);
    std::vector<std::int32_t> step_toks, step_pos, step_next, step_draft_checks;
    std::vector<float> step_next_logits, step_draft_logits, step_max_probs;
    std::vector<int> step_slots, step_wpos, step_lm_idx, step_lm_slots, step_ex_offs, step_ex_cnts;
    std::vector<id<MTLBuffer>> step_lm_sl_buf;
    std::vector<int> step_lm_sl_cnt;
    std::vector<std::uint8_t> step_lm_has_sl;

    while (!active_slots.empty()) {
      const std::size_t cur_active = active_slots.size();
      bool active_has_rem_draft = false;
      for (std::size_t s : active_slots) {
        if (!matchers[s].empty() && (!req.oneShotDraftPrefill || matchers[s].remaining() > 8)) {
          active_has_rem_draft = true;
          break;
        }
      }
      const std::size_t cur_k_cap = (cur_active > (active_has_rem_draft ? 16u : 7u)) ? 0
                                  : (cur_active >= 4 ? std::min<std::size_t>(req.specDraftLen, 4)
                                                     : std::min<std::size_t>(req.specDraftLen, 32));

      // Zero-sync batch multi-step fast path when cur_k_cap == 0, all active slots share the same shortlist, and !track_item_probs!
      if (cur_k_cap == 0 && cur_active >= 2 && cur_active <= 256 && !track_item_probs) {
        bool all_same_sl = true;
        const id<MTLBuffer> c_sl_buf = item_sl_buf[active_slots[0]];
        const int c_sl_cnt = item_sl_cnt[active_slots[0]];
        const bool c_has_sl = (item_has_sl[active_slots[0]] != 0);
        for (std::size_t i = 1; i < cur_active; ++i) {
          const std::size_t s = active_slots[i];
          if (item_sl_buf[s] != c_sl_buf || item_sl_cnt[s] != c_sl_cnt || (item_has_sl[s] != 0) != c_has_sl) {
            all_same_sl = false;
            break;
          }
        }
        if (all_same_sl) {
          // Emit current cur_toks[s] first, collect remaining active slots.
          std::vector<std::size_t> rem_slots;
          rem_slots.reserve(cur_active);
          int min_rem = 1000000;
          int max_rem = 0;
          for (std::size_t s : active_slots) {
            batch_out[s].push_back(cur_toks[s]);
            if (batch_out[s].size() < req.items[s].maxNewTokens) {
              const int r = static_cast<int>(req.items[s].maxNewTokens - batch_out[s].size());
              min_rem = std::min(min_rem, r);
              max_rem = std::max(max_rem, r);
              rem_slots.push_back(s);
            }
          }
          if (rem_slots.empty()) break;

          // Adaptive batch multi-step chunk size avoids speculative waste on heterogeneous early-EOS batches.
          if (max_rem >= 2) {
            const int curB_rem = static_cast<int>(rem_slots.size());
            const int step_cap = (curB_rem <= 4) ? 8 : ((curB_rem <= 16) ? 4 : 2);
            const int chunk_steps = std::min(step_cap, max_rem);
            const int produced = forwardMultiStepBatch(
                rem_slots, cur_toks, past_lens, batch_out, req.items, chunk_steps,
                req.eosTokenId, req.stopIds, c_sl_buf, c_has_sl, c_sl_cnt,
                req.repetitionPenalty, moe_thresh, moe_min_k,
                active_pref_k, active_pref_v, active_pref_ks, active_pref_vs, shared_pref_len);
            forward_calls += static_cast<std::uint32_t>(produced);
            const auto* bst_host = static_cast<const GpuBatchStateHost*>([batch_state_buf_ contents]);
            const int curB = static_cast<int>(rem_slots.size());
            active_slots.clear();
            for (int i = 0; i < curB; ++i) {
              const std::size_t s = rem_slots[i];
              bool stopped_i = false;
              for (int st_i = 0; st_i < produced - 1; ++st_i) {
                const std::int32_t tk = bst_host->out_tokens[st_i * curB + i];
                if (is_stop(tk) || batch_out[s].size() >= req.items[s].maxNewTokens) {
                  stopped_i = true;
                  break;
                }
                batch_out[s].push_back(tk);
                if (!req.items[s].draftIds.empty()) {
                  const bool has_prev = batch_out[s].size() >= 2;
                  const std::int32_t pv = has_prev ? batch_out[s][batch_out[s].size() - 2] : 0;
                  matchers[s].observeNoDraft(pv, has_prev, tk);
                }
              }
              if (!stopped_i && produced > 0) {
                const std::int32_t last_tk = bst_host->out_tokens[(produced - 1) * curB + i];
                cur_toks[s] = last_tk;
                past_lens[s] = bst_host->slot_past_len[i];
                if (!is_stop(last_tk) && batch_out[s].size() < req.items[s].maxNewTokens) {
                  active_slots.push_back(s);
                }
              }
            }
            continue;
          }
          // Fall through to single-step below if max_rem == 1 (already pushed cur_toks[s], undo? simpler: handle rem_slots!)
          active_slots = std::move(rem_slots);
          step_toks.clear(); step_pos.clear(); step_slots.clear(); step_wpos.clear();
          step_lm_idx.clear(); step_lm_slots.clear(); step_ex_offs.clear(); step_ex_cnts.clear();
          step_lm_sl_buf.clear(); step_lm_sl_cnt.clear(); step_lm_has_sl.clear();
          for (std::size_t s : active_slots) {
            const int off = static_cast<int>(step_toks.size());
            step_toks.push_back(cur_toks[s]);
            step_pos.push_back(past_lens[s]);
            step_slots.push_back(static_cast<int>(s));
            step_wpos.push_back(past_lens[s]);
            step_lm_idx.push_back(off);
            step_lm_slots.push_back(static_cast<int>(s));
            step_lm_sl_buf.push_back(item_sl_buf[s]);
            step_lm_sl_cnt.push_back(item_sl_cnt[s]);
            step_lm_has_sl.push_back(item_has_sl[s]);
            step_ex_offs.push_back(off);
            step_ex_cnts.push_back(1);
          }
          const int M_step = static_cast<int>(step_toks.size());
          step_next.resize(M_step);
          forwardTokens(step_toks.data(), step_pos.data(), step_slots.data(), step_wpos.data(), M_step,
                        step_lm_idx.data(), step_lm_slots.data(), step_lm_sl_buf.data(), step_lm_sl_cnt.data(), step_lm_has_sl.data(),
                        step_toks.data(), step_ex_offs.data(), step_ex_cnts.data(), nullptr,
                        M_step, req.repetitionPenalty, moe_thresh, moe_min_k,
                        active_pref_k, active_pref_v, active_pref_ks, active_pref_vs, shared_pref_len,
                        step_next.data(), nullptr, nullptr, nullptr);
          forward_calls++;
          std::vector<std::size_t> next_active;
          for (int i = 0; i < M_step; ++i) {
            const std::size_t s = active_slots[i];
            past_lens[s] += 1;
            if (do_rep) {
              const std::int32_t tk = step_toks[i];
              if (tk >= 0 && tk < cfg_.vocabSize) pen_host[s * static_cast<std::size_t>(pen_words_per_slot_) + (tk >> 5)] |= (1u << (tk & 31));
            }
            cur_toks[s] = step_next[i];
            if (!is_stop(cur_toks[s]) && batch_out[s].size() < req.items[s].maxNewTokens) next_active.push_back(s);
          }
          active_slots = std::move(next_active);
          continue;
        }
      }

      step_toks.clear(); step_pos.clear(); step_slots.clear(); step_wpos.clear();
      step_lm_idx.clear(); step_lm_slots.clear(); step_ex_offs.clear(); step_ex_cnts.clear();
      step_lm_sl_buf.clear(); step_lm_sl_cnt.clear(); step_lm_has_sl.clear(); step_draft_checks.clear();

      std::vector<std::size_t> run_slots;
      run_slots.reserve(cur_active);
      for (std::size_t s : active_slots) {
        emitToken(s, cur_toks[s], cur_probs[s]);
        if (batch_out[s].size() >= req.items[s].maxNewTokens) continue;
        run_slots.push_back(s);

        const std::size_t rem = req.items[s].maxNewTokens - batch_out[s].size();
        const std::size_t k_budget = std::min(cur_k_cap, rem);
        slot_drafts[s].clear();
        slot_from_bergamot[s] = false;
        if (!req.items[s].draftIds.empty()) {
          const bool has_prev = batch_out[s].size() >= 2;
          const std::int32_t prev_tok = has_prev ? batch_out[s][batch_out[s].size() - 2] : 0;
          const bool allow_skip1 = (judge_enabled && cur_active <= 2 && rem >= 4);
          if (k_budget > 0) {
            slot_from_bergamot[s] = matchers[s].propose(prev_tok, has_prev, cur_toks[s], k_budget, is_stop, slot_drafts[s], allow_skip1);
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
          step_draft_checks.push_back((i < K && judge_enabled && slot_from_bergamot[s]) ? slot_drafts[s][i] : -1);
        }
      }

      step_next.resize(M_step);
      step_next_logits.resize(M_step);
      step_draft_logits.assign(M_step, -INFINITY);
      step_max_probs.assign(M_step, 1.0f);
      forwardTokens(step_toks.data(), step_pos.data(), step_slots.data(), step_wpos.data(), M_step,
                    step_lm_idx.data(), step_lm_slots.data(), step_lm_sl_buf.data(), step_lm_sl_cnt.data(), step_lm_has_sl.data(),
                    step_toks.data(), step_ex_offs.data(), step_ex_cnts.data(),
                    judge_enabled ? step_draft_checks.data() : nullptr,
                    M_step, req.repetitionPenalty, moe_thresh, moe_min_k,
                    active_pref_k, active_pref_v, active_pref_ks, active_pref_vs, shared_pref_len,
                    step_next.data(),
                    judge_enabled ? step_next_logits.data() : nullptr,
                    judge_enabled ? step_draft_logits.data() : nullptr,
                    need_probs ? step_max_probs.data() : nullptr);
      forward_calls++;

      active_slots.clear();
      for (std::size_t s : run_slots) {
        const int off = slot_off[s];
        const int K = static_cast<int>(slot_drafts[s].size());
        int accepted = 0;
        std::int32_t bonus_tok = step_next[off];
        for (int i = 0; i < K; ++i) {
          const bool ok = verifier.verify(
              s, slot_from_bergamot[s], step_next[off + i], slot_drafts[s][i],
              judge_enabled ? step_next_logits[off + i] : 0.0f,
              judge_enabled ? step_draft_logits[off + i] : -INFINITY,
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
          std::uint32_t* pf = pen_host + s * static_cast<std::size_t>(pen_words_per_slot_);
          for (int i = 0; i < 1 + accepted; ++i) {
            const std::int32_t tok = step_toks[off + i];
            if (tok >= 0 && tok < cfg_.vocabSize) pf[tok >> 5] |= (1u << (tok & 31));
          }
        }
        for (int i = 0; i < accepted; ++i) {
          emitToken(s, slot_drafts[s][i], need_probs ? step_max_probs[off + i] : 1.0f);
        }
        accepted_drafts += static_cast<std::uint32_t>(accepted);
        if (slot_from_bergamot[s]) matchers[s].advance(static_cast<std::size_t>(accepted));
        cur_toks[s] = bonus_tok;
        cur_probs[s] = need_probs ? step_max_probs[off + accepted] : 1.0f;
        if (!is_stop(bonus_tok) && batch_out[s].size() < req.items[s].maxNewTokens) active_slots.push_back(s);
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

  void ensureBatchPrefCap(std::size_t bytes, std::size_t sc_bytes, std::size_t slots) {
    if (bytes > batch_pref_bytes_cap_) {
      batch_pref_k_buf_ = [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
      batch_pref_v_buf_ = [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
      batch_pref_bytes_cap_ = bytes;
    }
    if (sc_bytes > batch_pref_sc_bytes_cap_) {
      batch_pref_ks_buf_ = [device_ newBufferWithLength:sc_bytes options:MTLResourceStorageModeShared];
      batch_pref_vs_buf_ = [device_ newBufferWithLength:sc_bytes options:MTLResourceStorageModeShared];
      batch_pref_sc_bytes_cap_ = sc_bytes;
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
    const std::size_t kv_elem_bytes = use_kv_int8_ ? sizeof(std::int8_t) : sizeof(std::uint16_t);
    const std::size_t new_bytes = new_slots * static_cast<std::size_t>(cfg_.numKeyValueHeads) * new_seq * cfg_.headDim * kv_elem_bytes;
    const std::size_t new_sc_bytes = new_slots * static_cast<std::size_t>(cfg_.numKeyValueHeads) * new_seq * sizeof(std::uint16_t);
    if (k_caches_.empty()) {
      k_caches_.resize(L);
      v_caches_.resize(L);
      k_scales_.resize(L, nil);
      v_scales_.resize(L, nil);
    }
    for (int l = 0; l < L; ++l) {
      k_caches_[l] = [device_ newBufferWithLength:new_bytes options:MTLResourceStorageModeShared];
      v_caches_[l] = [device_ newBufferWithLength:new_bytes options:MTLResourceStorageModeShared];
      if (!k_caches_[l] || !v_caches_[l]) throw std::runtime_error("Metal out of memory allocating KV cache");
      if (use_kv_int8_) {
        k_scales_[l] = [device_ newBufferWithLength:new_sc_bytes options:MTLResourceStorageModeShared];
        v_scales_[l] = [device_ newBufferWithLength:new_sc_bytes options:MTLResourceStorageModeShared];
        if (!k_scales_[l] || !v_scales_[l]) throw std::runtime_error("Metal out of memory allocating INT8 KV scales");
      } else {
        k_scales_[l] = dummy_buf_;
        v_scales_[l] = dummy_buf_;
      }
    }
    if (new_slots > batch_pref_slots_cap_) {
      ensureBatchPrefCap(std::max<std::size_t>(batch_pref_bytes_cap_, 4096),
                         use_kv_int8_ ? std::max<std::size_t>(batch_pref_sc_bytes_cap_, 512) : 0,
                         new_slots);
    }
    kv_slot_cap_ = new_slots;
    kv_seq_cap_ = new_seq;
  }

  bool ensureAneBank() {
    if (!ane_eligible_) return false;
    if (ane_init_attempted_) return ane_bank_.isReady();
    ane_init_attempted_ = true;

    std::string cache_root;
    if (const char* env_dir = std::getenv("MTRAN_ANE_CACHE_DIR")) {
      cache_root = env_dir;
    } else {
      cache_root = model_dir_ + "/.ane_cache";
      std::error_code ec;
      std::filesystem::create_directories(cache_root, ec);
      if (ec) {
        const char* home = std::getenv("HOME");
        cache_root = home ? (std::string(home) + "/.cache/mtran-ane") : "";
      }
    }
    if (cache_root.empty()) return false;

    const std::string sub_dir = cache_root + "/ane_ffn_v1_H" + std::to_string(cfg_.hiddenSize) +
                                "_I" + std::to_string(max_inter_) + "_L" + std::to_string(cfg_.numHiddenLayers);
    std::string aerr;
    if (!ane_bank_.init(sub_dir, cfg_.numHiddenLayers, cfg_.hiddenSize, max_inter_, ane_layer_refs_, aerr)) {
      return false;
    }
    for (int b = 0; b < 2; ++b) {
      ane_views_[b] = ane_bank_.surfaceView(b);
      if (!ane_views_[b].inPtr || !ane_views_[b].outPtr || ane_views_[b].allocBytes == 0) return false;
      ane_in_buf_[b] = [device_ newBufferWithBytesNoCopy:ane_views_[b].inPtr
                                                  length:ane_views_[b].allocBytes
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
      ane_out_buf_[b] = [device_ newBufferWithBytesNoCopy:ane_views_[b].outPtr
                                                   length:ane_views_[b].allocBytes
                                                  options:MTLResourceStorageModeShared
                                              deallocator:nil];
      if (!ane_in_buf_[b] || !ane_out_buf_[b]) return false;
    }
    use_ane_ffn_ = true;
    return true;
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
      // All activations in FP16 (half)!
      hidden_buf_ = mk(new_s * H * sizeof(std::uint16_t));
      normed_buf_ = mk(new_s * H * sizeof(std::uint16_t));
      qkv_buf_ = mk(new_s * (q_dim + 2 * kv_dim) * sizeof(std::uint16_t));
      q_buf_ = mk(new_s * q_dim * sizeof(std::uint16_t));
      attn_buf_ = mk(new_s * q_dim * sizeof(std::uint16_t));
      split_m_buf_ = mk(new_s * cfg_.numAttentionHeads * max_splits * sizeof(float));
      split_l_buf_ = mk(new_s * cfg_.numAttentionHeads * max_splits * sizeof(float));
      split_o_buf_ = mk(new_s * cfg_.numAttentionHeads * max_splits * cfg_.headDim * sizeof(float));
      branch_buf_ = mk(new_s * H * sizeof(std::uint16_t));
      gu_buf_ = mk(new_s * 2 * max_inter_ * sizeof(std::uint16_t));
      act_buf_ = mk(new_s * max_inter_ * sizeof(std::uint16_t));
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
        moe_down_buf_ = mk(static_cast<std::size_t>(max_assign) * H * sizeof(std::uint16_t));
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
      lm_hidden_buf_ = mk(new_lm * cfg_.hiddenSize * sizeof(std::uint16_t));
      next_tokens_buf_ = mk(new_lm * sizeof(std::int32_t));
      next_logits_buf_ = mk(new_lm * sizeof(float));
      next_max_probs_buf_ = mk(new_lm * sizeof(float));
      draft_check_toks_buf_ = mk(new_lm * sizeof(std::int32_t));
      draft_logits_buf_ = mk(new_lm * sizeof(float));
      argmax_vals_buf_ = mk(new_lm * max_n_chunks * sizeof(float));
      argmax_idx_buf_ = mk(new_lm * max_n_chunks * sizeof(int));
      argmax_sums_buf_ = mk(new_lm * max_n_chunks * sizeof(float));
      scratch_lm_ = new_lm;
    }
  }

  StepParamsHost makeBaseParams(
      int M, int M_lm, bool has_shortlist, int count, float rep_penalty,
      float moe_thresh, int moe_min_k, int shared_pref_len, int num_splits,
      int multi_step, int batch_multi_step, bool has_slot_arrays, bool has_judge, bool has_probs = false) {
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
    if (!has_shortlist) {
      sp.argmax_chunks = (count + 63) / 64;
    } else {
      sp.argmax_chunks = (M_lm == 1) ? ((count + 15) / 16) : ((count + 63) / 64);
    }
    sp.multi_step = multi_step;
    sp.batch_multi_step = batch_multi_step;
    sp.M_lm = M_lm;
    sp.pen_words_per_slot = pen_words_per_slot_;
    if (has_moe_) {
      sp.num_experts = static_cast<int>(moe_hdr_.numExperts);
      sp.moe_inter = static_cast<int>(moe_hdr_.moeInterSize);
      sp.moe_top_k = std::max(1, cfg_.numExpertsPerTok > 0 ? cfg_.numExpertsPerTok : static_cast<int>(moe_hdr_.topK));
      sp.moe_bits = static_cast<int>(moe_hdr_.bits);
      sp.moe_fp16_scales = moe_fp16_scales_ ? 1 : 0;
      sp.moe_fused_gu = moe_fused_gu_ ? 1 : 0;
      sp.moe_is_q2_g16 = moe_is_q2_g16_ ? 1 : 0;
      sp.moe_min_topk = moe_min_k;
      sp.norm_topk_prob = 1;
      sp.routed_scaling_factor = cfg_.routerScalingFactor > 0.0f ? cfg_.routerScalingFactor : moe_hdr_.routeScale;
      sp.moe_topk_threshold = moe_thresh;
    }
    sp.has_slot_arrays = has_slot_arrays ? 1 : 0;
    sp.has_judge = has_judge ? 1 : 0;
    sp.has_probs = has_probs ? 1 : 0;
    sp.qk_norm_before_rope = cfg_.qkNormBeforeRope ? 1 : 0;
    sp.use_kv_int8 = use_kv_int8_ ? 1 : 0;
    sp.eps = cfg_.rmsNormEps * residual_inv_scale_ * residual_inv_scale_;
    sp.rep_penalty = rep_penalty;
    sp.residual_scale = residual_inv_scale_;
    sp.qk_eps = cfg_.rmsNormEps;
    sp.branch_scale = 1.0f;
    return sp;
  }

  void encodeDenseMatmul(
      id<MTLComputeCommandEncoder> enc, StepParamsHost& sp, int M,
      id<MTLBuffer> xbuf, const RepackedSlice& ws,
      id<MTLBuffer> bias_buf, std::uint64_t bias_off, int has_bias,
      int N, int K, id<MTLBuffer> outbuf) {
    sp.N = N;
    sp.K = K;
    sp.has_bias = has_bias;
    const bool is_q2 = (ws.kind == DenseQuantKind::Q2 || ws.kind == DenseQuantKind::Q2G16);
    if (is_q2) {
      if (M == 1) {
        [enc setComputePipelineState:pso_q2g16_gemv_];
      } else if (M <= 3) {
        [enc setComputePipelineState:pso_q2g16_multi_m_];
      } else if (M <= 16) {
        [enc setComputePipelineState:pso_q2g16_simd16_];
      } else if (M <= 48) {
        [enc setComputePipelineState:pso_q2g16_simd32_];
      } else {
        [enc setComputePipelineState:pso_q2g16_simd64_];
      }
    } else {
      if (M == 1) {
        [enc setComputePipelineState:((N <= 2048 && K >= 4096) ? pso_q4_splitk_8r_ : pso_q4_gemv_)];
      } else if (M <= 3) {
        [enc setComputePipelineState:pso_q4_multi_m_];
      } else if (M <= 16) {
        [enc setComputePipelineState:pso_q4_simd16_];
      } else if (M <= 48) {
        [enc setComputePipelineState:pso_q4_simd32_];
      } else {
        [enc setComputePipelineState:pso_q4_simd64_];
      }
    }
    [enc setBuffer:xbuf offset:0 atIndex:0];
    [enc setBuffer:repacked_q4_buf_ offset:ws.q_off atIndex:1];
    [enc setBuffer:repacked_sc2_buf_ offset:ws.sc_off atIndex:2];
    [enc setBuffer:bias_buf offset:bias_off atIndex:3];
    [enc setBytes:&sp length:sizeof(sp) atIndex:4];
    [enc setBuffer:outbuf offset:0 atIndex:5];
    [enc setBuffer:dec_state_buf_ offset:0 atIndex:6];
    [enc setBuffer:batch_state_buf_ offset:0 atIndex:7];
    if (M == 1) {
      if (!is_q2 && N <= 2048 && K >= 4096) {
        [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      } else {
        [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
    } else if (M <= 3) {
      [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (M <= 16) {
      [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (M <= 48) {
      [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
      [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
  }

  void encodeEmbedAndRms0(id<MTLComputeCommandEncoder> enc, StepParamsHost& sp, int M) {
    const int H = cfg_.hiddenSize;
    [enc setComputePipelineState:pso_gather_];
    [enc setBuffer:weights_buf_ offset:off_emb_q4_ atIndex:0];
    [enc setBuffer:weights_buf_ offset:off_emb_s_ atIndex:1];
    [enc setBuffer:in_ids_buf_ offset:0 atIndex:2];
    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
    [enc setBuffer:hidden_buf_ offset:0 atIndex:4];
    [enc setBuffer:dec_state_buf_ offset:0 atIndex:5];
    [enc setBuffer:batch_state_buf_ offset:0 atIndex:6];
    [enc dispatchThreads:MTLSizeMake(H, M, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256, H), 1, 1)];

    [enc setComputePipelineState:pso_rmsnorm_];
    [enc setBuffer:hidden_buf_ offset:0 atIndex:0];
    [enc setBuffer:fp16_misc_buf_ offset:layers_[0].ln1_h atIndex:1];
    [enc setBytes:&sp length:sizeof(sp) atIndex:2];
    [enc setBuffer:normed_buf_ offset:0 atIndex:3];
    [enc setBuffer:dec_state_buf_ offset:0 atIndex:4];
    [enc setBuffer:batch_state_buf_ offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  void encodeSkipRmsNorm(
      id<MTLComputeCommandEncoder> enc, StepParamsHost& sp, int M,
      id<MTLBuffer> branch_in, std::uint64_t ln_off, id<MTLBuffer> normed_out) {
    [enc setComputePipelineState:pso_skip_rmsnorm_];
    [enc setBuffer:hidden_buf_ offset:0 atIndex:0];
    [enc setBuffer:branch_in offset:0 atIndex:1];
    [enc setBuffer:fp16_misc_buf_ offset:ln_off atIndex:2];
    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
    [enc setBuffer:normed_out offset:0 atIndex:4];
    [enc setBuffer:dec_state_buf_ offset:0 atIndex:5];
    [enc setBuffer:batch_state_buf_ offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  void encodeLayerAttention(
      id<MTLComputeCommandEncoder> enc, StepParamsHost& sp, int M, int l,
      id<MTLBuffer> pref_k_buf, id<MTLBuffer> pref_v_buf,
      id<MTLBuffer> pref_ks_buf, id<MTLBuffer> pref_vs_buf,
      id<MTLBuffer> post_attn_normed_out) {
    const int H = cfg_.hiddenSize;
    const int q_dim = cfg_.numAttentionHeads * cfg_.headDim;
    const int kv_dim = cfg_.numKeyValueHeads * cfg_.headDim;
    const int qkv_dim = q_dim + 2 * kv_dim;
    const auto& ly = layers_[l];
    sp.layer_idx = l;

    encodeDenseMatmul(enc, sp, M, normed_buf_, ly.qkv,
                   (ly.has_qkv_bias ? fp16_misc_buf_ : dummy_buf_),
                   (ly.has_qkv_bias ? ly.qkv_bias_h : 0),
                   (ly.has_qkv_bias ? 1 : 0), qkv_dim, H, qkv_buf_);

    const int total_heads = cfg_.numAttentionHeads + 2 * cfg_.numKeyValueHeads;
    const int rope_threads = std::max(32, cfg_.headDim / 2);
    [enc setComputePipelineState:pso_rope_write_kv_];
    [enc setBuffer:qkv_buf_ offset:0 atIndex:0];
    [enc setBuffer:pos_ids_buf_ offset:0 atIndex:1];
    [enc setBuffer:fp16_misc_buf_ offset:off_cos_h_ atIndex:2];
    [enc setBuffer:fp16_misc_buf_ offset:off_sin_h_ atIndex:3];
    [enc setBuffer:fp16_misc_buf_ offset:ly.qn_h atIndex:4];
    [enc setBuffer:fp16_misc_buf_ offset:ly.kn_h atIndex:5];
    [enc setBuffer:slot_ids_buf_ offset:0 atIndex:6];
    [enc setBuffer:kv_wpos_buf_ offset:0 atIndex:7];
    [enc setBuffer:slot_pref_lens_buf_ offset:0 atIndex:8];
    [enc setBytes:&sp length:sizeof(sp) atIndex:9];
    [enc setBuffer:q_buf_ offset:0 atIndex:10];
    [enc setBuffer:k_caches_[l] offset:0 atIndex:11];
    [enc setBuffer:v_caches_[l] offset:0 atIndex:12];
    [enc setBuffer:dec_state_buf_ offset:0 atIndex:13];
    [enc setBuffer:batch_state_buf_ offset:0 atIndex:14];
    [enc setBuffer:k_scales_[l] offset:0 atIndex:15];
    [enc setBuffer:v_scales_[l] offset:0 atIndex:16];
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
    [enc setBuffer:batch_state_buf_ offset:0 atIndex:15];
    [enc setBuffer:k_scales_[l] offset:0 atIndex:16];
    [enc setBuffer:v_scales_[l] offset:0 atIndex:17];
    [enc setBuffer:pref_ks_buf offset:0 atIndex:18];
    [enc setBuffer:pref_vs_buf offset:0 atIndex:19];
    [enc dispatchThreadgroups:MTLSizeMake(cfg_.numKeyValueHeads, M, sp.num_splits) threadsPerThreadgroup:MTLSizeMake(cfg_.headDim, 1, 1)];

    if (sp.num_splits > 1) {
      [enc setComputePipelineState:pso_gqa_reduce_];
      [enc setBuffer:split_m_buf_ offset:0 atIndex:0];
      [enc setBuffer:split_l_buf_ offset:0 atIndex:1];
      [enc setBuffer:split_o_buf_ offset:0 atIndex:2];
      [enc setBytes:&sp length:sizeof(sp) atIndex:3];
      [enc setBuffer:attn_buf_ offset:0 atIndex:4];
      [enc setBuffer:dec_state_buf_ offset:0 atIndex:5];
      [enc setBuffer:batch_state_buf_ offset:0 atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake(cfg_.numAttentionHeads, M, 1) threadsPerThreadgroup:MTLSizeMake(cfg_.headDim, 1, 1)];
    }

    encodeDenseMatmul(enc, sp, M, attn_buf_, ly.o, dummy_buf_, 0, 0, H, q_dim, branch_buf_);
    encodeSkipRmsNorm(enc, sp, M, branch_buf_, ly.ln2_h, post_attn_normed_out);
  }

  void encodeTransformerPass(
      id<MTLComputeCommandEncoder> enc, StepParamsHost& sp, int M,
      id<MTLBuffer> pref_k_buf, id<MTLBuffer> pref_v_buf,
      id<MTLBuffer> pref_ks_buf, id<MTLBuffer> pref_vs_buf) {
    const int H = cfg_.hiddenSize;
    encodeEmbedAndRms0(enc, sp, M);

    for (int l = 0; l < cfg_.numHiddenLayers; ++l) {
      const auto& ly = layers_[l];
      const int inter = ly.inter;
      encodeLayerAttention(enc, sp, M, l, pref_k_buf, pref_v_buf, pref_ks_buf, pref_vs_buf, normed_buf_);

      encodeDenseMatmul(enc, sp, M, normed_buf_, ly.gu, dummy_buf_, 0, 0, 2 * inter, H, gu_buf_);
      sp.N = inter;
      const int swiglu_elems4 = M * (inter >> 2);
      [enc setComputePipelineState:pso_swiglu_];
      [enc setBuffer:gu_buf_ offset:0 atIndex:0];
      [enc setBytes:&sp length:sizeof(sp) atIndex:1];
      [enc setBuffer:act_buf_ offset:0 atIndex:2];
      [enc setBuffer:dec_state_buf_ offset:0 atIndex:3];
      [enc setBuffer:batch_state_buf_ offset:0 atIndex:4];
      [enc dispatchThreads:MTLSizeMake(swiglu_elems4, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256, swiglu_elems4), 1, 1)];
      encodeDenseMatmul(enc, sp, M, act_buf_, ly.d, dummy_buf_, 0, 0, H, inter, branch_buf_);

      if (ly.is_moe) {
        const int E = sp.num_experts;
        const int top_k = sp.moe_top_k;
        const int moe_i = sp.moe_inter;
        const int num_assign = M * top_k;
        const int max_tiles = std::min(num_assign, E + (num_assign + 15) / 16);

        sp.has_bias = ly.has_router_bias ? 1 : 0;
        [enc setComputePipelineState:pso_moe_router_];
        [enc setBuffer:normed_buf_ offset:0 atIndex:0];
        [enc setBuffer:fp16_misc_buf_ offset:ly.router_w_h atIndex:1];
        [enc setBuffer:(ly.has_router_bias ? fp16_misc_buf_ : dummy_buf_) offset:ly.router_bias_h atIndex:2];
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        [enc setBuffer:moe_top_exp_buf_ offset:0 atIndex:4];
        [enc setBuffer:moe_top_w_buf_ offset:0 atIndex:5];
        [enc setBuffer:dec_state_buf_ offset:0 atIndex:6];
        [enc setBuffer:batch_state_buf_ offset:0 atIndex:7];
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
        [enc setBuffer:batch_state_buf_ offset:0 atIndex:11];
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
        [enc setBuffer:batch_state_buf_ offset:0 atIndex:10];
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
        [enc setBuffer:batch_state_buf_ offset:0 atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake((H + 63) / 64, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:pso_moe_reduce_];
        [enc setBuffer:moe_down_buf_ offset:0 atIndex:0];
        [enc setBuffer:moe_tok_spos_buf_ offset:0 atIndex:1];
        [enc setBytes:&sp length:sizeof(sp) atIndex:2];
        [enc setBuffer:branch_buf_ offset:0 atIndex:3];
        [enc setBuffer:dec_state_buf_ offset:0 atIndex:4];
        [enc setBuffer:batch_state_buf_ offset:0 atIndex:5];
        [enc dispatchThreads:MTLSizeMake(M * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256, M * H), 1, 1)];
      }

      const std::uint64_t next_ln_off = (l + 1 < cfg_.numHiddenLayers) ? layers_[l + 1].ln1_h : off_final_ln_h_;
      encodeSkipRmsNorm(enc, sp, M, branch_buf_, next_ln_off, normed_buf_);
    }
  }

  void encodeLmHeadPass(
      id<MTLComputeCommandEncoder> enc, StepParamsHost& sp, int M_lm, bool has_shortlist,
      id<MTLBuffer> lm_x, id<MTLBuffer> sl_buf, id<MTLBuffer> ex_buf) {
    if (!has_shortlist) {
      if (M_lm == 1) {
        [enc setComputePipelineState:pso_lm_head_gemv_full_];
        [enc setBuffer:lm_x offset:0 atIndex:0];
        [enc setBuffer:repacked_q4_buf_ offset:lm_repacked_.q_off atIndex:1];
        [enc setBuffer:repacked_sc2_buf_ offset:lm_repacked_.sc_off atIndex:2];
        [enc setBuffer:pen_bits_buf_ offset:0 atIndex:3];
        [enc setBuffer:lm_slots_buf_ offset:0 atIndex:4];
        [enc setBuffer:ex_buf offset:0 atIndex:5];
        [enc setBuffer:extra_pen_offs_buf_ offset:0 atIndex:6];
        [enc setBuffer:extra_pen_cnts_buf_ offset:0 atIndex:7];
        [enc setBuffer:draft_check_toks_buf_ offset:0 atIndex:8];
        [enc setBuffer:draft_logits_buf_ offset:0 atIndex:9];
        [enc setBytes:&sp length:sizeof(sp) atIndex:10];
        [enc setBuffer:argmax_vals_buf_ offset:0 atIndex:11];
        [enc setBuffer:argmax_idx_buf_ offset:0 atIndex:12];
        [enc setBuffer:dec_state_buf_ offset:0 atIndex:13];
        [enc setBuffer:argmax_sums_buf_ offset:0 atIndex:14];
        [enc dispatchThreadgroups:MTLSizeMake(sp.argmax_chunks, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      } else {
        const bool use_64 = (M_lm >= 33);
        [enc setComputePipelineState:(use_64 ? pso_lm_head_simd64_full_ : pso_lm_head_simd32_full_)];
        [enc setBuffer:lm_x offset:0 atIndex:0];
        [enc setBuffer:repacked_q4_buf_ offset:lm_repacked_.q_off atIndex:1];
        [enc setBuffer:repacked_sc2_buf_ offset:lm_repacked_.sc_off atIndex:2];
        [enc setBuffer:pen_bits_buf_ offset:0 atIndex:3];
        [enc setBuffer:lm_slots_buf_ offset:0 atIndex:4];
        [enc setBuffer:ex_buf offset:0 atIndex:5];
        [enc setBuffer:extra_pen_offs_buf_ offset:0 atIndex:6];
        [enc setBuffer:extra_pen_cnts_buf_ offset:0 atIndex:7];
        [enc setBuffer:draft_check_toks_buf_ offset:0 atIndex:8];
        [enc setBuffer:draft_logits_buf_ offset:0 atIndex:9];
        [enc setBytes:&sp length:sizeof(sp) atIndex:10];
        [enc setBuffer:argmax_vals_buf_ offset:0 atIndex:11];
        [enc setBuffer:argmax_idx_buf_ offset:0 atIndex:12];
        [enc setBuffer:batch_state_buf_ offset:0 atIndex:13];
        [enc setBuffer:argmax_sums_buf_ offset:0 atIndex:14];
        const int ty = use_64 ? ((M_lm + 63) / 64) : ((M_lm + 31) / 32);
        [enc dispatchThreadgroups:MTLSizeMake(sp.argmax_chunks, ty, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
    } else {
      if (M_lm == 1) {
        [enc setComputePipelineState:pso_lm_head_gemv_sl_];
        [enc setBuffer:lm_x offset:0 atIndex:0];
        [enc setBuffer:weights_buf_ offset:off_lm_q4_ atIndex:1];
        [enc setBuffer:fp16_misc_buf_ offset:off_lm_s_h_ atIndex:2];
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
        [enc setBuffer:argmax_sums_buf_ offset:0 atIndex:15];
        [enc dispatchThreadgroups:MTLSizeMake(sp.argmax_chunks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      } else {
        [enc setComputePipelineState:pso_lm_head_simd32_sl_];
        [enc setBuffer:lm_x offset:0 atIndex:0];
        [enc setBuffer:weights_buf_ offset:off_lm_q4_ atIndex:1];
        [enc setBuffer:fp16_misc_buf_ offset:off_lm_s_h_ atIndex:2];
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
        [enc setBuffer:batch_state_buf_ offset:0 atIndex:14];
        [enc setBuffer:argmax_sums_buf_ offset:0 atIndex:15];
        [enc dispatchThreadgroups:MTLSizeMake(sp.argmax_chunks, (M_lm + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
    }

    [enc setComputePipelineState:pso_argmax_s2_];
    [enc setBuffer:argmax_vals_buf_ offset:0 atIndex:0];
    [enc setBuffer:argmax_idx_buf_ offset:0 atIndex:1];
    [enc setBuffer:sl_buf offset:0 atIndex:2];
    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
    [enc setBuffer:next_tokens_buf_ offset:0 atIndex:4];
    [enc setBuffer:next_logits_buf_ offset:0 atIndex:5];
    [enc setBuffer:dec_state_buf_ offset:0 atIndex:6];
    [enc setBuffer:batch_state_buf_ offset:0 atIndex:7];
    [enc setBuffer:argmax_sums_buf_ offset:0 atIndex:8];
    [enc setBuffer:next_max_probs_buf_ offset:0 atIndex:9];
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
      id<MTLBuffer> pref_ks_buf,
      id<MTLBuffer> pref_vs_buf,
      int shared_pref_len,
      std::int32_t* out_next_tokens,
      float* out_next_logits,
      float* out_draft_logits,
      float* out_next_max_probs) {
    const int H = cfg_.hiddenSize;
    std::memcpy([in_ids_buf_ contents], input_ids, M * sizeof(std::int32_t));
    std::memcpy([pos_ids_buf_ contents], pos_ids, M * sizeof(std::int32_t));
    std::memcpy([slot_ids_buf_ contents], slot_ids, M * sizeof(int));
    std::memcpy([kv_wpos_buf_ contents], kv_wpos, M * sizeof(int));

    int max_wpos = 0;
    for (int i = 0; i < M; ++i) max_wpos = std::max(max_wpos, kv_wpos[i]);
    const int num_splits = (M == 1 && max_wpos >= 256) ? 8 : ((M <= 8 && max_wpos >= 128) ? 4 : 1);
    const bool use_ane_pass = (M >= 48) && ane_eligible_ && ensureAneBank();

    auto runAneHybridLayers = [&](StepParamsHost& sp) -> id<MTLBuffer> {
      const bool direct_io = (M <= 128);
      const int ane_bucket = ane_bank_.selectBucket(M);
      id<MTLBuffer> ane_in = direct_io ? ane_in_buf_[ane_bucket] : normed_buf_;
      id<MTLBuffer> ane_out = direct_io ? ane_out_buf_[ane_bucket] : branch_buf_;

      for (int l = 0; l < cfg_.numHiddenLayers; ++l) {
        @autoreleasepool {
          id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
          if (l == 0) {
            encodeEmbedAndRms0(enc, sp, M);
          } else {
            sp.branch_scale = residual_inv_scale_;
            encodeSkipRmsNorm(enc, sp, M, ane_out, layers_[l].ln1_h, normed_buf_);
            sp.branch_scale = 1.0f;
          }
          encodeLayerAttention(enc, sp, M, l, pref_k_buf, pref_v_buf, pref_ks_buf, pref_vs_buf, ane_in);
          [enc endEncoding];
          [cmd commit];
          [cmd waitUntilCompleted];
          if ([cmd status] != MTLCommandBufferStatusCompleted) {
            NSError* cerr = [cmd error];
            throw std::runtime_error(std::string("Metal execution failed: ") +
                                     (cerr ? [[cerr localizedDescription] UTF8String] : "unknown"));
          }
        }
        if (direct_io) {
          if (M < ane_views_[ane_bucket].bucketM) {
            const std::size_t valid_elems = static_cast<std::size_t>(M) * H;
            const std::size_t pad_elems = static_cast<std::size_t>(ane_views_[ane_bucket].bucketM - M) * H;
            std::memset(static_cast<std::uint16_t*>(ane_views_[ane_bucket].inPtr) + valid_elems, 0,
                        pad_elems * sizeof(std::uint16_t));
          }
          if (!ane_bank_.runZeroCopy(l, ane_bucket)) {
            throw std::runtime_error("ANE zero-copy FFN execution failed");
          }
        } else {
          const auto* src_h = static_cast<const std::uint16_t*>([normed_buf_ contents]);
          auto* dst_h = static_cast<std::uint16_t*>([branch_buf_ contents]);
          for (int off = 0; off < M; off += 128) {
            const int chunk = std::min(128, M - off);
            const int b = 1;  // Stay on M=128 bucket across all chunks to avoid EnumeratedShapes rebind overhead.
            const auto& v = ane_views_[b];
            const std::size_t copy_elems = static_cast<std::size_t>(chunk) * H;
            std::memcpy(v.inPtr, src_h + static_cast<std::size_t>(off) * H, copy_elems * sizeof(std::uint16_t));
            if (chunk < v.bucketM) {
              std::memset(static_cast<std::uint16_t*>(v.inPtr) + copy_elems, 0,
                          static_cast<std::size_t>(v.bucketM - chunk) * H * sizeof(std::uint16_t));
            }
            if (!ane_bank_.runZeroCopy(l, b)) {
              throw std::runtime_error("ANE chunked FFN execution failed");
            }
            std::memcpy(dst_h + static_cast<std::size_t>(off) * H, v.outPtr, copy_elems * sizeof(std::uint16_t));
          }
        }
      }
      return ane_out;
    };

    if (M_lm <= 0 || !out_next_tokens) {
      StepParamsHost sp = makeBaseParams(M, 0, false, cfg_.vocabSize, rep_penalty,
                                         moe_thresh, moe_min_k, shared_pref_len, num_splits, 0, 0, true, false);
      if (use_ane_pass) {
        (void)runAneHybridLayers(sp);
        return;
      }
      @autoreleasepool {
        id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        encodeTransformerPass(enc, sp, M, pref_k_buf, pref_v_buf, pref_ks_buf, pref_vs_buf);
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
    const bool has_probs = (out_next_max_probs != nullptr);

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
                                         moe_thresh, moe_min_k, shared_pref_len, num_splits, 0, 0, true, has_judge, has_probs);
      id<MTLBuffer> ane_last_branch = nil;
      if (use_ane_pass) {
        ane_last_branch = runAneHybridLayers(sp);
      }
      @autoreleasepool {
        id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (use_ane_pass) {
          sp.branch_scale = residual_inv_scale_;
          encodeSkipRmsNorm(enc, sp, M, ane_last_branch, off_final_ln_h_, normed_buf_);
          sp.branch_scale = 1.0f;
        } else {
          encodeTransformerPass(enc, sp, M, pref_k_buf, pref_v_buf, pref_ks_buf, pref_vs_buf);
        }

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
        encodeLmHeadPass(enc, sp, M_lm, common_has_sl, lm_x, common_sl_buf, ex_buf);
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
      if (has_judge) {
        if (out_next_logits) std::memcpy(out_next_logits, [next_logits_buf_ contents], M_lm * sizeof(float));
        if (out_draft_logits) std::memcpy(out_draft_logits, [draft_logits_buf_ contents], M_lm * sizeof(float));
      }
      if (has_probs && out_next_max_probs) {
        std::memcpy(out_next_max_probs, [next_max_probs_buf_ contents], M_lm * sizeof(float));
      }
      return;
    }

    StepParamsHost sp_t = makeBaseParams(M, 0, false, cfg_.vocabSize, rep_penalty,
                                         moe_thresh, moe_min_k, shared_pref_len, num_splits, 0, 0, true, false);
    id<MTLBuffer> ane_last_branch = nil;
    if (use_ane_pass) {
      ane_last_branch = runAneHybridLayers(sp_t);
    }
    @autoreleasepool {
      id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      if (use_ane_pass) {
        sp_t.branch_scale = residual_inv_scale_;
        encodeSkipRmsNorm(enc, sp_t, M, ane_last_branch, off_final_ln_h_, normed_buf_);
        sp_t.branch_scale = 1.0f;
      } else {
        encodeTransformerPass(enc, sp_t, M, pref_k_buf, pref_v_buf, pref_ks_buf, pref_vs_buf);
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
                                           moe_thresh, moe_min_k, shared_pref_len, num_splits, 0, 0, true, has_judge, has_probs);
      @autoreleasepool {
        id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso_gather_rows_];
        [enc setBuffer:normed_buf_ offset:0 atIndex:0];
        [enc setBuffer:lm_indices_buf_ offset:0 atIndex:1];
        [enc setBytes:&sp_g length:sizeof(sp_g) atIndex:2];
        [enc setBuffer:lm_hidden_buf_ offset:0 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(gm * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(256, gm * H), 1, 1)];
        encodeLmHeadPass(enc, sp_g, gm, g.has_sl, lm_hidden_buf_, g.sl_buf, ex_buf);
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
      const auto* gp = static_cast<const float*>([next_max_probs_buf_ contents]);
      for (int j = 0; j < gm; ++j) {
        const int r = g.orig_rows[j];
        out_next_tokens[r] = gt[j];
        if (has_judge) {
          if (out_next_logits) out_next_logits[r] = gl[j];
          if (out_draft_logits) out_draft_logits[r] = gd[j];
        }
        if (has_probs && out_next_max_probs) {
          out_next_max_probs[r] = gp[j];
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
      id<MTLBuffer> pref_ks_buf,
      id<MTLBuffer> pref_vs_buf,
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
                                       moe_thresh, moe_min_k, shared_pref_len, num_splits, 1, 0, false, false);

    @autoreleasepool {
      id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

      for (int s = 0; s < steps; ++s) {
        [enc setComputePipelineState:pso_prep_step_];
        [enc setBuffer:dec_state_buf_ offset:0 atIndex:0];
        [enc setBuffer:in_ids_buf_ offset:0 atIndex:1];
        [enc setBuffer:pos_ids_buf_ offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

        encodeTransformerPass(enc, sp, 1, pref_k_buf, pref_v_buf, pref_ks_buf, pref_vs_buf);

        encodeLmHeadPass(enc, sp, 1, has_shortlist, normed_buf_, sl_buf, in_ids_buf_);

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

  int forwardMultiStepBatch(
      const std::vector<std::size_t>& active_slots,
      const std::vector<std::int32_t>& cur_toks,
      const std::vector<int>& past_lens,
      const std::vector<std::vector<std::int32_t>>& batch_out,
      const std::vector<BatchFrameItem>& items,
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
      id<MTLBuffer> pref_ks_buf,
      id<MTLBuffer> pref_vs_buf,
      int shared_pref_len) {
    const int curB = static_cast<int>(active_slots.size());
    auto* bst = static_cast<GpuBatchStateHost*>([batch_state_buf_ contents]);
    bst->B = curB;
    bst->step_count = 0;
    bst->any_active = 1;
    bst->stop_count = static_cast<int>(std::min<std::size_t>(stop_ids.size(), 16));
    bst->max_steps = steps;
    bst->rep_enable = (rep_penalty != 1.0f) ? 1 : 0;
    bst->eos_token_id = eos_token_id;
    bst->V = cfg_.vocabSize;
    bst->pen_words_per_slot = pen_words_per_slot_;
    for (int i = 0; i < bst->stop_count; ++i) bst->stop_ids[i] = stop_ids[i];

    int max_wpos = 0;
    for (int i = 0; i < curB; ++i) {
      const std::size_t s = active_slots[i];
      bst->active_slots[i] = static_cast<int>(s);
      bst->slot_past_len[i] = past_lens[s];
      bst->slot_cur_tok[i] = cur_toks[s];
      bst->slot_rem_tokens[i] = static_cast<int>(items[s].maxNewTokens - batch_out[s].size());
      bst->slot_stopped[i] = 0;
      max_wpos = std::max(max_wpos, past_lens[s] + steps);
    }

    const int num_splits = (curB <= 8 && max_wpos >= 128) ? 4 : 1;
    StepParamsHost sp = makeBaseParams(curB, curB, has_shortlist, count, rep_penalty,
                                       moe_thresh, moe_min_k, shared_pref_len, num_splits, 0, 1, true, false);
    const int tg_ctrl = std::max(32, std::min(256, curB));

    @autoreleasepool {
      id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

      for (int s = 0; s < steps; ++s) {
        [enc setComputePipelineState:pso_prep_batch_step_];
        [enc setBuffer:batch_state_buf_ offset:0 atIndex:0];
        [enc setBuffer:in_ids_buf_ offset:0 atIndex:1];
        [enc setBuffer:pos_ids_buf_ offset:0 atIndex:2];
        [enc setBuffer:slot_ids_buf_ offset:0 atIndex:3];
        [enc setBuffer:kv_wpos_buf_ offset:0 atIndex:4];
        [enc setBuffer:lm_slots_buf_ offset:0 atIndex:5];
        [enc setBuffer:extra_pen_offs_buf_ offset:0 atIndex:6];
        [enc setBuffer:extra_pen_cnts_buf_ offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_ctrl, 1, 1)];

        encodeTransformerPass(enc, sp, curB, pref_k_buf, pref_v_buf, pref_ks_buf, pref_vs_buf);

        encodeLmHeadPass(enc, sp, curB, has_shortlist, normed_buf_, sl_buf, in_ids_buf_);

        [enc setComputePipelineState:pso_finish_batch_step_];
        [enc setBuffer:batch_state_buf_ offset:0 atIndex:0];
        [enc setBuffer:next_tokens_buf_ offset:0 atIndex:1];
        [enc setBuffer:pen_bits_buf_ offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_ctrl, 1, 1)];
      }

      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      if ([cmd status] != MTLCommandBufferStatusCompleted) {
        NSError* cerr = [cmd error];
        throw std::runtime_error(std::string("Metal batch multi-step execution failed: ") +
                                 (cerr ? [[cerr localizedDescription] UTF8String] : "unknown"));
      }
    }
    return bst->step_count;
  }

  std::string device_name_;
  id<MTLDevice> device_ = nil;
  id<MTLCommandQueue> queue_ = nil;
  id<MTLLibrary> library_ = nil;
  id<MTLComputePipelineState> pso_repack_ = nil;
  id<MTLComputePipelineState> pso_repack_q3_ = nil;
  id<MTLComputePipelineState> pso_repack_q2g16_ = nil;
  id<MTLComputePipelineState> pso_prep_step_ = nil;
  id<MTLComputePipelineState> pso_finish_step_ = nil;
  id<MTLComputePipelineState> pso_prep_batch_step_ = nil;
  id<MTLComputePipelineState> pso_finish_batch_step_ = nil;
  id<MTLComputePipelineState> pso_gather_ = nil;
  id<MTLComputePipelineState> pso_rmsnorm_ = nil;
  id<MTLComputePipelineState> pso_skip_rmsnorm_ = nil;
  id<MTLComputePipelineState> pso_q4_gemv_ = nil;
  id<MTLComputePipelineState> pso_q4_splitk_8r_ = nil;
  id<MTLComputePipelineState> pso_q4_multi_m_ = nil;
  id<MTLComputePipelineState> pso_q4_simd16_ = nil;
  id<MTLComputePipelineState> pso_q4_simd32_ = nil;
  id<MTLComputePipelineState> pso_q4_simd64_ = nil;
  id<MTLComputePipelineState> pso_q2g16_gemv_ = nil;
  id<MTLComputePipelineState> pso_q2g16_multi_m_ = nil;
  id<MTLComputePipelineState> pso_q2g16_simd16_ = nil;
  id<MTLComputePipelineState> pso_q2g16_simd32_ = nil;
  id<MTLComputePipelineState> pso_q2g16_simd64_ = nil;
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
  id<MTLComputePipelineState> pso_lm_head_gemv_full_ = nil;
  id<MTLComputePipelineState> pso_lm_head_simd32_full_ = nil;
  id<MTLComputePipelineState> pso_lm_head_simd64_full_ = nil;
  id<MTLComputePipelineState> pso_lm_head_gemv_sl_ = nil;
  id<MTLComputePipelineState> pso_lm_head_simd32_sl_ = nil;
  id<MTLComputePipelineState> pso_argmax_s2_ = nil;

  Manifest manifest_;
  ArchConfig cfg_;
  MappedDataFile mapped_;
  MappedDataFile moe_mapped_;
  MetalMoeHeader moe_hdr_{};
  bool has_moe_ = false;
  bool moe_fp16_scales_ = false;
  bool moe_fused_gu_ = false;
  bool moe_is_q2_g16_ = false;
  std::size_t moe_gu_q_bytes_ = 0, moe_gu_bytes_ = 0, moe_up_q_bytes_ = 0, moe_up_bytes_ = 0;
  std::size_t moe_down_q_bytes_ = 0, moe_down_bytes_ = 0, moe_expert_stride_ = 0, moe_layer_bytes_ = 0;
  int max_inter_ = 0;
  float residual_inv_scale_ = 1.0f;

  std::string model_dir_;
  std::vector<mtran::hy_mt3::ane::AneLayerQ4Ref> ane_layer_refs_;
  mtran::hy_mt3::ane::AneFfnBank ane_bank_;
  mtran::hy_mt3::ane::AneSurfaceView ane_views_[2]{};
  id<MTLBuffer> ane_in_buf_[2] = {nil, nil};
  id<MTLBuffer> ane_out_buf_[2] = {nil, nil};
  bool ane_eligible_ = false;
  bool ane_init_attempted_ = false;
  bool use_ane_ffn_ = false;
  bool use_kv_int8_ = true;

  id<MTLBuffer> weights_buf_ = nil;
  id<MTLBuffer> fp16_misc_buf_ = nil;
  id<MTLBuffer> repacked_q4_buf_ = nil;
  id<MTLBuffer> repacked_sc2_buf_ = nil;
  id<MTLBuffer> moe_single_buf_ = nil;
  id<MTLBuffer> dummy_buf_ = nil;
  id<MTLBuffer> dec_state_buf_ = nil;
  id<MTLBuffer> batch_state_buf_ = nil;
  id<MTLBuffer> pen_bits_buf_ = nil;
  int pen_words_per_slot_ = 0;
  std::size_t pen_bits_cap_ = 0;

  std::uint64_t off_emb_q4_ = 0, off_emb_s_ = 0;
  std::uint64_t off_cos_h_ = 0, off_sin_h_ = 0, off_final_ln_h_ = 0;
  std::uint64_t off_lm_q4_ = 0, off_lm_s_h_ = 0;
  RepackedSlice lm_repacked_{};
  std::vector<MetalLayerSlices> layers_;

  int max_seq_ = 2048;
  int kv_seq_cap_ = 0;
  std::size_t kv_slot_cap_ = 0;
  std::vector<id<MTLBuffer>> k_caches_;
  std::vector<id<MTLBuffer>> v_caches_;
  std::vector<id<MTLBuffer>> k_scales_;
  std::vector<id<MTLBuffer>> v_scales_;
  id<MTLBuffer> batch_pref_k_buf_ = nil;
  id<MTLBuffer> batch_pref_v_buf_ = nil;
  id<MTLBuffer> batch_pref_ks_buf_ = nil;
  id<MTLBuffer> batch_pref_vs_buf_ = nil;
  id<MTLBuffer> slot_pref_offs_buf_ = nil;
  id<MTLBuffer> slot_pref_lens_buf_ = nil;
  std::size_t batch_pref_bytes_cap_ = 0;
  std::size_t batch_pref_sc_bytes_cap_ = 0;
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
  id<MTLBuffer> next_max_probs_buf_ = nil;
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
  id<MTLBuffer> argmax_sums_buf_ = nil;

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
      const auto ane = mtran::hy_mt3::ane::probeAneDevice();
      std::cout << "GPU_RUNTIME_OK " << [[dev name] UTF8String]
                << (ane.available ? (" + " + ane.summary) : "") << "\n";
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
          float min_prob = 1.0f, mean_prob = 0.0f;
          engine->translate(req, tokens, prefix_hit, forward_calls, accepted_drafts, prefill_ms, decode_ms,
                            req.returnProbStats ? &min_prob : nullptr,
                            req.returnProbStats ? &mean_prob : nullptr);
          sendFrameOk(tokens, prefix_hit, forward_calls, accepted_drafts, prefill_ms, decode_ms,
                      req.returnProbStats, min_prob, mean_prob);
        } else if (cmd == 3) {
          std::vector<float> item_min, item_mean;
          if (breq.returnProbStats) {
            item_min.assign(breq.items.size(), 1.0f);
            item_mean.assign(breq.items.size(), 0.0f);
          }
          engine->translateBatch(breq, batch_tokens, prefix_hit, forward_calls, accepted_drafts, prefill_ms, decode_ms,
                                 breq.returnProbStats ? item_min.data() : nullptr,
                                 breq.returnProbStats ? item_mean.data() : nullptr);
          sendBatchFrameOk(batch_tokens, prefix_hit, forward_calls, accepted_drafts, prefill_ms, decode_ms,
                           breq.returnProbStats,
                           breq.returnProbStats ? item_min.data() : nullptr,
                           breq.returnProbStats ? item_mean.data() : nullptr);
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
