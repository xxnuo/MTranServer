#include "cpu_llm.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#elif defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#elif defined(_WIN32)
#include <malloc.h>
#endif

namespace mtran::hy_mt3 {

namespace {

inline void cpuPause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
  _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(_MSC_VER) && !defined(__clang__)
  __yield();
#else
  asm volatile("yield" ::: "memory");
#endif
#else
  std::this_thread::yield();
#endif
}

float readEnvFloat(const char* name, float def_val) noexcept {
  const char* env = std::getenv(name);
  if (!env || !*env) return def_val;
  char* end = nullptr;
  const float v = std::strtof(env, &end);
  if (end == env || !std::isfinite(v)) return def_val;
  return v;
}

int readEnvInt(const char* name, int def_val) noexcept {
  const char* env = std::getenv(name);
  if (!env || !*env) return def_val;
  char* end = nullptr;
  const long v = std::strtol(env, &end, 10);
  if (end == env) return def_val;
  return static_cast<int>(v);
}

std::string readEnvStr(const char* name) {
  const char* env = std::getenv(name);
  if (!env || !*env) return {};
  return std::string(env);
}

inline std::size_t alignUp64(std::size_t n) noexcept {
  return (n + 63u) & ~static_cast<std::size_t>(63u);
}

inline bool hasFastInt8Backend() noexcept {
#ifdef MTRAN_LLM_HAS_HW_HELPERS
  return ops::hasFastInt8Matmul();
#else
  return ops::hasAvxVnni();
#endif
}

inline bool hasFastN16Backend() noexcept {
#ifdef MTRAN_LLM_HAS_HW_HELPERS
  return ops::hasFastN16Matmul();
#else
  return false;
#endif
}

inline void applyWorkerQos() noexcept {
#ifdef MTRAN_LLM_HAS_HW_HELPERS
  ops::applyPcoreQos();
#endif
}

// --- Scalar fallbacks for optional Q3 / INT8-KV ops before kernel TU merge ---

[[maybe_unused]] void matmulQ3Block64RangeScalarFallback(
    const std::int8_t* x_q_m4,
    const float* x_scales,
    const std::int32_t* x_sums2,
    std::size_t M,
    std::size_t K,
    const std::uint8_t* w_q3,
    const void* w_scales,
    bool fp16_scales,
    const float* bias,
    std::size_t row_begin,
    std::size_t row_end,
    float* out,
    std::size_t out_stride,
    float accum_weight,
    bool accum) noexcept {
  const std::size_t nb = K / 64;
  const auto* s16 = static_cast<const std::uint16_t*>(w_scales);
  const auto* s32 = static_cast<const float*>(w_scales);
  for (std::size_t r = row_begin; r < row_end; ++r) {
    const std::uint8_t* wr = w_q3 + r * nb * 24;
    const float bval = bias ? bias[r] : 0.0f;
    for (std::size_t m = 0; m < M; ++m) {
      const std::int8_t* xq = x_q_m4 + m * K;
      const float* xs = x_scales + m * nb;
      const std::int32_t* xsum = x_sums2 + m * nb;
      float acc = 0.0f;
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = wr + b * 24;
        const std::uint8_t* lo2 = blk;
        std::uint16_t hi1[4];
        std::memcpy(hi1, blk + 16, 8);
        const std::int8_t* xb = xq + b * 64;
        std::int32_t dot = 0;
        for (std::size_t j = 0; j < 16; ++j) {
          const std::uint8_t p = lo2[j];
          const std::int32_t q0 = static_cast<std::int32_t>(p & 0x03u) | (((hi1[0] >> j) & 1u) << 2);
          const std::int32_t q1 = static_cast<std::int32_t>((p >> 2) & 0x03u) | (((hi1[1] >> j) & 1u) << 2);
          const std::int32_t q2 = static_cast<std::int32_t>((p >> 4) & 0x03u) | (((hi1[2] >> j) & 1u) << 2);
          const std::int32_t q3 = static_cast<std::int32_t>((p >> 6) & 0x03u) | (((hi1[3] >> j) & 1u) << 2);
          dot += q0 * static_cast<std::int32_t>(xb[j]) +
                 q1 * static_cast<std::int32_t>(xb[16 + j]) +
                 q2 * static_cast<std::int32_t>(xb[32 + j]) +
                 q3 * static_cast<std::int32_t>(xb[48 + j]);
        }
        dot -= 2 * xsum[b];
        const float ws = fp16_scales ? gpu::fp16ToFp32(s16[r * nb + b]) : s32[r * nb + b];
        acc += static_cast<float>(dot) * (xs[b] * ws);
      }
      const float val = acc + bval;
      float& dst = out[m * out_stride + r];
      if (accum) dst += accum_weight * val;
      else dst = val;
    }
  }
}

[[maybe_unused]] void matmulQ2G16RangeScalarFallback(
    const std::int8_t* x_q_m4,
    const float* x_scales,
    const std::int32_t* x_sums16,
    std::size_t M,
    std::size_t K,
    const std::uint8_t* w_q2g16,
    const void* w_scales,
    bool fp16_scales,
    const float* bias,
    std::size_t row_begin,
    std::size_t row_end,
    float* out,
    std::size_t out_stride,
    float accum_weight,
    bool accum) noexcept {
  const std::size_t nb = K / 64;
  const auto* s16 = static_cast<const std::uint16_t*>(w_scales);
  const auto* s32 = static_cast<const float*>(w_scales);
  for (std::size_t r = row_begin; r < row_end; ++r) {
    const std::uint8_t* wr = w_q2g16 + r * nb * 20;
    const float bval = bias ? bias[r] : 0.0f;
    for (std::size_t m = 0; m < M; ++m) {
      const std::int8_t* xq = x_q_m4 + m * K;
      const float* xs = x_scales + m * nb;
      const std::int32_t* xsum16 = x_sums16 ? (x_sums16 + m * nb * 4) : nullptr;
      float acc = 0.0f;
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = wr + b * 20;
        const std::uint8_t* lo2 = blk;
        const auto* sub = reinterpret_cast<const std::int8_t*>(blk + 16);
        const std::int8_t* xb = xq + b * 64;
        std::int32_t dot_b = 0;
        for (std::size_t g = 0; g < 4; ++g) {
          const std::size_t jb = g * 4;
          std::int32_t dg = 0;
          std::int32_t sg = 0;
          for (std::size_t j = jb; j < jb + 4; ++j) {
            const std::uint8_t p = lo2[j];
            const std::int32_t x0 = static_cast<std::int32_t>(xb[j]);
            const std::int32_t x1 = static_cast<std::int32_t>(xb[16 + j]);
            const std::int32_t x2 = static_cast<std::int32_t>(xb[32 + j]);
            const std::int32_t x3 = static_cast<std::int32_t>(xb[48 + j]);
            dg += static_cast<std::int32_t>(p & 0x03u) * x0 +
                  static_cast<std::int32_t>((p >> 2) & 0x03u) * x1 +
                  static_cast<std::int32_t>((p >> 4) & 0x03u) * x2 +
                  static_cast<std::int32_t>((p >> 6) & 0x03u) * x3;
            sg += x0 + x1 + x2 + x3;
          }
          const std::int32_t two_sum = xsum16 ? xsum16[b * 4 + g] : (2 * sg);
          dot_b += (dg - two_sum) * static_cast<std::int32_t>(sub[g]);
        }
        const float ws = fp16_scales ? gpu::fp16ToFp32(s16[r * nb + b]) : s32[r * nb + b];
        acc += static_cast<float>(dot_b) * (xs[b] * ws);
      }
      const float val = acc + bval;
      float& dst = out[m * out_stride + r];
      if (accum) dst += accum_weight * val;
      else dst = val;
    }
  }
}

[[maybe_unused]] void computeRowSums16Mod4Helper(
    const std::int8_t* x_q_m4,
    std::size_t M,
    std::size_t K,
    std::int32_t* out_sums16) noexcept {
#ifdef MTRAN_LLM_HAS_ROW_SUMS16_MOD4
  ops::computeRowSums16Mod4(x_q_m4, M, K, out_sums16);
#else
  const std::size_t nb = K / 64;
  for (std::size_t m = 0; m < M; ++m) {
    const std::int8_t* xq = x_q_m4 + m * K;
    std::int32_t* dst = out_sums16 + m * nb * 4;
    for (std::size_t b = 0; b < nb; ++b) {
      const std::int8_t* xb = xq + b * 64;
      for (std::size_t g = 0; g < 4; ++g) {
        const std::size_t jb = g * 4;
        std::int32_t s = 0;
        for (std::size_t lane = 0; lane < 4; ++lane) {
          const std::int8_t* xl = xb + lane * 16 + jb;
          s += static_cast<std::int32_t>(xl[0]) + static_cast<std::int32_t>(xl[1]) +
               static_cast<std::int32_t>(xl[2]) + static_cast<std::int32_t>(xl[3]);
        }
        dst[b * 4 + g] = 2 * s;
      }
    }
  }
#endif
}

struct EarlyExitLensHeader {
  char magic[8];
  std::uint32_t version;
  std::uint32_t layerK;
  std::uint32_t hiddenSize;
  std::uint32_t flags;
};

[[maybe_unused]] void ropeQkNormWriteKvI8Fallback(
    const float* qkv,
    const std::int64_t* pos_ids,
    const float* cos_cache,
    const float* sin_cache,
    std::size_t max_pos,
    const float* q_norm_weight,
    const float* k_norm_weight,
    std::size_t M,
    std::size_t num_q_heads,
    std::size_t num_kv_heads,
    std::size_t head_dim,
    float eps,
    float* q_out,
    std::int8_t* const* k_cache_ptrs,
    std::uint16_t* const* k_scale_ptrs,
    std::int8_t* const* v_cache_ptrs,
    std::uint16_t* const* v_scale_ptrs,
    std::size_t kv_head_stride,
    const std::size_t* kv_write_pos,
    bool qk_norm_before_rope) noexcept {
  const std::size_t half = head_dim / 2;
  const std::size_t q_dim = num_q_heads * head_dim;
  const std::size_t kv_dim = num_kv_heads * head_dim;
  const std::size_t qkv_dim = q_dim + 2 * kv_dim;
  std::vector<float> tmp(head_dim);

  auto quantizeVecI8 = [&](const float* src, std::int8_t* dst, std::uint16_t& out_scale) {
    float mx = 0.0f;
    for (std::size_t d = 0; d < head_dim; ++d) mx = std::max(mx, std::abs(src[d]));
    const float sc = mx > 0.0f ? (mx / 127.0f) : 1.0f;
    const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
    out_scale = gpu::fp32ToFp16(sc);
    for (std::size_t d = 0; d < head_dim; ++d) {
      const float v = std::clamp(std::nearbyint(src[d] * inv), -127.0f, 127.0f);
      dst[d] = static_cast<std::int8_t>(v);
    }
  };

  for (std::size_t t = 0; t < M; ++t) {
    const float* row = qkv + t * qkv_dim;
    const std::size_t pos = static_cast<std::size_t>(std::max<std::int64_t>(0, pos_ids[t]));
    const std::size_t clamped_pos = max_pos > 0 ? std::min(pos, max_pos - 1) : 0;
    const float* cs = cos_cache + clamped_pos * half;
    const float* sn = sin_cache + clamped_pos * half;
    const std::size_t wpos = kv_write_pos[t];

    for (std::size_t h = 0; h < num_q_heads; ++h) {
      const float* qh = row + h * head_dim;
      float* qo = q_out + t * q_dim + h * head_dim;
      if (qk_norm_before_rope) {
        float ss = 0.0f;
        for (std::size_t d = 0; d < head_dim; ++d) ss += qh[d] * qh[d];
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(head_dim) + eps);
        for (std::size_t d = 0; d < half; ++d) {
          const float x0 = qh[d] * inv * q_norm_weight[d];
          const float x1 = qh[d + half] * inv * q_norm_weight[d + half];
          qo[d] = x0 * cs[d] - x1 * sn[d];
          qo[d + half] = x1 * cs[d] + x0 * sn[d];
        }
      } else {
        for (std::size_t d = 0; d < half; ++d) {
          const float x0 = qh[d];
          const float x1 = qh[d + half];
          tmp[d] = x0 * cs[d] - x1 * sn[d];
          tmp[d + half] = x1 * cs[d] + x0 * sn[d];
        }
        float ss = 0.0f;
        for (std::size_t d = 0; d < head_dim; ++d) ss += tmp[d] * tmp[d];
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(head_dim) + eps);
        for (std::size_t d = 0; d < head_dim; ++d) qo[d] = tmp[d] * inv * q_norm_weight[d];
      }
    }

    for (std::size_t h = 0; h < num_kv_heads; ++h) {
      const float* kh = row + q_dim + h * head_dim;
      const float* vh = row + q_dim + kv_dim + h * head_dim;
      if (qk_norm_before_rope) {
        float ss = 0.0f;
        for (std::size_t d = 0; d < head_dim; ++d) ss += kh[d] * kh[d];
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(head_dim) + eps);
        for (std::size_t d = 0; d < half; ++d) {
          const float x0 = kh[d] * inv * k_norm_weight[d];
          const float x1 = kh[d + half] * inv * k_norm_weight[d + half];
          tmp[d] = x0 * cs[d] - x1 * sn[d];
          tmp[d + half] = x1 * cs[d] + x0 * sn[d];
        }
      } else {
        for (std::size_t d = 0; d < half; ++d) {
          const float x0 = kh[d];
          const float x1 = kh[d + half];
          tmp[d] = x0 * cs[d] - x1 * sn[d];
          tmp[d + half] = x1 * cs[d] + x0 * sn[d];
        }
        float ss = 0.0f;
        for (std::size_t d = 0; d < head_dim; ++d) ss += tmp[d] * tmp[d];
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(head_dim) + eps);
        for (std::size_t d = 0; d < head_dim; ++d) tmp[d] = tmp[d] * inv * k_norm_weight[d];
      }
      const std::size_t dst_off = h * kv_head_stride * head_dim + wpos * head_dim;
      const std::size_t sc_off = h * kv_head_stride + wpos;
      quantizeVecI8(tmp.data(), k_cache_ptrs[t] + dst_off, k_scale_ptrs[t][sc_off]);
      quantizeVecI8(vh, v_cache_ptrs[t] + dst_off, v_scale_ptrs[t][sc_off]);
    }
  }
}

[[maybe_unused]] void gqaAttentionSplitKI8PrefixFallback(
    const float* q_token,
    const std::int8_t* pk,
    const std::uint16_t* pks,
    const std::int8_t* pv,
    const std::uint16_t* pvs,
    std::size_t plen,
    const std::int8_t* sk,
    const std::uint16_t* sks,
    const std::int8_t* sv,
    const std::uint16_t* svs,
    std::size_t slen,
    std::size_t pos_begin,
    std::size_t pos_end,
    std::size_t num_q_in_group,
    std::size_t qh_start,
    std::size_t head_dim,
    float scale,
    float* partial_o,
    float* partial_m,
    float* partial_l) noexcept {
  const std::size_t total = plen + slen;
  const std::size_t pe = std::min(pos_end, total);
  for (std::size_t qg = 0; qg < num_q_in_group; ++qg) {
    const float* q = q_token + (qh_start + qg) * head_dim;
    float* po = partial_o + qg * head_dim;
    std::memset(po, 0, head_dim * sizeof(float));
    float m = -std::numeric_limits<float>::infinity();
    float l = 0.0f;
    for (std::size_t pos = pos_begin; pos < pe; ++pos) {
      const bool in_pref = pos < plen;
      const std::size_t idx = in_pref ? pos : (pos - plen);
      const std::int8_t* kp = (in_pref ? pk : sk) + idx * head_dim;
      const std::int8_t* vp = (in_pref ? pv : sv) + idx * head_dim;
      const float ks = gpu::fp16ToFp32((in_pref ? pks : sks)[idx]);
      const float vs = gpu::fp16ToFp32((in_pref ? pvs : svs)[idx]);
      float dot = 0.0f;
      for (std::size_t d = 0; d < head_dim; ++d) dot += q[d] * static_cast<float>(kp[d]);
      const float score = dot * (ks * scale);
      const float new_m = std::max(m, score);
      const float exp_old = (l > 0.0f) ? std::exp(m - new_m) : 0.0f;
      const float exp_new = std::exp(score - new_m);
      const float wv = exp_new * vs;
      for (std::size_t d = 0; d < head_dim; ++d) {
        po[d] = po[d] * exp_old + wv * static_cast<float>(vp[d]);
      }
      m = new_m;
      l = l * exp_old + exp_new;
    }
    partial_m[qg] = m;
    partial_l[qg] = l;
  }
}

[[maybe_unused]] void gqaAttentionGroupI8PrefixFallback(
    const float* q_token,
    const std::int8_t* pk,
    const std::uint16_t* pks,
    const std::int8_t* pv,
    const std::uint16_t* pvs,
    std::size_t plen,
    const std::int8_t* sk,
    const std::uint16_t* sks,
    const std::int8_t* sv,
    const std::uint16_t* svs,
    std::size_t slen,
    std::size_t num_q_in_group,
    std::size_t qh_start,
    std::size_t head_dim,
    float scale,
    float* attn_token) noexcept {
  const std::size_t total = plen + slen;
  std::vector<float> po(num_q_in_group * head_dim, 0.0f);
  std::vector<float> pm(num_q_in_group, 0.0f);
  std::vector<float> pl(num_q_in_group, 0.0f);
  gqaAttentionSplitKI8PrefixFallback(
      q_token, pk, pks, pv, pvs, plen, sk, sks, sv, svs, slen, 0, total,
      num_q_in_group, qh_start, head_dim, scale, po.data(), pm.data(), pl.data());
  for (std::size_t qg = 0; qg < num_q_in_group; ++qg) {
    const float inv = pl[qg] > 0.0f ? (1.0f / pl[qg]) : 0.0f;
    float* dst = attn_token + (qh_start + qg) * head_dim;
    for (std::size_t d = 0; d < head_dim; ++d) dst[d] = po[qg * head_dim + d] * inv;
  }
}

[[maybe_unused]] void gqaAttentionBatchGroupI8PrefixFallback(
    const float* const* q_tokens,
    const std::size_t* q_valid_suffix_lens,
    std::size_t num_q_tokens,
    const std::int8_t* pk,
    const std::uint16_t* pks,
    const std::int8_t* pv,
    const std::uint16_t* pvs,
    std::size_t plen,
    const std::int8_t* sk,
    const std::uint16_t* sks,
    const std::int8_t* sv,
    const std::uint16_t* svs,
    std::size_t /*max_suffix_len*/,
    std::size_t num_q_in_group,
    std::size_t qh_start,
    std::size_t head_dim,
    float scale,
    float* const* attn_tokens) noexcept {
  for (std::size_t i = 0; i < num_q_tokens; ++i) {
    gqaAttentionGroupI8PrefixFallback(
        q_tokens[i], pk, pks, pv, pvs, plen, sk, sks, sv, svs,
        q_valid_suffix_lens[i], num_q_in_group, qh_start, head_dim, scale, attn_tokens[i]);
  }
}

struct HybridCpuTopology {
  std::vector<int> pcore_phys_cpus;
  std::vector<int> ecore_phys_cpus;
  std::vector<int> worker_cpus;
  std::vector<std::vector<int>> ccd_phys_cpus;
};

#if defined(__linux__)
bool readSysfsLine(const char* path, char* buf, std::size_t buf_size) noexcept {
  std::FILE* f = std::fopen(path, "r");
  if (!f) return false;
  const bool ok = std::fgets(buf, static_cast<int>(buf_size), f) != nullptr;
  std::fclose(f);
  return ok;
}

std::vector<int> parseCpuList(const char* text) {
  std::vector<int> cpus;
  const char* p = text;
  while (*p) {
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ',') ++p;
    if (!*p) break;
    char* end = nullptr;
    long a = std::strtol(p, &end, 10);
    if (end == p) break;
    p = end;
    long b = a;
    if (*p == '-') {
      ++p;
      b = std::strtol(p, &end, 10);
      if (end == p) break;
      p = end;
    }
    if (a >= 0 && b >= a && b < CPU_SETSIZE) {
      for (long c = a; c <= b; ++c) cpus.push_back(static_cast<int>(c));
    }
  }
  return cpus;
}

HybridCpuTopology detectHybridCpuTopology() {
  HybridCpuTopology topo;
  cpu_set_t allowed;
  CPU_ZERO(&allowed);
  const bool have_affinity = (sched_getaffinity(0, sizeof(allowed), &allowed) == 0);
  auto is_allowed = [&](int cpu) {
    return cpu >= 0 && cpu < CPU_SETSIZE && (!have_affinity || CPU_ISSET(cpu, &allowed));
  };

  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
  const int scan_limit = std::min<int>(CPU_SETSIZE, std::max<int>(static_cast<int>(hw) * 2, 256));
  std::vector<int> all_allowed;
  for (int c = 0; c < scan_limit; ++c) {
    if (is_allowed(c)) all_allowed.push_back(c);
  }
  if (all_allowed.empty()) return topo;

  char buf[4096];
  std::vector<int> pcore_candidates;
  if (readSysfsLine("/sys/devices/cpu_core/cpus", buf, sizeof(buf))) {
    for (int c : parseCpuList(buf)) {
      if (is_allowed(c)) pcore_candidates.push_back(c);
    }
  }
  if (pcore_candidates.empty()) {
    std::vector<std::pair<int, long>> scores;
    long max_score = -1;
    bool have_cap_or_freq = false;
    for (int c : all_allowed) {
      char path[128];
      long sc = 1024;
      std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpu_capacity", c);
      if (readSysfsLine(path, buf, sizeof(buf))) {
        sc = std::strtol(buf, nullptr, 10);
        have_cap_or_freq = true;
      } else {
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
        if (readSysfsLine(path, buf, sizeof(buf))) {
          sc = std::strtol(buf, nullptr, 10);
          have_cap_or_freq = true;
        }
      }
      max_score = std::max(max_score, sc);
      scores.push_back({c, sc});
    }
    if (have_cap_or_freq && max_score > 0) {
      for (const auto& [c, sc] : scores) {
        if (sc >= max_score) pcore_candidates.push_back(c);
      }
    } else {
      pcore_candidates = all_allowed;
    }
  }

  std::sort(pcore_candidates.begin(), pcore_candidates.end());
  pcore_candidates.erase(std::unique(pcore_candidates.begin(), pcore_candidates.end()), pcore_candidates.end());

  std::vector<bool> visited(CPU_SETSIZE, false);
  std::vector<int> pcore_ht_siblings;
  for (int c : pcore_candidates) {
    if (visited[c]) continue;
    char sib_path[128];
    std::snprintf(sib_path, sizeof(sib_path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c);
    std::vector<int> group;
    if (readSysfsLine(sib_path, buf, sizeof(buf))) {
      for (int s : parseCpuList(buf)) {
        if (std::binary_search(pcore_candidates.begin(), pcore_candidates.end(), s)) {
          group.push_back(s);
          visited[s] = true;
        }
      }
    }
    if (group.empty()) {
      group.push_back(c);
      visited[c] = true;
    }
    topo.pcore_phys_cpus.push_back(group[0]);
    topo.worker_cpus.push_back(group[0]);
    for (std::size_t i = 1; i < group.size(); ++i) pcore_ht_siblings.push_back(group[i]);
  }

  for (int c : all_allowed) {
    if (visited[c]) continue;
    char sib_path[128];
    std::snprintf(sib_path, sizeof(sib_path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c);
    std::vector<int> group;
    if (readSysfsLine(sib_path, buf, sizeof(buf))) {
      for (int s : parseCpuList(buf)) {
        if (is_allowed(s) && !std::binary_search(pcore_candidates.begin(), pcore_candidates.end(), s)) {
          group.push_back(s);
          visited[s] = true;
        }
      }
    }
    if (group.empty()) {
      group.push_back(c);
      visited[c] = true;
    }
    topo.ecore_phys_cpus.push_back(group[0]);
    topo.worker_cpus.push_back(group[0]);
  }
  for (int s : pcore_ht_siblings) topo.worker_cpus.push_back(s);

  // Detect L3 cache domains (CCDs on AMD Zen / multi-socket / clusters).
  std::vector<std::string> l3_keys;
  for (int c : topo.pcore_phys_cpus) {
    char l3_path[128];
    std::snprintf(l3_path, sizeof(l3_path), "/sys/devices/system/cpu/cpu%d/cache/index3/shared_cpu_list", c);
    std::string key = "0";
    if (readSysfsLine(l3_path, buf, sizeof(buf))) {
      key = buf;
      while (!key.empty() && (key.back() == '\n' || key.back() == '\r')) key.pop_back();
    }
    auto it = std::find(l3_keys.begin(), l3_keys.end(), key);
    if (it == l3_keys.end()) {
      l3_keys.push_back(key);
      topo.ccd_phys_cpus.push_back({c});
    } else {
      topo.ccd_phys_cpus[static_cast<std::size_t>(it - l3_keys.begin())].push_back(c);
    }
  }
  return topo;
}

const HybridCpuTopology& hostTopology() {
  static const HybridCpuTopology topo = detectHybridCpuTopology();
  return topo;
}

void pinThreadToCpu(int cpu) noexcept {
  if (cpu < 0 || cpu >= CPU_SETSIZE) return;
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}
#endif

int computeAutoCpuThreads() noexcept {
#if defined(__linux__)
  const auto& topo = hostTopology();
  const std::size_t phys_total = topo.pcore_phys_cpus.size() + topo.ecore_phys_cpus.size();
  if (phys_total > 0) {
    return static_cast<int>(phys_total);
  }
#endif
  const unsigned cores = std::thread::hardware_concurrency();
  if (cores == 0) return 4;
  if (cores >= 12) {
    return std::min<int>(8, std::max<int>(1, static_cast<int>(cores) - 6));
  }
  return std::max<int>(1, static_cast<int>(cores) - 1);
}

class CpuDraftMatcher {
 public:
  CpuDraftMatcher() = default;

  template <typename T>
  void reset(const std::vector<T>& draft_ids) {
    draft_.clear();
    unigram_.clear();
    bigram_.clear();
    visited_.clear();
    cursor_ = 0;
    consec_zero_skip_ = 0;
    last_was_skip1_ = false;
    last_was_hold_ = false;
    backoff_one_step_ = false;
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

  template <typename StopFn>
  bool atEnd(StopFn&& is_stop) const noexcept {
    return cursor_ >= draft_.size() || is_stop(draft_[cursor_]);
  }

  void advance(std::size_t accepted) noexcept {
    if (accepted > 0) {
      for (std::size_t k = 0; k < accepted && (cursor_ + k) < visited_.size(); ++k) {
        visited_[cursor_ + k] = 1;
      }
      cursor_ = std::min(draft_.size(), cursor_ + accepted);
      consec_zero_skip_ = 0;
      last_was_skip1_ = false;
      last_was_hold_ = false;
      backoff_one_step_ = false;
    } else if (last_was_skip1_ || last_was_hold_) {
      last_was_skip1_ = false;
      last_was_hold_ = false;
      ++consec_zero_skip_;
      if (consec_zero_skip_ >= 3) {
        backoff_one_step_ = true;
      }
    }
  }

  template <typename StopFn, typename OutVec>
  bool propose(
      std::int32_t prev_tok,
      bool has_prev,
      std::int32_t cur_tok,
      std::size_t k_budget,
      StopFn&& is_stop,
      OutVec& out_draft,
      bool allow_skip1 = false) {
    out_draft.clear();
    last_was_skip1_ = false;
    last_was_hold_ = false;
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
    if (has_prev) {
      const std::uint64_t key =
          (static_cast<std::uint64_t>(static_cast<std::uint32_t>(prev_tok)) << 32) |
          static_cast<std::uint64_t>(static_cast<std::uint32_t>(cur_tok));
      auto bit = bigram_.find(key);
      if (bit != bigram_.end()) {
        match_pos = pickNearest(bit->second, allow_skip1 ? 16 : 32, false, false);
        if (match_pos >= draft_.size() && !allow_skip1) {
          match_pos = pickNearest(bit->second, 0, true, true);
        }
      }
    }
    if (match_pos >= draft_.size()) {
      auto uit = unigram_.find(cur_tok);
      if (uit != unigram_.end()) {
        // Under high-margin skip realignment, keep unigram resync local (<=4 tokens)
        // so common tokens do not jump past realignable suffixes; fall back wider otherwise.
        match_pos = pickNearest(uit->second, allow_skip1 ? 4 : 24, false, allow_skip1);
        if (match_pos >= draft_.size() && !allow_skip1) {
          match_pos = pickNearest(uit->second, 0, false, true);
          if (match_pos >= draft_.size()) {
            match_pos = pickNearest(uit->second, 0, true, true);
          }
        }
      }
    }

    if (match_pos + 1 < draft_.size()) {
      visited_[match_pos] = 1;
      cursor_ = match_pos + 1;
      consec_zero_skip_ = 0;
      backoff_one_step_ = false;
    } else if (allow_skip1) {
      if (backoff_one_step_) {
        backoff_one_step_ = false;
        consec_zero_skip_ = 0;
        if (cursor_ < draft_.size()) ++cursor_;
        return false;
      }
      if (consec_zero_skip_ == 1) {
        // 1-to-2 BPE split test: hold cursor_ after previous skip-1 so draft_[cursor_..] aligns.
        if (cursor_ >= draft_.size()) return false;
        last_was_hold_ = true;
      } else {
        // skip-1 (consec_zero_skip_==0) or skip-2 (consec_zero_skip_==2).
        if (cursor_ + 1 >= draft_.size()) return false;
        cursor_ = cursor_ + 1;
        last_was_skip1_ = true;
      }
    } else {
      return false;
    }

    const std::size_t avail = std::min(k_budget, draft_.size() - cursor_);
    for (std::size_t d = 0; d < avail; ++d) {
      const auto dt = draft_[cursor_ + d];
      if (is_stop(dt)) break;
      out_draft.push_back(static_cast<typename OutVec::value_type>(dt));
    }
    if (out_draft.empty()) {
      last_was_skip1_ = false;
      last_was_hold_ = false;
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
  std::size_t consec_zero_skip_ = 0;
  bool last_was_skip1_ = false;
  bool last_was_hold_ = false;
  bool backoff_one_step_ = false;
};

}  // namespace

void HugeBuffer::allocate(std::size_t bytes, bool hugepage) {
  reset();
  if (bytes == 0) return;
#if defined(__linux__)
  const std::size_t aligned = ((bytes + 4095u) / 4096u) * 4096u;
  if (hugepage && bytes >= (2u << 20)) {
    constexpr std::size_t kHuge = 2u << 20;
    void* raw = mmap(nullptr, aligned + kHuge, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw != MAP_FAILED) {
      const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(raw);
      const std::uintptr_t aligned_addr = (base + kHuge - 1u) & ~(static_cast<std::uintptr_t>(kHuge) - 1u);
      const std::size_t head = aligned_addr - base;
      const std::size_t tail = (base + aligned + kHuge) - (aligned_addr + aligned);
      if (head > 0) munmap(raw, head);
      if (tail > 0) munmap(reinterpret_cast<void*>(aligned_addr + aligned), tail);
      ptr_ = reinterpret_cast<std::uint8_t*>(aligned_addr);
      size_ = aligned;
      is_mmap_ = true;
#ifdef MADV_HUGEPAGE
      (void)madvise(ptr_, size_, MADV_HUGEPAGE);
#endif
      return;
    }
  }
  const std::size_t a64 = alignUp64(bytes);
  void* p = nullptr;
  if (posix_memalign(&p, 64, a64) != 0 || !p) throw std::bad_alloc();
  std::memset(p, 0, a64);
  ptr_ = static_cast<std::uint8_t*>(p);
  size_ = a64;
  is_mmap_ = false;
#elif defined(_WIN32)
  (void)hugepage;
  const std::size_t a64 = alignUp64(bytes);
  void* p = _aligned_malloc(a64, 64);
  if (!p) throw std::bad_alloc();
  std::memset(p, 0, a64);
  ptr_ = static_cast<std::uint8_t*>(p);
  size_ = a64;
  is_mmap_ = false;
#else
  (void)hugepage;
  const std::size_t a64 = alignUp64(bytes);
  void* p = std::aligned_alloc(64, a64);
  if (!p) throw std::bad_alloc();
  std::memset(p, 0, a64);
  ptr_ = static_cast<std::uint8_t*>(p);
  size_ = a64;
  is_mmap_ = false;
#endif
}

void HugeBuffer::reset() noexcept {
  if (!ptr_) return;
#if defined(__linux__)
  if (is_mmap_) {
    munmap(ptr_, size_);
  } else {
    std::free(ptr_);
  }
#elif defined(_WIN32)
  _aligned_free(ptr_);
#else
  std::free(ptr_);
#endif
  ptr_ = nullptr;
  size_ = 0;
  is_mmap_ = false;
}

class SpinBarrierPool {
 public:
  struct alignas(64) PhaseBarrier {
    std::atomic<std::uint64_t> arrived{0};
    alignas(64) std::atomic<std::uint64_t> phase{0};
    alignas(64) std::atomic<std::size_t> dyn_next{0};
  };

  struct TeamShared {
    PhaseBarrier pb;
    std::size_t moe_k_active = 0;
  };

  struct TeamCtx {
    int tid = 0;
    int aw = 1;
    bool use_dyn = false;
    std::uint64_t local_phase = 1;
    TeamShared* shared = nullptr;

    void barrier() noexcept {
      if (aw <= 1) {
        shared->pb.dyn_next.store(0, std::memory_order_relaxed);
        return;
      }
      auto& pb = shared->pb;
      if (pb.arrived.fetch_add(1, std::memory_order_acq_rel) == static_cast<std::uint64_t>(aw - 1)) {
        pb.dyn_next.store(0, std::memory_order_relaxed);
        pb.arrived.store(0, std::memory_order_relaxed);
        pb.phase.store(local_phase, std::memory_order_release);
      } else {
        std::uint32_t spins = 0;
        while (pb.phase.load(std::memory_order_acquire) != local_phase) {
          if (++spins >= 32768) {
            std::this_thread::yield();
            spins = 0;
          } else {
            cpuPause();
          }
        }
      }
      local_phase ^= 1;
    }

    void staticRange(std::size_t total, std::size_t align, std::size_t& rb, std::size_t& re) const noexcept {
      if (aw <= 1 || total == 0) {
        rb = 0;
        re = total;
        return;
      }
      const std::size_t units = (total + align - 1) / align;
      const std::size_t u_per = (units + static_cast<std::size_t>(aw) - 1) / static_cast<std::size_t>(aw);
      rb = std::min(total, static_cast<std::size_t>(tid) * u_per * align);
      re = std::min(total, (static_cast<std::size_t>(tid) + 1) * u_per * align);
    }

    template <typename Fn>
    void rangeAdaptive(std::size_t total, std::size_t align_step, std::size_t dyn_tile, Fn&& fn) const {
      if (total == 0) return;
      if (aw <= 1 || total <= align_step) {
        if (tid == 0) fn(0, total);
        return;
      }
      if (!use_dyn) {
        std::size_t rb = 0, re = 0;
        staticRange(total, align_step, rb, re);
        if (rb < re) fn(rb, re);
        return;
      }
      const std::size_t tile = std::max<std::size_t>(
          align_step, ((dyn_tile + align_step - 1) / align_step) * align_step);
      const std::size_t ntiles = (total + tile - 1) / tile;
      while (true) {
        const std::size_t tb = shared->pb.dyn_next.fetch_add(1, std::memory_order_relaxed);
        if (tb >= ntiles) break;
        const std::size_t rb = tb * tile;
        const std::size_t re = std::min(total, rb + tile);
        if (rb < re) fn(rb, re);
      }
    }

    template <typename Fn>
    void dynamicTasks(std::size_t total, Fn&& fn) const {
      if (total == 0) return;
      if (aw <= 1) {
        if (tid == 0) {
          for (std::size_t i = 0; i < total; ++i) fn(i);
        }
        return;
      }
      if (!use_dyn && total <= static_cast<std::size_t>(aw)) {
        if (static_cast<std::size_t>(tid) < total) fn(static_cast<std::size_t>(tid));
        return;
      }
      while (true) {
        const std::size_t idx = shared->pb.dyn_next.fetch_add(1, std::memory_order_relaxed);
        if (idx >= total) break;
        fn(idx);
      }
    }

    template <typename Fn>
    void forRange(std::size_t total, Fn&& fn) const {
      if (total == 0) return;
      if (aw <= 1 || total == 1) {
        if (tid == 0) {
          for (std::size_t i = 0; i < total; ++i) fn(i);
        }
        return;
      }
      if (use_dyn && total >= static_cast<std::size_t>(aw)) {
        dynamicTasks(total, std::forward<Fn>(fn));
        return;
      }
      const std::size_t chunk = (total + static_cast<std::size_t>(aw) - 1) / static_cast<std::size_t>(aw);
      const std::size_t b = static_cast<std::size_t>(tid) * chunk;
      const std::size_t e = std::min(total, b + chunk);
      for (std::size_t i = b; i < e; ++i) fn(i);
    }
  };

  explicit SpinBarrierPool(int nthreads) : nthreads_(std::max(1, nthreads)), pcore_threads_(nthreads_) {
#if defined(__linux__)
    const auto& topo = hostTopology();
    worker_cpus_ = topo.worker_cpus;
    if (!topo.pcore_phys_cpus.empty()) {
      pcore_threads_ = std::min(nthreads_, static_cast<int>(topo.pcore_phys_cpus.size()));
    }
#elif defined(MTRAN_LLM_HAS_HW_HELPERS)
    const int pc = ops::detectPcoreCount();
    if (pc > 0) pcore_threads_ = std::min(nthreads_, pc);
#endif
    initPool();
  }

  SpinBarrierPool(const std::vector<int>& pinned_cpus, int pcore_count)
      : nthreads_(std::max<int>(1, static_cast<int>(pinned_cpus.size()))),
        pcore_threads_(std::min(nthreads_, std::max(1, pcore_count))),
        worker_cpus_(pinned_cpus) {
    initPool();
  }

  ~SpinBarrierPool() noexcept {
    stop_.store(true, std::memory_order_seq_cst);
    keep_pcore_spinning_.store(false, std::memory_order_release);
    keep_ecore_spinning_.store(false, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(pcore_mu_);
      pcore_cv_.notify_all();
    }
    {
      std::lock_guard<std::mutex> lk(ecore_mu_);
      ecore_cv_.notify_all();
    }
    for (auto& t : workers_) {
      if (t.joinable()) t.join();
    }
  }

  int numThreads() const noexcept { return nthreads_; }
  int pcoreThreads() const noexcept { return pcore_threads_; }

  int activeWorkersForTokens(std::size_t M) const noexcept {
    return (M >= 12) ? nthreads_ : pcore_threads_;
  }

  class MainPinGuard {
   public:
    explicit MainPinGuard(const SpinBarrierPool* pool) noexcept {
      applyWorkerQos();
#if defined(__linux__)
      if (pool && !pool->worker_cpus_.empty()) {
        CPU_ZERO(&prev_);
        if (sched_getaffinity(0, sizeof(prev_), &prev_) == 0) {
          saved_ = true;
          pinThreadToCpu(pool->worker_cpus_[0]);
        }
      }
#else
      (void)pool;
#endif
    }
    ~MainPinGuard() noexcept {
#if defined(__linux__)
      if (saved_) {
        (void)sched_setaffinity(0, sizeof(prev_), &prev_);
      }
#endif
    }
   private:
#if defined(__linux__)
    cpu_set_t prev_{};
    bool saved_ = false;
#endif
  };

  void setSpinning(bool spin, bool spin_ecores = false) noexcept {
    keep_pcore_spinning_.store(spin, std::memory_order_release);
    keep_ecore_spinning_.store(spin && spin_ecores, std::memory_order_release);
    if (spin && pcore_parked_.load(std::memory_order_seq_cst) > 0) {
      std::lock_guard<std::mutex> lk(pcore_mu_);
      pcore_cv_.notify_all();
    }
    if (spin && spin_ecores && ecore_parked_.load(std::memory_order_seq_cst) > 0) {
      std::lock_guard<std::mutex> lk(ecore_mu_);
      ecore_cv_.notify_all();
    }
  }

  template <typename Fn>
  void runTeam(int active_workers, bool use_dyn, Fn&& fn) {
    const int aw = resolveWorkers(active_workers);
    TeamShared shared;
    if (aw <= 1) {
      TeamCtx ctx{0, 1, false, 1, &shared};
      fn(ctx);
      return;
    }
    using FnType = std::remove_reference_t<Fn>;
    struct TeamWrap {
      FnType* f;
      TeamShared* shared;
      bool use_dyn;
    } wrap{&fn, &shared, use_dyn};

    auto thunk = [](void* raw, int tid, int nthreads) {
      auto* w = static_cast<TeamWrap*>(raw);
      TeamCtx ctx{tid, nthreads, w->use_dyn, 1, w->shared};
      (*w->f)(ctx);
    };
    dispatch(thunk, &wrap, aw);
  }

  template <typename Fn>
  void parallelFor(std::size_t total, Fn&& fn, int active_workers = -1) {
    if (total == 0) return;
    const int aw = resolveWorkers(active_workers);
    if (aw <= 1 || total == 1) {
      for (std::size_t i = 0; i < total; ++i) fn(i);
      return;
    }
    using FnType = std::remove_reference_t<Fn>;
    struct Ctx {
      FnType* f;
      std::size_t total;
    } ctx{&fn, total};

    auto thunk = [](void* raw, int tid, int nthreads) {
      auto* c = static_cast<Ctx*>(raw);
      const std::size_t chunk = (c->total + static_cast<std::size_t>(nthreads) - 1) / static_cast<std::size_t>(nthreads);
      const std::size_t begin = static_cast<std::size_t>(tid) * chunk;
      const std::size_t end = std::min(c->total, begin + chunk);
      for (std::size_t i = begin; i < end; ++i) (*c->f)(i);
    };
    dispatch(thunk, &ctx, aw);
  }

  template <typename Fn>
  void parallelForDynamic(std::size_t total, std::size_t chunk_size, Fn&& fn, int active_workers = -1) {
    if (total == 0) return;
    const std::size_t csz = std::max<std::size_t>(1, chunk_size);
    const int aw = resolveWorkers(active_workers);
    if (aw <= 1 || total <= csz) {
      fn(0, 0, total);
      return;
    }
    using FnType = std::remove_reference_t<Fn>;
    dyn_next_.store(0, std::memory_order_relaxed);
    struct Ctx {
      FnType* f;
      std::size_t total;
      std::size_t chunk;
      std::atomic<std::size_t>* next;
    } ctx{&fn, total, csz, &dyn_next_};

    auto thunk = [](void* raw, int tid, int) {
      auto* c = static_cast<Ctx*>(raw);
      while (true) {
        const std::size_t b = c->next->fetch_add(c->chunk, std::memory_order_relaxed);
        if (b >= c->total) break;
        const std::size_t e = std::min(c->total, b + c->chunk);
        (*c->f)(tid, b, e);
      }
    };
    dispatch(thunk, &ctx, aw);
  }

  ops::ParallelInvoker invoker(int active_workers = -1) noexcept {
    auto run = [](void* raw, std::size_t total, void (*fn)(void*, std::size_t), void* usr) {
      auto* st = static_cast<InvokerState*>(raw);
      SpinBarrierPool* self = st->pool;
      const int aw = st->aw;
      if (aw > self->pcore_threads_ && total > static_cast<std::size_t>(aw)) {
        self->parallelForDynamic(
            total,
            1,
            [&](int, std::size_t b, std::size_t e) {
              for (std::size_t idx = b; idx < e; ++idx) fn(usr, idx);
            },
            aw);
      } else {
        self->parallelFor(total, [&](std::size_t idx) { fn(usr, idx); }, aw);
      }
    };
    const int aw = resolveWorkers(active_workers);
    return ops::ParallelInvoker{aw > pcore_threads_ ? &inv_all_ : &inv_pcore_, run};
  }

 private:
  struct InvokerState {
    SpinBarrierPool* pool = nullptr;
    int aw = 1;
  };

  void initPool() {
    inv_pcore_ = InvokerState{this, pcore_threads_};
    inv_all_ = InvokerState{this, nthreads_};
    workers_.reserve(static_cast<std::size_t>(nthreads_ - 1));
    for (int tid = 1; tid < nthreads_; ++tid) {
      workers_.emplace_back([this, tid] { workerLoop(tid); });
    }
  }

  int resolveWorkers(int requested) const noexcept {
    const int w = requested > 0 ? std::min(requested, nthreads_) : nthreads_;
    return (w > pcore_threads_) ? nthreads_ : pcore_threads_;
  }

  void dispatch(void (*fn)(void*, int, int), void* ctx, int aw) {
    const bool wake_e = (aw > pcore_threads_);
    fn_ = fn;
    ctx_ = ctx;
    active_nthreads_ = aw;
    done_count_.store(0, std::memory_order_release);
    const std::uint64_t pgen = pcore_gen_.load(std::memory_order_relaxed) + 1;
    pcore_gen_.store(pgen, std::memory_order_seq_cst);
    if (pcore_parked_.load(std::memory_order_seq_cst) > 0) {
      std::lock_guard<std::mutex> lk(pcore_mu_);
      pcore_cv_.notify_all();
    }
    if (wake_e) {
      const std::uint64_t egen = ecore_gen_.load(std::memory_order_relaxed) + 1;
      ecore_gen_.store(egen, std::memory_order_seq_cst);
      if (ecore_parked_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(ecore_mu_);
        ecore_cv_.notify_all();
      }
    }
    fn(ctx, 0, aw);
    std::uint32_t spins = 0;
    while (done_count_.load(std::memory_order_acquire) < static_cast<std::uint64_t>(aw - 1)) {
      if (++spins >= 4096) {
        std::this_thread::yield();
        spins = 0;
      } else {
        cpuPause();
      }
    }
  }

  void workerLoop(int tid) {
    applyWorkerQos();
#if defined(__linux__)
    if (!worker_cpus_.empty()) {
      pinThreadToCpu(worker_cpus_[static_cast<std::size_t>(tid) % worker_cpus_.size()]);
    }
#endif
    const bool is_ecore = (tid >= pcore_threads_);
    std::atomic<std::uint64_t>& gen_ref = is_ecore ? ecore_gen_ : pcore_gen_;
    std::atomic<std::uint64_t>& parked_ref = is_ecore ? ecore_parked_ : pcore_parked_;
    std::atomic<bool>& spin_ref = is_ecore ? keep_ecore_spinning_ : keep_pcore_spinning_;
    std::mutex& mu_ref = is_ecore ? ecore_mu_ : pcore_mu_;
    std::condition_variable& cv_ref = is_ecore ? ecore_cv_ : pcore_cv_;

    std::uint64_t next_gen = 1;
    while (true) {
      bool ready = false;
      for (int s = 0; s < 100000; ++s) {
        if (stop_.load(std::memory_order_acquire)) return;
        if (gen_ref.load(std::memory_order_acquire) >= next_gen) {
          ready = true;
          break;
        }
        if (!spin_ref.load(std::memory_order_relaxed)) break;
        if ((s & 4095) == 4095) {
          std::this_thread::yield();
        } else {
          cpuPause();
        }
      }
      if (!ready) {
        parked_ref.fetch_add(1, std::memory_order_seq_cst);
        {
          std::unique_lock<std::mutex> lk(mu_ref);
          cv_ref.wait(lk, [&] {
            return stop_.load(std::memory_order_acquire) ||
                   gen_ref.load(std::memory_order_seq_cst) >= next_gen;
          });
        }
        parked_ref.fetch_sub(1, std::memory_order_relaxed);
        if (stop_.load(std::memory_order_acquire)) return;
      }
      fn_(ctx_, tid, active_nthreads_);
      ++next_gen;
      done_count_.fetch_add(1, std::memory_order_release);
    }
  }

  int nthreads_ = 1;
  int pcore_threads_ = 1;
  InvokerState inv_pcore_;
  InvokerState inv_all_;
  std::vector<int> worker_cpus_;
  std::vector<std::thread> workers_;
  void (*fn_)(void*, int, int) = nullptr;
  void* ctx_ = nullptr;
  int active_nthreads_ = 1;
  alignas(64) std::atomic<std::uint64_t> pcore_gen_{0};
  alignas(64) std::atomic<std::uint64_t> ecore_gen_{0};
  alignas(64) std::atomic<std::uint64_t> done_count_{0};
  alignas(64) std::atomic<std::uint64_t> pcore_parked_{0};
  alignas(64) std::atomic<std::uint64_t> ecore_parked_{0};
  alignas(64) std::atomic<std::size_t> dyn_next_{0};
  std::atomic<bool> keep_pcore_spinning_{false};
  std::atomic<bool> keep_ecore_spinning_{false};
  std::atomic<bool> stop_{false};
  std::mutex pcore_mu_;
  std::condition_variable pcore_cv_;
  std::mutex ecore_mu_;
  std::condition_variable ecore_cv_;
};

DirectCpuLlmEngine::DirectCpuLlmEngine() = default;

DirectCpuLlmEngine::~DirectCpuLlmEngine() noexcept {
  close();
}

bool DirectCpuLlmEngine::canUseDirect(const std::string& modelPath, const std::string& provider) noexcept {
  if (!provider.empty() && provider != "cpu") return false;
  const char* force_ort = std::getenv("MT_HY_MT3_FORCE_ORT");
  if (force_ort && std::strcmp(force_ort, "1") == 0) return false;
  try {
    const std::string dir = gpu::resolveModelDir(modelPath);
    std::error_code ec;
    return std::filesystem::exists(dir + "/manifest.json", ec) &&
           std::filesystem::exists(dir + "/model.onnx.data", ec);
  } catch (...) {
    return false;
  }
}

void DirectCpuLlmEngine::close() noexcept {
  ccd_pools_.clear();
  pool_.reset();
  scratches_.clear();
  full_vocab_lm_.reset();
  shortlist_lru_.clear();
  prefix_lru_.clear();
  slot_prefixes_.clear();
  slot_prefix_lens_.clear();
  slot_kvs_.clear();
  layers_.clear();
  packed_weights_arena_.reset();
  moe_archive_.reset();
  mapped_.close();
  early_exit_lens_ = {};
  early_exit_layer_ = 0;
  initialized_ = false;
  kv_seq_cap_ = 0;
  any_mod4_weights_ = false;
}

void DirectCpuLlmEngine::init(const std::string& modelPath, const LlmSessionOptions& options) {
  close();
  const std::string dir = gpu::resolveModelDir(modelPath);
  manifest_ = gpu::loadManifest(dir);
  cfg_ = manifest_.config;

  const bool moe_arch = gpu::isMoeArch(cfg_.arch) || cfg_.numExperts > 0;
  if (cfg_.arch != "hunyuan-dense" && !moe_arch) {
    throw std::runtime_error("Unsupported model arch in DirectCpuLlmEngine: " + cfg_.arch);
  }

  mapped_.open(dir + "/model.onnx.data");

  auto getSlicePtr = [&](const std::string& name, const gpu::TensorSlice** out_ts = nullptr) -> const std::uint8_t* {
    auto it = manifest_.tensors.find(name);
    if (it == manifest_.tensors.end()) throw std::runtime_error("Missing tensor in manifest: " + name);
    if (out_ts) *out_ts = &it->second;
    return mapped_.slicePtr(it->second, name);
  };
  auto getOptPtr = [&](const std::string& name, const gpu::TensorSlice** out_ts = nullptr) -> const std::uint8_t* {
    auto it = manifest_.tensors.find(name);
    if (it == manifest_.tensors.end()) return nullptr;
    if (out_ts) *out_ts = &it->second;
    return mapped_.slicePtr(it->second, name);
  };

  emb_q4_ = getSlicePtr("emb_q4");
  emb_s_ = reinterpret_cast<const float*>(getSlicePtr("emb_scales"));

  const auto& emb_ts = manifest_.tensors.at("emb_q4");
  const auto& lm_ts = manifest_.tensors.at("lm_head_q4");
  if (lm_ts.offset == emb_ts.offset) {
    lm_q4_ = emb_q4_;
    lm_s_ = emb_s_;
  } else {
    lm_q4_ = getSlicePtr("lm_head_q4");
    lm_s_ = reinterpret_cast<const float*>(getSlicePtr("lm_head_scales"));
  }

  const gpu::TensorSlice* cos_ts = nullptr;
  cos_ = reinterpret_cast<const float*>(getSlicePtr("cos_cache", &cos_ts));
  sin_ = reinterpret_cast<const float*>(getSlicePtr("sin_cache"));
  max_pos_ = cos_ts && !cos_ts->dims.empty() ? static_cast<std::size_t>(cos_ts->dims[0]) : 0;
  final_ln_ = reinterpret_cast<const float*>(getSlicePtr("final_ln"));

  if (moe_arch) {
    const std::string experts_path = dir + "/experts.mtran.bin";
    if (std::filesystem::exists(experts_path)) {
      moe_archive_ = ops::MmapMoeManager::instance().get(experts_path);
    }
  }

  const std::size_t H = static_cast<std::size_t>(cfg_.hiddenSize);
  const std::size_t q_dim = static_cast<std::size_t>(cfg_.numAttentionHeads) * static_cast<std::size_t>(cfg_.headDim);
  const std::size_t kv_dim = static_cast<std::size_t>(cfg_.numKeyValueHeads) * static_cast<std::size_t>(cfg_.headDim);
  const std::size_t qkv_dim = q_dim + 2 * kv_dim;

  auto detectBits = [](const gpu::TensorSlice* ts, const std::string& name, std::size_t rows, std::size_t cols) -> QuantKind {
    if (ts) {
      if (!ts->qformat.empty()) {
        if (ts->qformat == "q2_g16" || ts->qformat == "Q2_G16") return QuantKind::Q2G16;
        if (ts->qformat.rfind("q2", 0) == 0 || ts->qformat.rfind("Q2", 0) == 0) return QuantKind::Q2;
        if (ts->qformat.rfind("q3", 0) == 0 || ts->qformat.rfind("Q3", 0) == 0) return QuantKind::Q3;
        if (ts->qformat.rfind("q4", 0) == 0 || ts->qformat.rfind("Q4", 0) == 0) return QuantKind::Q4;
      }
      if (rows > 0 && cols >= 64) {
        const std::size_t nb = cols / 64;
        if (ts->length == rows * nb * 20) return QuantKind::Q2G16;
        if (ts->length == rows * nb * 16) return QuantKind::Q2;
        if (ts->length == rows * nb * 24) return QuantKind::Q3;
        if (ts->length == rows * nb * 32) return QuantKind::Q4;
      }
      if (ts->bits == 2) return QuantKind::Q2;
      if (ts->bits == 3) return QuantKind::Q3;
      if (ts->bits == 4) return QuantKind::Q4;
    }
    if (name.size() >= 7 && name.compare(name.size() - 7, 7, "_q2_g16") == 0) return QuantKind::Q2G16;
    if (name.size() >= 3 && name.compare(name.size() - 3, 3, "_q2") == 0) return QuantKind::Q2;
    if (name.size() >= 3 && name.compare(name.size() - 3, 3, "_q3") == 0) return QuantKind::Q3;
    return QuantKind::Q4;
  };

  auto loadMatrix = [&](const std::string& prefix, const std::string& op, std::size_t rows, std::size_t cols,
                        const gpu::TensorSlice** out_qts = nullptr) -> MatrixWeight {
    MatrixWeight w;
    const gpu::TensorSlice* qts = nullptr;
    std::string qname = prefix + op + "_q4";
    w.raw_q = getOptPtr(qname, &qts);
    if (!w.raw_q) {
      qname = prefix + op + "_q3";
      w.raw_q = getOptPtr(qname, &qts);
    }
    if (!w.raw_q) {
      qname = prefix + op + "_q2";
      w.raw_q = getOptPtr(qname, &qts);
    }
    if (!w.raw_q) {
      qname = prefix + op + "_q2_g16";
      w.raw_q = getOptPtr(qname, &qts);
    }
    if (!w.raw_q) {
      throw std::runtime_error("Missing quantized weight tensor in manifest: " + prefix + op);
    }
    if (out_qts) *out_qts = qts;
    const gpu::TensorSlice* sts = nullptr;
    w.raw_s = getSlicePtr(prefix + op + "_scales", &sts);
    w.raw_fp16_s = (sts && sts->dtype == "float16");
    w.rows = rows;
    w.cols = cols;
    w.kind = detectBits(qts, qname, rows, cols);
    if (w.kind != QuantKind::Q4) any_mod4_weights_ = true;
    return w;
  };

  const std::size_t L = static_cast<std::size_t>(cfg_.numHiddenLayers);
  layers_.resize(L);
  max_inter_ = cfg_.intermediateSize;
  for (std::size_t i = 0; i < L; ++i) {
    const std::string p = "l" + std::to_string(i) + "_";
    auto& ly = layers_[i];
    ly.ln1 = reinterpret_cast<const float*>(getSlicePtr(p + "ln1"));
    ly.ln2 = reinterpret_cast<const float*>(getSlicePtr(p + "ln2"));
    ly.qn = reinterpret_cast<const float*>(getSlicePtr(p + "qn"));
    ly.kn = reinterpret_cast<const float*>(getSlicePtr(p + "kn"));
    ly.qkv = loadMatrix(p, "qkv", qkv_dim, H);
    ly.qkv_bias = reinterpret_cast<const float*>(getOptPtr(p + "qkv_bias"));
    ly.o = loadMatrix(p, "o", H, q_dim);

    const gpu::TensorSlice* gu_ts = nullptr;
    ly.gu = loadMatrix(p, "gu", 0, H, &gu_ts);
    ly.inter = (gu_ts && !gu_ts->dims.empty())
        ? static_cast<int>(gu_ts->dims[0] / 2)
        : cfg_.intermediateSize;
    ly.gu.rows = 2 * static_cast<std::size_t>(ly.inter);
    ly.gu.kind = detectBits(gu_ts, p + "gu", ly.gu.rows, H);
    if (ly.gu.kind != QuantKind::Q4) any_mod4_weights_ = true;

    ly.d = loadMatrix(p, "d", H, static_cast<std::size_t>(ly.inter));
    max_inter_ = std::max(max_inter_, ly.inter);

    const bool layer_has_moe = moe_archive_ &&
        static_cast<int>(i) >= cfg_.firstMoeLayer &&
        static_cast<std::uint32_t>(i) < moe_archive_->header().numLayers &&
        moe_archive_->header().layerOffsets[i] != 0;
    if (layer_has_moe) {
      const auto* rw = reinterpret_cast<const float*>(getOptPtr(p + "router_w"));
      if (rw) {
        ly.is_moe = true;
        ly.router_w = rw;
        ly.router_bias = reinterpret_cast<const float*>(getOptPtr(p + "router_bias"));
      }
    }
  }

  intra_op_threads_ = options.intraOpThreads > 0 ? options.intraOpThreads : computeAutoCpuThreads();
  mem_limit_mb_ = options.memLimitMb;
  const int env_pcap = readEnvInt("MTRAN_LLM_PREFIX_CACHE_CAPACITY", -1);
  prefix_cache_capacity_ = env_pcap >= 0 ? static_cast<std::size_t>(env_pcap) : options.prefixCacheCapacity;
  moe_topk_threshold_ = options.moeTopKThreshold < 1.0f
      ? options.moeTopKThreshold
      : readEnvFloat("MTRAN_LLM_MOE_TOPK_THRESHOLD", 1.0f);
  const int env_min_k = readEnvInt("MTRAN_LLM_MOE_MIN_TOPK", -1);
  moe_min_topk_ = (options.moeMinTopK != 2) ? options.moeMinTopK : (env_min_k > 0 ? env_min_k : options.moeMinTopK);
  spec_judge_margin_ = std::max(0.0f, readEnvFloat("MTRAN_LLM_SPEC_JUDGE_MARGIN", 0.0f));
  default_exit_layer_ = options.exitLayer > 0 ? options.exitLayer : std::max(0, readEnvInt("MTRAN_LLM_EXIT_LAYER", 0));

  const std::string kvq_env = readEnvStr("MTRAN_LLM_KV_QUANT");
  const std::string kvq_eff = !kvq_env.empty() ? kvq_env : options.kvQuant;
  use_int8_kv_ = (kvq_eff == "i8" || kvq_eff == "int8" || kvq_eff == "INT8");

  ccd_shard_mode_ = readEnvInt("MTRAN_LLM_CCD_SHARD", -1);
  b1_single_ccd_ = readEnvInt("MTRAN_LLM_B1_SINGLE_CCD", -1);

  {
    std::error_code lens_ec;
    const std::string lens_path = dir + "/early_exit_lens.bin";
    const int env_ee = readEnvInt("MTRAN_LLM_EARLY_EXIT_LAYER", -1);
    if (env_ee != 0 && std::filesystem::exists(lens_path, lens_ec)) {
      std::ifstream lf(lens_path, std::ios::binary);
      EarlyExitLensHeader hdr{};
      if (lf && lf.read(reinterpret_cast<char*>(&hdr), sizeof(hdr)) &&
          std::memcmp(hdr.magic, "MTRLENS1", 8) == 0 &&
          hdr.version == 1 &&
          hdr.hiddenSize == H &&
          hdr.layerK > 0 && hdr.layerK < L) {
        EarlyExitLens lens;
        lens.layer_k = hdr.layerK;
        lens.hidden_size = hdr.hiddenSize;
        lens.proj_f16.resize(H * H);
        lens.norm_w.resize(H);
        if (lf.read(reinterpret_cast<char*>(lens.proj_f16.data()),
                    static_cast<std::streamsize>(lens.proj_f16.size() * sizeof(std::uint16_t))) &&
            lf.read(reinterpret_cast<char*>(lens.norm_w.data()),
                    static_cast<std::streamsize>(lens.norm_w.size() * sizeof(float)))) {
          early_exit_lens_ = std::move(lens);
          early_exit_layer_ = (env_ee > 0 && static_cast<std::size_t>(env_ee) < L)
              ? static_cast<std::size_t>(env_ee)
              : static_cast<std::size_t>(early_exit_lens_.layer_k);
        }
      }
    }
  }

  active_provider_ = "cpu";
  const bool dim_ok = (cfg_.hiddenSize % 64 == 0);
  use_packed_n16_ = hasFastN16Backend() && dim_ok;
  use_packed_n8_ = !use_packed_n16_ && hasFastInt8Backend() && dim_ok;
  prefix_split_shortlist_ = (readEnvInt("MTRAN_LLM_PREFIX_SPLIT_SHORTLIST", 1) > 0);
  profile_enabled_ = (readEnvInt("MTRAN_CPU_PROFILE", 0) > 0);
  pool_ = std::make_unique<SpinBarrierPool>(intra_op_threads_);

#if defined(__linux__)
  const auto& topo = hostTopology();
  if (topo.ccd_phys_cpus.size() >= 2 && options.intraOpThreads <= 0) {
    for (const auto& ccd_cpus : topo.ccd_phys_cpus) {
      if (!ccd_cpus.empty()) {
        ccd_pools_.push_back(std::make_unique<SpinBarrierPool>(ccd_cpus, static_cast<int>(ccd_cpus.size())));
      }
    }
  }
#endif

  // Compute packed weight sizes for all layers and allocate ONE 2MB-hugepage arena.
  struct LayerPlan {
    std::size_t qkv_q_off = 0, qkv_s_off = 0, qkv_q_sz = 0, qkv_s_sz = 0;
    std::size_t o_q_off = 0, o_s_off = 0, o_q_sz = 0, o_s_sz = 0;
    std::size_t gu_q_off = 0, gu_s_off = 0, gu_q_sz = 0, gu_s_sz = 0;
    std::size_t d_q_off = 0, d_s_off = 0, d_q_sz = 0, d_s_sz = 0;
  };
  std::vector<LayerPlan> plans(L);
  std::size_t arena_bytes = 0;

  auto planWeight = [&](MatrixWeight& w, std::size_t& q_off, std::size_t& s_off, std::size_t& q_sz, std::size_t& s_sz) {
    if (!use_packed_n16_ && !use_packed_n8_) {
      w.layout = PackLayout::Raw;
      return;
    }
#ifndef MTRAN_LLM_HAS_Q3_OPS
    if (w.kind == QuantKind::Q3) {
      w.layout = PackLayout::Raw;
      return;
    }
#endif
#ifndef MTRAN_LLM_HAS_Q2_G16_OPS
    if (w.kind == QuantKind::Q2G16) {
      w.layout = PackLayout::Raw;
      return;
    }
#endif
    const std::size_t panel_rows = use_packed_n16_ ? 16 : 8;
    w.layout = use_packed_n16_ ? PackLayout::N16 : PackLayout::N8;
    const std::size_t panels = (w.rows + panel_rows - 1) / panel_rows;
    const std::size_t nb = w.cols / 64;
    const std::size_t bytes_per_blk = (w.kind == QuantKind::Q4) ? 32
        : (w.kind == QuantKind::Q3 ? 24 : (w.kind == QuantKind::Q2G16 ? 20 : 16));
    q_sz = panels * nb * panel_rows * bytes_per_blk;
    s_sz = panels * nb * panel_rows * sizeof(std::uint16_t);
    q_off = arena_bytes;
    arena_bytes += alignUp64(q_sz);
    s_off = arena_bytes;
    arena_bytes += alignUp64(s_sz);
  };

  for (std::size_t i = 0; i < L; ++i) {
    auto& ly = layers_[i];
    auto& pl = plans[i];
    planWeight(ly.qkv, pl.qkv_q_off, pl.qkv_s_off, pl.qkv_q_sz, pl.qkv_s_sz);
    planWeight(ly.o, pl.o_q_off, pl.o_s_off, pl.o_q_sz, pl.o_s_sz);
    planWeight(ly.gu, pl.gu_q_off, pl.gu_s_off, pl.gu_q_sz, pl.gu_s_sz);
    planWeight(ly.d, pl.d_q_off, pl.d_s_off, pl.d_q_sz, pl.d_s_sz);
  }

  if (arena_bytes > 0) {
    packed_weights_arena_.allocate(arena_bytes, true);
  }

  auto packIntoArena = [&](MatrixWeight& w, std::size_t q_off, std::size_t s_off, std::size_t q_sz, std::size_t s_sz) {
    if (w.layout == PackLayout::Raw) return;
    std::vector<std::uint8_t> tmp_q;
    std::vector<std::uint16_t> tmp_s;
    if (w.layout == PackLayout::N16) {
#ifdef MTRAN_LLM_HAS_N16_OPS
      if (w.kind == QuantKind::Q4) {
        ops::packQ4Block64ToN16K8Eo(w.raw_q, w.raw_s, w.raw_fp16_s, w.rows, w.cols, tmp_q, tmp_s);
      } else if (w.kind == QuantKind::Q2) {
        ops::packQ2Block64ToN16K16(w.raw_q, w.raw_s, w.raw_fp16_s, w.rows, w.cols, tmp_q, tmp_s);
      }
#ifdef MTRAN_LLM_HAS_Q3_OPS
      else if (w.kind == QuantKind::Q3) {
        ops::packQ3Block64ToN16K16(w.raw_q, w.raw_s, w.raw_fp16_s, w.rows, w.cols, tmp_q, tmp_s);
      }
#endif
#ifdef MTRAN_LLM_HAS_Q2_G16_OPS
      else if (w.kind == QuantKind::Q2G16) {
        ops::packQ2G16ToN16K16(w.raw_q, w.raw_s, w.raw_fp16_s, w.rows, w.cols, tmp_q, tmp_s);
      }
#endif
#endif
    } else if (w.layout == PackLayout::N8) {
      if (w.kind == QuantKind::Q4) {
        ops::packQ4Block64ToN8K8Eo(w.raw_q, w.raw_s, w.raw_fp16_s, w.rows, w.cols, tmp_q, tmp_s);
      } else if (w.kind == QuantKind::Q2) {
        ops::packQ2Block64ToN8K16(w.raw_q, w.raw_s, w.raw_fp16_s, w.rows, w.cols, tmp_q, tmp_s);
      }
#ifdef MTRAN_LLM_HAS_Q3_OPS
      else if (w.kind == QuantKind::Q3) {
        ops::packQ3Block64ToN8K16(w.raw_q, w.raw_s, w.raw_fp16_s, w.rows, w.cols, tmp_q, tmp_s);
      }
#endif
#ifdef MTRAN_LLM_HAS_Q2_G16_OPS
      else if (w.kind == QuantKind::Q2G16) {
        ops::packQ2G16ToN8K16(w.raw_q, w.raw_s, w.raw_fp16_s, w.rows, w.cols, tmp_q, tmp_s);
      }
#endif
    }
    if (!tmp_q.empty() && tmp_q.size() == q_sz && tmp_s.size() * sizeof(std::uint16_t) == s_sz) {
      std::uint8_t* dst_q = packed_weights_arena_.data() + q_off;
      std::uint16_t* dst_s = reinterpret_cast<std::uint16_t*>(packed_weights_arena_.data() + s_off);
      std::memcpy(dst_q, tmp_q.data(), q_sz);
      std::memcpy(dst_s, tmp_s.data(), s_sz);
      w.packed_q = dst_q;
      w.packed_s16 = dst_s;
    } else {
      w.layout = PackLayout::Raw;
    }
  };

  {
    SpinBarrierPool::MainPinGuard pin(pool_.get());
    pool_->parallelFor(L, [&](std::size_t i) {
      auto& ly = layers_[i];
      const auto& pl = plans[i];
      packIntoArena(ly.qkv, pl.qkv_q_off, pl.qkv_s_off, pl.qkv_q_sz, pl.qkv_s_sz);
      packIntoArena(ly.o, pl.o_q_off, pl.o_s_off, pl.o_q_sz, pl.o_s_sz);
      packIntoArena(ly.gu, pl.gu_q_off, pl.gu_s_off, pl.gu_q_sz, pl.gu_s_sz);
      packIntoArena(ly.d, pl.d_q_off, pl.d_s_off, pl.d_q_sz, pl.d_s_sz);
      if (ly.is_moe && moe_archive_) {
        ops::quantizeRouterQ8N8K8(
            ly.router_w, moe_archive_->header().numExperts, H,
            ly.router_q8, ly.router_s, ly.router_sum128);
      }
    });
  }

  const std::size_t num_scratches = std::max<std::size_t>(1, ccd_pools_.size());
  scratches_.resize(num_scratches);
  ensureTokenScratch(scratches_[0], 8);
  initialized_ = true;

  if (options.prepackFullVocab || readEnvInt("MTRAN_LLM_PREPACK_FULL_VOCAB", 0) > 0) {
    getOrPackShortlist(pool_.get(), nullptr, 0, 0);
  }
  if (!options.warmupShortlistIds.empty()) {
    const std::uint64_t wh = gpu::hashPrefix32(options.warmupShortlistIds);
    getOrPackShortlist(pool_.get(), options.warmupShortlistIds.data(), options.warmupShortlistIds.size(), wh);
  }
}

void DirectCpuLlmEngine::ensureKvSlotsAndSeq(std::size_t num_slots, std::size_t needed_seq_len) {
  const std::size_t target_seq = std::max<std::size_t>(256, ((needed_seq_len + 255) / 256) * 256);
  const std::size_t L = static_cast<std::size_t>(cfg_.numHiddenLayers);
  const std::size_t kv_heads = static_cast<std::size_t>(cfg_.numKeyValueHeads);
  const std::size_t hd = static_cast<std::size_t>(cfg_.headDim);

  auto allocSlotKv = [&](SlotKvCache& skv, std::size_t seq_cap) {
    const std::size_t per_layer_kv = kv_heads * seq_cap * hd;
    const std::size_t per_layer_sc = kv_heads * seq_cap;
    const std::size_t elem_sz = use_int8_kv_ ? sizeof(std::int8_t) : sizeof(std::uint16_t);
    const std::size_t layer_kv_bytes = alignUp64(per_layer_kv * elem_sz);
    const std::size_t layer_sc_bytes = use_int8_kv_ ? alignUp64(per_layer_sc * sizeof(std::uint16_t)) : 0;
    const std::size_t total_bytes = L * (2 * layer_kv_bytes + 2 * layer_sc_bytes);
    // Avoid 2MB THP synchronous compaction stalls on short-context batch slots.
    skv.arena.allocate(total_bytes, total_bytes >= (64u << 20));
    skv.k_f16.assign(L, nullptr);
    skv.v_f16.assign(L, nullptr);
    skv.k_i8.assign(L, nullptr);
    skv.v_i8.assign(L, nullptr);
    skv.k_s16.assign(L, nullptr);
    skv.v_s16.assign(L, nullptr);
    std::uint8_t* ptr = skv.arena.data();
    for (std::size_t l = 0; l < L; ++l) {
      if (use_int8_kv_) {
        skv.k_i8[l] = reinterpret_cast<std::int8_t*>(ptr);
        ptr += layer_kv_bytes;
        skv.v_i8[l] = reinterpret_cast<std::int8_t*>(ptr);
        ptr += layer_kv_bytes;
        skv.k_s16[l] = reinterpret_cast<std::uint16_t*>(ptr);
        ptr += layer_sc_bytes;
        skv.v_s16[l] = reinterpret_cast<std::uint16_t*>(ptr);
        ptr += layer_sc_bytes;
      } else {
        skv.k_f16[l] = reinterpret_cast<std::uint16_t*>(ptr);
        ptr += layer_kv_bytes;
        skv.v_f16[l] = reinterpret_cast<std::uint16_t*>(ptr);
        ptr += layer_kv_bytes;
      }
    }
  };

  if (target_seq > kv_seq_cap_) {
    const std::size_t old_cap = kv_seq_cap_;
    for (std::size_t s = 0; s < slot_kvs_.size(); ++s) {
      SlotKvCache new_skv;
      allocSlotKv(new_skv, target_seq);
      if (old_cap > 0) {
        for (std::size_t l = 0; l < L; ++l) {
          for (std::size_t h = 0; h < kv_heads; ++h) {
            if (use_int8_kv_) {
              std::memcpy(new_skv.k_i8[l] + h * target_seq * hd,
                          slot_kvs_[s].k_i8[l] + h * old_cap * hd,
                          old_cap * hd * sizeof(std::int8_t));
              std::memcpy(new_skv.v_i8[l] + h * target_seq * hd,
                          slot_kvs_[s].v_i8[l] + h * old_cap * hd,
                          old_cap * hd * sizeof(std::int8_t));
              std::memcpy(new_skv.k_s16[l] + h * target_seq,
                          slot_kvs_[s].k_s16[l] + h * old_cap,
                          old_cap * sizeof(std::uint16_t));
              std::memcpy(new_skv.v_s16[l] + h * target_seq,
                          slot_kvs_[s].v_s16[l] + h * old_cap,
                          old_cap * sizeof(std::uint16_t));
            } else {
              std::memcpy(new_skv.k_f16[l] + h * target_seq * hd,
                          slot_kvs_[s].k_f16[l] + h * old_cap * hd,
                          old_cap * hd * sizeof(std::uint16_t));
              std::memcpy(new_skv.v_f16[l] + h * target_seq * hd,
                          slot_kvs_[s].v_f16[l] + h * old_cap * hd,
                          old_cap * hd * sizeof(std::uint16_t));
            }
          }
        }
      }
      slot_kvs_[s] = std::move(new_skv);
    }
    kv_seq_cap_ = target_seq;
  }

  if (num_slots > slot_kvs_.size()) {
    const std::size_t old_slots = slot_kvs_.size();
    slot_kvs_.resize(num_slots);
    slot_prefixes_.resize(num_slots);
    slot_prefix_lens_.resize(num_slots, 0);
    for (std::size_t s = old_slots; s < num_slots; ++s) {
      allocSlotKv(slot_kvs_[s], kv_seq_cap_);
    }
  }
}

void DirectCpuLlmEngine::ensureTokenScratch(EngineScratch& sc, std::size_t M) {
  if (M <= sc.scratch_m) return;
  const std::size_t cap = std::max<std::size_t>(M, 8);
  const std::size_t H = static_cast<std::size_t>(cfg_.hiddenSize);
  const std::size_t q_dim = static_cast<std::size_t>(cfg_.numAttentionHeads) * static_cast<std::size_t>(cfg_.headDim);
  const std::size_t kv_dim = static_cast<std::size_t>(cfg_.numKeyValueHeads) * static_cast<std::size_t>(cfg_.headDim);
  const std::size_t qkv_dim = std::max(q_dim + 2 * kv_dim, H);
  const std::size_t max_k = std::max({H, q_dim, static_cast<std::size_t>(max_inter_)});
  const std::size_t max_nb = max_k / 64;

  const std::size_t sz_h = alignUp64(cap * H * sizeof(float));
  const std::size_t sz_qkv = alignUp64(cap * qkv_dim * sizeof(float));
  const std::size_t sz_q = alignUp64(cap * q_dim * sizeof(float));
  const std::size_t sz_gu = alignUp64(cap * 2 * static_cast<std::size_t>(max_inter_) * sizeof(float));
  const std::size_t total_f32 = 3 * sz_h + sz_qkv + 2 * sz_q + sz_gu;
  sc.main_arena.allocate(total_f32, true);
  std::uint8_t* p = sc.main_arena.data();
  sc.hidden = reinterpret_cast<float*>(p); p += sz_h;
  sc.normed = reinterpret_cast<float*>(p); p += sz_h;
  sc.branch = reinterpret_cast<float*>(p); p += sz_h;
  sc.qkv = reinterpret_cast<float*>(p); p += sz_qkv;
  sc.q = reinterpret_cast<float*>(p); p += sz_q;
  sc.attn = reinterpret_cast<float*>(p); p += sz_q;
  sc.gu = reinterpret_cast<float*>(p);

  sc.xq_eo.resize(cap * max_k);
  sc.xs_eo.resize(cap * max_nb);
  sc.xsum8.resize(cap * max_nb);
  if (any_mod4_weights_) {
    sc.xq_m4.resize(cap * max_k);
    sc.xs_m4.resize(cap * max_nb);
    sc.xsum2.resize(cap * max_nb);
  }

  if (moe_archive_) {
    const auto& hdr = moe_archive_->header();
    const std::size_t E = hdr.numExperts;
    const std::size_t top_k = static_cast<std::size_t>(cfg_.numExpertsPerTok > 0 ? cfg_.numExpertsPerTok : static_cast<int>(hdr.topK));
    const std::size_t moe_i = hdr.moeInterSize;
    const std::size_t moe_max_k = std::max({H, moe_i, static_cast<std::size_t>(max_inter_)});
    const bool moe_is_q2_g16 = (hdr.bits == 2 && (hdr.flags & 4u) != 0);
    sc.moe_xq.resize(cap * moe_max_k);
    sc.moe_xs.resize(cap * (moe_max_k / 64));
    sc.moe_xsum.resize(cap * (moe_max_k / 64));
    if (moe_is_q2_g16) {
      sc.moe_xsum16.resize(cap * (H / 64) * 4);
    }

    sc.router_logits.resize(cap * E);
    sc.tok_route_exp.resize(cap * top_k);
    sc.tok_route_w.resize(cap * top_k);
    sc.tok_route_k.resize(cap);
    sc.expert_counts.resize(E);
    sc.expert_offsets.resize(E + 1);
    sc.moe_entries.resize(cap * top_k);
    sc.active_experts.resize(E);
    sc.expert_partial_offsets.resize(E + 1);
    sc.moe_partials.resize(cap * top_k * H);
    sc.tok_partial_refs.resize(cap * top_k);
    sc.tok_partial_offsets.resize(cap + 1);

    const std::size_t nt = static_cast<std::size_t>(std::max(1, intra_op_threads_));
    sc.moe_thread_scratch.resize(nt);
    for (auto& ts : sc.moe_thread_scratch) {
      ts.ex_q.resize(cap * H);
      ts.ex_s.resize(cap * (H / 64));
      ts.ex_sum.resize(cap * (H / 64));
      if (moe_is_q2_g16) ts.ex_sum16.resize(cap * (H / 64) * 4);
      ts.e_gu.resize(cap * 2 * moe_i);
      ts.e_act.resize(cap * moe_i);
      ts.ea_q.resize(cap * moe_i);
      ts.ea_s.resize(cap * (moe_i / 64));
      ts.ea_sum.resize(cap * (moe_i / 64));
      if (moe_is_q2_g16) ts.ea_sum16.resize(cap * (moe_i / 64) * 4);
    }
    sc.moe_split_gu.resize(E * 2 * 2 * moe_i);
    sc.moe_split_aq.resize(E * 2 * moe_i);
    sc.moe_split_as.resize(E * 2 * (moe_i / 64));
    sc.moe_split_asum.resize(E * 2 * (moe_i / 64));
    if (moe_is_q2_g16) sc.moe_split_asum16.resize(E * 2 * (moe_i / 64) * 4);
  }
  sc.scratch_m = cap;
}

std::shared_ptr<const DirectCpuLlmEngine::PrefixEntry> DirectCpuLlmEngine::lookupPrefix(
    const std::vector<std::int32_t>& prefixIds,
    std::uint64_t hash) {
  std::lock_guard<std::mutex> lk(prefix_mu_);
  for (auto it = prefix_lru_.begin(); it != prefix_lru_.end(); ++it) {
    if ((*it)->hash == hash && (*it)->prefixIds == prefixIds) {
      prefix_lru_.splice(prefix_lru_.begin(), prefix_lru_, it);
      return *prefix_lru_.begin();
    }
  }
  return nullptr;
}

void DirectCpuLlmEngine::insertPrefix(std::shared_ptr<const PrefixEntry> entry) {
  if (prefix_cache_capacity_ == 0 || !entry) return;
  std::lock_guard<std::mutex> lk(prefix_mu_);
  for (auto it = prefix_lru_.begin(); it != prefix_lru_.end(); ++it) {
    if ((*it)->hash == entry->hash && (*it)->prefixIds == entry->prefixIds) {
      *it = std::move(entry);
      prefix_lru_.splice(prefix_lru_.begin(), prefix_lru_, it);
      return;
    }
  }
  if (prefix_lru_.size() >= prefix_cache_capacity_) {
    prefix_lru_.pop_back();
  }
  prefix_lru_.push_front(std::move(entry));
}

std::shared_ptr<const DirectCpuLlmEngine::PrefixEntry> DirectCpuLlmEngine::capturePrefixFromSlot(
    std::size_t slot,
    const std::vector<std::int32_t>& prefixIds,
    std::uint64_t hash) const {
  auto e = std::make_shared<PrefixEntry>();
  e->hash = hash;
  e->prefixIds = prefixIds;
  e->is_int8 = use_int8_kv_;
  const std::size_t L = static_cast<std::size_t>(cfg_.numHiddenLayers);
  const std::size_t kv_heads = static_cast<std::size_t>(cfg_.numKeyValueHeads);
  const std::size_t hd = static_cast<std::size_t>(cfg_.headDim);
  const std::size_t plen = prefixIds.size();
  const auto& skv = slot_kvs_[slot];
  if (use_int8_kv_) {
    e->keys_i8.resize(L);
    e->values_i8.resize(L);
    e->key_scales.resize(L);
    e->value_scales.resize(L);
    for (std::size_t l = 0; l < L; ++l) {
      e->keys_i8[l].resize(kv_heads * plen * hd);
      e->values_i8[l].resize(kv_heads * plen * hd);
      e->key_scales[l].resize(kv_heads * plen);
      e->value_scales[l].resize(kv_heads * plen);
      for (std::size_t h = 0; h < kv_heads; ++h) {
        std::memcpy(e->keys_i8[l].data() + h * plen * hd,
                    skv.k_i8[l] + h * kv_seq_cap_ * hd,
                    plen * hd * sizeof(std::int8_t));
        std::memcpy(e->values_i8[l].data() + h * plen * hd,
                    skv.v_i8[l] + h * kv_seq_cap_ * hd,
                    plen * hd * sizeof(std::int8_t));
        std::memcpy(e->key_scales[l].data() + h * plen,
                    skv.k_s16[l] + h * kv_seq_cap_,
                    plen * sizeof(std::uint16_t));
        std::memcpy(e->value_scales[l].data() + h * plen,
                    skv.v_s16[l] + h * kv_seq_cap_,
                    plen * sizeof(std::uint16_t));
      }
    }
  } else {
    e->keys_f16.resize(L);
    e->values_f16.resize(L);
    for (std::size_t l = 0; l < L; ++l) {
      e->keys_f16[l].resize(kv_heads * plen * hd);
      e->values_f16[l].resize(kv_heads * plen * hd);
      for (std::size_t h = 0; h < kv_heads; ++h) {
        std::memcpy(e->keys_f16[l].data() + h * plen * hd,
                    skv.k_f16[l] + h * kv_seq_cap_ * hd,
                    plen * hd * sizeof(std::uint16_t));
        std::memcpy(e->values_f16[l].data() + h * plen * hd,
                    skv.v_f16[l] + h * kv_seq_cap_ * hd,
                    plen * hd * sizeof(std::uint16_t));
      }
    }
  }
  return e;
}

std::shared_ptr<const DirectCpuLlmEngine::LmShortlistEntry> DirectCpuLlmEngine::findCachedShortlist(
    const std::int32_t* shortlist_ids,
    std::size_t N_short,
    std::uint64_t hash) {
  if (!use_packed_n8_ && !use_packed_n16_) return nullptr;
  std::lock_guard<std::mutex> lk(shortlist_mu_);
  if (N_short == 0) return full_vocab_lm_;
  for (auto it = shortlist_lru_.begin(); it != shortlist_lru_.end(); ++it) {
    const auto& cur = *it;
    if (cur->hash == hash && cur->shortlistIds.size() == N_short &&
        std::memcmp(cur->shortlistIds.data(), shortlist_ids, N_short * sizeof(std::int32_t)) == 0) {
      shortlist_lru_.splice(shortlist_lru_.begin(), shortlist_lru_, it);
      return cur;
    }
  }
  return nullptr;
}

std::shared_ptr<const DirectCpuLlmEngine::LmShortlistEntry> DirectCpuLlmEngine::getOrPackShortlist(
    SpinBarrierPool* pool,
    const std::int32_t* shortlist_ids,
    std::size_t N_short,
    std::uint64_t hash) {
  if (!use_packed_n8_ && !use_packed_n16_) return nullptr;
  if (auto hit = findCachedShortlist(shortlist_ids, N_short, hash)) return hit;

  auto e = std::make_shared<LmShortlistEntry>();
  e->hash = hash;
  e->is_n16 = use_packed_n16_;
  if (N_short > 0) {
    e->shortlistIds.assign(shortlist_ids, shortlist_ids + N_short);
  }
  const std::size_t H = static_cast<std::size_t>(cfg_.hiddenSize);
  const std::size_t V = static_cast<std::size_t>(cfg_.vocabSize);
  const std::size_t count = N_short > 0 ? N_short : V;
  const std::size_t nb = H / 64;
  const std::size_t panel_rows = e->is_n16 ? 16 : 8;
  const std::size_t panels = (count + panel_rows - 1) / panel_rows;
  const std::size_t row_qbytes = nb * 32;
  const std::size_t blk_bytes = panel_rows * 32;

  e->w_packed_buf.allocate(panels * nb * blk_bytes, count >= 8192);
  e->w_scales_f16.resize(panels * nb * panel_rows);
  if ((count % panel_rows) != 0 && panels > 0) {
    std::memset(e->w_scales_f16.data() + (panels - 1) * nb * panel_rows, 0, nb * panel_rows * sizeof(std::uint16_t));
  }

  std::uint8_t* dst_q_base = e->w_packed_buf.data();
  std::uint16_t* dst_s_base = e->w_scales_f16.data();

  auto packRange = [&](std::size_t pn_begin, std::size_t pn_end) {
    for (std::size_t pn = pn_begin; pn < pn_end; ++pn) {
      for (std::size_t r_off = 0; r_off < panel_rows; ++r_off) {
        const std::size_t idx = pn * panel_rows + r_off;
        if (idx >= count) {
          for (std::size_t b = 0; b < nb; ++b) {
            std::uint8_t* dst_blk = dst_q_base + (pn * nb + b) * blk_bytes;
            for (std::size_t g = 0; g < 8; ++g) {
              std::memset(dst_blk + g * (panel_rows * 4) + r_off * 4, 0x88, 4);
            }
          }
          continue;
        }
        const std::size_t v = N_short > 0 ? static_cast<std::size_t>(shortlist_ids[idx]) : idx;
        const std::uint8_t* src_q = lm_q4_ + v * row_qbytes;
        const float* src_s = lm_s_ + v * nb;
        for (std::size_t b = 0; b < nb; ++b) {
          const std::uint8_t* sb_q = src_q + b * 32;
          std::uint8_t* dst_blk = dst_q_base + (pn * nb + b) * blk_bytes;
          for (std::size_t g = 0; g < 8; ++g) {
            std::memcpy(dst_blk + g * (panel_rows * 4) + r_off * 4, sb_q + g * 4, 4);
          }
          dst_s_base[(pn * nb + b) * panel_rows + r_off] = gpu::fp32ToFp16(src_s[b]);
        }
      }
    }
  };

  if (pool && panels >= 32) {
    const int pw = pool->pcoreThreads();
    pool->parallelFor(panels, [&](std::size_t pn) { packRange(pn, pn + 1); }, pw);
  } else {
    packRange(0, panels);
  }

  std::lock_guard<std::mutex> lk(shortlist_mu_);
  if (N_short == 0) {
    if (!full_vocab_lm_) full_vocab_lm_ = e;
    return full_vocab_lm_;
  }
  for (auto it = shortlist_lru_.begin(); it != shortlist_lru_.end(); ++it) {
    const auto& cur = *it;
    if (cur->hash == hash && cur->shortlistIds.size() == N_short &&
        std::memcmp(cur->shortlistIds.data(), shortlist_ids, N_short * sizeof(std::int32_t)) == 0) {
      shortlist_lru_.splice(shortlist_lru_.begin(), shortlist_lru_, it);
      return cur;
    }
  }
  if (shortlist_lru_.size() >= 128) {
    shortlist_lru_.pop_back();
  }
  shortlist_lru_.push_front(e);
  return e;
}

void DirectCpuLlmEngine::forwardTokens(
    SpinBarrierPool* pool,
    EngineScratch& sc,
    const std::int32_t* token_ids,
    const std::int64_t* pos_ids,
    const std::size_t* slot_ids,
    const std::size_t* kv_write_pos,
    std::size_t M,
    const std::size_t* lm_token_indices,
    const std::uint64_t* const* lm_pen_bits,
    const std::int32_t* const* lm_extra_pen,
    const std::size_t* lm_extra_pen_count,
    const std::int32_t* const* lm_shortlists,
    const std::size_t* lm_shortlist_lens,
    const std::uint64_t* lm_shortlist_hashes,
    const std::int32_t* lm_target_drafts,
    std::size_t num_lm,
    float rep_penalty,
    float moe_topk_threshold,
    int moe_min_topk,
    int exit_layer,
    std::int32_t* out_next_tokens,
    float* out_max_logits,
    float* out_target_logits,
    float* out_max_probs,
    std::size_t start_layer,
    std::size_t end_layer,
    std::size_t lm_screen_limit) {
  if (M == 0) return;
  using ProfClk = std::chrono::steady_clock;
  const bool prof = profile_enabled_;
  const auto p_fwd0 = prof ? ProfClk::now() : ProfClk::time_point{};
  auto profAdd = [&](double& acc, ProfClk::time_point t0) {
    if (prof) acc += std::chrono::duration<double, std::milli>(ProfClk::now() - t0).count();
  };

  ensureTokenScratch(sc, M);

  const std::size_t H = static_cast<std::size_t>(cfg_.hiddenSize);
  const std::size_t nb_h = H / 64;
  const std::size_t V = static_cast<std::size_t>(cfg_.vocabSize);
  const std::size_t nqh = static_cast<std::size_t>(cfg_.numAttentionHeads);
  const std::size_t nkvh = static_cast<std::size_t>(cfg_.numKeyValueHeads);
  const std::size_t hd = static_cast<std::size_t>(cfg_.headDim);
  const std::size_t q_dim = nqh * hd;
  const std::size_t nb_q = q_dim / 64;
  const std::size_t kv_dim = nkvh * hd;
  const std::size_t qkv_dim = q_dim + 2 * kv_dim;
  const std::size_t group_size = nqh / nkvh;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
  const float eps = cfg_.rmsNormEps;
  const std::size_t total_L = layers_.size();
  const std::size_t eff_end_L = (end_layer > 0)
      ? std::min<std::size_t>(total_L, end_layer)
      : ((exit_layer > 0) ? std::min<std::size_t>(total_L, static_cast<std::size_t>(exit_layer)) : total_L);
  const std::size_t eff_start_L = std::min<std::size_t>(start_layer, eff_end_L);
  const bool more_layers_after = (end_layer > 0) && (eff_end_L < total_L) && (exit_layer <= 0);
  const bool has_moe = (moe_archive_ != nullptr);
  const int pcore_w = pool->pcoreThreads();
  const int active_w = has_moe ? pcore_w : pool->activeWorkersForTokens(M);
  const bool use_hybrid_dyn = (!has_moe) && (active_w > pcore_w);
  pool->setSpinning(true, use_hybrid_dyn);

  sc.local_wpos.resize(M);
  for (std::size_t t = 0; t < M; ++t) {
    sc.local_wpos[t] = kv_write_pos[t] - slot_prefix_lens_[slot_ids[t]];
  }

  // Group multi-token same-slot attention once per forwardTokens call (prefill / spec-verify).
  bool use_slot_batch_attn = false;
  std::size_t num_slot_groups = 0;
  if (M >= 2) {
    sc.slot_group_map.assign(slot_kvs_.size(), std::numeric_limits<std::size_t>::max());
    for (std::size_t t = 0; t < M; ++t) {
      const std::size_t s = slot_ids[t];
      if (sc.slot_group_map[s] == std::numeric_limits<std::size_t>::max()) {
        sc.slot_group_map[s] = num_slot_groups++;
      } else {
        use_slot_batch_attn = true;
      }
    }
    if (use_slot_batch_attn) {
      if (sc.slot_attn_groups.size() < num_slot_groups) sc.slot_attn_groups.resize(num_slot_groups);
      for (std::size_t g = 0; g < num_slot_groups; ++g) {
        sc.slot_attn_groups[g].q_ptrs.clear();
        sc.slot_attn_groups[g].attn_ptrs.clear();
        sc.slot_attn_groups[g].valid_suf_lens.clear();
        sc.slot_attn_groups[g].max_suf_len = 0;
      }
      for (std::size_t t = 0; t < M; ++t) {
        const std::size_t s = slot_ids[t];
        auto& g = sc.slot_attn_groups[sc.slot_group_map[s]];
        g.slot = s;
        g.q_ptrs.push_back(sc.q + t * q_dim);
        g.attn_ptrs.push_back(sc.attn + t * q_dim);
        const std::size_t vsuf = sc.local_wpos[t] + 1;
        g.valid_suf_lens.push_back(vsuf);
        g.max_suf_len = std::max(g.max_suf_len, vsuf);
      }
    }
  }

  if (use_int8_kv_) {
    sc.k_ptrs_i8.resize(M);
    sc.v_ptrs_i8.resize(M);
    sc.k_scale_ptrs.resize(M);
    sc.v_scale_ptrs.resize(M);
  } else {
    sc.k_ptrs_f16.resize(M);
    sc.v_ptrs_f16.resize(M);
  }

  // Pre-size splitk scratch if M==1 long context might trigger split-K.
  if (M == 1 && static_cast<std::size_t>(active_w) > nkvh) {
    const std::size_t slot = slot_ids[0];
    const std::size_t total_len = slot_prefix_lens_[slot] + sc.local_wpos[0] + 1;
    if (total_len >= 256) {
      const std::size_t num_splits = std::min<std::size_t>(4, (total_len + 63) / 64);
      sc.splitk_o.resize(nkvh * num_splits * group_size * hd);
      sc.splitk_m.resize(nkvh * num_splits * group_size);
      sc.splitk_l.resize(nkvh * num_splits * group_size);
    }
  }

  auto matmulWeightRange = [&](const MatrixWeight& w, std::size_t M_rows,
                               const std::int8_t* xq_eo, const float* xs_eo, const std::int32_t* xsum_eo,
                               const std::int8_t* xq_m4, const float* xs_m4, const std::int32_t* xsum_m4,
                               const float* bias, std::size_t rb, std::size_t re,
                               float* out, std::size_t out_stride,
                               float accum_weight = 1.0f, bool accum = false) noexcept {
    if (w.kind == QuantKind::Q4) {
      if (w.layout == PackLayout::N16) {
#ifdef MTRAN_LLM_HAS_N16_OPS
        ops::matmulQ4N16K8Range(
            xq_eo, xs_eo, xsum_eo, M_rows, w.cols, w.packed_q, w.packed_s16, bias,
            rb, re, out, out_stride, accum_weight, accum);
        return;
#endif
      }
      if (w.layout == PackLayout::N8) {
        ops::matmulQ4N8K8Range(
            xq_eo, xs_eo, xsum_eo, M_rows, w.cols, w.packed_q, w.packed_s16, bias,
            rb, re, out, out_stride, accum_weight, accum);
        return;
      }
      ops::matmulQ4Block64Range(
          xq_eo, xs_eo, xsum_eo, M_rows, w.cols, w.raw_q, w.raw_s, w.raw_fp16_s, bias,
          rb, re, out, out_stride, accum_weight, accum);
    } else if (w.kind == QuantKind::Q2) {
      if (w.layout == PackLayout::N16) {
#ifdef MTRAN_LLM_HAS_N16_OPS
        ops::matmulQ2N16K16Range(
            xq_m4, xs_m4, xsum_m4, M_rows, w.cols, w.packed_q, w.packed_s16, bias,
            rb, re, out, out_stride, accum_weight, accum);
        return;
#endif
      }
      if (w.layout == PackLayout::N8) {
        ops::matmulQ2N8K16Range(
            xq_m4, xs_m4, xsum_m4, M_rows, w.cols, w.packed_q, w.packed_s16, bias,
            rb, re, out, out_stride, accum_weight, accum);
        return;
      }
      ops::matmulQ2Block64Range(
          xq_m4, xs_m4, xsum_m4, M_rows, w.cols, w.raw_q, w.raw_s, w.raw_fp16_s, bias,
          rb, re, out, out_stride, accum_weight, accum);
    } else if (w.kind == QuantKind::Q2G16) {
#ifdef MTRAN_LLM_HAS_Q2_G16_OPS
      if (w.layout == PackLayout::N16) {
#ifdef MTRAN_LLM_HAS_N16_OPS
        ops::matmulQ2G16N16K16Range(
            xq_m4, xs_m4, nullptr, M_rows, w.cols, w.packed_q, w.packed_s16, bias,
            rb, re, out, out_stride, accum_weight, accum);
        return;
#endif
      }
      if (w.layout == PackLayout::N8) {
        ops::matmulQ2G16N8K16Range(
            xq_m4, xs_m4, nullptr, M_rows, w.cols, w.packed_q, w.packed_s16, bias,
            rb, re, out, out_stride, accum_weight, accum);
        return;
      }
      ops::matmulQ2G16Range(
          xq_m4, xs_m4, nullptr, M_rows, w.cols, w.raw_q, w.raw_s, w.raw_fp16_s, bias,
          rb, re, out, out_stride, accum_weight, accum);
#else
      matmulQ2G16RangeScalarFallback(
          xq_m4, xs_m4, nullptr, M_rows, w.cols, w.raw_q, w.raw_s, w.raw_fp16_s, bias,
          rb, re, out, out_stride, accum_weight, accum);
#endif
    } else {
#ifdef MTRAN_LLM_HAS_Q3_OPS
      if (w.layout == PackLayout::N16) {
#ifdef MTRAN_LLM_HAS_N16_OPS
        ops::matmulQ3N16K16Range(
            xq_m4, xs_m4, xsum_m4, M_rows, w.cols, w.packed_q, w.packed_s16, bias,
            rb, re, out, out_stride, accum_weight, accum);
        return;
#endif
      }
      if (w.layout == PackLayout::N8) {
        ops::matmulQ3N8K16Range(
            xq_m4, xs_m4, xsum_m4, M_rows, w.cols, w.packed_q, w.packed_s16, bias,
            rb, re, out, out_stride, accum_weight, accum);
        return;
      }
      ops::matmulQ3Block64Range(
          xq_m4, xs_m4, xsum_m4, M_rows, w.cols, w.raw_q, w.raw_s, w.raw_fp16_s, bias,
          rb, re, out, out_stride, accum_weight, accum);
#else
      matmulQ3Block64RangeScalarFallback(
          xq_m4, xs_m4, xsum_m4, M_rows, w.cols, w.raw_q, w.raw_s, w.raw_fp16_s, bias,
          rb, re, out, out_stride, accum_weight, accum);
#endif
    }
  };

  auto quantizeNormedRow = [&](std::size_t row_idx, QuantKind kind) noexcept {
    const float* nrm = sc.normed + row_idx * H;
    if (kind == QuantKind::Q4) {
      ops::quantizeRowBlock64EvenOdd(
          nrm, H, sc.xq_eo.data() + row_idx * H, sc.xs_eo.data() + row_idx * nb_h, sc.xsum8.data() + row_idx * nb_h);
    } else {
      ops::quantizeRowBlock64Mod4(
          nrm, H, sc.xq_m4.data() + row_idx * H, sc.xs_m4.data() + row_idx * nb_h, sc.xsum2.data() + row_idx * nb_h);
    }
  };

  auto alignForWeight = [&](const MatrixWeight& w, std::size_t M_rows) noexcept -> std::size_t {
    if (w.layout == PackLayout::N16) return (M_rows >= 6 && w.rows >= 16) ? 16 : 8;
    if (w.layout == PackLayout::N8) return (M_rows >= 6 && w.rows >= 16) ? 16 : 8;
    return 4;
  };

  // True when last-layer pruning runs GQA/O/FFN only for lm_token_indices.
  const bool prune_last_layer = !more_layers_after && (eff_end_L > eff_start_L) && (num_lm > 0) && (num_lm < M);
  const bool early_stop_no_lm = !more_layers_after && (eff_end_L > eff_start_L) && (num_lm == 0);

  // Single-entry persistent worker team across embedding + all [eff_start_L, eff_end_L) layers!
  pool->runTeam(active_w, use_hybrid_dyn, [&](SpinBarrierPool::TeamCtx& team) {
    const int tid = team.tid;
    const int aw = team.aw;
    ProfClk::time_point p_t0{};
    auto markStart = [&]() { if (prof && tid == 0) p_t0 = ProfClk::now(); };
    auto markEnd = [&](double& acc) { if (prof && tid == 0) profAdd(acc, p_t0); };

    if (eff_start_L < eff_end_L) {
      // 1. Gather embedding Q4 (or reuse saved sc.hidden when resuming at start_layer > 0) + initial RMSNorm + Q8 quantize.
      markStart();
      team.forRange(M, [&](std::size_t t) {
        float* dst = sc.hidden + t * H;
        if (eff_start_L == 0) {
          const std::int32_t tok = token_ids[t];
          if (tok >= 0 && static_cast<std::size_t>(tok) < V) {
            const std::uint8_t* eq = emb_q4_ + static_cast<std::size_t>(tok) * (H / 2);
            const float* es = emb_s_ + static_cast<std::size_t>(tok) * nb_h;
            for (std::size_t b = 0; b < nb_h; ++b) {
              const float scv = es[b];
              const std::uint8_t* qp = eq + b * 32;
              float* db = dst + b * 64;
              for (std::size_t j = 0; j < 32; ++j) {
                const std::uint8_t p = qp[j];
                db[2 * j] = static_cast<float>(static_cast<int>(p & 0x0Fu) - 8) * scv;
                db[2 * j + 1] = static_cast<float>(static_cast<int>(p >> 4) - 8) * scv;
              }
            }
          } else {
            std::memset(dst, 0, H * sizeof(float));
          }
        }
        float* nrm = sc.normed + t * H;
        ops::rmsNormRow(dst, layers_[eff_start_L].ln1, H, eps, nrm);
        quantizeNormedRow(t, layers_[eff_start_L].qkv.kind);
      });
      team.barrier();
      markEnd(prof_.emb_ms);
    }

    // 2. Persistent Transformer Layer Loop.
    for (std::size_t l = eff_start_L; l < eff_end_L; ++l) {
      const auto& ly = layers_[l];
      const std::size_t inter = static_cast<std::size_t>(ly.inter);
      const std::size_t nb_i = inter / 64;
      const bool is_last = (l + 1 == eff_end_L);
      const bool prune_last = is_last && prune_last_layer;
      const std::size_t M_eff = prune_last ? num_lm : M;
      float* resid_ptr = prune_last ? sc.qkv : sc.hidden;

      // 2a. QKV MatMul.
      markStart();
      team.rangeAdaptive(qkv_dim, alignForWeight(ly.qkv, M), 32, [&](std::size_t rb, std::size_t re) {
        matmulWeightRange(
            ly.qkv, M,
            sc.xq_eo.data(), sc.xs_eo.data(), sc.xsum8.data(),
            sc.xq_m4.data(), sc.xs_m4.data(), sc.xsum2.data(),
            ly.qkv_bias, rb, re, sc.qkv, qkv_dim);
      });
      team.barrier();
      markEnd(prof_.qkv_ms);

      // 2b+2c. RoPE + QKNorm + Write KV cache.
      markStart();
      if (M == 1) {
        if (tid == 0) {
          const std::size_t s = slot_ids[0];
          if (use_int8_kv_) {
            std::int8_t* kp = slot_kvs_[s].k_i8[l];
            std::int8_t* vp = slot_kvs_[s].v_i8[l];
            std::uint16_t* ksp = slot_kvs_[s].k_s16[l];
            std::uint16_t* vsp = slot_kvs_[s].v_s16[l];
#ifdef MTRAN_LLM_HAS_INT8_KV_OPS
            ops::ropeQkNormWriteKvI8(
                sc.qkv, pos_ids, cos_, sin_, max_pos_, ly.qn, ly.kn,
                1, nqh, nkvh, hd, eps, sc.q, &kp, &ksp, &vp, &vsp,
                kv_seq_cap_, sc.local_wpos.data(), {}, cfg_.qkNormBeforeRope);
#else
            ropeQkNormWriteKvI8Fallback(
                sc.qkv, pos_ids, cos_, sin_, max_pos_, ly.qn, ly.kn,
                1, nqh, nkvh, hd, eps, sc.q, &kp, &ksp, &vp, &vsp,
                kv_seq_cap_, sc.local_wpos.data(), cfg_.qkNormBeforeRope);
#endif
          } else {
            std::uint16_t* kp = slot_kvs_[s].k_f16[l];
            std::uint16_t* vp = slot_kvs_[s].v_f16[l];
            ops::ropeQkNormWriteKvF16(
                sc.qkv, pos_ids, cos_, sin_, max_pos_, ly.qn, ly.kn,
                1, nqh, nkvh, hd, eps, sc.q, &kp, &vp,
                kv_seq_cap_, sc.local_wpos.data(), {}, cfg_.qkNormBeforeRope);
          }
        }
      } else {
        auto runRopeRange = [&](std::size_t tb, std::size_t te) {
          if (use_int8_kv_) {
            for (std::size_t t = tb; t < te; ++t) {
              const std::size_t s = slot_ids[t];
              sc.k_ptrs_i8[t] = slot_kvs_[s].k_i8[l];
              sc.v_ptrs_i8[t] = slot_kvs_[s].v_i8[l];
              sc.k_scale_ptrs[t] = slot_kvs_[s].k_s16[l];
              sc.v_scale_ptrs[t] = slot_kvs_[s].v_s16[l];
            }
#ifdef MTRAN_LLM_HAS_INT8_KV_OPS
            ops::ropeQkNormWriteKvI8(
                sc.qkv + tb * qkv_dim, pos_ids + tb, cos_, sin_, max_pos_, ly.qn, ly.kn,
                te - tb, nqh, nkvh, hd, eps, sc.q + tb * q_dim,
                sc.k_ptrs_i8.data() + tb, sc.k_scale_ptrs.data() + tb,
                sc.v_ptrs_i8.data() + tb, sc.v_scale_ptrs.data() + tb,
                kv_seq_cap_, sc.local_wpos.data() + tb, {}, cfg_.qkNormBeforeRope);
#else
            ropeQkNormWriteKvI8Fallback(
                sc.qkv + tb * qkv_dim, pos_ids + tb, cos_, sin_, max_pos_, ly.qn, ly.kn,
                te - tb, nqh, nkvh, hd, eps, sc.q + tb * q_dim,
                sc.k_ptrs_i8.data() + tb, sc.k_scale_ptrs.data() + tb,
                sc.v_ptrs_i8.data() + tb, sc.v_scale_ptrs.data() + tb,
                kv_seq_cap_, sc.local_wpos.data() + tb, cfg_.qkNormBeforeRope);
#endif
          } else {
            for (std::size_t t = tb; t < te; ++t) {
              const std::size_t s = slot_ids[t];
              sc.k_ptrs_f16[t] = slot_kvs_[s].k_f16[l];
              sc.v_ptrs_f16[t] = slot_kvs_[s].v_f16[l];
            }
            ops::ropeQkNormWriteKvF16(
                sc.qkv + tb * qkv_dim, pos_ids + tb, cos_, sin_, max_pos_, ly.qn, ly.kn,
                te - tb, nqh, nkvh, hd, eps, sc.q + tb * q_dim,
                sc.k_ptrs_f16.data() + tb, sc.v_ptrs_f16.data() + tb,
                kv_seq_cap_, sc.local_wpos.data() + tb, {}, cfg_.qkNormBeforeRope);
          }
        };
        if (use_hybrid_dyn && M >= static_cast<std::size_t>(aw)) {
          const std::size_t rope_tile = (M >= static_cast<std::size_t>(aw) * 4) ? 4
              : ((M >= static_cast<std::size_t>(aw) * 2) ? 2 : 1);
          const std::size_t ntiles = (M + rope_tile - 1) / rope_tile;
          team.dynamicTasks(ntiles, [&](std::size_t tk) {
            const std::size_t tb = tk * rope_tile;
            const std::size_t te = std::min(M, tb + rope_tile);
            runRopeRange(tb, te);
          });
        } else {
          const std::size_t chunk = (M + static_cast<std::size_t>(aw) - 1) / static_cast<std::size_t>(aw);
          const std::size_t tb = static_cast<std::size_t>(tid) * chunk;
          const std::size_t te = std::min(M, tb + chunk);
          if (tb < te) runRopeRange(tb, te);
        }
      }
      team.barrier();
      markEnd(prof_.rope_ms);

      // On prefix prefill (num_lm == 0) at final layer, KV cache is populated; skip rest.
      if (is_last && early_stop_no_lm) {
        break;
      }

      // 2d. Causal GQA on shared prefix + suffix KV cache.
      markStart();
      auto runSingleTokenGqaGroup = [&](std::size_t t, std::size_t nqg, std::size_t qh0, std::size_t kvh) {
        const std::size_t slot = slot_ids[t];
        const std::size_t plen = slot_prefix_lens_[slot];
        const auto* pref = slot_prefixes_[slot].get();
        const std::size_t suf_len = sc.local_wpos[t] + 1;
        if (use_int8_kv_) {
          const std::int8_t* pk = pref ? (pref->keys_i8[l].data() + kvh * plen * hd) : nullptr;
          const std::uint16_t* pks = pref ? (pref->key_scales[l].data() + kvh * plen) : nullptr;
          const std::int8_t* pv = pref ? (pref->values_i8[l].data() + kvh * plen * hd) : nullptr;
          const std::uint16_t* pvs = pref ? (pref->value_scales[l].data() + kvh * plen) : nullptr;
          const std::int8_t* sk = slot_kvs_[slot].k_i8[l] + kvh * kv_seq_cap_ * hd;
          const std::uint16_t* sks = slot_kvs_[slot].k_s16[l] + kvh * kv_seq_cap_;
          const std::int8_t* sv = slot_kvs_[slot].v_i8[l] + kvh * kv_seq_cap_ * hd;
          const std::uint16_t* svs = slot_kvs_[slot].v_s16[l] + kvh * kv_seq_cap_;
#ifdef MTRAN_LLM_HAS_INT8_KV_OPS
          ops::gqaAttentionGroupI8Prefix(
              sc.q + t * q_dim, pk, pks, pv, pvs, plen, sk, sks, sv, svs, suf_len,
              nqg, qh0, hd, attn_scale, sc.attn + t * q_dim);
#else
          gqaAttentionGroupI8PrefixFallback(
              sc.q + t * q_dim, pk, pks, pv, pvs, plen, sk, sks, sv, svs, suf_len,
              nqg, qh0, hd, attn_scale, sc.attn + t * q_dim);
#endif
        } else {
          const std::uint16_t* pk = pref ? (pref->keys_f16[l].data() + kvh * plen * hd) : nullptr;
          const std::uint16_t* pv = pref ? (pref->values_f16[l].data() + kvh * plen * hd) : nullptr;
          const std::uint16_t* sk = slot_kvs_[slot].k_f16[l] + kvh * kv_seq_cap_ * hd;
          const std::uint16_t* sv = slot_kvs_[slot].v_f16[l] + kvh * kv_seq_cap_ * hd;
          ops::gqaAttentionGroupF16Prefix(
              sc.q + t * q_dim, pk, pv, plen, sk, sv, suf_len,
              nqg, qh0, hd, attn_scale, sc.attn + t * q_dim);
        }
      };

      const bool fused_m1_quant = (M == 1) && !prune_last && ((hd % 64) == 0);
      auto quantizeAttnHeadsM1 = [&](std::size_t qh0, std::size_t nqg) noexcept {
        const std::size_t elem_off = qh0 * hd;
        const std::size_t blk_off = elem_off / 64;
        const std::size_t elems = nqg * hd;
        if (ly.o.kind == QuantKind::Q4) {
          ops::quantizeRowBlock64EvenOdd(
              sc.attn + elem_off, elems,
              sc.xq_eo.data() + elem_off, sc.xs_eo.data() + blk_off, sc.xsum8.data() + blk_off);
        } else {
          ops::quantizeRowBlock64Mod4(
              sc.attn + elem_off, elems,
              sc.xq_m4.data() + elem_off, sc.xs_m4.data() + blk_off, sc.xsum2.data() + blk_off);
        }
      };

      if (prune_last) {
        if (num_lm * nkvh >= static_cast<std::size_t>(aw)) {
          team.dynamicTasks(num_lm * nkvh, [&](std::size_t idx) {
            const std::size_t i = idx / nkvh;
            const std::size_t kvh = idx % nkvh;
            runSingleTokenGqaGroup(lm_token_indices[i], group_size, kvh * group_size, kvh);
          });
        } else {
          team.dynamicTasks(num_lm * nqh, [&](std::size_t idx) {
            const std::size_t i = idx / nqh;
            const std::size_t qh = idx % nqh;
            runSingleTokenGqaGroup(lm_token_indices[i], 1, qh, qh / group_size);
          });
        }
        team.barrier();
      } else if (M == 1) {
        const std::size_t slot = slot_ids[0];
        const std::size_t plen = slot_prefix_lens_[slot];
        const auto* pref = slot_prefixes_[slot].get();
        const std::size_t suf_len = sc.local_wpos[0] + 1;
        const std::size_t total_len = plen + suf_len;
        if (total_len >= 256 && static_cast<std::size_t>(aw) > nkvh) {
          const std::size_t num_splits = std::min<std::size_t>(4, (total_len + 63) / 64);
          const std::size_t chunk = (total_len + num_splits - 1) / num_splits;
          team.forRange(nkvh * num_splits, [&](std::size_t task) {
            const std::size_t kvh = task / num_splits;
            const std::size_t sp = task % num_splits;
            const std::size_t pb = sp * chunk;
            const std::size_t pe = std::min(total_len, pb + chunk);
            if (use_int8_kv_) {
              const std::int8_t* pk = pref ? (pref->keys_i8[l].data() + kvh * plen * hd) : nullptr;
              const std::uint16_t* pks = pref ? (pref->key_scales[l].data() + kvh * plen) : nullptr;
              const std::int8_t* pv = pref ? (pref->values_i8[l].data() + kvh * plen * hd) : nullptr;
              const std::uint16_t* pvs = pref ? (pref->value_scales[l].data() + kvh * plen) : nullptr;
              const std::int8_t* sk = slot_kvs_[slot].k_i8[l] + kvh * kv_seq_cap_ * hd;
              const std::uint16_t* sks = slot_kvs_[slot].k_s16[l] + kvh * kv_seq_cap_;
              const std::int8_t* sv = slot_kvs_[slot].v_i8[l] + kvh * kv_seq_cap_ * hd;
              const std::uint16_t* svs = slot_kvs_[slot].v_s16[l] + kvh * kv_seq_cap_;
#ifdef MTRAN_LLM_HAS_INT8_KV_OPS
              ops::gqaAttentionSplitKI8Prefix(
                  sc.q, pk, pks, pv, pvs, plen, sk, sks, sv, svs, suf_len, pb, pe,
                  group_size, kvh * group_size, hd, attn_scale,
                  sc.splitk_o.data() + task * group_size * hd,
                  sc.splitk_m.data() + task * group_size,
                  sc.splitk_l.data() + task * group_size);
#else
              gqaAttentionSplitKI8PrefixFallback(
                  sc.q, pk, pks, pv, pvs, plen, sk, sks, sv, svs, suf_len, pb, pe,
                  group_size, kvh * group_size, hd, attn_scale,
                  sc.splitk_o.data() + task * group_size * hd,
                  sc.splitk_m.data() + task * group_size,
                  sc.splitk_l.data() + task * group_size);
#endif
            } else {
              const std::uint16_t* pk = pref ? (pref->keys_f16[l].data() + kvh * plen * hd) : nullptr;
              const std::uint16_t* pv = pref ? (pref->values_f16[l].data() + kvh * plen * hd) : nullptr;
              const std::uint16_t* sk = slot_kvs_[slot].k_f16[l] + kvh * kv_seq_cap_ * hd;
              const std::uint16_t* sv = slot_kvs_[slot].v_f16[l] + kvh * kv_seq_cap_ * hd;
              ops::gqaAttentionSplitKF16Prefix(
                  sc.q, pk, pv, plen, sk, sv, suf_len, pb, pe,
                  group_size, kvh * group_size, hd, attn_scale,
                  sc.splitk_o.data() + task * group_size * hd,
                  sc.splitk_m.data() + task * group_size,
                  sc.splitk_l.data() + task * group_size);
            }
          });
          team.barrier();
          team.forRange(nkvh, [&](std::size_t kvh) {
            const std::size_t base = kvh * num_splits;
            ops::gqaAttentionMergeSplitsF16(
                sc.splitk_o.data() + base * group_size * hd,
                sc.splitk_m.data() + base * group_size,
                sc.splitk_l.data() + base * group_size,
                num_splits, group_size, kvh * group_size, hd, sc.attn);
            if (fused_m1_quant) quantizeAttnHeadsM1(kvh * group_size, group_size);
          });
          team.barrier();
        } else if (nkvh >= static_cast<std::size_t>(aw)) {
          team.forRange(nkvh, [&](std::size_t kvh) {
            runSingleTokenGqaGroup(0, group_size, kvh * group_size, kvh);
            if (fused_m1_quant) quantizeAttnHeadsM1(kvh * group_size, group_size);
          });
          team.barrier();
        } else {
          team.forRange(nqh, [&](std::size_t qh) {
            runSingleTokenGqaGroup(0, 1, qh, qh / group_size);
            if (fused_m1_quant) quantizeAttnHeadsM1(qh, 1);
          });
          team.barrier();
        }
      } else if (use_slot_batch_attn) {
        const bool per_qh = (num_slot_groups * nkvh < static_cast<std::size_t>(aw)) &&
                            (num_slot_groups * nqh >= static_cast<std::size_t>(aw));
        const std::size_t total_tasks = per_qh ? (num_slot_groups * nqh) : (num_slot_groups * nkvh);
        team.dynamicTasks(total_tasks, [&](std::size_t task) {
          const std::size_t sg_idx = task / (per_qh ? nqh : nkvh);
          const std::size_t h_idx = task % (per_qh ? nqh : nkvh);
          const std::size_t kvh = per_qh ? (h_idx / group_size) : h_idx;
          const std::size_t qh0 = per_qh ? h_idx : (kvh * group_size);
          const std::size_t nqg = per_qh ? 1 : group_size;
          const auto& sg = sc.slot_attn_groups[sg_idx];
          const std::size_t slot = sg.slot;
          const std::size_t plen = slot_prefix_lens_[slot];
          const auto* pref = slot_prefixes_[slot].get();
          if (use_int8_kv_) {
            const std::int8_t* pk = pref ? (pref->keys_i8[l].data() + kvh * plen * hd) : nullptr;
            const std::uint16_t* pks = pref ? (pref->key_scales[l].data() + kvh * plen) : nullptr;
            const std::int8_t* pv = pref ? (pref->values_i8[l].data() + kvh * plen * hd) : nullptr;
            const std::uint16_t* pvs = pref ? (pref->value_scales[l].data() + kvh * plen) : nullptr;
            const std::int8_t* sk = slot_kvs_[slot].k_i8[l] + kvh * kv_seq_cap_ * hd;
            const std::uint16_t* sks = slot_kvs_[slot].k_s16[l] + kvh * kv_seq_cap_;
            const std::int8_t* sv = slot_kvs_[slot].v_i8[l] + kvh * kv_seq_cap_ * hd;
            const std::uint16_t* svs = slot_kvs_[slot].v_s16[l] + kvh * kv_seq_cap_;
#ifdef MTRAN_LLM_HAS_INT8_KV_OPS
            ops::gqaAttentionBatchGroupI8Prefix(
                sg.q_ptrs.data(), sg.valid_suf_lens.data(), sg.q_ptrs.size(),
                pk, pks, pv, pvs, plen, sk, sks, sv, svs, sg.max_suf_len,
                nqg, qh0, hd, attn_scale, sg.attn_ptrs.data());
#else
            gqaAttentionBatchGroupI8PrefixFallback(
                sg.q_ptrs.data(), sg.valid_suf_lens.data(), sg.q_ptrs.size(),
                pk, pks, pv, pvs, plen, sk, sks, sv, svs, sg.max_suf_len,
                nqg, qh0, hd, attn_scale, sg.attn_ptrs.data());
#endif
          } else {
            const std::uint16_t* pk = pref ? (pref->keys_f16[l].data() + kvh * plen * hd) : nullptr;
            const std::uint16_t* pv = pref ? (pref->values_f16[l].data() + kvh * plen * hd) : nullptr;
            const std::uint16_t* sk = slot_kvs_[slot].k_f16[l] + kvh * kv_seq_cap_ * hd;
            const std::uint16_t* sv = slot_kvs_[slot].v_f16[l] + kvh * kv_seq_cap_ * hd;
            ops::gqaAttentionBatchGroupF16Prefix(
                sg.q_ptrs.data(), sg.valid_suf_lens.data(), sg.q_ptrs.size(),
                pk, pv, plen, sk, sv, sg.max_suf_len,
                nqg, qh0, hd, attn_scale, sg.attn_ptrs.data());
          }
        });
        team.barrier();
      } else if (M * nkvh >= static_cast<std::size_t>(aw)) {
        team.dynamicTasks(M * nkvh, [&](std::size_t idx) {
          const std::size_t t = idx / nkvh;
          const std::size_t kvh = idx % nkvh;
          runSingleTokenGqaGroup(t, group_size, kvh * group_size, kvh);
        });
        team.barrier();
      } else {
        team.forRange(M * nqh, [&](std::size_t idx) {
          const std::size_t t = idx / nqh;
          const std::size_t qh = idx % nqh;
          runSingleTokenGqaGroup(t, 1, qh, qh / group_size);
        });
        team.barrier();
      }
      markEnd(prof_.gqa_ms);

      // 2e. Quantize attn_ (& compact residual if last-layer pruning) + O_proj.
      if (!fused_m1_quant) {
        markStart();
        team.forRange(M_eff, [&](std::size_t i) {
          const std::size_t t = prune_last ? lm_token_indices[i] : i;
          if (ly.o.kind == QuantKind::Q4) {
            ops::quantizeRowBlock64EvenOdd(
                sc.attn + t * q_dim, q_dim,
                sc.xq_eo.data() + i * q_dim, sc.xs_eo.data() + i * nb_q, sc.xsum8.data() + i * nb_q);
          } else {
            ops::quantizeRowBlock64Mod4(
                sc.attn + t * q_dim, q_dim,
                sc.xq_m4.data() + i * q_dim, sc.xs_m4.data() + i * nb_q, sc.xsum2.data() + i * nb_q);
          }
          if (prune_last) {
            std::memcpy(sc.qkv + i * H, sc.hidden + t * H, H * sizeof(float));
          }
        });
        team.barrier();
        markEnd(prof_.q_attn_ms);
      }

      markStart();
      team.rangeAdaptive(H, alignForWeight(ly.o, M_eff), 32, [&](std::size_t rb, std::size_t re) {
        matmulWeightRange(
            ly.o, M_eff,
            sc.xq_eo.data(), sc.xs_eo.data(), sc.xsum8.data(),
            sc.xq_m4.data(), sc.xs_m4.data(), sc.xsum2.data(),
            nullptr, rb, re, sc.branch, H);
      });
      team.barrier();
      markEnd(prof_.o_ms);

      // 2f. Fused SkipRMSNorm -> ln2 + Quantize.
      markStart();
      const bool need_eo_after_ln2 = (ly.gu.kind == QuantKind::Q4) || ly.is_moe;
      const bool need_m4_after_ln2 = (ly.gu.kind != QuantKind::Q4);
      team.forRange(M_eff, [&](std::size_t i) {
        float* res_i = resid_ptr + i * H;
        float* nrm_i = sc.normed + i * H;
        if (need_eo_after_ln2) {
          ops::skipRmsNormQuantizeBlock64EvenOdd(
              res_i, sc.branch + i * H, ly.ln2, H, eps, nrm_i,
              sc.xq_eo.data() + i * H, sc.xs_eo.data() + i * nb_h, sc.xsum8.data() + i * nb_h);
          if (need_m4_after_ln2) {
            ops::quantizeRowBlock64Mod4(
                nrm_i, H,
                sc.xq_m4.data() + i * H, sc.xs_m4.data() + i * nb_h, sc.xsum2.data() + i * nb_h);
          }
        } else {
#ifdef MTRAN_LLM_HAS_Q3_OPS
          ops::skipRmsNormQuantizeBlock64Mod4(
              res_i, sc.branch + i * H, ly.ln2, H, eps, nrm_i,
              sc.xq_m4.data() + i * H, sc.xs_m4.data() + i * nb_h, sc.xsum2.data() + i * nb_h);
#else
          ops::skipRmsNormRow(res_i, sc.branch + i * H, ly.ln2, H, eps, nrm_i);
          ops::quantizeRowBlock64Mod4(
              nrm_i, H,
              sc.xq_m4.data() + i * H, sc.xs_m4.data() + i * nb_h, sc.xsum2.data() + i * nb_h);
#endif
        }
      });
      team.barrier();
      markEnd(prof_.ln2_ms);

      // 2g. Dense / Shared Expert FFN.
      markStart();
      team.rangeAdaptive(2 * inter, alignForWeight(ly.gu, M_eff), 32, [&](std::size_t rb, std::size_t re) {
        matmulWeightRange(
            ly.gu, M_eff,
            sc.xq_eo.data(), sc.xs_eo.data(), sc.xsum8.data(),
            sc.xq_m4.data(), sc.xs_m4.data(), sc.xsum2.data(),
            nullptr, rb, re, sc.gu, 2 * inter);
      });
      team.barrier();
      markEnd(prof_.gu_ms);

      markStart();
      // For MoE layers, keep sc.xq_eo/sc.xs_eo/sc.xsum8 intact (holding normed H activations
      // for the router and Q4 experts) by staging shared-expert activations in sc.moe_xq/xs/xsum.
      std::int8_t* ffn_q = ly.is_moe
          ? sc.moe_xq.data()
          : (ly.d.kind == QuantKind::Q4 ? sc.xq_eo.data() : sc.xq_m4.data());
      float* ffn_s = ly.is_moe
          ? sc.moe_xs.data()
          : (ly.d.kind == QuantKind::Q4 ? sc.xs_eo.data() : sc.xs_m4.data());
      std::int32_t* ffn_sum = ly.is_moe
          ? sc.moe_xsum.data()
          : (ly.d.kind == QuantKind::Q4 ? sc.xsum8.data() : sc.xsum2.data());
      if (M_eff == 1 && nb_i >= static_cast<std::size_t>(aw) && (inter % 64) == 0) {
        std::size_t bb = 0, be = 0;
        team.staticRange(nb_i, 1, bb, be);
        if (bb < be) {
          const std::size_t len = (be - bb) * 64;
          const float* g = sc.gu + bb * 64;
          const float* u = sc.gu + inter + bb * 64;
          if (ly.d.kind == QuantKind::Q4) {
            ops::swigluQuantizeBlock64EvenOdd(
                g, u, len,
                ffn_q + bb * 64, ffn_s + bb, ffn_sum + bb);
          } else {
            ops::swigluQuantizeBlock64Mod4(
                g, u, len,
                ffn_q + bb * 64, ffn_s + bb, ffn_sum + bb);
          }
        }
      } else {
        team.forRange(M_eff, [&](std::size_t i) {
          const float* g = sc.gu + i * 2 * inter;
          if (ly.d.kind == QuantKind::Q4) {
            ops::swigluQuantizeBlock64EvenOdd(
                g, g + inter, inter,
                ffn_q + i * inter, ffn_s + i * nb_i, ffn_sum + i * nb_i);
          } else {
            ops::swigluQuantizeBlock64Mod4(
                g, g + inter, inter,
                ffn_q + i * inter, ffn_s + i * nb_i, ffn_sum + i * nb_i);
          }
        });
      }
      team.barrier();
      markEnd(prof_.swiglu_ms);

      markStart();
      team.rangeAdaptive(H, alignForWeight(ly.d, M_eff), 32, [&](std::size_t rb, std::size_t re) {
        matmulWeightRange(
            ly.d, M_eff,
            ffn_q, ffn_s, ffn_sum,
            ffn_q, ffn_s, ffn_sum,
            nullptr, rb, re, sc.branch, H);
      });
      team.barrier();
      markEnd(prof_.d_ms);

      // 2h. Optional MoE layer.
      if (ly.is_moe) {
        markStart();
        const auto& hdr = moe_archive_->header();
        const std::size_t E = hdr.numExperts;
        const std::size_t moe_I = hdr.moeInterSize;
        const std::size_t top_k = static_cast<std::size_t>(cfg_.numExpertsPerTok > 0 ? cfg_.numExpertsPerTok : static_cast<int>(hdr.topK));
        const float route_scale = cfg_.routerScalingFactor > 0.0f ? cfg_.routerScalingFactor : hdr.routeScale;
        const bool is_q4 = (hdr.bits == 4);
        const bool is_q3 = (hdr.bits == 3);
        const bool is_q2_g16 = (hdr.bits == 2 && (hdr.flags & 4u) != 0);
        const bool fp16_sc = moe_archive_->isFp16Scales();
        const bool fused_gu = moe_archive_->isFusedGateUp();
        const std::uint8_t* layer_base = moe_archive_->base() + hdr.layerOffsets[l];
        const std::size_t expert_stride = moe_archive_->expertStride();
        const std::size_t gate_q_bytes = moe_archive_->gateQBytes();
        const std::size_t gate_bytes = moe_archive_->gateBytes();
        const std::size_t up_q_bytes = moe_archive_->upQBytes();
        const std::size_t up_bytes = moe_archive_->upBytes();
        const std::size_t down_q_bytes = moe_archive_->downQBytes();
        const std::size_t nb_mi = moe_I / 64;

        const bool reuse_m4 = (!is_q4) && need_m4_after_ln2;
        if ((!is_q4 && !reuse_m4) || is_q2_g16) {
          team.forRange(M_eff, [&](std::size_t i) {
            if (!is_q4 && !reuse_m4) {
              ops::quantizeRowBlock64Mod4(
                  sc.normed + i * H, H,
                  sc.moe_xq.data() + i * H, sc.moe_xs.data() + i * nb_h, sc.moe_xsum.data() + i * nb_h);
            }
            if (is_q2_g16) {
              const std::int8_t* xq_tok = reuse_m4 ? (sc.xq_m4.data() + i * H) : (sc.moe_xq.data() + i * H);
              computeRowSums16Mod4Helper(xq_tok, 1, H, sc.moe_xsum16.data() + i * (nb_h * 4));
            }
          });
          team.barrier();
        }

        const std::int8_t* xq_src = is_q4 ? sc.xq_eo.data() : (reuse_m4 ? sc.xq_m4.data() : sc.moe_xq.data());
        const float* xs_src = is_q4 ? sc.xs_eo.data() : (reuse_m4 ? sc.xs_m4.data() : sc.moe_xs.data());
        const std::int32_t* xsum_src = is_q4 ? sc.xsum8.data()
            : (is_q2_g16 ? sc.moe_xsum16.data() : (reuse_m4 ? sc.xsum2.data() : sc.moe_xsum.data()));
        const std::size_t sum_h_stride = is_q2_g16 ? (nb_h * 4) : nb_h;
        const std::size_t sum_mi_stride = is_q2_g16 ? (nb_mi * 4) : nb_mi;

        team.rangeAdaptive(E, 8, 16, [&](std::size_t rb, std::size_t re) {
          ops::matmulQ8N8K8RouterRange(
              sc.xq_eo.data(), sc.xs_eo.data(), M_eff, H,
              ly.router_q8.data(), ly.router_s.data(), ly.router_sum128.data(),
              nullptr, rb, re, sc.router_logits.data(), E);
        });
        team.barrier();

        const std::size_t eff_min_k = std::clamp<std::size_t>(
            static_cast<std::size_t>(moe_min_topk > 0 ? moe_min_topk : 2), 1, top_k);

        team.forRange(M_eff, [&](std::size_t t) {
          float* logits = sc.router_logits.data() + t * E;
          std::size_t indices[256];
          std::vector<std::size_t> indices_heap;
          std::size_t* idx_ptr = E <= 256 ? indices : (indices_heap.resize(E), indices_heap.data());
          for (std::size_t e = 0; e < E; ++e) {
            logits[e] = 1.0f / (1.0f + std::exp(-logits[e]));
            idx_ptr[e] = e;
          }
          std::partial_sort(
              idx_ptr, idx_ptr + static_cast<std::ptrdiff_t>(top_k), idx_ptr + E,
              [&](std::size_t a, std::size_t b) {
                const float ba = ly.router_bias ? ly.router_bias[a] : 0.0f;
                const float bb = ly.router_bias ? ly.router_bias[b] : 0.0f;
                const float sa = logits[a] + ba;
                const float sb = logits[b] + bb;
                if (sa != sb) return sa > sb;
                return a < b;
              });
          float topk_sum = 0.0f;
          for (std::size_t k = 0; k < top_k; ++k) topk_sum += logits[idx_ptr[k]];
          std::size_t keep_k = top_k;
          float kept_sum = topk_sum;
          if (moe_topk_threshold < 1.0f && topk_sum > 0.0f) {
            const float target = moe_topk_threshold * topk_sum;
            float cum = 0.0f;
            keep_k = 0;
            for (std::size_t k = 0; k < top_k; ++k) {
              cum += logits[idx_ptr[k]];
              ++keep_k;
              if (keep_k >= eff_min_k && cum >= target) break;
            }
            kept_sum = cum;
          }
          const float norm = kept_sum > 0.0f ? (route_scale / kept_sum) : (route_scale / static_cast<float>(keep_k));
          sc.tok_route_k[t] = keep_k;
          for (std::size_t k = 0; k < keep_k; ++k) {
            const std::size_t e = idx_ptr[k];
            sc.tok_route_exp[t * top_k + k] = e;
            sc.tok_route_w[t * top_k + k] = logits[e] * norm;
          }
        });
        team.barrier();

        if (tid == 0) {
          std::fill(sc.expert_counts.begin(), sc.expert_counts.end(), 0);
          for (std::size_t t = 0; t < M_eff; ++t) {
            const std::size_t kk = sc.tok_route_k[t];
            for (std::size_t k = 0; k < kk; ++k) {
              ++sc.expert_counts[sc.tok_route_exp[t * top_k + k]];
            }
          }
          sc.expert_offsets[0] = 0;
          std::size_t kActive = 0;
          for (std::size_t e = 0; e < E; ++e) {
            sc.expert_offsets[e + 1] = sc.expert_offsets[e] + sc.expert_counts[e];
            if (sc.expert_counts[e] > 0) sc.active_experts[kActive++] = e;
          }
          std::sort(sc.active_experts.begin(), sc.active_experts.begin() + static_cast<std::ptrdiff_t>(kActive),
                    [&](std::size_t a, std::size_t b) {
                      if (sc.expert_counts[a] != sc.expert_counts[b]) return sc.expert_counts[a] > sc.expert_counts[b];
                      return a < b;
                    });
          sc.moe_cursor.assign(sc.expert_offsets.begin(), sc.expert_offsets.end());
          for (std::size_t t = 0; t < M_eff; ++t) {
            const std::size_t kk = sc.tok_route_k[t];
            for (std::size_t k = 0; k < kk; ++k) {
              const std::size_t e = sc.tok_route_exp[t * top_k + k];
              sc.moe_entries[sc.moe_cursor[e]++] = {t, sc.tok_route_w[t * top_k + k]};
            }
          }
          sc.expert_partial_offsets[0] = 0;
          for (std::size_t idx = 0; idx < kActive; ++idx) {
            sc.expert_partial_offsets[idx + 1] = sc.expert_partial_offsets[idx] + sc.expert_counts[sc.active_experts[idx]];
          }
          sc.moe_tok_cur.resize(M_eff);
          sc.tok_partial_offsets[0] = 0;
          for (std::size_t t = 0; t < M_eff; ++t) {
            sc.tok_partial_offsets[t + 1] = sc.tok_partial_offsets[t] + sc.tok_route_k[t];
            sc.moe_tok_cur[t] = sc.tok_partial_offsets[t];
          }
          for (std::size_t idx = 0; idx < kActive; ++idx) {
            const std::size_t e = sc.active_experts[idx];
            const std::size_t e_beg = sc.expert_offsets[e];
            const std::size_t Me = sc.expert_counts[e];
            const std::size_t p_base = sc.expert_partial_offsets[idx];
            for (std::size_t j = 0; j < Me; ++j) {
              const std::size_t tok = sc.moe_entries[e_beg + j].token;
              const float w = sc.moe_entries[e_beg + j].weight;
              sc.tok_partial_refs[sc.moe_tok_cur[tok]++] = {p_base + j, w};
            }
          }
          team.shared->moe_k_active = kActive;
          moe_archive_->recordLayerAccess(l, mem_limit_mb_);
        }
        team.barrier();

        const std::size_t kActive = team.shared->moe_k_active;
        auto runExpertMatmul = [&](const std::int8_t* xq, const float* xs, const std::int32_t* xsum,
                                   std::size_t Me, std::size_t K_dim, const std::uint8_t* wq, const void* ws,
                                   std::size_t rb, std::size_t re, float* out, std::size_t out_s) {
          if (is_q4) {
            ops::matmulQ4Block64Range(xq, xs, xsum, Me, K_dim, wq, ws, fp16_sc, nullptr, rb, re, out, out_s);
          } else if (is_q3) {
#ifdef MTRAN_LLM_HAS_Q3_OPS
            ops::matmulQ3Block64Range(xq, xs, xsum, Me, K_dim, wq, ws, fp16_sc, nullptr, rb, re, out, out_s);
#else
            matmulQ3Block64RangeScalarFallback(xq, xs, xsum, Me, K_dim, wq, ws, fp16_sc, nullptr, rb, re, out, out_s, 1.0f, false);
#endif
          } else if (is_q2_g16) {
#ifdef MTRAN_LLM_HAS_Q2_G16_OPS
            ops::matmulQ2G16Range(xq, xs, xsum, Me, K_dim, wq, ws, fp16_sc, nullptr, rb, re, out, out_s);
#else
            matmulQ2G16RangeScalarFallback(xq, xs, xsum, Me, K_dim, wq, ws, fp16_sc, nullptr, rb, re, out, out_s, 1.0f, false);
#endif
          } else {
            ops::matmulQ2Block64Range(xq, xs, xsum, Me, K_dim, wq, ws, fp16_sc, nullptr, rb, re, out, out_s);
          }
        };

        const std::size_t nt = static_cast<std::size_t>(aw);
        if (kActive > 0 && kActive < nt * 2 && M_eff <= 2 && (moe_I % 64) == 0) {
          const std::size_t gu_chunk = (nt >= 8 && moe_I >= 256 && (moe_I % 128) == 0) ? 128 : 256;
          const std::size_t gu_chunks_per_exp = (moe_I + gu_chunk - 1) / gu_chunk;
          team.dynamicTasks(kActive * gu_chunks_per_exp, [&](std::size_t task) {
            const std::size_t idx = task / gu_chunks_per_exp;
            const std::size_t ch = task % gu_chunks_per_exp;
            const std::size_t cb = ch * gu_chunk;
            const std::size_t ce = std::min(moe_I, cb + gu_chunk);
            const std::size_t clen = ce - cb;
            const std::size_t e = sc.active_experts[idx];
            const std::size_t e_beg = sc.expert_offsets[e];
            const std::size_t Me = sc.expert_counts[e];
            const std::uint8_t* e_base = layer_base + e * expert_stride;

            alignas(32) std::int8_t ex_q_buf[2 * 4096];
            float ex_s_buf[2 * 128];
            std::int32_t ex_sum_buf[2 * 512];
            const std::int8_t* xq_ptr = xq_src;
            const float* xs_ptr = xs_src;
            const std::int32_t* xsum_ptr = xsum_src;
            if (Me == 1) {
              const std::size_t tok = sc.moe_entries[e_beg].token;
              xq_ptr = xq_src + tok * H;
              xs_ptr = xs_src + tok * nb_h;
              xsum_ptr = xsum_src + tok * sum_h_stride;
            } else if (H <= 4096 && sum_h_stride <= 512) {
              for (std::size_t j = 0; j < Me; ++j) {
                const std::size_t tok = sc.moe_entries[e_beg + j].token;
                std::memcpy(ex_q_buf + j * H, xq_src + tok * H, H);
                std::memcpy(ex_s_buf + j * nb_h, xs_src + tok * nb_h, nb_h * sizeof(float));
                std::memcpy(ex_sum_buf + j * sum_h_stride, xsum_src + tok * sum_h_stride, sum_h_stride * sizeof(std::int32_t));
              }
              xq_ptr = ex_q_buf;
              xs_ptr = ex_s_buf;
              xsum_ptr = ex_sum_buf;
            }

            float* gu_dst = sc.moe_split_gu.data() + idx * 2 * 2 * moe_I;
            std::int8_t* aq_dst = sc.moe_split_aq.data() + idx * 2 * moe_I;
            float* as_dst = sc.moe_split_as.data() + idx * 2 * nb_mi;
            std::int32_t* asum_dst = sc.moe_split_asum.data() + idx * 2 * nb_mi;
            std::int32_t* asum16_dst = is_q2_g16 ? (sc.moe_split_asum16.data() + idx * 2 * sum_mi_stride) : nullptr;
            if (fused_gu) {
              const std::uint8_t* gu_q = e_base;
              const void* gu_s = gu_q + gate_q_bytes;
              runExpertMatmul(xq_ptr, xs_ptr, xsum_ptr, Me, H, gu_q, gu_s, cb, ce, gu_dst, 2 * moe_I);
              runExpertMatmul(xq_ptr, xs_ptr, xsum_ptr, Me, H, gu_q, gu_s, moe_I + cb, moe_I + ce, gu_dst, 2 * moe_I);
            } else {
              const std::uint8_t* gate_q = e_base;
              const void* gate_s = gate_q + gate_q_bytes;
              const std::uint8_t* up_q = e_base + gate_bytes;
              const void* up_s = up_q + up_q_bytes;
              runExpertMatmul(xq_ptr, xs_ptr, xsum_ptr, Me, H, gate_q, gate_s, cb, ce, gu_dst, 2 * moe_I);
              runExpertMatmul(xq_ptr, xs_ptr, xsum_ptr, Me, H, up_q, up_s, cb, ce, gu_dst + moe_I, 2 * moe_I);
            }
            for (std::size_t j = 0; j < Me; ++j) {
              const float* gj = gu_dst + j * 2 * moe_I + cb;
              if (is_q4) {
                ops::swigluQuantizeBlock64EvenOdd(
                    gj, gj + moe_I, clen,
                    aq_dst + j * moe_I + cb,
                    as_dst + j * nb_mi + (cb / 64),
                    asum_dst + j * nb_mi + (cb / 64));
              } else {
                ops::swigluQuantizeBlock64Mod4(
                    gj, gj + moe_I, clen,
                    aq_dst + j * moe_I + cb,
                    as_dst + j * nb_mi + (cb / 64),
                    asum_dst + j * nb_mi + (cb / 64));
                if (is_q2_g16) {
                  computeRowSums16Mod4Helper(
                      aq_dst + j * moe_I + cb, 1, clen,
                      asum16_dst + j * sum_mi_stride + (cb / 64) * 4);
                }
              }
            }
          });
          team.barrier();

          const std::size_t down_chunk = (nt >= 8 && H >= 1024 && (H % 256) == 0) ? 256 : 512;
          const std::size_t down_chunks_per_exp = (H + down_chunk - 1) / down_chunk;
          team.dynamicTasks(kActive * down_chunks_per_exp, [&](std::size_t task) {
            const std::size_t idx = task / down_chunks_per_exp;
            const std::size_t ch = task % down_chunks_per_exp;
            const std::size_t rb = ch * down_chunk;
            const std::size_t re = std::min(H, rb + down_chunk);
            const std::size_t e = sc.active_experts[idx];
            const std::size_t Me = sc.expert_counts[e];
            const std::uint8_t* e_base = layer_base + e * expert_stride;
            const std::uint8_t* down_q = e_base + gate_bytes + up_bytes;
            const void* down_s = down_q + down_q_bytes;
            float* out_slice = sc.moe_partials.data() + sc.expert_partial_offsets[idx] * H;
            const std::int8_t* aq_dst = sc.moe_split_aq.data() + idx * 2 * moe_I;
            const float* as_dst = sc.moe_split_as.data() + idx * 2 * nb_mi;
            const std::int32_t* asum_dst = is_q2_g16
                ? (sc.moe_split_asum16.data() + idx * 2 * sum_mi_stride)
                : (sc.moe_split_asum.data() + idx * 2 * nb_mi);
            runExpertMatmul(aq_dst, as_dst, asum_dst, Me, moe_I, down_q, down_s, rb, re, out_slice, H);
          });
          team.barrier();
        } else if (kActive > 0) {
          team.dynamicTasks(kActive, [&](std::size_t idx) {
            auto& ts = sc.moe_thread_scratch[static_cast<std::size_t>(tid)];
            const std::size_t e = sc.active_experts[idx];
            const std::size_t e_beg = sc.expert_offsets[e];
            const std::size_t Me = sc.expert_counts[e];
            const std::uint8_t* e_base = layer_base + e * expert_stride;
            float* out_slice = sc.moe_partials.data() + sc.expert_partial_offsets[idx] * H;

            const std::int8_t* xq_ptr = ts.ex_q.data();
            const float* xs_ptr = ts.ex_s.data();
            const std::int32_t* xsum_ptr = is_q2_g16 ? ts.ex_sum16.data() : ts.ex_sum.data();
            if (Me == 1) {
              const std::size_t tok = sc.moe_entries[e_beg].token;
              xq_ptr = xq_src + tok * H;
              xs_ptr = xs_src + tok * nb_h;
              xsum_ptr = xsum_src + tok * sum_h_stride;
            } else {
              std::int32_t* ex_sum_dst = is_q2_g16 ? ts.ex_sum16.data() : ts.ex_sum.data();
              for (std::size_t j = 0; j < Me; ++j) {
                const std::size_t tok = sc.moe_entries[e_beg + j].token;
                std::memcpy(ts.ex_q.data() + j * H, xq_src + tok * H, H);
                std::memcpy(ts.ex_s.data() + j * nb_h, xs_src + tok * nb_h, nb_h * sizeof(float));
                std::memcpy(ex_sum_dst + j * sum_h_stride, xsum_src + tok * sum_h_stride, sum_h_stride * sizeof(std::int32_t));
              }
            }

            if (fused_gu) {
              const std::uint8_t* gu_q = e_base;
              const void* gu_s = gu_q + gate_q_bytes;
              runExpertMatmul(xq_ptr, xs_ptr, xsum_ptr, Me, H, gu_q, gu_s, 0, 2 * moe_I, ts.e_gu.data(), 2 * moe_I);
            } else {
              const std::uint8_t* gate_q = e_base;
              const void* gate_s = gate_q + gate_q_bytes;
              const std::uint8_t* up_q = e_base + gate_bytes;
              const void* up_s = up_q + up_q_bytes;
              runExpertMatmul(xq_ptr, xs_ptr, xsum_ptr, Me, H, gate_q, gate_s, 0, moe_I, ts.e_gu.data(), 2 * moe_I);
              runExpertMatmul(xq_ptr, xs_ptr, xsum_ptr, Me, H, up_q, up_s, 0, moe_I, ts.e_gu.data() + moe_I, 2 * moe_I);
            }

            if (is_q4) {
              for (std::size_t j = 0; j < Me; ++j) {
                const float* gj = ts.e_gu.data() + j * 2 * moe_I;
                ops::swigluQuantizeBlock64EvenOdd(
                    gj, gj + moe_I, moe_I,
                    ts.ea_q.data() + j * moe_I, ts.ea_s.data() + j * nb_mi, ts.ea_sum.data() + j * nb_mi);
              }
            } else {
              for (std::size_t j = 0; j < Me; ++j) {
                const float* gj = ts.e_gu.data() + j * 2 * moe_I;
                ops::swigluQuantizeBlock64Mod4(
                    gj, gj + moe_I, moe_I,
                    ts.ea_q.data() + j * moe_I, ts.ea_s.data() + j * nb_mi, ts.ea_sum.data() + j * nb_mi);
              }
              if (is_q2_g16) {
                computeRowSums16Mod4Helper(ts.ea_q.data(), Me, moe_I, ts.ea_sum16.data());
              }
            }

            const std::uint8_t* down_q = e_base + gate_bytes + up_bytes;
            const void* down_s = down_q + down_q_bytes;
            const std::int32_t* down_sum = is_q2_g16 ? ts.ea_sum16.data() : ts.ea_sum.data();
            runExpertMatmul(ts.ea_q.data(), ts.ea_s.data(), down_sum, Me, moe_I, down_q, down_s, 0, H, out_slice, H);
          });
          team.barrier();
        }

        team.forRange(M_eff, [&](std::size_t t) {
          float* dst = sc.branch + t * H;
          const std::size_t rb = sc.tok_partial_offsets[t];
          const std::size_t re = sc.tok_partial_offsets[t + 1];
          for (std::size_t p = rb; p < re; ++p) {
            const auto& ref = sc.tok_partial_refs[p];
            ops::vecAccumScaled(dst, sc.moe_partials.data() + ref.partial_idx * H, ref.weight, H);
          }
        });
        team.barrier();
        markEnd(prof_.moe_ms);
      }

      // 2i. Fused Post-FFN SkipRMSNorm -> next layer ln1 (or final_ln_) + QuantizeQ8, or residual add for mid-depth split.
      markStart();
      if (!is_last) {
        const auto& next_ly = layers_[l + 1];
        team.forRange(M, [&](std::size_t t) {
          float* nrm = sc.normed + t * H;
          if (next_ly.qkv.kind == QuantKind::Q4) {
            ops::skipRmsNormQuantizeBlock64EvenOdd(
                sc.hidden + t * H, sc.branch + t * H, next_ly.ln1, H, eps, nrm,
                sc.xq_eo.data() + t * H, sc.xs_eo.data() + t * nb_h, sc.xsum8.data() + t * nb_h);
          } else {
#ifdef MTRAN_LLM_HAS_Q3_OPS
            ops::skipRmsNormQuantizeBlock64Mod4(
                sc.hidden + t * H, sc.branch + t * H, next_ly.ln1, H, eps, nrm,
                sc.xq_m4.data() + t * H, sc.xs_m4.data() + t * nb_h, sc.xsum2.data() + t * nb_h);
#else
            ops::skipRmsNormRow(sc.hidden + t * H, sc.branch + t * H, next_ly.ln1, H, eps, nrm);
            ops::quantizeRowBlock64Mod4(
                nrm, H, sc.xq_m4.data() + t * H, sc.xs_m4.data() + t * nb_h, sc.xsum2.data() + t * nb_h);
#endif
          }
        });
        team.barrier();
      } else if (more_layers_after) {
        team.forRange(M, [&](std::size_t t) {
          ops::vecAccumScaled(sc.hidden + t * H, sc.branch + t * H, 1.0f, H);
        });
      } else if (num_lm > 0) {
        team.forRange(num_lm, [&](std::size_t i) {
          const std::size_t t = prune_last ? i : lm_token_indices[i];
          float* nrm = sc.normed + t * H;
          ops::skipRmsNormQuantizeBlock64EvenOdd(
              resid_ptr + t * H, sc.branch + t * H, final_ln_, H, eps, nrm,
              sc.xq_eo.data() + t * H, sc.xs_eo.data() + t * nb_h, sc.xsum8.data() + t * nb_h);
        });
      }
      markEnd(prof_.post_ln_ms);
    }
  });

  // 3. Contiguous Packed Shortlist LM Head (grouped by per-token shortlist if mixed).
  if (!more_layers_after && num_lm > 0 && out_next_tokens) {
    std::vector<std::size_t> tidx_list(num_lm);
    for (std::size_t i = 0; i < num_lm; ++i) {
      tidx_list[i] = prune_last_layer ? i : lm_token_indices[i];
    }
    runShortlistLmHead(
        pool, sc, tidx_list.data(), lm_pen_bits, lm_extra_pen, lm_extra_pen_count,
        lm_shortlists, lm_shortlist_lens, lm_shortlist_hashes, lm_target_drafts,
        num_lm, lm_screen_limit, false, rep_penalty, has_moe,
        out_next_tokens, out_max_logits, out_target_logits, out_max_probs);
  }

  if (prof) {
    profAdd(prof_.fwd_total_ms, p_fwd0);
    prof_.fwd_calls++;
    prof_.total_tokens += M;
  }
}

void DirectCpuLlmEngine::runShortlistLmHead(
    SpinBarrierPool* pool,
    EngineScratch& sc,
    const std::size_t* tidx_list,
    const std::uint64_t* const* lm_pen_bits,
    const std::int32_t* const* lm_extra_pen,
    const std::size_t* lm_extra_pen_count,
    const std::int32_t* const* lm_shortlists,
    const std::size_t* lm_shortlist_lens,
    const std::uint64_t* lm_shortlist_hashes,
    const std::int32_t* lm_target_drafts,
    std::size_t num_lm,
    std::size_t screen_limit,
    bool skip_pack_on_miss,
    float rep_penalty,
    bool has_moe,
    std::int32_t* out_next_tokens,
    float* out_max_logits,
    float* out_target_logits,
    float* out_max_probs) {
  if (num_lm == 0 || !out_next_tokens) return;
  using ProfClk = std::chrono::steady_clock;
  const bool prof = profile_enabled_;
  const std::size_t H = static_cast<std::size_t>(cfg_.hiddenSize);
  const std::size_t nb_h = H / 64;
  const std::size_t V = static_cast<std::size_t>(cfg_.vocabSize);
  const int pcore_w = pool->pcoreThreads();

  std::vector<const std::int32_t*> eff_sl(num_lm, nullptr);
  std::vector<std::size_t> eff_len(num_lm, 0);
  std::vector<std::uint64_t> eff_hash(num_lm, 0);
  const std::int32_t* prev_raw_ptr = nullptr;
  std::size_t prev_raw_len = 0;
  std::uint64_t prev_scr_hash = 0;
  for (std::size_t i = 0; i < num_lm; ++i) {
    const std::int32_t* sp = lm_shortlists ? lm_shortlists[i] : nullptr;
    const std::size_t sl = lm_shortlist_lens ? lm_shortlist_lens[i] : 0;
    const std::uint64_t sh = lm_shortlist_hashes ? lm_shortlist_hashes[i] : 0;
    if (screen_limit > 0 && sp && sl > screen_limit) {
      eff_sl[i] = sp;
      eff_len[i] = screen_limit;
      if (sp == prev_raw_ptr && sl == prev_raw_len && prev_scr_hash != 0) {
        eff_hash[i] = prev_scr_hash;
      } else {
        prev_scr_hash = gpu::hashPrefix32(sp, screen_limit);
        prev_raw_ptr = sp;
        prev_raw_len = sl;
        eff_hash[i] = prev_scr_hash;
      }
    } else {
      eff_sl[i] = sp;
      eff_len[i] = sl;
      eff_hash[i] = sh;
    }
  }

  bool all_same_shortlist = true;
  for (std::size_t i = 1; i < num_lm; ++i) {
    if (eff_hash[i] != eff_hash[0] ||
        eff_len[i] != eff_len[0] ||
        (eff_len[i] > 0 && eff_sl[i] != eff_sl[0] &&
         std::memcmp(eff_sl[i], eff_sl[0], eff_len[i] * sizeof(std::int32_t)) != 0)) {
      all_same_shortlist = false;
      break;
    }
  }

  auto run_lm_group = [&](const std::vector<std::size_t>& group_indices,
                          const std::int32_t* sl_ptr,
                          std::size_t sl_len,
                          std::uint64_t sl_hash) {
    const std::size_t gn = group_indices.size();
    sc.lm_row_fp32.resize(gn);
    sc.lm_row_q.resize(gn);
    sc.lm_row_s.resize(gn);
    sc.lm_row_sum.resize(gn);
    sc.lm_row_pen.resize(gn);
    sc.lm_row_extra.resize(gn);
    sc.lm_row_extra_cnt.resize(gn);
    sc.lm_row_drafts.assign(gn, -1);
    sc.lm_grp_out.resize(gn);
    if (out_max_logits) sc.lm_grp_max.resize(gn);
    if (out_target_logits) sc.lm_grp_tgt.resize(gn);
    if (out_max_probs) sc.lm_grp_prob.resize(gn);

    for (std::size_t i = 0; i < gn; ++i) {
      const std::size_t src_idx = group_indices[i];
      const std::size_t tidx = tidx_list[src_idx];
      sc.lm_row_fp32[i] = sc.normed + tidx * H;
      sc.lm_row_q[i] = sc.xq_eo.data() + tidx * H;
      sc.lm_row_s[i] = sc.xs_eo.data() + tidx * nb_h;
      sc.lm_row_sum[i] = sc.xsum8.data() + tidx * nb_h;
      sc.lm_row_pen[i] = lm_pen_bits ? lm_pen_bits[src_idx] : nullptr;
      sc.lm_row_extra[i] = lm_extra_pen ? lm_extra_pen[src_idx] : nullptr;
      sc.lm_row_extra_cnt[i] = lm_extra_pen_count ? lm_extra_pen_count[src_idx] : 0;
      if (lm_target_drafts) sc.lm_row_drafts[i] = lm_target_drafts[src_idx];
    }

    const auto p_pack0 = prof ? ProfClk::now() : ProfClk::time_point{};
    auto packed_sl = findCachedShortlist(sl_ptr, sl_len, sl_hash);
    bool use_prefix_split = false;
    std::size_t base_len = sl_len;
    if (!packed_sl && !skip_pack_on_miss) {
      if (prefix_split_shortlist_ && screen_limit == 0 && (use_packed_n8_ || use_packed_n16_) &&
          sl_ptr != nullptr && sl_len > 8192) {
        const std::size_t cand_base = (sl_len - 256) & ~std::size_t(2047);
        if (cand_base >= 4096 && cand_base < sl_len) {
          use_prefix_split = true;
          base_len = cand_base;
          const std::uint64_t base_hash = gpu::hashPrefix32(sl_ptr, base_len);
          packed_sl = getOrPackShortlist(pool, sl_ptr, base_len, base_hash);
        }
      }
      if (!use_prefix_split) {
        // Cache compact prefixes (<= 4096, e.g. 2048 invariant core) always; skip packing huge misses for tiny gn <= 8.
        const bool should_pack = (sl_len > 0) ? (sl_len <= 4096 || gn > 8) : (gn > 8);
        if (should_pack) {
          packed_sl = getOrPackShortlist(pool, sl_ptr, sl_len, sl_hash);
        }
      }
    }
    if (use_prefix_split && !out_max_logits) {
      sc.lm_grp_max.resize(gn);
    }
    if (prof) {
      prof_.lm_pack_ms += std::chrono::duration<double, std::milli>(ProfClk::now() - p_pack0).count();
    }

    const auto p_lm0 = prof ? ProfClk::now() : ProfClk::time_point{};
    const int lm_aw = has_moe ? pcore_w : pool->activeWorkersForTokens(gn);
    const auto lm_par = pool->invoker(lm_aw);
    auto dispatchLmHead = [&](const std::shared_ptr<const LmShortlistEntry>& pkg,
                              const std::int32_t* ids_ptr, std::size_t ids_len,
                              const std::int32_t* drafts_ptr, std::int32_t* out_tok,
                              float* out_max, float* out_tgt, float* out_prob) {
      if (pkg) {
#ifdef MTRAN_LLM_HAS_N16_OPS
        if (pkg->is_n16) {
          ops::shortlistLmHeadN16K8Quantized(
              sc.lm_row_fp32.data(), sc.lm_row_q.data(), sc.lm_row_s.data(), sc.lm_row_sum.data(),
              sc.lm_row_pen.data(), sc.lm_row_extra.data(), sc.lm_row_extra_cnt.data(), gn,
              lm_q4_, lm_s_, pkg->w_packed_buf.data(), pkg->w_scales_f16.data(),
              H, V, ids_ptr, ids_len, rep_penalty, out_tok, lm_par,
              drafts_ptr, out_max, out_tgt, out_prob);
        } else
#endif
        {
          ops::shortlistLmHeadN8K8Quantized(
              sc.lm_row_fp32.data(), sc.lm_row_q.data(), sc.lm_row_s.data(), sc.lm_row_sum.data(),
              sc.lm_row_pen.data(), sc.lm_row_extra.data(), sc.lm_row_extra_cnt.data(), gn,
              lm_q4_, lm_s_, pkg->w_packed_buf.data(), pkg->w_scales_f16.data(),
              H, V, ids_ptr, ids_len, rep_penalty, out_tok, lm_par,
              drafts_ptr, out_max, out_tgt, out_prob);
        }
      } else {
        ops::shortlistLmHeadQ4Quantized(
            sc.lm_row_fp32.data(), sc.lm_row_q.data(), sc.lm_row_s.data(), sc.lm_row_sum.data(),
            sc.lm_row_pen.data(), sc.lm_row_extra.data(), sc.lm_row_extra_cnt.data(), gn,
            lm_q4_, lm_s_, H, V, ids_ptr, ids_len, rep_penalty, out_tok, lm_par,
            drafts_ptr, out_max, out_tgt, out_prob);
      }
    };

    float* grp_max_ptr = (out_max_logits || use_prefix_split) ? sc.lm_grp_max.data() : nullptr;
    const std::size_t head_len = use_prefix_split ? base_len : sl_len;
    dispatchLmHead(
        packed_sl, sl_ptr, head_len,
        lm_target_drafts ? sc.lm_row_drafts.data() : nullptr,
        sc.lm_grp_out.data(), grp_max_ptr,
        out_target_logits ? sc.lm_grp_tgt.data() : nullptr,
        out_max_probs ? sc.lm_grp_prob.data() : nullptr);

    if (use_prefix_split) {
      const std::int32_t* tail_ptr = sl_ptr + base_len;
      const std::size_t tail_len = sl_len - base_len;
      const auto p_tp0 = prof ? ProfClk::now() : ProfClk::time_point{};
      const std::uint64_t tail_hash = gpu::hashPrefix32(tail_ptr, tail_len);
      auto packed_tail = findCachedShortlist(tail_ptr, tail_len, tail_hash);
      if (!packed_tail && gn >= 4 && tail_len <= 4096) {
        packed_tail = getOrPackShortlist(pool, tail_ptr, tail_len, tail_hash);
      }
      if (prof) {
        prof_.lm_pack_ms += std::chrono::duration<double, std::milli>(ProfClk::now() - p_tp0).count();
      }
      std::vector<std::int32_t> tail_out(gn, 0);
      std::vector<float> tail_max(gn, -std::numeric_limits<float>::infinity());
      std::vector<float> tail_prob(out_max_probs ? gn : 0, 1.0f);
      dispatchLmHead(
          packed_tail, tail_ptr, tail_len, nullptr,
          tail_out.data(), tail_max.data(), nullptr,
          out_max_probs ? tail_prob.data() : nullptr);
      for (std::size_t i = 0; i < gn; ++i) {
        const float m1 = sc.lm_grp_max[i];
        const float m2 = tail_max[i];
        if (out_max_probs) {
          const float p1 = std::max(1e-30f, sc.lm_grp_prob[i]);
          const float p2 = std::max(1e-30f, tail_prob[i]);
          const float m_star = std::max(m1, m2);
          const double z =
              (m1 > -1e29f ? static_cast<double>(std::exp(m1 - m_star)) / static_cast<double>(p1) : 0.0) +
              (m2 > -1e29f ? static_cast<double>(std::exp(m2 - m_star)) / static_cast<double>(p2) : 0.0);
          sc.lm_grp_prob[i] = (z > 0.0) ? static_cast<float>(std::min(1.0, 1.0 / z)) : 1.0f;
        }
        if (m2 > m1) {
          sc.lm_grp_max[i] = m2;
          sc.lm_grp_out[i] = tail_out[i];
        }
      }
    }
    if (prof) {
      prof_.lm_head_ms += std::chrono::duration<double, std::milli>(ProfClk::now() - p_lm0).count();
    }

    for (std::size_t i = 0; i < gn; ++i) {
      const std::size_t src_idx = group_indices[i];
      out_next_tokens[src_idx] = sc.lm_grp_out[i];
      if (out_max_logits) out_max_logits[src_idx] = sc.lm_grp_max[i];
      if (out_target_logits) out_target_logits[src_idx] = sc.lm_grp_tgt[i];
      if (out_max_probs) out_max_probs[src_idx] = sc.lm_grp_prob[i];
    }
  };

  if (all_same_shortlist) {
    std::vector<std::size_t> all_idx(num_lm);
    std::iota(all_idx.begin(), all_idx.end(), 0);
    run_lm_group(all_idx, eff_sl[0], eff_len[0], eff_hash[0]);
  } else {
    std::vector<bool> done_lm(num_lm, false);
    for (std::size_t i = 0; i < num_lm; ++i) {
      if (done_lm[i]) continue;
      std::vector<std::size_t> grp;
      grp.push_back(i);
      done_lm[i] = true;
      for (std::size_t j = i + 1; j < num_lm; ++j) {
        if (done_lm[j]) continue;
        if (eff_hash[j] == eff_hash[i] &&
            eff_len[j] == eff_len[i] &&
            (eff_len[j] == 0 ||
             std::memcmp(eff_sl[j], eff_sl[i], eff_len[j] * sizeof(std::int32_t)) == 0)) {
          grp.push_back(j);
          done_lm[j] = true;
        }
      }
      run_lm_group(grp, eff_sl[i], eff_len[i], eff_hash[i]);
    }
  }
}

void DirectCpuLlmEngine::refineLmHeadTailRows(
    SpinBarrierPool* pool,
    EngineScratch& sc,
    const std::size_t* tidx_list,
    const std::uint64_t* const* row_pen_bits,
    const std::int32_t* const* row_extra_pen,
    const std::size_t* row_extra_pen_count,
    const std::int32_t* const* tail_shortlists,
    const std::size_t* tail_lens,
    std::size_t num_rows,
    float rep_penalty,
    bool has_moe,
    std::int32_t* io_best_tokens,
    float* io_best_logits,
    float* io_max_probs) {
  if (num_rows == 0) return;
  std::vector<std::uint64_t> tail_hashes(num_rows, 0);
  for (std::size_t i = 0; i < num_rows; ++i) {
    if (i > 0 && tail_shortlists[i] == tail_shortlists[i - 1] && tail_lens[i] == tail_lens[i - 1]) {
      tail_hashes[i] = tail_hashes[i - 1];
    } else if (tail_lens[i] > 0) {
      tail_hashes[i] = gpu::hashPrefix32(tail_shortlists[i], tail_lens[i]);
    }
  }
  std::vector<std::int32_t> tail_tok(num_rows, 0);
  std::vector<float> tail_logit(num_rows, -std::numeric_limits<float>::infinity());
  std::vector<float> tail_prob(io_max_probs ? num_rows : 0, 1.0f);

  runShortlistLmHead(
      pool, sc, tidx_list, row_pen_bits, row_extra_pen, row_extra_pen_count,
      tail_shortlists, tail_lens, tail_hashes.data(), nullptr,
      num_rows, 0, true, rep_penalty, has_moe,
      tail_tok.data(), tail_logit.data(), nullptr, io_max_probs ? tail_prob.data() : nullptr);

  for (std::size_t r = 0; r < num_rows; ++r) {
    const float m1 = io_best_logits[r];
    const float m2 = tail_logit[r];
    if (io_max_probs) {
      const float p1 = std::max(1e-30f, io_max_probs[r]);
      const float p2 = std::max(1e-30f, tail_prob[r]);
      const float m_star = std::max(m1, m2);
      const double z =
          (m1 > -1e29f ? static_cast<double>(std::exp(m1 - m_star)) / static_cast<double>(p1) : 0.0) +
          (m2 > -1e29f ? static_cast<double>(std::exp(m2 - m_star)) / static_cast<double>(p2) : 0.0);
      io_max_probs[r] = (z > 0.0) ? static_cast<float>(std::min(1.0, 1.0 / z)) : 1.0f;
    }
    if (m2 > m1) {
      io_best_logits[r] = m2;
      io_best_tokens[r] = tail_tok[r];
    }
  }
}

void DirectCpuLlmEngine::screenWithEarlyExitLens(
    SpinBarrierPool* pool,
    EngineScratch& sc,
    const std::size_t* lm_token_indices,
    const std::uint64_t* const* lm_pen_bits,
    const std::int32_t* const* lm_extra_pen,
    const std::size_t* lm_extra_pen_count,
    const std::int32_t* const* lm_shortlists,
    const std::size_t* lm_shortlist_lens,
    const std::uint64_t* lm_shortlist_hashes,
    const std::int32_t* lm_target_drafts,
    std::size_t num_lm,
    std::size_t screen_limit,
    float rep_penalty,
    bool has_moe,
    std::int32_t* out_next_tokens,
    float* out_max_logits,
    float* out_target_logits,
    float* out_max_probs) {
  if (num_lm == 0 || !early_exit_lens_.loaded()) return;
  const std::size_t H = static_cast<std::size_t>(cfg_.hiddenSize);
  const std::size_t nb_h = H / 64;
  const float eps = cfg_.rmsNormEps;
  const std::uint16_t* proj = early_exit_lens_.proj_f16.data();
  const float* norm_w = early_exit_lens_.norm_w.data();
  const int pcore_w = pool->pcoreThreads();
  const int aw = has_moe ? pcore_w : pool->activeWorkersForTokens(H);

  pool->parallelFor(H, [&](std::size_t r) {
    const std::uint16_t* w_row = proj + r * H;
    for (std::size_t base = 0; base < num_lm; base += 8) {
      const std::size_t cnt = std::min<std::size_t>(8, num_lm - base);
      float acc[8] = {};
      for (std::size_t k = 0; k < H; ++k) {
        const float wv = gpu::fp16ToFp32(w_row[k]);
        for (std::size_t m = 0; m < cnt; ++m) {
          acc[m] += wv * sc.hidden[lm_token_indices[base + m] * H + k];
        }
      }
      for (std::size_t m = 0; m < cnt; ++m) {
        sc.branch[(base + m) * H + r] = acc[m];
      }
    }
  }, aw);

  pool->parallelFor(num_lm, [&](std::size_t i) {
    float* nrm = sc.normed + i * H;
    ops::rmsNormRow(sc.branch + i * H, norm_w, H, eps, nrm);
    ops::quantizeRowBlock64EvenOdd(
        nrm, H, sc.xq_eo.data() + i * H, sc.xs_eo.data() + i * nb_h, sc.xsum8.data() + i * nb_h);
  }, std::min<int>(pcore_w, static_cast<int>(num_lm)));

  std::vector<std::size_t> seq_idx(num_lm);
  std::iota(seq_idx.begin(), seq_idx.end(), 0);
  runShortlistLmHead(
      pool, sc, seq_idx.data(), lm_pen_bits, lm_extra_pen, lm_extra_pen_count,
      lm_shortlists, lm_shortlist_lens, lm_shortlist_hashes, lm_target_drafts,
      num_lm, screen_limit, false, rep_penalty, has_moe,
      out_next_tokens, out_max_logits, out_target_logits, out_max_probs);
}

LlmBatchTranslateResult DirectCpuLlmEngine::translateBatchShard(
    SpinBarrierPool* pool,
    EngineScratch& sc,
    const LlmBatchTranslateRequest& req,
    const std::size_t* slot_indices,
    std::size_t num_items,
    const std::vector<std::int32_t>* item0_penalized_ids) {
  SpinBarrierPool::MainPinGuard pin_guard(pool);
  struct SpinGuard {
    SpinBarrierPool* p;
    explicit SpinGuard(SpinBarrierPool* pl, bool ecores) : p(pl) { if (p) p->setSpinning(true, ecores); }
    ~SpinGuard() { if (p) p->setSpinning(false, false); }
  } spin_guard(pool, (!moe_archive_) && num_items >= 12);

  const auto t_start = std::chrono::steady_clock::now();
  const std::size_t B = num_items;
  const std::size_t spec_k_max = std::clamp<std::size_t>(req.specDraftLen, 0, 64);
  const float rep_penalty = req.repetitionPenalty > 0.0f
      ? req.repetitionPenalty
      : (cfg_.recommendedRepetitionPenalty > 0.0f ? cfg_.recommendedRepetitionPenalty : 1.0f);
  const float eff_judge_margin = req.specJudgeMargin > 0.0f ? req.specJudgeMargin : spec_judge_margin_;
  float eff_strict_margin = req.specJudgeStrictMargin;
  float eff_uncertain_margin = req.specJudgeUncertainMargin;
  bool eff_full_pass = req.specFullPassAccept;
  gpu::resolveSpecAdaptiveEnv(eff_strict_margin, eff_uncertain_margin, eff_full_pass);
  const bool use_adaptive = (eff_strict_margin > 0.0f || eff_uncertain_margin > 0.0f);
  const float strict_m = (eff_strict_margin > 0.0f) ? eff_strict_margin : eff_judge_margin;
  const float uncertain_m = (eff_uncertain_margin > 0.0f) ? eff_uncertain_margin : eff_judge_margin;
  const bool use_judge = (eff_judge_margin > 0.0f) || use_adaptive;
  const bool track_probs = use_adaptive || req.collectProbs;
  const float eff_moe_thresh = req.moeTopKThreshold < 1.0f ? req.moeTopKThreshold : moe_topk_threshold_;
  const int eff_moe_min_k = req.moeMinTopK > 0 ? req.moeMinTopK : moe_min_topk_;
  const int eff_exit_layer = req.exitLayer > 0 ? req.exitLayer : default_exit_layer_;
  const float eff_max_mean_gap = std::max(0.0f, readEnvFloat("MTRAN_LLM_SPEC_MAX_MEAN_GAP", 1.65f));
  const float eff_min_tgt_prob = std::max(0.0f, readEnvFloat("MTRAN_LLM_SPEC_MIN_TGT_PROB", 0.020f));
  const std::size_t cfg_screen_len = static_cast<std::size_t>(std::max(0, readEnvInt("MTRAN_LLM_LM_SCREEN_LEN", 0)));

  std::vector<std::vector<std::int32_t>> eff_prefixes(B);
  std::vector<std::vector<std::int32_t>> eff_suffixes(B);
  std::vector<std::vector<std::int32_t>> eff_shortlists(B);
  std::vector<std::uint64_t> eff_shortlist_hashes(B, 0);

  for (std::size_t i = 0; i < B; ++i) {
    const auto& item = req.items[slot_indices[i]];
    const auto& src_pre = !item.prefixIds.empty() ? item.prefixIds : req.sharedPrefixIds;
    eff_prefixes[i].reserve(src_pre.size());
    for (auto v : src_pre) eff_prefixes[i].push_back(static_cast<std::int32_t>(v));

    if (item.suffixIds.empty() && eff_prefixes[i].empty()) {
      throw std::invalid_argument("translateBatch item has empty suffixIds with empty prefixIds");
    }
    eff_suffixes[i].reserve(item.suffixIds.size());
    for (auto v : item.suffixIds) eff_suffixes[i].push_back(static_cast<std::int32_t>(v));

    if (eff_suffixes[i].empty()) {
      eff_suffixes[i].push_back(eff_prefixes[i].back());
      eff_prefixes[i].pop_back();
    }

    const auto& src_sl = !item.shortlistIds.empty() ? item.shortlistIds : req.shortlistIds;
    eff_shortlists[i] = src_sl;
    eff_shortlist_hashes[i] = src_sl.empty() ? 0 : gpu::hashPrefix32(src_sl);
  }

  LlmBatchTranslateResult res;
  res.tokens.resize(B);

  const std::size_t V = static_cast<std::size_t>(cfg_.vocabSize);
  const std::size_t bitset_words = (V + 63) / 64;
  std::vector<std::vector<std::uint64_t>> slot_pen_bits(B, std::vector<std::uint64_t>(bitset_words, 0));
  auto markBit = [&](std::vector<std::uint64_t>& bits, std::int32_t tok) {
    if (tok >= 0 && static_cast<std::size_t>(tok) < V) {
      bits[static_cast<std::size_t>(tok) >> 6] |= (std::uint64_t{1} << (tok & 63));
    }
  };
  if (item0_penalized_ids && B > 0) {
    for (std::int32_t tok : *item0_penalized_ids) markBit(slot_pen_bits[0], tok);
  }

  // Deduplicate and resolve shared read-only prefix KV pages across shard items.
  bool any_prefix = false;
  bool all_prefix_hit = true;
  for (std::size_t i = 0; i < B; ++i) {
    const std::size_t sl_id = slot_indices[i];
    res.stats.promptTokens += eff_prefixes[i].size() + eff_suffixes[i].size();
    slot_prefixes_[sl_id].reset();
    slot_prefix_lens_[sl_id] = 0;
  }
  for (std::size_t i = 0; i < B; ++i) {
    const std::size_t sl_id = slot_indices[i];
    if (eff_prefixes[i].empty() || slot_prefixes_[sl_id]) continue;
    any_prefix = true;
    const std::uint64_t h = gpu::hashPrefix32(eff_prefixes[i]);
    auto entry = prefix_cache_capacity_ > 0 ? lookupPrefix(eff_prefixes[i], h) : nullptr;
    if (!entry) {
      all_prefix_hit = false;
      const std::size_t plen = eff_prefixes[i].size();
      slot_prefixes_[sl_id].reset();
      slot_prefix_lens_[sl_id] = 0;
      std::vector<std::int64_t> ppos(plen);
      std::vector<std::size_t> pslot(plen, sl_id);
      std::vector<std::size_t> pwpos(plen);
      for (std::size_t p = 0; p < plen; ++p) {
        ppos[p] = static_cast<std::int64_t>(p);
        pwpos[p] = p;
      }
      forwardTokens(pool, sc, eff_prefixes[i].data(), ppos.data(), pslot.data(), pwpos.data(), plen,
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                    rep_penalty, eff_moe_thresh, eff_moe_min_k, eff_exit_layer, nullptr, nullptr, nullptr);
      res.stats.forwardCalls++;
      entry = capturePrefixFromSlot(sl_id, eff_prefixes[i], h);
      if (prefix_cache_capacity_ > 0) insertPrefix(entry);
    }
    for (std::size_t j = i; j < B; ++j) {
      if (eff_prefixes[j] == eff_prefixes[i]) {
        const std::size_t j_sl = slot_indices[j];
        slot_prefixes_[j_sl] = entry;
        slot_prefix_lens_[j_sl] = eff_prefixes[j].size();
        for (std::int32_t tok : eff_prefixes[j]) markBit(slot_pen_bits[j], tok);
      }
    }
  }
  res.stats.prefixHit = any_prefix && all_prefix_hit;

  std::unordered_set<std::int32_t> stop_set;
  for (auto s : req.stopTokenIds) stop_set.insert(static_cast<std::int32_t>(s));
  const std::int32_t eos_id = static_cast<std::int32_t>(req.eosTokenId);
  auto is_stop = [&](std::int32_t tok) { return tok == eos_id || stop_set.count(tok) != 0; };

  std::vector<CpuDraftMatcher> matchers(B);
  for (std::size_t i = 0; i < B; ++i) matchers[i].reset(req.items[slot_indices[i]].draftIds);

  // All-batch 1-shot Bergamot draft verification controlled by request flags / TS.
  const std::size_t prefill_eff_k = spec_k_max;
  const bool do_oneshot = req.oneShotDraftPrefill && (prefill_eff_k > 0);

  std::vector<std::int32_t> pack_toks;
  std::vector<std::int64_t> pack_pos;
  std::vector<std::size_t> pack_slot, pack_wpos, pack_lm_idx;
  std::vector<const std::uint64_t*> pack_lm_pens;
  std::vector<std::size_t> pack_lm_extra_cnts;
  std::vector<std::size_t> pack_lm_extra_tok_offsets;
  std::vector<const std::int32_t*> pack_lm_sl;
  std::vector<std::size_t> pack_lm_sl_len;
  std::vector<std::uint64_t> pack_lm_sl_hash;
  std::vector<std::int32_t> pack_lm_target_draft;

  std::vector<std::size_t> past_lens(B);
  std::vector<std::size_t> item_k0(B, 0);
  std::vector<std::size_t> item_lm_off(B, 0);
  std::vector<std::size_t> item_pack_start_arr(B, 0);
  std::vector<std::size_t> item_pack_len_arr(B, 0);
  std::vector<std::vector<std::int32_t>> item_oneshot_drafts(B);
  bool any_oneshot_draft = false;

  for (std::size_t i = 0; i < B; ++i) {
    const auto& item = req.items[slot_indices[i]];
    const std::size_t sl_id = slot_indices[i];
    const std::size_t plen = eff_prefixes[i].size();
    const auto& suf = eff_suffixes[i];
    const std::size_t item_pack_start = pack_toks.size();
    item_pack_start_arr[i] = item_pack_start;
    for (std::size_t j = 0; j < suf.size(); ++j) {
      pack_toks.push_back(suf[j]);
      pack_pos.push_back(static_cast<std::int64_t>(plen + j));
      pack_slot.push_back(sl_id);
      pack_wpos.push_back(plen + j);
    }

    std::size_t k0 = 0;
    if (do_oneshot && !item.draftIds.empty() && item.maxNewTokens > 1) {
      const std::size_t max_k0 = std::min({prefill_eff_k, item.draftIds.size(), item.maxNewTokens - 1});
      for (std::size_t d = 0; d < max_k0; ++d) {
        const std::int32_t dt = static_cast<std::int32_t>(item.draftIds[d]);
        if (is_stop(dt)) break;
        item_oneshot_drafts[i].push_back(dt);
        pack_toks.push_back(dt);
        pack_pos.push_back(static_cast<std::int64_t>(plen + suf.size() + d));
        pack_slot.push_back(sl_id);
        pack_wpos.push_back(plen + suf.size() + d);
      }
      k0 = item_oneshot_drafts[i].size();
      if (k0 > 0) any_oneshot_draft = true;
    }
    item_pack_len_arr[i] = pack_toks.size() - item_pack_start;
    item_k0[i] = k0;
    item_lm_off[i] = pack_lm_idx.size();
    if (item.maxNewTokens > 0) {
      for (std::size_t m = 0; m < 1 + k0; ++m) {
        pack_lm_idx.push_back(item_pack_start + suf.size() - 1 + m);
        pack_lm_pens.push_back(slot_pen_bits[i].data());
        pack_lm_extra_tok_offsets.push_back(item_pack_start);
        pack_lm_extra_cnts.push_back(suf.size() + m);
        pack_lm_sl.push_back(eff_shortlists[i].empty() ? nullptr : eff_shortlists[i].data());
        pack_lm_sl_len.push_back(eff_shortlists[i].size());
        pack_lm_sl_hash.push_back(eff_shortlist_hashes[i]);
        pack_lm_target_draft.push_back(m < k0 ? item_oneshot_drafts[i][m] : -1);
      }
    }
    past_lens[i] = plen + suf.size();
  }

  std::vector<const std::int32_t*> pack_lm_extras(pack_lm_idx.size());
  for (std::size_t i = 0; i < pack_lm_idx.size(); ++i) {
    pack_lm_extras[i] = pack_toks.data() + pack_lm_extra_tok_offsets[i];
  }

  const std::size_t total_prefill_lm = pack_lm_idx.size();
  const std::size_t eff_prefill_screen_len = (use_judge && do_oneshot && any_oneshot_draft && cfg_screen_len > 0)
      ? cfg_screen_len
      : 0;
  const std::size_t total_L = layers_.size();
  const bool use_early_exit = early_exit_lens_.loaded() && early_exit_layer_ > 0 &&
                              early_exit_layer_ < total_L && eff_exit_layer == 0 &&
                              do_oneshot && any_oneshot_draft && total_prefill_lm > 0;

  double sum_max_prob = 0.0;
  std::size_t cnt_max_prob = 0;
  double min_max_prob = 1.0;
  std::vector<double> item_sum_prob(B, 0.0);
  std::vector<std::size_t> item_cnt_prob(B, 0);
  std::vector<double> item_min_prob(B, 1.0);
  auto recordItemProb = [&](std::size_t item_idx, float p) {
    const double dp = static_cast<double>(p);
    sum_max_prob += dp;
    min_max_prob = std::min(min_max_prob, dp);
    ++cnt_max_prob;
    item_sum_prob[item_idx] += dp;
    item_min_prob[item_idx] = std::min(item_min_prob[item_idx], dp);
    ++item_cnt_prob[item_idx];
  };

  std::vector<double> slot_cum_gap(B, 0.0);
  std::vector<std::size_t> slot_spec_accepted(B, 0);
  std::vector<std::size_t> slot_consec_nonexact(B, 0);
  auto evalMargin = [&](float max_p) noexcept -> float {
    if (!use_adaptive) return eff_judge_margin;
    return (max_p >= 0.85f) ? strict_m : (max_p < 0.65f ? uncertain_m : eff_judge_margin);
  };
  auto verifyDraftToken = [&](std::size_t item_idx, bool exact_ok, float max_l, float tgt_l, float max_p) noexcept -> bool {
    if (exact_ok) {
      ++slot_spec_accepted[item_idx];
      slot_consec_nonexact[item_idx] = 0;
      return true;
    }
    if (!use_judge) return false;
    const float eff_m = evalMargin(max_p);
    const float raw_diff = max_l - tgt_l;
    const bool margin_ok = (eff_m > 0.0f) && std::isfinite(tgt_l) && (raw_diff <= eff_m);
    if (!use_adaptive) return margin_ok;
    if (!margin_ok || slot_consec_nonexact[item_idx] >= 3) {
      slot_consec_nonexact[item_idx] = 0;
      return false;
    }
    const float gap = std::max(0.0f, raw_diff);
    const float implied_prob = max_p * std::exp(-gap);
    const double next_mean_gap =
        (slot_cum_gap[item_idx] + static_cast<double>(gap)) / static_cast<double>(slot_spec_accepted[item_idx] + 2);
    if (implied_prob < eff_min_tgt_prob || next_mean_gap > static_cast<double>(eff_max_mean_gap)) {
      slot_consec_nonexact[item_idx] = 0;
      return false;
    }
    ++slot_consec_nonexact[item_idx];
    ++slot_spec_accepted[item_idx];
    slot_cum_gap[item_idx] += static_cast<double>(gap);
    return true;
  };

  std::vector<bool> item_retired_early(B, false);
  std::vector<std::int32_t> rem_toks;
  std::vector<std::int64_t> rem_pos;
  std::vector<std::size_t> rem_slot, rem_wpos, rem_lm_idx, rem_lm_extra_cnts, rem_lm_extra_tok_offsets;
  std::vector<const std::uint64_t*> rem_lm_pens;
  std::vector<const std::int32_t*> rem_lm_sl;
  std::vector<std::size_t> rem_lm_sl_len;
  std::vector<std::uint64_t> rem_lm_sl_hash;
  std::vector<std::int32_t> rem_lm_target_draft;
  std::vector<const std::int32_t*> rem_lm_extras;

  const std::size_t* final_lm_idx_ptr = pack_lm_idx.data();
  std::size_t final_fwd_M = pack_toks.size();
  std::size_t final_fwd_num_lm = total_prefill_lm;
  std::vector<std::int32_t> prefill_next;
  std::vector<float> prefill_max_logits, prefill_tgt_logits, prefill_max_probs;

  if (use_early_exit) {
    forwardTokens(
        pool, sc,
        pack_toks.data(), pack_pos.data(), pack_slot.data(), pack_wpos.data(), pack_toks.size(),
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        0, rep_penalty, eff_moe_thresh, eff_moe_min_k, eff_exit_layer,
        nullptr, nullptr, nullptr, nullptr,
        0, early_exit_layer_, 0);

    std::vector<std::int32_t> early_next(total_prefill_lm, 0);
    std::vector<float> early_max_logits(total_prefill_lm, 0.0f);
    std::vector<float> early_tgt_logits(total_prefill_lm, 0.0f);
    std::vector<float> early_max_probs(total_prefill_lm, 1.0f);
    screenWithEarlyExitLens(
        pool, sc,
        pack_lm_idx.data(), pack_lm_pens.data(), pack_lm_extras.data(), pack_lm_extra_cnts.data(),
        pack_lm_sl.data(), pack_lm_sl_len.data(), pack_lm_sl_hash.data(), pack_lm_target_draft.data(),
        total_prefill_lm, cfg_screen_len > 0 ? cfg_screen_len : 2048,
        rep_penalty, moe_archive_ != nullptr,
        early_next.data(), early_max_logits.data(), early_tgt_logits.data(), early_max_probs.data());

    const float ee_min_prob = std::max(0.0f, readEnvFloat("MTRAN_LLM_EARLY_EXIT_MIN_PROB", 0.55f));
    const float ee_default_margin = use_judge
        ? std::min(1.0f, (strict_m > 0.0f ? strict_m : eff_judge_margin))
        : 0.0f;
    const float ee_margin = std::max(0.0f, readEnvFloat("MTRAN_LLM_EARLY_EXIT_MARGIN", ee_default_margin));
    const std::size_t H = static_cast<std::size_t>(cfg_.hiddenSize);

    for (std::size_t i = 0; i < B; ++i) {
      const auto& item = req.items[slot_indices[i]];
      const std::size_t k0 = item_k0[i];
      if (item.maxNewTokens == 0 || k0 == 0) continue;
      const std::size_t lm_off = item_lm_off[i];
      bool all_conf = true;
      std::size_t non_exact = 0;
      for (std::size_t j = 0; j < k0; ++j) {
        const float p = early_max_probs[lm_off + j];
        const bool exact_ok = (early_next[lm_off + j] == item_oneshot_drafts[i][j]);
        const bool judge_ok = !exact_ok && ee_margin > 0.0f &&
                              std::isfinite(early_tgt_logits[lm_off + j]) &&
                              (early_max_logits[lm_off + j] - early_tgt_logits[lm_off + j] <= ee_margin);
        if (!exact_ok) ++non_exact;
        if (p < ee_min_prob || (!exact_ok && !judge_ok) || non_exact > 2) {
          all_conf = false;
          break;
        }
      }
      if (!all_conf) continue;
      const std::int32_t bonus_tok = early_next[lm_off + k0];
      const bool can_full_pass = eff_full_pass && k0 == item.draftIds.size();
      const bool can_max_len = (k0 >= item.maxNewTokens);
      const bool can_stop_bonus = is_stop(bonus_tok) && (early_max_probs[lm_off + k0] >= ee_min_prob);
      if (can_full_pass || can_max_len || can_stop_bonus) {
        item_retired_early[i] = true;
        past_lens[i] += k0;
        for (std::size_t j = 0; j < k0; ++j) {
          res.tokens[i].push_back(item_oneshot_drafts[i][j]);
          if (track_probs) recordItemProb(i, early_max_probs[lm_off + j]);
        }
        if (track_probs && can_stop_bonus) recordItemProb(i, early_max_probs[lm_off + k0]);
        res.stats.acceptedDraftTokens += k0;
        matchers[i].advance(k0);
      }
    }

    for (std::size_t i = 0; i < B; ++i) {
      if (item_retired_early[i]) continue;
      const auto& item = req.items[slot_indices[i]];
      const std::size_t src_beg = item_pack_start_arr[i];
      const std::size_t len = item_pack_len_arr[i];
      const std::size_t dst_beg = rem_toks.size();
      for (std::size_t k = 0; k < len; ++k) {
        const std::size_t src_tok = src_beg + k;
        const std::size_t dst_tok = dst_beg + k;
        if (dst_tok != src_tok) {
          std::memmove(sc.hidden + dst_tok * H, sc.hidden + src_tok * H, H * sizeof(float));
        }
        rem_toks.push_back(pack_toks[src_tok]);
        rem_pos.push_back(pack_pos[src_tok]);
        rem_slot.push_back(pack_slot[src_tok]);
        rem_wpos.push_back(pack_wpos[src_tok]);
      }
      item_lm_off[i] = rem_lm_idx.size();
      if (item.maxNewTokens > 0) {
        const std::size_t k0 = item_k0[i];
        const std::size_t suf_sz = eff_suffixes[i].size();
        for (std::size_t m = 0; m < 1 + k0; ++m) {
          rem_lm_idx.push_back(dst_beg + suf_sz - 1 + m);
          rem_lm_pens.push_back(slot_pen_bits[i].data());
          rem_lm_extra_tok_offsets.push_back(dst_beg);
          rem_lm_extra_cnts.push_back(suf_sz + m);
          rem_lm_sl.push_back(eff_shortlists[i].empty() ? nullptr : eff_shortlists[i].data());
          rem_lm_sl_len.push_back(eff_shortlists[i].size());
          rem_lm_sl_hash.push_back(eff_shortlist_hashes[i]);
          rem_lm_target_draft.push_back(m < k0 ? item_oneshot_drafts[i][m] : -1);
        }
      }
    }

    rem_lm_extras.resize(rem_lm_idx.size());
    for (std::size_t i = 0; i < rem_lm_idx.size(); ++i) {
      rem_lm_extras[i] = rem_toks.data() + rem_lm_extra_tok_offsets[i];
    }
    final_fwd_M = rem_toks.size();
    final_fwd_num_lm = rem_lm_idx.size();
    final_lm_idx_ptr = rem_lm_idx.data();
    prefill_next.assign(final_fwd_num_lm, 0);
    if (use_judge) {
      prefill_max_logits.assign(final_fwd_num_lm, 0.0f);
      prefill_tgt_logits.assign(final_fwd_num_lm, 0.0f);
    }
    if (track_probs) prefill_max_probs.assign(final_fwd_num_lm, 1.0f);
    if (!rem_toks.empty()) {
      forwardTokens(
          pool, sc,
          rem_toks.data(), rem_pos.data(), rem_slot.data(), rem_wpos.data(), rem_toks.size(),
          rem_lm_idx.data(), rem_lm_pens.data(), rem_lm_extras.data(), rem_lm_extra_cnts.data(),
          rem_lm_sl.data(), rem_lm_sl_len.data(), rem_lm_sl_hash.data(),
          use_judge ? rem_lm_target_draft.data() : nullptr,
          final_fwd_num_lm, rep_penalty, eff_moe_thresh, eff_moe_min_k, eff_exit_layer,
          prefill_next.data(),
          use_judge ? prefill_max_logits.data() : nullptr,
          use_judge ? prefill_tgt_logits.data() : nullptr,
          track_probs ? prefill_max_probs.data() : nullptr,
          early_exit_layer_, 0, eff_prefill_screen_len);
    }
  } else {
    prefill_next.assign(total_prefill_lm, 0);
    if (use_judge) {
      prefill_max_logits.assign(total_prefill_lm, 0.0f);
      prefill_tgt_logits.assign(total_prefill_lm, 0.0f);
    }
    if (track_probs) prefill_max_probs.assign(total_prefill_lm, 1.0f);
    forwardTokens(
        pool, sc,
        pack_toks.data(), pack_pos.data(), pack_slot.data(), pack_wpos.data(), pack_toks.size(),
        pack_lm_idx.data(), pack_lm_pens.data(), pack_lm_extras.data(), pack_lm_extra_cnts.data(),
        pack_lm_sl.data(), pack_lm_sl_len.data(), pack_lm_sl_hash.data(),
        use_judge ? pack_lm_target_draft.data() : nullptr,
        total_prefill_lm, rep_penalty, eff_moe_thresh, eff_moe_min_k, eff_exit_layer,
        prefill_next.data(),
        use_judge ? prefill_max_logits.data() : nullptr,
        use_judge ? prefill_tgt_logits.data() : nullptr,
        track_probs ? prefill_max_probs.data() : nullptr,
        0, 0, eff_prefill_screen_len);
  }
  res.stats.forwardCalls++;
  res.stats.ttftMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();

  std::vector<std::int32_t> cur_toks(B, 0);
  std::vector<std::size_t> active_slots;
  active_slots.reserve(B);

  std::vector<std::size_t> item_bonus_row(B, 0);
  std::vector<bool> item_full_pass_done(B, false);
  std::vector<bool> item_has_bonus_row(B, false);

  std::vector<std::size_t> ref_items, ref_lm_rows, ref_tidx, ref_extra_cnt, ref_tail_len;
  std::vector<const std::uint64_t*> ref_pen;
  std::vector<const std::int32_t*> ref_extra, ref_tail_sl;
  std::vector<std::int32_t> ref_tok;
  std::vector<float> ref_logit, ref_prob;

  const bool prefill_pruned = (final_fwd_num_lm > 0) && (final_fwd_num_lm < final_fwd_M);
  const auto& final_lm_pens_vec = use_early_exit ? rem_lm_pens : pack_lm_pens;
  const auto& final_lm_extras_vec = use_early_exit ? rem_lm_extras : pack_lm_extras;
  const auto& final_lm_extra_cnts_vec = use_early_exit ? rem_lm_extra_cnts : pack_lm_extra_cnts;

  for (std::size_t i = 0; i < B; ++i) {
    if (item_retired_early[i]) continue;
    const auto& item = req.items[slot_indices[i]];
    if (item.maxNewTokens == 0) continue;
    for (std::int32_t tok : eff_suffixes[i]) markBit(slot_pen_bits[i], tok);
    const std::size_t lm_off = item_lm_off[i];
    const std::size_t k0 = item_k0[i];
    std::size_t accepted = 0;
    std::size_t bonus_row = lm_off;
    for (std::size_t j = 0; j < k0; ++j) {
      const std::int32_t dt = item_oneshot_drafts[i][j];
      const bool exact_ok = (prefill_next[lm_off + j] == dt);
      const float max_l = use_judge ? prefill_max_logits[lm_off + j] : 0.0f;
      const float tgt_l = use_judge ? prefill_tgt_logits[lm_off + j] : 0.0f;
      const float max_p = track_probs ? prefill_max_probs[lm_off + j] : 1.0f;
      if (verifyDraftToken(i, exact_ok, max_l, tgt_l, max_p)) {
        if (track_probs) recordItemProb(i, max_p);
        ++accepted;
        bonus_row = lm_off + j + 1;
      } else {
        bonus_row = lm_off + j;
        break;
      }
    }
    const bool full_pass_done =
        eff_full_pass && k0 > 0 && accepted == k0 && k0 == item.draftIds.size();
    item_bonus_row[i] = bonus_row;
    item_full_pass_done[i] = full_pass_done;
    item_has_bonus_row[i] = !full_pass_done;
    if (k0 > 0) {
      past_lens[i] += accepted;
      for (std::size_t j = 0; j < accepted; ++j) {
        markBit(slot_pen_bits[i], item_oneshot_drafts[i][j]);
        res.tokens[i].push_back(item_oneshot_drafts[i][j]);
      }
      res.stats.acceptedDraftTokens += accepted;
      matchers[i].advance(accepted);
    }
    if (!full_pass_done && eff_prefill_screen_len > 0 && eff_shortlists[i].size() > eff_prefill_screen_len) {
      ref_items.push_back(i);
      ref_lm_rows.push_back(bonus_row);
      ref_tidx.push_back(prefill_pruned ? bonus_row : final_lm_idx_ptr[bonus_row]);
      ref_pen.push_back(final_lm_pens_vec[bonus_row]);
      ref_extra.push_back(final_lm_extras_vec[bonus_row]);
      ref_extra_cnt.push_back(final_lm_extra_cnts_vec[bonus_row]);
      ref_tail_sl.push_back(eff_shortlists[i].data() + eff_prefill_screen_len);
      ref_tail_len.push_back(eff_shortlists[i].size() - eff_prefill_screen_len);
      ref_tok.push_back(prefill_next[bonus_row]);
      ref_logit.push_back(prefill_max_logits[bonus_row]);
      if (track_probs) ref_prob.push_back(prefill_max_probs[bonus_row]);
    }
  }

  if (!ref_items.empty()) {
    refineLmHeadTailRows(
        pool, sc, ref_tidx.data(), ref_pen.data(), ref_extra.data(), ref_extra_cnt.data(),
        ref_tail_sl.data(), ref_tail_len.data(), ref_items.size(), rep_penalty, moe_archive_ != nullptr,
        ref_tok.data(), ref_logit.data(), track_probs ? ref_prob.data() : nullptr);
    for (std::size_t r = 0; r < ref_items.size(); ++r) {
      const std::size_t lm_r = ref_lm_rows[r];
      prefill_next[lm_r] = ref_tok[r];
      prefill_max_logits[lm_r] = ref_logit[r];
      if (track_probs) prefill_max_probs[lm_r] = ref_prob[r];
    }
  }

  for (std::size_t i = 0; i < B; ++i) {
    if (item_retired_early[i] || !item_has_bonus_row[i]) continue;
    const auto& item = req.items[slot_indices[i]];
    const std::size_t bonus_row = item_bonus_row[i];
    const std::int32_t bonus_tok = prefill_next[bonus_row];
    if (track_probs && bonus_row < prefill_max_probs.size()) recordItemProb(i, prefill_max_probs[bonus_row]);
    cur_toks[i] = bonus_tok;
    if (!is_stop(bonus_tok) && res.tokens[i].size() < item.maxNewTokens) {
      active_slots.push_back(i);
    }
  }

  std::vector<std::vector<std::int32_t>> slot_drafts(B);
  std::vector<bool> slot_from_bergamot(B, false);
  std::vector<std::size_t> run_slots;
  run_slots.reserve(B);
  std::vector<std::int32_t> step_toks, step_next;
  std::vector<std::int64_t> step_pos;
  std::vector<std::size_t> step_slot, step_wpos, step_lm_idx, step_lm_extra_cnt;
  std::vector<const std::uint64_t*> step_lm_pen;
  std::vector<std::size_t> step_lm_extra_offs;
  std::vector<const std::int32_t*> step_lm_sl;
  std::vector<std::size_t> step_lm_sl_len;
  std::vector<std::uint64_t> step_lm_sl_hash;
  std::vector<std::int32_t> step_lm_target_draft;
  std::vector<const std::int32_t*> step_lm_extra;
  std::vector<std::size_t> slot_step_offset(B);
  std::vector<std::size_t> slot_step_len(B);
  std::vector<float> step_max_logits, step_tgt_logits, step_max_probs;

  while (!active_slots.empty()) {
    step_toks.clear();
    step_pos.clear();
    step_slot.clear();
    step_wpos.clear();
    step_lm_idx.clear();
    step_lm_pen.clear();
    step_lm_extra_offs.clear();
    step_lm_extra_cnt.clear();
    step_lm_sl.clear();
    step_lm_sl_len.clear();
    step_lm_sl_hash.clear();
    step_lm_target_draft.clear();
    run_slots.clear();

    const std::size_t eff_k_max = spec_k_max;

    for (std::size_t s : active_slots) {
      const auto& item = req.items[slot_indices[s]];
      const std::int32_t prev_tok = res.tokens[s].empty() ? 0 : res.tokens[s].back();
      const bool has_prev = !res.tokens[s].empty();
      res.tokens[s].push_back(cur_toks[s]);
      if (res.tokens[s].size() >= item.maxNewTokens) continue;
      run_slots.push_back(s);

      const std::size_t rem = item.maxNewTokens - res.tokens[s].size();
      const std::size_t k_budget = std::min(eff_k_max, rem);
      std::size_t bergamot_budget = 0;
      if (eff_k_max > 0) {
        if (moe_archive_) {
          bergamot_budget = k_budget;
        } else if (active_slots.size() <= 2) {
          bergamot_budget = std::min<std::size_t>(std::max<std::size_t>(eff_k_max, 24), rem);
        } else {
          bergamot_budget = std::min<std::size_t>(std::min<std::size_t>(eff_k_max, 8), rem);
        }
      }
      slot_drafts[s].clear();
      slot_from_bergamot[s] = false;
      if (bergamot_budget > 0 && !matchers[s].empty()) {
        const bool allow_skip1 = (eff_judge_margin >= 2.0f || uncertain_m >= 2.0f);
        slot_from_bergamot[s] = matchers[s].propose(
            prev_tok, has_prev, cur_toks[s], bergamot_budget, is_stop, slot_drafts[s], allow_skip1);
      }
      if (slot_drafts[s].empty() && k_budget > 0 && req.ngramSpeculative) {
        gpu::findNgramDraft32(eff_suffixes[s], res.tokens[s], k_budget, eos_id, stop_set, slot_drafts[s]);
      }
    }

    if (run_slots.empty()) break;

    for (std::size_t s : run_slots) {
      const std::size_t sl_id = slot_indices[s];
      const std::size_t K = slot_drafts[s].size();
      const std::size_t off = step_toks.size();
      slot_step_offset[s] = off;
      slot_step_len[s] = 1 + K;
      step_toks.push_back(cur_toks[s]);
      step_pos.push_back(static_cast<std::int64_t>(past_lens[s]));
      step_slot.push_back(sl_id);
      step_wpos.push_back(past_lens[s]);
      for (std::size_t i = 0; i < K; ++i) {
        step_toks.push_back(slot_drafts[s][i]);
        step_pos.push_back(static_cast<std::int64_t>(past_lens[s] + 1 + i));
        step_slot.push_back(sl_id);
        step_wpos.push_back(past_lens[s] + 1 + i);
      }
    }

    const std::size_t total_step_tokens = step_toks.size();
    for (std::size_t s : run_slots) {
      const std::size_t off = slot_step_offset[s];
      const std::size_t len = slot_step_len[s];
      const std::size_t K = slot_drafts[s].size();
      for (std::size_t i = 0; i < len; ++i) {
        step_lm_idx.push_back(off + i);
        step_lm_pen.push_back(slot_pen_bits[s].data());
        step_lm_extra_offs.push_back(off);
        step_lm_extra_cnt.push_back(i + 1);
        step_lm_sl.push_back(eff_shortlists[s].empty() ? nullptr : eff_shortlists[s].data());
        step_lm_sl_len.push_back(eff_shortlists[s].size());
        step_lm_sl_hash.push_back(eff_shortlist_hashes[s]);
        step_lm_target_draft.push_back((i < K && slot_from_bergamot[s]) ? slot_drafts[s][i] : -1);
      }
    }

    step_lm_extra.resize(total_step_tokens);
    for (std::size_t i = 0; i < total_step_tokens; ++i) {
      step_lm_extra[i] = step_toks.data() + step_lm_extra_offs[i];
    }

    step_next.resize(total_step_tokens);
    if (use_judge) {
      step_max_logits.resize(total_step_tokens);
      step_tgt_logits.resize(total_step_tokens);
    }
    if (track_probs) step_max_probs.resize(total_step_tokens);

    bool any_k2 = false;
    for (std::size_t s : run_slots) {
      if (slot_drafts[s].size() >= 2) {
        any_k2 = true;
        break;
      }
    }
    const std::size_t eff_step_screen_len = (use_judge && any_k2 && cfg_screen_len > 0) ? cfg_screen_len : 0;

    forwardTokens(
        pool, sc,
        step_toks.data(), step_pos.data(), step_slot.data(), step_wpos.data(), total_step_tokens,
        step_lm_idx.data(), step_lm_pen.data(), step_lm_extra.data(), step_lm_extra_cnt.data(),
        step_lm_sl.data(), step_lm_sl_len.data(), step_lm_sl_hash.data(),
        use_judge ? step_lm_target_draft.data() : nullptr,
        total_step_tokens, rep_penalty, eff_moe_thresh, eff_moe_min_k, eff_exit_layer,
        step_next.data(),
        use_judge ? step_max_logits.data() : nullptr,
        use_judge ? step_tgt_logits.data() : nullptr,
        track_probs ? step_max_probs.data() : nullptr,
        0, 0, eff_step_screen_len);
    res.stats.forwardCalls++;

    active_slots.clear();
    ref_items.clear();
    ref_lm_rows.clear();
    ref_tidx.clear();
    ref_pen.clear();
    ref_extra.clear();
    ref_extra_cnt.clear();
    ref_tail_sl.clear();
    ref_tail_len.clear();
    ref_tok.clear();
    ref_logit.clear();
    ref_prob.clear();

    for (std::size_t s : run_slots) {
      const auto& item = req.items[slot_indices[s]];
      const std::size_t off = slot_step_offset[s];
      const std::size_t K = slot_drafts[s].size();
      std::size_t accepted = 0;
      std::size_t bonus_row = off;
      for (std::size_t i = 0; i < K; ++i) {
        const bool exact_ok = (step_next[off + i] == slot_drafts[s][i]);
        const float max_l = use_judge ? step_max_logits[off + i] : 0.0f;
        const float tgt_l = use_judge ? step_tgt_logits[off + i] : 0.0f;
        const float max_p = track_probs ? step_max_probs[off + i] : 1.0f;
        const bool draft_ok = slot_from_bergamot[s]
            ? verifyDraftToken(s, exact_ok, max_l, tgt_l, max_p)
            : exact_ok;
        if (draft_ok) {
          if (track_probs) recordItemProb(s, max_p);
          ++accepted;
          bonus_row = off + i + 1;
        } else {
          bonus_row = off + i;
          break;
        }
      }
      past_lens[s] += 1 + accepted;
      for (std::size_t i = 0; i < 1 + accepted; ++i) markBit(slot_pen_bits[s], step_toks[off + i]);
      for (std::size_t i = 0; i < accepted; ++i) res.tokens[s].push_back(slot_drafts[s][i]);
      res.stats.acceptedDraftTokens += accepted;
      if (slot_from_bergamot[s]) matchers[s].advance(accepted);
      const bool decode_full_pass =
          eff_full_pass && slot_from_bergamot[s] && K >= 3 && accepted == K &&
          matchers[s].atEnd(is_stop) &&
          (res.tokens[s].size() * 4 >= item.draftIds.size() * 3);
      item_bonus_row[s] = bonus_row;
      item_full_pass_done[s] = decode_full_pass;
      if (!decode_full_pass && eff_step_screen_len > 0 && eff_shortlists[s].size() > eff_step_screen_len) {
        ref_items.push_back(s);
        ref_lm_rows.push_back(bonus_row);
        ref_tidx.push_back(step_lm_idx[bonus_row]);
        ref_pen.push_back(step_lm_pen[bonus_row]);
        ref_extra.push_back(step_lm_extra[bonus_row]);
        ref_extra_cnt.push_back(step_lm_extra_cnt[bonus_row]);
        ref_tail_sl.push_back(eff_shortlists[s].data() + eff_step_screen_len);
        ref_tail_len.push_back(eff_shortlists[s].size() - eff_step_screen_len);
        ref_tok.push_back(step_next[bonus_row]);
        ref_logit.push_back(step_max_logits[bonus_row]);
        if (track_probs) ref_prob.push_back(step_max_probs[bonus_row]);
      }
    }

    if (!ref_items.empty()) {
      refineLmHeadTailRows(
          pool, sc, ref_tidx.data(), ref_pen.data(), ref_extra.data(), ref_extra_cnt.data(),
          ref_tail_sl.data(), ref_tail_len.data(), ref_items.size(), rep_penalty, moe_archive_ != nullptr,
          ref_tok.data(), ref_logit.data(), track_probs ? ref_prob.data() : nullptr);
      for (std::size_t r = 0; r < ref_items.size(); ++r) {
        const std::size_t lm_r = ref_lm_rows[r];
        step_next[lm_r] = ref_tok[r];
        step_max_logits[lm_r] = ref_logit[r];
        if (track_probs) step_max_probs[lm_r] = ref_prob[r];
      }
    }

    for (std::size_t s : run_slots) {
      if (item_full_pass_done[s]) continue;
      const auto& item = req.items[slot_indices[s]];
      const std::size_t bonus_row = item_bonus_row[s];
      const std::int32_t bonus_tok = step_next[bonus_row];
      if (track_probs) recordItemProb(s, step_max_probs[bonus_row]);
      cur_toks[s] = bonus_tok;
      if (!is_stop(bonus_tok) && res.tokens[s].size() < item.maxNewTokens) {
        active_slots.push_back(s);
      }
    }
  }

  for (std::size_t i = 0; i < B; ++i) res.stats.generatedTokens += res.tokens[i].size();
  res.stats.totalMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
  res.stats.meanMaxProb = cnt_max_prob > 0 ? (sum_max_prob / static_cast<double>(cnt_max_prob)) : 0.0;
  res.stats.minMaxProb = cnt_max_prob > 0 ? min_max_prob : 1.0;
  if (track_probs) {
    res.stats.itemMeanMaxProbs.resize(B, 0.0f);
    res.stats.itemMinMaxProbs.resize(B, 1.0f);
    for (std::size_t i = 0; i < B; ++i) {
      res.stats.itemMeanMaxProbs[i] = item_cnt_prob[i] > 0
          ? static_cast<float>(item_sum_prob[i] / static_cast<double>(item_cnt_prob[i]))
          : 0.0f;
      res.stats.itemMinMaxProbs[i] = item_cnt_prob[i] > 0
          ? static_cast<float>(item_min_prob[i])
          : 1.0f;
    }
  }
  return res;
}

LlmBatchTranslateResult DirectCpuLlmEngine::translateBatchImpl(
    const LlmBatchTranslateRequest& req,
    const std::vector<std::int32_t>* item0_penalized_ids) {
  if (!initialized_) throw std::runtime_error("LLM session is closed");
  if (req.items.empty()) throw std::invalid_argument("translateBatch requires non-empty items");

  const auto t_start = std::chrono::steady_clock::now();
  if (profile_enabled_) prof_.reset();

  const std::size_t B = req.items.size();
  const std::size_t spec_k_max = std::clamp<std::size_t>(req.specDraftLen, 0, 64);

  std::size_t max_prefix_len = 0;
  std::size_t max_suffix_decode = 0;
  for (std::size_t i = 0; i < B; ++i) {
    const auto& src_pre = !req.items[i].prefixIds.empty() ? req.items[i].prefixIds : req.sharedPrefixIds;
    max_prefix_len = std::max(max_prefix_len, src_pre.size());
    const std::size_t item_draft_headroom =
        (!req.items[i].draftIds.empty() && spec_k_max > 0) ? std::max<std::size_t>(spec_k_max, 32) : spec_k_max;
    max_suffix_decode = std::max(max_suffix_decode,
        req.items[i].suffixIds.size() + std::max<std::size_t>(1, req.items[i].maxNewTokens) + item_draft_headroom + 4);
  }
  ensureKvSlotsAndSeq(B, std::max(max_prefix_len, max_suffix_decode));

  const bool have_dual_ccd = (ccd_pools_.size() >= 2);
  bool use_ccd_shard = false;
  if (have_dual_ccd && B >= 2) {
    if (ccd_shard_mode_ > 0) {
      use_ccd_shard = true;
    } else if (ccd_shard_mode_ < 0 && moe_archive_ != nullptr && B <= 4) {
      // Only auto-shard MoE on compute-heavy B=2..4 prefills; dense batches stay unified to avoid 2x DRAM sweeps.
      std::size_t total_tok = 0;
      for (std::size_t i = 0; i < B; ++i) {
        total_tok += req.items[i].suffixIds.size() + req.items[i].draftIds.size();
      }
      use_ccd_shard = (total_tok / B) >= 32;
    }
  }

  if (use_ccd_shard) {
    const std::size_t S = ccd_pools_.size();
    std::vector<std::size_t> order(B);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      const std::size_t la = req.items[a].suffixIds.size() + req.items[a].draftIds.size();
      const std::size_t lb = req.items[b].suffixIds.size() + req.items[b].draftIds.size();
      return la > lb;
    });

    std::vector<std::vector<std::size_t>> shard_slots(S);
    std::vector<std::size_t> shard_load(S, 0);
    for (std::size_t idx : order) {
      std::size_t best_s = 0;
      for (std::size_t s = 1; s < S; ++s) {
        if (shard_load[s] < shard_load[best_s]) best_s = s;
      }
      shard_slots[best_s].push_back(idx);
      shard_load[best_s] += req.items[idx].suffixIds.size() + req.items[idx].draftIds.size() + 1;
    }

    // Warm shared prefix on shard 0 first if all items share a single prefix and cache misses.
    if (!req.sharedPrefixIds.empty() && prefix_cache_capacity_ > 0) {
      std::vector<std::int32_t> shared_p;
      shared_p.reserve(req.sharedPrefixIds.size());
      for (auto v : req.sharedPrefixIds) shared_p.push_back(static_cast<std::int32_t>(v));
      const std::uint64_t h = gpu::hashPrefix32(shared_p);
      if (!lookupPrefix(shared_p, h)) {
        const std::size_t plen = shared_p.size();
        slot_prefixes_[0].reset();
        slot_prefix_lens_[0] = 0;
        std::vector<std::int64_t> ppos(plen);
        std::vector<std::size_t> pslot(plen, 0);
        std::vector<std::size_t> pwpos(plen);
        for (std::size_t p = 0; p < plen; ++p) {
          ppos[p] = static_cast<std::int64_t>(p);
          pwpos[p] = p;
        }
        const float rp = req.repetitionPenalty > 0.0f
            ? req.repetitionPenalty
            : (cfg_.recommendedRepetitionPenalty > 0.0f ? cfg_.recommendedRepetitionPenalty : 1.0f);
        const float emt = req.moeTopKThreshold < 1.0f ? req.moeTopKThreshold : moe_topk_threshold_;
        const int emk = req.moeMinTopK > 0 ? req.moeMinTopK : moe_min_topk_;
        const int exl = req.exitLayer > 0 ? req.exitLayer : default_exit_layer_;
        forwardTokens(ccd_pools_[0].get(), scratches_[0], shared_p.data(), ppos.data(), pslot.data(), pwpos.data(), plen,
                      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                      rp, emt, emk, exl, nullptr, nullptr, nullptr);
        insertPrefix(capturePrefixFromSlot(0, shared_p, h));
      }
    }

    std::vector<LlmBatchTranslateResult> shard_res(S);
    std::vector<std::thread> shard_threads;
    shard_threads.reserve(S - 1);
    for (std::size_t s = 1; s < S; ++s) {
      if (shard_slots[s].empty()) continue;
      shard_threads.emplace_back([&, s] {
        shard_res[s] = translateBatchShard(
            ccd_pools_[s].get(), scratches_[s], req,
            shard_slots[s].data(), shard_slots[s].size(), nullptr);
      });
    }
    if (!shard_slots[0].empty()) {
      const std::vector<std::int32_t>* p0 = nullptr;
      for (std::size_t idx : shard_slots[0]) {
        if (idx == 0) p0 = item0_penalized_ids;
      }
      shard_res[0] = translateBatchShard(
          ccd_pools_[0].get(), scratches_[0], req,
          shard_slots[0].data(), shard_slots[0].size(), p0);
    }
    for (auto& t : shard_threads) {
      if (t.joinable()) t.join();
    }

    LlmBatchTranslateResult res;
    res.tokens.resize(B);
    res.stats.prefixHit = true;
    bool any_hit = false;
    double prob_w_sum = 0.0;
    std::size_t prob_w_cnt = 0;
    double min_p = 1.0;
    const bool shard_has_probs = std::any_of(shard_res.begin(), shard_res.end(),
        [](const LlmBatchTranslateResult& r) { return !r.stats.itemMeanMaxProbs.empty(); });
    if (shard_has_probs) {
      res.stats.itemMeanMaxProbs.assign(B, 0.0f);
      res.stats.itemMinMaxProbs.assign(B, 1.0f);
    }

    for (std::size_t s = 0; s < S; ++s) {
      if (shard_slots[s].empty()) continue;
      const auto& sr = shard_res[s];
      for (std::size_t j = 0; j < shard_slots[s].size(); ++j) {
        const std::size_t dst_idx = shard_slots[s][j];
        res.tokens[dst_idx] = std::move(sr.tokens[j]);
        if (shard_has_probs && j < sr.stats.itemMeanMaxProbs.size()) {
          res.stats.itemMeanMaxProbs[dst_idx] = sr.stats.itemMeanMaxProbs[j];
          res.stats.itemMinMaxProbs[dst_idx] = sr.stats.itemMinMaxProbs[j];
        }
      }
      res.stats.prefixHit = res.stats.prefixHit && sr.stats.prefixHit;
      any_hit = any_hit || sr.stats.prefixHit;
      res.stats.forwardCalls = std::max(res.stats.forwardCalls, sr.stats.forwardCalls);
      res.stats.promptTokens += sr.stats.promptTokens;
      res.stats.generatedTokens += sr.stats.generatedTokens;
      res.stats.acceptedDraftTokens += sr.stats.acceptedDraftTokens;
      res.stats.ttftMs = std::max(res.stats.ttftMs, sr.stats.ttftMs);
      if (sr.stats.meanMaxProb > 0.0) {
        prob_w_sum += sr.stats.meanMaxProb * static_cast<double>(sr.stats.generatedTokens);
        prob_w_cnt += sr.stats.generatedTokens;
        min_p = std::min(min_p, sr.stats.minMaxProb);
      }
    }
    res.stats.prefixHit = any_hit && res.stats.prefixHit;
    res.stats.meanMaxProb = prob_w_cnt > 0 ? (prob_w_sum / static_cast<double>(prob_w_cnt)) : 0.0;
    res.stats.minMaxProb = prob_w_cnt > 0 ? min_p : 1.0;
    res.stats.totalMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    return res;
  }

  std::vector<std::size_t> identity_slots(B);
  std::iota(identity_slots.begin(), identity_slots.end(), 0);
  SpinBarrierPool* active_pool = pool_.get();
  if (have_dual_ccd && B == 1 && (b1_single_ccd_ == 1 || (b1_single_ccd_ < 0 && !moe_archive_))) {
    active_pool = ccd_pools_[0].get();
  }
  auto res = translateBatchShard(active_pool, scratches_[0], req, identity_slots.data(), B, item0_penalized_ids);

  if (profile_enabled_) {
    std::fprintf(stderr,
        "[CPU_PROF] B=%zu fwd=%zu toks=%zu total=%.2fms fwd_sum=%.2fms | "
        "emb=%.2f qkv=%.2f rope=%.2f gqa=%.2f q_attn=%.2f o=%.2f ln2=%.2f gu=%.2f swi=%.2f d=%.2f moe=%.2f post_ln=%.2f lm_pack=%.2f lm_head=%.2f\n",
        B, prof_.fwd_calls, prof_.total_tokens, res.stats.totalMs, prof_.fwd_total_ms,
        prof_.emb_ms, prof_.qkv_ms, prof_.rope_ms, prof_.gqa_ms, prof_.q_attn_ms,
        prof_.o_ms, prof_.ln2_ms, prof_.gu_ms, prof_.swiglu_ms, prof_.d_ms,
        prof_.moe_ms, prof_.post_ln_ms, prof_.lm_pack_ms, prof_.lm_head_ms);
  }
  return res;
}

LlmTranslateResult DirectCpuLlmEngine::translate(const LlmTranslateRequest& req) {
  if (!initialized_) throw std::runtime_error("LLM session is closed");
  if (req.prefixIds.empty() && req.suffixIds.empty()) {
    throw std::invalid_argument("DirectCpuLlmEngine::translate requires non-empty prefixIds or suffixIds");
  }

  LlmBatchTranslateRequest breq;
  breq.sharedPrefixIds = req.prefixIds;
  breq.shortlistIds = req.shortlistIds;
  breq.eosTokenId = req.eosTokenId;
  breq.stopTokenIds = req.stopTokenIds;
  breq.repetitionPenalty = req.repetitionPenalty;
  breq.ngramSpeculative = req.ngramSpeculative;
  breq.specDraftLen = req.specDraftLen;
  breq.specJudgeMargin = req.specJudgeMargin;
  breq.oneShotDraftPrefill = req.oneShotDraftPrefill;
  breq.specJudgeStrictMargin = req.specJudgeStrictMargin;
  breq.specJudgeUncertainMargin = req.specJudgeUncertainMargin;
  breq.specFullPassAccept = req.specFullPassAccept;
  breq.exitLayer = req.exitLayer;
  breq.collectProbs = req.collectProbs;
  LlmBatchTranslateItem item;
  item.suffixIds = req.suffixIds;
  item.draftIds = req.draftIds;
  item.maxNewTokens = req.maxNewTokens;
  breq.items.push_back(std::move(item));

  auto bres = translateBatchImpl(breq, req.penalizedIds.empty() ? nullptr : &req.penalizedIds);
  LlmTranslateResult res;
  res.tokens = std::move(bres.tokens[0]);
  res.stats.prefixHit = bres.stats.prefixHit;
  res.stats.forwardCalls = bres.stats.forwardCalls;
  res.stats.promptTokens = bres.stats.promptTokens;
  res.stats.generatedTokens = bres.stats.generatedTokens;
  res.stats.acceptedDraftTokens = bres.stats.acceptedDraftTokens;
  res.stats.speculativeSteps = bres.stats.forwardCalls > 0 ? bres.stats.forwardCalls - 1 : 0;
  res.stats.ttftMs = bres.stats.ttftMs;
  res.stats.totalMs = bres.stats.totalMs;
  res.stats.meanMaxProb = bres.stats.meanMaxProb;
  res.stats.minMaxProb = bres.stats.minMaxProb;
  res.stats.itemMeanMaxProbs = std::move(bres.stats.itemMeanMaxProbs);
  res.stats.itemMinMaxProbs = std::move(bres.stats.itemMinMaxProbs);
  return res;
}

LlmBatchTranslateResult DirectCpuLlmEngine::translateBatch(const LlmBatchTranslateRequest& req) {
  return translateBatchImpl(req, nullptr);
}

}  // namespace mtran::hy_mt3
