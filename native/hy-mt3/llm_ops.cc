#include "llm_ops.h"
#include "llm_ops_internal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__linux__)
#include <cstdio>
#include <sched.h>
#if (defined(__aarch64__) || defined(_M_ARM64))
#if defined(__has_include)
#if __has_include(<sys/auxv.h>)
#include <sys/auxv.h>
#define MTRAN_HAVE_SYS_AUXV 1
#endif
#if __has_include(<asm/hwcap.h>)
#include <asm/hwcap.h>
#endif
#else
#include <sys/auxv.h>
#include <asm/hwcap.h>
#define MTRAN_HAVE_SYS_AUXV 1
#endif
#endif
#elif defined(__APPLE__)
#include <pthread.h>
#include <sys/qos.h>
#include <sys/sysctl.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

#ifdef _MSC_VER
#pragma fp_contract(off)
#endif

namespace mtran::hy_mt3::ops {
namespace {

// --- Runtime CPUID feature detection (baseline-safe) ---

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(MTRAN_LLM_HAVE_AVX2) || defined(MTRAN_LLM_HAVE_VNNI) || defined(MTRAN_LLM_HAVE_AVX512))
struct CpuFeatures {
  bool avx2_fma = false;
  bool f16c = false;
  bool avx_vnni = false;
  bool avx512_vnni = false;
  bool avx512_vbmi = false;
};

CpuFeatures detectCpuFeatures() noexcept {
  CpuFeatures f;
#ifdef _MSC_VER
  int regs[4] = {};
  __cpuid(regs, 0);
  if (regs[0] < 7) return f;
  __cpuidex(regs, 1, 0);
  const unsigned ecx1 = static_cast<unsigned>(regs[2]);
  if ((ecx1 & 0x18001000u) != 0x18001000u) return f;  // OSXSAVE | AVX | FMA
  const bool has_f16c = (ecx1 & (1u << 29)) != 0;
  const std::uint64_t xcr0 = _xgetbv(0);
  if ((xcr0 & 0x6u) != 0x6u) return f;  // XMM + YMM state
  const bool xcr0_zmm = (xcr0 & 0xE6u) == 0xE6u;  // OPMASK | ZMM_Hi256 | Hi16_ZMM
  __cpuidex(regs, 7, 0);
  const int max_subleaf = regs[0];
  const unsigned ebx7 = static_cast<unsigned>(regs[1]);
  const unsigned ecx7 = static_cast<unsigned>(regs[2]);
  if ((ebx7 & (1u << 5)) == 0) return f;  // AVX2
  f.avx2_fma = true;
  f.f16c = has_f16c;
  if (xcr0_zmm && has_f16c) {
    // AVX512F(16) | AVX512DQ(17) | AVX512BW(30) | AVX512VL(31)
    constexpr unsigned kAvx512Base = (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31);
    if ((ebx7 & kAvx512Base) == kAvx512Base) {
      f.avx512_vbmi = (ecx7 & (1u << 1)) != 0;
      f.avx512_vnni = ((ecx7 & (1u << 11)) != 0) && f.avx512_vbmi;
    }
  }
  if (max_subleaf >= 1) {
    __cpuidex(regs, 7, 1);
    const unsigned eax71 = static_cast<unsigned>(regs[0]);
    if ((eax71 & (1u << 4)) != 0) f.avx_vnni = true;  // AVX-VNNI
  }
#else
  unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
  if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return f;
  if ((ecx & 0x18001000u) != 0x18001000u) return f;  // OSXSAVE | AVX | FMA
  const bool has_f16c = (ecx & (1u << 29)) != 0;
  std::uint32_t xcr_lo = 0, xcr_hi = 0;
  __asm__ volatile("xgetbv" : "=a"(xcr_lo), "=d"(xcr_hi) : "c"(0));
  if ((xcr_lo & 0x6u) != 0x6u) return f;
  const bool xcr0_zmm = (xcr_lo & 0xE6u) == 0xE6u;
  if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) return f;
  if ((ebx & (1u << 5)) == 0) return f;  // AVX2
  f.avx2_fma = true;
  f.f16c = has_f16c;
  if (xcr0_zmm && has_f16c) {
    constexpr unsigned kAvx512Base = (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31);
    if ((ebx & kAvx512Base) == kAvx512Base) {
      f.avx512_vbmi = (ecx & (1u << 1)) != 0;
      f.avx512_vnni = ((ecx & (1u << 11)) != 0) && f.avx512_vbmi;
    }
  }
  if (eax >= 1 && __get_cpuid_count(7, 1, &eax, &ebx, &ecx, &edx)) {
    if ((eax & (1u << 4)) != 0) f.avx_vnni = true;
  }
#endif
#if !defined(_WIN32)
  if (const char* forced = std::getenv("MTRAN_LLM_BACKEND")) {
    if (std::strcmp(forced, "scalar") == 0) {
      f = {};
    } else if (std::strcmp(forced, "avx2") == 0) {
      f.avx_vnni = false;
      f.avx512_vnni = false;
      f.avx512_vbmi = false;
    } else if (std::strcmp(forced, "avxvnni") == 0) {
      f.avx512_vnni = false;
      f.avx512_vbmi = false;
    }
  }
#endif
  return f;
}

const CpuFeatures& cpuFeatures() noexcept {
  static const CpuFeatures cached = detectCpuFeatures();
  return cached;
}
#endif

bool useAvx2() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
#ifdef MTRAN_LLM_HAVE_AVX2
  return cpuFeatures().avx2_fma && cpuFeatures().f16c;
#else
  return false;
#endif
#else
  return false;
#endif
}

bool useAvxVnni() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
#ifdef MTRAN_LLM_HAVE_VNNI
  return cpuFeatures().avx2_fma && cpuFeatures().f16c && cpuFeatures().avx_vnni;
#else
  return false;
#endif
#else
  return false;
#endif
}

bool useAvx512Vnni() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
#ifdef MTRAN_LLM_HAVE_AVX512
  return cpuFeatures().avx2_fma && cpuFeatures().f16c && cpuFeatures().avx512_vnni;
#else
  return false;
#endif
#else
  return false;
#endif
}

bool useAvx512Vbmi() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
#ifdef MTRAN_LLM_HAVE_AVX512
  return cpuFeatures().avx2_fma && cpuFeatures().f16c && cpuFeatures().avx512_vnni && cpuFeatures().avx512_vbmi;
#else
  return false;
#endif
#else
  return false;
#endif
}

#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(MTRAN_LLM_HAVE_ARM64)
struct Arm64Features {
  bool neon = true;
  bool dotprod = false;
  bool fp16 = false;
  bool i8mm = false;
};

#if defined(__linux__) && defined(MTRAN_HAVE_SYS_AUXV)
#ifndef HWCAP_FPHP
#define HWCAP_FPHP (1UL << 9)
#endif
#ifndef HWCAP_ASIMDHP
#define HWCAP_ASIMDHP (1UL << 10)
#endif
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1UL << 20)
#endif
#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM (1UL << 13)
#endif
#endif

Arm64Features detectArm64Features() noexcept {
  Arm64Features f;
  f.neon = true;
#if defined(__linux__) && defined(MTRAN_HAVE_SYS_AUXV)
  const unsigned long hwcap = ::getauxval(AT_HWCAP);
  const unsigned long hwcap2 = ::getauxval(AT_HWCAP2);
  f.fp16 = (hwcap & (HWCAP_FPHP | HWCAP_ASIMDHP)) == (HWCAP_FPHP | HWCAP_ASIMDHP);
  f.dotprod = (hwcap & HWCAP_ASIMDDP) != 0;
  f.i8mm = (hwcap2 & HWCAP2_I8MM) != 0;
#elif defined(__APPLE__)
  auto querySysctl = [](const char* name) noexcept -> bool {
    int val = 0;
    std::size_t sz = sizeof(val);
    return ::sysctlbyname(name, &val, &sz, nullptr, 0) == 0 && val != 0;
  };
  f.dotprod = querySysctl("hw.optional.arm.FEAT_DotProd");
  f.fp16 = querySysctl("hw.optional.arm.FEAT_FP16") || querySysctl("hw.optional.neon_fp16");
  f.i8mm = querySysctl("hw.optional.arm.FEAT_I8MM");
#elif defined(_WIN32)
#ifndef PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE
#define PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE 43
#endif
#ifndef PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE
#define PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE 66
#endif
#ifndef PF_ARM_V82_FP16_INSTRUCTIONS_AVAILABLE
#define PF_ARM_V82_FP16_INSTRUCTIONS_AVAILABLE 67
#endif
  f.dotprod = ::IsProcessorFeaturePresent(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE) != 0;
  f.fp16 = ::IsProcessorFeaturePresent(PF_ARM_V82_FP16_INSTRUCTIONS_AVAILABLE) != 0;
  f.i8mm = ::IsProcessorFeaturePresent(PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE) != 0;
#endif
#if !defined(_WIN32)
  if (const char* forced = std::getenv("MTRAN_LLM_BACKEND")) {
    if (std::strcmp(forced, "scalar") == 0) {
      f.neon = false;
      f.dotprod = false;
      f.fp16 = false;
      f.i8mm = false;
    } else if (std::strcmp(forced, "neon") == 0) {
      f.dotprod = false;
      f.fp16 = false;
      f.i8mm = false;
    } else if (std::strcmp(forced, "dotprod") == 0) {
      f.i8mm = false;
    }
  }
#endif
  return f;
}

const Arm64Features& arm64Features() noexcept {
  static const Arm64Features cached = detectArm64Features();
  return cached;
}
#endif

bool useArm64() noexcept {
#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(MTRAN_LLM_HAVE_ARM64)
  return arm64Features().neon;
#else
  return false;
#endif
}

bool useArm64Dotprod() noexcept {
#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(MTRAN_LLM_HAVE_ARM64) && defined(MTRAN_LLM_HAVE_ARM64_DOTPROD)
  const auto& f = arm64Features();
  return f.neon && f.dotprod && f.fp16;
#else
  return false;
#endif
}

bool useArm64I8mm() noexcept {
#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(MTRAN_LLM_HAVE_ARM64) && defined(MTRAN_LLM_HAVE_ARM64_DOTPROD) && defined(MTRAN_LLM_HAVE_ARM64_I8MM)
  const auto& f = arm64Features();
  return f.neon && f.dotprod && f.fp16 && f.i8mm;
#else
  return false;
#endif
}

// --- Portable Scalar helpers ---

inline float dotF32Scalar(const float* a, const float* b, std::size_t n) noexcept {
  float sum = 0.0f;
  for (std::size_t i = 0; i < n; ++i) sum += a[i] * b[i];
  return sum;
}

inline void ropeNormHeadScalar(
    const float* x,
    const float* cos_row,
    const float* sin_row,
    const float* weight,
    std::size_t head_dim,
    float eps,
    float* out,
    bool qk_norm_before_rope) noexcept {
  const std::size_t half = head_dim / 2;
  std::vector<float> rot_buf;
  float stack_rot[256];
  float* r = head_dim <= 256 ? stack_rot : (rot_buf.resize(head_dim), rot_buf.data());
  if (qk_norm_before_rope) {
    float sum_sq = 0.0f;
    for (std::size_t d = 0; d < head_dim; ++d) sum_sq += x[d] * x[d];
    const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(head_dim) + eps);
    for (std::size_t i = 0; i < half; ++i) {
      const float n0 = x[i] * inv_rms * weight[i];
      const float n1 = x[half + i] * inv_rms * weight[half + i];
      const float c = cos_row[i];
      const float s = sin_row[i];
      out[i] = n0 * c - n1 * s;
      out[half + i] = n1 * c + n0 * s;
    }
    return;
  }
  float sum_sq = 0.0f;
  for (std::size_t i = 0; i < half; ++i) {
    const float x0 = x[i];
    const float x1 = x[half + i];
    const float c = cos_row[i];
    const float s = sin_row[i];
    const float r0 = x0 * c - x1 * s;
    const float r1 = x1 * c + x0 * s;
    r[i] = r0;
    r[half + i] = r1;
    sum_sq += r0 * r0 + r1 * r1;
  }
  const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(head_dim) + eps);
  for (std::size_t d = 0; d < head_dim; ++d) {
    out[d] = r[d] * inv_rms * weight[d];
  }
}

void quantizeRowBlock64EvenOddScalar(
    const float* x,
    std::size_t H,
    std::int8_t* x_q_eo,
    float* x_scales,
    std::int32_t* x_sums8) noexcept {
  const std::size_t nb = H / 64;
  for (std::size_t b = 0; b < nb; ++b) {
    const float* xb = x + b * 64;
    float mx = 0.0f;
    for (std::size_t j = 0; j < 64; ++j) {
      mx = std::max(mx, std::abs(xb[j]));
    }
    const float scale = mx > 0.0f ? mx / 127.0f : 1.0f;
    const float inv_scale = mx > 0.0f ? 127.0f / mx : 0.0f;
    x_scales[b] = scale;
    std::int32_t sum_q = 0;
    for (std::size_t j = 0; j < 32; ++j) {
      const float v0 = std::clamp(std::nearbyint(xb[2 * j] * inv_scale), -127.0f, 127.0f);
      const float v1 = std::clamp(std::nearbyint(xb[2 * j + 1] * inv_scale), -127.0f, 127.0f);
      const auto q0 = static_cast<std::int8_t>(v0);
      const auto q1 = static_cast<std::int8_t>(v1);
      x_q_eo[b * 64 + j] = q0;
      x_q_eo[b * 64 + 32 + j] = q1;
      sum_q += static_cast<std::int32_t>(q0) + static_cast<std::int32_t>(q1);
    }
    x_sums8[b] = 8 * sum_q;
  }
}

void lmHeadQ4ScoreTileScalar(
    const std::int8_t* const* x_q_eo,
    const float* const* x_scales,
    const std::int32_t* const* x_sums8,
    std::size_t K_tile,
    std::size_t H,
    const std::uint8_t* lm_q4,
    const float* lm_scales,
    const std::int32_t* shortlist_ids,
    std::size_t begin,
    std::size_t end,
    float* out_logits,
    std::size_t out_stride) noexcept {
  const std::size_t nb = H / 64;
  const std::size_t row_qbytes = nb * 32;
  for (std::size_t idx = begin; idx < end; ++idx) {
    const std::size_t v = shortlist_ids ? static_cast<std::size_t>(shortlist_ids[idx]) : idx;
    const std::uint8_t* wq = lm_q4 + v * row_qbytes;
    const float* ws = lm_scales + v * nb;
    for (std::size_t k = 0; k < K_tile; ++k) {
      const std::int8_t* xq = x_q_eo[k];
      const float* xs = x_scales[k];
      const std::int32_t* xsum = x_sums8[k];
      float acc = 0.0f;
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* qp = wq + b * 32;
        const std::int8_t* xe = xq + b * 64;
        const std::int8_t* xo = xe + 32;
        std::int32_t dot = 0;
        for (std::size_t j = 0; j < 32; ++j) {
          const std::uint8_t p = qp[j];
          dot += static_cast<std::int32_t>(p & 0x0Fu) * static_cast<std::int32_t>(xe[j]) +
                 static_cast<std::int32_t>(p >> 4) * static_cast<std::int32_t>(xo[j]);
        }
        dot -= xsum[b];
        acc += static_cast<float>(dot) * (xs[b] * ws[b]);
      }
      out_logits[k * out_stride + (idx - begin)] = acc;
    }
  }
}

float lmHeadExactRowF32(
    const float* x,
    const std::uint8_t* wq,
    const float* ws,
    std::size_t H) noexcept {
  const std::size_t nb = H / 64;
  float total = 0.0f;
  for (std::size_t b = 0; b < nb; ++b) {
    const std::uint8_t* qp = wq + b * 32;
    const float* xb = x + b * 64;
    float block_sum = 0.0f;
    for (std::size_t j = 0; j < 32; ++j) {
      const std::uint8_t p = qp[j];
      const float w0 = static_cast<float>(static_cast<int>(p & 0x0Fu) - 8);
      const float w1 = static_cast<float>(static_cast<int>(p >> 4) - 8);
      block_sum += w0 * xb[2 * j] + w1 * xb[2 * j + 1];
    }
    total += block_sum * ws[b];
  }
  return total;
}

inline float applyRepPenalty(float logit, float rep_penalty) noexcept {
  if (rep_penalty == 1.0f) return logit;
  return logit > 0.0f ? logit / rep_penalty : logit * rep_penalty;
}

inline float fp16ToFp32Ops(std::uint16_t h) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1Fu;
  const std::uint32_t mant = h & 0x03FFu;
  std::uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) bits = sign;
    else {
      std::uint32_t m = mant;
      std::uint32_t e = 113;
      while ((m & 0x0400u) == 0) { m <<= 1; --e; }
      bits = sign | (e << 23) | ((m & 0x03FFu) << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

inline std::uint16_t fp32ToFp16Ops(float f) noexcept {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  const std::uint32_t sign = (bits >> 16) & 0x8000u;
  const std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xFFu) - 112;
  const std::uint32_t mant = bits & 0x007FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<std::uint16_t>(sign);
    const std::uint32_t m = (mant | 0x00800000u) >> static_cast<std::uint32_t>(1 - exp);
    return static_cast<std::uint16_t>(sign | ((m + 0x00001000u) >> 13));
  }
  if (exp >= 31) {
    return static_cast<std::uint16_t>(sign | (((bits & 0x7FFFFFFFu) > 0x7F800000u) ? 0x7E00u : 0x7C00u));
  }
  const std::uint32_t rounded = ((static_cast<std::uint32_t>(exp) << 23) | mant) + 0x00001000u;
  const std::uint32_t r_exp = (rounded >> 23) & 0xFFu;
  return (r_exp >= 31)
      ? static_cast<std::uint16_t>(sign | 0x7C00u)
      : static_cast<std::uint16_t>(sign | (r_exp << 10) | ((rounded >> 13) & 0x03FFu));
}

void moeExpertMatvecQ4Fp32OrFp16Scalar(
    const float* x,
    const std::uint8_t* qdata,
    const void* scales,
    bool fp16_scales,
    std::size_t rows,
    std::size_t cols,
    float* out) noexcept {
  const std::size_t nb = cols / 64;
  const auto* s16 = static_cast<const std::uint16_t*>(scales);
  const auto* s32 = static_cast<const float*>(scales);
  for (std::size_t r = 0; r < rows; ++r) {
    const std::uint8_t* rq = qdata + r * nb * 32;
    const std::size_t sb = r * nb;
    float sum = 0.0f;
    for (std::size_t b = 0; b < nb; ++b) {
      const std::uint8_t* qp = rq + b * 32;
      const float* xb = x + b * 64;
      float bsum = 0.0f;
      for (std::size_t j = 0; j < 32; ++j) {
        const std::uint8_t p = qp[j];
        bsum += static_cast<float>(static_cast<int>(p & 0x0Fu) - 8) * xb[2 * j] +
                static_cast<float>(static_cast<int>(p >> 4) - 8) * xb[2 * j + 1];
      }
      const float sc = fp16_scales ? fp16ToFp32Ops(s16[sb + b]) : s32[sb + b];
      sum += bsum * sc;
    }
    out[r] = sum;
  }
}

void moeExpertMatvecQ2Fp32OrFp16Scalar(
    const float* x,
    const std::uint8_t* qdata,
    const void* scales,
    bool fp16_scales,
    std::size_t rows,
    std::size_t cols,
    float* out) noexcept {
  const std::size_t nb = cols / 64;
  const auto* s16 = static_cast<const std::uint16_t*>(scales);
  const auto* s32 = static_cast<const float*>(scales);
  for (std::size_t r = 0; r < rows; ++r) {
    const std::uint8_t* rq = qdata + r * nb * 16;
    const std::size_t sb = r * nb;
    float sum = 0.0f;
    for (std::size_t b = 0; b < nb; ++b) {
      const std::uint8_t* qp = rq + b * 16;
      const float* xb = x + b * 64;
      float bsum = 0.0f;
      for (std::size_t j = 0; j < 16; ++j) {
        const std::uint8_t p = qp[j];
        bsum += static_cast<float>(static_cast<int>(p & 0x03u) - 2) * xb[4 * j + 0] +
                static_cast<float>(static_cast<int>((p >> 2) & 0x03u) - 2) * xb[4 * j + 1] +
                static_cast<float>(static_cast<int>((p >> 4) & 0x03u) - 2) * xb[4 * j + 2] +
                static_cast<float>(static_cast<int>((p >> 6) & 0x03u) - 2) * xb[4 * j + 3];
      }
      const float sc = fp16_scales ? fp16ToFp32Ops(s16[sb + b]) : s32[sb + b];
      sum += bsum * sc;
    }
    out[r] = sum;
  }
}

void moeExpertMatvecQ2G16Fp32OrFp16Scalar(
    const float* x,
    const std::uint8_t* qdata,
    const void* scales,
    bool fp16_scales,
    std::size_t rows,
    std::size_t cols,
    float* out) noexcept {
  const std::size_t nb = cols / 64;
  const auto* s16 = static_cast<const std::uint16_t*>(scales);
  const auto* s32 = static_cast<const float*>(scales);
  for (std::size_t r = 0; r < rows; ++r) {
    const std::uint8_t* rq = qdata + r * nb * 20;
    const std::size_t sb = r * nb;
    float sum = 0.0f;
    for (std::size_t b = 0; b < nb; ++b) {
      const std::uint8_t* blk = rq + b * 20;
      const std::uint8_t* qp = blk;
      const auto* sub = reinterpret_cast<const std::int8_t*>(blk + 16);
      const float* xb = x + b * 64;
      float fsum = 0.0f;
      for (std::size_t g = 0; g < 4; ++g) {
        float gdot = 0.0f;
        for (std::size_t t = 0; t < 4; ++t) {
          const std::size_t j = g * 4 + t;
          const std::uint8_t p = qp[j];
          gdot += static_cast<float>(static_cast<int>(p & 0x03u) - 2) * xb[4 * j + 0] +
                  static_cast<float>(static_cast<int>((p >> 2) & 0x03u) - 2) * xb[4 * j + 1] +
                  static_cast<float>(static_cast<int>((p >> 4) & 0x03u) - 2) * xb[4 * j + 2] +
                  static_cast<float>(static_cast<int>((p >> 6) & 0x03u) - 2) * xb[4 * j + 3];
        }
        fsum += gdot * static_cast<float>(sub[g]);
      }
      const float sc = fp16_scales ? fp16ToFp32Ops(s16[sb + b]) : s32[sb + b];
      sum += fsum * sc;
    }
    out[r] = sum;
  }
}

void moeExpertMatvecQ3Fp32OrFp16Scalar(
    const float* x,
    const std::uint8_t* qdata,
    const void* scales,
    bool fp16_scales,
    std::size_t rows,
    std::size_t cols,
    float* out) noexcept {
  const std::size_t nb = cols / 64;
  const auto* s16 = static_cast<const std::uint16_t*>(scales);
  const auto* s32 = static_cast<const float*>(scales);
  for (std::size_t r = 0; r < rows; ++r) {
    const std::uint8_t* rq = qdata + r * nb * 24;
    const std::size_t sb = r * nb;
    float sum = 0.0f;
    for (std::size_t b = 0; b < nb; ++b) {
      const std::uint8_t* qp = rq + b * 24;
      std::uint16_t hi1[4];
      std::memcpy(hi1, qp + 16, sizeof(hi1));
      const float* xb = x + b * 64;
      float bsum = 0.0f;
      for (std::size_t j = 0; j < 16; ++j) {
        const std::uint8_t p = qp[j];
        const int h0 = static_cast<int>((hi1[0] >> j) & 1u) << 2;
        const int h1 = static_cast<int>((hi1[1] >> j) & 1u) << 2;
        const int h2 = static_cast<int>((hi1[2] >> j) & 1u) << 2;
        const int h3 = static_cast<int>((hi1[3] >> j) & 1u) << 2;
        bsum += static_cast<float>((static_cast<int>(p & 0x03u) | h0) - 4) * xb[4 * j + 0] +
                static_cast<float>((static_cast<int>((p >> 2) & 0x03u) | h1) - 4) * xb[4 * j + 1] +
                static_cast<float>((static_cast<int>((p >> 4) & 0x03u) | h2) - 4) * xb[4 * j + 2] +
                static_cast<float>((static_cast<int>((p >> 6) & 0x03u) | h3) - 4) * xb[4 * j + 3];
      }
      const float sc = fp16_scales ? fp16ToFp32Ops(s16[sb + b]) : s32[sb + b];
      sum += bsum * sc;
    }
    out[r] = sum;
  }
}

void quantizeRowBlock64Mod4Scalar(
    const float* x,
    std::size_t H,
    std::int8_t* x_q_m4,
    float* x_scales,
    std::int32_t* x_sums2) noexcept {
  const std::size_t nb = H / 64;
  for (std::size_t b = 0; b < nb; ++b) {
    const float* xb = x + b * 64;
    float mx = 0.0f;
    for (std::size_t j = 0; j < 64; ++j) mx = std::max(mx, std::abs(xb[j]));
    const float scale = mx > 0.0f ? mx / 127.0f : 1.0f;
    const float inv_scale = mx > 0.0f ? 127.0f / mx : 0.0f;
    x_scales[b] = scale;
    std::int32_t sum_q = 0;
    for (std::size_t j = 0; j < 16; ++j) {
      for (std::size_t lane = 0; lane < 4; ++lane) {
        const float v = std::clamp(std::nearbyint(xb[4 * j + lane] * inv_scale), -127.0f, 127.0f);
        const auto q = static_cast<std::int8_t>(v);
        x_q_m4[b * 64 + lane * 16 + j] = q;
        sum_q += static_cast<std::int32_t>(q);
      }
    }
    x_sums2[b] = 2 * sum_q;
  }
}

void matmulQ4Block64RangeScalar(
    const std::int8_t* x_q_eo,
    const float* x_scales,
    const std::int32_t* x_sums8,
    std::size_t M,
    std::size_t K,
    const std::uint8_t* w_q4,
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
  const std::size_t row_qbytes = nb * 32;
  const auto* s16 = static_cast<const std::uint16_t*>(w_scales);
  const auto* s32 = static_cast<const float*>(w_scales);
  for (std::size_t r = row_begin; r < row_end; ++r) {
    const std::uint8_t* wq = w_q4 + r * row_qbytes;
    const std::size_t sb = r * nb;
    const float bval = bias ? bias[r] : 0.0f;
    for (std::size_t m = 0; m < M; ++m) {
      const std::int8_t* xq = x_q_eo + m * K;
      const float* xs = x_scales + m * nb;
      const std::int32_t* xsum = x_sums8 + m * nb;
      float acc = 0.0f;
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* qp = wq + b * 32;
        const std::int8_t* xe = xq + b * 64;
        const std::int8_t* xo = xe + 32;
        std::int32_t dot = 0;
        for (std::size_t j = 0; j < 32; ++j) {
          const std::uint8_t p = qp[j];
          dot += static_cast<std::int32_t>(p & 0x0Fu) * static_cast<std::int32_t>(xe[j]) +
                 static_cast<std::int32_t>(p >> 4) * static_cast<std::int32_t>(xo[j]);
        }
        dot -= xsum[b];
        const float ws = fp16_scales ? fp16ToFp32Ops(s16[sb + b]) : s32[sb + b];
        acc += static_cast<float>(dot) * (xs[b] * ws);
      }
      const float val = acc + bval;
      float& dst = out[m * out_stride + r];
      if (accum) dst += accum_weight * val;
      else dst = val;
    }
  }
}

void matmulQ2Block64RangeScalar(
    const std::int8_t* x_q_m4,
    const float* x_scales,
    const std::int32_t* x_sums2,
    std::size_t M,
    std::size_t K,
    const std::uint8_t* w_q2,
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
  const std::size_t row_qbytes = nb * 16;
  const auto* s16 = static_cast<const std::uint16_t*>(w_scales);
  const auto* s32 = static_cast<const float*>(w_scales);
  for (std::size_t r = row_begin; r < row_end; ++r) {
    const std::uint8_t* wq = w_q2 + r * row_qbytes;
    const std::size_t sb = r * nb;
    const float bval = bias ? bias[r] : 0.0f;
    for (std::size_t m = 0; m < M; ++m) {
      const std::int8_t* xq = x_q_m4 + m * K;
      const float* xs = x_scales + m * nb;
      const std::int32_t* xsum = x_sums2 + m * nb;
      float acc = 0.0f;
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* qp = wq + b * 16;
        const std::int8_t* xb = xq + b * 64;
        std::int32_t dot = 0;
        for (std::size_t j = 0; j < 16; ++j) {
          const std::uint8_t p = qp[j];
          dot += static_cast<std::int32_t>(p & 0x03u) * static_cast<std::int32_t>(xb[j]) +
                 static_cast<std::int32_t>((p >> 2) & 0x03u) * static_cast<std::int32_t>(xb[16 + j]) +
                 static_cast<std::int32_t>((p >> 4) & 0x03u) * static_cast<std::int32_t>(xb[32 + j]) +
                 static_cast<std::int32_t>((p >> 6) & 0x03u) * static_cast<std::int32_t>(xb[48 + j]);
        }
        dot -= xsum[b];
        const float ws = fp16_scales ? fp16ToFp32Ops(s16[sb + b]) : s32[sb + b];
        acc += static_cast<float>(dot) * (xs[b] * ws);
      }
      const float val = acc + bval;
      float& dst = out[m * out_stride + r];
      if (accum) dst += accum_weight * val;
      else dst = val;
    }
  }
}

void rmsNormRowScalar(const float* x, const float* w, std::size_t H, float eps, float* out) noexcept {
  float sum_sq = 0.0f;
  for (std::size_t i = 0; i < H; ++i) sum_sq += x[i] * x[i];
  const float inv = 1.0f / std::sqrt(sum_sq / static_cast<float>(H) + eps);
  for (std::size_t i = 0; i < H; ++i) out[i] = x[i] * inv * w[i];
}

void skipRmsNormRowScalar(float* residual, const float* branch_out, const float* w, std::size_t H, float eps, float* normed_out) noexcept {
  float sum_sq = 0.0f;
  for (std::size_t i = 0; i < H; ++i) {
    const float s = residual[i] + branch_out[i];
    residual[i] = s;
    sum_sq += s * s;
  }
  const float inv = 1.0f / std::sqrt(sum_sq / static_cast<float>(H) + eps);
  for (std::size_t i = 0; i < H; ++i) normed_out[i] = residual[i] * inv * w[i];
}

void gqaAttentionGroupF16Scalar(
    const float* q_token,
    const std::uint16_t* k_head_base,
    const std::uint16_t* v_head_base,
    std::size_t valid_len,
    std::size_t num_q_in_group,
    std::size_t qh_start,
    std::size_t head_dim,
    float scale,
    float* attn_token) noexcept {
  std::vector<float> o_buf(num_q_in_group * head_dim, 0.0f);
  std::vector<float> m_arr(num_q_in_group, -1e30f);
  std::vector<float> l_arr(num_q_in_group, 0.0f);
  std::vector<float> kf(head_dim), vf(head_dim);
  for (std::size_t t = 0; t < valid_len; ++t) {
    const std::uint16_t* kt = k_head_base + t * head_dim;
    const std::uint16_t* vt = v_head_base + t * head_dim;
    for (std::size_t d = 0; d < head_dim; ++d) {
      kf[d] = fp16ToFp32Ops(kt[d]);
      vf[d] = fp16ToFp32Ops(vt[d]);
    }
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      const float* qg = q_token + (qh_start + g) * head_dim;
      const float score = dotF32Scalar(qg, kf.data(), head_dim) * scale;
      const float m_new = std::max(m_arr[g], score);
      const float alpha = std::exp(m_arr[g] - m_new);
      const float beta = std::exp(score - m_new);
      l_arr[g] = l_arr[g] * alpha + beta;
      m_arr[g] = m_new;
      float* og = o_buf.data() + g * head_dim;
      for (std::size_t d = 0; d < head_dim; ++d) og[d] = og[d] * alpha + beta * vf[d];
    }
  }
  for (std::size_t g = 0; g < num_q_in_group; ++g) {
    const float inv_l = l_arr[g] > 0.0f ? (1.0f / l_arr[g]) : 0.0f;
    float* dst = attn_token + (qh_start + g) * head_dim;
    const float* og = o_buf.data() + g * head_dim;
    for (std::size_t d = 0; d < head_dim; ++d) dst[d] = og[d] * inv_l;
  }
}

inline std::size_t alignUp(std::size_t v, std::size_t a) noexcept {
  return (v + a - 1) & ~(a - 1);
}

inline std::size_t readMemLimitFallback() noexcept {
  const char* env = std::getenv("MTRAN_HY_MT3_MEM_LIMIT");
  if (!env || !*env) return 0;
  char* end = nullptr;
  const unsigned long long val = std::strtoull(env, &end, 10);
  if (end == env) return 0;
  return static_cast<std::size_t>(val);
}

}  // namespace

// --- MmapMoeArchive & MmapMoeManager ---

MmapMoeArchive::~MmapMoeArchive() {
#ifdef _WIN32
  if (data_) {
    UnmapViewOfFile(data_);
    data_ = nullptr;
  }
  if (map_handle_) {
    CloseHandle(static_cast<HANDLE>(map_handle_));
    map_handle_ = nullptr;
  }
  if (file_handle_) {
    CloseHandle(static_cast<HANDLE>(file_handle_));
    file_handle_ = nullptr;
  }
#else
  if (data_ && data_ != MAP_FAILED) {
    munmap(const_cast<std::uint8_t*>(data_), size_);
    data_ = nullptr;
  }
  if (fd_ >= 0) {
    close(fd_);
    fd_ = -1;
  }
#endif
}

std::shared_ptr<MmapMoeArchive> MmapMoeArchive::open(const std::string& path) {
  auto archive = std::make_shared<MmapMoeArchive>();
#ifdef _WIN32
  int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
  if (wlen <= 0) throw std::runtime_error("MmapMoE invalid UTF-8 path: " + path);
  std::wstring wpath(static_cast<std::size_t>(wlen), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen);
  HANDLE fh = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (fh == INVALID_HANDLE_VALUE) {
    throw std::runtime_error("MmapMoE cannot open file: " + path);
  }
  archive->file_handle_ = fh;
  LARGE_INTEGER fsize{};
  if (!GetFileSizeEx(fh, &fsize) || fsize.QuadPart < static_cast<LONGLONG>(sizeof(MoeHeader))) {
    throw std::runtime_error("MmapMoE file too small: " + path);
  }
  archive->size_ = static_cast<std::size_t>(fsize.QuadPart);
  HANDLE mh = CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!mh) throw std::runtime_error("MmapMoE CreateFileMapping failed: " + path);
  archive->map_handle_ = mh;
  void* view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
  if (!view) throw std::runtime_error("MmapMoE MapViewOfFile failed: " + path);
  archive->data_ = static_cast<const std::uint8_t*>(view);
#else
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    throw std::runtime_error("MmapMoE cannot open file: " + path);
  }
  archive->fd_ = fd;
  struct stat st{};
  if (fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(MoeHeader))) {
    throw std::runtime_error("MmapMoE file too small: " + path);
  }
  archive->size_ = static_cast<std::size_t>(st.st_size);
  void* view = mmap(nullptr, archive->size_, PROT_READ, MAP_SHARED, fd, 0);
  if (view == MAP_FAILED) {
    throw std::runtime_error("MmapMoE mmap failed: " + path);
  }
  archive->data_ = static_cast<const std::uint8_t*>(view);
#endif

  std::memcpy(&archive->header_, archive->data_, sizeof(MoeHeader));
  const auto& h = archive->header_;
  if (std::memcmp(h.magic, "MTMOE001", 8) != 0) {
    throw std::runtime_error("MmapMoE invalid magic in " + path);
  }
  if (h.version != 1) {
    throw std::runtime_error("MmapMoE unsupported version in " + path);
  }
  if (h.numLayers == 0 || h.numLayers > 504 || h.numExperts == 0 || h.hiddenSize == 0 ||
      h.moeInterSize == 0 || h.blockSize != 64 || (h.bits != 2 && h.bits != 3 && h.bits != 4) ||
      (h.hiddenSize % 64) != 0 || (h.moeInterSize % 64) != 0) {
    throw std::runtime_error("MmapMoE invalid header geometry in " + path);
  }

  const std::size_t bytes_per_block =
      h.bits == 4 ? 32 : (h.bits == 3 ? 24 : ((h.flags & 4u) ? 20 : 16));
  const std::size_t scale_bytes = (h.flags & 1u) ? sizeof(std::uint16_t) : sizeof(float);
  const bool fused_gu = (h.flags & 2u) != 0;
  const std::size_t nb_h = h.hiddenSize / 64;
  const std::size_t nb_i = h.moeInterSize / 64;
  if (fused_gu) {
    archive->gate_q_bytes_ = 2 * static_cast<std::size_t>(h.moeInterSize) * nb_h * bytes_per_block;
    archive->gate_bytes_ = archive->gate_q_bytes_ + 2 * static_cast<std::size_t>(h.moeInterSize) * nb_h * scale_bytes;
    archive->up_q_bytes_ = 0;
    archive->up_bytes_ = 0;
  } else {
    archive->gate_q_bytes_ = static_cast<std::size_t>(h.moeInterSize) * nb_h * bytes_per_block;
    archive->gate_bytes_ = archive->gate_q_bytes_ + static_cast<std::size_t>(h.moeInterSize) * nb_h * scale_bytes;
    archive->up_q_bytes_ = archive->gate_q_bytes_;
    archive->up_bytes_ = archive->gate_bytes_;
  }
  archive->down_q_bytes_ = static_cast<std::size_t>(h.hiddenSize) * nb_i * bytes_per_block;
  archive->down_bytes_ = archive->down_q_bytes_ + static_cast<std::size_t>(h.hiddenSize) * nb_i * scale_bytes;
  archive->expert_stride_ = alignUp(archive->gate_bytes_ + archive->up_bytes_ + archive->down_bytes_, 64);
  archive->layer_bytes_ = static_cast<std::size_t>(h.numExperts) * archive->expert_stride_;

  for (std::size_t l = 0; l < h.numLayers; ++l) {
    const std::uint64_t off = h.layerOffsets[l];
    if (off == 0) continue;
    if (off < sizeof(MoeHeader) || off > archive->size_ || archive->layer_bytes_ > archive->size_ - off) {
      throw std::runtime_error("MmapMoE layer offset out of bounds in " + path);
    }
  }
  return archive;
}

void MmapMoeArchive::adviseLayerDontNeed(std::size_t layer_idx) const noexcept {
#ifndef _WIN32
  if (!data_ || layer_idx >= header_.numLayers) return;
  const std::uint64_t off = header_.layerOffsets[layer_idx];
  if (off == 0 || layer_bytes_ == 0) return;
  const long page_sz = sysconf(_SC_PAGESIZE);
  if (page_sz <= 0) return;
  const std::uintptr_t base_addr = reinterpret_cast<std::uintptr_t>(data_ + off);
  const std::uintptr_t end_addr = base_addr + layer_bytes_;
  const std::uintptr_t aligned_start = (base_addr + static_cast<std::uintptr_t>(page_sz) - 1) &
                                       ~(static_cast<std::uintptr_t>(page_sz) - 1);
  const std::uintptr_t aligned_end = end_addr & ~(static_cast<std::uintptr_t>(page_sz) - 1);
  if (aligned_end > aligned_start) {
    posix_madvise(reinterpret_cast<void*>(aligned_start), aligned_end - aligned_start, POSIX_MADV_DONTNEED);
  }
#else
  (void)layer_idx;
#endif
}

void MmapMoeArchive::recordLayerAccess(std::size_t layer_idx, std::size_t mem_limit_mb) const {
  if (mem_limit_mb == 0 || layer_bytes_ == 0) return;
  const std::size_t limit_bytes = mem_limit_mb * 1024ULL * 1024ULL;
  std::lock_guard lock(lru_mutex_);
  auto it = std::find(active_layers_.begin(), active_layers_.end(), layer_idx);
  if (it != active_layers_.end()) {
    active_layers_.erase(it);
  }
  active_layers_.push_back(layer_idx);
  while (active_layers_.size() > 1 && active_layers_.size() * layer_bytes_ > limit_bytes) {
    const std::size_t evict = active_layers_.front();
    active_layers_.erase(active_layers_.begin());
    adviseLayerDontNeed(evict);
  }
}

MmapMoeManager& MmapMoeManager::instance() {
  static MmapMoeManager mgr;
  return mgr;
}

std::shared_ptr<MmapMoeArchive> MmapMoeManager::get(const std::string& path) {
  std::lock_guard lock(mutex_);
  auto it = cache_.find(path);
  if (it != cache_.end()) {
    if (auto sp = it->second.lock()) return sp;
  }
  auto sp = MmapMoeArchive::open(path);
  cache_[path] = sp;
  return sp;
}

// --- Pure Kernel Entrypoints ---

void hunyuanRopeQkNorm(
    const float* qkv,
    const std::int64_t* pos_ids,
    const float* cos_cache,
    const float* sin_cache,
    std::size_t max_pos,
    const float* q_norm_weight,
    const float* k_norm_weight,
    std::size_t B,
    std::size_t S,
    std::size_t num_q_heads,
    std::size_t num_kv_heads,
    std::size_t head_dim,
    float eps,
    float* q_out,
    float* k_out,
    float* v_out,
    const ParallelInvoker& par,
    bool qk_norm_before_rope) {
  if (head_dim == 0 || (head_dim % 2) != 0) {
    throw std::runtime_error("HunyuanRoPEQKNorm requires positive even head_dim");
  }
  const std::size_t total_tokens = B * S;
  if (total_tokens == 0) return;
  const std::size_t q_dim = num_q_heads * head_dim;
  const std::size_t kv_dim = num_kv_heads * head_dim;
  const std::size_t qkv_stride = q_dim + 2 * kv_dim;
  const std::size_t half_dim = head_dim / 2;
  const bool avx512 = useAvx512Vnni() && head_dim == 128;
  const bool avx2 = useAvx2() && head_dim == 128;

  for (std::size_t t = 0; t < total_tokens; ++t) {
    const std::int64_t p = pos_ids[t];
    if (p < 0 || static_cast<std::size_t>(p) >= max_pos) {
      throw std::runtime_error("HunyuanRoPEQKNorm pos_id out of cache bounds");
    }
  }

  auto run_token = [&](std::size_t t) {
    const std::size_t pos = static_cast<std::size_t>(pos_ids[t]);
    const float* cos_row = cos_cache + pos * half_dim;
    const float* sin_row = sin_cache + pos * half_dim;
    const float* qkv_t = qkv + t * qkv_stride;
    float* qo = q_out + t * q_dim;
    float* ko = k_out + t * kv_dim;
    float* vo = v_out + t * kv_dim;
    if (avx512) {
#ifdef MTRAN_LLM_HAVE_AVX512
      detail::ropeQkNormToken128Avx512(
          qkv_t, cos_row, sin_row, q_norm_weight, k_norm_weight,
          num_q_heads, num_kv_heads, eps, qo, ko, vo, qk_norm_before_rope);
      return;
#endif
    }
    if (avx2) {
#ifdef MTRAN_LLM_HAVE_AVX2
      detail::ropeQkNormToken128Avx2(
          qkv_t, cos_row, sin_row, q_norm_weight, k_norm_weight,
          num_q_heads, num_kv_heads, eps, qo, ko, vo, qk_norm_before_rope);
      return;
#endif
    }
    if (useArm64()) {
#ifdef MTRAN_LLM_HAVE_ARM64
      detail::ropeQkNormTokenArm64(
          qkv_t, cos_row, sin_row, q_norm_weight, k_norm_weight,
          num_q_heads, num_kv_heads, head_dim, eps, qo, ko, vo, qk_norm_before_rope);
      return;
#endif
    }
    for (std::size_t h = 0; h < num_q_heads; ++h) {
      ropeNormHeadScalar(qkv_t + h * head_dim, cos_row, sin_row, q_norm_weight, head_dim, eps, qo + h * head_dim, qk_norm_before_rope);
    }
    const float* k_in = qkv_t + q_dim;
    for (std::size_t h = 0; h < num_kv_heads; ++h) {
      ropeNormHeadScalar(k_in + h * head_dim, cos_row, sin_row, k_norm_weight, head_dim, eps, ko + h * head_dim, qk_norm_before_rope);
    }
    std::memcpy(vo, qkv_t + q_dim + kv_dim, kv_dim * sizeof(float));
  };

  if (total_tokens >= 2 && par.run) {
    par.parallelFor(total_tokens, run_token);
  } else {
    for (std::size_t t = 0; t < total_tokens; ++t) run_token(t);
  }
}

void swiglu(
    const float* gate_up,
    std::size_t rows,
    std::size_t inter,
    float* out,
    const ParallelInvoker& par) {
  if (rows == 0 || inter == 0) return;
  const bool avx512 = useAvx512Vnni();
  const bool avx2 = useAvx2();
  auto run_row = [&](std::size_t r) {
    const float* gate = gate_up + r * 2 * inter;
    const float* up = gate + inter;
    float* dst = out + r * inter;
    if (avx512) {
#ifdef MTRAN_LLM_HAVE_AVX512
      detail::swigluRowAvx512(gate, up, inter, dst);
      return;
#endif
    }
    if (avx2) {
#ifdef MTRAN_LLM_HAVE_AVX2
      detail::swigluRowAvx2(gate, up, inter, dst);
      return;
#endif
    }
    if (useArm64()) {
#ifdef MTRAN_LLM_HAVE_ARM64
      detail::swigluRowArm64(gate, up, inter, dst);
      return;
#endif
    }
    for (std::size_t i = 0; i < inter; ++i) {
      const float g = gate[i];
      dst[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }
  };
  if (rows >= 2 && rows * inter >= 4096 && par.run) {
    par.parallelFor(rows, run_row);
  } else {
    for (std::size_t r = 0; r < rows; ++r) run_row(r);
  }
}

void shortlistLmHeadQ4(
    const float* final_hidden,
    const std::uint8_t* lm_q4,
    const float* lm_scales,
    std::size_t B,
    std::size_t S,
    std::size_t H,
    std::size_t V,
    const std::int32_t* shortlist_ids,
    std::size_t N_short,
    const std::int32_t* penalized_ids,
    std::size_t N_pen,
    const std::int64_t* input_ids,
    float repetition_penalty,
    std::int64_t* next_tokens,
    const ParallelInvoker& par) {
  if (H == 0 || (H % 64) != 0 || V == 0) {
    throw std::runtime_error("ShortlistLmHeadQ4 invalid H or V");
  }
  if (B == 0 || S == 0) return;
  const std::size_t count = N_short > 0 ? N_short : V;
  if (N_short > 0) {
    for (std::size_t i = 0; i < N_short; ++i) {
      if (shortlist_ids[i] < 0 || static_cast<std::size_t>(shortlist_ids[i]) >= V) {
        throw std::runtime_error("ShortlistLmHeadQ4 shortlist_id out of bounds");
      }
    }
  }
  const std::size_t nb = H / 64;
  const std::size_t row_qbytes = nb * 32;
  const bool avx512 = useAvx512Vnni();
  const bool avx2 = useAvx2();
  const bool vnni = useAvxVnni();

  // Quantize all B*S hidden rows once into even/odd block64 layout.
  const std::size_t total_rows = B * S;
  std::vector<std::int8_t> x_q(total_rows * H);
  std::vector<float> x_scales(total_rows * nb);
  std::vector<std::int32_t> x_sums8(total_rows * nb);

  par.parallelFor(total_rows, [&](std::size_t row) {
    const float* src = final_hidden + row * H;
    std::int8_t* dq = x_q.data() + row * H;
    float* ds = x_scales.data() + row * nb;
    std::int32_t* dsum = x_sums8.data() + row * nb;
    if (avx512) {
#ifdef MTRAN_LLM_HAVE_AVX512
      detail::quantizeRowBlock64EvenOddAvx512(src, H, dq, ds, dsum);
      return;
#endif
    }
    if (avx2) {
#ifdef MTRAN_LLM_HAVE_AVX2
      detail::quantizeRowBlock64EvenOddAvx2(src, H, dq, ds, dsum);
      return;
#endif
    }
    if (useArm64()) {
#ifdef MTRAN_LLM_HAVE_ARM64
      detail::quantizeRowBlock64EvenOddArm64(src, H, dq, ds, dsum);
      return;
#endif
    }
    quantizeRowBlock64EvenOddScalar(src, H, dq, ds, dsum);
  });

  const bool do_rep = (repetition_penalty != 1.0f);
  const std::size_t bitset_words = (V + 63) / 64;
  std::vector<std::uint64_t> base_pen_bits;
  if (do_rep) {
    base_pen_bits.assign(bitset_words, 0);
    for (std::size_t i = 0; i < N_pen; ++i) {
      const std::int32_t tok = penalized_ids[i];
      if (tok >= 0 && static_cast<std::size_t>(tok) < V) {
        base_pen_bits[static_cast<std::size_t>(tok) >> 6] |= (std::uint64_t{1} << (tok & 63));
      }
    }
  }

  struct TopCand {
    float score = -std::numeric_limits<float>::infinity();
    std::size_t idx = std::numeric_limits<std::size_t>::max();
  };
  constexpr std::size_t kTopRefine = 64;
  constexpr std::size_t kVocabChunk = 256;
  const std::size_t num_chunks = (count + kVocabChunk - 1) / kVocabChunk;

  std::vector<std::uint64_t> pen_bits;
  for (std::size_t b = 0; b < B; ++b) {
    if (do_rep) {
      pen_bits = base_pen_bits;
    }
    // Process sequence steps in tiles of up to 4 to share weight memory bandwidth.
    for (std::size_t s0 = 0; s0 < S; s0 += 4) {
      const std::size_t K_tile = std::min<std::size_t>(4, S - s0);
      const std::int8_t* ptr_q[4] = {};
      const float* ptr_s[4] = {};
      const std::int32_t* ptr_sum[4] = {};
      std::int64_t tile_inputs[4] = {};
      for (std::size_t k = 0; k < K_tile; ++k) {
        const std::size_t row = b * S + s0 + k;
        ptr_q[k] = x_q.data() + row * H;
        ptr_s[k] = x_scales.data() + row * nb;
        ptr_sum[k] = x_sums8.data() + row * nb;
        tile_inputs[k] = input_ids[row];
      }

      std::vector<TopCand> chunk_top(num_chunks * K_tile * kTopRefine);

      par.parallelFor(num_chunks, [&](std::size_t c) {
        const std::size_t begin = c * kVocabChunk;
        const std::size_t end = std::min(count, begin + kVocabChunk);
        const std::size_t len = end - begin;
        alignas(32) float logits[4 * kVocabChunk];

        if (avx512) {
#ifdef MTRAN_LLM_HAVE_AVX512
          detail::lmHeadQ4ScoreTileAvx512(
              ptr_q, ptr_s, ptr_sum, K_tile, H,
              lm_q4, lm_scales, shortlist_ids, begin, end, logits, kVocabChunk);
#endif
        } else if (vnni) {
#ifdef MTRAN_LLM_HAVE_VNNI
          detail::lmHeadQ4ScoreTileVnni(
              ptr_q, ptr_s, ptr_sum, K_tile, H,
              lm_q4, lm_scales, shortlist_ids, begin, end, logits, kVocabChunk);
#endif
        } else if (avx2) {
#ifdef MTRAN_LLM_HAVE_AVX2
          detail::lmHeadQ4ScoreTileAvx2(
              ptr_q, ptr_s, ptr_sum, K_tile, H,
              lm_q4, lm_scales, shortlist_ids, begin, end, logits, kVocabChunk);
#endif
        } else if (useArm64Dotprod()) {
#ifdef MTRAN_LLM_HAVE_ARM64_DOTPROD
          detail::lmHeadQ4ScoreTileArm64Dotprod(
              ptr_q, ptr_s, ptr_sum, K_tile, H,
              lm_q4, lm_scales, shortlist_ids, begin, end, logits, kVocabChunk);
#endif
        } else if (useArm64()) {
#ifdef MTRAN_LLM_HAVE_ARM64
          detail::lmHeadQ4ScoreTileArm64(
              ptr_q, ptr_s, ptr_sum, K_tile, H,
              lm_q4, lm_scales, shortlist_ids, begin, end, logits, kVocabChunk);
#endif
        } else {
          lmHeadQ4ScoreTileScalar(
              ptr_q, ptr_s, ptr_sum, K_tile, H,
              lm_q4, lm_scales, shortlist_ids, begin, end, logits, kVocabChunk);
        }

        for (std::size_t k = 0; k < K_tile; ++k) {
          TopCand* local = chunk_top.data() + (c * K_tile + k) * kTopRefine;
          std::size_t local_n = 0;
          float min_top = -std::numeric_limits<float>::infinity();
          std::size_t min_pos = 0;
          const float* kl = logits + k * kVocabChunk;

          for (std::size_t off = 0; off < len; ++off) {
            const std::size_t idx = begin + off;
            const std::size_t v = shortlist_ids ? static_cast<std::size_t>(shortlist_ids[idx]) : idx;
            float score = kl[off];
            if (do_rep) {
              bool penalized = ((pen_bits[v >> 6] >> (v & 63)) & 1ULL) != 0;
              if (!penalized) {
                for (std::size_t j = 0; j <= k; ++j) {
                  if (tile_inputs[j] == static_cast<std::int64_t>(v)) {
                    penalized = true;
                    break;
                  }
                }
              }
              if (penalized) score = applyRepPenalty(score, repetition_penalty);
            }
            if (local_n < kTopRefine) {
              local[local_n++] = {score, idx};
              if (local_n == kTopRefine) {
                min_pos = 0;
                min_top = local[0].score;
                for (std::size_t t = 1; t < kTopRefine; ++t) {
                  if (local[t].score < min_top) {
                    min_top = local[t].score;
                    min_pos = t;
                  }
                }
              }
            } else if (score > min_top) {
              local[min_pos] = {score, idx};
              min_pos = 0;
              min_top = local[0].score;
              for (std::size_t t = 1; t < kTopRefine; ++t) {
                if (local[t].score < min_top) {
                  min_top = local[t].score;
                  min_pos = t;
                }
              }
            }
          }
        }
      });

      // Merge top-k candidates per k and re-score exact FP32 to eliminate any int8 quantization tie flips.
      for (std::size_t k = 0; k < K_tile; ++k) {
        if (do_rep) {
          const std::int64_t tok = tile_inputs[k];
          if (tok >= 0 && static_cast<std::size_t>(tok) < V) {
            pen_bits[static_cast<std::size_t>(tok) >> 6] |= (std::uint64_t{1} << (tok & 63));
          }
        }
        std::vector<TopCand> merged;
        merged.reserve(num_chunks * kTopRefine);
        for (std::size_t c = 0; c < num_chunks; ++c) {
          const TopCand* local = chunk_top.data() + (c * K_tile + k) * kTopRefine;
          for (std::size_t t = 0; t < kTopRefine; ++t) {
            if (local[t].idx != std::numeric_limits<std::size_t>::max()) {
              merged.push_back(local[t]);
            }
          }
        }
        const std::size_t keep = std::min(kTopRefine, merged.size());
        std::partial_sort(merged.begin(), merged.begin() + static_cast<std::ptrdiff_t>(keep), merged.end(),
                          [](const TopCand& a, const TopCand& b) {
                            if (a.score != b.score) return a.score > b.score;
                            return a.idx < b.idx;
                          });

        const float* x_fp32 = final_hidden + (b * S + s0 + k) * H;
        float best_score = -std::numeric_limits<float>::infinity();
        std::size_t best_idx = 0;
        std::int64_t best_vocab = 0;
        for (std::size_t t = 0; t < keep; ++t) {
          const std::size_t idx = merged[t].idx;
          const std::size_t v = shortlist_ids ? static_cast<std::size_t>(shortlist_ids[idx]) : idx;
          float s_exact = lmHeadExactRowF32(x_fp32, lm_q4 + v * row_qbytes, lm_scales + v * nb, H);
          if (do_rep && ((pen_bits[v >> 6] >> (v & 63)) & 1ULL) != 0) {
            s_exact = applyRepPenalty(s_exact, repetition_penalty);
          }
          if (t == 0 || s_exact > best_score || (s_exact == best_score && idx < best_idx)) {
            best_score = s_exact;
            best_idx = idx;
            best_vocab = static_cast<std::int64_t>(v);
          }
        }
        next_tokens[b * S + s0 + k] = best_vocab;
      }
    }
  }
}

void quantizeRowBlock64EvenOdd(
    const float* x,
    std::size_t H,
    std::int8_t* x_q_eo,
    float* x_scales,
    std::int32_t* x_sums8) noexcept {
  if (useAvx512Vnni()) {
#ifdef MTRAN_LLM_HAVE_AVX512
    detail::quantizeRowBlock64EvenOddAvx512(x, H, x_q_eo, x_scales, x_sums8);
    return;
#endif
  }
  if (useAvx2()) {
#ifdef MTRAN_LLM_HAVE_AVX2
    detail::quantizeRowBlock64EvenOddAvx2(x, H, x_q_eo, x_scales, x_sums8);
    return;
#endif
  }
  if (useArm64()) {
#ifdef MTRAN_LLM_HAVE_ARM64
    detail::quantizeRowBlock64EvenOddArm64(x, H, x_q_eo, x_scales, x_sums8);
    return;
#endif
  }
  quantizeRowBlock64EvenOddScalar(x, H, x_q_eo, x_scales, x_sums8);
}

void quantizeRowBlock64Mod4(
    const float* x,
    std::size_t H,
    std::int8_t* x_q_m4,
    float* x_scales,
    std::int32_t* x_sums2) noexcept {
  if (useAvx512Vnni()) {
#ifdef MTRAN_LLM_HAVE_AVX512
    detail::quantizeRowBlock64Mod4Avx512(x, H, x_q_m4, x_scales, x_sums2);
    return;
#endif
  }
  if (useAvx2()) {
#ifdef MTRAN_LLM_HAVE_AVX2
    detail::quantizeRowBlock64Mod4Avx2(x, H, x_q_m4, x_scales, x_sums2);
    return;
#endif
  }
  if (useArm64()) {
#ifdef MTRAN_LLM_HAVE_ARM64
    detail::quantizeRowBlock64Mod4Arm64(x, H, x_q_m4, x_scales, x_sums2);
    return;
#endif
  }
  quantizeRowBlock64Mod4Scalar(x, H, x_q_m4, x_scales, x_sums2);
}

void matmulQ4Block64Range(
    const std::int8_t* x_q_eo,
    const float* x_scales,
    const std::int32_t* x_sums8,
    std::size_t M,
    std::size_t K,
    const std::uint8_t* w_q4,
    const void* w_scales,
    bool fp16_scales,
    const float* bias,
    std::size_t row_begin,
    std::size_t row_end,
    float* out,
    std::size_t out_stride,
    float accum_weight,
    bool accum) noexcept {
  if (M == 0 || row_begin >= row_end) return;
  if (useAvx512Vnni()) {
#ifdef MTRAN_LLM_HAVE_AVX512
    detail::matmulQ4Block64RangeAvx512(
        x_q_eo, x_scales, x_sums8, M, K, w_q4, w_scales, fp16_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  if (useAvxVnni()) {
#ifdef MTRAN_LLM_HAVE_VNNI
    detail::matmulQ4Block64RangeVnni(
        x_q_eo, x_scales, x_sums8, M, K, w_q4, w_scales, fp16_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  if (useAvx2()) {
#ifdef MTRAN_LLM_HAVE_AVX2
    detail::matmulQ4Block64RangeAvx2(
        x_q_eo, x_scales, x_sums8, M, K, w_q4, w_scales, fp16_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  if (M >= 2 && useArm64I8mm()) {
#ifdef MTRAN_LLM_HAVE_ARM64_I8MM
    detail::matmulQ4Block64RangeArm64I8mm(
        x_q_eo, x_scales, x_sums8, M, K, w_q4, w_scales, fp16_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  if (useArm64Dotprod()) {
#ifdef MTRAN_LLM_HAVE_ARM64_DOTPROD
    detail::matmulQ4Block64RangeArm64Dotprod(
        x_q_eo, x_scales, x_sums8, M, K, w_q4, w_scales, fp16_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  if (useArm64()) {
#ifdef MTRAN_LLM_HAVE_ARM64
    detail::matmulQ4Block64RangeArm64(
        x_q_eo, x_scales, x_sums8, M, K, w_q4, w_scales, fp16_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  matmulQ4Block64RangeScalar(
      x_q_eo, x_scales, x_sums8, M, K, w_q4, w_scales, fp16_scales, bias,
      row_begin, row_end, out, out_stride, accum_weight, accum);
}

void matmulQ2Block64Range(
    const std::int8_t* x_q_m4,
    const float* x_scales,
    const std::int32_t* x_sums2,
    std::size_t M,
    std::size_t K,
    const std::uint8_t* w_q2,
    const void* w_scales,
    bool fp16_scales,
    const float* bias,
    std::size_t row_begin,
    std::size_t row_end,
    float* out,
    std::size_t out_stride,
    float accum_weight,
    bool accum) noexcept {
  if (M == 0 || row_begin >= row_end) return;
  if (useAvx512Vnni()) {
#ifdef MTRAN_LLM_HAVE_AVX512
    detail::matmulQ2Block64RangeAvx512(
        x_q_m4, x_scales, x_sums2, M, K, w_q2, w_scales, fp16_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  if (useAvxVnni()) {
#ifdef MTRAN_LLM_HAVE_VNNI
    detail::matmulQ2Block64RangeVnni(
        x_q_m4, x_scales, x_sums2, M, K, w_q2, w_scales, fp16_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  if (useAvx2()) {
#ifdef MTRAN_LLM_HAVE_AVX2
    detail::matmulQ2Block64RangeAvx2(
        x_q_m4, x_scales, x_sums2, M, K, w_q2, w_scales, fp16_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  if (M >= 2 && useArm64I8mm()) {
#ifdef MTRAN_LLM_HAVE_ARM64_I8MM
    detail::matmulQ2Block64RangeArm64I8mm(
        x_q_m4, x_scales, x_sums2, M, K, w_q2, w_scales, fp16_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  if (useArm64Dotprod()) {
#ifdef MTRAN_LLM_HAVE_ARM64_DOTPROD
    detail::matmulQ2Block64RangeArm64Dotprod(
        x_q_m4, x_scales, x_sums2, M, K, w_q2, w_scales, fp16_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  if (useArm64()) {
#ifdef MTRAN_LLM_HAVE_ARM64
    detail::matmulQ2Block64RangeArm64(
        x_q_m4, x_scales, x_sums2, M, K, w_q2, w_scales, fp16_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  matmulQ2Block64RangeScalar(
      x_q_m4, x_scales, x_sums2, M, K, w_q2, w_scales, fp16_scales, bias,
      row_begin, row_end, out, out_stride, accum_weight, accum);
}

namespace {

inline void computeRowSums16Mod4Scalar(
    const std::int8_t* x_q_m4,
    std::size_t M,
    std::size_t K,
    std::int32_t* out_sums16) noexcept {
  const std::size_t nb = K / 64;
  for (std::size_t m = 0; m < M; ++m) {
    const std::int8_t* xq = x_q_m4 + m * K;
    std::int32_t* dst = out_sums16 + m * nb * 4;
    for (std::size_t b = 0; b < nb; ++b) {
      const std::int8_t* xb = xq + b * 64;
      for (std::size_t g = 0; g < 4; ++g) {
        const std::size_t j0 = g * 4;
        std::int32_t s = 0;
        for (std::size_t lane = 0; lane < 4; ++lane) {
          const std::int8_t* xl = xb + lane * 16 + j0;
          s += static_cast<std::int32_t>(xl[0]) + static_cast<std::int32_t>(xl[1]) +
               static_cast<std::int32_t>(xl[2]) + static_cast<std::int32_t>(xl[3]);
        }
        dst[b * 4 + g] = 2 * s;
      }
    }
  }
}

inline const std::int32_t* resolveXSums16(
    const std::int8_t* x_q_m4,
    std::size_t M,
    std::size_t K,
    const std::int32_t* x_sums16) {
  if (x_sums16) return x_sums16;
  thread_local std::vector<std::int32_t> tl_sums16;
  const std::size_t nb = K / 64;
  tl_sums16.resize(M * nb * 4);
  computeRowSums16Mod4(x_q_m4, M, K, tl_sums16.data());
  return tl_sums16.data();
}

void matmulQ2G16RangeScalar(
    const std::int8_t* x_q_m4,
    const float* x_scales,
    const std::int32_t* x_sums16,
    std::size_t M,
    std::size_t K,
    const std::uint8_t* w_q2_g16,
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
  const std::size_t row_qbytes = nb * 20;
  const auto* s16 = static_cast<const std::uint16_t*>(w_scales);
  const auto* s32 = static_cast<const float*>(w_scales);
  for (std::size_t r = row_begin; r < row_end; ++r) {
    const std::uint8_t* wq = w_q2_g16 + r * row_qbytes;
    const std::size_t sb = r * nb;
    const float bval = bias ? bias[r] : 0.0f;
    for (std::size_t m = 0; m < M; ++m) {
      const std::int8_t* xq = x_q_m4 + m * K;
      const float* xs = x_scales + m * nb;
      const std::int32_t* xsum16 = x_sums16 + m * nb * 4;
      float acc = 0.0f;
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* qp = wq + b * 20;
        const auto* sub = reinterpret_cast<const std::int8_t*>(qp + 16);
        const std::int8_t* xb = xq + b * 64;
        std::int32_t bsum = 0;
        for (std::size_t g = 0; g < 4; ++g) {
          std::int32_t dot = 0;
          for (std::size_t t = 0; t < 4; ++t) {
            const std::size_t j = g * 4 + t;
            const std::uint8_t p = qp[j];
            dot += static_cast<std::int32_t>(p & 0x03u) * static_cast<std::int32_t>(xb[j]) +
                   static_cast<std::int32_t>((p >> 2) & 0x03u) * static_cast<std::int32_t>(xb[16 + j]) +
                   static_cast<std::int32_t>((p >> 4) & 0x03u) * static_cast<std::int32_t>(xb[32 + j]) +
                   static_cast<std::int32_t>((p >> 6) & 0x03u) * static_cast<std::int32_t>(xb[48 + j]);
          }
          bsum += (dot - xsum16[b * 4 + g]) * static_cast<std::int32_t>(sub[g]);
        }
        const float ws = fp16_scales ? fp16ToFp32Ops(s16[sb + b]) : s32[sb + b];
        acc += static_cast<float>(bsum) * (xs[b] * ws);
      }
      const float val = acc + bval;
      float& dst = out[m * out_stride + r];
      if (accum) dst += accum_weight * val;
      else dst = val;
    }
  }
}

}  // namespace

void computeRowSums16Mod4(
    const std::int8_t* x_q_m4,
    std::size_t M,
    std::size_t K,
    std::int32_t* out_sums16) noexcept {
  if (M == 0 || K == 0 || !out_sums16) return;
  if (useAvx2()) {
#ifdef MTRAN_LLM_HAVE_AVX2
    detail::computeRowSums16Mod4Avx2(x_q_m4, M, K, out_sums16);
    return;
#endif
  }
  if (useArm64()) {
#ifdef MTRAN_LLM_HAVE_ARM64
    detail::computeRowSums16Mod4Arm64(x_q_m4, M, K, out_sums16);
    return;
#endif
  }
  computeRowSums16Mod4Scalar(x_q_m4, M, K, out_sums16);
}

void matmulQ2G16Range(
    const std::int8_t* x_q_m4,
    const float* x_scales,
    const std::int32_t* x_sums16,
    std::size_t M,
    std::size_t K,
    const std::uint8_t* w_q2_g16,
    const void* w_scales,
    bool fp16_scales,
    const float* bias,
    std::size_t row_begin,
    std::size_t row_end,
    float* out,
    std::size_t out_stride,
    float accum_weight,
    bool accum) noexcept {
  if (M == 0 || row_begin >= row_end) return;
  const std::int32_t* sums16 = resolveXSums16(x_q_m4, M, K, x_sums16);
  if (useAvx512Vnni()) {
#ifdef MTRAN_LLM_HAVE_AVX512
    detail::matmulQ2G16RangeAvx512(
        x_q_m4, x_scales, sums16, M, K, w_q2_g16, w_scales, fp16_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  if (useAvxVnni()) {
#ifdef MTRAN_LLM_HAVE_VNNI
    detail::matmulQ2G16RangeVnni(
        x_q_m4, x_scales, sums16, M, K, w_q2_g16, w_scales, fp16_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  if (useArm64Dotprod()) {
#ifdef MTRAN_LLM_HAVE_ARM64_DOTPROD
    detail::matmulQ2G16RangeArm64Dotprod(
        x_q_m4, x_scales, sums16, M, K, w_q2_g16, w_scales, fp16_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  if (useArm64()) {
#ifdef MTRAN_LLM_HAVE_ARM64
    detail::matmulQ2G16RangeArm64(
        x_q_m4, x_scales, sums16, M, K, w_q2_g16, w_scales, fp16_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  matmulQ2G16RangeScalar(
      x_q_m4, x_scales, sums16, M, K, w_q2_g16, w_scales, fp16_scales, bias,
      row_begin, row_end, out, out_stride, accum_weight, accum);
}

void packQ2G16ToN8K16(
    const std::uint8_t* w_q2_g16,
    const void* w_scales,
    bool fp16_scales,
    std::size_t N,
    std::size_t K,
    std::vector<std::uint8_t>& out_q2_g16,
    std::vector<std::uint16_t>& out_scales_f16) {
  const std::size_t nb = K / 64;
  const std::size_t panels = (N + 7) / 8;
  // 160B per [8 rows, 64 K]: 128B lo2 (g=0..3 x 32B) + 32B int8_t sub[4][8].
  out_q2_g16.assign(panels * nb * 160, 0);
  out_scales_f16.assign(panels * nb * 8, 0);
  for (std::size_t pb = 0; pb < panels * nb; ++pb) {
    std::memset(out_q2_g16.data() + pb * 160, 0xAA, 128);
  }
  const std::size_t row_qbytes = nb * 20;
  const auto* s16 = static_cast<const std::uint16_t*>(w_scales);
  const auto* s32 = static_cast<const float*>(w_scales);
  for (std::size_t pn = 0; pn < panels; ++pn) {
    for (std::size_t r_off = 0; r_off < 8; ++r_off) {
      const std::size_t r = pn * 8 + r_off;
      if (r >= N) break;
      const std::uint8_t* src_q = w_q2_g16 + r * row_qbytes;
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* sb_q = src_q + b * 20;
        std::uint8_t* dst_blk = out_q2_g16.data() + (pn * nb + b) * 160;
        for (std::size_t g = 0; g < 4; ++g) {
          std::memcpy(dst_blk + g * 32 + r_off * 4, sb_q + g * 4, 4);
          dst_blk[128 + g * 8 + r_off] = sb_q[16 + g];
        }
        const std::uint16_t sc16 = fp16_scales ? s16[r * nb + b] : fp32ToFp16Ops(s32[r * nb + b]);
        out_scales_f16[(pn * nb + b) * 8 + r_off] = sc16;
      }
    }
  }
}

void matmulQ2G16N8K16Range(
    const std::int8_t* x_q_m4,
    const float* x_scales,
    const std::int32_t* x_sums16,
    std::size_t M,
    std::size_t K,
    const std::uint8_t* w_n8k16,
    const std::uint16_t* w_scales_t,
    const float* bias,
    std::size_t row_begin,
    std::size_t row_end,
    float* out,
    std::size_t out_stride,
    float accum_weight,
    bool accum) noexcept {
  if (M == 0 || row_begin >= row_end) return;
  const std::int32_t* sums16 =
      (x_sums16 || M < 16 || !(useAvx512Vnni() || useAvxVnni()) || (row_begin % 8) != 0)
          ? resolveXSums16(x_q_m4, M, K, x_sums16)
          : nullptr;
  if (useAvx512Vnni() && (row_begin % 8) == 0) {
#ifdef MTRAN_LLM_HAVE_AVX512
    detail::matmulQ2G16N8K16RangeAvx512(
        x_q_m4, x_scales, sums16, M, K, w_n8k16, w_scales_t, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  if (useAvxVnni() && (row_begin % 8) == 0) {
#ifdef MTRAN_LLM_HAVE_VNNI
    detail::matmulQ2G16N8K16RangeVnni(
        x_q_m4, x_scales, sums16, M, K, w_n8k16, w_scales_t, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  const std::size_t nb = K / 64;
  auto evalScalarRows = [&](std::size_t r_start, std::size_t r_limit) {
    for (std::size_t r = r_start; r < r_limit; ++r) {
      const std::size_t pn = r / 8;
      const std::size_t r_off = r % 8;
      const float bval = bias ? bias[r] : 0.0f;
      for (std::size_t m = 0; m < M; ++m) {
        const std::int8_t* xq = x_q_m4 + m * K;
        const float* xs = x_scales + m * nb;
        const std::int32_t* xsum16 = sums16 + m * nb * 4;
        float acc = 0.0f;
        for (std::size_t b = 0; b < nb; ++b) {
          const std::uint8_t* blk = w_n8k16 + (pn * nb + b) * 160;
          const std::int8_t* xb = xq + b * 64;
          std::int32_t bsum = 0;
          for (std::size_t g = 0; g < 4; ++g) {
            const std::uint8_t* gp = blk + g * 32 + r_off * 4;
            const auto sub_g = static_cast<std::int32_t>(static_cast<std::int8_t>(blk[128 + g * 8 + r_off]));
            std::int32_t dot = 0;
            for (std::size_t t = 0; t < 4; ++t) {
              const std::uint8_t p = gp[t];
              const std::size_t j = g * 4 + t;
              dot += static_cast<std::int32_t>(p & 0x03u) * static_cast<std::int32_t>(xb[j]) +
                     static_cast<std::int32_t>((p >> 2) & 0x03u) * static_cast<std::int32_t>(xb[16 + j]) +
                     static_cast<std::int32_t>((p >> 4) & 0x03u) * static_cast<std::int32_t>(xb[32 + j]) +
                     static_cast<std::int32_t>((p >> 6) & 0x03u) * static_cast<std::int32_t>(xb[48 + j]);
            }
            bsum += (dot - xsum16[b * 4 + g]) * sub_g;
          }
          const float ws = fp16ToFp32Ops(w_scales_t[(pn * nb + b) * 8 + r_off]);
          acc += static_cast<float>(bsum) * (xs[b] * ws);
        }
        const float val = acc + bval;
        float& dst = out[m * out_stride + r];
        if (accum) dst += accum_weight * val;
        else dst = val;
      }
    }
  };
  if (useArm64()) {
    const std::size_t aligned = std::min(row_end, (row_begin + 7) & ~std::size_t(7));
    if (row_begin < aligned) evalScalarRows(row_begin, aligned);
    if (aligned >= row_end) return;
    if (M >= 2 && useArm64I8mm()) {
#ifdef MTRAN_LLM_HAVE_ARM64_I8MM
      detail::matmulQ2G16N8K16RangeArm64I8mm(
          x_q_m4, x_scales, sums16, M, K, w_n8k16, w_scales_t, bias,
          aligned, row_end, out, out_stride, accum_weight, accum);
      return;
#endif
    }
    if (useArm64Dotprod()) {
#ifdef MTRAN_LLM_HAVE_ARM64_DOTPROD
      detail::matmulQ2G16N8K16RangeArm64Dotprod(
          x_q_m4, x_scales, sums16, M, K, w_n8k16, w_scales_t, bias,
          aligned, row_end, out, out_stride, accum_weight, accum);
      return;
#endif
    }
#ifdef MTRAN_LLM_HAVE_ARM64
    detail::matmulQ2G16N8K16RangeArm64(
        x_q_m4, x_scales, sums16, M, K, w_n8k16, w_scales_t, bias,
        aligned, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  evalScalarRows(row_begin, row_end);
}

void packQ2G16ToN16K16(
    const std::uint8_t* w_q2_g16,
    const void* w_scales,
    bool fp16_scales,
    std::size_t N,
    std::size_t K,
    std::vector<std::uint8_t>& out_q2_g16,
    std::vector<std::uint16_t>& out_scales_f16) {
  const std::size_t nb = K / 64;
  const std::size_t panels = (N + 15) / 16;
  // 320B per [16 rows, 64 K]: 256B lo2 (g=0..3 x 64B) + 64B int8_t sub[4][16].
  out_q2_g16.assign(panels * nb * 320, 0);
  out_scales_f16.assign(panels * nb * 16, 0);
  for (std::size_t pb = 0; pb < panels * nb; ++pb) {
    std::memset(out_q2_g16.data() + pb * 320, 0xAA, 256);
  }
  const std::size_t row_qbytes = nb * 20;
  const auto* s16 = static_cast<const std::uint16_t*>(w_scales);
  const auto* s32 = static_cast<const float*>(w_scales);
  for (std::size_t pn = 0; pn < panels; ++pn) {
    for (std::size_t r_off = 0; r_off < 16; ++r_off) {
      const std::size_t r = pn * 16 + r_off;
      if (r >= N) break;
      const std::uint8_t* src_q = w_q2_g16 + r * row_qbytes;
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* sb_q = src_q + b * 20;
        std::uint8_t* dst_blk = out_q2_g16.data() + (pn * nb + b) * 320;
        for (std::size_t g = 0; g < 4; ++g) {
          std::memcpy(dst_blk + g * 64 + r_off * 4, sb_q + g * 4, 4);
          dst_blk[256 + g * 16 + r_off] = sb_q[16 + g];
        }
        const std::uint16_t sc16 = fp16_scales ? s16[r * nb + b] : fp32ToFp16Ops(s32[r * nb + b]);
        out_scales_f16[(pn * nb + b) * 16 + r_off] = sc16;
      }
    }
  }
}

void matmulQ2G16N16K16Range(
    const std::int8_t* x_q_m4,
    const float* x_scales,
    const std::int32_t* x_sums16,
    std::size_t M,
    std::size_t K,
    const std::uint8_t* w_n16k16,
    const std::uint16_t* w_scales_t,
    const float* bias,
    std::size_t row_begin,
    std::size_t row_end,
    float* out,
    std::size_t out_stride,
    float accum_weight,
    bool accum) noexcept {
  if (M == 0 || row_begin >= row_end) return;
  const std::int32_t* sums16 =
      (x_sums16 || M < 16 || !useAvx512Vnni() || (row_begin % 16) != 0)
          ? resolveXSums16(x_q_m4, M, K, x_sums16)
          : nullptr;
  if (useAvx512Vnni() && (row_begin % 16) == 0) {
#ifdef MTRAN_LLM_HAVE_AVX512
    detail::matmulQ2G16N16K16RangeAvx512(
        x_q_m4, x_scales, sums16, M, K, w_n16k16, w_scales_t, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  const std::size_t nb = K / 64;
  for (std::size_t r = row_begin; r < row_end; ++r) {
    const std::size_t pn = r / 16;
    const std::size_t r_off = r % 16;
    const float bval = bias ? bias[r] : 0.0f;
    for (std::size_t m = 0; m < M; ++m) {
      const std::int8_t* xq = x_q_m4 + m * K;
      const float* xs = x_scales + m * nb;
      const std::int32_t* xsum16 = sums16 + m * nb * 4;
      float acc = 0.0f;
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = w_n16k16 + (pn * nb + b) * 320;
        const std::int8_t* xb = xq + b * 64;
        std::int32_t bsum = 0;
        for (std::size_t g = 0; g < 4; ++g) {
          const std::uint8_t* gp = blk + g * 64 + r_off * 4;
          const auto sub_g = static_cast<std::int32_t>(static_cast<std::int8_t>(blk[256 + g * 16 + r_off]));
          std::int32_t dot = 0;
          for (std::size_t t = 0; t < 4; ++t) {
            const std::uint8_t p = gp[t];
            const std::size_t j = g * 4 + t;
            dot += static_cast<std::int32_t>(p & 0x03u) * static_cast<std::int32_t>(xb[j]) +
                   static_cast<std::int32_t>((p >> 2) & 0x03u) * static_cast<std::int32_t>(xb[16 + j]) +
                   static_cast<std::int32_t>((p >> 4) & 0x03u) * static_cast<std::int32_t>(xb[32 + j]) +
                   static_cast<std::int32_t>((p >> 6) & 0x03u) * static_cast<std::int32_t>(xb[48 + j]);
          }
          bsum += (dot - xsum16[b * 4 + g]) * sub_g;
        }
        const float ws = fp16ToFp32Ops(w_scales_t[(pn * nb + b) * 16 + r_off]);
        acc += static_cast<float>(bsum) * (xs[b] * ws);
      }
      const float val = acc + bval;
      float& dst = out[m * out_stride + r];
      if (accum) dst += accum_weight * val;
      else dst = val;
    }
  }
}

void rmsNormRow(
    const float* x,
    const float* w,
    std::size_t H,
    float eps,
    float* out) noexcept {
  if (useAvx512Vnni()) {
#ifdef MTRAN_LLM_HAVE_AVX512
    detail::rmsNormRowAvx512(x, w, H, eps, out);
    return;
#endif
  }
  if (useAvx2()) {
#ifdef MTRAN_LLM_HAVE_AVX2
    detail::rmsNormRowAvx2(x, w, H, eps, out);
    return;
#endif
  }
  if (useArm64()) {
#ifdef MTRAN_LLM_HAVE_ARM64
    detail::rmsNormRowArm64(x, w, H, eps, out);
    return;
#endif
  }
  rmsNormRowScalar(x, w, H, eps, out);
}

void skipRmsNormRow(
    float* residual,
    const float* branch_out,
    const float* w,
    std::size_t H,
    float eps,
    float* normed_out) noexcept {
  if (useAvx512Vnni()) {
#ifdef MTRAN_LLM_HAVE_AVX512
    detail::skipRmsNormRowAvx512(residual, branch_out, w, H, eps, normed_out);
    return;
#endif
  }
  if (useAvx2()) {
#ifdef MTRAN_LLM_HAVE_AVX2
    detail::skipRmsNormRowAvx2(residual, branch_out, w, H, eps, normed_out);
    return;
#endif
  }
  if (useArm64()) {
#ifdef MTRAN_LLM_HAVE_ARM64
    detail::skipRmsNormRowArm64(residual, branch_out, w, H, eps, normed_out);
    return;
#endif
  }
  skipRmsNormRowScalar(residual, branch_out, w, H, eps, normed_out);
}

void f32ToF16Vec(const float* src, std::uint16_t* dst, std::size_t n) noexcept {
  if (useAvx512Vnni()) {
#ifdef MTRAN_LLM_HAVE_AVX512
    detail::f32ToF16VecAvx512(src, dst, n);
    return;
#endif
  }
  if (useAvx2()) {
#ifdef MTRAN_LLM_HAVE_AVX2
    detail::f32ToF16VecAvx2(src, dst, n);
    return;
#endif
  }
  if (useArm64()) {
#ifdef MTRAN_LLM_HAVE_ARM64
    detail::f32ToF16VecArm64(src, dst, n);
    return;
#endif
  }
  for (std::size_t i = 0; i < n; ++i) dst[i] = fp32ToFp16Ops(src[i]);
}

void gqaAttentionGroupF16(
    const float* q_token,
    const std::uint16_t* k_head_base,
    const std::uint16_t* v_head_base,
    std::size_t valid_len,
    std::size_t num_q_in_group,
    std::size_t qh_start,
    std::size_t head_dim,
    float scale,
    float* attn_token) noexcept {
  if (useAvx512Vnni()) {
#ifdef MTRAN_LLM_HAVE_AVX512
    detail::gqaAttentionGroupF16PrefixAvx512(
        q_token, nullptr, nullptr, 0, k_head_base, v_head_base, valid_len,
        num_q_in_group, qh_start, head_dim, scale, attn_token);
    return;
#endif
  }
  if (useAvxVnni()) {
#ifdef MTRAN_LLM_HAVE_VNNI
    detail::gqaAttentionGroupF16PrefixVnni(
        q_token, nullptr, nullptr, 0, k_head_base, v_head_base, valid_len,
        num_q_in_group, qh_start, head_dim, scale, attn_token);
    return;
#endif
  }
  if (useAvx2()) {
#ifdef MTRAN_LLM_HAVE_AVX2
    detail::gqaAttentionGroupF16Avx2(
        q_token, k_head_base, v_head_base, valid_len, num_q_in_group, qh_start, head_dim, scale, attn_token);
    return;
#endif
  }
  if (useArm64Dotprod()) {
#ifdef MTRAN_LLM_HAVE_ARM64_DOTPROD
    detail::gqaAttentionGroupF16PrefixArm64Fp16(
        q_token, nullptr, nullptr, 0, k_head_base, v_head_base, valid_len,
        num_q_in_group, qh_start, head_dim, scale, attn_token);
    return;
#endif
  }
  if (useArm64()) {
#ifdef MTRAN_LLM_HAVE_ARM64
    detail::gqaAttentionGroupF16PrefixArm64(
        q_token, nullptr, nullptr, 0, k_head_base, v_head_base, valid_len,
        num_q_in_group, qh_start, head_dim, scale, attn_token);
    return;
#endif
  }
  gqaAttentionGroupF16Scalar(
      q_token, k_head_base, v_head_base, valid_len, num_q_in_group, qh_start, head_dim, scale, attn_token);
}

void lmHeadExactScoreTopK(
    const float* x_fp32,
    const std::uint8_t* lm_q4,
    const float* lm_scales,
    std::size_t H,
    const std::int32_t* shortlist_ids,
    const std::size_t* cand_indices,
    std::size_t keep,
    const std::uint64_t* pen_bits,
    bool do_rep,
    float rep_penalty,
    std::int64_t& out_best_vocab) noexcept {
  const std::size_t nb = H / 64;
  const std::size_t row_qbytes = nb * 32;
  float best_score = -std::numeric_limits<float>::infinity();
  std::size_t best_idx = 0;
  std::int64_t best_vocab = 0;
  for (std::size_t t = 0; t < keep; ++t) {
    const std::size_t idx = cand_indices[t];
    const std::size_t v = shortlist_ids ? static_cast<std::size_t>(shortlist_ids[idx]) : idx;
    float s_exact = lmHeadExactRowF32(x_fp32, lm_q4 + v * row_qbytes, lm_scales + v * nb, H);
    if (do_rep && ((pen_bits[v >> 6] >> (v & 63)) & 1ULL) != 0) {
      s_exact = applyRepPenalty(s_exact, rep_penalty);
    }
    if (t == 0 || s_exact > best_score || (s_exact == best_score && idx < best_idx)) {
      best_score = s_exact;
      best_idx = idx;
      best_vocab = static_cast<std::int64_t>(v);
    }
  }
  out_best_vocab = best_vocab;
}

template <typename ScoreTileFn>
void shortlistLmHeadQuantizedCore(
    const float* const* row_fp32,
    const std::int8_t* const* row_q_eo,
    const float* const* row_scales,
    const std::int32_t* const* row_sums8,
    const std::uint64_t* const* row_pen_bits,
    const std::int32_t* const* row_extra_pen,
    const std::size_t* row_extra_pen_count,
    std::size_t num_rows,
    const std::uint8_t* lm_q4,
    const float* lm_scales,
    std::size_t H,
    std::size_t V,
    const std::int32_t* shortlist_ids,
    std::size_t count,
    float repetition_penalty,
    std::int32_t* out_next_tokens,
    const ParallelInvoker& par,
    const std::int32_t* target_draft_ids,
    float* out_max_logits,
    float* out_target_logits,
    float* out_max_probs,
    ScoreTileFn&& score_tile_fn) {
  if (num_rows == 0 || H == 0 || (H % 64) != 0 || V == 0 || count == 0) return;
  const std::size_t nb = H / 64;
  const std::size_t row_qbytes = nb * 32;
  const bool do_rep = (repetition_penalty != 1.0f);
  const bool calc_prob = (out_max_probs != nullptr);
  constexpr float kSoftmaxCutoff = -10.0f;
  auto fastExpNeg10 = [](float x) noexcept -> float {
    if (x >= 0.0f) return 1.0f;
    if (x < -10.0f) return 0.0f;
    const float t = x * 1.4426950408889634f;
    const int ik = static_cast<int>(t - 0.5f);
    const float r = (t - static_cast<float>(ik)) * 0.6931471805599453f;
    const float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * 0.04166667f)));
    const std::uint32_t bits = static_cast<std::uint32_t>((ik + 127) << 23);
    float pow2k = 1.0f;
    std::memcpy(&pow2k, &bits, sizeof(pow2k));
    return p * pow2k;
  };

  auto isPenalized = [&](std::size_t r_idx, std::size_t v) noexcept -> bool {
    if (!do_rep) return false;
    const std::uint64_t* pen_bits = row_pen_bits ? row_pen_bits[r_idx] : nullptr;
    if (pen_bits && (((pen_bits[v >> 6] >> (v & 63)) & 1ULL) != 0)) return true;
    const std::size_t extra_cnt = (row_extra_pen_count && row_extra_pen) ? row_extra_pen_count[r_idx] : 0;
    const std::int32_t* extra_ptr = (row_extra_pen && extra_cnt > 0) ? row_extra_pen[r_idx] : nullptr;
    for (std::size_t j = 0; j < extra_cnt; ++j) {
      if (extra_ptr[j] == static_cast<std::int32_t>(v)) return true;
    }
    return false;
  };

  struct TopCand {
    float score = -std::numeric_limits<float>::infinity();
    std::size_t idx = std::numeric_limits<std::size_t>::max();
  };
  struct ChunkSoftmax {
    float m = -1e30f;
    float l = 0.0f;
  };
  constexpr std::size_t kTopRefine = 16;
  constexpr std::size_t kSubChunk = 256;
  constexpr std::size_t kVocabChunkMax = 4096;  // Multiple of 8 & 256 -> <= 30 chunks for 120k vocab.
  // Adaptive vocab chunking: <=8k shortlists use 256-row chunks (multiples of 16 & 256) so all workers stay busy.
  const std::size_t vocab_chunk = (par.run && count <= 8192)
      ? kSubChunk
      : ((par.run && count <= 32768) ? std::size_t(1024) : kVocabChunkMax);
  const std::size_t num_chunks = (count + vocab_chunk - 1) / vocab_chunk;
  const std::size_t num_r_tiles = (num_rows + 15) / 16;

  std::vector<TopCand> chunk_top(num_r_tiles * num_chunks * 16 * kTopRefine);
  std::vector<ChunkSoftmax> chunk_sm(calc_prob ? (num_r_tiles * num_chunks * 16) : 0);

  par.parallelFor(num_r_tiles * num_chunks, [&](std::size_t task_idx) {
    const std::size_t rt = task_idx / num_chunks;
    const std::size_t c = task_idx % num_chunks;
    const std::size_t r0 = rt * 16;
    const std::size_t K_tile = std::min<std::size_t>(16, num_rows - r0);
    const std::size_t c_begin = c * vocab_chunk;
    const std::size_t c_end = std::min(count, c_begin + vocab_chunk);
    const std::size_t tile_base = (rt * num_chunks + c) * 16;

    std::size_t local_n[16] = {};
    float min_top[16];
    std::size_t min_pos[16] = {};
    float sm_m[16];
    float sm_l[16];
    for (std::size_t k = 0; k < K_tile; ++k) {
      min_top[k] = -std::numeric_limits<float>::infinity();
      sm_m[k] = -1e30f;
      sm_l[k] = 0.0f;
    }

    for (std::size_t sub = c_begin; sub < c_end; sub += kSubChunk) {
      const std::size_t sub_end = std::min(c_end, sub + kSubChunk);
      const std::size_t len = sub_end - sub;
      alignas(64) float logits[16 * kSubChunk];
      score_tile_fn(
          row_q_eo + r0, row_scales + r0, row_sums8 + r0, K_tile, sub, sub_end, logits, kSubChunk);

      for (std::size_t k = 0; k < K_tile; ++k) {
        TopCand* local = chunk_top.data() + (tile_base + k) * kTopRefine;
        const float* kl = logits + k * kSubChunk;
        float cm = sm_m[k];
        float cl = sm_l[k];
        for (std::size_t off = 0; off < len; ++off) {
          const std::size_t idx = sub + off;
          const std::size_t v = shortlist_ids ? static_cast<std::size_t>(shortlist_ids[idx]) : idx;
          float score = kl[off];
          if (isPenalized(r0 + k, v)) score = applyRepPenalty(score, repetition_penalty);
          if (calc_prob && score > -1e29f) {
            if (score > cm) {
              const float diff = cm - score;
              cl = (diff >= kSoftmaxCutoff) ? (cl * fastExpNeg10(diff) + 1.0f) : 1.0f;
              cm = score;
            } else {
              const float diff = score - cm;
              if (diff >= kSoftmaxCutoff) {
                cl += fastExpNeg10(diff);
              }
            }
          }
          if (local_n[k] < kTopRefine) {
            local[local_n[k]++] = {score, idx};
            if (local_n[k] == kTopRefine) {
              min_pos[k] = 0;
              min_top[k] = local[0].score;
              for (std::size_t t = 1; t < kTopRefine; ++t) {
                if (local[t].score < min_top[k]) {
                  min_top[k] = local[t].score;
                  min_pos[k] = t;
                }
              }
            }
          } else if (score > min_top[k]) {
            local[min_pos[k]] = {score, idx};
            min_pos[k] = 0;
            min_top[k] = local[0].score;
            for (std::size_t t = 1; t < kTopRefine; ++t) {
              if (local[t].score < min_top[k]) {
                min_top[k] = local[t].score;
                min_pos[k] = t;
              }
            }
          }
        }
        sm_m[k] = cm;
        sm_l[k] = cl;
      }
    }
    if (calc_prob) {
      for (std::size_t k = 0; k < K_tile; ++k) {
        chunk_sm[tile_base + k] = {sm_m[k], sm_l[k]};
      }
    }
  });

  for (std::size_t rt = 0; rt < num_r_tiles; ++rt) {
    const std::size_t r0 = rt * 16;
    const std::size_t K_tile = std::min<std::size_t>(16, num_rows - r0);
    for (std::size_t k = 0; k < K_tile; ++k) {
      std::vector<TopCand> merged;
      merged.reserve(num_chunks * kTopRefine);
      for (std::size_t c = 0; c < num_chunks; ++c) {
        const TopCand* local = chunk_top.data() + ((rt * num_chunks + c) * 16 + k) * kTopRefine;
        for (std::size_t t = 0; t < kTopRefine; ++t) {
          if (local[t].idx != std::numeric_limits<std::size_t>::max()) merged.push_back(local[t]);
        }
      }
      const std::size_t keep = std::min(kTopRefine, merged.size());
      std::partial_sort(merged.begin(), merged.begin() + static_cast<std::ptrdiff_t>(keep), merged.end(),
                        [](const TopCand& a, const TopCand& b) {
                          if (a.score != b.score) return a.score > b.score;
                          return a.idx < b.idx;
                        });
      const float* x_fp32 = row_fp32[r0 + k];
      float best_score = -std::numeric_limits<float>::infinity();
      std::size_t best_idx = 0;
      std::int32_t best_vocab = 0;
      for (std::size_t t = 0; t < keep; ++t) {
        const std::size_t idx = merged[t].idx;
        const std::size_t v = shortlist_ids ? static_cast<std::size_t>(shortlist_ids[idx]) : idx;
        float s_exact = lmHeadExactRowF32(x_fp32, lm_q4 + v * row_qbytes, lm_scales + v * nb, H);
        if (isPenalized(r0 + k, v)) s_exact = applyRepPenalty(s_exact, repetition_penalty);
        if (t == 0 || s_exact > best_score || (s_exact == best_score && idx < best_idx)) {
          best_score = s_exact;
          best_idx = idx;
          best_vocab = static_cast<std::int32_t>(v);
        }
      }
      out_next_tokens[r0 + k] = best_vocab;
      if (out_max_logits) out_max_logits[r0 + k] = best_score;
      if (calc_prob) {
        float g_max = -1e30f;
        for (std::size_t c = 0; c < num_chunks; ++c) {
          g_max = std::max(g_max, chunk_sm[(rt * num_chunks + c) * 16 + k].m);
        }
        double g_sum = 0.0;
        for (std::size_t c = 0; c < num_chunks; ++c) {
          const auto& st = chunk_sm[(rt * num_chunks + c) * 16 + k];
          if (st.l > 0.0f) {
            const float diff = st.m - g_max;
            if (diff >= kSoftmaxCutoff) {
              g_sum += static_cast<double>(st.l) * static_cast<double>(fastExpNeg10(diff));
            }
          }
        }
        out_max_probs[r0 + k] = (g_sum > 0.0) ? static_cast<float>(std::min(1.0, 1.0 / g_sum)) : 1.0f;
      }
      if (target_draft_ids && out_target_logits) {
        const std::int32_t dv = target_draft_ids[r0 + k];
        if (dv < 0 || static_cast<std::size_t>(dv) >= V) {
          out_target_logits[r0 + k] = -std::numeric_limits<float>::infinity();
        } else if (dv == best_vocab) {
          out_target_logits[r0 + k] = best_score;
        } else {
          const std::size_t uv = static_cast<std::size_t>(dv);
          float ds = lmHeadExactRowF32(x_fp32, lm_q4 + uv * row_qbytes, lm_scales + uv * nb, H);
          if (isPenalized(r0 + k, uv)) ds = applyRepPenalty(ds, repetition_penalty);
          out_target_logits[r0 + k] = ds;
        }
      }
    }
  }
}

void shortlistLmHeadQ4Quantized(
    const float* const* row_fp32,
    const std::int8_t* const* row_q_eo,
    const float* const* row_scales,
    const std::int32_t* const* row_sums8,
    const std::uint64_t* const* row_pen_bits,
    const std::int32_t* const* row_extra_pen,
    const std::size_t* row_extra_pen_count,
    std::size_t num_rows,
    const std::uint8_t* lm_q4,
    const float* lm_scales,
    std::size_t H,
    std::size_t V,
    const std::int32_t* shortlist_ids,
    std::size_t N_short,
    float repetition_penalty,
    std::int32_t* out_next_tokens,
    const ParallelInvoker& par,
    const std::int32_t* target_draft_ids,
    float* out_max_logits,
    float* out_target_logits,
    float* out_max_probs) {
  const std::size_t count = N_short > 0 ? N_short : V;
  const bool avx512 = useAvx512Vnni();
  const bool vnni = useAvxVnni();
  const bool avx2 = useAvx2();
  shortlistLmHeadQuantizedCore(
      row_fp32, row_q_eo, row_scales, row_sums8, row_pen_bits, row_extra_pen, row_extra_pen_count,
      num_rows, lm_q4, lm_scales, H, V, shortlist_ids, count, repetition_penalty,
      out_next_tokens, par, target_draft_ids, out_max_logits, out_target_logits, out_max_probs,
      [&](const std::int8_t* const* xq, const float* const* xs, const std::int32_t* const* xsum,
          std::size_t K_tile, std::size_t begin, std::size_t end, float* logits, std::size_t out_stride) {
        if (avx512) {
#ifdef MTRAN_LLM_HAVE_AVX512
          detail::lmHeadQ4ScoreTileAvx512(
              xq, xs, xsum, K_tile, H, lm_q4, lm_scales, shortlist_ids, begin, end, logits, out_stride);
          return;
#endif
        }
        if (vnni) {
#ifdef MTRAN_LLM_HAVE_VNNI
          detail::lmHeadQ4ScoreTileVnni(
              xq, xs, xsum, K_tile, H, lm_q4, lm_scales, shortlist_ids, begin, end, logits, out_stride);
          return;
#endif
        }
        if (avx2) {
#ifdef MTRAN_LLM_HAVE_AVX2
          detail::lmHeadQ4ScoreTileAvx2(
              xq, xs, xsum, K_tile, H, lm_q4, lm_scales, shortlist_ids, begin, end, logits, out_stride);
          return;
#endif
        }
        if (useArm64Dotprod()) {
#ifdef MTRAN_LLM_HAVE_ARM64_DOTPROD
          detail::lmHeadQ4ScoreTileArm64Dotprod(
              xq, xs, xsum, K_tile, H, lm_q4, lm_scales, shortlist_ids, begin, end, logits, out_stride);
          return;
#endif
        }
        if (useArm64()) {
#ifdef MTRAN_LLM_HAVE_ARM64
          detail::lmHeadQ4ScoreTileArm64(
              xq, xs, xsum, K_tile, H, lm_q4, lm_scales, shortlist_ids, begin, end, logits, out_stride);
          return;
#endif
        }
        lmHeadQ4ScoreTileScalar(
            xq, xs, xsum, K_tile, H, lm_q4, lm_scales, shortlist_ids, begin, end, logits, out_stride);
      });
}

bool hasAvxVnni() noexcept {
  return useAvxVnni();
}

bool hasAvx512Vnni() noexcept {
  return useAvx512Vnni();
}

bool hasAvx512Vbmi() noexcept {
  return useAvx512Vbmi();
}

bool hasFastInt8Matmul() noexcept {
  return useAvx512Vnni() || useAvxVnni() || useArm64();
}

bool hasFastN16Matmul() noexcept {
  return useAvx512Vnni();
}

int detectPcoreCount() noexcept {
#if defined(__APPLE__)
  int val = 0;
  std::size_t sz = sizeof(val);
  if (::sysctlbyname("hw.perflevel0.physicalcpu", &val, &sz, nullptr, 0) == 0 && val > 0) {
    return val;
  }
  sz = sizeof(val);
  if (::sysctlbyname("hw.physicalcpu", &val, &sz, nullptr, 0) == 0 && val > 0) {
    return val;
  }
#elif defined(__linux__)
  auto readFirstInt = [](const char* path, int& out_val) noexcept -> bool {
    std::FILE* f = std::fopen(path, "r");
    if (!f) return false;
    const bool ok = (std::fscanf(f, "%d", &out_val) == 1);
    std::fclose(f);
    return ok;
  };
  auto countCpuListFile = [](const char* path) noexcept -> int {
    std::FILE* f = std::fopen(path, "r");
    if (!f) return 0;
    char buf[1024] = {};
    const bool ok = std::fgets(buf, sizeof(buf), f) != nullptr;
    std::fclose(f);
    if (!ok) return 0;
    int count = 0;
    const char* p = buf;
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
      if (b >= a) count += static_cast<int>(b - a + 1);
    }
    return count;
  };
  const int hybrid_p = countCpuListFile("/sys/devices/cpu_core/cpus");
  if (hybrid_p > 0) return hybrid_p;

  cpu_set_t allowed;
  CPU_ZERO(&allowed);
  const bool have_aff = (::sched_getaffinity(0, sizeof(allowed), &allowed) == 0);
  const int hw = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  const int limit = std::min<int>(CPU_SETSIZE, std::max(hw * 2, 256));
  int max_cap = -1;
  int max_cap_count = 0;
  int allowed_count = 0;
  for (int c = 0; c < limit; ++c) {
    if (have_aff && !CPU_ISSET(c, &allowed)) continue;
    ++allowed_count;
    char cap_path[128];
    std::snprintf(cap_path, sizeof(cap_path), "/sys/devices/system/cpu/cpu%d/cpu_capacity", c);
    int cap = -1;
    if (readFirstInt(cap_path, cap) && cap > 0) {
      if (cap > max_cap) {
        max_cap = cap;
        max_cap_count = 1;
      } else if (cap == max_cap) {
        ++max_cap_count;
      }
    }
  }
  if (max_cap > 0 && max_cap_count > 0) return max_cap_count;
  if (allowed_count > 0) return allowed_count;
#endif
  const unsigned hc = std::thread::hardware_concurrency();
  return hc > 0 ? static_cast<int>(hc) : 1;
}

void applyPcoreQos() noexcept {
#if defined(__APPLE__)
  ::pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

void packQ4Block64ToN8K8Eo(
    const std::uint8_t* w_q4,
    const void* w_scales,
    bool fp16_scales,
    std::size_t N,
    std::size_t K,
    std::vector<std::uint8_t>& out_q4,
    std::vector<std::uint16_t>& out_scales_f16) {
  const std::size_t nb = K / 64;
  const std::size_t panels = (N + 7) / 8;
  out_q4.assign(panels * nb * 8 * 32, 0x88u);
  out_scales_f16.assign(panels * nb * 8, 0);
  const std::size_t row_qbytes = nb * 32;
  const auto* s16 = static_cast<const std::uint16_t*>(w_scales);
  const auto* s32 = static_cast<const float*>(w_scales);

  for (std::size_t pn = 0; pn < panels; ++pn) {
    for (std::size_t r_off = 0; r_off < 8; ++r_off) {
      const std::size_t r = pn * 8 + r_off;
      if (r >= N) break;
      const std::uint8_t* src_q = w_q4 + r * row_qbytes;
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* sb_q = src_q + b * 32;
        std::uint8_t* dst_blk = out_q4.data() + (pn * nb + b) * 256;
        for (std::size_t g = 0; g < 8; ++g) {
          std::memcpy(dst_blk + g * 32 + r_off * 4, sb_q + g * 4, 4);
        }
        const std::uint16_t sc16 = fp16_scales ? s16[r * nb + b] : fp32ToFp16Ops(s32[r * nb + b]);
        out_scales_f16[(pn * nb + b) * 8 + r_off] = sc16;
      }
    }
  }
}

void packQ4ShortlistToN8K8Eo(
    const std::uint8_t* w_q4,
    const float* w_scales,
    const std::int32_t* shortlist_ids,
    std::size_t count,
    std::size_t K,
    std::vector<std::uint8_t>& out_q4,
    std::vector<std::uint16_t>& out_scales_f16) {
  const std::size_t nb = K / 64;
  const std::size_t panels = (count + 7) / 8;
  out_q4.assign(panels * nb * 8 * 32, 0x88u);
  out_scales_f16.assign(panels * nb * 8, 0);
  const std::size_t row_qbytes = nb * 32;

  for (std::size_t pn = 0; pn < panels; ++pn) {
    for (std::size_t r_off = 0; r_off < 8; ++r_off) {
      const std::size_t idx = pn * 8 + r_off;
      if (idx >= count) break;
      const std::size_t v = shortlist_ids ? static_cast<std::size_t>(shortlist_ids[idx]) : idx;
      const std::uint8_t* src_q = w_q4 + v * row_qbytes;
      const float* src_s = w_scales + v * nb;
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* sb_q = src_q + b * 32;
        std::uint8_t* dst_blk = out_q4.data() + (pn * nb + b) * 256;
        for (std::size_t g = 0; g < 8; ++g) {
          std::memcpy(dst_blk + g * 32 + r_off * 4, sb_q + g * 4, 4);
        }
        out_scales_f16[(pn * nb + b) * 8 + r_off] = fp32ToFp16Ops(src_s[b]);
      }
    }
  }
}

void matmulQ4N8K8Range(
    const std::int8_t* x_q_eo,
    const float* x_scales,
    const std::int32_t* x_sums8,
    std::size_t M,
    std::size_t K,
    const std::uint8_t* w_n8k8,
    const std::uint16_t* w_scales_t,
    const float* bias,
    std::size_t row_begin,
    std::size_t row_end,
    float* out,
    std::size_t out_stride,
    float accum_weight,
    bool accum) noexcept {
  if (M == 0 || row_begin >= row_end) return;
  if (useAvx512Vnni() && (row_begin % 8) == 0) {
#ifdef MTRAN_LLM_HAVE_AVX512
    detail::matmulQ4N8K8RangeAvx512(
        x_q_eo, x_scales, x_sums8, M, K, w_n8k8, w_scales_t, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  if (useAvxVnni() && (row_begin % 8) == 0) {
#ifdef MTRAN_LLM_HAVE_VNNI
    detail::matmulQ4N8K8RangeVnni(
        x_q_eo, x_scales, x_sums8, M, K, w_n8k8, w_scales_t, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  const std::size_t nb = K / 64;
  std::size_t r = row_begin;
  if (useArm64()) {
    const std::size_t aligned = std::min(row_end, (row_begin + 7) & ~std::size_t(7));
    for (; r < aligned; ++r) {
      const std::size_t pn = r / 8;
      const std::size_t r_off = r % 8;
      const float bval = bias ? bias[r] : 0.0f;
      for (std::size_t m = 0; m < M; ++m) {
        const std::int8_t* xq = x_q_eo + m * K;
        const float* xs = x_scales + m * nb;
        const std::int32_t* xsum = x_sums8 + m * nb;
        float acc = 0.0f;
        for (std::size_t b = 0; b < nb; ++b) {
          const std::uint8_t* blk = w_n8k8 + (pn * nb + b) * 256;
          const std::int8_t* xe = xq + b * 64;
          const std::int8_t* xo = xe + 32;
          std::int32_t dot = 0;
          for (std::size_t g = 0; g < 8; ++g) {
            const std::uint8_t* gp = blk + g * 32 + r_off * 4;
            for (std::size_t t = 0; t < 4; ++t) {
              const std::uint8_t p = gp[t];
              dot += static_cast<std::int32_t>(p & 0x0Fu) * static_cast<std::int32_t>(xe[g * 4 + t]) +
                     static_cast<std::int32_t>(p >> 4) * static_cast<std::int32_t>(xo[g * 4 + t]);
            }
          }
          dot -= xsum[b];
          const float ws = fp16ToFp32Ops(w_scales_t[(pn * nb + b) * 8 + r_off]);
          acc += static_cast<float>(dot) * (xs[b] * ws);
        }
        const float val = acc + bval;
        float& dst = out[m * out_stride + r];
        if (accum) dst += accum_weight * val;
        else dst = val;
      }
    }
    if (r >= row_end) return;
    if (M >= 2 && useArm64I8mm()) {
#ifdef MTRAN_LLM_HAVE_ARM64_I8MM
      detail::matmulQ4N8K8RangeArm64I8mm(
          x_q_eo, x_scales, x_sums8, M, K, w_n8k8, w_scales_t, bias,
          r, row_end, out, out_stride, accum_weight, accum);
      return;
#endif
    }
    if (useArm64Dotprod()) {
#ifdef MTRAN_LLM_HAVE_ARM64_DOTPROD
      detail::matmulQ4N8K8RangeArm64Dotprod(
          x_q_eo, x_scales, x_sums8, M, K, w_n8k8, w_scales_t, bias,
          r, row_end, out, out_stride, accum_weight, accum);
      return;
#endif
    }
#ifdef MTRAN_LLM_HAVE_ARM64
    detail::matmulQ4N8K8RangeArm64(
        x_q_eo, x_scales, x_sums8, M, K, w_n8k8, w_scales_t, bias,
        r, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  for (; r < row_end; ++r) {
    const std::size_t pn = r / 8;
    const std::size_t r_off = r % 8;
    const float bval = bias ? bias[r] : 0.0f;
    for (std::size_t m = 0; m < M; ++m) {
      const std::int8_t* xq = x_q_eo + m * K;
      const float* xs = x_scales + m * nb;
      const std::int32_t* xsum = x_sums8 + m * nb;
      float acc = 0.0f;
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = w_n8k8 + (pn * nb + b) * 256;
        const std::int8_t* xe = xq + b * 64;
        const std::int8_t* xo = xe + 32;
        std::int32_t dot = 0;
        for (std::size_t g = 0; g < 8; ++g) {
          const std::uint8_t* gp = blk + g * 32 + r_off * 4;
          for (std::size_t t = 0; t < 4; ++t) {
            const std::uint8_t p = gp[t];
            dot += static_cast<std::int32_t>(p & 0x0Fu) * static_cast<std::int32_t>(xe[g * 4 + t]) +
                   static_cast<std::int32_t>(p >> 4) * static_cast<std::int32_t>(xo[g * 4 + t]);
          }
        }
        dot -= xsum[b];
        const float ws = fp16ToFp32Ops(w_scales_t[(pn * nb + b) * 8 + r_off]);
        acc += static_cast<float>(dot) * (xs[b] * ws);
      }
      const float val = acc + bval;
      float& dst = out[m * out_stride + r];
      if (accum) dst += accum_weight * val;
      else dst = val;
    }
  }
}

void quantizeRouterQ8N8K8(
    const float* router_w,
    std::size_t E,
    std::size_t H,
    std::vector<std::int8_t>& out_q8,
    std::vector<float>& out_scales_t,
    std::vector<std::int32_t>& out_sum128_t) {
  const std::size_t nb = H / 64;
  const std::size_t panels = (E + 7) / 8;
  out_q8.assign(panels * nb * 8 * 64, 0);
  out_scales_t.assign(panels * nb * 8, 1.0f);
  out_sum128_t.assign(panels * nb * 8, 0);

  for (std::size_t pn = 0; pn < panels; ++pn) {
    for (std::size_t r_off = 0; r_off < 8; ++r_off) {
      const std::size_t e = pn * 8 + r_off;
      if (e >= E) break;
      const float* rw = router_w + e * H;
      for (std::size_t b = 0; b < nb; ++b) {
        const float* xb = rw + b * 64;
        float mx = 0.0f;
        for (std::size_t j = 0; j < 64; ++j) mx = std::max(mx, std::abs(xb[j]));
        const float scale = mx > 0.0f ? (mx / 127.0f) : 1.0f;
        const float inv_scale = mx > 0.0f ? (127.0f / mx) : 0.0f;
        out_scales_t[(pn * nb + b) * 8 + r_off] = scale;
        std::int32_t sum_q = 0;
        std::int8_t* dst_blk = out_q8.data() + (pn * nb + b) * 512;
        for (std::size_t g = 0; g < 8; ++g) {
          for (std::size_t t = 0; t < 4; ++t) {
            const std::size_t j = g * 4 + t;
            const auto qe = static_cast<std::int8_t>(std::clamp(std::nearbyint(xb[2 * j] * inv_scale), -127.0f, 127.0f));
            const auto qo = static_cast<std::int8_t>(std::clamp(std::nearbyint(xb[2 * j + 1] * inv_scale), -127.0f, 127.0f));
            dst_blk[g * 64 + 0 + r_off * 4 + t] = qe;
            dst_blk[g * 64 + 32 + r_off * 4 + t] = qo;
            sum_q += static_cast<std::int32_t>(qe) + static_cast<std::int32_t>(qo);
          }
        }
        out_sum128_t[(pn * nb + b) * 8 + r_off] = 128 * sum_q;
      }
    }
  }
}

void matmulQ8N8K8RouterRange(
    const std::int8_t* x_q_eo,
    const float* x_scales,
    std::size_t M,
    std::size_t K,
    const std::int8_t* w_n8k8,
    const float* w_scales_t,
    const std::int32_t* w_sum128_t,
    const float* bias,
    std::size_t row_begin,
    std::size_t row_end,
    float* out,
    std::size_t out_stride) noexcept {
  (void)w_sum128_t;
  if (M == 0 || row_begin >= row_end) return;
  if (useAvx512Vnni() && (row_begin % 8) == 0) {
#ifdef MTRAN_LLM_HAVE_AVX512
    detail::matmulQ8N8K8RouterAvx512(
        x_q_eo, x_scales, M, K, w_n8k8, w_scales_t, w_sum128_t, bias,
        row_begin, row_end, out, out_stride);
    return;
#endif
  }
  if (useAvxVnni() && (row_begin % 8) == 0) {
#ifdef MTRAN_LLM_HAVE_VNNI
    detail::matmulQ8N8K8RouterVnni(
        x_q_eo, x_scales, M, K, w_n8k8, w_scales_t, w_sum128_t, bias,
        row_begin, row_end, out, out_stride);
    return;
#endif
  }
  if (useArm64() && (row_begin % 8) == 0) {
    if (M >= 2 && useArm64I8mm()) {
#ifdef MTRAN_LLM_HAVE_ARM64_I8MM
      detail::matmulQ8N8K8RouterArm64I8mm(
          x_q_eo, x_scales, M, K, w_n8k8, w_scales_t, w_sum128_t, bias,
          row_begin, row_end, out, out_stride);
      return;
#endif
    }
    if (useArm64Dotprod()) {
#ifdef MTRAN_LLM_HAVE_ARM64_DOTPROD
      detail::matmulQ8N8K8RouterArm64Dotprod(
          x_q_eo, x_scales, M, K, w_n8k8, w_scales_t, w_sum128_t, bias,
          row_begin, row_end, out, out_stride);
      return;
#endif
    }
#ifdef MTRAN_LLM_HAVE_ARM64
    detail::matmulQ8N8K8RouterArm64(
        x_q_eo, x_scales, M, K, w_n8k8, w_scales_t, w_sum128_t, bias,
        row_begin, row_end, out, out_stride);
    return;
#endif
  }
  const std::size_t nb = K / 64;
  for (std::size_t r = row_begin; r < row_end; ++r) {
    const std::size_t pn = r / 8;
    const std::size_t r_off = r % 8;
    const float bval = bias ? bias[r] : 0.0f;
    for (std::size_t m = 0; m < M; ++m) {
      const std::int8_t* xq = x_q_eo + m * K;
      const float* xs = x_scales + m * nb;
      float acc = 0.0f;
      for (std::size_t b = 0; b < nb; ++b) {
        const std::int8_t* blk = w_n8k8 + (pn * nb + b) * 512;
        const std::int8_t* xe = xq + b * 64;
        const std::int8_t* xo = xe + 32;
        std::int32_t dot = 0;
        for (std::size_t g = 0; g < 8; ++g) {
          const std::int8_t* ge = blk + g * 64 + r_off * 4;
          const std::int8_t* go = blk + g * 64 + 32 + r_off * 4;
          for (std::size_t t = 0; t < 4; ++t) {
            dot += static_cast<std::int32_t>(ge[t]) * static_cast<std::int32_t>(xe[g * 4 + t]) +
                   static_cast<std::int32_t>(go[t]) * static_cast<std::int32_t>(xo[g * 4 + t]);
          }
        }
        const float ws = w_scales_t[(pn * nb + b) * 8 + r_off];
        acc += static_cast<float>(dot) * (xs[b] * ws);
      }
      out[m * out_stride + r] = acc + bval;
    }
  }
}

void shortlistLmHeadN8K8Quantized(
    const float* const* row_fp32,
    const std::int8_t* const* row_q_eo,
    const float* const* row_scales,
    const std::int32_t* const* row_sums8,
    const std::uint64_t* const* row_pen_bits,
    const std::int32_t* const* row_extra_pen,
    const std::size_t* row_extra_pen_count,
    std::size_t num_rows,
    const std::uint8_t* lm_q4,
    const float* lm_scales,
    const std::uint8_t* w_n8k8,
    const std::uint16_t* w_scales_t,
    std::size_t H,
    std::size_t V,
    const std::int32_t* shortlist_ids,
    std::size_t N_short,
    float repetition_penalty,
    std::int32_t* out_next_tokens,
    const ParallelInvoker& par,
    const std::int32_t* target_draft_ids,
    float* out_max_logits,
    float* out_target_logits,
    float* out_max_probs) {
  const std::size_t count = N_short > 0 ? N_short : V;
  const bool avx512 = useAvx512Vnni();
  const bool vnni = useAvxVnni();
  const bool arm64 = useArm64();
  if (!avx512 && !vnni && !arm64) {
    (void)w_n8k8;
    (void)w_scales_t;
    shortlistLmHeadQ4Quantized(
        row_fp32, row_q_eo, row_scales, row_sums8, row_pen_bits, row_extra_pen, row_extra_pen_count,
        num_rows, lm_q4, lm_scales, H, V, shortlist_ids, N_short, repetition_penalty,
        out_next_tokens, par, target_draft_ids, out_max_logits, out_target_logits, out_max_probs);
    return;
  }
  shortlistLmHeadQuantizedCore(
      row_fp32, row_q_eo, row_scales, row_sums8, row_pen_bits, row_extra_pen, row_extra_pen_count,
      num_rows, lm_q4, lm_scales, H, V, shortlist_ids, count, repetition_penalty,
      out_next_tokens, par, target_draft_ids, out_max_logits, out_target_logits, out_max_probs,
      [&](const std::int8_t* const* xq, const float* const* xs, const std::int32_t* const* xsum,
          std::size_t K_tile, std::size_t begin, std::size_t end, float* logits, std::size_t out_stride) {
        if (avx512) {
#ifdef MTRAN_LLM_HAVE_AVX512
          detail::lmHeadN8K8ScoreTileAvx512(
              xq, xs, xsum, K_tile, H, w_n8k8, w_scales_t, begin, end, logits, out_stride);
          return;
#endif
        }
        if (vnni) {
#ifdef MTRAN_LLM_HAVE_VNNI
          detail::lmHeadN8K8ScoreTileVnni(
              xq, xs, xsum, K_tile, H, w_n8k8, w_scales_t, begin, end, logits, out_stride);
          return;
#endif
        }
        if (K_tile >= 2 && useArm64I8mm()) {
#ifdef MTRAN_LLM_HAVE_ARM64_I8MM
          detail::lmHeadN8K8ScoreTileArm64I8mm(
              xq, xs, xsum, K_tile, H, w_n8k8, w_scales_t, begin, end, logits, out_stride);
          return;
#endif
        }
        if (useArm64Dotprod()) {
#ifdef MTRAN_LLM_HAVE_ARM64_DOTPROD
          detail::lmHeadN8K8ScoreTileArm64Dotprod(
              xq, xs, xsum, K_tile, H, w_n8k8, w_scales_t, begin, end, logits, out_stride);
          return;
#endif
        }
#ifdef MTRAN_LLM_HAVE_ARM64
        detail::lmHeadN8K8ScoreTileArm64(
            xq, xs, xsum, K_tile, H, w_n8k8, w_scales_t, begin, end, logits, out_stride);
#else
        (void)xq; (void)xs; (void)xsum; (void)K_tile; (void)begin; (void)end; (void)logits; (void)out_stride;
#endif
      });
}

void skipRmsNormQuantizeBlock64EvenOdd(
    float* residual,
    const float* branch_out,
    const float* w,
    std::size_t H,
    float eps,
    float* normed_out,
    std::int8_t* x_q_eo,
    float* x_scales,
    std::int32_t* x_sums8) noexcept {
  if (useAvx512Vnni()) {
#ifdef MTRAN_LLM_HAVE_AVX512
    detail::skipRmsNormQuantizeBlock64EvenOddAvx512(
        residual, branch_out, w, H, eps, normed_out, x_q_eo, x_scales, x_sums8);
    return;
#endif
  }
  if (useAvx2()) {
#ifdef MTRAN_LLM_HAVE_AVX2
    detail::skipRmsNormQuantizeBlock64EvenOddAvx2(
        residual, branch_out, w, H, eps, normed_out, x_q_eo, x_scales, x_sums8);
    return;
#endif
  }
  if (useArm64()) {
#ifdef MTRAN_LLM_HAVE_ARM64
    detail::skipRmsNormQuantizeBlock64EvenOddArm64(
        residual, branch_out, w, H, eps, normed_out, x_q_eo, x_scales, x_sums8);
    return;
#endif
  }
  skipRmsNormRowScalar(residual, branch_out, w, H, eps, normed_out);
  quantizeRowBlock64EvenOddScalar(normed_out, H, x_q_eo, x_scales, x_sums8);
}

void swigluQuantizeBlock64EvenOdd(
    const float* gate,
    const float* up,
    std::size_t inter,
    std::int8_t* x_q_eo,
    float* x_scales,
    std::int32_t* x_sums8) noexcept {
  if (useAvx512Vnni()) {
#ifdef MTRAN_LLM_HAVE_AVX512
    detail::swigluQuantizeBlock64EvenOddAvx512(gate, up, inter, x_q_eo, x_scales, x_sums8);
    return;
#endif
  }
  if (useAvx2()) {
#ifdef MTRAN_LLM_HAVE_AVX2
    detail::swigluQuantizeBlock64EvenOddAvx2(gate, up, inter, x_q_eo, x_scales, x_sums8);
    return;
#endif
  }
  if (useArm64()) {
#ifdef MTRAN_LLM_HAVE_ARM64
    detail::swigluQuantizeBlock64EvenOddArm64(gate, up, inter, x_q_eo, x_scales, x_sums8);
    return;
#endif
  }
  const std::size_t nb = inter / 64;
  float buf[64];
  for (std::size_t b = 0; b < nb; ++b) {
    const float* gb = gate + b * 64;
    const float* ub = up + b * 64;
    for (std::size_t j = 0; j < 64; ++j) {
      const float g = gb[j];
      buf[j] = (g / (1.0f + std::exp(-g))) * ub[j];
    }
    quantizeRowBlock64EvenOddScalar(buf, 64, x_q_eo + b * 64, x_scales + b, x_sums8 + b);
  }
}

void swigluQuantizeBlock64Mod4(
    const float* gate,
    const float* up,
    std::size_t inter,
    std::int8_t* x_q_m4,
    float* x_scales,
    std::int32_t* x_sums2) noexcept {
  if (useAvx512Vnni()) {
#ifdef MTRAN_LLM_HAVE_AVX512
    detail::swigluQuantizeBlock64Mod4Avx512(gate, up, inter, x_q_m4, x_scales, x_sums2);
    return;
#endif
  }
  if (useAvx2()) {
#ifdef MTRAN_LLM_HAVE_AVX2
    detail::swigluQuantizeBlock64Mod4Avx2(gate, up, inter, x_q_m4, x_scales, x_sums2);
    return;
#endif
  }
  if (useArm64()) {
#ifdef MTRAN_LLM_HAVE_ARM64
    detail::swigluQuantizeBlock64Mod4Arm64(gate, up, inter, x_q_m4, x_scales, x_sums2);
    return;
#endif
  }
  const std::size_t nb = inter / 64;
  float buf[64];
  for (std::size_t b = 0; b < nb; ++b) {
    const float* gb = gate + b * 64;
    const float* ub = up + b * 64;
    for (std::size_t j = 0; j < 64; ++j) {
      const float g = gb[j];
      buf[j] = (g / (1.0f + std::exp(-g))) * ub[j];
    }
    quantizeRowBlock64Mod4Scalar(buf, 64, x_q_m4 + b * 64, x_scales + b, x_sums2 + b);
  }
}

void packQ2Block64ToN8K16(
    const std::uint8_t* w_q2,
    const void* w_scales,
    bool fp16_scales,
    std::size_t N,
    std::size_t K,
    std::vector<std::uint8_t>& out_q2,
    std::vector<std::uint16_t>& out_scales_f16) {
  const std::size_t nb = K / 64;
  const std::size_t panels = (N + 7) / 8;
  out_q2.assign(panels * nb * 8 * 16, 0xAAu);
  out_scales_f16.assign(panels * nb * 8, 0);
  const std::size_t row_qbytes = nb * 16;
  const auto* s16 = static_cast<const std::uint16_t*>(w_scales);
  const auto* s32 = static_cast<const float*>(w_scales);

  for (std::size_t pn = 0; pn < panels; ++pn) {
    for (std::size_t r_off = 0; r_off < 8; ++r_off) {
      const std::size_t r = pn * 8 + r_off;
      if (r >= N) break;
      const std::uint8_t* src_q = w_q2 + r * row_qbytes;
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* sb_q = src_q + b * 16;
        std::uint8_t* dst_blk = out_q2.data() + (pn * nb + b) * 128;
        for (std::size_t g = 0; g < 4; ++g) {
          std::memcpy(dst_blk + g * 32 + r_off * 4, sb_q + g * 4, 4);
        }
        const std::uint16_t sc16 = fp16_scales ? s16[r * nb + b] : fp32ToFp16Ops(s32[r * nb + b]);
        out_scales_f16[(pn * nb + b) * 8 + r_off] = sc16;
      }
    }
  }
}

void matmulQ2N8K16Range(
    const std::int8_t* x_q_m4,
    const float* x_scales,
    const std::int32_t* x_sums2,
    std::size_t M,
    std::size_t K,
    const std::uint8_t* w_n8k16,
    const std::uint16_t* w_scales_t,
    const float* bias,
    std::size_t row_begin,
    std::size_t row_end,
    float* out,
    std::size_t out_stride,
    float accum_weight,
    bool accum) noexcept {
  if (M == 0 || row_begin >= row_end) return;
  if (useAvx512Vnni() && (row_begin % 8) == 0) {
#ifdef MTRAN_LLM_HAVE_AVX512
    detail::matmulQ2N8K16RangeAvx512(
        x_q_m4, x_scales, x_sums2, M, K, w_n8k16, w_scales_t, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  if (useAvxVnni() && (row_begin % 8) == 0) {
#ifdef MTRAN_LLM_HAVE_VNNI
    detail::matmulQ2N8K16RangeVnni(
        x_q_m4, x_scales, x_sums2, M, K, w_n8k16, w_scales_t, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  const std::size_t nb = K / 64;
  std::size_t r = row_begin;
  if (useArm64()) {
    const std::size_t aligned = std::min(row_end, (row_begin + 7) & ~std::size_t(7));
    for (; r < aligned; ++r) {
      const std::size_t pn = r / 8;
      const std::size_t r_off = r % 8;
      const float bval = bias ? bias[r] : 0.0f;
      for (std::size_t m = 0; m < M; ++m) {
        const std::int8_t* xq = x_q_m4 + m * K;
        const float* xs = x_scales + m * nb;
        const std::int32_t* xsum = x_sums2 + m * nb;
        float acc = 0.0f;
        for (std::size_t b = 0; b < nb; ++b) {
          const std::uint8_t* blk = w_n8k16 + (pn * nb + b) * 128;
          const std::int8_t* xb = xq + b * 64;
          std::int32_t dot = 0;
          for (std::size_t g = 0; g < 4; ++g) {
            const std::uint8_t* gp = blk + g * 32 + r_off * 4;
            for (std::size_t t = 0; t < 4; ++t) {
              const std::uint8_t p = gp[t];
              const std::size_t j = g * 4 + t;
              dot += static_cast<std::int32_t>(p & 0x03u) * static_cast<std::int32_t>(xb[j]) +
                     static_cast<std::int32_t>((p >> 2) & 0x03u) * static_cast<std::int32_t>(xb[16 + j]) +
                     static_cast<std::int32_t>((p >> 4) & 0x03u) * static_cast<std::int32_t>(xb[32 + j]) +
                     static_cast<std::int32_t>((p >> 6) & 0x03u) * static_cast<std::int32_t>(xb[48 + j]);
            }
          }
          dot -= xsum[b];
          const float ws = fp16ToFp32Ops(w_scales_t[(pn * nb + b) * 8 + r_off]);
          acc += static_cast<float>(dot) * (xs[b] * ws);
        }
        const float val = acc + bval;
        float& dst = out[m * out_stride + r];
        if (accum) dst += accum_weight * val;
        else dst = val;
      }
    }
    if (r >= row_end) return;
    if (M >= 2 && useArm64I8mm()) {
#ifdef MTRAN_LLM_HAVE_ARM64_I8MM
      detail::matmulQ2N8K16RangeArm64I8mm(
          x_q_m4, x_scales, x_sums2, M, K, w_n8k16, w_scales_t, bias,
          r, row_end, out, out_stride, accum_weight, accum);
      return;
#endif
    }
    if (useArm64Dotprod()) {
#ifdef MTRAN_LLM_HAVE_ARM64_DOTPROD
      detail::matmulQ2N8K16RangeArm64Dotprod(
          x_q_m4, x_scales, x_sums2, M, K, w_n8k16, w_scales_t, bias,
          r, row_end, out, out_stride, accum_weight, accum);
      return;
#endif
    }
#ifdef MTRAN_LLM_HAVE_ARM64
    detail::matmulQ2N8K16RangeArm64(
        x_q_m4, x_scales, x_sums2, M, K, w_n8k16, w_scales_t, bias,
        r, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  for (; r < row_end; ++r) {
    const std::size_t pn = r / 8;
    const std::size_t r_off = r % 8;
    const float bval = bias ? bias[r] : 0.0f;
    for (std::size_t m = 0; m < M; ++m) {
      const std::int8_t* xq = x_q_m4 + m * K;
      const float* xs = x_scales + m * nb;
      const std::int32_t* xsum = x_sums2 + m * nb;
      float acc = 0.0f;
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = w_n8k16 + (pn * nb + b) * 128;
        const std::int8_t* xb = xq + b * 64;
        std::int32_t dot = 0;
        for (std::size_t g = 0; g < 4; ++g) {
          const std::uint8_t* gp = blk + g * 32 + r_off * 4;
          for (std::size_t t = 0; t < 4; ++t) {
            const std::uint8_t p = gp[t];
            const std::size_t j = g * 4 + t;
            dot += static_cast<std::int32_t>(p & 0x03u) * static_cast<std::int32_t>(xb[j]) +
                   static_cast<std::int32_t>((p >> 2) & 0x03u) * static_cast<std::int32_t>(xb[16 + j]) +
                   static_cast<std::int32_t>((p >> 4) & 0x03u) * static_cast<std::int32_t>(xb[32 + j]) +
                   static_cast<std::int32_t>((p >> 6) & 0x03u) * static_cast<std::int32_t>(xb[48 + j]);
          }
        }
        dot -= xsum[b];
        const float ws = fp16ToFp32Ops(w_scales_t[(pn * nb + b) * 8 + r_off]);
        acc += static_cast<float>(dot) * (xs[b] * ws);
      }
      const float val = acc + bval;
      float& dst = out[m * out_stride + r];
      if (accum) dst += accum_weight * val;
      else dst = val;
    }
  }
}

void ropeQkNormWriteKvF16(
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
    std::uint16_t* const* k_cache_ptrs,
    std::uint16_t* const* v_cache_ptrs,
    std::size_t kv_head_stride,
    const std::size_t* kv_write_pos,
    const ParallelInvoker& par,
    bool qk_norm_before_rope) {
  if (M == 0) return;
  const std::size_t q_dim = num_q_heads * head_dim;
  const std::size_t kv_dim = num_kv_heads * head_dim;
  const std::size_t qkv_stride = q_dim + 2 * kv_dim;
  const std::size_t half_dim = head_dim / 2;
  const bool avx512 = useAvx512Vnni() && head_dim == 128;
  const bool avx2 = useAvx2() && head_dim == 128;

  for (std::size_t t = 0; t < M; ++t) {
    const std::int64_t p = pos_ids[t];
    if (p < 0 || static_cast<std::size_t>(p) >= max_pos) {
      throw std::runtime_error("ropeQkNormWriteKvF16 pos_id out of cache bounds");
    }
  }

  auto run_token = [&](std::size_t t) {
    const std::size_t pos = static_cast<std::size_t>(pos_ids[t]);
    const float* cos_row = cos_cache + pos * half_dim;
    const float* sin_row = sin_cache + pos * half_dim;
    const float* qkv_t = qkv + t * qkv_stride;
    float* qo = q_out + t * q_dim;
    std::uint16_t* kc = k_cache_ptrs[t];
    std::uint16_t* vc = v_cache_ptrs[t];
    const std::size_t wpos = kv_write_pos[t];
    if (avx512) {
#ifdef MTRAN_LLM_HAVE_AVX512
      detail::ropeQkNormWriteKvF16Token128Avx512(
          qkv_t, cos_row, sin_row, q_norm_weight, k_norm_weight,
          num_q_heads, num_kv_heads, eps, qo, kc, vc, kv_head_stride, wpos, qk_norm_before_rope);
      return;
#endif
    }
    if (avx2) {
#ifdef MTRAN_LLM_HAVE_AVX2
      detail::ropeQkNormWriteKvF16Token128Avx2(
          qkv_t, cos_row, sin_row, q_norm_weight, k_norm_weight,
          num_q_heads, num_kv_heads, eps, qo, kc, vc, kv_head_stride, wpos, qk_norm_before_rope);
      return;
#endif
    }
    if (useArm64()) {
#ifdef MTRAN_LLM_HAVE_ARM64
      detail::ropeQkNormWriteKvF16TokenArm64(
          qkv_t, cos_row, sin_row, q_norm_weight, k_norm_weight,
          num_q_heads, num_kv_heads, head_dim, eps, qo, kc, vc, kv_head_stride, wpos, qk_norm_before_rope);
      return;
#endif
    }
    for (std::size_t h = 0; h < num_q_heads; ++h) {
      ropeNormHeadScalar(qkv_t + h * head_dim, cos_row, sin_row, q_norm_weight, head_dim, eps, qo + h * head_dim, qk_norm_before_rope);
    }
    const float* k_in = qkv_t + q_dim;
    const float* v_in = qkv_t + q_dim + kv_dim;
    std::vector<float> k_tmp_vec;
    float k_stack[256];
    float* k_tmp = head_dim <= 256 ? k_stack : (k_tmp_vec.resize(head_dim), k_tmp_vec.data());
    for (std::size_t h = 0; h < num_kv_heads; ++h) {
      ropeNormHeadScalar(k_in + h * head_dim, cos_row, sin_row, k_norm_weight, head_dim, eps, k_tmp, qk_norm_before_rope);
      const std::size_t off = (h * kv_head_stride + wpos) * head_dim;
      f32ToF16Vec(k_tmp, kc + off, head_dim);
      f32ToF16Vec(v_in + h * head_dim, vc + off, head_dim);
    }
  };

  if (M >= 2 && par.run) {
    par.parallelFor(M, run_token);
  } else {
    for (std::size_t t = 0; t < M; ++t) run_token(t);
  }
}

void gqaAttentionGroupF16Prefix(
    const float* q_token,
    const std::uint16_t* prefix_k_head,
    const std::uint16_t* prefix_v_head,
    std::size_t prefix_len,
    const std::uint16_t* suffix_k_head,
    const std::uint16_t* suffix_v_head,
    std::size_t suffix_len,
    std::size_t num_q_in_group,
    std::size_t qh_start,
    std::size_t head_dim,
    float scale,
    float* attn_token) noexcept {
  if (useAvx512Vnni()) {
#ifdef MTRAN_LLM_HAVE_AVX512
    detail::gqaAttentionGroupF16PrefixAvx512(
        q_token, prefix_k_head, prefix_v_head, prefix_len,
        suffix_k_head, suffix_v_head, suffix_len,
        num_q_in_group, qh_start, head_dim, scale, attn_token);
    return;
#endif
  }
  if (useAvxVnni()) {
#ifdef MTRAN_LLM_HAVE_VNNI
    detail::gqaAttentionGroupF16PrefixVnni(
        q_token, prefix_k_head, prefix_v_head, prefix_len,
        suffix_k_head, suffix_v_head, suffix_len,
        num_q_in_group, qh_start, head_dim, scale, attn_token);
    return;
#endif
  }
  if (useAvx2()) {
#ifdef MTRAN_LLM_HAVE_AVX2
    detail::gqaAttentionGroupF16PrefixAvx2(
        q_token, prefix_k_head, prefix_v_head, prefix_len,
        suffix_k_head, suffix_v_head, suffix_len,
        num_q_in_group, qh_start, head_dim, scale, attn_token);
    return;
#endif
  }
  if (useArm64Dotprod()) {
#ifdef MTRAN_LLM_HAVE_ARM64_DOTPROD
    detail::gqaAttentionGroupF16PrefixArm64Fp16(
        q_token, prefix_k_head, prefix_v_head, prefix_len,
        suffix_k_head, suffix_v_head, suffix_len,
        num_q_in_group, qh_start, head_dim, scale, attn_token);
    return;
#endif
  }
  if (useArm64()) {
#ifdef MTRAN_LLM_HAVE_ARM64
    detail::gqaAttentionGroupF16PrefixArm64(
        q_token, prefix_k_head, prefix_v_head, prefix_len,
        suffix_k_head, suffix_v_head, suffix_len,
        num_q_in_group, qh_start, head_dim, scale, attn_token);
    return;
#endif
  }
  std::vector<float> o_buf(num_q_in_group * head_dim, 0.0f);
  std::vector<float> m_arr(num_q_in_group, -1e30f);
  std::vector<float> l_arr(num_q_in_group, 0.0f);
  std::vector<float> kf(head_dim), vf(head_dim);
  auto scan = [&](const std::uint16_t* kb, const std::uint16_t* vb, std::size_t len) {
    for (std::size_t t = 0; t < len; ++t) {
      const std::uint16_t* kt = kb + t * head_dim;
      const std::uint16_t* vt = vb + t * head_dim;
      for (std::size_t d = 0; d < head_dim; ++d) {
        kf[d] = fp16ToFp32Ops(kt[d]);
        vf[d] = fp16ToFp32Ops(vt[d]);
      }
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        const float* qg = q_token + (qh_start + g) * head_dim;
        const float score = dotF32Scalar(qg, kf.data(), head_dim) * scale;
        const float m_new = std::max(m_arr[g], score);
        const float alpha = std::exp(m_arr[g] - m_new);
        const float beta = std::exp(score - m_new);
        l_arr[g] = l_arr[g] * alpha + beta;
        m_arr[g] = m_new;
        float* og = o_buf.data() + g * head_dim;
        for (std::size_t d = 0; d < head_dim; ++d) og[d] = og[d] * alpha + beta * vf[d];
      }
    }
  };
  if (prefix_len > 0 && prefix_k_head && prefix_v_head) scan(prefix_k_head, prefix_v_head, prefix_len);
  if (suffix_len > 0 && suffix_k_head && suffix_v_head) scan(suffix_k_head, suffix_v_head, suffix_len);
  for (std::size_t g = 0; g < num_q_in_group; ++g) {
    const float inv_l = l_arr[g] > 0.0f ? (1.0f / l_arr[g]) : 0.0f;
    float* dst = attn_token + (qh_start + g) * head_dim;
    const float* og = o_buf.data() + g * head_dim;
    for (std::size_t d = 0; d < head_dim; ++d) dst[d] = og[d] * inv_l;
  }
}

void gqaAttentionBatchGroupF16Prefix(
    const float* const* q_tokens,
    const std::size_t* q_valid_suffix_lens,
    std::size_t num_q_tokens,
    const std::uint16_t* prefix_k_head,
    const std::uint16_t* prefix_v_head,
    std::size_t prefix_len,
    const std::uint16_t* suffix_k_head,
    const std::uint16_t* suffix_v_head,
    std::size_t max_suffix_len,
    std::size_t num_q_in_group,
    std::size_t qh_start,
    std::size_t head_dim,
    float scale,
    float* const* attn_tokens) noexcept {
  if (useAvx512Vnni()) {
#ifdef MTRAN_LLM_HAVE_AVX512
    detail::gqaAttentionBatchGroupF16PrefixAvx512(
        q_tokens, q_valid_suffix_lens, num_q_tokens,
        prefix_k_head, prefix_v_head, prefix_len,
        suffix_k_head, suffix_v_head, max_suffix_len,
        num_q_in_group, qh_start, head_dim, scale, attn_tokens);
    return;
#endif
  }
  if (useAvx2()) {
#ifdef MTRAN_LLM_HAVE_AVX2
    detail::gqaAttentionBatchGroupF16PrefixAvx2(
        q_tokens, q_valid_suffix_lens, num_q_tokens,
        prefix_k_head, prefix_v_head, prefix_len,
        suffix_k_head, suffix_v_head, max_suffix_len,
        num_q_in_group, qh_start, head_dim, scale, attn_tokens);
    return;
#endif
  }
  if (useArm64Dotprod()) {
#ifdef MTRAN_LLM_HAVE_ARM64_DOTPROD
    detail::gqaAttentionBatchGroupF16PrefixArm64Fp16(
        q_tokens, q_valid_suffix_lens, num_q_tokens,
        prefix_k_head, prefix_v_head, prefix_len,
        suffix_k_head, suffix_v_head, max_suffix_len,
        num_q_in_group, qh_start, head_dim, scale, attn_tokens);
    return;
#endif
  }
  if (useArm64()) {
#ifdef MTRAN_LLM_HAVE_ARM64
    detail::gqaAttentionBatchGroupF16PrefixArm64(
        q_tokens, q_valid_suffix_lens, num_q_tokens,
        prefix_k_head, prefix_v_head, prefix_len,
        suffix_k_head, suffix_v_head, max_suffix_len,
        num_q_in_group, qh_start, head_dim, scale, attn_tokens);
    return;
#endif
  }
  (void)max_suffix_len;
  for (std::size_t qt = 0; qt < num_q_tokens; ++qt) {
    gqaAttentionGroupF16Prefix(
        q_tokens[qt], prefix_k_head, prefix_v_head, prefix_len,
        suffix_k_head, suffix_v_head, q_valid_suffix_lens[qt],
        num_q_in_group, qh_start, head_dim, scale, attn_tokens[qt]);
  }
}

void gqaAttentionSplitKF16Prefix(
    const float* q_token,
    const std::uint16_t* prefix_k_head,
    const std::uint16_t* prefix_v_head,
    std::size_t prefix_len,
    const std::uint16_t* suffix_k_head,
    const std::uint16_t* suffix_v_head,
    std::size_t suffix_len,
    std::size_t pos_begin,
    std::size_t pos_end,
    std::size_t num_q_in_group,
    std::size_t qh_start,
    std::size_t head_dim,
    float scale,
    float* partial_o,
    float* partial_m,
    float* partial_l) noexcept {
  if (useAvx512Vnni()) {
#ifdef MTRAN_LLM_HAVE_AVX512
    detail::gqaAttentionSplitKF16PrefixAvx512(
        q_token, prefix_k_head, prefix_v_head, prefix_len,
        suffix_k_head, suffix_v_head, suffix_len, pos_begin, pos_end,
        num_q_in_group, qh_start, head_dim, scale, partial_o, partial_m, partial_l);
    return;
#endif
  }
  if (useAvxVnni()) {
#ifdef MTRAN_LLM_HAVE_VNNI
    detail::gqaAttentionSplitKF16PrefixVnni(
        q_token, prefix_k_head, prefix_v_head, prefix_len,
        suffix_k_head, suffix_v_head, suffix_len, pos_begin, pos_end,
        num_q_in_group, qh_start, head_dim, scale, partial_o, partial_m, partial_l);
    return;
#endif
  }
  if (useAvx2()) {
#ifdef MTRAN_LLM_HAVE_AVX2
    detail::gqaAttentionSplitKF16PrefixAvx2(
        q_token, prefix_k_head, prefix_v_head, prefix_len,
        suffix_k_head, suffix_v_head, suffix_len, pos_begin, pos_end,
        num_q_in_group, qh_start, head_dim, scale, partial_o, partial_m, partial_l);
    return;
#endif
  }
  if (useArm64Dotprod()) {
#ifdef MTRAN_LLM_HAVE_ARM64_DOTPROD
    detail::gqaAttentionSplitKF16PrefixArm64Fp16(
        q_token, prefix_k_head, prefix_v_head, prefix_len,
        suffix_k_head, suffix_v_head, suffix_len, pos_begin, pos_end,
        num_q_in_group, qh_start, head_dim, scale, partial_o, partial_m, partial_l);
    return;
#endif
  }
  if (useArm64()) {
#ifdef MTRAN_LLM_HAVE_ARM64
    detail::gqaAttentionSplitKF16PrefixArm64(
        q_token, prefix_k_head, prefix_v_head, prefix_len,
        suffix_k_head, suffix_v_head, suffix_len, pos_begin, pos_end,
        num_q_in_group, qh_start, head_dim, scale, partial_o, partial_m, partial_l);
    return;
#endif
  }
  for (std::size_t g = 0; g < num_q_in_group; ++g) {
    partial_m[g] = -1e30f;
    partial_l[g] = 0.0f;
    std::memset(partial_o + g * head_dim, 0, head_dim * sizeof(float));
  }
  std::vector<float> kf(head_dim), vf(head_dim);
  for (std::size_t pos = pos_begin; pos < pos_end; ++pos) {
    const bool is_pre = pos < prefix_len;
    const std::size_t t = is_pre ? pos : (pos - prefix_len);
    if (!is_pre && t >= suffix_len) break;
    const std::uint16_t* kt = (is_pre ? prefix_k_head : suffix_k_head) + t * head_dim;
    const std::uint16_t* vt = (is_pre ? prefix_v_head : suffix_v_head) + t * head_dim;
    for (std::size_t d = 0; d < head_dim; ++d) {
      kf[d] = fp16ToFp32Ops(kt[d]);
      vf[d] = fp16ToFp32Ops(vt[d]);
    }
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      const float* qg = q_token + (qh_start + g) * head_dim;
      const float score = dotF32Scalar(qg, kf.data(), head_dim) * scale;
      const float m_new = std::max(partial_m[g], score);
      const float alpha = std::exp(partial_m[g] - m_new);
      const float beta = std::exp(score - m_new);
      partial_l[g] = partial_l[g] * alpha + beta;
      partial_m[g] = m_new;
      float* og = partial_o + g * head_dim;
      for (std::size_t d = 0; d < head_dim; ++d) og[d] = og[d] * alpha + beta * vf[d];
    }
  }
}

void gqaAttentionMergeSplitsF16(
    const float* partial_o,
    const float* partial_m,
    const float* partial_l,
    std::size_t num_splits,
    std::size_t num_q_in_group,
    std::size_t qh_start,
    std::size_t head_dim,
    float* attn_token) noexcept {
  for (std::size_t g = 0; g < num_q_in_group; ++g) {
    float max_m = -std::numeric_limits<float>::infinity();
    for (std::size_t s = 0; s < num_splits; ++s) {
      if (partial_l[s * num_q_in_group + g] > 0.0f) {
        max_m = std::max(max_m, partial_m[s * num_q_in_group + g]);
      }
    }
    float* dst = attn_token + (qh_start + g) * head_dim;
    std::memset(dst, 0, head_dim * sizeof(float));
    if (!std::isfinite(max_m)) continue;
    float sum_l = 0.0f;
    for (std::size_t s = 0; s < num_splits; ++s) {
      const float ls = partial_l[s * num_q_in_group + g];
      if (ls <= 0.0f) continue;
      const float w = std::exp(partial_m[s * num_q_in_group + g] - max_m);
      sum_l += ls * w;
      const float* po = partial_o + (s * num_q_in_group + g) * head_dim;
      vecAccumScaled(dst, po, w, head_dim);
    }
    if (sum_l > 0.0f) {
      const float inv = 1.0f / sum_l;
      for (std::size_t d = 0; d < head_dim; ++d) dst[d] *= inv;
    }
  }
}

void vecAccumScaled(float* dst, const float* src, float w, std::size_t n) noexcept {
  if (useAvx512Vnni()) {
#ifdef MTRAN_LLM_HAVE_AVX512
    detail::vecAccumScaledAvx512(dst, src, w, n);
    return;
#endif
  }
  if (useAvx2()) {
#ifdef MTRAN_LLM_HAVE_AVX2
    detail::vecAccumScaledAvx2(dst, src, w, n);
    return;
#endif
  }
  if (useArm64()) {
#ifdef MTRAN_LLM_HAVE_ARM64
    detail::vecAccumScaledArm64(dst, src, w, n);
    return;
#endif
  }
  for (std::size_t i = 0; i < n; ++i) dst[i] += w * src[i];
}

// --- Q3_Block64 + N8K16 + N16K8 / N16K16 + INT8 KV Implementations ---

void skipRmsNormQuantizeBlock64Mod4(
    float* residual,
    const float* branch_out,
    const float* w,
    std::size_t H,
    float eps,
    float* normed_out,
    std::int8_t* x_q_m4,
    float* x_scales,
    std::int32_t* x_sums2) noexcept {
  if (useAvx512Vnni()) {
#ifdef MTRAN_LLM_HAVE_AVX512
    detail::skipRmsNormQuantizeBlock64Mod4Avx512(
        residual, branch_out, w, H, eps, normed_out, x_q_m4, x_scales, x_sums2);
    return;
#endif
  }
  if (useAvx2()) {
#ifdef MTRAN_LLM_HAVE_AVX2
    detail::skipRmsNormQuantizeBlock64Mod4Avx2(
        residual, branch_out, w, H, eps, normed_out, x_q_m4, x_scales, x_sums2);
    return;
#endif
  }
  skipRmsNormRow(residual, branch_out, w, H, eps, normed_out);
  quantizeRowBlock64Mod4(normed_out, H, x_q_m4, x_scales, x_sums2);
}

namespace {

void matmulQ3Block64RangeScalar(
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
  const std::size_t row_qbytes = nb * 24;
  const auto* s16 = static_cast<const std::uint16_t*>(w_scales);
  const auto* s32 = static_cast<const float*>(w_scales);
  for (std::size_t r = row_begin; r < row_end; ++r) {
    const std::uint8_t* wq = w_q3 + r * row_qbytes;
    const std::size_t sb = r * nb;
    const float bval = bias ? bias[r] : 0.0f;
    for (std::size_t m = 0; m < M; ++m) {
      const std::int8_t* xq = x_q_m4 + m * K;
      const float* xs = x_scales + m * nb;
      const std::int32_t* xsum2 = x_sums2 + m * nb;
      float acc = 0.0f;
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* qp = wq + b * 24;
        const std::int8_t* xb = xq + b * 64;
        std::uint16_t hi[4];
        std::memcpy(hi, qp + 16, 8);
        std::int32_t dot = 0;
        for (std::size_t j = 0; j < 16; ++j) {
          const std::uint8_t lo = qp[j];
          const std::int32_t w0 = static_cast<std::int32_t>((lo & 0x03u) | (((hi[0] >> j) & 1u) << 2));
          const std::int32_t w1 = static_cast<std::int32_t>(((lo >> 2) & 0x03u) | (((hi[1] >> j) & 1u) << 2));
          const std::int32_t w2 = static_cast<std::int32_t>(((lo >> 4) & 0x03u) | (((hi[2] >> j) & 1u) << 2));
          const std::int32_t w3 = static_cast<std::int32_t>(((lo >> 6) & 0x03u) | (((hi[3] >> j) & 1u) << 2));
          dot += w0 * xb[j] + w1 * xb[16 + j] + w2 * xb[32 + j] + w3 * xb[48 + j];
        }
        dot -= xsum2[b] * 2;
        const float ws = fp16_scales ? fp16ToFp32Ops(s16[sb + b]) : s32[sb + b];
        acc += static_cast<float>(dot) * (xs[b] * ws);
      }
      const float val = acc + bval;
      float& dst = out[m * out_stride + r];
      if (accum) dst += accum_weight * val;
      else dst = val;
    }
  }
}

}  // namespace

void matmulQ3Block64Range(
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
  if (M == 0 || row_begin >= row_end) return;
  if (useAvx512Vnni()) {
#ifdef MTRAN_LLM_HAVE_AVX512
    detail::matmulQ3Block64RangeAvx512(
        x_q_m4, x_scales, x_sums2, M, K, w_q3, w_scales, fp16_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  if (useAvxVnni()) {
#ifdef MTRAN_LLM_HAVE_VNNI
    detail::matmulQ3Block64RangeVnni(
        x_q_m4, x_scales, x_sums2, M, K, w_q3, w_scales, fp16_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  if (useAvx2()) {
#ifdef MTRAN_LLM_HAVE_AVX2
    detail::matmulQ3Block64RangeAvx2(
        x_q_m4, x_scales, x_sums2, M, K, w_q3, w_scales, fp16_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  if (M >= 2 && useArm64I8mm()) {
#ifdef MTRAN_LLM_HAVE_ARM64_I8MM
    detail::matmulQ3Block64RangeArm64I8mm(
        x_q_m4, x_scales, x_sums2, M, K, w_q3, w_scales, fp16_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  if (useArm64Dotprod()) {
#ifdef MTRAN_LLM_HAVE_ARM64_DOTPROD
    detail::matmulQ3Block64RangeArm64Dotprod(
        x_q_m4, x_scales, x_sums2, M, K, w_q3, w_scales, fp16_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  if (useArm64()) {
#ifdef MTRAN_LLM_HAVE_ARM64
    detail::matmulQ3Block64RangeArm64(
        x_q_m4, x_scales, x_sums2, M, K, w_q3, w_scales, fp16_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  matmulQ3Block64RangeScalar(
      x_q_m4, x_scales, x_sums2, M, K, w_q3, w_scales, fp16_scales, bias,
      row_begin, row_end, out, out_stride, accum_weight, accum);
}

void packQ3Block64ToN8K16(
    const std::uint8_t* w_q3,
    const void* w_scales,
    bool fp16_scales,
    std::size_t N,
    std::size_t K,
    std::vector<std::uint8_t>& out_q3,
    std::vector<std::uint16_t>& out_scales_f16) {
  const std::size_t nb = K / 64;
  const std::size_t panels = (N + 7) / 8;
  // 192B per [8 rows, 64 K]: 128B lo2 (g=0..3 x 32B) + 64B hi1 (g=0..3 x 4 x uint32_t).
  // Neutral padded weight value = 4 -> lo2 = 0x00, hi1 = 0xFF (bit=1 -> value 4).
  out_q3.assign(panels * nb * 192, 0);
  out_scales_f16.assign(panels * nb * 8, 0);
  const std::size_t row_qbytes = nb * 24;
  const auto* s16 = static_cast<const std::uint16_t*>(w_scales);
  const auto* s32 = static_cast<const float*>(w_scales);

  for (std::size_t pn = 0; pn < panels; ++pn) {
    for (std::size_t r_off = 0; r_off < 8; ++r_off) {
      const std::size_t r = pn * 8 + r_off;
      for (std::size_t b = 0; b < nb; ++b) {
        std::uint8_t* dst_blk = out_q3.data() + (pn * nb + b) * 192;
        std::uint8_t* dst_hi = dst_blk + 128;
        if (r >= N) {
          for (std::size_t g = 0; g < 4; ++g) {
            for (std::size_t lane = 0; lane < 4; ++lane) {
              std::uint32_t m = 0;
              std::memcpy(&m, dst_hi + g * 16 + lane * 4, 4);
              m |= (0xFu << (r_off * 4));
              std::memcpy(dst_hi + g * 16 + lane * 4, &m, 4);
            }
          }
          continue;
        }
        const std::uint8_t* sb_q = w_q3 + r * row_qbytes + b * 24;
        std::uint16_t row_hi[4];
        std::memcpy(row_hi, sb_q + 16, 8);
        for (std::size_t g = 0; g < 4; ++g) {
          std::memcpy(dst_blk + g * 32 + r_off * 4, sb_q + g * 4, 4);
          for (std::size_t lane = 0; lane < 4; ++lane) {
            const std::uint32_t nib = static_cast<std::uint32_t>((row_hi[lane] >> (g * 4)) & 0x0Fu);
            std::uint32_t m = 0;
            std::memcpy(&m, dst_hi + g * 16 + lane * 4, 4);
            m |= (nib << (r_off * 4));
            std::memcpy(dst_hi + g * 16 + lane * 4, &m, 4);
          }
        }
        const std::uint16_t sc16 = fp16_scales ? s16[r * nb + b] : fp32ToFp16Ops(s32[r * nb + b]);
        out_scales_f16[(pn * nb + b) * 8 + r_off] = sc16;
      }
    }
  }
}

void matmulQ3N8K16Range(
    const std::int8_t* x_q_m4,
    const float* x_scales,
    const std::int32_t* x_sums2,
    std::size_t M,
    std::size_t K,
    const std::uint8_t* w_n8k16,
    const std::uint16_t* w_scales_t,
    const float* bias,
    std::size_t row_begin,
    std::size_t row_end,
    float* out,
    std::size_t out_stride,
    float accum_weight,
    bool accum) noexcept {
  if (M == 0 || row_begin >= row_end) return;
  if (useAvx512Vnni() && (row_begin % 8) == 0) {
#ifdef MTRAN_LLM_HAVE_AVX512
    detail::matmulQ3N8K16RangeAvx512(
        x_q_m4, x_scales, x_sums2, M, K, w_n8k16, w_scales_t, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  if (useAvxVnni() && (row_begin % 8) == 0) {
#ifdef MTRAN_LLM_HAVE_VNNI
    detail::matmulQ3N8K16RangeVnni(
        x_q_m4, x_scales, x_sums2, M, K, w_n8k16, w_scales_t, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  const std::size_t nb = K / 64;
  std::size_t r = row_begin;
  if (useArm64()) {
    const std::size_t aligned = std::min(row_end, (row_begin + 7) & ~std::size_t(7));
    for (; r < aligned; ++r) {
      const std::size_t pn = r / 8;
      const std::size_t r_off = r % 8;
      const float bval = bias ? bias[r] : 0.0f;
      for (std::size_t m = 0; m < M; ++m) {
        const std::int8_t* xq = x_q_m4 + m * K;
        const float* xs = x_scales + m * nb;
        const std::int32_t* xsum = x_sums2 + m * nb;
        float acc = 0.0f;
        for (std::size_t b = 0; b < nb; ++b) {
          const std::uint8_t* blk = w_n8k16 + (pn * nb + b) * 192;
          const std::uint8_t* hi_blk = blk + 128;
          const std::int8_t* xb = xq + b * 64;
          std::int32_t dot = 0;
          for (std::size_t g = 0; g < 4; ++g) {
            const std::uint8_t* gp = blk + g * 32 + r_off * 4;
            std::uint32_t hw[4];
            std::memcpy(hw, hi_blk + g * 16, sizeof(hw));
            for (std::size_t t = 0; t < 4; ++t) {
              const std::uint8_t p = gp[t];
              const std::size_t j = g * 4 + t;
              const std::size_t bit = r_off * 4 + t;
              const std::int32_t q0 = static_cast<std::int32_t>(p & 0x03u) | static_cast<std::int32_t>(((hw[0] >> bit) & 1u) << 2);
              const std::int32_t q1 = static_cast<std::int32_t>((p >> 2) & 0x03u) | static_cast<std::int32_t>(((hw[1] >> bit) & 1u) << 2);
              const std::int32_t q2 = static_cast<std::int32_t>((p >> 4) & 0x03u) | static_cast<std::int32_t>(((hw[2] >> bit) & 1u) << 2);
              const std::int32_t q3 = static_cast<std::int32_t>(p >> 6) | static_cast<std::int32_t>(((hw[3] >> bit) & 1u) << 2);
              dot += q0 * static_cast<std::int32_t>(xb[j]) +
                     q1 * static_cast<std::int32_t>(xb[16 + j]) +
                     q2 * static_cast<std::int32_t>(xb[32 + j]) +
                     q3 * static_cast<std::int32_t>(xb[48 + j]);
            }
          }
          dot -= 2 * xsum[b];
          const float ws = fp16ToFp32Ops(w_scales_t[(pn * nb + b) * 8 + r_off]);
          acc += static_cast<float>(dot) * (xs[b] * ws);
        }
        const float val = acc + bval;
        float& dst = out[m * out_stride + r];
        if (accum) dst += accum_weight * val;
        else dst = val;
      }
    }
    if (r >= row_end) return;
    if (M >= 2 && useArm64I8mm()) {
#ifdef MTRAN_LLM_HAVE_ARM64_I8MM
      detail::matmulQ3N8K16RangeArm64I8mm(
          x_q_m4, x_scales, x_sums2, M, K, w_n8k16, w_scales_t, bias,
          r, row_end, out, out_stride, accum_weight, accum);
      return;
#endif
    }
    if (useArm64Dotprod()) {
#ifdef MTRAN_LLM_HAVE_ARM64_DOTPROD
      detail::matmulQ3N8K16RangeArm64Dotprod(
          x_q_m4, x_scales, x_sums2, M, K, w_n8k16, w_scales_t, bias,
          r, row_end, out, out_stride, accum_weight, accum);
      return;
#endif
    }
#ifdef MTRAN_LLM_HAVE_ARM64
    detail::matmulQ3N8K16RangeArm64(
        x_q_m4, x_scales, x_sums2, M, K, w_n8k16, w_scales_t, bias,
        r, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  for (; r < row_end; ++r) {
    const std::size_t pn = r / 8;
    const std::size_t r_off = r % 8;
    const float bval = bias ? bias[r] : 0.0f;
    for (std::size_t m = 0; m < M; ++m) {
      const std::int8_t* xq = x_q_m4 + m * K;
      const float* xs = x_scales + m * nb;
      const std::int32_t* xsum2 = x_sums2 + m * nb;
      float acc = 0.0f;
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = w_n8k16 + (pn * nb + b) * 192;
        const std::uint8_t* hi = blk + 128;
        const std::int8_t* xb = xq + b * 64;
        std::int32_t dot = 0;
        for (std::size_t g = 0; g < 4; ++g) {
          const std::uint8_t* gp = blk + g * 32 + r_off * 4;
          std::uint32_t h[4];
          for (std::size_t lane = 0; lane < 4; ++lane) {
            std::uint32_t m_hi = 0;
            std::memcpy(&m_hi, hi + g * 16 + lane * 4, 4);
            h[lane] = (m_hi >> (r_off * 4)) & 0x0Fu;
          }
          for (std::size_t t = 0; t < 4; ++t) {
            const std::uint8_t p = gp[t];
            const std::size_t j = g * 4 + t;
            const std::int32_t w0 = static_cast<std::int32_t>((p & 0x03u) | (((h[0] >> t) & 1u) << 2));
            const std::int32_t w1 = static_cast<std::int32_t>(((p >> 2) & 0x03u) | (((h[1] >> t) & 1u) << 2));
            const std::int32_t w2 = static_cast<std::int32_t>(((p >> 4) & 0x03u) | (((h[2] >> t) & 1u) << 2));
            const std::int32_t w3 = static_cast<std::int32_t>(((p >> 6) & 0x03u) | (((h[3] >> t) & 1u) << 2));
            dot += w0 * xb[j] + w1 * xb[16 + j] + w2 * xb[32 + j] + w3 * xb[48 + j];
          }
        }
        dot -= xsum2[b] * 2;
        const float ws = fp16ToFp32Ops(w_scales_t[(pn * nb + b) * 8 + r_off]);
        acc += static_cast<float>(dot) * (xs[b] * ws);
      }
      const float val = acc + bval;
      float& dst = out[m * out_stride + r];
      if (accum) dst += accum_weight * val;
      else dst = val;
    }
  }
}

void packQ4Block64ToN16K8Eo(
    const std::uint8_t* w_q4,
    const void* w_scales,
    bool fp16_scales,
    std::size_t N,
    std::size_t K,
    std::vector<std::uint8_t>& out_q4,
    std::vector<std::uint16_t>& out_scales_f16) {
  const std::size_t nb = K / 64;
  const std::size_t panels = (N + 15) / 16;
  out_q4.assign(panels * nb * 512, 0x88u);
  out_scales_f16.assign(panels * nb * 16, 0);
  const std::size_t row_qbytes = nb * 32;
  const auto* s16 = static_cast<const std::uint16_t*>(w_scales);
  const auto* s32 = static_cast<const float*>(w_scales);

  for (std::size_t pn = 0; pn < panels; ++pn) {
    for (std::size_t r_off = 0; r_off < 16; ++r_off) {
      const std::size_t r = pn * 16 + r_off;
      if (r >= N) break;
      const std::uint8_t* src_q = w_q4 + r * row_qbytes;
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* sb_q = src_q + b * 32;
        std::uint8_t* dst_blk = out_q4.data() + (pn * nb + b) * 512;
        for (std::size_t g = 0; g < 8; ++g) {
          std::memcpy(dst_blk + g * 64 + r_off * 4, sb_q + g * 4, 4);
        }
        const std::uint16_t sc16 = fp16_scales ? s16[r * nb + b] : fp32ToFp16Ops(s32[r * nb + b]);
        out_scales_f16[(pn * nb + b) * 16 + r_off] = sc16;
      }
    }
  }
}

void packQ4ShortlistToN16K8Eo(
    const std::uint8_t* w_q4,
    const float* w_scales,
    const std::int32_t* shortlist_ids,
    std::size_t count,
    std::size_t K,
    std::vector<std::uint8_t>& out_q4,
    std::vector<std::uint16_t>& out_scales_f16) {
  const std::size_t nb = K / 64;
  const std::size_t panels = (count + 15) / 16;
  out_q4.assign(panels * nb * 512, 0x88u);
  out_scales_f16.assign(panels * nb * 16, 0);
  const std::size_t row_qbytes = nb * 32;

  for (std::size_t pn = 0; pn < panels; ++pn) {
    for (std::size_t r_off = 0; r_off < 16; ++r_off) {
      const std::size_t idx = pn * 16 + r_off;
      if (idx >= count) break;
      const std::size_t v = shortlist_ids ? static_cast<std::size_t>(shortlist_ids[idx]) : idx;
      const std::uint8_t* src_q = w_q4 + v * row_qbytes;
      const float* src_s = w_scales + v * nb;
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* sb_q = src_q + b * 32;
        std::uint8_t* dst_blk = out_q4.data() + (pn * nb + b) * 512;
        for (std::size_t g = 0; g < 8; ++g) {
          std::memcpy(dst_blk + g * 64 + r_off * 4, sb_q + g * 4, 4);
        }
        out_scales_f16[(pn * nb + b) * 16 + r_off] = fp32ToFp16Ops(src_s[b]);
      }
    }
  }
}

void matmulQ4N16K8Range(
    const std::int8_t* x_q_eo,
    const float* x_scales,
    const std::int32_t* x_sums8,
    std::size_t M,
    std::size_t K,
    const std::uint8_t* w_n16k8,
    const std::uint16_t* w_scales_t,
    const float* bias,
    std::size_t row_begin,
    std::size_t row_end,
    float* out,
    std::size_t out_stride,
    float accum_weight,
    bool accum) noexcept {
  if (M == 0 || row_begin >= row_end) return;
  if (useAvx512Vnni() && (row_begin % 16) == 0) {
#ifdef MTRAN_LLM_HAVE_AVX512
    detail::matmulQ4N16K8RangeAvx512(
        x_q_eo, x_scales, x_sums8, M, K, w_n16k8, w_scales_t, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  const std::size_t nb = K / 64;
  for (std::size_t r = row_begin; r < row_end; ++r) {
    const std::size_t pn = r / 16;
    const std::size_t r_off = r % 16;
    const float bval = bias ? bias[r] : 0.0f;
    for (std::size_t m = 0; m < M; ++m) {
      const std::int8_t* xq = x_q_eo + m * K;
      const float* xs = x_scales + m * nb;
      const std::int32_t* xsum = x_sums8 + m * nb;
      float acc = 0.0f;
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = w_n16k8 + (pn * nb + b) * 512;
        const std::int8_t* xe = xq + b * 64;
        const std::int8_t* xo = xe + 32;
        std::int32_t dot = 0;
        for (std::size_t g = 0; g < 8; ++g) {
          const std::uint8_t* gp = blk + g * 64 + r_off * 4;
          for (std::size_t t = 0; t < 4; ++t) {
            const std::uint8_t p = gp[t];
            dot += static_cast<std::int32_t>(p & 0x0Fu) * static_cast<std::int32_t>(xe[g * 4 + t]) +
                   static_cast<std::int32_t>(p >> 4) * static_cast<std::int32_t>(xo[g * 4 + t]);
          }
        }
        dot -= xsum[b];
        const float ws = fp16ToFp32Ops(w_scales_t[(pn * nb + b) * 16 + r_off]);
        acc += static_cast<float>(dot) * (xs[b] * ws);
      }
      const float val = acc + bval;
      float& dst = out[m * out_stride + r];
      if (accum) dst += accum_weight * val;
      else dst = val;
    }
  }
}

void shortlistLmHeadN16K8Quantized(
    const float* const* row_fp32,
    const std::int8_t* const* row_q_eo,
    const float* const* row_scales,
    const std::int32_t* const* row_sums8,
    const std::uint64_t* const* row_pen_bits,
    const std::int32_t* const* row_extra_pen,
    const std::size_t* row_extra_pen_count,
    std::size_t num_rows,
    const std::uint8_t* lm_q4,
    const float* lm_scales,
    const std::uint8_t* w_n16k8,
    const std::uint16_t* w_scales_t,
    std::size_t H,
    std::size_t V,
    const std::int32_t* shortlist_ids,
    std::size_t N_short,
    float repetition_penalty,
    std::int32_t* out_next_tokens,
    const ParallelInvoker& par,
    const std::int32_t* target_draft_ids,
    float* out_max_logits,
    float* out_target_logits,
    float* out_max_probs) {
  const std::size_t count = N_short > 0 ? N_short : V;
  if (!useAvx512Vnni()) {
    (void)w_n16k8;
    (void)w_scales_t;
    shortlistLmHeadQ4Quantized(
        row_fp32, row_q_eo, row_scales, row_sums8, row_pen_bits, row_extra_pen, row_extra_pen_count,
        num_rows, lm_q4, lm_scales, H, V, shortlist_ids, N_short, repetition_penalty,
        out_next_tokens, par, target_draft_ids, out_max_logits, out_target_logits, out_max_probs);
    return;
  }
  shortlistLmHeadQuantizedCore(
      row_fp32, row_q_eo, row_scales, row_sums8, row_pen_bits, row_extra_pen, row_extra_pen_count,
      num_rows, lm_q4, lm_scales, H, V, shortlist_ids, count, repetition_penalty,
      out_next_tokens, par, target_draft_ids, out_max_logits, out_target_logits, out_max_probs,
      [&](const std::int8_t* const* xq, const float* const* xs, const std::int32_t* const* xsum,
          std::size_t K_tile, std::size_t begin, std::size_t end, float* logits, std::size_t out_stride) {
#ifdef MTRAN_LLM_HAVE_AVX512
        detail::lmHeadN16K8ScoreTileAvx512(
            xq, xs, xsum, K_tile, H, w_n16k8, w_scales_t, begin, end, logits, out_stride);
#else
        (void)xq; (void)xs; (void)xsum; (void)K_tile; (void)begin; (void)end; (void)logits; (void)out_stride;
#endif
      });
}

void packQ2Block64ToN16K16(
    const std::uint8_t* w_q2,
    const void* w_scales,
    bool fp16_scales,
    std::size_t N,
    std::size_t K,
    std::vector<std::uint8_t>& out_q2,
    std::vector<std::uint16_t>& out_scales_f16) {
  const std::size_t nb = K / 64;
  const std::size_t panels = (N + 15) / 16;
  out_q2.assign(panels * nb * 256, 0xAAu);
  out_scales_f16.assign(panels * nb * 16, 0);
  const std::size_t row_qbytes = nb * 16;
  const auto* s16 = static_cast<const std::uint16_t*>(w_scales);
  const auto* s32 = static_cast<const float*>(w_scales);

  for (std::size_t pn = 0; pn < panels; ++pn) {
    for (std::size_t r_off = 0; r_off < 16; ++r_off) {
      const std::size_t r = pn * 16 + r_off;
      if (r >= N) break;
      const std::uint8_t* src_q = w_q2 + r * row_qbytes;
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* sb_q = src_q + b * 16;
        std::uint8_t* dst_blk = out_q2.data() + (pn * nb + b) * 256;
        for (std::size_t g = 0; g < 4; ++g) {
          std::memcpy(dst_blk + g * 64 + r_off * 4, sb_q + g * 4, 4);
        }
        const std::uint16_t sc16 = fp16_scales ? s16[r * nb + b] : fp32ToFp16Ops(s32[r * nb + b]);
        out_scales_f16[(pn * nb + b) * 16 + r_off] = sc16;
      }
    }
  }
}

void matmulQ2N16K16Range(
    const std::int8_t* x_q_m4,
    const float* x_scales,
    const std::int32_t* x_sums2,
    std::size_t M,
    std::size_t K,
    const std::uint8_t* w_n16k16,
    const std::uint16_t* w_scales_t,
    const float* bias,
    std::size_t row_begin,
    std::size_t row_end,
    float* out,
    std::size_t out_stride,
    float accum_weight,
    bool accum) noexcept {
  if (M == 0 || row_begin >= row_end) return;
  if (useAvx512Vnni() && (row_begin % 16) == 0) {
#ifdef MTRAN_LLM_HAVE_AVX512
    detail::matmulQ2N16K16RangeAvx512(
        x_q_m4, x_scales, x_sums2, M, K, w_n16k16, w_scales_t, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  const std::size_t nb = K / 64;
  for (std::size_t r = row_begin; r < row_end; ++r) {
    const std::size_t pn = r / 16;
    const std::size_t r_off = r % 16;
    const float bval = bias ? bias[r] : 0.0f;
    for (std::size_t m = 0; m < M; ++m) {
      const std::int8_t* xq = x_q_m4 + m * K;
      const float* xs = x_scales + m * nb;
      const std::int32_t* xsum = x_sums2 + m * nb;
      float acc = 0.0f;
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = w_n16k16 + (pn * nb + b) * 256;
        const std::int8_t* xb = xq + b * 64;
        std::int32_t dot = 0;
        for (std::size_t g = 0; g < 4; ++g) {
          const std::uint8_t* gp = blk + g * 64 + r_off * 4;
          for (std::size_t t = 0; t < 4; ++t) {
            const std::uint8_t p = gp[t];
            const std::size_t j = g * 4 + t;
            dot += static_cast<std::int32_t>(p & 0x03u) * static_cast<std::int32_t>(xb[j]) +
                   static_cast<std::int32_t>((p >> 2) & 0x03u) * static_cast<std::int32_t>(xb[16 + j]) +
                   static_cast<std::int32_t>((p >> 4) & 0x03u) * static_cast<std::int32_t>(xb[32 + j]) +
                   static_cast<std::int32_t>((p >> 6) & 0x03u) * static_cast<std::int32_t>(xb[48 + j]);
          }
        }
        dot -= xsum[b];
        const float ws = fp16ToFp32Ops(w_scales_t[(pn * nb + b) * 16 + r_off]);
        acc += static_cast<float>(dot) * (xs[b] * ws);
      }
      const float val = acc + bval;
      float& dst = out[m * out_stride + r];
      if (accum) dst += accum_weight * val;
      else dst = val;
    }
  }
}

void packQ3Block64ToN16K16(
    const std::uint8_t* w_q3,
    const void* w_scales,
    bool fp16_scales,
    std::size_t N,
    std::size_t K,
    std::vector<std::uint8_t>& out_q3,
    std::vector<std::uint16_t>& out_scales_f16) {
  const std::size_t nb = K / 64;
  const std::size_t panels = (N + 15) / 16;
  // 384B per [16 rows, 64 K]: 256B lo2 (g=0..3 x 64B) + 128B hi1 (g=0..3 x 4 x uint64_t).
  out_q3.assign(panels * nb * 384, 0);
  out_scales_f16.assign(panels * nb * 16, 0);
  const std::size_t row_qbytes = nb * 24;
  const auto* s16 = static_cast<const std::uint16_t*>(w_scales);
  const auto* s32 = static_cast<const float*>(w_scales);

  for (std::size_t pn = 0; pn < panels; ++pn) {
    for (std::size_t r_off = 0; r_off < 16; ++r_off) {
      const std::size_t r = pn * 16 + r_off;
      for (std::size_t b = 0; b < nb; ++b) {
        std::uint8_t* dst_blk = out_q3.data() + (pn * nb + b) * 384;
        std::uint8_t* dst_hi = dst_blk + 256;
        if (r >= N) {
          for (std::size_t g = 0; g < 4; ++g) {
            for (std::size_t lane = 0; lane < 4; ++lane) {
              std::uint64_t m = 0;
              std::memcpy(&m, dst_hi + g * 32 + lane * 8, 8);
              m |= (std::uint64_t{0xFu} << (r_off * 4));
              std::memcpy(dst_hi + g * 32 + lane * 8, &m, 8);
            }
          }
          continue;
        }
        const std::uint8_t* sb_q = w_q3 + r * row_qbytes + b * 24;
        std::uint16_t row_hi[4];
        std::memcpy(row_hi, sb_q + 16, 8);
        for (std::size_t g = 0; g < 4; ++g) {
          std::memcpy(dst_blk + g * 64 + r_off * 4, sb_q + g * 4, 4);
          for (std::size_t lane = 0; lane < 4; ++lane) {
            const std::uint64_t nib = static_cast<std::uint64_t>((row_hi[lane] >> (g * 4)) & 0x0Fu);
            std::uint64_t m = 0;
            std::memcpy(&m, dst_hi + g * 32 + lane * 8, 8);
            m |= (nib << (r_off * 4));
            std::memcpy(dst_hi + g * 32 + lane * 8, &m, 8);
          }
        }
        const std::uint16_t sc16 = fp16_scales ? s16[r * nb + b] : fp32ToFp16Ops(s32[r * nb + b]);
        out_scales_f16[(pn * nb + b) * 16 + r_off] = sc16;
      }
    }
  }
}

void matmulQ3N16K16Range(
    const std::int8_t* x_q_m4,
    const float* x_scales,
    const std::int32_t* x_sums2,
    std::size_t M,
    std::size_t K,
    const std::uint8_t* w_n16k16,
    const std::uint16_t* w_scales_t,
    const float* bias,
    std::size_t row_begin,
    std::size_t row_end,
    float* out,
    std::size_t out_stride,
    float accum_weight,
    bool accum) noexcept {
  if (M == 0 || row_begin >= row_end) return;
  if (useAvx512Vnni() && (row_begin % 16) == 0) {
#ifdef MTRAN_LLM_HAVE_AVX512
    detail::matmulQ3N16K16RangeAvx512(
        x_q_m4, x_scales, x_sums2, M, K, w_n16k16, w_scales_t, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
#endif
  }
  const std::size_t nb = K / 64;
  for (std::size_t r = row_begin; r < row_end; ++r) {
    const std::size_t pn = r / 16;
    const std::size_t r_off = r % 16;
    const float bval = bias ? bias[r] : 0.0f;
    for (std::size_t m = 0; m < M; ++m) {
      const std::int8_t* xq = x_q_m4 + m * K;
      const float* xs = x_scales + m * nb;
      const std::int32_t* xsum2 = x_sums2 + m * nb;
      float acc = 0.0f;
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = w_n16k16 + (pn * nb + b) * 384;
        const std::uint8_t* hi = blk + 256;
        const std::int8_t* xb = xq + b * 64;
        std::int32_t dot = 0;
        for (std::size_t g = 0; g < 4; ++g) {
          const std::uint8_t* gp = blk + g * 64 + r_off * 4;
          std::uint32_t h[4];
          for (std::size_t lane = 0; lane < 4; ++lane) {
            std::uint64_t m_hi = 0;
            std::memcpy(&m_hi, hi + g * 32 + lane * 8, 8);
            h[lane] = static_cast<std::uint32_t>((m_hi >> (r_off * 4)) & 0x0Fu);
          }
          for (std::size_t t = 0; t < 4; ++t) {
            const std::uint8_t p = gp[t];
            const std::size_t j = g * 4 + t;
            const std::int32_t w0 = static_cast<std::int32_t>((p & 0x03u) | (((h[0] >> t) & 1u) << 2));
            const std::int32_t w1 = static_cast<std::int32_t>(((p >> 2) & 0x03u) | (((h[1] >> t) & 1u) << 2));
            const std::int32_t w2 = static_cast<std::int32_t>(((p >> 4) & 0x03u) | (((h[2] >> t) & 1u) << 2));
            const std::int32_t w3 = static_cast<std::int32_t>(((p >> 6) & 0x03u) | (((h[3] >> t) & 1u) << 2));
            dot += w0 * xb[j] + w1 * xb[16 + j] + w2 * xb[32 + j] + w3 * xb[48 + j];
          }
        }
        dot -= xsum2[b] * 2;
        const float ws = fp16ToFp32Ops(w_scales_t[(pn * nb + b) * 16 + r_off]);
        acc += static_cast<float>(dot) * (xs[b] * ws);
      }
      const float val = acc + bval;
      float& dst = out[m * out_stride + r];
      if (accum) dst += accum_weight * val;
      else dst = val;
    }
  }
}

namespace {

inline std::uint16_t quantizeVecToI8Scalar(const float* src, std::int8_t* dst, std::size_t n) noexcept {
  float mx = 0.0f;
  for (std::size_t i = 0; i < n; ++i) mx = std::max(mx, std::abs(src[i]));
  const float scale = mx > 0.0f ? (mx / 127.0f) : 1.0f;
  const std::uint16_t s16 = fp32ToFp16Ops(scale);
  const float eff_scale = fp16ToFp32Ops(s16);
  const float inv = eff_scale > 0.0f ? (1.0f / eff_scale) : 0.0f;
  for (std::size_t i = 0; i < n; ++i) {
    dst[i] = static_cast<std::int8_t>(std::clamp(std::nearbyint(src[i] * inv), -127.0f, 127.0f));
  }
  return s16;
}

}  // namespace

void ropeQkNormWriteKvI8(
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
    const ParallelInvoker& par,
    bool qk_norm_before_rope) {
  if (M == 0) return;
  const std::size_t q_dim = num_q_heads * head_dim;
  const std::size_t kv_dim = num_kv_heads * head_dim;
  const std::size_t qkv_stride = q_dim + 2 * kv_dim;
  const std::size_t half_dim = head_dim / 2;
  const bool avx512 = useAvx512Vnni() && head_dim == 128;
  const bool avx2 = useAvx2() && head_dim == 128;

  for (std::size_t t = 0; t < M; ++t) {
    const std::int64_t p = pos_ids[t];
    if (p < 0 || static_cast<std::size_t>(p) >= max_pos) {
      throw std::runtime_error("ropeQkNormWriteKvI8 pos_id out of cache bounds");
    }
  }

  auto run_token = [&](std::size_t t) {
    const std::size_t pos = static_cast<std::size_t>(pos_ids[t]);
    const float* cos_row = cos_cache + pos * half_dim;
    const float* sin_row = sin_cache + pos * half_dim;
    const float* qkv_t = qkv + t * qkv_stride;
    float* qo = q_out + t * q_dim;
    std::int8_t* kc = k_cache_ptrs[t];
    std::uint16_t* ks = k_scale_ptrs[t];
    std::int8_t* vc = v_cache_ptrs[t];
    std::uint16_t* vs = v_scale_ptrs[t];
    const std::size_t wpos = kv_write_pos[t];
    if (avx512) {
#ifdef MTRAN_LLM_HAVE_AVX512
      detail::ropeQkNormWriteKvI8Token128Avx512(
          qkv_t, cos_row, sin_row, q_norm_weight, k_norm_weight,
          num_q_heads, num_kv_heads, eps, qo, kc, ks, vc, vs, kv_head_stride, wpos, qk_norm_before_rope);
      return;
#endif
    }
    if (avx2) {
#ifdef MTRAN_LLM_HAVE_AVX2
      detail::ropeQkNormWriteKvI8Token128Avx2(
          qkv_t, cos_row, sin_row, q_norm_weight, k_norm_weight,
          num_q_heads, num_kv_heads, eps, qo, kc, ks, vc, vs, kv_head_stride, wpos, qk_norm_before_rope);
      return;
#endif
    }
    if (useArm64()) {
#ifdef MTRAN_LLM_HAVE_ARM64
      detail::ropeQkNormWriteKvI8TokenArm64(
          qkv_t, cos_row, sin_row, q_norm_weight, k_norm_weight,
          num_q_heads, num_kv_heads, head_dim, eps, qo, kc, ks, vc, vs,
          kv_head_stride, wpos, qk_norm_before_rope);
      return;
#endif
    }
    for (std::size_t h = 0; h < num_q_heads; ++h) {
      ropeNormHeadScalar(qkv_t + h * head_dim, cos_row, sin_row, q_norm_weight, head_dim, eps, qo + h * head_dim, qk_norm_before_rope);
    }
    const float* k_in = qkv_t + q_dim;
    const float* v_in = qkv_t + q_dim + kv_dim;
    std::vector<float> k_tmp_vec;
    float k_stack[256];
    float* k_tmp = head_dim <= 256 ? k_stack : (k_tmp_vec.resize(head_dim), k_tmp_vec.data());
    for (std::size_t h = 0; h < num_kv_heads; ++h) {
      ropeNormHeadScalar(k_in + h * head_dim, cos_row, sin_row, k_norm_weight, head_dim, eps, k_tmp, qk_norm_before_rope);
      const std::size_t scale_off = h * kv_head_stride + wpos;
      const std::size_t off = scale_off * head_dim;
      ks[scale_off] = quantizeVecToI8Scalar(k_tmp, kc + off, head_dim);
      vs[scale_off] = quantizeVecToI8Scalar(v_in + h * head_dim, vc + off, head_dim);
    }
  };

  if (M >= 2 && par.run) {
    par.parallelFor(M, run_token);
  } else {
    for (std::size_t t = 0; t < M; ++t) run_token(t);
  }
}

void gqaAttentionGroupI8Prefix(
    const float* q_token,
    const std::int8_t* prefix_k_head,
    const std::uint16_t* prefix_k_scales,
    const std::int8_t* prefix_v_head,
    const std::uint16_t* prefix_v_scales,
    std::size_t prefix_len,
    const std::int8_t* suffix_k_head,
    const std::uint16_t* suffix_k_scales,
    const std::int8_t* suffix_v_head,
    const std::uint16_t* suffix_v_scales,
    std::size_t suffix_len,
    std::size_t num_q_in_group,
    std::size_t qh_start,
    std::size_t head_dim,
    float scale,
    float* attn_token) noexcept {
  if (useAvx512Vnni()) {
#ifdef MTRAN_LLM_HAVE_AVX512
    detail::gqaAttentionGroupI8PrefixAvx512(
        q_token, prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, prefix_len,
        suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, suffix_len,
        num_q_in_group, qh_start, head_dim, scale, attn_token);
    return;
#endif
  }
  if (useAvxVnni()) {
#ifdef MTRAN_LLM_HAVE_VNNI
    detail::gqaAttentionGroupI8PrefixVnni(
        q_token, prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, prefix_len,
        suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, suffix_len,
        num_q_in_group, qh_start, head_dim, scale, attn_token);
    return;
#endif
  }
  if (useAvx2()) {
#ifdef MTRAN_LLM_HAVE_AVX2
    detail::gqaAttentionGroupI8PrefixAvx2(
        q_token, prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, prefix_len,
        suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, suffix_len,
        num_q_in_group, qh_start, head_dim, scale, attn_token);
    return;
#endif
  }
  if (useArm64Dotprod()) {
#ifdef MTRAN_LLM_HAVE_ARM64_DOTPROD
    detail::gqaAttentionGroupI8PrefixArm64Fp16(
        q_token, prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, prefix_len,
        suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, suffix_len,
        num_q_in_group, qh_start, head_dim, scale, attn_token);
    return;
#endif
  }
  if (useArm64()) {
#ifdef MTRAN_LLM_HAVE_ARM64
    detail::gqaAttentionGroupI8PrefixArm64(
        q_token, prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, prefix_len,
        suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, suffix_len,
        num_q_in_group, qh_start, head_dim, scale, attn_token);
    return;
#endif
  }
  std::vector<float> o_buf(num_q_in_group * head_dim, 0.0f);
  std::vector<float> m_arr(num_q_in_group, -1e30f);
  std::vector<float> l_arr(num_q_in_group, 0.0f);
  std::vector<float> kf(head_dim), vf(head_dim);
  auto scan = [&](const std::int8_t* kb, const std::uint16_t* ks_p,
                  const std::int8_t* vb, const std::uint16_t* vs_p, std::size_t len) {
    for (std::size_t t = 0; t < len; ++t) {
      const std::int8_t* kt = kb + t * head_dim;
      const std::int8_t* vt = vb + t * head_dim;
      const float ks = fp16ToFp32Ops(ks_p[t]);
      const float vs = fp16ToFp32Ops(vs_p[t]);
      for (std::size_t d = 0; d < head_dim; ++d) {
        kf[d] = static_cast<float>(kt[d]) * ks;
        vf[d] = static_cast<float>(vt[d]) * vs;
      }
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        const float* qg = q_token + (qh_start + g) * head_dim;
        const float score = dotF32Scalar(qg, kf.data(), head_dim) * scale;
        const float m_new = std::max(m_arr[g], score);
        const float alpha = std::exp(m_arr[g] - m_new);
        const float beta = std::exp(score - m_new);
        l_arr[g] = l_arr[g] * alpha + beta;
        m_arr[g] = m_new;
        float* og = o_buf.data() + g * head_dim;
        for (std::size_t d = 0; d < head_dim; ++d) og[d] = og[d] * alpha + beta * vf[d];
      }
    }
  };
  if (prefix_len > 0 && prefix_k_head && prefix_v_head && prefix_k_scales && prefix_v_scales) {
    scan(prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, prefix_len);
  }
  if (suffix_len > 0 && suffix_k_head && suffix_v_head && suffix_k_scales && suffix_v_scales) {
    scan(suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, suffix_len);
  }
  for (std::size_t g = 0; g < num_q_in_group; ++g) {
    const float inv_l = l_arr[g] > 0.0f ? (1.0f / l_arr[g]) : 0.0f;
    float* dst = attn_token + (qh_start + g) * head_dim;
    const float* og = o_buf.data() + g * head_dim;
    for (std::size_t d = 0; d < head_dim; ++d) dst[d] = og[d] * inv_l;
  }
}

void gqaAttentionBatchGroupI8Prefix(
    const float* const* q_tokens,
    const std::size_t* q_valid_suffix_lens,
    std::size_t num_q_tokens,
    const std::int8_t* prefix_k_head,
    const std::uint16_t* prefix_k_scales,
    const std::int8_t* prefix_v_head,
    const std::uint16_t* prefix_v_scales,
    std::size_t prefix_len,
    const std::int8_t* suffix_k_head,
    const std::uint16_t* suffix_k_scales,
    const std::int8_t* suffix_v_head,
    const std::uint16_t* suffix_v_scales,
    std::size_t max_suffix_len,
    std::size_t num_q_in_group,
    std::size_t qh_start,
    std::size_t head_dim,
    float scale,
    float* const* attn_tokens) noexcept {
  if (useAvx512Vnni()) {
#ifdef MTRAN_LLM_HAVE_AVX512
    detail::gqaAttentionBatchGroupI8PrefixAvx512(
        q_tokens, q_valid_suffix_lens, num_q_tokens,
        prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, prefix_len,
        suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, max_suffix_len,
        num_q_in_group, qh_start, head_dim, scale, attn_tokens);
    return;
#endif
  }
  if (useAvxVnni()) {
#ifdef MTRAN_LLM_HAVE_VNNI
    detail::gqaAttentionBatchGroupI8PrefixVnni(
        q_tokens, q_valid_suffix_lens, num_q_tokens,
        prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, prefix_len,
        suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, max_suffix_len,
        num_q_in_group, qh_start, head_dim, scale, attn_tokens);
    return;
#endif
  }
  if (useAvx2()) {
#ifdef MTRAN_LLM_HAVE_AVX2
    detail::gqaAttentionBatchGroupI8PrefixAvx2(
        q_tokens, q_valid_suffix_lens, num_q_tokens,
        prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, prefix_len,
        suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, max_suffix_len,
        num_q_in_group, qh_start, head_dim, scale, attn_tokens);
    return;
#endif
  }
  if (useArm64Dotprod()) {
#ifdef MTRAN_LLM_HAVE_ARM64_DOTPROD
    detail::gqaAttentionBatchGroupI8PrefixArm64Fp16(
        q_tokens, q_valid_suffix_lens, num_q_tokens,
        prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, prefix_len,
        suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, max_suffix_len,
        num_q_in_group, qh_start, head_dim, scale, attn_tokens);
    return;
#endif
  }
  if (useArm64()) {
#ifdef MTRAN_LLM_HAVE_ARM64
    detail::gqaAttentionBatchGroupI8PrefixArm64(
        q_tokens, q_valid_suffix_lens, num_q_tokens,
        prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, prefix_len,
        suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, max_suffix_len,
        num_q_in_group, qh_start, head_dim, scale, attn_tokens);
    return;
#endif
  }
  (void)max_suffix_len;
  for (std::size_t qt = 0; qt < num_q_tokens; ++qt) {
    gqaAttentionGroupI8Prefix(
        q_tokens[qt], prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, prefix_len,
        suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, q_valid_suffix_lens[qt],
        num_q_in_group, qh_start, head_dim, scale, attn_tokens[qt]);
  }
}

void gqaAttentionSplitKI8Prefix(
    const float* q_token,
    const std::int8_t* prefix_k_head,
    const std::uint16_t* prefix_k_scales,
    const std::int8_t* prefix_v_head,
    const std::uint16_t* prefix_v_scales,
    std::size_t prefix_len,
    const std::int8_t* suffix_k_head,
    const std::uint16_t* suffix_k_scales,
    const std::int8_t* suffix_v_head,
    const std::uint16_t* suffix_v_scales,
    std::size_t suffix_len,
    std::size_t pos_begin,
    std::size_t pos_end,
    std::size_t num_q_in_group,
    std::size_t qh_start,
    std::size_t head_dim,
    float scale,
    float* partial_o,
    float* partial_m,
    float* partial_l) noexcept {
  if (useAvx512Vnni()) {
#ifdef MTRAN_LLM_HAVE_AVX512
    detail::gqaAttentionSplitKI8PrefixAvx512(
        q_token, prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, prefix_len,
        suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, suffix_len,
        pos_begin, pos_end, num_q_in_group, qh_start, head_dim, scale, partial_o, partial_m, partial_l);
    return;
#endif
  }
  if (useAvxVnni()) {
#ifdef MTRAN_LLM_HAVE_VNNI
    detail::gqaAttentionSplitKI8PrefixVnni(
        q_token, prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, prefix_len,
        suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, suffix_len,
        pos_begin, pos_end, num_q_in_group, qh_start, head_dim, scale, partial_o, partial_m, partial_l);
    return;
#endif
  }
  if (useAvx2()) {
#ifdef MTRAN_LLM_HAVE_AVX2
    detail::gqaAttentionSplitKI8PrefixAvx2(
        q_token, prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, prefix_len,
        suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, suffix_len,
        pos_begin, pos_end, num_q_in_group, qh_start, head_dim, scale, partial_o, partial_m, partial_l);
    return;
#endif
  }
  if (useArm64Dotprod()) {
#ifdef MTRAN_LLM_HAVE_ARM64_DOTPROD
    detail::gqaAttentionSplitKI8PrefixArm64Fp16(
        q_token, prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, prefix_len,
        suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, suffix_len,
        pos_begin, pos_end, num_q_in_group, qh_start, head_dim, scale, partial_o, partial_m, partial_l);
    return;
#endif
  }
  if (useArm64()) {
#ifdef MTRAN_LLM_HAVE_ARM64
    detail::gqaAttentionSplitKI8PrefixArm64(
        q_token, prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, prefix_len,
        suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, suffix_len,
        pos_begin, pos_end, num_q_in_group, qh_start, head_dim, scale, partial_o, partial_m, partial_l);
    return;
#endif
  }
  for (std::size_t g = 0; g < num_q_in_group; ++g) {
    partial_m[g] = -1e30f;
    partial_l[g] = 0.0f;
    std::memset(partial_o + g * head_dim, 0, head_dim * sizeof(float));
  }
  std::vector<float> kf(head_dim), vf(head_dim);
  for (std::size_t pos = pos_begin; pos < pos_end; ++pos) {
    const bool is_pre = pos < prefix_len;
    const std::size_t t = is_pre ? pos : (pos - prefix_len);
    if (!is_pre && t >= suffix_len) break;
    const std::int8_t* kt = (is_pre ? prefix_k_head : suffix_k_head) + t * head_dim;
    const std::int8_t* vt = (is_pre ? prefix_v_head : suffix_v_head) + t * head_dim;
    const float ks = fp16ToFp32Ops((is_pre ? prefix_k_scales : suffix_k_scales)[t]);
    const float vs = fp16ToFp32Ops((is_pre ? prefix_v_scales : suffix_v_scales)[t]);
    for (std::size_t d = 0; d < head_dim; ++d) {
      kf[d] = static_cast<float>(kt[d]) * ks;
      vf[d] = static_cast<float>(vt[d]) * vs;
    }
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      const float* qg = q_token + (qh_start + g) * head_dim;
      const float score = dotF32Scalar(qg, kf.data(), head_dim) * scale;
      const float m_new = std::max(partial_m[g], score);
      const float alpha = std::exp(partial_m[g] - m_new);
      const float beta = std::exp(score - m_new);
      partial_l[g] = partial_l[g] * alpha + beta;
      partial_m[g] = m_new;
      float* og = partial_o + g * head_dim;
      for (std::size_t d = 0; d < head_dim; ++d) og[d] = og[d] * alpha + beta * vf[d];
    }
  }
}

void mmapMoeForward(
    const MmapMoeArchive& archive,
    std::size_t layer_idx,
    std::size_t top_k,
    float route_scale,
    const float* hidden,
    std::size_t B,
    std::size_t S,
    const float* router_weight,
    const float* expert_bias,
    float* out,
    std::size_t mem_limit_mb,
    const ParallelInvoker& par) {
  const auto& hdr = archive.header();
  if (layer_idx >= hdr.numLayers || layer_idx < hdr.firstMoELayer || hdr.layerOffsets[layer_idx] == 0) {
    throw std::runtime_error("MmapMoE invalid MoE layer_idx");
  }
  const std::size_t E = hdr.numExperts;
  const std::size_t H = hdr.hiddenSize;
  const std::size_t I = hdr.moeInterSize;
  if (top_k == 0 || top_k > E) {
    throw std::runtime_error("MmapMoE invalid top_k");
  }
  const std::size_t total_tokens = B * S;
  if (total_tokens == 0) return;

  std::memset(out, 0, total_tokens * H * sizeof(float));

  const bool avx512 = useAvx512Vnni();
  const bool avx2 = useAvx2();
  const bool arm64 = useArm64();
  const std::uint8_t* layer_base = archive.base() + hdr.layerOffsets[layer_idx];
  const std::size_t expert_stride = archive.expertStride();
  const std::size_t gate_q_bytes = archive.gateQBytes();
  const std::size_t gate_bytes = archive.gateBytes();
  const std::size_t up_q_bytes = archive.upQBytes();
  const std::size_t up_bytes = archive.upBytes();
  const std::size_t down_q_bytes = archive.downQBytes();
  const std::uint32_t bits = hdr.bits;
  const bool fp16_scales = archive.isFp16Scales();
  const bool fused_gu = archive.isFusedGateUp();

  struct RouteEntry {
    std::size_t token;
    float weight;
  };
  std::vector<std::vector<RouteEntry>> expert_tokens(E);
  std::vector<float> probs(E);
  std::vector<std::size_t> indices(E);

  for (std::size_t t = 0; t < total_tokens; ++t) {
    const float* x = hidden + t * H;
    for (std::size_t e = 0; e < E; ++e) {
      float logit = 0.0f;
      if (avx512) {
#ifdef MTRAN_LLM_HAVE_AVX512
        logit = detail::dotF32Avx512(router_weight + e * H, x, H);
#endif
      } else if (avx2) {
#ifdef MTRAN_LLM_HAVE_AVX2
        logit = detail::dotF32Avx2(router_weight + e * H, x, H);
#endif
      } else if (arm64) {
#ifdef MTRAN_LLM_HAVE_ARM64
        logit = detail::dotF32Arm64(router_weight + e * H, x, H);
#endif
      } else {
        logit = dotF32Scalar(router_weight + e * H, x, H);
      }
      probs[e] = 1.0f / (1.0f + std::exp(-logit));
      indices[e] = e;
    }

    std::partial_sort(
        indices.begin(),
        indices.begin() + static_cast<std::ptrdiff_t>(top_k),
        indices.end(),
        [&](std::size_t a, std::size_t b) {
          const float sa = probs[a] + expert_bias[a];
          const float sb = probs[b] + expert_bias[b];
          if (sa != sb) return sa > sb;
          return a < b;
        });

    float sum_p = 0.0f;
    for (std::size_t k = 0; k < top_k; ++k) {
      sum_p += probs[indices[k]];
    }
    const float norm = sum_p > 0.0f ? (route_scale / sum_p) : (route_scale / static_cast<float>(top_k));
    for (std::size_t k = 0; k < top_k; ++k) {
      const std::size_t e = indices[k];
      expert_tokens[e].push_back({t, probs[e] * norm});
    }
  }

  std::vector<std::size_t> active_experts;
  active_experts.reserve(E);
  for (std::size_t e = 0; e < E; ++e) {
    if (!expert_tokens[e].empty()) active_experts.push_back(e);
  }

  // Exact FP32-input path for MmapMoE ORT CustomOp supporting flags & 3 (fp16 scales + fused gate_up).
  auto run_expert_for_token = [&](const std::uint8_t* e_base, const float* x, float* gate_up_buf,
                                  float* act_buf, float* down_buf) {
    auto runMatvec = [&](const float* vec, const std::uint8_t* qd, const void* sc_raw,
                         std::size_t rows, std::size_t cols, float* dst, std::vector<float>& sc_tmp) {
      if (avx512 && bits != 3 && !archive.isGroup16Scales()) {
#ifdef MTRAN_LLM_HAVE_AVX512
        const float* sc_f32 = static_cast<const float*>(sc_raw);
        if (fp16_scales) {
          const std::size_t n_sc = rows * (cols / 64);
          sc_tmp.resize(n_sc);
          const auto* s16 = static_cast<const std::uint16_t*>(sc_raw);
          for (std::size_t k = 0; k < n_sc; ++k) sc_tmp[k] = fp16ToFp32Ops(s16[k]);
          sc_f32 = sc_tmp.data();
        }
        if (bits == 4) detail::moeExpertMatvecQ4Avx512(vec, qd, sc_f32, rows, cols, dst);
        else detail::moeExpertMatvecQ2Avx512(vec, qd, sc_f32, rows, cols, dst);
        return;
#endif
      }
      if (avx2 && bits != 3 && !archive.isGroup16Scales()) {
#ifdef MTRAN_LLM_HAVE_AVX2
        const float* sc_f32 = static_cast<const float*>(sc_raw);
        if (fp16_scales) {
          const std::size_t n_sc = rows * (cols / 64);
          sc_tmp.resize(n_sc);
          const auto* s16 = static_cast<const std::uint16_t*>(sc_raw);
          for (std::size_t k = 0; k < n_sc; ++k) sc_tmp[k] = fp16ToFp32Ops(s16[k]);
          sc_f32 = sc_tmp.data();
        }
        if (bits == 4) detail::moeExpertMatvecQ4Avx2(vec, qd, sc_f32, rows, cols, dst);
        else detail::moeExpertMatvecQ2Avx2(vec, qd, sc_f32, rows, cols, dst);
        return;
#endif
      }
      if (arm64) {
#ifdef MTRAN_LLM_HAVE_ARM64
        if (bits == 4) detail::moeExpertMatvecQ4Arm64(vec, qd, sc_raw, fp16_scales, rows, cols, dst);
        else if (bits == 3) detail::moeExpertMatvecQ3Arm64(vec, qd, sc_raw, fp16_scales, rows, cols, dst);
        else if (archive.isGroup16Scales()) detail::moeExpertMatvecQ2G16Arm64(vec, qd, sc_raw, fp16_scales, rows, cols, dst);
        else detail::moeExpertMatvecQ2Arm64(vec, qd, sc_raw, fp16_scales, rows, cols, dst);
        return;
#endif
      }
      (void)sc_tmp;
      if (bits == 4) moeExpertMatvecQ4Fp32OrFp16Scalar(vec, qd, sc_raw, fp16_scales, rows, cols, dst);
      else if (bits == 3) moeExpertMatvecQ3Fp32OrFp16Scalar(vec, qd, sc_raw, fp16_scales, rows, cols, dst);
      else if (archive.isGroup16Scales()) moeExpertMatvecQ2G16Fp32OrFp16Scalar(vec, qd, sc_raw, fp16_scales, rows, cols, dst);
      else moeExpertMatvecQ2Fp32OrFp16Scalar(vec, qd, sc_raw, fp16_scales, rows, cols, dst);
    };

    std::vector<float> sc_tmp;
    if (fused_gu) {
      const std::uint8_t* gu_q = e_base;
      const void* gu_s = gu_q + gate_q_bytes;
      runMatvec(x, gu_q, gu_s, 2 * I, H, gate_up_buf, sc_tmp);
    } else {
      const std::uint8_t* gate_q = e_base;
      const void* gate_s = gate_q + gate_q_bytes;
      const std::uint8_t* up_q = e_base + gate_bytes;
      const void* up_s = up_q + up_q_bytes;
      runMatvec(x, gate_q, gate_s, I, H, gate_up_buf, sc_tmp);
      runMatvec(x, up_q, up_s, I, H, gate_up_buf + I, sc_tmp);
    }

    if (avx512) {
#ifdef MTRAN_LLM_HAVE_AVX512
      detail::swigluRowAvx512(gate_up_buf, gate_up_buf + I, I, act_buf);
#endif
    } else if (avx2) {
#ifdef MTRAN_LLM_HAVE_AVX2
      detail::swigluRowAvx2(gate_up_buf, gate_up_buf + I, I, act_buf);
#endif
    } else if (arm64) {
#ifdef MTRAN_LLM_HAVE_ARM64
      detail::swigluRowArm64(gate_up_buf, gate_up_buf + I, I, act_buf);
#endif
    } else {
      for (std::size_t i = 0; i < I; ++i) {
        const float g = gate_up_buf[i];
        act_buf[i] = (g / (1.0f + std::exp(-g))) * gate_up_buf[I + i];
      }
    }

    const std::uint8_t* down_q = e_base + gate_bytes + up_bytes;
    const void* down_s = down_q + down_q_bytes;
    runMatvec(act_buf, down_q, down_s, H, I, down_buf, sc_tmp);
  };

  if (active_experts.size() > 1 && par.run) {
    const std::size_t kActive = active_experts.size();
    std::vector<std::size_t> expert_out_offsets(kActive + 1, 0);
    for (std::size_t idx = 0; idx < kActive; ++idx) {
      expert_out_offsets[idx + 1] = expert_out_offsets[idx] + expert_tokens[active_experts[idx]].size();
    }
    std::vector<float> partials(expert_out_offsets.back() * H);
    par.parallelFor(kActive, [&](std::size_t idx) {
      const std::size_t e = active_experts[idx];
      const std::uint8_t* e_base = layer_base + e * expert_stride;
      const auto& entries = expert_tokens[e];
      std::vector<float> scratch(3 * I);
      const std::size_t base_off = expert_out_offsets[idx];
      for (std::size_t j = 0; j < entries.size(); ++j) {
        const float* x = hidden + entries[j].token * H;
        run_expert_for_token(
            e_base, x, scratch.data(), scratch.data() + 2 * I,
            partials.data() + (base_off + j) * H);
      }
    });
    for (std::size_t idx = 0; idx < kActive; ++idx) {
      const auto& entries = expert_tokens[active_experts[idx]];
      const std::size_t base_off = expert_out_offsets[idx];
      for (std::size_t j = 0; j < entries.size(); ++j) {
        const float w = entries[j].weight;
        const float* p = partials.data() + (base_off + j) * H;
        float* dst = out + entries[j].token * H;
        for (std::size_t h = 0; h < H; ++h) dst[h] += w * p[h];
      }
    }
  } else {
    std::vector<float> gate_up_buf(2 * I), act_buf(I), down_buf(H);
    for (std::size_t e : active_experts) {
      const std::uint8_t* e_base = layer_base + e * expert_stride;
      for (const auto& entry : expert_tokens[e]) {
        const float* x = hidden + entry.token * H;
        run_expert_for_token(e_base, x, gate_up_buf.data(), act_buf.data(), down_buf.data());
        float* dst = out + entry.token * H;
        const float w = entry.weight;
        for (std::size_t h = 0; h < H; ++h) dst[h] += w * down_buf[h];
      }
    }
  }

  archive.recordLayerAccess(layer_idx, mem_limit_mb);
}

// --- ORT CustomOp Wrappers ---

namespace {

void checkOrt(const OrtApi* api, OrtStatus* status) {
  if (!status) return;
  std::unique_ptr<OrtStatus, decltype(api->ReleaseStatus)> owned(status, api->ReleaseStatus);
  throw std::runtime_error(api->GetErrorMessage(status));
}

struct OrtShape {
  ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  std::size_t size = 0;
  std::vector<std::int64_t> dims;
};

OrtShape getShape(const OrtApi* api, const OrtValue* value) {
  OrtTensorTypeAndShapeInfo* raw = nullptr;
  checkOrt(api, api->GetTensorTypeAndShape(value, &raw));
  std::unique_ptr<OrtTensorTypeAndShapeInfo, decltype(api->ReleaseTensorTypeAndShapeInfo)> info(
      raw, api->ReleaseTensorTypeAndShapeInfo);
  OrtShape s;
  std::size_t rank = 0;
  checkOrt(api, api->GetTensorElementType(raw, &s.type));
  checkOrt(api, api->GetDimensionsCount(raw, &rank));
  s.dims.resize(rank);
  if (rank > 0) checkOrt(api, api->GetDimensions(raw, s.dims.data(), rank));
  checkOrt(api, api->GetTensorShapeElementCount(raw, &s.size));
  return s;
}

const void* getConstData(const OrtApi* api, const OrtValue* value, std::size_t size) {
  if (size == 0) return nullptr;
  void* ptr = nullptr;
  checkOrt(api, api->GetTensorMutableData(const_cast<OrtValue*>(value), &ptr));
  return ptr;
}

void* getMutData(const OrtApi* api, OrtValue* value, std::size_t size) {
  if (size == 0) return nullptr;
  void* ptr = nullptr;
  checkOrt(api, api->GetTensorMutableData(value, &ptr));
  return ptr;
}

std::int64_t getAttrInt64(const OrtApi* api, const OrtKernelInfo* info, const char* name) {
  std::int64_t v = 0;
  checkOrt(api, api->KernelInfoGetAttribute_int64(info, name, &v));
  return v;
}

std::int64_t getAttrInt64Opt(const OrtApi* api, const OrtKernelInfo* info, const char* name, std::int64_t def) {
  std::int64_t v = def;
  OrtStatus* st = api->KernelInfoGetAttribute_int64(info, name, &v);
  if (st) {
    api->ReleaseStatus(st);
    return def;
  }
  return v;
}

float getAttrFloatOpt(const OrtApi* api, const OrtKernelInfo* info, const char* name, float def) {
  float v = def;
  OrtStatus* st = api->KernelInfoGetAttribute_float(info, name, &v);
  if (st) {
    api->ReleaseStatus(st);
    return def;
  }
  return v;
}

std::string getAttrString(const OrtApi* api, const OrtKernelInfo* info, const char* name) {
  std::size_t len = 0;
  OrtStatus* st = api->KernelInfoGetAttribute_string(info, name, nullptr, &len);
  if (st) checkOrt(api, st);
  if (len <= 1) return {};
  std::string out(len, '\0');
  checkOrt(api, api->KernelInfoGetAttribute_string(info, name, out.data(), &len));
  while (!out.empty() && out.back() == '\0') out.pop_back();
  return out;
}

std::string getConfigEntryOpt(const OrtApi* api, const OrtKernelInfo* info, const char* key) {
  if (!api->KernelInfo_GetConfigEntries) return {};
  OrtKeyValuePairs* kv = nullptr;
  OrtStatus* st = api->KernelInfo_GetConfigEntries(info, &kv);
  if (st) {
    api->ReleaseStatus(st);
    return {};
  }
  std::unique_ptr<OrtKeyValuePairs, decltype(api->ReleaseKeyValuePairs)> owned(kv, api->ReleaseKeyValuePairs);
  const char* val = api->GetKeyValue(kv, key);
  return val ? std::string(val) : std::string{};
}

struct OrtParallelBridge {
  const OrtApi* api;
  OrtKernelContext* context;
};

void ortParallelRun(void* raw_ctx, std::size_t total, void (*fn)(void*, std::size_t), void* usr) {
  auto* bridge = static_cast<OrtParallelBridge*>(raw_ctx);
  if (bridge && bridge->api && bridge->api->KernelContext_ParallelFor && bridge->context) {
    OrtStatus* st = bridge->api->KernelContext_ParallelFor(bridge->context, fn, total, 0, usr);
    if (!st) return;
    bridge->api->ReleaseStatus(st);
  }
  for (std::size_t i = 0; i < total; ++i) fn(usr, i);
}

ParallelInvoker makeInvoker(const OrtApi* api, OrtKernelContext* context, OrtParallelBridge& bridge) {
  bridge = {api, context};
  return ParallelInvoker{&bridge, ortParallelRun};
}

// 1) HunyuanRoPEQKNorm
struct RopeQkNormKernel {
  const OrtApi* api;
  std::size_t num_q_heads = 0;
  std::size_t num_kv_heads = 0;
  std::size_t head_dim = 128;
  float eps = 1e-5f;
  bool qk_norm_before_rope = false;

  RopeQkNormKernel(const OrtApi* a, const OrtKernelInfo* info) : api(a) {
    const std::int64_t qh = getAttrInt64(api, info, "num_q_heads");
    const std::int64_t kvh = getAttrInt64(api, info, "num_kv_heads");
    const std::int64_t hd = getAttrInt64Opt(api, info, "head_dim", 128);
    if (qh <= 0 || kvh <= 0 || hd <= 0 || (hd % 2) != 0) {
      throw std::runtime_error("HunyuanRoPEQKNorm invalid head attributes");
    }
    num_q_heads = static_cast<std::size_t>(qh);
    num_kv_heads = static_cast<std::size_t>(kvh);
    head_dim = static_cast<std::size_t>(hd);
    eps = getAttrFloatOpt(api, info, "eps", 1e-5f);
    if (!std::isfinite(eps) || eps <= 0.0f) {
      throw std::runtime_error("HunyuanRoPEQKNorm invalid eps");
    }
    qk_norm_before_rope = getAttrInt64Opt(api, info, "qk_norm_before_rope", 0) != 0;
  }

  void compute(OrtKernelContext* context) {
    const OrtValue *v_qkv = nullptr, *v_pos = nullptr, *v_cos = nullptr, *v_sin = nullptr, *v_qw = nullptr, *v_kw = nullptr;
    checkOrt(api, api->KernelContext_GetInput(context, 0, &v_qkv));
    checkOrt(api, api->KernelContext_GetInput(context, 1, &v_pos));
    checkOrt(api, api->KernelContext_GetInput(context, 2, &v_cos));
    checkOrt(api, api->KernelContext_GetInput(context, 3, &v_sin));
    checkOrt(api, api->KernelContext_GetInput(context, 4, &v_qw));
    checkOrt(api, api->KernelContext_GetInput(context, 5, &v_kw));

    const auto s_qkv = getShape(api, v_qkv);
    const auto s_pos = getShape(api, v_pos);
    const auto s_cos = getShape(api, v_cos);
    const auto s_sin = getShape(api, v_sin);
    const auto s_qw = getShape(api, v_qw);
    const auto s_kw = getShape(api, v_kw);

    const std::size_t q_dim = num_q_heads * head_dim;
    const std::size_t kv_dim = num_kv_heads * head_dim;
    const std::size_t half_dim = head_dim / 2;

    if (s_qkv.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || s_qkv.dims.size() != 3 ||
        s_qkv.dims[2] != static_cast<std::int64_t>(q_dim + 2 * kv_dim) ||
        s_pos.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 || s_pos.dims.size() != 2 ||
        s_pos.dims[0] != s_qkv.dims[0] || s_pos.dims[1] != s_qkv.dims[1] ||
        s_cos.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || s_cos.dims.size() != 2 ||
        s_cos.dims[1] != static_cast<std::int64_t>(half_dim) ||
        s_sin.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || s_sin.dims != s_cos.dims ||
        s_qw.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || s_qw.size != head_dim ||
        s_kw.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || s_kw.size != head_dim) {
      throw std::runtime_error("HunyuanRoPEQKNorm tensor shape or type mismatch");
    }

    const std::int64_t B = s_qkv.dims[0];
    const std::int64_t S = s_qkv.dims[1];
    const std::int64_t q_out_dims[3] = {B, S, static_cast<std::int64_t>(q_dim)};
    const std::int64_t kv_out_dims[3] = {B, S, static_cast<std::int64_t>(kv_dim)};

    OrtValue *o_q = nullptr, *o_k = nullptr, *o_v = nullptr;
    checkOrt(api, api->KernelContext_GetOutput(context, 0, q_out_dims, 3, &o_q));
    checkOrt(api, api->KernelContext_GetOutput(context, 1, kv_out_dims, 3, &o_k));
    checkOrt(api, api->KernelContext_GetOutput(context, 2, kv_out_dims, 3, &o_v));

    OrtParallelBridge bridge{};
    auto par = makeInvoker(api, context, bridge);
    hunyuanRopeQkNorm(
        static_cast<const float*>(getConstData(api, v_qkv, s_qkv.size)),
        static_cast<const std::int64_t*>(getConstData(api, v_pos, s_pos.size)),
        static_cast<const float*>(getConstData(api, v_cos, s_cos.size)),
        static_cast<const float*>(getConstData(api, v_sin, s_sin.size)),
        static_cast<std::size_t>(s_cos.dims[0]),
        static_cast<const float*>(getConstData(api, v_qw, s_qw.size)),
        static_cast<const float*>(getConstData(api, v_kw, s_kw.size)),
        static_cast<std::size_t>(B),
        static_cast<std::size_t>(S),
        num_q_heads,
        num_kv_heads,
        head_dim,
        eps,
        static_cast<float*>(getMutData(api, o_q, static_cast<std::size_t>(B * S) * q_dim)),
        static_cast<float*>(getMutData(api, o_k, static_cast<std::size_t>(B * S) * kv_dim)),
        static_cast<float*>(getMutData(api, o_v, static_cast<std::size_t>(B * S) * kv_dim)),
        par,
        qk_norm_before_rope);
  }
};

// 2) SwiGLU
struct SwiGLUKernel {
  const OrtApi* api;
  explicit SwiGLUKernel(const OrtApi* a) : api(a) {}

  void compute(OrtKernelContext* context) {
    const OrtValue* v_in = nullptr;
    checkOrt(api, api->KernelContext_GetInput(context, 0, &v_in));
    const auto s_in = getShape(api, v_in);
    if (s_in.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || s_in.dims.empty() ||
        s_in.dims.back() <= 0 || (s_in.dims.back() % 2) != 0) {
      throw std::runtime_error("SwiGLU invalid input shape or type");
    }
    const std::size_t inter = static_cast<std::size_t>(s_in.dims.back() / 2);
    const std::size_t rows = inter > 0 ? s_in.size / (2 * inter) : 0;
    auto out_dims = s_in.dims;
    out_dims.back() = static_cast<std::int64_t>(inter);

    OrtValue* v_out = nullptr;
    checkOrt(api, api->KernelContext_GetOutput(context, 0, out_dims.data(), out_dims.size(), &v_out));

    OrtParallelBridge bridge{};
    auto par = makeInvoker(api, context, bridge);
    swiglu(
        static_cast<const float*>(getConstData(api, v_in, s_in.size)),
        rows,
        inter,
        static_cast<float*>(getMutData(api, v_out, rows * inter)),
        par);
  }
};

// 3) ShortlistLmHeadQ4
struct ShortlistLmHeadQ4Kernel {
  const OrtApi* api;
  float rep_penalty = 1.0f;

  ShortlistLmHeadQ4Kernel(const OrtApi* a, const OrtKernelInfo* info) : api(a) {
    float rp = 1.0f;
    OrtStatus* st = api->KernelInfoGetAttribute_float(info, "repetition_penalty", &rp);
    if (st) {
      api->ReleaseStatus(st);
      rp = getAttrFloatOpt(api, info, "rep_penalty", 1.0f);
    }
    if (!std::isfinite(rp) || rp <= 0.0f) {
      throw std::runtime_error("ShortlistLmHeadQ4 invalid repetition_penalty");
    }
    rep_penalty = rp;
  }

  void compute(OrtKernelContext* context) {
    const OrtValue *v_hid = nullptr, *v_q4 = nullptr, *v_sc = nullptr, *v_short = nullptr, *v_pen = nullptr, *v_inp = nullptr;
    checkOrt(api, api->KernelContext_GetInput(context, 0, &v_hid));
    checkOrt(api, api->KernelContext_GetInput(context, 1, &v_q4));
    checkOrt(api, api->KernelContext_GetInput(context, 2, &v_sc));
    checkOrt(api, api->KernelContext_GetInput(context, 3, &v_short));
    checkOrt(api, api->KernelContext_GetInput(context, 4, &v_pen));
    checkOrt(api, api->KernelContext_GetInput(context, 5, &v_inp));

    const auto s_hid = getShape(api, v_hid);
    const auto s_q4 = getShape(api, v_q4);
    const auto s_sc = getShape(api, v_sc);
    const auto s_short = getShape(api, v_short);
    const auto s_pen = getShape(api, v_pen);
    const auto s_inp = getShape(api, v_inp);

    if (s_hid.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || s_hid.dims.size() != 3 ||
        s_hid.dims[2] <= 0 || (s_hid.dims[2] % 64) != 0) {
      throw std::runtime_error("ShortlistLmHeadQ4 invalid final_hidden shape");
    }
    const std::int64_t B = s_hid.dims[0];
    const std::int64_t S = s_hid.dims[1];
    const std::int64_t H = s_hid.dims[2];
    const std::int64_t nb = H / 64;

    if (s_q4.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 ||
        !((s_q4.dims.size() == 2 && s_q4.dims[1] == H / 2) ||
          (s_q4.dims.size() == 3 && s_q4.dims[1] == nb && s_q4.dims[2] == 32))) {
      throw std::runtime_error("ShortlistLmHeadQ4 invalid lm_q4 shape");
    }
    const std::int64_t V = s_q4.dims[0];
    if (V <= 0 ||
        s_sc.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || s_sc.dims.size() != 2 ||
        s_sc.dims[0] != V || s_sc.dims[1] != nb ||
        s_short.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 || s_short.dims.size() != 1 ||
        s_pen.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 || s_pen.dims.size() != 1 ||
        s_inp.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 || s_inp.dims.size() != 2 ||
        s_inp.dims[0] != B || s_inp.dims[1] != S) {
      throw std::runtime_error("ShortlistLmHeadQ4 input shape or type mismatch");
    }

    const std::int64_t out_dims[2] = {B, S};
    OrtValue* v_out = nullptr;
    checkOrt(api, api->KernelContext_GetOutput(context, 0, out_dims, 2, &v_out));

    OrtParallelBridge bridge{};
    auto par = makeInvoker(api, context, bridge);
    shortlistLmHeadQ4(
        static_cast<const float*>(getConstData(api, v_hid, s_hid.size)),
        static_cast<const std::uint8_t*>(getConstData(api, v_q4, s_q4.size)),
        static_cast<const float*>(getConstData(api, v_sc, s_sc.size)),
        static_cast<std::size_t>(B),
        static_cast<std::size_t>(S),
        static_cast<std::size_t>(H),
        static_cast<std::size_t>(V),
        static_cast<const std::int32_t*>(getConstData(api, v_short, s_short.size)),
        s_short.size,
        static_cast<const std::int32_t*>(getConstData(api, v_pen, s_pen.size)),
        s_pen.size,
        static_cast<const std::int64_t*>(getConstData(api, v_inp, s_inp.size)),
        rep_penalty,
        static_cast<std::int64_t*>(getMutData(api, v_out, static_cast<std::size_t>(B * S))),
        par);
  }
};

// 4) MmapMoE
struct MmapMoeKernel {
  const OrtApi* api;
  std::size_t layer_idx = 0;
  std::size_t top_k = 8;
  float route_scale = 2.826f;
  std::size_t mem_limit_mb = 0;
  std::shared_ptr<MmapMoeArchive> archive;

  MmapMoeKernel(const OrtApi* a, const OrtKernelInfo* info) : api(a) {
    const std::int64_t l_idx = getAttrInt64(api, info, "layer_idx");
    const std::int64_t tk = getAttrInt64Opt(api, info, "top_k", 8);
    if (l_idx < 0 || tk <= 0) {
      throw std::runtime_error("MmapMoE invalid layer_idx or top_k");
    }
    layer_idx = static_cast<std::size_t>(l_idx);
    top_k = static_cast<std::size_t>(tk);
    route_scale = getAttrFloatOpt(api, info, "route_scale", 2.826f);

    std::string experts_path = getAttrString(api, info, "experts_path");
    if (experts_path.empty()) experts_path = "experts.mtran.bin";
    const std::string model_dir = getConfigEntryOpt(api, info, "com.mtran.model_dir");
    const bool is_abs = (!experts_path.empty() && (experts_path[0] == '/' || experts_path[0] == '\\')) ||
                        (experts_path.size() >= 2 && experts_path[1] == ':');
    if (!is_abs && !model_dir.empty()) {
      char sep = model_dir.back();
      if (sep == '/' || sep == '\\') experts_path = model_dir + experts_path;
      else experts_path = model_dir + "/" + experts_path;
    }

    const std::string mem_cfg = getConfigEntryOpt(api, info, "com.mtran.mem_limit_mb");
    if (!mem_cfg.empty()) {
      mem_limit_mb = static_cast<std::size_t>(std::strtoull(mem_cfg.c_str(), nullptr, 10));
    } else {
      mem_limit_mb = readMemLimitFallback();
    }

    archive = MmapMoeManager::instance().get(experts_path);
  }

  void compute(OrtKernelContext* context) {
    const OrtValue *v_hid = nullptr, *v_rw = nullptr, *v_eb = nullptr;
    checkOrt(api, api->KernelContext_GetInput(context, 0, &v_hid));
    checkOrt(api, api->KernelContext_GetInput(context, 1, &v_rw));
    checkOrt(api, api->KernelContext_GetInput(context, 2, &v_eb));

    const auto s_hid = getShape(api, v_hid);
    const auto s_rw = getShape(api, v_rw);
    const auto s_eb = getShape(api, v_eb);
    const auto& hdr = archive->header();

    if (s_hid.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || s_hid.dims.size() != 3 ||
        s_hid.dims[2] != static_cast<std::int64_t>(hdr.hiddenSize) ||
        s_rw.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || s_rw.dims.size() != 2 ||
        s_rw.dims[0] != static_cast<std::int64_t>(hdr.numExperts) ||
        s_rw.dims[1] != static_cast<std::int64_t>(hdr.hiddenSize) ||
        s_eb.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || s_eb.dims.size() != 1 ||
        s_eb.dims[0] != static_cast<std::int64_t>(hdr.numExperts)) {
      throw std::runtime_error("MmapMoE input tensor shape or type mismatch");
    }

    OrtValue* v_out = nullptr;
    checkOrt(api, api->KernelContext_GetOutput(context, 0, s_hid.dims.data(), 3, &v_out));

    OrtParallelBridge bridge{};
    auto par = makeInvoker(api, context, bridge);
    mmapMoeForward(
        *archive,
        layer_idx,
        top_k,
        route_scale,
        static_cast<const float*>(getConstData(api, v_hid, s_hid.size)),
        static_cast<std::size_t>(s_hid.dims[0]),
        static_cast<std::size_t>(s_hid.dims[1]),
        static_cast<const float*>(getConstData(api, v_rw, s_rw.size)),
        static_cast<const float*>(getConstData(api, v_eb, s_eb.size)),
        static_cast<float*>(getMutData(api, v_out, s_hid.size)),
        mem_limit_mb,
        par);
  }
};

const OrtCustomOp& ropeQkNormOp() {
  static const OrtCustomOp op = [] {
    OrtCustomOp o{};
    o.version = ORT_API_VERSION;
    o.GetName = [](const OrtCustomOp*) { return "HunyuanRoPEQKNorm"; };
    o.GetExecutionProviderType = [](const OrtCustomOp*) { return "CPUExecutionProvider"; };
    o.GetInputTypeCount = [](const OrtCustomOp*) -> std::size_t { return 6; };
    o.GetInputType = [](const OrtCustomOp*, std::size_t i) {
      return i == 1 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    };
    o.GetOutputTypeCount = [](const OrtCustomOp*) -> std::size_t { return 3; };
    o.GetOutputType = [](const OrtCustomOp*, std::size_t) { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; };
    o.GetInputCharacteristic = [](const OrtCustomOp*, std::size_t) { return INPUT_OUTPUT_REQUIRED; };
    o.GetOutputCharacteristic = [](const OrtCustomOp*, std::size_t) { return INPUT_OUTPUT_REQUIRED; };
    o.GetInputMemoryType = [](const OrtCustomOp*, std::size_t) { return OrtMemTypeDefault; };
    o.GetStartVersion = [](const OrtCustomOp*) { return 1; };
    o.GetEndVersion = [](const OrtCustomOp*) { return 1; };
    o.CreateKernelV2 = [](const OrtCustomOp*, const OrtApi* api, const OrtKernelInfo* info, void** out) -> OrtStatus* {
      try {
        *out = std::make_unique<RopeQkNormKernel>(api, info).release();
        return nullptr;
      } catch (const std::exception& e) {
        return api->CreateStatus(ORT_FAIL, e.what());
      } catch (...) {
        return api->CreateStatus(ORT_FAIL, "HunyuanRoPEQKNorm initialization failed");
      }
    };
    o.KernelComputeV2 = [](void* raw, OrtKernelContext* ctx) -> OrtStatus* {
      auto* k = static_cast<RopeQkNormKernel*>(raw);
      try { k->compute(ctx); return nullptr; }
      catch (const std::exception& e) { return k->api->CreateStatus(ORT_FAIL, e.what()); }
      catch (...) { return k->api->CreateStatus(ORT_FAIL, "HunyuanRoPEQKNorm execution failed"); }
    };
    o.KernelDestroy = [](void* raw) { delete static_cast<RopeQkNormKernel*>(raw); };
    return o;
  }();
  return op;
}

const OrtCustomOp& swigluOp() {
  static const OrtCustomOp op = [] {
    OrtCustomOp o{};
    o.version = ORT_API_VERSION;
    o.GetName = [](const OrtCustomOp*) { return "SwiGLU"; };
    o.GetExecutionProviderType = [](const OrtCustomOp*) { return "CPUExecutionProvider"; };
    o.GetInputTypeCount = [](const OrtCustomOp*) -> std::size_t { return 1; };
    o.GetInputType = [](const OrtCustomOp*, std::size_t) { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; };
    o.GetOutputTypeCount = [](const OrtCustomOp*) -> std::size_t { return 1; };
    o.GetOutputType = [](const OrtCustomOp*, std::size_t) { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; };
    o.GetInputCharacteristic = [](const OrtCustomOp*, std::size_t) { return INPUT_OUTPUT_REQUIRED; };
    o.GetOutputCharacteristic = [](const OrtCustomOp*, std::size_t) { return INPUT_OUTPUT_REQUIRED; };
    o.GetInputMemoryType = [](const OrtCustomOp*, std::size_t) { return OrtMemTypeDefault; };
    o.GetStartVersion = [](const OrtCustomOp*) { return 1; };
    o.GetEndVersion = [](const OrtCustomOp*) { return 1; };
    o.CreateKernelV2 = [](const OrtCustomOp*, const OrtApi* api, const OrtKernelInfo*, void** out) -> OrtStatus* {
      try {
        *out = std::make_unique<SwiGLUKernel>(api).release();
        return nullptr;
      } catch (const std::exception& e) {
        return api->CreateStatus(ORT_FAIL, e.what());
      } catch (...) {
        return api->CreateStatus(ORT_FAIL, "SwiGLU initialization failed");
      }
    };
    o.KernelComputeV2 = [](void* raw, OrtKernelContext* ctx) -> OrtStatus* {
      auto* k = static_cast<SwiGLUKernel*>(raw);
      try { k->compute(ctx); return nullptr; }
      catch (const std::exception& e) { return k->api->CreateStatus(ORT_FAIL, e.what()); }
      catch (...) { return k->api->CreateStatus(ORT_FAIL, "SwiGLU execution failed"); }
    };
    o.KernelDestroy = [](void* raw) { delete static_cast<SwiGLUKernel*>(raw); };
    return o;
  }();
  return op;
}

const OrtCustomOp& shortlistLmHeadQ4Op() {
  static const OrtCustomOp op = [] {
    OrtCustomOp o{};
    o.version = ORT_API_VERSION;
    o.GetName = [](const OrtCustomOp*) { return "ShortlistLmHeadQ4"; };
    o.GetExecutionProviderType = [](const OrtCustomOp*) { return "CPUExecutionProvider"; };
    o.GetInputTypeCount = [](const OrtCustomOp*) -> std::size_t { return 6; };
    o.GetInputType = [](const OrtCustomOp*, std::size_t i) {
      switch (i) {
        case 0: return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        case 1: return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
        case 2: return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        case 3: return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
        case 4: return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
        case 5: return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
        default: return ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
      }
    };
    o.GetOutputTypeCount = [](const OrtCustomOp*) -> std::size_t { return 1; };
    o.GetOutputType = [](const OrtCustomOp*, std::size_t) { return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64; };
    o.GetInputCharacteristic = [](const OrtCustomOp*, std::size_t) { return INPUT_OUTPUT_REQUIRED; };
    o.GetOutputCharacteristic = [](const OrtCustomOp*, std::size_t) { return INPUT_OUTPUT_REQUIRED; };
    o.GetInputMemoryType = [](const OrtCustomOp*, std::size_t) { return OrtMemTypeDefault; };
    o.GetStartVersion = [](const OrtCustomOp*) { return 1; };
    o.GetEndVersion = [](const OrtCustomOp*) { return 1; };
    o.CreateKernelV2 = [](const OrtCustomOp*, const OrtApi* api, const OrtKernelInfo* info, void** out) -> OrtStatus* {
      try {
        *out = std::make_unique<ShortlistLmHeadQ4Kernel>(api, info).release();
        return nullptr;
      } catch (const std::exception& e) {
        return api->CreateStatus(ORT_FAIL, e.what());
      } catch (...) {
        return api->CreateStatus(ORT_FAIL, "ShortlistLmHeadQ4 initialization failed");
      }
    };
    o.KernelComputeV2 = [](void* raw, OrtKernelContext* ctx) -> OrtStatus* {
      auto* k = static_cast<ShortlistLmHeadQ4Kernel*>(raw);
      try { k->compute(ctx); return nullptr; }
      catch (const std::exception& e) { return k->api->CreateStatus(ORT_FAIL, e.what()); }
      catch (...) { return k->api->CreateStatus(ORT_FAIL, "ShortlistLmHeadQ4 execution failed"); }
    };
    o.KernelDestroy = [](void* raw) { delete static_cast<ShortlistLmHeadQ4Kernel*>(raw); };
    return o;
  }();
  return op;
}

const OrtCustomOp& mmapMoeOp() {
  static const OrtCustomOp op = [] {
    OrtCustomOp o{};
    o.version = ORT_API_VERSION;
    o.GetName = [](const OrtCustomOp*) { return "MmapMoE"; };
    o.GetExecutionProviderType = [](const OrtCustomOp*) { return "CPUExecutionProvider"; };
    o.GetInputTypeCount = [](const OrtCustomOp*) -> std::size_t { return 3; };
    o.GetInputType = [](const OrtCustomOp*, std::size_t) { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; };
    o.GetOutputTypeCount = [](const OrtCustomOp*) -> std::size_t { return 1; };
    o.GetOutputType = [](const OrtCustomOp*, std::size_t) { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; };
    o.GetInputCharacteristic = [](const OrtCustomOp*, std::size_t) { return INPUT_OUTPUT_REQUIRED; };
    o.GetOutputCharacteristic = [](const OrtCustomOp*, std::size_t) { return INPUT_OUTPUT_REQUIRED; };
    o.GetInputMemoryType = [](const OrtCustomOp*, std::size_t) { return OrtMemTypeDefault; };
    o.GetStartVersion = [](const OrtCustomOp*) { return 1; };
    o.GetEndVersion = [](const OrtCustomOp*) { return 1; };
    o.CreateKernelV2 = [](const OrtCustomOp*, const OrtApi* api, const OrtKernelInfo* info, void** out) -> OrtStatus* {
      try {
        *out = std::make_unique<MmapMoeKernel>(api, info).release();
        return nullptr;
      } catch (const std::exception& e) {
        return api->CreateStatus(ORT_FAIL, e.what());
      } catch (...) {
        return api->CreateStatus(ORT_FAIL, "MmapMoE initialization failed");
      }
    };
    o.KernelComputeV2 = [](void* raw, OrtKernelContext* ctx) -> OrtStatus* {
      auto* k = static_cast<MmapMoeKernel*>(raw);
      try { k->compute(ctx); return nullptr; }
      catch (const std::exception& e) { return k->api->CreateStatus(ORT_FAIL, e.what()); }
      catch (...) { return k->api->CreateStatus(ORT_FAIL, "MmapMoE execution failed"); }
    };
    o.KernelDestroy = [](void* raw) { delete static_cast<MmapMoeKernel*>(raw); };
    return o;
  }();
  return op;
}

}  // namespace
}  // namespace mtran::hy_mt3::ops

const char* llmBackend() noexcept {
  if (mtran::hy_mt3::ops::useAvx512Vnni()) return "avx512vnni";
  if (mtran::hy_mt3::ops::useAvxVnni()) return "avxvnni";
  if (mtran::hy_mt3::ops::useAvx2()) return "avx2";
  if (mtran::hy_mt3::ops::useArm64I8mm()) return "i8mm";
  if (mtran::hy_mt3::ops::useArm64Dotprod()) return "dotprod";
  if (mtran::hy_mt3::ops::useArm64()) return "neon";
  return "scalar";
}

OrtStatus* addLlmOpsToDomain(const OrtApi* api, OrtCustomOpDomain* domain) {
  OrtStatus* st = api->CustomOpDomain_Add(domain, &mtran::hy_mt3::ops::ropeQkNormOp());
  if (!st) st = api->CustomOpDomain_Add(domain, &mtran::hy_mt3::ops::swigluOp());
  if (!st) st = api->CustomOpDomain_Add(domain, &mtran::hy_mt3::ops::shortlistLmHeadQ4Op());
  if (!st) st = api->CustomOpDomain_Add(domain, &mtran::hy_mt3::ops::mmapMoeOp());
  return st;
}

OrtCustomOpDomain* createLlmDomain(const OrtApi* api) {
  OrtCustomOpDomain* domain = nullptr;
  mtran::hy_mt3::ops::checkOrt(api, api->CreateCustomOpDomain("com.mtran", &domain));
  OrtStatus* st = addLlmOpsToDomain(api, domain);
  if (st) {
    api->ReleaseCustomOpDomain(domain);
    mtran::hy_mt3::ops::checkOrt(api, st);
  }
  return domain;
}
