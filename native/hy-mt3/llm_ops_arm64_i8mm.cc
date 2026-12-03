// Compile this TU with -march=armv8.2-a+dotprod+fp16+i8mm.
// Callers in baseline TUs must gate every call via runtime HWCAP/sysctl detection.
#include "llm_ops_internal.h"

#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(MTRAN_LLM_HAVE_ARM64_I8MM)

#if defined(_MSC_VER) && !defined(__clang__)
#include <arm64_neon.h>
#pragma fp_contract(off)
#else
#include <arm_neon.h>
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace mtran::hy_mt3::ops::detail {
namespace {

inline float fp16ToFp32I8mm(std::uint16_t h) noexcept {
  uint16x4_t v = vdup_n_u16(h);
  return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(v)), 0);
}

inline void loadF16x8I8mm(const std::uint16_t* ptr, float32x4_t& lo, float32x4_t& hi) noexcept {
  const float16x8_t h = vld1q_f16(reinterpret_cast<const float16_t*>(ptr));
  lo = vcvt_f32_f16(vget_low_f16(h));
  hi = vcvt_high_f32_f16(h);
}

template <bool Fp16Scales>
inline float readScaleI8mm(const void* scales, std::size_t idx) noexcept {
  if constexpr (Fp16Scales) {
    return fp16ToFp32I8mm(static_cast<const std::uint16_t*>(scales)[idx]);
  } else {
    return static_cast<const float*>(scales)[idx];
  }
}

inline uint8x16_t pairRows64Lo(uint8x16_t r0, uint8x16_t r1) noexcept {
  return vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(r0), vreinterpretq_u64_u8(r1)));
}

inline uint8x16_t pairRows64Hi(uint8x16_t r0, uint8x16_t r1) noexcept {
  return vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(r0), vreinterpretq_u64_u8(r1)));
}

inline int8x16_t pairTokens64Lo(int8x16_t m0, int8x16_t m1) noexcept {
  return vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(m0), vreinterpretq_s64_s8(m1)));
}

inline int8x16_t pairTokens64Hi(int8x16_t m0, int8x16_t m1) noexcept {
  return vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(m0), vreinterpretq_s64_s8(m1)));
}

inline uint8x16_t pairPanel32Lo(uint8x16_t g0, uint8x16_t g1) noexcept {
  return vreinterpretq_u8_u32(vzip1q_u32(vreinterpretq_u32_u8(g0), vreinterpretq_u32_u8(g1)));
}

inline uint8x16_t pairPanel32Hi(uint8x16_t g0, uint8x16_t g1) noexcept {
  return vreinterpretq_u8_u32(vzip2q_u32(vreinterpretq_u32_u8(g0), vreinterpretq_u32_u8(g1)));
}

inline int8x16_t pairPanelS32Lo(int8x16_t g0, int8x16_t g1) noexcept {
  return vreinterpretq_s8_s32(vzip1q_s32(vreinterpretq_s32_s8(g0), vreinterpretq_s32_s8(g1)));
}

inline int8x16_t pairPanelS32Hi(int8x16_t g0, int8x16_t g1) noexcept {
  return vreinterpretq_s8_s32(vzip2q_s32(vreinterpretq_s32_s8(g0), vreinterpretq_s32_s8(g1)));
}

inline int8x16_t load8Pair(const std::int8_t* p0, const std::int8_t* p1) noexcept {
  return vcombine_s8(vld1_s8(p0), vld1_s8(p1));
}

template <bool Fp16Scales>
void matmulQ4Block64RangeI8mmImpl(
    const std::int8_t* x_q_eo,
    const float* x_scales,
    const std::int32_t* x_sums8,
    std::size_t M,
    std::size_t K,
    const std::uint8_t* w_q4,
    const void* w_scales,
    const float* bias,
    std::size_t row_begin,
    std::size_t row_end,
    float* out,
    std::size_t out_stride,
    float accum_weight,
    bool accum) noexcept {
  const std::size_t nb = K / 64;
  const std::size_t row_qbytes = nb * 32;
  const uint8x16_t mask_lo = vdupq_n_u8(0x0F);

  auto writeOut = [&](std::size_t m, std::size_t r, float v) noexcept {
    if (bias) v += bias[r];
    float& dst = out[m * out_stride + r];
    if (accum) dst += accum_weight * v;
    else dst = v;
  };

  std::size_t r = row_begin;
  for (; r + 2 <= row_end; r += 2) {
    const std::uint8_t* wq0 = w_q4 + (r + 0) * row_qbytes;
    const std::uint8_t* wq1 = w_q4 + (r + 1) * row_qbytes;
    const std::size_t sb0 = (r + 0) * nb;
    const std::size_t sb1 = (r + 1) * nb;

    std::size_t m0 = 0;
    for (; m0 + 2 <= M; m0 += 2) {
      float32x4_t acc_f = vdupq_n_f32(0.0f);  // [r0m0, r0m1, r1m0, r1m1]
      for (std::size_t b = 0; b < nb; ++b) {
        const uint8x16_t p0a = vld1q_u8(wq0 + b * 32 + 0);
        const uint8x16_t p0b = vld1q_u8(wq0 + b * 32 + 16);
        const uint8x16_t p1a = vld1q_u8(wq1 + b * 32 + 0);
        const uint8x16_t p1b = vld1q_u8(wq1 + b * 32 + 16);

        const uint8x16_t we0a = vandq_u8(p0a, mask_lo);
        const uint8x16_t wo0a = vshrq_n_u8(p0a, 4);
        const uint8x16_t we0b = vandq_u8(p0b, mask_lo);
        const uint8x16_t wo0b = vshrq_n_u8(p0b, 4);
        const uint8x16_t we1a = vandq_u8(p1a, mask_lo);
        const uint8x16_t wo1a = vshrq_n_u8(p1a, 4);
        const uint8x16_t we1b = vandq_u8(p1b, mask_lo);
        const uint8x16_t wo1b = vshrq_n_u8(p1b, 4);

        const std::int8_t* x0 = x_q_eo + (m0 + 0) * K + b * 64;
        const std::int8_t* x1 = x_q_eo + (m0 + 1) * K + b * 64;
        const int8x16_t xe0a = vld1q_s8(x0 + 0);
        const int8x16_t xe0b = vld1q_s8(x0 + 16);
        const int8x16_t xo0a = vld1q_s8(x0 + 32);
        const int8x16_t xo0b = vld1q_s8(x0 + 48);
        const int8x16_t xe1a = vld1q_s8(x1 + 0);
        const int8x16_t xe1b = vld1q_s8(x1 + 16);
        const int8x16_t xo1a = vld1q_s8(x1 + 32);
        const int8x16_t xo1b = vld1q_s8(x1 + 48);

        int32x4_t dot = vusmmlaq_s32(vdupq_n_s32(0), pairRows64Lo(we0a, we1a), pairTokens64Lo(xe0a, xe1a));
        dot = vusmmlaq_s32(dot, pairRows64Hi(we0a, we1a), pairTokens64Hi(xe0a, xe1a));
        dot = vusmmlaq_s32(dot, pairRows64Lo(we0b, we1b), pairTokens64Lo(xe0b, xe1b));
        dot = vusmmlaq_s32(dot, pairRows64Hi(we0b, we1b), pairTokens64Hi(xe0b, xe1b));
        dot = vusmmlaq_s32(dot, pairRows64Lo(wo0a, wo1a), pairTokens64Lo(xo0a, xo1a));
        dot = vusmmlaq_s32(dot, pairRows64Hi(wo0a, wo1a), pairTokens64Hi(xo0a, xo1a));
        dot = vusmmlaq_s32(dot, pairRows64Lo(wo0b, wo1b), pairTokens64Lo(xo0b, xo1b));
        dot = vusmmlaq_s32(dot, pairRows64Hi(wo0b, wo1b), pairTokens64Hi(xo0b, xo1b));

        const int32x4_t xsum = {
            x_sums8[(m0 + 0) * nb + b], x_sums8[(m0 + 1) * nb + b],
            x_sums8[(m0 + 0) * nb + b], x_sums8[(m0 + 1) * nb + b]};
        const float ws0 = readScaleI8mm<Fp16Scales>(w_scales, sb0 + b);
        const float ws1 = readScaleI8mm<Fp16Scales>(w_scales, sb1 + b);
        const float xs0 = x_scales[(m0 + 0) * nb + b];
        const float xs1 = x_scales[(m0 + 1) * nb + b];
        const float32x4_t sc = {xs0 * ws0, xs1 * ws0, xs0 * ws1, xs1 * ws1};
        acc_f = vfmaq_f32(acc_f, vcvtq_f32_s32(vsubq_s32(dot, xsum)), sc);
      }
      alignas(16) float res[4];
      vst1q_f32(res, acc_f);
      writeOut(m0 + 0, r + 0, res[0]);
      writeOut(m0 + 1, r + 0, res[1]);
      writeOut(m0 + 0, r + 1, res[2]);
      writeOut(m0 + 1, r + 1, res[3]);
    }
    if (m0 < M) {
      matmulQ4Block64RangeArm64Dotprod(
          x_q_eo + m0 * K, x_scales + m0 * nb, x_sums8 + m0 * nb,
          1, K, w_q4, w_scales, Fp16Scales, bias, r, r + 2,
          out + m0 * out_stride, out_stride, accum_weight, accum);
    }
  }
  if (r < row_end) {
    matmulQ4Block64RangeArm64Dotprod(
        x_q_eo, x_scales, x_sums8, M, K, w_q4, w_scales, Fp16Scales, bias,
        r, row_end, out, out_stride, accum_weight, accum);
  }
}

template <bool Fp16Scales>
void matmulQ3Block64RangeI8mmImpl(
    const std::int8_t* x_q_m4,
    const float* x_scales,
    const std::int32_t* x_sums2,
    std::size_t M,
    std::size_t K,
    const std::uint8_t* w_q3,
    const void* w_scales,
    const float* bias,
    std::size_t row_begin,
    std::size_t row_end,
    float* out,
    std::size_t out_stride,
    float accum_weight,
    bool accum) noexcept {
  const std::size_t nb = K / 64;
  const std::size_t row_qbytes = nb * 24;
  const uint8x16_t mask2 = vdupq_n_u8(0x03);
  const uint8x16_t v4 = vdupq_n_u8(0x04);
  static constexpr std::uint8_t kBitMask[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
  static constexpr std::uint8_t kIdx0[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
  static constexpr std::uint8_t kIdx1[16] = {2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3};
  static constexpr std::uint8_t kIdx2[16] = {4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5};
  static constexpr std::uint8_t kIdx3[16] = {6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7};
  const uint8x16_t bitmask = vld1q_u8(kBitMask);

  auto unpackRow = [&](const std::uint8_t* qp, uint8x16_t w[4]) noexcept {
    const uint8x8_t hi8 = vld1_u8(qp + 16);
    const uint8x16_t hi16 = vcombine_u8(hi8, hi8);
    const uint8x16_t p = vld1q_u8(qp);
    w[0] = vorrq_u8(vandq_u8(p, mask2), vandq_u8(vtstq_u8(vqtbl1q_u8(hi16, vld1q_u8(kIdx0)), bitmask), v4));
    w[1] = vorrq_u8(vandq_u8(vshrq_n_u8(p, 2), mask2), vandq_u8(vtstq_u8(vqtbl1q_u8(hi16, vld1q_u8(kIdx1)), bitmask), v4));
    w[2] = vorrq_u8(vandq_u8(vshrq_n_u8(p, 4), mask2), vandq_u8(vtstq_u8(vqtbl1q_u8(hi16, vld1q_u8(kIdx2)), bitmask), v4));
    w[3] = vorrq_u8(vshrq_n_u8(p, 6), vandq_u8(vtstq_u8(vqtbl1q_u8(hi16, vld1q_u8(kIdx3)), bitmask), v4));
  };

  auto writeOut = [&](std::size_t m, std::size_t r, float v) noexcept {
    if (bias) v += bias[r];
    float& dst = out[m * out_stride + r];
    if (accum) dst += accum_weight * v;
    else dst = v;
  };

  std::size_t r = row_begin;
  for (; r + 2 <= row_end; r += 2) {
    const std::uint8_t* wq0 = w_q3 + (r + 0) * row_qbytes;
    const std::uint8_t* wq1 = w_q3 + (r + 1) * row_qbytes;
    const std::size_t sb0 = (r + 0) * nb;
    const std::size_t sb1 = (r + 1) * nb;

    std::size_t m0 = 0;
    for (; m0 + 2 <= M; m0 += 2) {
      float32x4_t acc_f = vdupq_n_f32(0.0f);
      for (std::size_t b = 0; b < nb; ++b) {
        uint8x16_t w0[4], w1[4];
        unpackRow(wq0 + b * 24, w0);
        unpackRow(wq1 + b * 24, w1);
        const std::int8_t* x0 = x_q_m4 + (m0 + 0) * K + b * 64;
        const std::int8_t* x1 = x_q_m4 + (m0 + 1) * K + b * 64;
        int32x4_t dot = vdupq_n_s32(0);
        for (std::size_t lane = 0; lane < 4; ++lane) {
          const int8x16_t xv0 = vld1q_s8(x0 + lane * 16);
          const int8x16_t xv1 = vld1q_s8(x1 + lane * 16);
          dot = vusmmlaq_s32(dot, pairRows64Lo(w0[lane], w1[lane]), pairTokens64Lo(xv0, xv1));
          dot = vusmmlaq_s32(dot, pairRows64Hi(w0[lane], w1[lane]), pairTokens64Hi(xv0, xv1));
        }
        const int32x4_t xsum = {
            2 * x_sums2[(m0 + 0) * nb + b], 2 * x_sums2[(m0 + 1) * nb + b],
            2 * x_sums2[(m0 + 0) * nb + b], 2 * x_sums2[(m0 + 1) * nb + b]};
        const float ws0 = readScaleI8mm<Fp16Scales>(w_scales, sb0 + b);
        const float ws1 = readScaleI8mm<Fp16Scales>(w_scales, sb1 + b);
        const float xs0 = x_scales[(m0 + 0) * nb + b];
        const float xs1 = x_scales[(m0 + 1) * nb + b];
        const float32x4_t sc = {xs0 * ws0, xs1 * ws0, xs0 * ws1, xs1 * ws1};
        acc_f = vfmaq_f32(acc_f, vcvtq_f32_s32(vsubq_s32(dot, xsum)), sc);
      }
      alignas(16) float res[4];
      vst1q_f32(res, acc_f);
      writeOut(m0 + 0, r + 0, res[0]);
      writeOut(m0 + 1, r + 0, res[1]);
      writeOut(m0 + 0, r + 1, res[2]);
      writeOut(m0 + 1, r + 1, res[3]);
    }
    if (m0 < M) {
      matmulQ3Block64RangeArm64Dotprod(
          x_q_m4 + m0 * K, x_scales + m0 * nb, x_sums2 + m0 * nb,
          1, K, w_q3, w_scales, Fp16Scales, bias, r, r + 2,
          out + m0 * out_stride, out_stride, accum_weight, accum);
    }
  }
  if (r < row_end) {
    matmulQ3Block64RangeArm64Dotprod(
        x_q_m4, x_scales, x_sums2, M, K, w_q3, w_scales, Fp16Scales, bias,
        r, row_end, out, out_stride, accum_weight, accum);
  }
}

template <bool Fp16Scales>
void matmulQ2Block64RangeI8mmImpl(
    const std::int8_t* x_q_m4,
    const float* x_scales,
    const std::int32_t* x_sums2,
    std::size_t M,
    std::size_t K,
    const std::uint8_t* w_q2,
    const void* w_scales,
    const float* bias,
    std::size_t row_begin,
    std::size_t row_end,
    float* out,
    std::size_t out_stride,
    float accum_weight,
    bool accum) noexcept {
  const std::size_t nb = K / 64;
  const std::size_t row_qbytes = nb * 16;
  const uint8x16_t mask2 = vdupq_n_u8(0x03);

  auto writeOut = [&](std::size_t m, std::size_t r, float v) noexcept {
    if (bias) v += bias[r];
    float& dst = out[m * out_stride + r];
    if (accum) dst += accum_weight * v;
    else dst = v;
  };

  std::size_t r = row_begin;
  for (; r + 2 <= row_end; r += 2) {
    const std::uint8_t* wq0 = w_q2 + (r + 0) * row_qbytes;
    const std::uint8_t* wq1 = w_q2 + (r + 1) * row_qbytes;
    const std::size_t sb0 = (r + 0) * nb;
    const std::size_t sb1 = (r + 1) * nb;

    std::size_t m0 = 0;
    for (; m0 + 2 <= M; m0 += 2) {
      float32x4_t acc_f = vdupq_n_f32(0.0f);
      for (std::size_t b = 0; b < nb; ++b) {
        const uint8x16_t p0 = vld1q_u8(wq0 + b * 16);
        const uint8x16_t p1 = vld1q_u8(wq1 + b * 16);
        const uint8x16_t w0[4] = {
            vandq_u8(p0, mask2), vandq_u8(vshrq_n_u8(p0, 2), mask2),
            vandq_u8(vshrq_n_u8(p0, 4), mask2), vshrq_n_u8(p0, 6)};
        const uint8x16_t w1[4] = {
            vandq_u8(p1, mask2), vandq_u8(vshrq_n_u8(p1, 2), mask2),
            vandq_u8(vshrq_n_u8(p1, 4), mask2), vshrq_n_u8(p1, 6)};
        const std::int8_t* x0 = x_q_m4 + (m0 + 0) * K + b * 64;
        const std::int8_t* x1 = x_q_m4 + (m0 + 1) * K + b * 64;
        int32x4_t dot = vdupq_n_s32(0);
        for (std::size_t lane = 0; lane < 4; ++lane) {
          const int8x16_t xv0 = vld1q_s8(x0 + lane * 16);
          const int8x16_t xv1 = vld1q_s8(x1 + lane * 16);
          dot = vusmmlaq_s32(dot, pairRows64Lo(w0[lane], w1[lane]), pairTokens64Lo(xv0, xv1));
          dot = vusmmlaq_s32(dot, pairRows64Hi(w0[lane], w1[lane]), pairTokens64Hi(xv0, xv1));
        }
        const int32x4_t xsum = {
            x_sums2[(m0 + 0) * nb + b], x_sums2[(m0 + 1) * nb + b],
            x_sums2[(m0 + 0) * nb + b], x_sums2[(m0 + 1) * nb + b]};
        const float ws0 = readScaleI8mm<Fp16Scales>(w_scales, sb0 + b);
        const float ws1 = readScaleI8mm<Fp16Scales>(w_scales, sb1 + b);
        const float xs0 = x_scales[(m0 + 0) * nb + b];
        const float xs1 = x_scales[(m0 + 1) * nb + b];
        const float32x4_t sc = {xs0 * ws0, xs1 * ws0, xs0 * ws1, xs1 * ws1};
        acc_f = vfmaq_f32(acc_f, vcvtq_f32_s32(vsubq_s32(dot, xsum)), sc);
      }
      alignas(16) float res[4];
      vst1q_f32(res, acc_f);
      writeOut(m0 + 0, r + 0, res[0]);
      writeOut(m0 + 1, r + 0, res[1]);
      writeOut(m0 + 0, r + 1, res[2]);
      writeOut(m0 + 1, r + 1, res[3]);
    }
    if (m0 < M) {
      matmulQ2Block64RangeArm64Dotprod(
          x_q_m4 + m0 * K, x_scales + m0 * nb, x_sums2 + m0 * nb,
          1, K, w_q2, w_scales, Fp16Scales, bias, r, r + 2,
          out + m0 * out_stride, out_stride, accum_weight, accum);
    }
  }
  if (r < row_end) {
    matmulQ2Block64RangeArm64Dotprod(
        x_q_m4, x_scales, x_sums2, M, K, w_q2, w_scales, Fp16Scales, bias,
        r, row_end, out, out_stride, accum_weight, accum);
  }
}

#if defined(__GNUC__) || defined(__clang__)
#define MTRAN_ARM64_PREFETCH(ptr) __builtin_prefetch((ptr), 0, 1)
#else
#define MTRAN_ARM64_PREFETCH(ptr) ((void)(ptr))
#endif

// Unpacks one Q4 N8K8 block (8 rows x 64 K, 256B) into 8 K8 slices x 4 row-pairs x 16B (512B).
inline void unpackQ4N8K8BlockI8mm(const std::uint8_t* wp, std::uint8_t* dst) noexcept {
  const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
  for (std::size_t g2 = 0; g2 < 8; g2 += 2) {
    const uint8x16_t qa0 = vld1q_u8(wp + (g2 + 0) * 32 + 0);
    const uint8x16_t qb0 = vld1q_u8(wp + (g2 + 0) * 32 + 16);
    const uint8x16_t qa1 = vld1q_u8(wp + (g2 + 1) * 32 + 0);
    const uint8x16_t qb1 = vld1q_u8(wp + (g2 + 1) * 32 + 16);

    const std::size_t s_e = g2 / 2;
    const uint8x16_t wea0 = vandq_u8(qa0, mask_lo), wea1 = vandq_u8(qa1, mask_lo);
    const uint8x16_t web0 = vandq_u8(qb0, mask_lo), web1 = vandq_u8(qb1, mask_lo);
    vst1q_u8(dst + s_e * 64 + 0, pairPanel32Lo(wea0, wea1));
    vst1q_u8(dst + s_e * 64 + 16, pairPanel32Hi(wea0, wea1));
    vst1q_u8(dst + s_e * 64 + 32, pairPanel32Lo(web0, web1));
    vst1q_u8(dst + s_e * 64 + 48, pairPanel32Hi(web0, web1));

    const std::size_t s_o = 4 + s_e;
    const uint8x16_t woa0 = vshrq_n_u8(qa0, 4), woa1 = vshrq_n_u8(qa1, 4);
    const uint8x16_t wob0 = vshrq_n_u8(qb0, 4), wob1 = vshrq_n_u8(qb1, 4);
    vst1q_u8(dst + s_o * 64 + 0, pairPanel32Lo(woa0, woa1));
    vst1q_u8(dst + s_o * 64 + 16, pairPanel32Hi(woa0, woa1));
    vst1q_u8(dst + s_o * 64 + 32, pairPanel32Lo(wob0, wob1));
    vst1q_u8(dst + s_o * 64 + 48, pairPanel32Hi(wob0, wob1));
  }
}

// Unpacks one Q2 N8K16 block (8 rows x 64 K, 128B) in linear K order into 512B.
inline void unpackQ2N8K16BlockI8mm(const std::uint8_t* blk, std::uint8_t* dst) noexcept {
  const uint8x16_t mask2 = vdupq_n_u8(0x03);
  for (std::size_t g2 = 0; g2 < 4; g2 += 2) {
    const uint8x16_t qa0 = vld1q_u8(blk + (g2 + 0) * 32 + 0);
    const uint8x16_t qb0 = vld1q_u8(blk + (g2 + 0) * 32 + 16);
    const uint8x16_t qa1 = vld1q_u8(blk + (g2 + 1) * 32 + 0);
    const uint8x16_t qb1 = vld1q_u8(blk + (g2 + 1) * 32 + 16);
    auto emitLane = [&](std::size_t lane, uint8x16_t wa0, uint8x16_t wa1, uint8x16_t wb0, uint8x16_t wb1) noexcept {
      const std::size_t s = lane * 2 + (g2 / 2);
      vst1q_u8(dst + s * 64 + 0, pairPanel32Lo(wa0, wa1));
      vst1q_u8(dst + s * 64 + 16, pairPanel32Hi(wa0, wa1));
      vst1q_u8(dst + s * 64 + 32, pairPanel32Lo(wb0, wb1));
      vst1q_u8(dst + s * 64 + 48, pairPanel32Hi(wb0, wb1));
    };
    emitLane(0, vandq_u8(qa0, mask2), vandq_u8(qa1, mask2), vandq_u8(qb0, mask2), vandq_u8(qb1, mask2));
    emitLane(1, vandq_u8(vshrq_n_u8(qa0, 2), mask2), vandq_u8(vshrq_n_u8(qa1, 2), mask2),
             vandq_u8(vshrq_n_u8(qb0, 2), mask2), vandq_u8(vshrq_n_u8(qb1, 2), mask2));
    emitLane(2, vandq_u8(vshrq_n_u8(qa0, 4), mask2), vandq_u8(vshrq_n_u8(qa1, 4), mask2),
             vandq_u8(vshrq_n_u8(qb0, 4), mask2), vandq_u8(vshrq_n_u8(qb1, 4), mask2));
    emitLane(3, vshrq_n_u8(qa0, 6), vshrq_n_u8(qa1, 6), vshrq_n_u8(qb0, 6), vshrq_n_u8(qb1, 6));
  }
}

// Unpacks one Q3 N8K16 block (8 rows x 64 K, 192B) in linear K order into 512B.
inline void unpackQ3N8K16BlockI8mm(const std::uint8_t* blk, std::uint8_t* dst) noexcept {
  const std::uint8_t* hi_blk = blk + 128;
  const uint8x16_t mask2 = vdupq_n_u8(0x03);
  const uint8x16_t v4 = vdupq_n_u8(0x04);
  static constexpr std::uint8_t kBitMask[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
  static constexpr std::uint8_t kIdxLo[4][16] = {
      {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1},
      {4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5},
      {8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9},
      {12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13},
  };
  static constexpr std::uint8_t kIdxHi[4][16] = {
      {2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3},
      {6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7},
      {10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11},
      {14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15},
  };
  const uint8x16_t bitmask = vld1q_u8(kBitMask);
  for (std::size_t g2 = 0; g2 < 4; g2 += 2) {
    const uint8x16_t qa0 = vld1q_u8(blk + (g2 + 0) * 32 + 0);
    const uint8x16_t qb0 = vld1q_u8(blk + (g2 + 0) * 32 + 16);
    const uint8x16_t qa1 = vld1q_u8(blk + (g2 + 1) * 32 + 0);
    const uint8x16_t qb1 = vld1q_u8(blk + (g2 + 1) * 32 + 16);
    const uint8x16_t hi0 = vld1q_u8(hi_blk + (g2 + 0) * 16);
    const uint8x16_t hi1 = vld1q_u8(hi_blk + (g2 + 1) * 16);
    auto emitLane = [&](std::size_t lane, uint8x16_t loa0, uint8x16_t loa1, uint8x16_t lob0, uint8x16_t lob1) noexcept {
      const uint8x16_t ilo = vld1q_u8(kIdxLo[lane]);
      const uint8x16_t ihi = vld1q_u8(kIdxHi[lane]);
      const uint8x16_t wa0 = vorrq_u8(loa0, vandq_u8(vtstq_u8(vqtbl1q_u8(hi0, ilo), bitmask), v4));
      const uint8x16_t wa1 = vorrq_u8(loa1, vandq_u8(vtstq_u8(vqtbl1q_u8(hi1, ilo), bitmask), v4));
      const uint8x16_t wb0 = vorrq_u8(lob0, vandq_u8(vtstq_u8(vqtbl1q_u8(hi0, ihi), bitmask), v4));
      const uint8x16_t wb1 = vorrq_u8(lob1, vandq_u8(vtstq_u8(vqtbl1q_u8(hi1, ihi), bitmask), v4));
      const std::size_t s = lane * 2 + (g2 / 2);
      vst1q_u8(dst + s * 64 + 0, pairPanel32Lo(wa0, wa1));
      vst1q_u8(dst + s * 64 + 16, pairPanel32Hi(wa0, wa1));
      vst1q_u8(dst + s * 64 + 32, pairPanel32Lo(wb0, wb1));
      vst1q_u8(dst + s * 64 + 48, pairPanel32Hi(wb0, wb1));
    };
    emitLane(0, vandq_u8(qa0, mask2), vandq_u8(qa1, mask2), vandq_u8(qb0, mask2), vandq_u8(qb1, mask2));
    emitLane(1, vandq_u8(vshrq_n_u8(qa0, 2), mask2), vandq_u8(vshrq_n_u8(qa1, 2), mask2),
             vandq_u8(vshrq_n_u8(qb0, 2), mask2), vandq_u8(vshrq_n_u8(qb1, 2), mask2));
    emitLane(2, vandq_u8(vshrq_n_u8(qa0, 4), mask2), vandq_u8(vshrq_n_u8(qa1, 4), mask2),
             vandq_u8(vshrq_n_u8(qb0, 4), mask2), vandq_u8(vshrq_n_u8(qb1, 4), mask2));
    emitLane(3, vshrq_n_u8(qa0, 6), vshrq_n_u8(qa1, 6), vshrq_n_u8(qb0, 6), vshrq_n_u8(qb1, 6));
  }
}

// Unpacks one Q2_G16 N8K16 block (8 rows x 64 K, 160B) into signed int8_t (q - 2) * sub[g] (512B).
inline void unpackQ2G16N8K16BlockI8mm(const std::uint8_t* blk, std::uint8_t* dst) noexcept {
  const uint8x16_t mask2 = vdupq_n_u8(0x03);
  const int8x16_t v2 = vdupq_n_s8(2);
  int8x16_t sub_a[4], sub_b[4];
  for (std::size_t g = 0; g < 4; ++g) {
    const int8x8_t sv = vld1_s8(reinterpret_cast<const std::int8_t*>(blk + 128 + g * 8));
    const int8x16_t s16 = vcombine_s8(sv, sv);
    const int8x16_t sz = vzip1q_s8(s16, s16);
    sub_a[g] = vreinterpretq_s8_s16(vzip1q_s16(vreinterpretq_s16_s8(sz), vreinterpretq_s16_s8(sz)));
    sub_b[g] = vreinterpretq_s8_s16(vzip2q_s16(vreinterpretq_s16_s8(sz), vreinterpretq_s16_s8(sz)));
  }
  for (std::size_t g2 = 0; g2 < 4; g2 += 2) {
    const uint8x16_t qa0 = vld1q_u8(blk + (g2 + 0) * 32 + 0);
    const uint8x16_t qb0 = vld1q_u8(blk + (g2 + 0) * 32 + 16);
    const uint8x16_t qa1 = vld1q_u8(blk + (g2 + 1) * 32 + 0);
    const uint8x16_t qb1 = vld1q_u8(blk + (g2 + 1) * 32 + 16);
    const int8x16_t sa0 = sub_a[g2 + 0], sb0 = sub_b[g2 + 0];
    const int8x16_t sa1 = sub_a[g2 + 1], sb1 = sub_b[g2 + 1];
    auto emitLane = [&](std::size_t lane, uint8x16_t qa0_l, uint8x16_t qa1_l, uint8x16_t qb0_l, uint8x16_t qb1_l) noexcept {
      const int8x16_t wa0 = vmulq_s8(vsubq_s8(vreinterpretq_s8_u8(qa0_l), v2), sa0);
      const int8x16_t wa1 = vmulq_s8(vsubq_s8(vreinterpretq_s8_u8(qa1_l), v2), sa1);
      const int8x16_t wb0 = vmulq_s8(vsubq_s8(vreinterpretq_s8_u8(qb0_l), v2), sb0);
      const int8x16_t wb1 = vmulq_s8(vsubq_s8(vreinterpretq_s8_u8(qb1_l), v2), sb1);
      const std::size_t s = lane * 2 + (g2 / 2);
      vst1q_s8(reinterpret_cast<std::int8_t*>(dst + s * 64 + 0), pairPanelS32Lo(wa0, wa1));
      vst1q_s8(reinterpret_cast<std::int8_t*>(dst + s * 64 + 16), pairPanelS32Hi(wa0, wa1));
      vst1q_s8(reinterpret_cast<std::int8_t*>(dst + s * 64 + 32), pairPanelS32Lo(wb0, wb1));
      vst1q_s8(reinterpret_cast<std::int8_t*>(dst + s * 64 + 48), pairPanelS32Hi(wb0, wb1));
    };
    emitLane(0, vandq_u8(qa0, mask2), vandq_u8(qa1, mask2), vandq_u8(qb0, mask2), vandq_u8(qb1, mask2));
    emitLane(1, vandq_u8(vshrq_n_u8(qa0, 2), mask2), vandq_u8(vshrq_n_u8(qa1, 2), mask2),
             vandq_u8(vshrq_n_u8(qb0, 2), mask2), vandq_u8(vshrq_n_u8(qb1, 2), mask2));
    emitLane(2, vandq_u8(vshrq_n_u8(qa0, 4), mask2), vandq_u8(vshrq_n_u8(qa1, 4), mask2),
             vandq_u8(vshrq_n_u8(qb0, 4), mask2), vandq_u8(vshrq_n_u8(qb1, 4), mask2));
    emitLane(3, vshrq_n_u8(qa0, 6), vshrq_n_u8(qa1, 6), vshrq_n_u8(qb0, 6), vshrq_n_u8(qb1, 6));
  }
}

// L1 pre-unpacked I8MM tile GEMM shared by Q4 N8K8, Q3 N8K16, Q2 N8K16, Q2_G16 N8K16, and N8K8 shortlist LM head for even M >= 4.
template <std::size_t BlockBytes, int ZpShift, bool SignedW = false, typename UnpackFn, typename GetXFn, typename GetXsFn, typename GetXsumFn, typename WritePairFn>
void matmulN8L1TiledI8mm(
    std::size_t M_even,
    std::size_t K,
    const std::uint8_t* w_packed,
    const std::uint16_t* w_scales_t,
    std::size_t row_begin,
    std::size_t row_end,
    UnpackFn&& unpack_block,
    GetXFn&& get_x,
    GetXsFn&& get_xs,
    GetXsumFn&& get_xsum,
    WritePairFn&& write_pair) noexcept {
  constexpr std::size_t kKBlocksPerTile = 32;  // 32 * 512B = 16KB unpacked L1 panel tile
  constexpr std::size_t kMChunk = 64;          // 64 * 8 * 4B = 2KB stack accumulator tile
  const std::size_t nb = K / 64;

  alignas(64) std::uint8_t w_unpacked[kKBlocksPerTile * 512];
  alignas(64) float w_scales_f32[kKBlocksPerTile * 8];
  alignas(64) float acc_buf[(kMChunk / 2) * 16];

  for (std::size_t m_base = 0; m_base < M_even; m_base += kMChunk) {
    const std::size_t m_cnt = std::min<std::size_t>(kMChunk, M_even - m_base);
    for (std::size_t r = row_begin; r < row_end; r += 8) {
      const std::size_t rn = r / 8;
      const std::size_t r_lim = std::min<std::size_t>(8, row_end - r);
      const std::uint8_t* wp_base = w_packed + rn * nb * BlockBytes;
      const std::uint16_t* ws_base = w_scales_t + rn * nb * 8;

      for (std::size_t b_base = 0; b_base < nb; b_base += kKBlocksPerTile) {
        const std::size_t b_cnt = std::min<std::size_t>(kKBlocksPerTile, nb - b_base);
        const bool first_k = (b_base == 0);
        const bool last_k = (b_base + b_cnt == nb);

        for (std::size_t b = 0; b < b_cnt; ++b) {
          const std::uint8_t* src_b = wp_base + (b_base + b) * BlockBytes;
          if (b + 2 < b_cnt) MTRAN_ARM64_PREFETCH(src_b + 2 * BlockBytes);
          unpack_block(src_b, w_unpacked + b * 512);
          float32x4_t w0, w1;
          loadF16x8I8mm(ws_base + (b_base + b) * 8, w0, w1);
          vst1q_f32(w_scales_f32 + b * 8 + 0, w0);
          vst1q_f32(w_scales_f32 + b * 8 + 4, w1);
        }

        std::size_t m_off = 0;
        for (; m_off + 4 <= m_cnt; m_off += 4) {
          const std::int8_t* xp0 = get_x(m_base + m_off + 0) + b_base * 64;
          const std::int8_t* xp1 = get_x(m_base + m_off + 1) + b_base * 64;
          const std::int8_t* xp2 = get_x(m_base + m_off + 2) + b_base * 64;
          const std::int8_t* xp3 = get_x(m_base + m_off + 3) + b_base * 64;
          const float* xs0 = get_xs(m_base + m_off + 0) + b_base;
          const float* xs1 = get_xs(m_base + m_off + 1) + b_base;
          const float* xs2 = get_xs(m_base + m_off + 2) + b_base;
          const float* xs3 = get_xs(m_base + m_off + 3) + b_base;
          const std::int32_t* xsum0 = nullptr;
          const std::int32_t* xsum1 = nullptr;
          const std::int32_t* xsum2 = nullptr;
          const std::int32_t* xsum3 = nullptr;
          if constexpr (!SignedW) {
            xsum0 = get_xsum(m_base + m_off + 0) + b_base;
            xsum1 = get_xsum(m_base + m_off + 1) + b_base;
            xsum2 = get_xsum(m_base + m_off + 2) + b_base;
            xsum3 = get_xsum(m_base + m_off + 3) + b_base;
          } else {
            (void)get_xsum;
          }

          float32x4_t f01_a, f23_a, f45_a, f67_a;
          float32x4_t f01_b, f23_b, f45_b, f67_b;
          if (first_k) {
            f01_a = f23_a = f45_a = f67_a = vdupq_n_f32(0.0f);
            f01_b = f23_b = f45_b = f67_b = vdupq_n_f32(0.0f);
          } else {
            const float* ab = acc_buf + (m_off / 2) * 16;
            f01_a = vld1q_f32(ab + 0);
            f23_a = vld1q_f32(ab + 4);
            f45_a = vld1q_f32(ab + 8);
            f67_a = vld1q_f32(ab + 12);
            f01_b = vld1q_f32(ab + 16);
            f23_b = vld1q_f32(ab + 20);
            f45_b = vld1q_f32(ab + 24);
            f67_b = vld1q_f32(ab + 28);
          }

          for (std::size_t b = 0; b < b_cnt; ++b) {
            const std::uint8_t* w_blk = w_unpacked + b * 512;
            int32x4_t c01_a = vdupq_n_s32(0), c23_a = vdupq_n_s32(0);
            int32x4_t c45_a = vdupq_n_s32(0), c67_a = vdupq_n_s32(0);
            int32x4_t c01_b = vdupq_n_s32(0), c23_b = vdupq_n_s32(0);
            int32x4_t c45_b = vdupq_n_s32(0), c67_b = vdupq_n_s32(0);

            for (std::size_t k4 = 0; k4 < 4; ++k4) {
              const int8x16_t xm0 = vld1q_s8(xp0 + b * 64 + k4 * 16);
              const int8x16_t xm1 = vld1q_s8(xp1 + b * 64 + k4 * 16);
              const int8x16_t xm2 = vld1q_s8(xp2 + b * 64 + k4 * 16);
              const int8x16_t xm3 = vld1q_s8(xp3 + b * 64 + k4 * 16);
              const int8x16_t xa0 = pairTokens64Lo(xm0, xm1);
              const int8x16_t xa1 = pairTokens64Hi(xm0, xm1);
              const int8x16_t xb0 = pairTokens64Lo(xm2, xm3);
              const int8x16_t xb1 = pairTokens64Hi(xm2, xm3);

              const std::uint8_t* wk0 = w_blk + k4 * 128;
              const uint8x16_t w0_01 = vld1q_u8(wk0 + 0);
              const uint8x16_t w0_23 = vld1q_u8(wk0 + 16);
              const uint8x16_t w0_45 = vld1q_u8(wk0 + 32);
              const uint8x16_t w0_67 = vld1q_u8(wk0 + 48);
              if constexpr (SignedW) {
                c01_a = vmmlaq_s32(c01_a, vreinterpretq_s8_u8(w0_01), xa0);
                c23_a = vmmlaq_s32(c23_a, vreinterpretq_s8_u8(w0_23), xa0);
                c45_a = vmmlaq_s32(c45_a, vreinterpretq_s8_u8(w0_45), xa0);
                c67_a = vmmlaq_s32(c67_a, vreinterpretq_s8_u8(w0_67), xa0);
                c01_b = vmmlaq_s32(c01_b, vreinterpretq_s8_u8(w0_01), xb0);
                c23_b = vmmlaq_s32(c23_b, vreinterpretq_s8_u8(w0_23), xb0);
                c45_b = vmmlaq_s32(c45_b, vreinterpretq_s8_u8(w0_45), xb0);
                c67_b = vmmlaq_s32(c67_b, vreinterpretq_s8_u8(w0_67), xb0);
              } else {
                c01_a = vusmmlaq_s32(c01_a, w0_01, xa0);
                c23_a = vusmmlaq_s32(c23_a, w0_23, xa0);
                c45_a = vusmmlaq_s32(c45_a, w0_45, xa0);
                c67_a = vusmmlaq_s32(c67_a, w0_67, xa0);
                c01_b = vusmmlaq_s32(c01_b, w0_01, xb0);
                c23_b = vusmmlaq_s32(c23_b, w0_23, xb0);
                c45_b = vusmmlaq_s32(c45_b, w0_45, xb0);
                c67_b = vusmmlaq_s32(c67_b, w0_67, xb0);
              }

              const std::uint8_t* wk1 = wk0 + 64;
              const uint8x16_t w1_01 = vld1q_u8(wk1 + 0);
              const uint8x16_t w1_23 = vld1q_u8(wk1 + 16);
              const uint8x16_t w1_45 = vld1q_u8(wk1 + 32);
              const uint8x16_t w1_67 = vld1q_u8(wk1 + 48);
              if constexpr (SignedW) {
                c01_a = vmmlaq_s32(c01_a, vreinterpretq_s8_u8(w1_01), xa1);
                c23_a = vmmlaq_s32(c23_a, vreinterpretq_s8_u8(w1_23), xa1);
                c45_a = vmmlaq_s32(c45_a, vreinterpretq_s8_u8(w1_45), xa1);
                c67_a = vmmlaq_s32(c67_a, vreinterpretq_s8_u8(w1_67), xa1);
                c01_b = vmmlaq_s32(c01_b, vreinterpretq_s8_u8(w1_01), xb1);
                c23_b = vmmlaq_s32(c23_b, vreinterpretq_s8_u8(w1_23), xb1);
                c45_b = vmmlaq_s32(c45_b, vreinterpretq_s8_u8(w1_45), xb1);
                c67_b = vmmlaq_s32(c67_b, vreinterpretq_s8_u8(w1_67), xb1);
              } else {
                c01_a = vusmmlaq_s32(c01_a, w1_01, xa1);
                c23_a = vusmmlaq_s32(c23_a, w1_23, xa1);
                c45_a = vusmmlaq_s32(c45_a, w1_45, xa1);
                c67_a = vusmmlaq_s32(c67_a, w1_67, xa1);
                c01_b = vusmmlaq_s32(c01_b, w1_01, xb1);
                c23_b = vusmmlaq_s32(c23_b, w1_23, xb1);
                c45_b = vusmmlaq_s32(c45_b, w1_45, xb1);
                c67_b = vusmmlaq_s32(c67_b, w1_67, xb1);
              }
            }

            const float32x4_t w0 = vld1q_f32(w_scales_f32 + b * 8 + 0);
            const float32x4_t w1 = vld1q_f32(w_scales_f32 + b * 8 + 4);
            const float32x4_t ws01 = vzip1q_f32(w0, w0);
            const float32x4_t ws23 = vzip2q_f32(w0, w0);
            const float32x4_t ws45 = vzip1q_f32(w1, w1);
            const float32x4_t ws67 = vzip2q_f32(w1, w1);
            const float32x4_t vxs_a = {xs0[b], xs1[b], xs0[b], xs1[b]};
            const float32x4_t vxs_b = {xs2[b], xs3[b], xs2[b], xs3[b]};

            if constexpr (SignedW) {
              f01_a = vfmaq_f32(f01_a, vcvtq_f32_s32(c01_a), vmulq_f32(vxs_a, ws01));
              f23_a = vfmaq_f32(f23_a, vcvtq_f32_s32(c23_a), vmulq_f32(vxs_a, ws23));
              f45_a = vfmaq_f32(f45_a, vcvtq_f32_s32(c45_a), vmulq_f32(vxs_a, ws45));
              f67_a = vfmaq_f32(f67_a, vcvtq_f32_s32(c67_a), vmulq_f32(vxs_a, ws67));
              f01_b = vfmaq_f32(f01_b, vcvtq_f32_s32(c01_b), vmulq_f32(vxs_b, ws01));
              f23_b = vfmaq_f32(f23_b, vcvtq_f32_s32(c23_b), vmulq_f32(vxs_b, ws23));
              f45_b = vfmaq_f32(f45_b, vcvtq_f32_s32(c45_b), vmulq_f32(vxs_b, ws45));
              f67_b = vfmaq_f32(f67_b, vcvtq_f32_s32(c67_b), vmulq_f32(vxs_b, ws67));
            } else {
              const std::int32_t s0 = xsum0[b] << ZpShift;
              const std::int32_t s1 = xsum1[b] << ZpShift;
              const std::int32_t s2 = xsum2[b] << ZpShift;
              const std::int32_t s3 = xsum3[b] << ZpShift;
              const int32x4_t xsum_a = {s0, s1, s0, s1};
              const int32x4_t xsum_b = {s2, s3, s2, s3};

              f01_a = vfmaq_f32(f01_a, vcvtq_f32_s32(vsubq_s32(c01_a, xsum_a)), vmulq_f32(vxs_a, ws01));
              f23_a = vfmaq_f32(f23_a, vcvtq_f32_s32(vsubq_s32(c23_a, xsum_a)), vmulq_f32(vxs_a, ws23));
              f45_a = vfmaq_f32(f45_a, vcvtq_f32_s32(vsubq_s32(c45_a, xsum_a)), vmulq_f32(vxs_a, ws45));
              f67_a = vfmaq_f32(f67_a, vcvtq_f32_s32(vsubq_s32(c67_a, xsum_a)), vmulq_f32(vxs_a, ws67));
              f01_b = vfmaq_f32(f01_b, vcvtq_f32_s32(vsubq_s32(c01_b, xsum_b)), vmulq_f32(vxs_b, ws01));
              f23_b = vfmaq_f32(f23_b, vcvtq_f32_s32(vsubq_s32(c23_b, xsum_b)), vmulq_f32(vxs_b, ws23));
              f45_b = vfmaq_f32(f45_b, vcvtq_f32_s32(vsubq_s32(c45_b, xsum_b)), vmulq_f32(vxs_b, ws45));
              f67_b = vfmaq_f32(f67_b, vcvtq_f32_s32(vsubq_s32(c67_b, xsum_b)), vmulq_f32(vxs_b, ws67));
            }
          }

          if (!last_k) {
            float* ab = acc_buf + (m_off / 2) * 16;
            vst1q_f32(ab + 0, f01_a);
            vst1q_f32(ab + 4, f23_a);
            vst1q_f32(ab + 8, f45_a);
            vst1q_f32(ab + 12, f67_a);
            vst1q_f32(ab + 16, f01_b);
            vst1q_f32(ab + 20, f23_b);
            vst1q_f32(ab + 24, f45_b);
            vst1q_f32(ab + 28, f67_b);
          } else {
            write_pair(m_base + m_off + 0, r, r_lim, f01_a, f23_a, f45_a, f67_a);
            write_pair(m_base + m_off + 2, r, r_lim, f01_b, f23_b, f45_b, f67_b);
          }
        }

        if (m_off + 2 <= m_cnt) {
          const std::int8_t* xp0 = get_x(m_base + m_off + 0) + b_base * 64;
          const std::int8_t* xp1 = get_x(m_base + m_off + 1) + b_base * 64;
          const float* xs0 = get_xs(m_base + m_off + 0) + b_base;
          const float* xs1 = get_xs(m_base + m_off + 1) + b_base;
          const std::int32_t* xsum0 = nullptr;
          const std::int32_t* xsum1 = nullptr;
          if constexpr (!SignedW) {
            xsum0 = get_xsum(m_base + m_off + 0) + b_base;
            xsum1 = get_xsum(m_base + m_off + 1) + b_base;
          }

          float32x4_t f01, f23, f45, f67;
          if (first_k) {
            f01 = f23 = f45 = f67 = vdupq_n_f32(0.0f);
          } else {
            const float* ab = acc_buf + (m_off / 2) * 16;
            f01 = vld1q_f32(ab + 0);
            f23 = vld1q_f32(ab + 4);
            f45 = vld1q_f32(ab + 8);
            f67 = vld1q_f32(ab + 12);
          }

          for (std::size_t b = 0; b < b_cnt; ++b) {
            const std::uint8_t* w_blk = w_unpacked + b * 512;
            int32x4_t c01 = vdupq_n_s32(0), c23 = vdupq_n_s32(0);
            int32x4_t c45 = vdupq_n_s32(0), c67 = vdupq_n_s32(0);

            for (std::size_t k4 = 0; k4 < 4; ++k4) {
              const int8x16_t xm0 = vld1q_s8(xp0 + b * 64 + k4 * 16);
              const int8x16_t xm1 = vld1q_s8(xp1 + b * 64 + k4 * 16);
              const int8x16_t xa0 = pairTokens64Lo(xm0, xm1);
              const int8x16_t xa1 = pairTokens64Hi(xm0, xm1);
              const std::uint8_t* wk0 = w_blk + k4 * 128;
              const std::uint8_t* wk1 = wk0 + 64;
              if constexpr (SignedW) {
                c01 = vmmlaq_s32(c01, vld1q_s8(reinterpret_cast<const std::int8_t*>(wk0 + 0)), xa0);
                c23 = vmmlaq_s32(c23, vld1q_s8(reinterpret_cast<const std::int8_t*>(wk0 + 16)), xa0);
                c45 = vmmlaq_s32(c45, vld1q_s8(reinterpret_cast<const std::int8_t*>(wk0 + 32)), xa0);
                c67 = vmmlaq_s32(c67, vld1q_s8(reinterpret_cast<const std::int8_t*>(wk0 + 48)), xa0);
                c01 = vmmlaq_s32(c01, vld1q_s8(reinterpret_cast<const std::int8_t*>(wk1 + 0)), xa1);
                c23 = vmmlaq_s32(c23, vld1q_s8(reinterpret_cast<const std::int8_t*>(wk1 + 16)), xa1);
                c45 = vmmlaq_s32(c45, vld1q_s8(reinterpret_cast<const std::int8_t*>(wk1 + 32)), xa1);
                c67 = vmmlaq_s32(c67, vld1q_s8(reinterpret_cast<const std::int8_t*>(wk1 + 48)), xa1);
              } else {
                c01 = vusmmlaq_s32(c01, vld1q_u8(wk0 + 0), xa0);
                c23 = vusmmlaq_s32(c23, vld1q_u8(wk0 + 16), xa0);
                c45 = vusmmlaq_s32(c45, vld1q_u8(wk0 + 32), xa0);
                c67 = vusmmlaq_s32(c67, vld1q_u8(wk0 + 48), xa0);
                c01 = vusmmlaq_s32(c01, vld1q_u8(wk1 + 0), xa1);
                c23 = vusmmlaq_s32(c23, vld1q_u8(wk1 + 16), xa1);
                c45 = vusmmlaq_s32(c45, vld1q_u8(wk1 + 32), xa1);
                c67 = vusmmlaq_s32(c67, vld1q_u8(wk1 + 48), xa1);
              }
            }

            const float32x4_t w0 = vld1q_f32(w_scales_f32 + b * 8 + 0);
            const float32x4_t w1 = vld1q_f32(w_scales_f32 + b * 8 + 4);
            const float32x4_t vxs_a = {xs0[b], xs1[b], xs0[b], xs1[b]};

            if constexpr (SignedW) {
              f01 = vfmaq_f32(f01, vcvtq_f32_s32(c01), vmulq_f32(vxs_a, vzip1q_f32(w0, w0)));
              f23 = vfmaq_f32(f23, vcvtq_f32_s32(c23), vmulq_f32(vxs_a, vzip2q_f32(w0, w0)));
              f45 = vfmaq_f32(f45, vcvtq_f32_s32(c45), vmulq_f32(vxs_a, vzip1q_f32(w1, w1)));
              f67 = vfmaq_f32(f67, vcvtq_f32_s32(c67), vmulq_f32(vxs_a, vzip2q_f32(w1, w1)));
            } else {
              const std::int32_t s0 = xsum0[b] << ZpShift;
              const std::int32_t s1 = xsum1[b] << ZpShift;
              const int32x4_t xsum_a = {s0, s1, s0, s1};

              f01 = vfmaq_f32(f01, vcvtq_f32_s32(vsubq_s32(c01, xsum_a)), vmulq_f32(vxs_a, vzip1q_f32(w0, w0)));
              f23 = vfmaq_f32(f23, vcvtq_f32_s32(vsubq_s32(c23, xsum_a)), vmulq_f32(vxs_a, vzip2q_f32(w0, w0)));
              f45 = vfmaq_f32(f45, vcvtq_f32_s32(vsubq_s32(c45, xsum_a)), vmulq_f32(vxs_a, vzip1q_f32(w1, w1)));
              f67 = vfmaq_f32(f67, vcvtq_f32_s32(vsubq_s32(c67, xsum_a)), vmulq_f32(vxs_a, vzip2q_f32(w1, w1)));
            }
          }

          if (!last_k) {
            float* ab = acc_buf + (m_off / 2) * 16;
            vst1q_f32(ab + 0, f01);
            vst1q_f32(ab + 4, f23);
            vst1q_f32(ab + 8, f45);
            vst1q_f32(ab + 12, f67);
          } else {
            write_pair(m_base + m_off + 0, r, r_lim, f01, f23, f45, f67);
          }
        }
      }
    }
  }
}

}  // namespace

void lmHeadN8K8ScoreTileArm64I8mm(
    const std::int8_t* const* x_q_eo,
    const float* const* x_scales,
    const std::int32_t* const* x_sums8,
    std::size_t K_tile,
    std::size_t H,
    const std::uint8_t* w_n8k8,
    const std::uint16_t* w_scales_t,
    std::size_t begin,
    std::size_t end,
    float* out_logits,
    std::size_t out_stride) noexcept {
  if (K_tile < 2) {
    lmHeadN8K8ScoreTileArm64Dotprod(
        x_q_eo, x_scales, x_sums8, K_tile, H, w_n8k8, w_scales_t, begin, end, out_logits, out_stride);
    return;
  }
  if (K_tile >= 4) {
    const std::size_t K_even = K_tile & ~std::size_t(1);
    matmulN8L1TiledI8mm<256, 0>(
        K_even, H, w_n8k8, w_scales_t, begin, end,
        unpackQ4N8K8BlockI8mm,
        [&](std::size_t m) noexcept { return x_q_eo[m]; },
        [&](std::size_t m) noexcept { return x_scales[m]; },
        [&](std::size_t m) noexcept { return x_sums8[m]; },
        [&](std::size_t k0, std::size_t r, std::size_t r_lim,
            float32x4_t f01, float32x4_t f23, float32x4_t f45, float32x4_t f67) noexcept {
          alignas(16) float tmp[16];
          vst1q_f32(tmp + 0, f01);
          vst1q_f32(tmp + 4, f23);
          vst1q_f32(tmp + 8, f45);
          vst1q_f32(tmp + 12, f67);
          for (std::size_t i = 0; i < r_lim; ++i) {
            out_logits[(k0 + 0) * out_stride + (r + i - begin)] = tmp[i * 2 + 0];
            out_logits[(k0 + 1) * out_stride + (r + i - begin)] = tmp[i * 2 + 1];
          }
        });
    if ((K_tile & 1) != 0) {
      const std::size_t last_k = K_tile - 1;
      lmHeadN8K8ScoreTileArm64Dotprod(
          x_q_eo + last_k, x_scales + last_k, x_sums8 + last_k, 1, H, w_n8k8, w_scales_t,
          begin, end, out_logits + last_k * out_stride, out_stride);
    }
    return;
  }
  const std::size_t nb = H / 64;
  const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
  for (std::size_t r = begin; r < end; r += 8) {
    const std::size_t rn = r / 8;
    const std::size_t r_lim = std::min<std::size_t>(8, end - r);
    const std::uint8_t* wp_base = w_n8k8 + rn * nb * 256;
    const std::uint16_t* ws_base = w_scales_t + rn * nb * 8;
    std::size_t k0 = 0;
    for (; k0 + 2 <= K_tile; k0 += 2) {
      float32x4_t f01 = vdupq_n_f32(0.0f), f23 = vdupq_n_f32(0.0f);
      float32x4_t f45 = vdupq_n_f32(0.0f), f67 = vdupq_n_f32(0.0f);
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* wp = wp_base + b * 256;
        int32x4_t c01 = vdupq_n_s32(0), c23 = vdupq_n_s32(0);
        int32x4_t c45 = vdupq_n_s32(0), c67 = vdupq_n_s32(0);
        for (std::size_t g2 = 0; g2 < 8; g2 += 2) {
          const uint8x16_t qa0 = vld1q_u8(wp + (g2 + 0) * 32 + 0);
          const uint8x16_t qb0 = vld1q_u8(wp + (g2 + 0) * 32 + 16);
          const uint8x16_t qa1 = vld1q_u8(wp + (g2 + 1) * 32 + 0);
          const uint8x16_t qb1 = vld1q_u8(wp + (g2 + 1) * 32 + 16);
          const int8x16_t xe = load8Pair(x_q_eo[k0 + 0] + b * 64 + g2 * 4, x_q_eo[k0 + 1] + b * 64 + g2 * 4);
          const int8x16_t xo = load8Pair(x_q_eo[k0 + 0] + b * 64 + 32 + g2 * 4, x_q_eo[k0 + 1] + b * 64 + 32 + g2 * 4);

          const uint8x16_t wea0 = vandq_u8(qa0, mask_lo), wea1 = vandq_u8(qa1, mask_lo);
          const uint8x16_t woa0 = vshrq_n_u8(qa0, 4), woa1 = vshrq_n_u8(qa1, 4);
          const uint8x16_t web0 = vandq_u8(qb0, mask_lo), web1 = vandq_u8(qb1, mask_lo);
          const uint8x16_t wob0 = vshrq_n_u8(qb0, 4), wob1 = vshrq_n_u8(qb1, 4);

          c01 = vusmmlaq_s32(c01, pairPanel32Lo(wea0, wea1), xe);
          c01 = vusmmlaq_s32(c01, pairPanel32Lo(woa0, woa1), xo);
          c23 = vusmmlaq_s32(c23, pairPanel32Hi(wea0, wea1), xe);
          c23 = vusmmlaq_s32(c23, pairPanel32Hi(woa0, woa1), xo);
          c45 = vusmmlaq_s32(c45, pairPanel32Lo(web0, web1), xe);
          c45 = vusmmlaq_s32(c45, pairPanel32Lo(wob0, wob1), xo);
          c67 = vusmmlaq_s32(c67, pairPanel32Hi(web0, web1), xe);
          c67 = vusmmlaq_s32(c67, pairPanel32Hi(wob0, wob1), xo);
        }
        float32x4_t w0, w1;
        loadF16x8I8mm(ws_base + b * 8, w0, w1);
        const int32x4_t xsum = {x_sums8[k0 + 0][b], x_sums8[k0 + 1][b], x_sums8[k0 + 0][b], x_sums8[k0 + 1][b]};
        const float32x4_t vxs = {x_scales[k0 + 0][b], x_scales[k0 + 1][b], x_scales[k0 + 0][b], x_scales[k0 + 1][b]};
        const float32x4_t ws01 = vzip1q_f32(w0, w0);
        const float32x4_t ws23 = vzip2q_f32(w0, w0);
        const float32x4_t ws45 = vzip1q_f32(w1, w1);
        const float32x4_t ws67 = vzip2q_f32(w1, w1);
        f01 = vfmaq_f32(f01, vcvtq_f32_s32(vsubq_s32(c01, xsum)), vmulq_f32(vxs, ws01));
        f23 = vfmaq_f32(f23, vcvtq_f32_s32(vsubq_s32(c23, xsum)), vmulq_f32(vxs, ws23));
        f45 = vfmaq_f32(f45, vcvtq_f32_s32(vsubq_s32(c45, xsum)), vmulq_f32(vxs, ws45));
        f67 = vfmaq_f32(f67, vcvtq_f32_s32(vsubq_s32(c67, xsum)), vmulq_f32(vxs, ws67));
      }
      alignas(16) float tmp[16];
      vst1q_f32(tmp + 0, f01);
      vst1q_f32(tmp + 4, f23);
      vst1q_f32(tmp + 8, f45);
      vst1q_f32(tmp + 12, f67);
      for (std::size_t i = 0; i < r_lim; ++i) {
        out_logits[(k0 + 0) * out_stride + (r + i - begin)] = tmp[i * 2 + 0];
        out_logits[(k0 + 1) * out_stride + (r + i - begin)] = tmp[i * 2 + 1];
      }
    }
    if (k0 < K_tile) {
      lmHeadN8K8ScoreTileArm64Dotprod(
          x_q_eo + k0, x_scales + k0, x_sums8 + k0, 1, H, w_n8k8, w_scales_t,
          r, std::min(end, r + 8), out_logits + k0 * out_stride + (r - begin), out_stride);
    }
  }
}

void matmulQ4Block64RangeArm64I8mm(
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
  if (fp16_scales) {
    matmulQ4Block64RangeI8mmImpl<true>(x_q_eo, x_scales, x_sums8, M, K, w_q4, w_scales, bias, row_begin, row_end, out, out_stride, accum_weight, accum);
  } else {
    matmulQ4Block64RangeI8mmImpl<false>(x_q_eo, x_scales, x_sums8, M, K, w_q4, w_scales, bias, row_begin, row_end, out, out_stride, accum_weight, accum);
  }
}

void matmulQ3Block64RangeArm64I8mm(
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
  if (fp16_scales) {
    matmulQ3Block64RangeI8mmImpl<true>(x_q_m4, x_scales, x_sums2, M, K, w_q3, w_scales, bias, row_begin, row_end, out, out_stride, accum_weight, accum);
  } else {
    matmulQ3Block64RangeI8mmImpl<false>(x_q_m4, x_scales, x_sums2, M, K, w_q3, w_scales, bias, row_begin, row_end, out, out_stride, accum_weight, accum);
  }
}

void matmulQ2Block64RangeArm64I8mm(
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
  if (fp16_scales) {
    matmulQ2Block64RangeI8mmImpl<true>(x_q_m4, x_scales, x_sums2, M, K, w_q2, w_scales, bias, row_begin, row_end, out, out_stride, accum_weight, accum);
  } else {
    matmulQ2Block64RangeI8mmImpl<false>(x_q_m4, x_scales, x_sums2, M, K, w_q2, w_scales, bias, row_begin, row_end, out, out_stride, accum_weight, accum);
  }
}

void matmulQ4N8K8RangeArm64I8mm(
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
  if (M < 2) {
    matmulQ4N8K8RangeArm64Dotprod(
        x_q_eo, x_scales, x_sums8, M, K, w_n8k8, w_scales_t, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
  }
  const std::size_t nb = K / 64;
  auto writePair = [&](std::size_t m0, std::size_t r, std::size_t r_lim,
                       float32x4_t f01, float32x4_t f23, float32x4_t f45, float32x4_t f67) noexcept {
    alignas(16) float tmp[16];
    vst1q_f32(tmp + 0, f01);
    vst1q_f32(tmp + 4, f23);
    vst1q_f32(tmp + 8, f45);
    vst1q_f32(tmp + 12, f67);
    for (std::size_t i = 0; i < r_lim; ++i) {
      const float bv = bias ? bias[r + i] : 0.0f;
      const float v0 = tmp[i * 2 + 0] + bv;
      const float v1 = tmp[i * 2 + 1] + bv;
      float& d0 = out[(m0 + 0) * out_stride + r + i];
      float& d1 = out[(m0 + 1) * out_stride + r + i];
      if (accum) {
        d0 += accum_weight * v0;
        d1 += accum_weight * v1;
      } else {
        d0 = v0;
        d1 = v1;
      }
    }
  };

  if (M >= 4) {
    const std::size_t M_even = M & ~std::size_t(1);
    matmulN8L1TiledI8mm<256, 0>(
        M_even, K, w_n8k8, w_scales_t, row_begin, row_end,
        unpackQ4N8K8BlockI8mm,
        [&](std::size_t m) noexcept { return x_q_eo + m * K; },
        [&](std::size_t m) noexcept { return x_scales + m * nb; },
        [&](std::size_t m) noexcept { return x_sums8 + m * nb; },
        writePair);
    if ((M & 1) != 0) {
      const std::size_t last_m = M - 1;
      matmulQ4N8K8RangeArm64Dotprod(
          x_q_eo + last_m * K, x_scales + last_m * nb, x_sums8 + last_m * nb, 1, K, w_n8k8, w_scales_t,
          bias, row_begin, row_end, out + last_m * out_stride, out_stride, accum_weight, accum);
    }
    return;
  }

  const uint8x16_t mask_lo = vdupq_n_u8(0x0F);

  for (std::size_t r = row_begin; r < row_end; r += 8) {
    const std::size_t rn = r / 8;
    const std::size_t r_lim = std::min<std::size_t>(8, row_end - r);
    const std::uint8_t* wp_base = w_n8k8 + rn * nb * 256;
    const std::uint16_t* ws_base = w_scales_t + rn * nb * 8;
    std::size_t m0 = 0;
    for (; m0 + 2 <= M; m0 += 2) {
      float32x4_t f01 = vdupq_n_f32(0.0f), f23 = vdupq_n_f32(0.0f);
      float32x4_t f45 = vdupq_n_f32(0.0f), f67 = vdupq_n_f32(0.0f);
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* wp = wp_base + b * 256;
        int32x4_t c01 = vdupq_n_s32(0), c23 = vdupq_n_s32(0);
        int32x4_t c45 = vdupq_n_s32(0), c67 = vdupq_n_s32(0);
        for (std::size_t g2 = 0; g2 < 8; g2 += 2) {
          const uint8x16_t qa0 = vld1q_u8(wp + (g2 + 0) * 32 + 0);
          const uint8x16_t qb0 = vld1q_u8(wp + (g2 + 0) * 32 + 16);
          const uint8x16_t qa1 = vld1q_u8(wp + (g2 + 1) * 32 + 0);
          const uint8x16_t qb1 = vld1q_u8(wp + (g2 + 1) * 32 + 16);
          const int8x16_t xe = load8Pair(x_q_eo + (m0 + 0) * K + b * 64 + g2 * 4,
                                         x_q_eo + (m0 + 1) * K + b * 64 + g2 * 4);
          const int8x16_t xo = load8Pair(x_q_eo + (m0 + 0) * K + b * 64 + 32 + g2 * 4,
                                         x_q_eo + (m0 + 1) * K + b * 64 + 32 + g2 * 4);

          const uint8x16_t wea0 = vandq_u8(qa0, mask_lo), wea1 = vandq_u8(qa1, mask_lo);
          const uint8x16_t woa0 = vshrq_n_u8(qa0, 4), woa1 = vshrq_n_u8(qa1, 4);
          const uint8x16_t web0 = vandq_u8(qb0, mask_lo), web1 = vandq_u8(qb1, mask_lo);
          const uint8x16_t wob0 = vshrq_n_u8(qb0, 4), wob1 = vshrq_n_u8(qb1, 4);

          c01 = vusmmlaq_s32(c01, pairPanel32Lo(wea0, wea1), xe);
          c01 = vusmmlaq_s32(c01, pairPanel32Lo(woa0, woa1), xo);
          c23 = vusmmlaq_s32(c23, pairPanel32Hi(wea0, wea1), xe);
          c23 = vusmmlaq_s32(c23, pairPanel32Hi(woa0, woa1), xo);
          c45 = vusmmlaq_s32(c45, pairPanel32Lo(web0, web1), xe);
          c45 = vusmmlaq_s32(c45, pairPanel32Lo(wob0, wob1), xo);
          c67 = vusmmlaq_s32(c67, pairPanel32Hi(web0, web1), xe);
          c67 = vusmmlaq_s32(c67, pairPanel32Hi(wob0, wob1), xo);
        }
        float32x4_t w0, w1;
        loadF16x8I8mm(ws_base + b * 8, w0, w1);
        const int32x4_t xsum = {
            x_sums8[(m0 + 0) * nb + b], x_sums8[(m0 + 1) * nb + b],
            x_sums8[(m0 + 0) * nb + b], x_sums8[(m0 + 1) * nb + b]};
        const float32x4_t vxs = {
            x_scales[(m0 + 0) * nb + b], x_scales[(m0 + 1) * nb + b],
            x_scales[(m0 + 0) * nb + b], x_scales[(m0 + 1) * nb + b]};
        f01 = vfmaq_f32(f01, vcvtq_f32_s32(vsubq_s32(c01, xsum)), vmulq_f32(vxs, vzip1q_f32(w0, w0)));
        f23 = vfmaq_f32(f23, vcvtq_f32_s32(vsubq_s32(c23, xsum)), vmulq_f32(vxs, vzip2q_f32(w0, w0)));
        f45 = vfmaq_f32(f45, vcvtq_f32_s32(vsubq_s32(c45, xsum)), vmulq_f32(vxs, vzip1q_f32(w1, w1)));
        f67 = vfmaq_f32(f67, vcvtq_f32_s32(vsubq_s32(c67, xsum)), vmulq_f32(vxs, vzip2q_f32(w1, w1)));
      }
      writePair(m0, r, r_lim, f01, f23, f45, f67);
    }
    if (m0 < M) {
      matmulQ4N8K8RangeArm64Dotprod(
          x_q_eo + m0 * K, x_scales + m0 * nb, x_sums8 + m0 * nb, 1, K, w_n8k8, w_scales_t,
          bias, r, std::min(row_end, r + 8), out + m0 * out_stride, out_stride, accum_weight, accum);
    }
  }
}

void matmulQ3N8K16RangeArm64I8mm(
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
  if (M < 2) {
    matmulQ3N8K16RangeArm64Dotprod(
        x_q_m4, x_scales, x_sums2, M, K, w_n8k16, w_scales_t, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
  }
  const std::size_t nb = K / 64;
  if (M >= 4) {
    const std::size_t M_even = M & ~std::size_t(1);
    matmulN8L1TiledI8mm<192, 1>(
        M_even, K, w_n8k16, w_scales_t, row_begin, row_end,
        unpackQ3N8K16BlockI8mm,
        [&](std::size_t m) noexcept { return x_q_m4 + m * K; },
        [&](std::size_t m) noexcept { return x_scales + m * nb; },
        [&](std::size_t m) noexcept { return x_sums2 + m * nb; },
        [&](std::size_t m0, std::size_t r, std::size_t r_lim,
            float32x4_t f01, float32x4_t f23, float32x4_t f45, float32x4_t f67) noexcept {
          alignas(16) float tmp[16];
          vst1q_f32(tmp + 0, f01);
          vst1q_f32(tmp + 4, f23);
          vst1q_f32(tmp + 8, f45);
          vst1q_f32(tmp + 12, f67);
          for (std::size_t i = 0; i < r_lim; ++i) {
            const float bv = bias ? bias[r + i] : 0.0f;
            const float v0 = tmp[i * 2 + 0] + bv;
            const float v1 = tmp[i * 2 + 1] + bv;
            float& d0 = out[(m0 + 0) * out_stride + r + i];
            float& d1 = out[(m0 + 1) * out_stride + r + i];
            if (accum) { d0 += accum_weight * v0; d1 += accum_weight * v1; }
            else { d0 = v0; d1 = v1; }
          }
        });
    if ((M & 1) != 0) {
      const std::size_t last_m = M - 1;
      matmulQ3N8K16RangeArm64Dotprod(
          x_q_m4 + last_m * K, x_scales + last_m * nb, x_sums2 + last_m * nb, 1, K, w_n8k16, w_scales_t,
          bias, row_begin, row_end, out + last_m * out_stride, out_stride, accum_weight, accum);
    }
    return;
  }
  const uint8x16_t mask2 = vdupq_n_u8(0x03);
  const uint8x16_t v4 = vdupq_n_u8(0x04);
  static constexpr std::uint8_t kBitMask[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
  static constexpr std::uint8_t kIdxLo[4][16] = {
      {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1},
      {4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5},
      {8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9},
      {12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13},
  };
  static constexpr std::uint8_t kIdxHi[4][16] = {
      {2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3},
      {6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7},
      {10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11},
      {14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15},
  };
  const uint8x16_t bitmask = vld1q_u8(kBitMask);

  for (std::size_t r = row_begin; r < row_end; r += 8) {
    const std::size_t rn = r / 8;
    const std::size_t r_lim = std::min<std::size_t>(8, row_end - r);
    const std::uint8_t* wp_base = w_n8k16 + rn * nb * 192;
    const std::uint16_t* ws_base = w_scales_t + rn * nb * 8;
    std::size_t m0 = 0;
    for (; m0 + 2 <= M; m0 += 2) {
      float32x4_t f01 = vdupq_n_f32(0.0f), f23 = vdupq_n_f32(0.0f);
      float32x4_t f45 = vdupq_n_f32(0.0f), f67 = vdupq_n_f32(0.0f);
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = wp_base + b * 192;
        const std::uint8_t* hi_blk = blk + 128;
        int32x4_t c01 = vdupq_n_s32(0), c23 = vdupq_n_s32(0);
        int32x4_t c45 = vdupq_n_s32(0), c67 = vdupq_n_s32(0);
        for (std::size_t g2 = 0; g2 < 4; g2 += 2) {
          const uint8x16_t qa0 = vld1q_u8(blk + (g2 + 0) * 32 + 0);
          const uint8x16_t qb0 = vld1q_u8(blk + (g2 + 0) * 32 + 16);
          const uint8x16_t qa1 = vld1q_u8(blk + (g2 + 1) * 32 + 0);
          const uint8x16_t qb1 = vld1q_u8(blk + (g2 + 1) * 32 + 16);
          const uint8x16_t hi0 = vld1q_u8(hi_blk + (g2 + 0) * 16);
          const uint8x16_t hi1 = vld1q_u8(hi_blk + (g2 + 1) * 16);
          for (std::size_t lane = 0; lane < 4; ++lane) {
            const uint8x16_t ilo = vld1q_u8(kIdxLo[lane]);
            const uint8x16_t ihi = vld1q_u8(kIdxHi[lane]);
            const uint8x16_t loa0 = (lane == 0) ? vandq_u8(qa0, mask2) : vandq_u8(vshrq_n_u8(qa0, static_cast<int>(lane * 2)), mask2);
            const uint8x16_t loa1 = (lane == 0) ? vandq_u8(qa1, mask2) : vandq_u8(vshrq_n_u8(qa1, static_cast<int>(lane * 2)), mask2);
            const uint8x16_t lob0 = (lane == 0) ? vandq_u8(qb0, mask2) : vandq_u8(vshrq_n_u8(qb0, static_cast<int>(lane * 2)), mask2);
            const uint8x16_t lob1 = (lane == 0) ? vandq_u8(qb1, mask2) : vandq_u8(vshrq_n_u8(qb1, static_cast<int>(lane * 2)), mask2);

            const uint8x16_t wa0 = vorrq_u8(loa0, vandq_u8(vtstq_u8(vqtbl1q_u8(hi0, ilo), bitmask), v4));
            const uint8x16_t wa1 = vorrq_u8(loa1, vandq_u8(vtstq_u8(vqtbl1q_u8(hi1, ilo), bitmask), v4));
            const uint8x16_t wb0 = vorrq_u8(lob0, vandq_u8(vtstq_u8(vqtbl1q_u8(hi0, ihi), bitmask), v4));
            const uint8x16_t wb1 = vorrq_u8(lob1, vandq_u8(vtstq_u8(vqtbl1q_u8(hi1, ihi), bitmask), v4));

            const int8x16_t xv = load8Pair(
                x_q_m4 + (m0 + 0) * K + b * 64 + lane * 16 + g2 * 4,
                x_q_m4 + (m0 + 1) * K + b * 64 + lane * 16 + g2 * 4);
            c01 = vusmmlaq_s32(c01, pairPanel32Lo(wa0, wa1), xv);
            c23 = vusmmlaq_s32(c23, pairPanel32Hi(wa0, wa1), xv);
            c45 = vusmmlaq_s32(c45, pairPanel32Lo(wb0, wb1), xv);
            c67 = vusmmlaq_s32(c67, pairPanel32Hi(wb0, wb1), xv);
          }
        }
        float32x4_t w0, w1;
        loadF16x8I8mm(ws_base + b * 8, w0, w1);
        const int32x4_t xsum = {
            2 * x_sums2[(m0 + 0) * nb + b], 2 * x_sums2[(m0 + 1) * nb + b],
            2 * x_sums2[(m0 + 0) * nb + b], 2 * x_sums2[(m0 + 1) * nb + b]};
        const float32x4_t vxs = {
            x_scales[(m0 + 0) * nb + b], x_scales[(m0 + 1) * nb + b],
            x_scales[(m0 + 0) * nb + b], x_scales[(m0 + 1) * nb + b]};
        f01 = vfmaq_f32(f01, vcvtq_f32_s32(vsubq_s32(c01, xsum)), vmulq_f32(vxs, vzip1q_f32(w0, w0)));
        f23 = vfmaq_f32(f23, vcvtq_f32_s32(vsubq_s32(c23, xsum)), vmulq_f32(vxs, vzip2q_f32(w0, w0)));
        f45 = vfmaq_f32(f45, vcvtq_f32_s32(vsubq_s32(c45, xsum)), vmulq_f32(vxs, vzip1q_f32(w1, w1)));
        f67 = vfmaq_f32(f67, vcvtq_f32_s32(vsubq_s32(c67, xsum)), vmulq_f32(vxs, vzip2q_f32(w1, w1)));
      }
      alignas(16) float tmp[16];
      vst1q_f32(tmp + 0, f01);
      vst1q_f32(tmp + 4, f23);
      vst1q_f32(tmp + 8, f45);
      vst1q_f32(tmp + 12, f67);
      for (std::size_t i = 0; i < r_lim; ++i) {
        const float bv = bias ? bias[r + i] : 0.0f;
        const float v0 = tmp[i * 2 + 0] + bv;
        const float v1 = tmp[i * 2 + 1] + bv;
        float& d0 = out[(m0 + 0) * out_stride + r + i];
        float& d1 = out[(m0 + 1) * out_stride + r + i];
        if (accum) { d0 += accum_weight * v0; d1 += accum_weight * v1; }
        else { d0 = v0; d1 = v1; }
      }
    }
    if (m0 < M) {
      matmulQ3N8K16RangeArm64Dotprod(
          x_q_m4 + m0 * K, x_scales + m0 * nb, x_sums2 + m0 * nb, 1, K, w_n8k16, w_scales_t,
          bias, r, std::min(row_end, r + 8), out + m0 * out_stride, out_stride, accum_weight, accum);
    }
  }
}

void matmulQ2N8K16RangeArm64I8mm(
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
  if (M < 2) {
    matmulQ2N8K16RangeArm64Dotprod(
        x_q_m4, x_scales, x_sums2, M, K, w_n8k16, w_scales_t, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
  }
  const std::size_t nb = K / 64;
  if (M >= 4) {
    const std::size_t M_even = M & ~std::size_t(1);
    matmulN8L1TiledI8mm<128, 0>(
        M_even, K, w_n8k16, w_scales_t, row_begin, row_end,
        unpackQ2N8K16BlockI8mm,
        [&](std::size_t m) noexcept { return x_q_m4 + m * K; },
        [&](std::size_t m) noexcept { return x_scales + m * nb; },
        [&](std::size_t m) noexcept { return x_sums2 + m * nb; },
        [&](std::size_t m0, std::size_t r, std::size_t r_lim,
            float32x4_t f01, float32x4_t f23, float32x4_t f45, float32x4_t f67) noexcept {
          alignas(16) float tmp[16];
          vst1q_f32(tmp + 0, f01);
          vst1q_f32(tmp + 4, f23);
          vst1q_f32(tmp + 8, f45);
          vst1q_f32(tmp + 12, f67);
          for (std::size_t i = 0; i < r_lim; ++i) {
            const float bv = bias ? bias[r + i] : 0.0f;
            const float v0 = tmp[i * 2 + 0] + bv;
            const float v1 = tmp[i * 2 + 1] + bv;
            float& d0 = out[(m0 + 0) * out_stride + r + i];
            float& d1 = out[(m0 + 1) * out_stride + r + i];
            if (accum) { d0 += accum_weight * v0; d1 += accum_weight * v1; }
            else { d0 = v0; d1 = v1; }
          }
        });
    if ((M & 1) != 0) {
      const std::size_t last_m = M - 1;
      matmulQ2N8K16RangeArm64Dotprod(
          x_q_m4 + last_m * K, x_scales + last_m * nb, x_sums2 + last_m * nb, 1, K, w_n8k16, w_scales_t,
          bias, row_begin, row_end, out + last_m * out_stride, out_stride, accum_weight, accum);
    }
    return;
  }
  const uint8x16_t mask2 = vdupq_n_u8(0x03);
  for (std::size_t r = row_begin; r < row_end; r += 8) {
    const std::size_t rn = r / 8;
    const std::size_t r_lim = std::min<std::size_t>(8, row_end - r);
    const std::uint8_t* wp_base = w_n8k16 + rn * nb * 128;
    const std::uint16_t* ws_base = w_scales_t + rn * nb * 8;
    std::size_t m0 = 0;
    for (; m0 + 2 <= M; m0 += 2) {
      float32x4_t f01 = vdupq_n_f32(0.0f), f23 = vdupq_n_f32(0.0f);
      float32x4_t f45 = vdupq_n_f32(0.0f), f67 = vdupq_n_f32(0.0f);
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = wp_base + b * 128;
        int32x4_t c01 = vdupq_n_s32(0), c23 = vdupq_n_s32(0);
        int32x4_t c45 = vdupq_n_s32(0), c67 = vdupq_n_s32(0);
        for (std::size_t g2 = 0; g2 < 4; g2 += 2) {
          const uint8x16_t qa0 = vld1q_u8(blk + (g2 + 0) * 32 + 0);
          const uint8x16_t qb0 = vld1q_u8(blk + (g2 + 0) * 32 + 16);
          const uint8x16_t qa1 = vld1q_u8(blk + (g2 + 1) * 32 + 0);
          const uint8x16_t qb1 = vld1q_u8(blk + (g2 + 1) * 32 + 16);
          for (std::size_t lane = 0; lane < 4; ++lane) {
            const uint8x16_t wa0 = (lane == 0) ? vandq_u8(qa0, mask2) : vandq_u8(vshrq_n_u8(qa0, static_cast<int>(lane * 2)), mask2);
            const uint8x16_t wa1 = (lane == 0) ? vandq_u8(qa1, mask2) : vandq_u8(vshrq_n_u8(qa1, static_cast<int>(lane * 2)), mask2);
            const uint8x16_t wb0 = (lane == 0) ? vandq_u8(qb0, mask2) : vandq_u8(vshrq_n_u8(qb0, static_cast<int>(lane * 2)), mask2);
            const uint8x16_t wb1 = (lane == 0) ? vandq_u8(qb1, mask2) : vandq_u8(vshrq_n_u8(qb1, static_cast<int>(lane * 2)), mask2);
            const int8x16_t xv = load8Pair(
                x_q_m4 + (m0 + 0) * K + b * 64 + lane * 16 + g2 * 4,
                x_q_m4 + (m0 + 1) * K + b * 64 + lane * 16 + g2 * 4);
            c01 = vusmmlaq_s32(c01, pairPanel32Lo(wa0, wa1), xv);
            c23 = vusmmlaq_s32(c23, pairPanel32Hi(wa0, wa1), xv);
            c45 = vusmmlaq_s32(c45, pairPanel32Lo(wb0, wb1), xv);
            c67 = vusmmlaq_s32(c67, pairPanel32Hi(wb0, wb1), xv);
          }
        }
        float32x4_t w0, w1;
        loadF16x8I8mm(ws_base + b * 8, w0, w1);
        const int32x4_t xsum = {
            x_sums2[(m0 + 0) * nb + b], x_sums2[(m0 + 1) * nb + b],
            x_sums2[(m0 + 0) * nb + b], x_sums2[(m0 + 1) * nb + b]};
        const float32x4_t vxs = {
            x_scales[(m0 + 0) * nb + b], x_scales[(m0 + 1) * nb + b],
            x_scales[(m0 + 0) * nb + b], x_scales[(m0 + 1) * nb + b]};
        f01 = vfmaq_f32(f01, vcvtq_f32_s32(vsubq_s32(c01, xsum)), vmulq_f32(vxs, vzip1q_f32(w0, w0)));
        f23 = vfmaq_f32(f23, vcvtq_f32_s32(vsubq_s32(c23, xsum)), vmulq_f32(vxs, vzip2q_f32(w0, w0)));
        f45 = vfmaq_f32(f45, vcvtq_f32_s32(vsubq_s32(c45, xsum)), vmulq_f32(vxs, vzip1q_f32(w1, w1)));
        f67 = vfmaq_f32(f67, vcvtq_f32_s32(vsubq_s32(c67, xsum)), vmulq_f32(vxs, vzip2q_f32(w1, w1)));
      }
      alignas(16) float tmp[16];
      vst1q_f32(tmp + 0, f01);
      vst1q_f32(tmp + 4, f23);
      vst1q_f32(tmp + 8, f45);
      vst1q_f32(tmp + 12, f67);
      for (std::size_t i = 0; i < r_lim; ++i) {
        const float bv = bias ? bias[r + i] : 0.0f;
        const float v0 = tmp[i * 2 + 0] + bv;
        const float v1 = tmp[i * 2 + 1] + bv;
        float& d0 = out[(m0 + 0) * out_stride + r + i];
        float& d1 = out[(m0 + 1) * out_stride + r + i];
        if (accum) { d0 += accum_weight * v0; d1 += accum_weight * v1; }
        else { d0 = v0; d1 = v1; }
      }
    }
    if (m0 < M) {
      matmulQ2N8K16RangeArm64Dotprod(
          x_q_m4 + m0 * K, x_scales + m0 * nb, x_sums2 + m0 * nb, 1, K, w_n8k16, w_scales_t,
          bias, r, std::min(row_end, r + 8), out + m0 * out_stride, out_stride, accum_weight, accum);
    }
  }
}

void matmulQ2G16N8K16RangeArm64I8mm(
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
  if (M < 2) {
    matmulQ2G16N8K16RangeArm64Dotprod(
        x_q_m4, x_scales, x_sums16, M, K, w_n8k16, w_scales_t, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
    return;
  }
  const std::size_t nb = K / 64;
  if (M >= 4) {
    const std::size_t M_even = M & ~std::size_t(1);
    matmulN8L1TiledI8mm<160, 0, true>(
        M_even, K, w_n8k16, w_scales_t, row_begin, row_end,
        unpackQ2G16N8K16BlockI8mm,
        [&](std::size_t m) noexcept { return x_q_m4 + m * K; },
        [&](std::size_t m) noexcept { return x_scales + m * nb; },
        [&](std::size_t) noexcept -> const std::int32_t* { return nullptr; },
        [&](std::size_t m0, std::size_t r, std::size_t r_lim,
            float32x4_t f01, float32x4_t f23, float32x4_t f45, float32x4_t f67) noexcept {
          alignas(16) float tmp[16];
          vst1q_f32(tmp + 0, f01);
          vst1q_f32(tmp + 4, f23);
          vst1q_f32(tmp + 8, f45);
          vst1q_f32(tmp + 12, f67);
          for (std::size_t i = 0; i < r_lim; ++i) {
            const float bv = bias ? bias[r + i] : 0.0f;
            const float v0 = tmp[i * 2 + 0] + bv;
            const float v1 = tmp[i * 2 + 1] + bv;
            float& d0 = out[(m0 + 0) * out_stride + r + i];
            float& d1 = out[(m0 + 1) * out_stride + r + i];
            if (accum) { d0 += accum_weight * v0; d1 += accum_weight * v1; }
            else { d0 = v0; d1 = v1; }
          }
        });
    if ((M & 1) != 0) {
      const std::size_t last_m = M - 1;
      matmulQ2G16N8K16RangeArm64Dotprod(
          x_q_m4 + last_m * K, x_scales + last_m * nb,
          x_sums16 ? (x_sums16 + last_m * nb * 4) : nullptr,
          1, K, w_n8k16, w_scales_t, bias, row_begin, row_end,
          out + last_m * out_stride, out_stride, accum_weight, accum);
    }
    return;
  }

  // Direct M=2..3 path using signed int8 (q - 2) * sub[lane] and vmmlaq_s32 (no x_sums16 needed).
  const uint8x16_t mask2 = vdupq_n_u8(0x03);
  const int8x16_t v2 = vdupq_n_s8(2);
  for (std::size_t r = row_begin; r < row_end; r += 8) {
    const std::size_t rn = r / 8;
    const std::size_t r_lim = std::min<std::size_t>(8, row_end - r);
    const std::uint8_t* wp_base = w_n8k16 + rn * nb * 160;
    const std::uint16_t* ws_base = w_scales_t + rn * nb * 8;
    float32x4_t f01 = vdupq_n_f32(0.0f), f23 = vdupq_n_f32(0.0f);
    float32x4_t f45 = vdupq_n_f32(0.0f), f67 = vdupq_n_f32(0.0f);
    for (std::size_t b = 0; b < nb; ++b) {
      const std::uint8_t* blk = wp_base + b * 160;
      int8x16_t sub_a[4], sub_b[4];
      for (std::size_t lane = 0; lane < 4; ++lane) {
        const int8x8_t sv = vld1_s8(reinterpret_cast<const std::int8_t*>(blk + 128 + lane * 8));
        const int8x16_t sz = vzip1q_s8(vcombine_s8(sv, sv), vcombine_s8(sv, sv));
        sub_a[lane] = vreinterpretq_s8_s16(vzip1q_s16(vreinterpretq_s16_s8(sz), vreinterpretq_s16_s8(sz)));
        sub_b[lane] = vreinterpretq_s8_s16(vzip2q_s16(vreinterpretq_s16_s8(sz), vreinterpretq_s16_s8(sz)));
      }
      int32x4_t c01 = vdupq_n_s32(0), c23 = vdupq_n_s32(0);
      int32x4_t c45 = vdupq_n_s32(0), c67 = vdupq_n_s32(0);
      for (std::size_t g2 = 0; g2 < 4; g2 += 2) {
        const uint8x16_t qa0 = vld1q_u8(blk + (g2 + 0) * 32 + 0);
        const uint8x16_t qb0 = vld1q_u8(blk + (g2 + 0) * 32 + 16);
        const uint8x16_t qa1 = vld1q_u8(blk + (g2 + 1) * 32 + 0);
        const uint8x16_t qb1 = vld1q_u8(blk + (g2 + 1) * 32 + 16);
        const int8x16_t sa0 = sub_a[g2 + 0], sb0 = sub_b[g2 + 0];
        const int8x16_t sa1 = sub_a[g2 + 1], sb1 = sub_b[g2 + 1];
        for (std::size_t lane = 0; lane < 4; ++lane) {
          const uint8x16_t qa0_l = (lane == 0) ? vandq_u8(qa0, mask2) : vandq_u8(vshrq_n_u8(qa0, static_cast<int>(lane * 2)), mask2);
          const uint8x16_t qa1_l = (lane == 0) ? vandq_u8(qa1, mask2) : vandq_u8(vshrq_n_u8(qa1, static_cast<int>(lane * 2)), mask2);
          const uint8x16_t qb0_l = (lane == 0) ? vandq_u8(qb0, mask2) : vandq_u8(vshrq_n_u8(qb0, static_cast<int>(lane * 2)), mask2);
          const uint8x16_t qb1_l = (lane == 0) ? vandq_u8(qb1, mask2) : vandq_u8(vshrq_n_u8(qb1, static_cast<int>(lane * 2)), mask2);
          const int8x16_t wa0 = vmulq_s8(vsubq_s8(vreinterpretq_s8_u8(qa0_l), v2), sa0);
          const int8x16_t wa1 = vmulq_s8(vsubq_s8(vreinterpretq_s8_u8(qa1_l), v2), sa1);
          const int8x16_t wb0 = vmulq_s8(vsubq_s8(vreinterpretq_s8_u8(qb0_l), v2), sb0);
          const int8x16_t wb1 = vmulq_s8(vsubq_s8(vreinterpretq_s8_u8(qb1_l), v2), sb1);
          const int8x16_t xv = load8Pair(
              x_q_m4 + 0 * K + b * 64 + lane * 16 + g2 * 4,
              x_q_m4 + 1 * K + b * 64 + lane * 16 + g2 * 4);
          c01 = vmmlaq_s32(c01, pairPanelS32Lo(wa0, wa1), xv);
          c23 = vmmlaq_s32(c23, pairPanelS32Hi(wa0, wa1), xv);
          c45 = vmmlaq_s32(c45, pairPanelS32Lo(wb0, wb1), xv);
          c67 = vmmlaq_s32(c67, pairPanelS32Hi(wb0, wb1), xv);
        }
      }
      float32x4_t w0, w1;
      loadF16x8I8mm(ws_base + b * 8, w0, w1);
      const float32x4_t vxs = {x_scales[0 * nb + b], x_scales[1 * nb + b], x_scales[0 * nb + b], x_scales[1 * nb + b]};
      f01 = vfmaq_f32(f01, vcvtq_f32_s32(c01), vmulq_f32(vxs, vzip1q_f32(w0, w0)));
      f23 = vfmaq_f32(f23, vcvtq_f32_s32(c23), vmulq_f32(vxs, vzip2q_f32(w0, w0)));
      f45 = vfmaq_f32(f45, vcvtq_f32_s32(c45), vmulq_f32(vxs, vzip1q_f32(w1, w1)));
      f67 = vfmaq_f32(f67, vcvtq_f32_s32(c67), vmulq_f32(vxs, vzip2q_f32(w1, w1)));
    }
    alignas(16) float tmp[16];
    vst1q_f32(tmp + 0, f01);
    vst1q_f32(tmp + 4, f23);
    vst1q_f32(tmp + 8, f45);
    vst1q_f32(tmp + 12, f67);
    for (std::size_t i = 0; i < r_lim; ++i) {
      const float bv = bias ? bias[r + i] : 0.0f;
      const float v0 = tmp[i * 2 + 0] + bv;
      const float v1 = tmp[i * 2 + 1] + bv;
      float& d0 = out[0 * out_stride + r + i];
      float& d1 = out[1 * out_stride + r + i];
      if (accum) { d0 += accum_weight * v0; d1 += accum_weight * v1; }
      else { d0 = v0; d1 = v1; }
    }
  }
  if (M == 3) {
    matmulQ2G16N8K16RangeArm64Dotprod(
        x_q_m4 + 2 * K, x_scales + 2 * nb,
        x_sums16 ? (x_sums16 + 2 * nb * 4) : nullptr,
        1, K, w_n8k16, w_scales_t, bias, row_begin, row_end,
        out + 2 * out_stride, out_stride, accum_weight, accum);
  }
}

void matmulQ8N8K8RouterArm64I8mm(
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
  if (M < 2) {
    matmulQ8N8K8RouterArm64Dotprod(
        x_q_eo, x_scales, M, K, w_n8k8, w_scales_t, w_sum128_t, bias,
        row_begin, row_end, out, out_stride);
    return;
  }
  const std::size_t nb = K / 64;
  for (std::size_t r = row_begin; r < row_end; r += 8) {
    const std::size_t rn = r / 8;
    const std::size_t r_lim = std::min<std::size_t>(8, row_end - r);
    const std::int8_t* wp_base = w_n8k8 + rn * nb * 512;
    const float* ws_base = w_scales_t + rn * nb * 8;
    std::size_t m0 = 0;
    for (; m0 + 2 <= M; m0 += 2) {
      float32x4_t f01 = vdupq_n_f32(0.0f), f23 = vdupq_n_f32(0.0f);
      float32x4_t f45 = vdupq_n_f32(0.0f), f67 = vdupq_n_f32(0.0f);
      for (std::size_t b = 0; b < nb; ++b) {
        const std::int8_t* wp = wp_base + b * 512;
        int32x4_t c01 = vdupq_n_s32(0), c23 = vdupq_n_s32(0);
        int32x4_t c45 = vdupq_n_s32(0), c67 = vdupq_n_s32(0);
        for (std::size_t g2 = 0; g2 < 8; g2 += 2) {
          const int8x16_t we0 = vld1q_s8(wp + (g2 + 0) * 64 + 0);
          const int8x16_t we1 = vld1q_s8(wp + (g2 + 0) * 64 + 16);
          const int8x16_t wo0 = vld1q_s8(wp + (g2 + 0) * 64 + 32);
          const int8x16_t wo1 = vld1q_s8(wp + (g2 + 0) * 64 + 48);
          const int8x16_t we2 = vld1q_s8(wp + (g2 + 1) * 64 + 0);
          const int8x16_t we3 = vld1q_s8(wp + (g2 + 1) * 64 + 16);
          const int8x16_t wo2 = vld1q_s8(wp + (g2 + 1) * 64 + 32);
          const int8x16_t wo3 = vld1q_s8(wp + (g2 + 1) * 64 + 48);
          const int8x16_t xe = load8Pair(x_q_eo + (m0 + 0) * K + b * 64 + g2 * 4,
                                         x_q_eo + (m0 + 1) * K + b * 64 + g2 * 4);
          const int8x16_t xo = load8Pair(x_q_eo + (m0 + 0) * K + b * 64 + 32 + g2 * 4,
                                         x_q_eo + (m0 + 1) * K + b * 64 + 32 + g2 * 4);
          c01 = vmmlaq_s32(c01, pairPanelS32Lo(we0, we2), xe);
          c01 = vmmlaq_s32(c01, pairPanelS32Lo(wo0, wo2), xo);
          c23 = vmmlaq_s32(c23, pairPanelS32Hi(we0, we2), xe);
          c23 = vmmlaq_s32(c23, pairPanelS32Hi(wo0, wo2), xo);
          c45 = vmmlaq_s32(c45, pairPanelS32Lo(we1, we3), xe);
          c45 = vmmlaq_s32(c45, pairPanelS32Lo(wo1, wo3), xo);
          c67 = vmmlaq_s32(c67, pairPanelS32Hi(we1, we3), xe);
          c67 = vmmlaq_s32(c67, pairPanelS32Hi(wo1, wo3), xo);
        }
        const float32x4_t w0 = vld1q_f32(ws_base + b * 8 + 0);
        const float32x4_t w1 = vld1q_f32(ws_base + b * 8 + 4);
        const float32x4_t vxs = {
            x_scales[(m0 + 0) * nb + b], x_scales[(m0 + 1) * nb + b],
            x_scales[(m0 + 0) * nb + b], x_scales[(m0 + 1) * nb + b]};
        f01 = vfmaq_f32(f01, vcvtq_f32_s32(c01), vmulq_f32(vxs, vzip1q_f32(w0, w0)));
        f23 = vfmaq_f32(f23, vcvtq_f32_s32(c23), vmulq_f32(vxs, vzip2q_f32(w0, w0)));
        f45 = vfmaq_f32(f45, vcvtq_f32_s32(c45), vmulq_f32(vxs, vzip1q_f32(w1, w1)));
        f67 = vfmaq_f32(f67, vcvtq_f32_s32(c67), vmulq_f32(vxs, vzip2q_f32(w1, w1)));
      }
      alignas(16) float tmp[16];
      vst1q_f32(tmp + 0, f01);
      vst1q_f32(tmp + 4, f23);
      vst1q_f32(tmp + 8, f45);
      vst1q_f32(tmp + 12, f67);
      for (std::size_t i = 0; i < r_lim; ++i) {
        const float bv = bias ? bias[r + i] : 0.0f;
        out[(m0 + 0) * out_stride + r + i] = tmp[i * 2 + 0] + bv;
        out[(m0 + 1) * out_stride + r + i] = tmp[i * 2 + 1] + bv;
      }
    }
    if (m0 < M) {
      matmulQ8N8K8RouterArm64Dotprod(
          x_q_eo + m0 * K, x_scales + m0 * nb, 1, K, w_n8k8, w_scales_t, w_sum128_t,
          bias, r, std::min(row_end, r + 8), out + m0 * out_stride, out_stride);
    }
  }
}

}  // namespace mtran::hy_mt3::ops::detail
#endif
