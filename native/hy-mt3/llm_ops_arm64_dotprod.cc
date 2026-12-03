// Compile this TU with -march=armv8.2-a+dotprod+fp16.
// Callers in baseline TUs must gate every call via runtime HWCAP/sysctl detection.
#include "llm_ops_internal.h"

#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(MTRAN_LLM_HAVE_ARM64_DOTPROD)

#if defined(_MSC_VER) && !defined(__clang__)
#include <arm64_neon.h>
#pragma fp_contract(off)
#else
#include <arm_neon.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace mtran::hy_mt3::ops::detail {
namespace {

inline float fp16ToFp32Dp(std::uint16_t h) noexcept {
  uint16x4_t v = vdup_n_u16(h);
  return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(v)), 0);
}

inline float32x4_t loadF16x4Dp(const std::uint16_t* ptr) noexcept {
  return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(ptr)));
}

inline void loadF16x8Dp(const std::uint16_t* ptr, float32x4_t& lo, float32x4_t& hi) noexcept {
  const float16x8_t h = vld1q_f16(reinterpret_cast<const float16_t*>(ptr));
  lo = vcvt_f32_f16(vget_low_f16(h));
  hi = vcvt_high_f32_f16(h);
}

inline int32x4_t hsum4xS32Dp(int32x4_t d0, int32x4_t d1, int32x4_t d2, int32x4_t d3) noexcept {
  const int32x4_t t01 = vpaddq_s32(d0, d1);
  const int32x4_t t23 = vpaddq_s32(d2, d3);
  return vpaddq_s32(t01, t23);
}

template <bool Fp16Scales>
inline float readScaleDp(const void* scales, std::size_t idx) noexcept {
  if constexpr (Fp16Scales) {
    return fp16ToFp32Dp(static_cast<const std::uint16_t*>(scales)[idx]);
  } else {
    return static_cast<const float*>(scales)[idx];
  }
}

template <bool Fp16Scales>
inline float32x4_t loadScales4Dp(const void* scales, std::size_t sb0, std::size_t sb1, std::size_t sb2, std::size_t sb3, std::size_t b) noexcept {
  if constexpr (Fp16Scales) {
    const auto* s16 = static_cast<const std::uint16_t*>(scales);
    uint16x4_t h = vdup_n_u16(s16[sb0 + b]);
    h = vset_lane_u16(s16[sb1 + b], h, 1);
    h = vset_lane_u16(s16[sb2 + b], h, 2);
    h = vset_lane_u16(s16[sb3 + b], h, 3);
    return vcvt_f32_f16(vreinterpret_f16_u16(h));
  } else {
    const auto* s32 = static_cast<const float*>(scales);
    float32x4_t v = vdupq_n_f32(s32[sb0 + b]);
    v = vsetq_lane_f32(s32[sb1 + b], v, 1);
    v = vsetq_lane_f32(s32[sb2 + b], v, 2);
    v = vsetq_lane_f32(s32[sb3 + b], v, 3);
    return v;
  }
}

inline float32x4_t fastExpDp(float32x4_t x) noexcept {
  x = vmaxq_f32(x, vdupq_n_f32(-88.0f));
  x = vminq_f32(x, vdupq_n_f32(88.0f));

  const float32x4_t log2e = vdupq_n_f32(1.44269504088896341f);
  const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
  const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
  const float32x4_t fx = vrndnq_f32(vmulq_f32(x, log2e));
  float32x4_t r = vfmsq_f32(x, fx, ln2_hi);
  r = vfmsq_f32(r, fx, ln2_lo);

  float32x4_t p = vfmaq_f32(vdupq_n_f32(1.3981999507E-3f), vdupq_n_f32(1.9875691500E-4f), r);
  p = vfmaq_f32(vdupq_n_f32(8.3334519073E-3f), p, r);
  p = vfmaq_f32(vdupq_n_f32(4.1665795894E-2f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.6666665459E-1f), p, r);
  p = vfmaq_f32(vdupq_n_f32(5.0000001201E-1f), p, r);
  p = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.0f)), p, vmulq_f32(r, r));

  const int32x4_t n = vcvtnq_s32_f32(fx);
  const int32x4_t pow2n = vshlq_n_s32(vaddq_s32(n, vdupq_n_s32(127)), 23);
  return vmulq_f32(p, vreinterpretq_f32_s32(pow2n));
}

inline int32x4_t dotQ4BlockDp(const std::uint8_t* qp, int8x16_t xe0, int8x16_t xe1, int8x16_t xo0, int8x16_t xo1, uint8x16_t mask_lo) noexcept {
  const uint8x16_t p0 = vld1q_u8(qp);
  const uint8x16_t p1 = vld1q_u8(qp + 16);
  int32x4_t d = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p0, mask_lo)), xe0);
  d = vdotq_s32(d, vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), xo0);
  d = vdotq_s32(d, vreinterpretq_s8_u8(vandq_u8(p1, mask_lo)), xe1);
  d = vdotq_s32(d, vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)), xo1);
  return d;
}

inline int32x4_t dotQ2BlockDp(const std::uint8_t* qp, int8x16_t x0, int8x16_t x1, int8x16_t x2, int8x16_t x3, uint8x16_t mask2) noexcept {
  const uint8x16_t p = vld1q_u8(qp);
  int32x4_t d = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p, mask2)), x0);
  d = vdotq_s32(d, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(p, 2), mask2)), x1);
  d = vdotq_s32(d, vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(p, 4), mask2)), x2);
  d = vdotq_s32(d, vreinterpretq_s8_u8(vshrq_n_u8(p, 6)), x3);
  return d;
}

inline int32x4_t dotQ3BlockDp(const std::uint8_t* qp, int8x16_t x0, int8x16_t x1, int8x16_t x2, int8x16_t x3, uint8x16_t mask2, uint8x16_t bitmask) noexcept {
  static constexpr std::uint8_t kIdx0[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
  static constexpr std::uint8_t kIdx1[16] = {2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3};
  static constexpr std::uint8_t kIdx2[16] = {4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5};
  static constexpr std::uint8_t kIdx3[16] = {6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7};
  const uint8x16_t v4 = vdupq_n_u8(0x04);
  const uint8x8_t hi8 = vld1_u8(qp + 16);
  const uint8x16_t hi16 = vcombine_u8(hi8, hi8);
  const uint8x16_t p = vld1q_u8(qp);

  const uint8x16_t w0 = vorrq_u8(vandq_u8(p, mask2), vandq_u8(vtstq_u8(vqtbl1q_u8(hi16, vld1q_u8(kIdx0)), bitmask), v4));
  const uint8x16_t w1 = vorrq_u8(vandq_u8(vshrq_n_u8(p, 2), mask2), vandq_u8(vtstq_u8(vqtbl1q_u8(hi16, vld1q_u8(kIdx1)), bitmask), v4));
  const uint8x16_t w2 = vorrq_u8(vandq_u8(vshrq_n_u8(p, 4), mask2), vandq_u8(vtstq_u8(vqtbl1q_u8(hi16, vld1q_u8(kIdx2)), bitmask), v4));
  const uint8x16_t w3 = vorrq_u8(vshrq_n_u8(p, 6), vandq_u8(vtstq_u8(vqtbl1q_u8(hi16, vld1q_u8(kIdx3)), bitmask), v4));

  int32x4_t d = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(w0), x0);
  d = vdotq_s32(d, vreinterpretq_s8_u8(w1), x1);
  d = vdotq_s32(d, vreinterpretq_s8_u8(w2), x2);
  d = vdotq_s32(d, vreinterpretq_s8_u8(w3), x3);
  return d;
}

template <bool Fp16Scales>
void matmulQ4Block64RangeDpImpl(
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

  if (M == 1) {
    std::size_t r = row_begin;
    for (; r + 4 <= row_end; r += 4) {
      const std::uint8_t* wq0 = w_q4 + (r + 0) * row_qbytes;
      const std::uint8_t* wq1 = w_q4 + (r + 1) * row_qbytes;
      const std::uint8_t* wq2 = w_q4 + (r + 2) * row_qbytes;
      const std::uint8_t* wq3 = w_q4 + (r + 3) * row_qbytes;
      const std::size_t sb0 = (r + 0) * nb;
      const std::size_t sb1 = (r + 1) * nb;
      const std::size_t sb2 = (r + 2) * nb;
      const std::size_t sb3 = (r + 3) * nb;
      float32x4_t acc4 = vdupq_n_f32(0.0f);
      for (std::size_t b = 0; b < nb; ++b) {
        const int8x16_t xe0 = vld1q_s8(x_q_eo + b * 64 + 0);
        const int8x16_t xe1 = vld1q_s8(x_q_eo + b * 64 + 16);
        const int8x16_t xo0 = vld1q_s8(x_q_eo + b * 64 + 32);
        const int8x16_t xo1 = vld1q_s8(x_q_eo + b * 64 + 48);
        const int32x4_t d0 = dotQ4BlockDp(wq0 + b * 32, xe0, xe1, xo0, xo1, mask_lo);
        const int32x4_t d1 = dotQ4BlockDp(wq1 + b * 32, xe0, xe1, xo0, xo1, mask_lo);
        const int32x4_t d2 = dotQ4BlockDp(wq2 + b * 32, xe0, xe1, xo0, xo1, mask_lo);
        const int32x4_t d3 = dotQ4BlockDp(wq3 + b * 32, xe0, xe1, xo0, xo1, mask_lo);
        const int32x4_t sum4 = vsubq_s32(hsum4xS32Dp(d0, d1, d2, d3), vdupq_n_s32(x_sums8[b]));
        const float32x4_t ws4 = loadScales4Dp<Fp16Scales>(w_scales, sb0, sb1, sb2, sb3, b);
        acc4 = vfmaq_f32(acc4, vcvtq_f32_s32(sum4), vmulq_f32(ws4, vdupq_n_f32(x_scales[b])));
      }
      alignas(16) float res[4];
      vst1q_f32(res, acc4);
      for (std::size_t i = 0; i < 4; ++i) writeOut(0, r + i, res[i]);
    }
    for (; r < row_end; ++r) {
      const std::uint8_t* wq = w_q4 + r * row_qbytes;
      const std::size_t sb = r * nb;
      float acc = 0.0f;
      for (std::size_t b = 0; b < nb; ++b) {
        const int8x16_t xe0 = vld1q_s8(x_q_eo + b * 64 + 0);
        const int8x16_t xe1 = vld1q_s8(x_q_eo + b * 64 + 16);
        const int8x16_t xo0 = vld1q_s8(x_q_eo + b * 64 + 32);
        const int8x16_t xo1 = vld1q_s8(x_q_eo + b * 64 + 48);
        const std::int32_t dot = vaddvq_s32(dotQ4BlockDp(wq + b * 32, xe0, xe1, xo0, xo1, mask_lo)) - x_sums8[b];
        acc += static_cast<float>(dot) * (x_scales[b] * readScaleDp<Fp16Scales>(w_scales, sb + b));
      }
      writeOut(0, r, acc);
    }
    return;
  }

  for (std::size_t r = row_begin; r < row_end; ++r) {
    const std::uint8_t* wq = w_q4 + r * row_qbytes;
    const std::size_t sb = r * nb;
    for (std::size_t m0 = 0; m0 < M; m0 += 4) {
      const std::size_t tile = std::min<std::size_t>(4, M - m0);
      if (tile == 4) {
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (std::size_t b = 0; b < nb; ++b) {
          const uint8x16_t p0 = vld1q_u8(wq + b * 32);
          const uint8x16_t p1 = vld1q_u8(wq + b * 32 + 16);
          const int8x16_t we0 = vreinterpretq_s8_u8(vandq_u8(p0, mask_lo));
          const int8x16_t wo0 = vreinterpretq_s8_u8(vshrq_n_u8(p0, 4));
          const int8x16_t we1 = vreinterpretq_s8_u8(vandq_u8(p1, mask_lo));
          const int8x16_t wo1 = vreinterpretq_s8_u8(vshrq_n_u8(p1, 4));
          int32x4_t d[4];
          for (std::size_t k = 0; k < 4; ++k) {
            const std::int8_t* xq = x_q_eo + (m0 + k) * K + b * 64;
            int32x4_t acc_k = vdotq_s32(vdupq_n_s32(0), we0, vld1q_s8(xq + 0));
            acc_k = vdotq_s32(acc_k, wo0, vld1q_s8(xq + 32));
            acc_k = vdotq_s32(acc_k, we1, vld1q_s8(xq + 16));
            acc_k = vdotq_s32(acc_k, wo1, vld1q_s8(xq + 48));
            d[k] = acc_k;
          }
          const int32x4_t xsum4 = {
              x_sums8[(m0 + 0) * nb + b], x_sums8[(m0 + 1) * nb + b],
              x_sums8[(m0 + 2) * nb + b], x_sums8[(m0 + 3) * nb + b]};
          const float32x4_t xs4 = {
              x_scales[(m0 + 0) * nb + b], x_scales[(m0 + 1) * nb + b],
              x_scales[(m0 + 2) * nb + b], x_scales[(m0 + 3) * nb + b]};
          const int32x4_t sum = vsubq_s32(hsum4xS32Dp(d[0], d[1], d[2], d[3]), xsum4);
          acc = vfmaq_f32(acc, vcvtq_f32_s32(sum), vmulq_f32(xs4, vdupq_n_f32(readScaleDp<Fp16Scales>(w_scales, sb + b))));
        }
        alignas(16) float res[4];
        vst1q_f32(res, acc);
        for (std::size_t k = 0; k < 4; ++k) writeOut(m0 + k, r, res[k]);
      } else {
        float acc[4] = {};
        for (std::size_t b = 0; b < nb; ++b) {
          const uint8x16_t p0 = vld1q_u8(wq + b * 32);
          const uint8x16_t p1 = vld1q_u8(wq + b * 32 + 16);
          const int8x16_t we0 = vreinterpretq_s8_u8(vandq_u8(p0, mask_lo));
          const int8x16_t wo0 = vreinterpretq_s8_u8(vshrq_n_u8(p0, 4));
          const int8x16_t we1 = vreinterpretq_s8_u8(vandq_u8(p1, mask_lo));
          const int8x16_t wo1 = vreinterpretq_s8_u8(vshrq_n_u8(p1, 4));
          const float ws = readScaleDp<Fp16Scales>(w_scales, sb + b);
          for (std::size_t k = 0; k < tile; ++k) {
            const std::int8_t* xq = x_q_eo + (m0 + k) * K + b * 64;
            int32x4_t acc_k = vdotq_s32(vdupq_n_s32(0), we0, vld1q_s8(xq + 0));
            acc_k = vdotq_s32(acc_k, wo0, vld1q_s8(xq + 32));
            acc_k = vdotq_s32(acc_k, we1, vld1q_s8(xq + 16));
            acc_k = vdotq_s32(acc_k, wo1, vld1q_s8(xq + 48));
            const std::int32_t dot = vaddvq_s32(acc_k) - x_sums8[(m0 + k) * nb + b];
            acc[k] += static_cast<float>(dot) * (x_scales[(m0 + k) * nb + b] * ws);
          }
        }
        for (std::size_t k = 0; k < tile; ++k) writeOut(m0 + k, r, acc[k]);
      }
    }
  }
}

template <bool Fp16Scales>
void matmulQ3Block64RangeDpImpl(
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
  static constexpr std::uint8_t kBitMask[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
  const uint8x16_t bitmask = vld1q_u8(kBitMask);

  auto writeOut = [&](std::size_t m, std::size_t r, float v) noexcept {
    if (bias) v += bias[r];
    float& dst = out[m * out_stride + r];
    if (accum) dst += accum_weight * v;
    else dst = v;
  };

  if (M == 1) {
    std::size_t r = row_begin;
    for (; r + 4 <= row_end; r += 4) {
      const std::uint8_t* wq0 = w_q3 + (r + 0) * row_qbytes;
      const std::uint8_t* wq1 = w_q3 + (r + 1) * row_qbytes;
      const std::uint8_t* wq2 = w_q3 + (r + 2) * row_qbytes;
      const std::uint8_t* wq3 = w_q3 + (r + 3) * row_qbytes;
      const std::size_t sb0 = (r + 0) * nb;
      const std::size_t sb1 = (r + 1) * nb;
      const std::size_t sb2 = (r + 2) * nb;
      const std::size_t sb3 = (r + 3) * nb;
      float32x4_t acc4 = vdupq_n_f32(0.0f);
      for (std::size_t b = 0; b < nb; ++b) {
        const int8x16_t x0 = vld1q_s8(x_q_m4 + b * 64 + 0);
        const int8x16_t x1 = vld1q_s8(x_q_m4 + b * 64 + 16);
        const int8x16_t x2 = vld1q_s8(x_q_m4 + b * 64 + 32);
        const int8x16_t x3 = vld1q_s8(x_q_m4 + b * 64 + 48);
        const int32x4_t d0 = dotQ3BlockDp(wq0 + b * 24, x0, x1, x2, x3, mask2, bitmask);
        const int32x4_t d1 = dotQ3BlockDp(wq1 + b * 24, x0, x1, x2, x3, mask2, bitmask);
        const int32x4_t d2 = dotQ3BlockDp(wq2 + b * 24, x0, x1, x2, x3, mask2, bitmask);
        const int32x4_t d3 = dotQ3BlockDp(wq3 + b * 24, x0, x1, x2, x3, mask2, bitmask);
        const int32x4_t sum4 = vsubq_s32(hsum4xS32Dp(d0, d1, d2, d3), vdupq_n_s32(2 * x_sums2[b]));
        const float32x4_t ws4 = loadScales4Dp<Fp16Scales>(w_scales, sb0, sb1, sb2, sb3, b);
        acc4 = vfmaq_f32(acc4, vcvtq_f32_s32(sum4), vmulq_f32(ws4, vdupq_n_f32(x_scales[b])));
      }
      alignas(16) float res[4];
      vst1q_f32(res, acc4);
      for (std::size_t i = 0; i < 4; ++i) writeOut(0, r + i, res[i]);
    }
    for (; r < row_end; ++r) {
      const std::uint8_t* wq = w_q3 + r * row_qbytes;
      const std::size_t sb = r * nb;
      float acc = 0.0f;
      for (std::size_t b = 0; b < nb; ++b) {
        const int8x16_t x0 = vld1q_s8(x_q_m4 + b * 64 + 0);
        const int8x16_t x1 = vld1q_s8(x_q_m4 + b * 64 + 16);
        const int8x16_t x2 = vld1q_s8(x_q_m4 + b * 64 + 32);
        const int8x16_t x3 = vld1q_s8(x_q_m4 + b * 64 + 48);
        const std::int32_t dot = vaddvq_s32(dotQ3BlockDp(wq + b * 24, x0, x1, x2, x3, mask2, bitmask)) - 2 * x_sums2[b];
        acc += static_cast<float>(dot) * (x_scales[b] * readScaleDp<Fp16Scales>(w_scales, sb + b));
      }
      writeOut(0, r, acc);
    }
    return;
  }

  for (std::size_t r = row_begin; r < row_end; ++r) {
    const std::uint8_t* wq = w_q3 + r * row_qbytes;
    const std::size_t sb = r * nb;
    for (std::size_t m0 = 0; m0 < M; m0 += 4) {
      const std::size_t tile = std::min<std::size_t>(4, M - m0);
      float acc[4] = {};
      for (std::size_t b = 0; b < nb; ++b) {
        const float ws = readScaleDp<Fp16Scales>(w_scales, sb + b);
        const std::uint8_t* qp = wq + b * 24;
        static constexpr std::uint8_t kIdx0[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
        static constexpr std::uint8_t kIdx1[16] = {2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3};
        static constexpr std::uint8_t kIdx2[16] = {4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5};
        static constexpr std::uint8_t kIdx3[16] = {6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7};
        const uint8x16_t v4 = vdupq_n_u8(0x04);
        const uint8x8_t hi8 = vld1_u8(qp + 16);
        const uint8x16_t hi16 = vcombine_u8(hi8, hi8);
        const uint8x16_t p = vld1q_u8(qp);
        const int8x16_t w0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(p, mask2), vandq_u8(vtstq_u8(vqtbl1q_u8(hi16, vld1q_u8(kIdx0)), bitmask), v4)));
        const int8x16_t w1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vshrq_n_u8(p, 2), mask2), vandq_u8(vtstq_u8(vqtbl1q_u8(hi16, vld1q_u8(kIdx1)), bitmask), v4)));
        const int8x16_t w2 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vshrq_n_u8(p, 4), mask2), vandq_u8(vtstq_u8(vqtbl1q_u8(hi16, vld1q_u8(kIdx2)), bitmask), v4)));
        const int8x16_t w3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(p, 6), vandq_u8(vtstq_u8(vqtbl1q_u8(hi16, vld1q_u8(kIdx3)), bitmask), v4)));
        for (std::size_t k = 0; k < tile; ++k) {
          const std::int8_t* xq = x_q_m4 + (m0 + k) * K + b * 64;
          int32x4_t d = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xq + 0));
          d = vdotq_s32(d, w1, vld1q_s8(xq + 16));
          d = vdotq_s32(d, w2, vld1q_s8(xq + 32));
          d = vdotq_s32(d, w3, vld1q_s8(xq + 48));
          const std::int32_t dot = vaddvq_s32(d) - 2 * x_sums2[(m0 + k) * nb + b];
          acc[k] += static_cast<float>(dot) * (x_scales[(m0 + k) * nb + b] * ws);
        }
      }
      for (std::size_t k = 0; k < tile; ++k) writeOut(m0 + k, r, acc[k]);
    }
  }
}

template <bool Fp16Scales>
void matmulQ2Block64RangeDpImpl(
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

  if (M == 1) {
    std::size_t r = row_begin;
    for (; r + 4 <= row_end; r += 4) {
      const std::uint8_t* wq0 = w_q2 + (r + 0) * row_qbytes;
      const std::uint8_t* wq1 = w_q2 + (r + 1) * row_qbytes;
      const std::uint8_t* wq2 = w_q2 + (r + 2) * row_qbytes;
      const std::uint8_t* wq3 = w_q2 + (r + 3) * row_qbytes;
      const std::size_t sb0 = (r + 0) * nb;
      const std::size_t sb1 = (r + 1) * nb;
      const std::size_t sb2 = (r + 2) * nb;
      const std::size_t sb3 = (r + 3) * nb;
      float32x4_t acc4 = vdupq_n_f32(0.0f);
      for (std::size_t b = 0; b < nb; ++b) {
        const int8x16_t x0 = vld1q_s8(x_q_m4 + b * 64 + 0);
        const int8x16_t x1 = vld1q_s8(x_q_m4 + b * 64 + 16);
        const int8x16_t x2 = vld1q_s8(x_q_m4 + b * 64 + 32);
        const int8x16_t x3 = vld1q_s8(x_q_m4 + b * 64 + 48);
        const int32x4_t d0 = dotQ2BlockDp(wq0 + b * 16, x0, x1, x2, x3, mask2);
        const int32x4_t d1 = dotQ2BlockDp(wq1 + b * 16, x0, x1, x2, x3, mask2);
        const int32x4_t d2 = dotQ2BlockDp(wq2 + b * 16, x0, x1, x2, x3, mask2);
        const int32x4_t d3 = dotQ2BlockDp(wq3 + b * 16, x0, x1, x2, x3, mask2);
        const int32x4_t sum4 = vsubq_s32(hsum4xS32Dp(d0, d1, d2, d3), vdupq_n_s32(x_sums2[b]));
        const float32x4_t ws4 = loadScales4Dp<Fp16Scales>(w_scales, sb0, sb1, sb2, sb3, b);
        acc4 = vfmaq_f32(acc4, vcvtq_f32_s32(sum4), vmulq_f32(ws4, vdupq_n_f32(x_scales[b])));
      }
      alignas(16) float res[4];
      vst1q_f32(res, acc4);
      for (std::size_t i = 0; i < 4; ++i) writeOut(0, r + i, res[i]);
    }
    for (; r < row_end; ++r) {
      const std::uint8_t* wq = w_q2 + r * row_qbytes;
      const std::size_t sb = r * nb;
      float acc = 0.0f;
      for (std::size_t b = 0; b < nb; ++b) {
        const int8x16_t x0 = vld1q_s8(x_q_m4 + b * 64 + 0);
        const int8x16_t x1 = vld1q_s8(x_q_m4 + b * 64 + 16);
        const int8x16_t x2 = vld1q_s8(x_q_m4 + b * 64 + 32);
        const int8x16_t x3 = vld1q_s8(x_q_m4 + b * 64 + 48);
        const std::int32_t dot = vaddvq_s32(dotQ2BlockDp(wq + b * 16, x0, x1, x2, x3, mask2)) - x_sums2[b];
        acc += static_cast<float>(dot) * (x_scales[b] * readScaleDp<Fp16Scales>(w_scales, sb + b));
      }
      writeOut(0, r, acc);
    }
    return;
  }

  for (std::size_t r = row_begin; r < row_end; ++r) {
    const std::uint8_t* wq = w_q2 + r * row_qbytes;
    const std::size_t sb = r * nb;
    for (std::size_t m0 = 0; m0 < M; m0 += 4) {
      const std::size_t tile = std::min<std::size_t>(4, M - m0);
      float acc[4] = {};
      for (std::size_t b = 0; b < nb; ++b) {
        const uint8x16_t p = vld1q_u8(wq + b * 16);
        const int8x16_t w0 = vreinterpretq_s8_u8(vandq_u8(p, mask2));
        const int8x16_t w1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(p, 2), mask2));
        const int8x16_t w2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(p, 4), mask2));
        const int8x16_t w3 = vreinterpretq_s8_u8(vshrq_n_u8(p, 6));
        const float ws = readScaleDp<Fp16Scales>(w_scales, sb + b);
        for (std::size_t k = 0; k < tile; ++k) {
          const std::int8_t* xq = x_q_m4 + (m0 + k) * K + b * 64;
          int32x4_t d = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xq + 0));
          d = vdotq_s32(d, w1, vld1q_s8(xq + 16));
          d = vdotq_s32(d, w2, vld1q_s8(xq + 32));
          d = vdotq_s32(d, w3, vld1q_s8(xq + 48));
          const std::int32_t dot = vaddvq_s32(d) - x_sums2[(m0 + k) * nb + b];
          acc[k] += static_cast<float>(dot) * (x_scales[(m0 + k) * nb + b] * ws);
        }
      }
      for (std::size_t k = 0; k < tile; ++k) writeOut(m0 + k, r, acc[k]);
    }
  }
}

inline void gqaUpdateGroup128Dp(
    const float q_buf[8][128],
    float o_buf[8][128],
    float32x4_t& vm0,
    float32x4_t& vm1,
    float32x4_t& vl0,
    float32x4_t& vl1,
    const float32x4_t kf[32],
    const float32x4_t vf[32],
    std::size_t num_q_in_group,
    float scale) noexcept {
  alignas(16) float scores[8] = {};
  for (std::size_t g = 0; g < num_q_in_group; ++g) {
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    for (std::size_t d = 0; d < 32; d += 2) {
      s0 = vfmaq_f32(s0, vld1q_f32(q_buf[g] + d * 4), kf[d]);
      s1 = vfmaq_f32(s1, vld1q_f32(q_buf[g] + (d + 1) * 4), kf[d + 1]);
    }
    scores[g] = vaddvq_f32(vaddq_f32(s0, s1)) * scale;
  }

  alignas(16) float alphas[8] = {}, betas[8] = {};
  {
    const float32x4_t sc0 = vld1q_f32(scores);
    const float32x4_t m_new0 = vmaxq_f32(vm0, sc0);
    const float32x4_t a0 = fastExpDp(vsubq_f32(vm0, m_new0));
    const float32x4_t b0 = fastExpDp(vsubq_f32(sc0, m_new0));
    vl0 = vfmaq_f32(b0, vl0, a0);
    vm0 = m_new0;
    vst1q_f32(alphas, a0);
    vst1q_f32(betas, b0);
  }
  if (num_q_in_group > 4) {
    const float32x4_t sc1 = vld1q_f32(scores + 4);
    const float32x4_t m_new1 = vmaxq_f32(vm1, sc1);
    const float32x4_t a1 = fastExpDp(vsubq_f32(vm1, m_new1));
    const float32x4_t b1 = fastExpDp(vsubq_f32(sc1, m_new1));
    vl1 = vfmaq_f32(b1, vl1, a1);
    vm1 = m_new1;
    vst1q_f32(alphas + 4, a1);
    vst1q_f32(betas + 4, b1);
  }
  for (std::size_t g = 0; g < num_q_in_group; ++g) {
    const float32x4_t va = vdupq_n_f32(alphas[g]);
    const float32x4_t vb = vdupq_n_f32(betas[g]);
    float* og = o_buf[g];
    for (std::size_t d = 0; d < 32; ++d) {
      vst1q_f32(og + d * 4, vfmaq_f32(vmulq_f32(vld1q_f32(og + d * 4), va), vb, vf[d]));
    }
  }
}

inline void gqaScanSegmentF16Dp(
    const float q_buf[8][128],
    float o_buf[8][128],
    float32x4_t& vm0,
    float32x4_t& vm1,
    float32x4_t& vl0,
    float32x4_t& vl1,
    const std::uint16_t* k_base,
    const std::uint16_t* v_base,
    std::size_t t_begin,
    std::size_t t_end,
    std::size_t num_q_in_group,
    float scale) noexcept {
  for (std::size_t t = t_begin; t < t_end; ++t) {
    const std::uint16_t* kt = k_base + t * 128;
    const std::uint16_t* vt = v_base + t * 128;
    float32x4_t kf[32], vf[32];
    for (std::size_t d = 0; d < 16; ++d) {
      loadF16x8Dp(kt + d * 8, kf[d * 2], kf[d * 2 + 1]);
      loadF16x8Dp(vt + d * 8, vf[d * 2], vf[d * 2 + 1]);
    }
    gqaUpdateGroup128Dp(q_buf, o_buf, vm0, vm1, vl0, vl1, kf, vf, num_q_in_group, scale);
  }
}

inline void gqaScanSegmentI8Dp(
    const float q_buf[8][128],
    float o_buf[8][128],
    float32x4_t& vm0,
    float32x4_t& vm1,
    float32x4_t& vl0,
    float32x4_t& vl1,
    const std::int8_t* k_base,
    const std::uint16_t* k_scales,
    const std::int8_t* v_base,
    const std::uint16_t* v_scales,
    std::size_t t_begin,
    std::size_t t_end,
    std::size_t num_q_in_group,
    float scale) noexcept {
  for (std::size_t t = t_begin; t < t_end; ++t) {
    const std::int8_t* kt = k_base + t * 128;
    const std::int8_t* vt = v_base + t * 128;
    const float32x4_t vksc = vdupq_n_f32(fp16ToFp32Dp(k_scales[t]));
    const float32x4_t vvsc = vdupq_n_f32(fp16ToFp32Dp(v_scales[t]));
    float32x4_t kf[32], vf[32];
    for (std::size_t g = 0; g < 8; ++g) {
      const int8x16_t k8 = vld1q_s8(kt + g * 16);
      const int8x16_t v8 = vld1q_s8(vt + g * 16);
      const int16x8_t k16_0 = vmovl_s8(vget_low_s8(k8));
      const int16x8_t k16_1 = vmovl_s8(vget_high_s8(k8));
      const int16x8_t v16_0 = vmovl_s8(vget_low_s8(v8));
      const int16x8_t v16_1 = vmovl_s8(vget_high_s8(v8));
      kf[g * 4 + 0] = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(k16_0))), vksc);
      kf[g * 4 + 1] = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(k16_0))), vksc);
      kf[g * 4 + 2] = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(k16_1))), vksc);
      kf[g * 4 + 3] = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(k16_1))), vksc);
      vf[g * 4 + 0] = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16_0))), vvsc);
      vf[g * 4 + 1] = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(v16_0))), vvsc);
      vf[g * 4 + 2] = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16_1))), vvsc);
      vf[g * 4 + 3] = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(v16_1))), vvsc);
    }
    gqaUpdateGroup128Dp(q_buf, o_buf, vm0, vm1, vl0, vl1, kf, vf, num_q_in_group, scale);
  }
}

}  // namespace

void lmHeadQ4ScoreTileArm64Dotprod(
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
  const uint8x16_t mask_lo = vdupq_n_u8(0x0F);

  if (K_tile == 1) {
    const std::int8_t* xq = x_q_eo[0];
    const float* xs = x_scales[0];
    const std::int32_t* xsum = x_sums8[0];
    std::size_t idx = begin;
    for (; idx + 4 <= end; idx += 4) {
      const std::size_t v0 = shortlist_ids ? static_cast<std::size_t>(shortlist_ids[idx + 0]) : (idx + 0);
      const std::size_t v1 = shortlist_ids ? static_cast<std::size_t>(shortlist_ids[idx + 1]) : (idx + 1);
      const std::size_t v2 = shortlist_ids ? static_cast<std::size_t>(shortlist_ids[idx + 2]) : (idx + 2);
      const std::size_t v3 = shortlist_ids ? static_cast<std::size_t>(shortlist_ids[idx + 3]) : (idx + 3);
      const std::uint8_t* wq0 = lm_q4 + v0 * row_qbytes;
      const std::uint8_t* wq1 = lm_q4 + v1 * row_qbytes;
      const std::uint8_t* wq2 = lm_q4 + v2 * row_qbytes;
      const std::uint8_t* wq3 = lm_q4 + v3 * row_qbytes;
      const float* ws0 = lm_scales + v0 * nb;
      const float* ws1 = lm_scales + v1 * nb;
      const float* ws2 = lm_scales + v2 * nb;
      const float* ws3 = lm_scales + v3 * nb;
      float32x4_t acc4 = vdupq_n_f32(0.0f);
      for (std::size_t b = 0; b < nb; ++b) {
        const int8x16_t xe0 = vld1q_s8(xq + b * 64 + 0);
        const int8x16_t xe1 = vld1q_s8(xq + b * 64 + 16);
        const int8x16_t xo0 = vld1q_s8(xq + b * 64 + 32);
        const int8x16_t xo1 = vld1q_s8(xq + b * 64 + 48);
        const int32x4_t d0 = dotQ4BlockDp(wq0 + b * 32, xe0, xe1, xo0, xo1, mask_lo);
        const int32x4_t d1 = dotQ4BlockDp(wq1 + b * 32, xe0, xe1, xo0, xo1, mask_lo);
        const int32x4_t d2 = dotQ4BlockDp(wq2 + b * 32, xe0, xe1, xo0, xo1, mask_lo);
        const int32x4_t d3 = dotQ4BlockDp(wq3 + b * 32, xe0, xe1, xo0, xo1, mask_lo);
        const int32x4_t sum4 = vsubq_s32(hsum4xS32Dp(d0, d1, d2, d3), vdupq_n_s32(xsum[b]));
        const float32x4_t ws4 = {ws0[b], ws1[b], ws2[b], ws3[b]};
        acc4 = vfmaq_f32(acc4, vcvtq_f32_s32(sum4), vmulq_f32(ws4, vdupq_n_f32(xs[b])));
      }
      vst1q_f32(out_logits + (idx - begin), acc4);
    }
    for (; idx < end; ++idx) {
      const std::size_t v = shortlist_ids ? static_cast<std::size_t>(shortlist_ids[idx]) : idx;
      const std::uint8_t* wq = lm_q4 + v * row_qbytes;
      const float* ws = lm_scales + v * nb;
      float acc = 0.0f;
      for (std::size_t b = 0; b < nb; ++b) {
        const int8x16_t xe0 = vld1q_s8(xq + b * 64 + 0);
        const int8x16_t xe1 = vld1q_s8(xq + b * 64 + 16);
        const int8x16_t xo0 = vld1q_s8(xq + b * 64 + 32);
        const int8x16_t xo1 = vld1q_s8(xq + b * 64 + 48);
        const std::int32_t dot = vaddvq_s32(dotQ4BlockDp(wq + b * 32, xe0, xe1, xo0, xo1, mask_lo)) - xsum[b];
        acc += static_cast<float>(dot) * (xs[b] * ws[b]);
      }
      out_logits[idx - begin] = acc;
    }
    return;
  }

  for (std::size_t idx = begin; idx < end; ++idx) {
    const std::size_t v = shortlist_ids ? static_cast<std::size_t>(shortlist_ids[idx]) : idx;
    const std::uint8_t* wq = lm_q4 + v * row_qbytes;
    const float* ws = lm_scales + v * nb;
    float acc[32] = {};
    for (std::size_t b = 0; b < nb; ++b) {
      const uint8x16_t p0 = vld1q_u8(wq + b * 32);
      const uint8x16_t p1 = vld1q_u8(wq + b * 32 + 16);
      const int8x16_t we0 = vreinterpretq_s8_u8(vandq_u8(p0, mask_lo));
      const int8x16_t wo0 = vreinterpretq_s8_u8(vshrq_n_u8(p0, 4));
      const int8x16_t we1 = vreinterpretq_s8_u8(vandq_u8(p1, mask_lo));
      const int8x16_t wo1 = vreinterpretq_s8_u8(vshrq_n_u8(p1, 4));
      const float wsb = ws[b];
      for (std::size_t k = 0; k < K_tile; ++k) {
        int32x4_t d = vdotq_s32(vdupq_n_s32(0), we0, vld1q_s8(x_q_eo[k] + b * 64 + 0));
        d = vdotq_s32(d, wo0, vld1q_s8(x_q_eo[k] + b * 64 + 32));
        d = vdotq_s32(d, we1, vld1q_s8(x_q_eo[k] + b * 64 + 16));
        d = vdotq_s32(d, wo1, vld1q_s8(x_q_eo[k] + b * 64 + 48));
        acc[k] += static_cast<float>(vaddvq_s32(d) - x_sums8[k][b]) * (x_scales[k][b] * wsb);
      }
    }
    for (std::size_t k = 0; k < K_tile; ++k) {
      out_logits[k * out_stride + (idx - begin)] = acc[k];
    }
  }
}

void lmHeadN8K8ScoreTileArm64Dotprod(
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
  const std::size_t nb = H / 64;
  const uint8x16_t mask_lo = vdupq_n_u8(0x0F);

  auto storeOut = [&](std::size_t k, std::size_t r, float32x4_t v0, float32x4_t v1) noexcept {
    if (r + 8 <= end) {
      vst1q_f32(out_logits + k * out_stride + (r - begin) + 0, v0);
      vst1q_f32(out_logits + k * out_stride + (r - begin) + 4, v1);
    } else {
      alignas(16) float tmp[8];
      vst1q_f32(tmp + 0, v0);
      vst1q_f32(tmp + 4, v1);
      for (std::size_t i = 0; r + i < end; ++i) {
        out_logits[k * out_stride + (r - begin) + i] = tmp[i];
      }
    }
  };

  if (K_tile == 1) {
    const std::int8_t* xq = x_q_eo[0];
    const float* xs = x_scales[0];
    const std::int32_t* xsum = x_sums8[0];
    std::size_t r = begin;
    for (; r + 16 <= end; r += 16) {
      const std::size_t rn = r / 8;
      const std::uint8_t* wp0 = w_n8k8 + rn * nb * 256;
      const std::uint8_t* wp1 = wp0 + nb * 256;
      const std::uint16_t* ws0 = w_scales_t + rn * nb * 8;
      const std::uint16_t* ws1 = ws0 + nb * 8;
      float32x4_t af00 = vdupq_n_f32(0.0f), af01 = vdupq_n_f32(0.0f);
      float32x4_t af10 = vdupq_n_f32(0.0f), af11 = vdupq_n_f32(0.0f);
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* p0 = wp0 + b * 256;
        const std::uint8_t* p1 = wp1 + b * 256;
        const int8x16_t xe0 = vld1q_s8(xq + b * 64 + 0);
        const int8x16_t xe1 = vld1q_s8(xq + b * 64 + 16);
        const int8x16_t xo0 = vld1q_s8(xq + b * 64 + 32);
        const int8x16_t xo1 = vld1q_s8(xq + b * 64 + 48);
        int32x4_t a00 = vdupq_n_s32(0), a01 = vdupq_n_s32(0);
        int32x4_t a10 = vdupq_n_s32(0), a11 = vdupq_n_s32(0);
        auto step4 = [&](const int8x16_t xev, const int8x16_t xov, std::size_t g_base) noexcept {
          auto oneG = [&](std::size_t g_off, const int lane) noexcept {
            const std::size_t g = g_base + g_off;
            const uint8x16_t q0a = vld1q_u8(p0 + g * 32 + 0);
            const uint8x16_t q0b = vld1q_u8(p0 + g * 32 + 16);
            const uint8x16_t q1a = vld1q_u8(p1 + g * 32 + 0);
            const uint8x16_t q1b = vld1q_u8(p1 + g * 32 + 16);
            if (lane == 0) {
              a00 = vdotq_laneq_s32(a00, vreinterpretq_s8_u8(vandq_u8(q0a, mask_lo)), xev, 0);
              a00 = vdotq_laneq_s32(a00, vreinterpretq_s8_u8(vshrq_n_u8(q0a, 4)), xov, 0);
              a01 = vdotq_laneq_s32(a01, vreinterpretq_s8_u8(vandq_u8(q0b, mask_lo)), xev, 0);
              a01 = vdotq_laneq_s32(a01, vreinterpretq_s8_u8(vshrq_n_u8(q0b, 4)), xov, 0);
              a10 = vdotq_laneq_s32(a10, vreinterpretq_s8_u8(vandq_u8(q1a, mask_lo)), xev, 0);
              a10 = vdotq_laneq_s32(a10, vreinterpretq_s8_u8(vshrq_n_u8(q1a, 4)), xov, 0);
              a11 = vdotq_laneq_s32(a11, vreinterpretq_s8_u8(vandq_u8(q1b, mask_lo)), xev, 0);
              a11 = vdotq_laneq_s32(a11, vreinterpretq_s8_u8(vshrq_n_u8(q1b, 4)), xov, 0);
            } else if (lane == 1) {
              a00 = vdotq_laneq_s32(a00, vreinterpretq_s8_u8(vandq_u8(q0a, mask_lo)), xev, 1);
              a00 = vdotq_laneq_s32(a00, vreinterpretq_s8_u8(vshrq_n_u8(q0a, 4)), xov, 1);
              a01 = vdotq_laneq_s32(a01, vreinterpretq_s8_u8(vandq_u8(q0b, mask_lo)), xev, 1);
              a01 = vdotq_laneq_s32(a01, vreinterpretq_s8_u8(vshrq_n_u8(q0b, 4)), xov, 1);
              a10 = vdotq_laneq_s32(a10, vreinterpretq_s8_u8(vandq_u8(q1a, mask_lo)), xev, 1);
              a10 = vdotq_laneq_s32(a10, vreinterpretq_s8_u8(vshrq_n_u8(q1a, 4)), xov, 1);
              a11 = vdotq_laneq_s32(a11, vreinterpretq_s8_u8(vandq_u8(q1b, mask_lo)), xev, 1);
              a11 = vdotq_laneq_s32(a11, vreinterpretq_s8_u8(vshrq_n_u8(q1b, 4)), xov, 1);
            } else if (lane == 2) {
              a00 = vdotq_laneq_s32(a00, vreinterpretq_s8_u8(vandq_u8(q0a, mask_lo)), xev, 2);
              a00 = vdotq_laneq_s32(a00, vreinterpretq_s8_u8(vshrq_n_u8(q0a, 4)), xov, 2);
              a01 = vdotq_laneq_s32(a01, vreinterpretq_s8_u8(vandq_u8(q0b, mask_lo)), xev, 2);
              a01 = vdotq_laneq_s32(a01, vreinterpretq_s8_u8(vshrq_n_u8(q0b, 4)), xov, 2);
              a10 = vdotq_laneq_s32(a10, vreinterpretq_s8_u8(vandq_u8(q1a, mask_lo)), xev, 2);
              a10 = vdotq_laneq_s32(a10, vreinterpretq_s8_u8(vshrq_n_u8(q1a, 4)), xov, 2);
              a11 = vdotq_laneq_s32(a11, vreinterpretq_s8_u8(vandq_u8(q1b, mask_lo)), xev, 2);
              a11 = vdotq_laneq_s32(a11, vreinterpretq_s8_u8(vshrq_n_u8(q1b, 4)), xov, 2);
            } else {
              a00 = vdotq_laneq_s32(a00, vreinterpretq_s8_u8(vandq_u8(q0a, mask_lo)), xev, 3);
              a00 = vdotq_laneq_s32(a00, vreinterpretq_s8_u8(vshrq_n_u8(q0a, 4)), xov, 3);
              a01 = vdotq_laneq_s32(a01, vreinterpretq_s8_u8(vandq_u8(q0b, mask_lo)), xev, 3);
              a01 = vdotq_laneq_s32(a01, vreinterpretq_s8_u8(vshrq_n_u8(q0b, 4)), xov, 3);
              a10 = vdotq_laneq_s32(a10, vreinterpretq_s8_u8(vandq_u8(q1a, mask_lo)), xev, 3);
              a10 = vdotq_laneq_s32(a10, vreinterpretq_s8_u8(vshrq_n_u8(q1a, 4)), xov, 3);
              a11 = vdotq_laneq_s32(a11, vreinterpretq_s8_u8(vandq_u8(q1b, mask_lo)), xev, 3);
              a11 = vdotq_laneq_s32(a11, vreinterpretq_s8_u8(vshrq_n_u8(q1b, 4)), xov, 3);
            }
          };
          oneG(0, 0); oneG(1, 1); oneG(2, 2); oneG(3, 3);
        };
        step4(xe0, xo0, 0);
        step4(xe1, xo1, 4);
        const int32x4_t vxsum = vdupq_n_s32(xsum[b]);
        const float32x4_t vxs = vdupq_n_f32(xs[b]);
        float32x4_t w00, w01, w10, w11;
        loadF16x8Dp(ws0 + b * 8, w00, w01);
        loadF16x8Dp(ws1 + b * 8, w10, w11);
        af00 = vfmaq_f32(af00, vcvtq_f32_s32(vsubq_s32(a00, vxsum)), vmulq_f32(w00, vxs));
        af01 = vfmaq_f32(af01, vcvtq_f32_s32(vsubq_s32(a01, vxsum)), vmulq_f32(w01, vxs));
        af10 = vfmaq_f32(af10, vcvtq_f32_s32(vsubq_s32(a10, vxsum)), vmulq_f32(w10, vxs));
        af11 = vfmaq_f32(af11, vcvtq_f32_s32(vsubq_s32(a11, vxsum)), vmulq_f32(w11, vxs));
      }
      storeOut(0, r + 0, af00, af01);
      storeOut(0, r + 8, af10, af11);
    }
    for (; r < end; r += 8) {
      const std::size_t rn = r / 8;
      const std::uint8_t* wp0 = w_n8k8 + rn * nb * 256;
      const std::uint16_t* ws0 = w_scales_t + rn * nb * 8;
      float32x4_t af0 = vdupq_n_f32(0.0f), af1 = vdupq_n_f32(0.0f);
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* p0 = wp0 + b * 256;
        const std::int8_t* xe = xq + b * 64;
        const std::int8_t* xo = xe + 32;
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
        for (std::size_t g = 0; g < 8; ++g) {
          std::int32_t ve, vo;
          std::memcpy(&ve, xe + g * 4, 4);
          std::memcpy(&vo, xo + g * 4, 4);
          const int8x16_t xve = vreinterpretq_s8_s32(vdupq_n_s32(ve));
          const int8x16_t xvo = vreinterpretq_s8_s32(vdupq_n_s32(vo));
          const uint8x16_t qa = vld1q_u8(p0 + g * 32 + 0);
          const uint8x16_t qb = vld1q_u8(p0 + g * 32 + 16);
          a0 = vdotq_s32(a0, vreinterpretq_s8_u8(vandq_u8(qa, mask_lo)), xve);
          a0 = vdotq_s32(a0, vreinterpretq_s8_u8(vshrq_n_u8(qa, 4)), xvo);
          a1 = vdotq_s32(a1, vreinterpretq_s8_u8(vandq_u8(qb, mask_lo)), xve);
          a1 = vdotq_s32(a1, vreinterpretq_s8_u8(vshrq_n_u8(qb, 4)), xvo);
        }
        const int32x4_t vxsum = vdupq_n_s32(xsum[b]);
        const float32x4_t vxs = vdupq_n_f32(xs[b]);
        float32x4_t w0, w1;
        loadF16x8Dp(ws0 + b * 8, w0, w1);
        af0 = vfmaq_f32(af0, vcvtq_f32_s32(vsubq_s32(a0, vxsum)), vmulq_f32(w0, vxs));
        af1 = vfmaq_f32(af1, vcvtq_f32_s32(vsubq_s32(a1, vxsum)), vmulq_f32(w1, vxs));
      }
      storeOut(0, r, af0, af1);
    }
    return;
  }

  for (std::size_t r = begin; r < end; r += 8) {
    const std::size_t rn = r / 8;
    const std::uint8_t* wp_base = w_n8k8 + rn * nb * 256;
    const std::uint16_t* ws_base = w_scales_t + rn * nb * 8;
    for (std::size_t k0 = 0; k0 < K_tile; k0 += 4) {
      const std::size_t tk = std::min<std::size_t>(4, K_tile - k0);
      float32x4_t af0[4], af1[4];
      for (std::size_t j = 0; j < tk; ++j) {
        af0[j] = vdupq_n_f32(0.0f);
        af1[j] = vdupq_n_f32(0.0f);
      }
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* wp = wp_base + b * 256;
        int32x4_t ai0[4], ai1[4];
        for (std::size_t j = 0; j < tk; ++j) {
          ai0[j] = vdupq_n_s32(0);
          ai1[j] = vdupq_n_s32(0);
        }
        for (std::size_t g = 0; g < 8; ++g) {
          const uint8x16_t qa = vld1q_u8(wp + g * 32 + 0);
          const uint8x16_t qb = vld1q_u8(wp + g * 32 + 16);
          const int8x16_t we0 = vreinterpretq_s8_u8(vandq_u8(qa, mask_lo));
          const int8x16_t wo0 = vreinterpretq_s8_u8(vshrq_n_u8(qa, 4));
          const int8x16_t we1 = vreinterpretq_s8_u8(vandq_u8(qb, mask_lo));
          const int8x16_t wo1 = vreinterpretq_s8_u8(vshrq_n_u8(qb, 4));
          for (std::size_t j = 0; j < tk; ++j) {
            const std::int8_t* xe = x_q_eo[k0 + j] + b * 64 + g * 4;
            std::int32_t ve, vo;
            std::memcpy(&ve, xe, 4);
            std::memcpy(&vo, xe + 32, 4);
            const int8x16_t xve = vreinterpretq_s8_s32(vdupq_n_s32(ve));
            const int8x16_t xvo = vreinterpretq_s8_s32(vdupq_n_s32(vo));
            ai0[j] = vdotq_s32(ai0[j], we0, xve);
            ai0[j] = vdotq_s32(ai0[j], wo0, xvo);
            ai1[j] = vdotq_s32(ai1[j], we1, xve);
            ai1[j] = vdotq_s32(ai1[j], wo1, xvo);
          }
        }
        float32x4_t w0, w1;
        loadF16x8Dp(ws_base + b * 8, w0, w1);
        for (std::size_t j = 0; j < tk; ++j) {
          const int32x4_t vxsum = vdupq_n_s32(x_sums8[k0 + j][b]);
          const float32x4_t vxs = vdupq_n_f32(x_scales[k0 + j][b]);
          af0[j] = vfmaq_f32(af0[j], vcvtq_f32_s32(vsubq_s32(ai0[j], vxsum)), vmulq_f32(w0, vxs));
          af1[j] = vfmaq_f32(af1[j], vcvtq_f32_s32(vsubq_s32(ai1[j], vxsum)), vmulq_f32(w1, vxs));
        }
      }
      for (std::size_t j = 0; j < tk; ++j) storeOut(k0 + j, r, af0[j], af1[j]);
    }
  }
}

void matmulQ4Block64RangeArm64Dotprod(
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
    matmulQ4Block64RangeDpImpl<true>(x_q_eo, x_scales, x_sums8, M, K, w_q4, w_scales, bias, row_begin, row_end, out, out_stride, accum_weight, accum);
  } else {
    matmulQ4Block64RangeDpImpl<false>(x_q_eo, x_scales, x_sums8, M, K, w_q4, w_scales, bias, row_begin, row_end, out, out_stride, accum_weight, accum);
  }
}

void matmulQ3Block64RangeArm64Dotprod(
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
    matmulQ3Block64RangeDpImpl<true>(x_q_m4, x_scales, x_sums2, M, K, w_q3, w_scales, bias, row_begin, row_end, out, out_stride, accum_weight, accum);
  } else {
    matmulQ3Block64RangeDpImpl<false>(x_q_m4, x_scales, x_sums2, M, K, w_q3, w_scales, bias, row_begin, row_end, out, out_stride, accum_weight, accum);
  }
}

void matmulQ2Block64RangeArm64Dotprod(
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
    matmulQ2Block64RangeDpImpl<true>(x_q_m4, x_scales, x_sums2, M, K, w_q2, w_scales, bias, row_begin, row_end, out, out_stride, accum_weight, accum);
  } else {
    matmulQ2Block64RangeDpImpl<false>(x_q_m4, x_scales, x_sums2, M, K, w_q2, w_scales, bias, row_begin, row_end, out, out_stride, accum_weight, accum);
  }
}

namespace {

inline const std::int32_t* ensureXSums16Dp(
    const std::int8_t* x_q_m4,
    const std::int32_t* x_sums16,
    std::size_t M,
    std::size_t K,
    std::int32_t* stack_buf,
    std::size_t stack_cap,
    std::vector<std::int32_t>& heap_buf) noexcept {
  if (x_sums16) return x_sums16;
  const std::size_t nb = K / 64;
  const std::size_t need = M * nb * 4;
  std::int32_t* dst = (need <= stack_cap) ? stack_buf : (heap_buf.resize(need), heap_buf.data());
  for (std::size_t m = 0; m < M; ++m) {
    const std::int8_t* xm = x_q_m4 + m * K;
    std::int32_t* dm = dst + m * nb * 4;
    for (std::size_t b = 0; b < nb; ++b) {
      const std::int8_t* xb = xm + b * 64;
      const int16x8_t s01 = vaddq_s16(vpaddlq_s8(vld1q_s8(xb + 0)), vpaddlq_s8(vld1q_s8(xb + 16)));
      const int16x8_t s23 = vaddq_s16(vpaddlq_s8(vld1q_s8(xb + 32)), vpaddlq_s8(vld1q_s8(xb + 48)));
      const int32x4_t sums4 = vshlq_n_s32(vpaddlq_s16(vaddq_s16(s01, s23)), 1);
      vst1q_s32(dm + b * 4, sums4);
    }
  }
  return dst;
}

template <bool Fp16Scales>
void matmulQ2G16RangeDpImpl(
    const std::int8_t* x_q_m4,
    const float* x_scales,
    const std::int32_t* sums16,
    std::size_t M,
    std::size_t K,
    const std::uint8_t* w_q2_g16,
    const void* w_scales,
    const float* bias,
    std::size_t row_begin,
    std::size_t row_end,
    float* out,
    std::size_t out_stride,
    float accum_weight,
    bool accum) noexcept {
  const std::size_t nb = K / 64;
  const std::size_t row_qbytes = nb * 20;
  const uint8x16_t mask2 = vdupq_n_u8(0x03);
  auto writeOut = [&](std::size_t m, std::size_t r, float v) noexcept {
    if (bias) v += bias[r];
    float& dst = out[m * out_stride + r];
    if (accum) dst += accum_weight * v;
    else dst = v;
  };
  for (std::size_t r = row_begin; r < row_end; ++r) {
    const std::uint8_t* wq = w_q2_g16 + r * row_qbytes;
    const std::size_t sb = r * nb;
    for (std::size_t m = 0; m < M; ++m) {
      const std::int8_t* xq = x_q_m4 + m * K;
      const float* xs = x_scales + m * nb;
      const std::int32_t* xsum = sums16 + m * nb * 4;
      float acc = 0.0f;
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = wq + b * 20;
        const std::int8_t* sub = reinterpret_cast<const std::int8_t*>(blk + 16);
        const uint8x16_t p = vld1q_u8(blk);
        const int8x16_t w0 = vreinterpretq_s8_u8(vandq_u8(p, mask2));
        const int8x16_t w1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(p, 2), mask2));
        const int8x16_t w2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(p, 4), mask2));
        const int8x16_t w3 = vreinterpretq_s8_u8(vshrq_n_u8(p, 6));
        const std::int8_t* xb = xq + b * 64;
        int32x4_t dg = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xb + 0));
        dg = vdotq_s32(dg, w1, vld1q_s8(xb + 16));
        dg = vdotq_s32(dg, w2, vld1q_s8(xb + 32));
        dg = vdotq_s32(dg, w3, vld1q_s8(xb + 48));
        const int32x4_t diff4 = vsubq_s32(dg, vld1q_s32(xsum + b * 4));
        const int32x4_t sub4 = {sub[0], sub[1], sub[2], sub[3]};
        const std::int32_t dot = vaddvq_s32(vmulq_s32(diff4, sub4));
        acc += static_cast<float>(dot) * (xs[b] * readScaleDp<Fp16Scales>(w_scales, sb + b));
      }
      writeOut(m, r, acc);
    }
  }
}

}  // namespace

void matmulQ2G16RangeArm64Dotprod(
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
  std::int32_t stack_sums[1024];
  std::vector<std::int32_t> heap_sums;
  const std::int32_t* sums16 = ensureXSums16Dp(x_q_m4, x_sums16, M, K, stack_sums, 1024, heap_sums);
  if (fp16_scales) {
    matmulQ2G16RangeDpImpl<true>(x_q_m4, x_scales, sums16, M, K, w_q2_g16, w_scales, bias, row_begin, row_end, out, out_stride, accum_weight, accum);
  } else {
    matmulQ2G16RangeDpImpl<false>(x_q_m4, x_scales, sums16, M, K, w_q2_g16, w_scales, bias, row_begin, row_end, out, out_stride, accum_weight, accum);
  }
}

void matmulQ4N8K8RangeArm64Dotprod(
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
  const std::size_t nb = K / 64;
  const uint8x16_t mask_lo = vdupq_n_u8(0x0F);

  auto store8 = [&](std::size_t m, std::size_t r, float32x4_t v0, float32x4_t v1) noexcept {
    if (bias) {
      if (r + 8 <= row_end) {
        v0 = vaddq_f32(v0, vld1q_f32(bias + r + 0));
        v1 = vaddq_f32(v1, vld1q_f32(bias + r + 4));
      } else {
        alignas(16) float b_arr[8] = {};
        for (std::size_t i = 0; r + i < row_end; ++i) b_arr[i] = bias[r + i];
        v0 = vaddq_f32(v0, vld1q_f32(b_arr + 0));
        v1 = vaddq_f32(v1, vld1q_f32(b_arr + 4));
      }
    }
    if (r + 8 <= row_end) {
      float* dst = out + m * out_stride + r;
      if (accum) {
        const float32x4_t vw = vdupq_n_f32(accum_weight);
        v0 = vfmaq_f32(vld1q_f32(dst + 0), v0, vw);
        v1 = vfmaq_f32(vld1q_f32(dst + 4), v1, vw);
      }
      vst1q_f32(dst + 0, v0);
      vst1q_f32(dst + 4, v1);
    } else {
      alignas(16) float tmp[8];
      vst1q_f32(tmp + 0, v0);
      vst1q_f32(tmp + 4, v1);
      for (std::size_t i = 0; r + i < row_end; ++i) {
        float& dst = out[m * out_stride + r + i];
        if (accum) dst += accum_weight * tmp[i];
        else dst = tmp[i];
      }
    }
  };

  if (M == 1) {
    std::size_t r = row_begin;
    for (; r + 16 <= row_end; r += 16) {
      const std::size_t rn = r / 8;
      const std::uint8_t* wp0 = w_n8k8 + rn * nb * 256;
      const std::uint8_t* wp1 = wp0 + nb * 256;
      const std::uint16_t* ws0 = w_scales_t + rn * nb * 8;
      const std::uint16_t* ws1 = ws0 + nb * 8;
      float32x4_t af00 = vdupq_n_f32(0.0f), af01 = vdupq_n_f32(0.0f);
      float32x4_t af10 = vdupq_n_f32(0.0f), af11 = vdupq_n_f32(0.0f);
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* p0 = wp0 + b * 256;
        const std::uint8_t* p1 = wp1 + b * 256;
        const int8x16_t xe0 = vld1q_s8(x_q_eo + b * 64 + 0);
        const int8x16_t xe1 = vld1q_s8(x_q_eo + b * 64 + 16);
        const int8x16_t xo0 = vld1q_s8(x_q_eo + b * 64 + 32);
        const int8x16_t xo1 = vld1q_s8(x_q_eo + b * 64 + 48);
        int32x4_t a00 = vdupq_n_s32(0), a01 = vdupq_n_s32(0);
        int32x4_t a10 = vdupq_n_s32(0), a11 = vdupq_n_s32(0);
        auto step4 = [&](const int8x16_t xev, const int8x16_t xov, std::size_t g_base) noexcept {
          auto oneG = [&](std::size_t g_off, int lane) noexcept {
            const std::size_t g = g_base + g_off;
            const uint8x16_t q0a = vld1q_u8(p0 + g * 32 + 0);
            const uint8x16_t q0b = vld1q_u8(p0 + g * 32 + 16);
            const uint8x16_t q1a = vld1q_u8(p1 + g * 32 + 0);
            const uint8x16_t q1b = vld1q_u8(p1 + g * 32 + 16);
            if (lane == 0) {
              a00 = vdotq_laneq_s32(a00, vreinterpretq_s8_u8(vandq_u8(q0a, mask_lo)), xev, 0);
              a00 = vdotq_laneq_s32(a00, vreinterpretq_s8_u8(vshrq_n_u8(q0a, 4)), xov, 0);
              a01 = vdotq_laneq_s32(a01, vreinterpretq_s8_u8(vandq_u8(q0b, mask_lo)), xev, 0);
              a01 = vdotq_laneq_s32(a01, vreinterpretq_s8_u8(vshrq_n_u8(q0b, 4)), xov, 0);
              a10 = vdotq_laneq_s32(a10, vreinterpretq_s8_u8(vandq_u8(q1a, mask_lo)), xev, 0);
              a10 = vdotq_laneq_s32(a10, vreinterpretq_s8_u8(vshrq_n_u8(q1a, 4)), xov, 0);
              a11 = vdotq_laneq_s32(a11, vreinterpretq_s8_u8(vandq_u8(q1b, mask_lo)), xev, 0);
              a11 = vdotq_laneq_s32(a11, vreinterpretq_s8_u8(vshrq_n_u8(q1b, 4)), xov, 0);
            } else if (lane == 1) {
              a00 = vdotq_laneq_s32(a00, vreinterpretq_s8_u8(vandq_u8(q0a, mask_lo)), xev, 1);
              a00 = vdotq_laneq_s32(a00, vreinterpretq_s8_u8(vshrq_n_u8(q0a, 4)), xov, 1);
              a01 = vdotq_laneq_s32(a01, vreinterpretq_s8_u8(vandq_u8(q0b, mask_lo)), xev, 1);
              a01 = vdotq_laneq_s32(a01, vreinterpretq_s8_u8(vshrq_n_u8(q0b, 4)), xov, 1);
              a10 = vdotq_laneq_s32(a10, vreinterpretq_s8_u8(vandq_u8(q1a, mask_lo)), xev, 1);
              a10 = vdotq_laneq_s32(a10, vreinterpretq_s8_u8(vshrq_n_u8(q1a, 4)), xov, 1);
              a11 = vdotq_laneq_s32(a11, vreinterpretq_s8_u8(vandq_u8(q1b, mask_lo)), xev, 1);
              a11 = vdotq_laneq_s32(a11, vreinterpretq_s8_u8(vshrq_n_u8(q1b, 4)), xov, 1);
            } else if (lane == 2) {
              a00 = vdotq_laneq_s32(a00, vreinterpretq_s8_u8(vandq_u8(q0a, mask_lo)), xev, 2);
              a00 = vdotq_laneq_s32(a00, vreinterpretq_s8_u8(vshrq_n_u8(q0a, 4)), xov, 2);
              a01 = vdotq_laneq_s32(a01, vreinterpretq_s8_u8(vandq_u8(q0b, mask_lo)), xev, 2);
              a01 = vdotq_laneq_s32(a01, vreinterpretq_s8_u8(vshrq_n_u8(q0b, 4)), xov, 2);
              a10 = vdotq_laneq_s32(a10, vreinterpretq_s8_u8(vandq_u8(q1a, mask_lo)), xev, 2);
              a10 = vdotq_laneq_s32(a10, vreinterpretq_s8_u8(vshrq_n_u8(q1a, 4)), xov, 2);
              a11 = vdotq_laneq_s32(a11, vreinterpretq_s8_u8(vandq_u8(q1b, mask_lo)), xev, 2);
              a11 = vdotq_laneq_s32(a11, vreinterpretq_s8_u8(vshrq_n_u8(q1b, 4)), xov, 2);
            } else {
              a00 = vdotq_laneq_s32(a00, vreinterpretq_s8_u8(vandq_u8(q0a, mask_lo)), xev, 3);
              a00 = vdotq_laneq_s32(a00, vreinterpretq_s8_u8(vshrq_n_u8(q0a, 4)), xov, 3);
              a01 = vdotq_laneq_s32(a01, vreinterpretq_s8_u8(vandq_u8(q0b, mask_lo)), xev, 3);
              a01 = vdotq_laneq_s32(a01, vreinterpretq_s8_u8(vshrq_n_u8(q0b, 4)), xov, 3);
              a10 = vdotq_laneq_s32(a10, vreinterpretq_s8_u8(vandq_u8(q1a, mask_lo)), xev, 3);
              a10 = vdotq_laneq_s32(a10, vreinterpretq_s8_u8(vshrq_n_u8(q1a, 4)), xov, 3);
              a11 = vdotq_laneq_s32(a11, vreinterpretq_s8_u8(vandq_u8(q1b, mask_lo)), xev, 3);
              a11 = vdotq_laneq_s32(a11, vreinterpretq_s8_u8(vshrq_n_u8(q1b, 4)), xov, 3);
            }
          };
          oneG(0, 0); oneG(1, 1); oneG(2, 2); oneG(3, 3);
        };
        step4(xe0, xo0, 0);
        step4(xe1, xo1, 4);
        const int32x4_t vxsum = vdupq_n_s32(x_sums8[b]);
        const float32x4_t vxs = vdupq_n_f32(x_scales[b]);
        float32x4_t w00, w01, w10, w11;
        loadF16x8Dp(ws0 + b * 8, w00, w01);
        loadF16x8Dp(ws1 + b * 8, w10, w11);
        af00 = vfmaq_f32(af00, vcvtq_f32_s32(vsubq_s32(a00, vxsum)), vmulq_f32(w00, vxs));
        af01 = vfmaq_f32(af01, vcvtq_f32_s32(vsubq_s32(a01, vxsum)), vmulq_f32(w01, vxs));
        af10 = vfmaq_f32(af10, vcvtq_f32_s32(vsubq_s32(a10, vxsum)), vmulq_f32(w10, vxs));
        af11 = vfmaq_f32(af11, vcvtq_f32_s32(vsubq_s32(a11, vxsum)), vmulq_f32(w11, vxs));
      }
      store8(0, r + 0, af00, af01);
      store8(0, r + 8, af10, af11);
    }
    for (; r < row_end; r += 8) {
      const std::size_t rn = r / 8;
      const std::uint8_t* wp0 = w_n8k8 + rn * nb * 256;
      const std::uint16_t* ws0 = w_scales_t + rn * nb * 8;
      float32x4_t af0 = vdupq_n_f32(0.0f), af1 = vdupq_n_f32(0.0f);
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* p0 = wp0 + b * 256;
        const std::int8_t* xe = x_q_eo + b * 64;
        const std::int8_t* xo = xe + 32;
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
        for (std::size_t g = 0; g < 8; ++g) {
          std::int32_t ve, vo;
          std::memcpy(&ve, xe + g * 4, 4);
          std::memcpy(&vo, xo + g * 4, 4);
          const int8x16_t xve = vreinterpretq_s8_s32(vdupq_n_s32(ve));
          const int8x16_t xvo = vreinterpretq_s8_s32(vdupq_n_s32(vo));
          const uint8x16_t qa = vld1q_u8(p0 + g * 32 + 0);
          const uint8x16_t qb = vld1q_u8(p0 + g * 32 + 16);
          a0 = vdotq_s32(a0, vreinterpretq_s8_u8(vandq_u8(qa, mask_lo)), xve);
          a0 = vdotq_s32(a0, vreinterpretq_s8_u8(vshrq_n_u8(qa, 4)), xvo);
          a1 = vdotq_s32(a1, vreinterpretq_s8_u8(vandq_u8(qb, mask_lo)), xve);
          a1 = vdotq_s32(a1, vreinterpretq_s8_u8(vshrq_n_u8(qb, 4)), xvo);
        }
        const int32x4_t vxsum = vdupq_n_s32(x_sums8[b]);
        const float32x4_t vxs = vdupq_n_f32(x_scales[b]);
        float32x4_t w0, w1;
        loadF16x8Dp(ws0 + b * 8, w0, w1);
        af0 = vfmaq_f32(af0, vcvtq_f32_s32(vsubq_s32(a0, vxsum)), vmulq_f32(w0, vxs));
        af1 = vfmaq_f32(af1, vcvtq_f32_s32(vsubq_s32(a1, vxsum)), vmulq_f32(w1, vxs));
      }
      store8(0, r, af0, af1);
    }
    return;
  }

  for (std::size_t r = row_begin; r < row_end; r += 8) {
    const std::size_t rn = r / 8;
    const std::uint8_t* wp_base = w_n8k8 + rn * nb * 256;
    const std::uint16_t* ws_base = w_scales_t + rn * nb * 8;
    for (std::size_t m0 = 0; m0 < M; m0 += 4) {
      const std::size_t tm = std::min<std::size_t>(4, M - m0);
      float32x4_t af0[4], af1[4];
      for (std::size_t k = 0; k < tm; ++k) {
        af0[k] = vdupq_n_f32(0.0f);
        af1[k] = vdupq_n_f32(0.0f);
      }
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* wp = wp_base + b * 256;
        int32x4_t ai0[4], ai1[4];
        for (std::size_t k = 0; k < tm; ++k) {
          ai0[k] = vdupq_n_s32(0);
          ai1[k] = vdupq_n_s32(0);
        }
        for (std::size_t g = 0; g < 8; ++g) {
          const uint8x16_t qa = vld1q_u8(wp + g * 32 + 0);
          const uint8x16_t qb = vld1q_u8(wp + g * 32 + 16);
          const int8x16_t we0 = vreinterpretq_s8_u8(vandq_u8(qa, mask_lo));
          const int8x16_t wo0 = vreinterpretq_s8_u8(vshrq_n_u8(qa, 4));
          const int8x16_t we1 = vreinterpretq_s8_u8(vandq_u8(qb, mask_lo));
          const int8x16_t wo1 = vreinterpretq_s8_u8(vshrq_n_u8(qb, 4));
          for (std::size_t k = 0; k < tm; ++k) {
            const std::int8_t* xe = x_q_eo + (m0 + k) * K + b * 64 + g * 4;
            std::int32_t ve, vo;
            std::memcpy(&ve, xe, 4);
            std::memcpy(&vo, xe + 32, 4);
            const int8x16_t xve = vreinterpretq_s8_s32(vdupq_n_s32(ve));
            const int8x16_t xvo = vreinterpretq_s8_s32(vdupq_n_s32(vo));
            ai0[k] = vdotq_s32(ai0[k], we0, xve);
            ai0[k] = vdotq_s32(ai0[k], wo0, xvo);
            ai1[k] = vdotq_s32(ai1[k], we1, xve);
            ai1[k] = vdotq_s32(ai1[k], wo1, xvo);
          }
        }
        float32x4_t w0, w1;
        loadF16x8Dp(ws_base + b * 8, w0, w1);
        for (std::size_t k = 0; k < tm; ++k) {
          const int32x4_t vxsum = vdupq_n_s32(x_sums8[(m0 + k) * nb + b]);
          const float32x4_t vxs = vdupq_n_f32(x_scales[(m0 + k) * nb + b]);
          af0[k] = vfmaq_f32(af0[k], vcvtq_f32_s32(vsubq_s32(ai0[k], vxsum)), vmulq_f32(w0, vxs));
          af1[k] = vfmaq_f32(af1[k], vcvtq_f32_s32(vsubq_s32(ai1[k], vxsum)), vmulq_f32(w1, vxs));
        }
      }
      for (std::size_t k = 0; k < tm; ++k) store8(m0 + k, r, af0[k], af1[k]);
    }
  }
}

void matmulQ3N8K16RangeArm64Dotprod(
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
  const std::size_t nb = K / 64;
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

  auto store8 = [&](std::size_t m, std::size_t r, float32x4_t v0, float32x4_t v1) noexcept {
    if (bias) {
      if (r + 8 <= row_end) {
        v0 = vaddq_f32(v0, vld1q_f32(bias + r + 0));
        v1 = vaddq_f32(v1, vld1q_f32(bias + r + 4));
      } else {
        alignas(16) float b_arr[8] = {};
        for (std::size_t i = 0; r + i < row_end; ++i) b_arr[i] = bias[r + i];
        v0 = vaddq_f32(v0, vld1q_f32(b_arr + 0));
        v1 = vaddq_f32(v1, vld1q_f32(b_arr + 4));
      }
    }
    if (r + 8 <= row_end) {
      float* dst = out + m * out_stride + r;
      if (accum) {
        const float32x4_t vw = vdupq_n_f32(accum_weight);
        v0 = vfmaq_f32(vld1q_f32(dst + 0), v0, vw);
        v1 = vfmaq_f32(vld1q_f32(dst + 4), v1, vw);
      }
      vst1q_f32(dst + 0, v0);
      vst1q_f32(dst + 4, v1);
    } else {
      alignas(16) float tmp[8];
      vst1q_f32(tmp + 0, v0);
      vst1q_f32(tmp + 4, v1);
      for (std::size_t i = 0; r + i < row_end; ++i) {
        float& dst = out[m * out_stride + r + i];
        if (accum) dst += accum_weight * tmp[i];
        else dst = tmp[i];
      }
    }
  };

  for (std::size_t r = row_begin; r < row_end; r += 8) {
    const std::size_t rn = r / 8;
    const std::uint8_t* wp_base = w_n8k16 + rn * nb * 192;
    const std::uint16_t* ws_base = w_scales_t + rn * nb * 8;
    for (std::size_t m0 = 0; m0 < M; m0 += 4) {
      const std::size_t tm = std::min<std::size_t>(4, M - m0);
      float32x4_t af0[4], af1[4];
      for (std::size_t k = 0; k < tm; ++k) {
        af0[k] = vdupq_n_f32(0.0f);
        af1[k] = vdupq_n_f32(0.0f);
      }
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = wp_base + b * 192;
        const std::uint8_t* hi_blk = blk + 128;
        int32x4_t ai0[4], ai1[4];
        for (std::size_t k = 0; k < tm; ++k) {
          ai0[k] = vdupq_n_s32(0);
          ai1[k] = vdupq_n_s32(0);
        }
        for (std::size_t g = 0; g < 4; ++g) {
          const uint8x16_t qa = vld1q_u8(blk + g * 32 + 0);
          const uint8x16_t qb = vld1q_u8(blk + g * 32 + 16);
          const uint8x16_t hi16 = vld1q_u8(hi_blk + g * 16);
          for (std::size_t lane = 0; lane < 4; ++lane) {
            const uint8x16_t loa = (lane == 0) ? vandq_u8(qa, mask2) : vandq_u8(vshrq_n_u8(qa, static_cast<int>(lane * 2)), mask2);
            const uint8x16_t lob = (lane == 0) ? vandq_u8(qb, mask2) : vandq_u8(vshrq_n_u8(qb, static_cast<int>(lane * 2)), mask2);
            const int8x16_t wa = vreinterpretq_s8_u8(vorrq_u8(loa, vandq_u8(vtstq_u8(vqtbl1q_u8(hi16, vld1q_u8(kIdxLo[lane])), bitmask), v4)));
            const int8x16_t wb = vreinterpretq_s8_u8(vorrq_u8(lob, vandq_u8(vtstq_u8(vqtbl1q_u8(hi16, vld1q_u8(kIdxHi[lane])), bitmask), v4)));
            for (std::size_t k = 0; k < tm; ++k) {
              std::int32_t xv;
              std::memcpy(&xv, x_q_m4 + (m0 + k) * K + b * 64 + lane * 16 + g * 4, 4);
              const int8x16_t x_rep = vreinterpretq_s8_s32(vdupq_n_s32(xv));
              ai0[k] = vdotq_s32(ai0[k], wa, x_rep);
              ai1[k] = vdotq_s32(ai1[k], wb, x_rep);
            }
          }
        }
        float32x4_t w0, w1;
        loadF16x8Dp(ws_base + b * 8, w0, w1);
        for (std::size_t k = 0; k < tm; ++k) {
          const int32x4_t vxsum = vdupq_n_s32(2 * x_sums2[(m0 + k) * nb + b]);
          const float32x4_t vxs = vdupq_n_f32(x_scales[(m0 + k) * nb + b]);
          af0[k] = vfmaq_f32(af0[k], vcvtq_f32_s32(vsubq_s32(ai0[k], vxsum)), vmulq_f32(w0, vxs));
          af1[k] = vfmaq_f32(af1[k], vcvtq_f32_s32(vsubq_s32(ai1[k], vxsum)), vmulq_f32(w1, vxs));
        }
      }
      for (std::size_t k = 0; k < tm; ++k) store8(m0 + k, r, af0[k], af1[k]);
    }
  }
}

void matmulQ2N8K16RangeArm64Dotprod(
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
  const std::size_t nb = K / 64;
  const uint8x16_t mask2 = vdupq_n_u8(0x03);

  auto store8 = [&](std::size_t m, std::size_t r, float32x4_t v0, float32x4_t v1) noexcept {
    if (bias) {
      if (r + 8 <= row_end) {
        v0 = vaddq_f32(v0, vld1q_f32(bias + r + 0));
        v1 = vaddq_f32(v1, vld1q_f32(bias + r + 4));
      } else {
        alignas(16) float b_arr[8] = {};
        for (std::size_t i = 0; r + i < row_end; ++i) b_arr[i] = bias[r + i];
        v0 = vaddq_f32(v0, vld1q_f32(b_arr + 0));
        v1 = vaddq_f32(v1, vld1q_f32(b_arr + 4));
      }
    }
    if (r + 8 <= row_end) {
      float* dst = out + m * out_stride + r;
      if (accum) {
        const float32x4_t vw = vdupq_n_f32(accum_weight);
        v0 = vfmaq_f32(vld1q_f32(dst + 0), v0, vw);
        v1 = vfmaq_f32(vld1q_f32(dst + 4), v1, vw);
      }
      vst1q_f32(dst + 0, v0);
      vst1q_f32(dst + 4, v1);
    } else {
      alignas(16) float tmp[8];
      vst1q_f32(tmp + 0, v0);
      vst1q_f32(tmp + 4, v1);
      for (std::size_t i = 0; r + i < row_end; ++i) {
        float& dst = out[m * out_stride + r + i];
        if (accum) dst += accum_weight * tmp[i];
        else dst = tmp[i];
      }
    }
  };

  for (std::size_t r = row_begin; r < row_end; r += 8) {
    const std::size_t rn = r / 8;
    const std::uint8_t* wp_base = w_n8k16 + rn * nb * 128;
    const std::uint16_t* ws_base = w_scales_t + rn * nb * 8;
    for (std::size_t m0 = 0; m0 < M; m0 += 4) {
      const std::size_t tm = std::min<std::size_t>(4, M - m0);
      float32x4_t af0[4], af1[4];
      for (std::size_t k = 0; k < tm; ++k) {
        af0[k] = vdupq_n_f32(0.0f);
        af1[k] = vdupq_n_f32(0.0f);
      }
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = wp_base + b * 128;
        int32x4_t ai0[4], ai1[4];
        for (std::size_t k = 0; k < tm; ++k) {
          ai0[k] = vdupq_n_s32(0);
          ai1[k] = vdupq_n_s32(0);
        }
        for (std::size_t g = 0; g < 4; ++g) {
          const uint8x16_t qa = vld1q_u8(blk + g * 32 + 0);
          const uint8x16_t qb = vld1q_u8(blk + g * 32 + 16);
          for (std::size_t lane = 0; lane < 4; ++lane) {
            const int8x16_t wa = vreinterpretq_s8_u8(
                (lane == 0) ? vandq_u8(qa, mask2) : vandq_u8(vshrq_n_u8(qa, static_cast<int>(lane * 2)), mask2));
            const int8x16_t wb = vreinterpretq_s8_u8(
                (lane == 0) ? vandq_u8(qb, mask2) : vandq_u8(vshrq_n_u8(qb, static_cast<int>(lane * 2)), mask2));
            for (std::size_t k = 0; k < tm; ++k) {
              std::int32_t xv;
              std::memcpy(&xv, x_q_m4 + (m0 + k) * K + b * 64 + lane * 16 + g * 4, 4);
              const int8x16_t x_rep = vreinterpretq_s8_s32(vdupq_n_s32(xv));
              ai0[k] = vdotq_s32(ai0[k], wa, x_rep);
              ai1[k] = vdotq_s32(ai1[k], wb, x_rep);
            }
          }
        }
        float32x4_t w0, w1;
        loadF16x8Dp(ws_base + b * 8, w0, w1);
        for (std::size_t k = 0; k < tm; ++k) {
          const int32x4_t vxsum = vdupq_n_s32(x_sums2[(m0 + k) * nb + b]);
          const float32x4_t vxs = vdupq_n_f32(x_scales[(m0 + k) * nb + b]);
          af0[k] = vfmaq_f32(af0[k], vcvtq_f32_s32(vsubq_s32(ai0[k], vxsum)), vmulq_f32(w0, vxs));
          af1[k] = vfmaq_f32(af1[k], vcvtq_f32_s32(vsubq_s32(ai1[k], vxsum)), vmulq_f32(w1, vxs));
        }
      }
      for (std::size_t k = 0; k < tm; ++k) store8(m0 + k, r, af0[k], af1[k]);
    }
  }
}

void matmulQ2G16N8K16RangeArm64Dotprod(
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
  const std::size_t nb = K / 64;
  std::int32_t stack_sums[1024];
  std::vector<std::int32_t> heap_sums;
  const std::int32_t* sums16 = ensureXSums16Dp(x_q_m4, x_sums16, M, K, stack_sums, 1024, heap_sums);
  const uint8x16_t mask2 = vdupq_n_u8(0x03);

  auto store8 = [&](std::size_t m, std::size_t r, float32x4_t v0, float32x4_t v1) noexcept {
    if (bias) {
      if (r + 8 <= row_end) {
        v0 = vaddq_f32(v0, vld1q_f32(bias + r + 0));
        v1 = vaddq_f32(v1, vld1q_f32(bias + r + 4));
      } else {
        alignas(16) float b_arr[8] = {};
        for (std::size_t i = 0; r + i < row_end; ++i) b_arr[i] = bias[r + i];
        v0 = vaddq_f32(v0, vld1q_f32(b_arr + 0));
        v1 = vaddq_f32(v1, vld1q_f32(b_arr + 4));
      }
    }
    if (r + 8 <= row_end) {
      float* dst = out + m * out_stride + r;
      if (accum) {
        const float32x4_t vw = vdupq_n_f32(accum_weight);
        v0 = vfmaq_f32(vld1q_f32(dst + 0), v0, vw);
        v1 = vfmaq_f32(vld1q_f32(dst + 4), v1, vw);
      }
      vst1q_f32(dst + 0, v0);
      vst1q_f32(dst + 4, v1);
    } else {
      alignas(16) float tmp[8];
      vst1q_f32(tmp + 0, v0);
      vst1q_f32(tmp + 4, v1);
      for (std::size_t i = 0; r + i < row_end; ++i) {
        float& dst = out[m * out_stride + r + i];
        if (accum) dst += accum_weight * tmp[i];
        else dst = tmp[i];
      }
    }
  };

  for (std::size_t r = row_begin; r < row_end; r += 8) {
    const std::size_t rn = r / 8;
    const std::uint8_t* wp_base = w_n8k16 + rn * nb * 160;
    const std::uint16_t* ws_base = w_scales_t + rn * nb * 8;
    for (std::size_t m0 = 0; m0 < M; m0 += 4) {
      const std::size_t tm = std::min<std::size_t>(4, M - m0);
      float32x4_t af0[4], af1[4];
      for (std::size_t k = 0; k < tm; ++k) {
        af0[k] = vdupq_n_f32(0.0f);
        af1[k] = vdupq_n_f32(0.0f);
      }
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = wp_base + b * 160;
        int32x4_t ai0[4], ai1[4];
        for (std::size_t k = 0; k < tm; ++k) {
          ai0[k] = vdupq_n_s32(0);
          ai1[k] = vdupq_n_s32(0);
        }
        for (std::size_t g = 0; g < 4; ++g) {
          int32x4_t d0[4], d1[4];
          for (std::size_t k = 0; k < tm; ++k) {
            d0[k] = vdupq_n_s32(0);
            d1[k] = vdupq_n_s32(0);
          }
          const uint8x16_t qa = vld1q_u8(blk + g * 32 + 0);
          const uint8x16_t qb = vld1q_u8(blk + g * 32 + 16);
          for (std::size_t lane = 0; lane < 4; ++lane) {
            const int8x16_t wa = vreinterpretq_s8_u8(
                (lane == 0) ? vandq_u8(qa, mask2) : vandq_u8(vshrq_n_u8(qa, static_cast<int>(lane * 2)), mask2));
            const int8x16_t wb = vreinterpretq_s8_u8(
                (lane == 0) ? vandq_u8(qb, mask2) : vandq_u8(vshrq_n_u8(qb, static_cast<int>(lane * 2)), mask2));
            for (std::size_t k = 0; k < tm; ++k) {
              std::int32_t xv;
              std::memcpy(&xv, x_q_m4 + (m0 + k) * K + b * 64 + lane * 16 + g * 4, 4);
              const int8x16_t x_rep = vreinterpretq_s8_s32(vdupq_n_s32(xv));
              d0[k] = vdotq_s32(d0[k], wa, x_rep);
              d1[k] = vdotq_s32(d1[k], wb, x_rep);
            }
          }
          const int16x8_t sub16 = vmovl_s8(vld1_s8(reinterpret_cast<const std::int8_t*>(blk + 128 + g * 8)));
          const int32x4_t sub_lo = vmovl_s16(vget_low_s16(sub16));
          const int32x4_t sub_hi = vmovl_s16(vget_high_s16(sub16));
          for (std::size_t k = 0; k < tm; ++k) {
            const int32x4_t vxsum = vdupq_n_s32(sums16[((m0 + k) * nb + b) * 4 + g]);
            ai0[k] = vmlaq_s32(ai0[k], vsubq_s32(d0[k], vxsum), sub_lo);
            ai1[k] = vmlaq_s32(ai1[k], vsubq_s32(d1[k], vxsum), sub_hi);
          }
        }
        float32x4_t w0, w1;
        loadF16x8Dp(ws_base + b * 8, w0, w1);
        for (std::size_t k = 0; k < tm; ++k) {
          const float32x4_t vxs = vdupq_n_f32(x_scales[(m0 + k) * nb + b]);
          af0[k] = vfmaq_f32(af0[k], vcvtq_f32_s32(ai0[k]), vmulq_f32(w0, vxs));
          af1[k] = vfmaq_f32(af1[k], vcvtq_f32_s32(ai1[k]), vmulq_f32(w1, vxs));
        }
      }
      for (std::size_t k = 0; k < tm; ++k) store8(m0 + k, r, af0[k], af1[k]);
    }
  }
}

void matmulQ8N8K8RouterArm64Dotprod(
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
  const std::size_t nb = K / 64;
  for (std::size_t r = row_begin; r < row_end; r += 8) {
    const std::size_t rn = r / 8;
    const std::size_t r_lim = std::min<std::size_t>(8, row_end - r);
    const std::int8_t* wp_base = w_n8k8 + rn * nb * 512;
    const float* ws_base = w_scales_t + rn * nb * 8;
    for (std::size_t m0 = 0; m0 < M; m0 += 4) {
      const std::size_t tm = std::min<std::size_t>(4, M - m0);
      float32x4_t af0[4], af1[4];
      for (std::size_t k = 0; k < tm; ++k) {
        af0[k] = vdupq_n_f32(0.0f);
        af1[k] = vdupq_n_f32(0.0f);
      }
      for (std::size_t b = 0; b < nb; ++b) {
        const std::int8_t* wp = wp_base + b * 512;
        int32x4_t ai0[4], ai1[4];
        for (std::size_t k = 0; k < tm; ++k) {
          ai0[k] = vdupq_n_s32(0);
          ai1[k] = vdupq_n_s32(0);
        }
        for (std::size_t g = 0; g < 8; ++g) {
          const int8x16_t we0 = vld1q_s8(wp + g * 64 + 0);
          const int8x16_t we1 = vld1q_s8(wp + g * 64 + 16);
          const int8x16_t wo0 = vld1q_s8(wp + g * 64 + 32);
          const int8x16_t wo1 = vld1q_s8(wp + g * 64 + 48);
          for (std::size_t k = 0; k < tm; ++k) {
            const std::int8_t* xe = x_q_eo + (m0 + k) * K + b * 64 + g * 4;
            std::int32_t ve, vo;
            std::memcpy(&ve, xe, 4);
            std::memcpy(&vo, xe + 32, 4);
            const int8x16_t xve = vreinterpretq_s8_s32(vdupq_n_s32(ve));
            const int8x16_t xvo = vreinterpretq_s8_s32(vdupq_n_s32(vo));
            ai0[k] = vdotq_s32(ai0[k], we0, xve);
            ai0[k] = vdotq_s32(ai0[k], wo0, xvo);
            ai1[k] = vdotq_s32(ai1[k], we1, xve);
            ai1[k] = vdotq_s32(ai1[k], wo1, xvo);
          }
        }
        const float32x4_t w0 = vld1q_f32(ws_base + b * 8 + 0);
        const float32x4_t w1 = vld1q_f32(ws_base + b * 8 + 4);
        for (std::size_t k = 0; k < tm; ++k) {
          const float32x4_t vxs = vdupq_n_f32(x_scales[(m0 + k) * nb + b]);
          af0[k] = vfmaq_f32(af0[k], vcvtq_f32_s32(ai0[k]), vmulq_f32(w0, vxs));
          af1[k] = vfmaq_f32(af1[k], vcvtq_f32_s32(ai1[k]), vmulq_f32(w1, vxs));
        }
      }
      for (std::size_t k = 0; k < tm; ++k) {
        if (bias && r_lim == 8) {
          vst1q_f32(out + (m0 + k) * out_stride + r + 0, vaddq_f32(af0[k], vld1q_f32(bias + r + 0)));
          vst1q_f32(out + (m0 + k) * out_stride + r + 4, vaddq_f32(af1[k], vld1q_f32(bias + r + 4)));
        } else {
          alignas(16) float tmp[8];
          vst1q_f32(tmp + 0, af0[k]);
          vst1q_f32(tmp + 4, af1[k]);
          for (std::size_t i = 0; i < r_lim; ++i) {
            out[(m0 + k) * out_stride + r + i] = tmp[i] + (bias ? bias[r + i] : 0.0f);
          }
        }
      }
    }
  }
}

void gqaAttentionGroupF16PrefixArm64Fp16(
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
  if (head_dim == 128 && num_q_in_group <= 8) {
    alignas(16) float q_buf[8][128];
    alignas(16) float o_buf[8][128];
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      std::memcpy(q_buf[g], q_token + (qh_start + g) * 128, 128 * sizeof(float));
      std::memset(o_buf[g], 0, 128 * sizeof(float));
    }
    float32x4_t vm0 = vdupq_n_f32(-1e30f), vm1 = vdupq_n_f32(-1e30f);
    float32x4_t vl0 = vdupq_n_f32(0.0f), vl1 = vdupq_n_f32(0.0f);
    if (prefix_len > 0 && prefix_k_head && prefix_v_head) {
      gqaScanSegmentF16Dp(q_buf, o_buf, vm0, vm1, vl0, vl1, prefix_k_head, prefix_v_head, 0, prefix_len, num_q_in_group, scale);
    }
    if (suffix_len > 0 && suffix_k_head && suffix_v_head) {
      gqaScanSegmentF16Dp(q_buf, o_buf, vm0, vm1, vl0, vl1, suffix_k_head, suffix_v_head, 0, suffix_len, num_q_in_group, scale);
    }
    alignas(16) float l_arr[8];
    vst1q_f32(l_arr, vl0);
    vst1q_f32(l_arr + 4, vl1);
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      const float32x4_t vinv = vdupq_n_f32(l_arr[g] > 0.0f ? (1.0f / l_arr[g]) : 0.0f);
      float* dst = attn_token + (qh_start + g) * 128;
      for (std::size_t d = 0; d < 128; d += 4) {
        vst1q_f32(dst + d, vmulq_f32(vld1q_f32(o_buf[g] + d), vinv));
      }
    }
    return;
  }
  gqaAttentionGroupF16PrefixArm64(
      q_token, prefix_k_head, prefix_v_head, prefix_len,
      suffix_k_head, suffix_v_head, suffix_len,
      num_q_in_group, qh_start, head_dim, scale, attn_token);
}

void gqaAttentionBatchGroupF16PrefixArm64Fp16(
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
  if (head_dim != 128 || num_q_in_group > 8 || num_q_tokens <= 1) {
    for (std::size_t qt = 0; qt < num_q_tokens; ++qt) {
      gqaAttentionGroupF16PrefixArm64Fp16(
          q_tokens[qt], prefix_k_head, prefix_v_head, prefix_len,
          suffix_k_head, suffix_v_head, q_valid_suffix_lens[qt],
          num_q_in_group, qh_start, head_dim, scale, attn_tokens[qt]);
    }
    return;
  }
  for (std::size_t q0 = 0; q0 < num_q_tokens; q0 += 4) {
    const std::size_t qt_cnt = std::min<std::size_t>(4, num_q_tokens - q0);
    alignas(16) float q_buf[4][8][128];
    alignas(16) float o_buf[4][8][128];
    float32x4_t vm0[4], vm1[4], vl0[4], vl1[4];
    std::size_t tile_max_suf = 0;
    for (std::size_t q = 0; q < qt_cnt; ++q) {
      vm0[q] = vm1[q] = vdupq_n_f32(-1e30f);
      vl0[q] = vl1[q] = vdupq_n_f32(0.0f);
      tile_max_suf = std::max(tile_max_suf, q_valid_suffix_lens[q0 + q]);
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        std::memcpy(q_buf[q][g], q_tokens[q0 + q] + (qh_start + g) * 128, 128 * sizeof(float));
        std::memset(o_buf[q][g], 0, 128 * sizeof(float));
      }
    }
    auto process_kv = [&](const std::uint16_t* k_base, const std::uint16_t* v_base, std::size_t len, bool check_causal) {
      for (std::size_t t = 0; t < len; ++t) {
        const std::uint16_t* kt = k_base + t * 128;
        const std::uint16_t* vt = v_base + t * 128;
        float32x4_t kf[32], vf[32];
        for (std::size_t d = 0; d < 16; ++d) {
          loadF16x8Dp(kt + d * 8, kf[d * 2], kf[d * 2 + 1]);
          loadF16x8Dp(vt + d * 8, vf[d * 2], vf[d * 2 + 1]);
        }
        for (std::size_t q = 0; q < qt_cnt; ++q) {
          if (check_causal && t >= q_valid_suffix_lens[q0 + q]) continue;
          gqaUpdateGroup128Dp(q_buf[q], o_buf[q], vm0[q], vm1[q], vl0[q], vl1[q], kf, vf, num_q_in_group, scale);
        }
      }
    };
    if (prefix_len > 0 && prefix_k_head && prefix_v_head) process_kv(prefix_k_head, prefix_v_head, prefix_len, false);
    const std::size_t suf_lim = std::min(max_suffix_len, tile_max_suf);
    if (suf_lim > 0 && suffix_k_head && suffix_v_head) process_kv(suffix_k_head, suffix_v_head, suf_lim, true);

    for (std::size_t q = 0; q < qt_cnt; ++q) {
      alignas(16) float l_arr[8];
      vst1q_f32(l_arr, vl0[q]);
      vst1q_f32(l_arr + 4, vl1[q]);
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        const float32x4_t vinv = vdupq_n_f32(l_arr[g] > 0.0f ? (1.0f / l_arr[g]) : 0.0f);
        float* dst = attn_tokens[q0 + q] + (qh_start + g) * 128;
        for (std::size_t d = 0; d < 128; d += 4) {
          vst1q_f32(dst + d, vmulq_f32(vld1q_f32(o_buf[q][g] + d), vinv));
        }
      }
    }
  }
}

void gqaAttentionSplitKF16PrefixArm64Fp16(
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
  if (head_dim == 128 && num_q_in_group <= 8) {
    alignas(16) float q_buf[8][128];
    alignas(16) float o_buf[8][128];
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      std::memcpy(q_buf[g], q_token + (qh_start + g) * 128, 128 * sizeof(float));
      std::memset(o_buf[g], 0, 128 * sizeof(float));
    }
    float32x4_t vm0 = vdupq_n_f32(-1e30f), vm1 = vdupq_n_f32(-1e30f);
    float32x4_t vl0 = vdupq_n_f32(0.0f), vl1 = vdupq_n_f32(0.0f);
    if (pos_begin < prefix_len && prefix_k_head && prefix_v_head) {
      const std::size_t pe = std::min(pos_end, prefix_len);
      if (pos_begin < pe) gqaScanSegmentF16Dp(q_buf, o_buf, vm0, vm1, vl0, vl1, prefix_k_head, prefix_v_head, pos_begin, pe, num_q_in_group, scale);
    }
    if (pos_end > prefix_len && suffix_k_head && suffix_v_head) {
      const std::size_t sb = pos_begin > prefix_len ? (pos_begin - prefix_len) : 0;
      const std::size_t se = std::min(suffix_len, pos_end - prefix_len);
      if (sb < se) gqaScanSegmentF16Dp(q_buf, o_buf, vm0, vm1, vl0, vl1, suffix_k_head, suffix_v_head, sb, se, num_q_in_group, scale);
    }
    alignas(16) float m_arr[8], l_arr[8];
    vst1q_f32(m_arr, vm0);
    vst1q_f32(m_arr + 4, vm1);
    vst1q_f32(l_arr, vl0);
    vst1q_f32(l_arr + 4, vl1);
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      partial_m[g] = m_arr[g];
      partial_l[g] = l_arr[g];
      std::memcpy(partial_o + g * 128, o_buf[g], 128 * sizeof(float));
    }
    return;
  }
  gqaAttentionSplitKF16PrefixArm64(
      q_token, prefix_k_head, prefix_v_head, prefix_len,
      suffix_k_head, suffix_v_head, suffix_len, pos_begin, pos_end,
      num_q_in_group, qh_start, head_dim, scale, partial_o, partial_m, partial_l);
}

void gqaAttentionGroupI8PrefixArm64Fp16(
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
  if (head_dim == 128 && num_q_in_group <= 8) {
    alignas(16) float q_buf[8][128];
    alignas(16) float o_buf[8][128];
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      std::memcpy(q_buf[g], q_token + (qh_start + g) * 128, 128 * sizeof(float));
      std::memset(o_buf[g], 0, 128 * sizeof(float));
    }
    float32x4_t vm0 = vdupq_n_f32(-1e30f), vm1 = vdupq_n_f32(-1e30f);
    float32x4_t vl0 = vdupq_n_f32(0.0f), vl1 = vdupq_n_f32(0.0f);
    if (prefix_len > 0 && prefix_k_head && prefix_v_head) {
      gqaScanSegmentI8Dp(q_buf, o_buf, vm0, vm1, vl0, vl1, prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, 0, prefix_len, num_q_in_group, scale);
    }
    if (suffix_len > 0 && suffix_k_head && suffix_v_head) {
      gqaScanSegmentI8Dp(q_buf, o_buf, vm0, vm1, vl0, vl1, suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, 0, suffix_len, num_q_in_group, scale);
    }
    alignas(16) float l_arr[8];
    vst1q_f32(l_arr, vl0);
    vst1q_f32(l_arr + 4, vl1);
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      const float32x4_t vinv = vdupq_n_f32(l_arr[g] > 0.0f ? (1.0f / l_arr[g]) : 0.0f);
      float* dst = attn_token + (qh_start + g) * 128;
      for (std::size_t d = 0; d < 128; d += 4) {
        vst1q_f32(dst + d, vmulq_f32(vld1q_f32(o_buf[g] + d), vinv));
      }
    }
    return;
  }
  gqaAttentionGroupI8PrefixArm64(
      q_token, prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, prefix_len,
      suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, suffix_len,
      num_q_in_group, qh_start, head_dim, scale, attn_token);
}

void gqaAttentionBatchGroupI8PrefixArm64Fp16(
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
  if (head_dim != 128 || num_q_in_group > 8 || num_q_tokens <= 1) {
    for (std::size_t qt = 0; qt < num_q_tokens; ++qt) {
      gqaAttentionGroupI8PrefixArm64Fp16(
          q_tokens[qt], prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, prefix_len,
          suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, q_valid_suffix_lens[qt],
          num_q_in_group, qh_start, head_dim, scale, attn_tokens[qt]);
    }
    return;
  }
  for (std::size_t q0 = 0; q0 < num_q_tokens; q0 += 4) {
    const std::size_t qt_cnt = std::min<std::size_t>(4, num_q_tokens - q0);
    alignas(16) float q_buf[4][8][128];
    alignas(16) float o_buf[4][8][128];
    float32x4_t vm0[4], vm1[4], vl0[4], vl1[4];
    std::size_t tile_max_suf = 0;
    for (std::size_t q = 0; q < qt_cnt; ++q) {
      vm0[q] = vm1[q] = vdupq_n_f32(-1e30f);
      vl0[q] = vl1[q] = vdupq_n_f32(0.0f);
      tile_max_suf = std::max(tile_max_suf, q_valid_suffix_lens[q0 + q]);
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        std::memcpy(q_buf[q][g], q_tokens[q0 + q] + (qh_start + g) * 128, 128 * sizeof(float));
        std::memset(o_buf[q][g], 0, 128 * sizeof(float));
      }
    }
    auto process_kv = [&](const std::int8_t* k_base, const std::uint16_t* k_sc,
                          const std::int8_t* v_base, const std::uint16_t* v_sc,
                          std::size_t len, bool check_causal) {
      for (std::size_t t = 0; t < len; ++t) {
        const std::int8_t* kt = k_base + t * 128;
        const std::int8_t* vt = v_base + t * 128;
        const float32x4_t vksc = vdupq_n_f32(fp16ToFp32Dp(k_sc[t]));
        const float32x4_t vvsc = vdupq_n_f32(fp16ToFp32Dp(v_sc[t]));
        float32x4_t kf[32], vf[32];
        for (std::size_t g = 0; g < 8; ++g) {
          const int8x16_t k8 = vld1q_s8(kt + g * 16);
          const int8x16_t v8 = vld1q_s8(vt + g * 16);
          const int16x8_t k16_0 = vmovl_s8(vget_low_s8(k8));
          const int16x8_t k16_1 = vmovl_s8(vget_high_s8(k8));
          const int16x8_t v16_0 = vmovl_s8(vget_low_s8(v8));
          const int16x8_t v16_1 = vmovl_s8(vget_high_s8(v8));
          kf[g * 4 + 0] = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(k16_0))), vksc);
          kf[g * 4 + 1] = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(k16_0))), vksc);
          kf[g * 4 + 2] = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(k16_1))), vksc);
          kf[g * 4 + 3] = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(k16_1))), vksc);
          vf[g * 4 + 0] = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16_0))), vvsc);
          vf[g * 4 + 1] = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(v16_0))), vvsc);
          vf[g * 4 + 2] = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16_1))), vvsc);
          vf[g * 4 + 3] = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(v16_1))), vvsc);
        }
        for (std::size_t q = 0; q < qt_cnt; ++q) {
          if (check_causal && t >= q_valid_suffix_lens[q0 + q]) continue;
          gqaUpdateGroup128Dp(q_buf[q], o_buf[q], vm0[q], vm1[q], vl0[q], vl1[q], kf, vf, num_q_in_group, scale);
        }
      }
    };
    if (prefix_len > 0 && prefix_k_head && prefix_v_head) {
      process_kv(prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, prefix_len, false);
    }
    const std::size_t suf_lim = std::min(max_suffix_len, tile_max_suf);
    if (suf_lim > 0 && suffix_k_head && suffix_v_head) {
      process_kv(suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, suf_lim, true);
    }

    for (std::size_t q = 0; q < qt_cnt; ++q) {
      alignas(16) float l_arr[8];
      vst1q_f32(l_arr, vl0[q]);
      vst1q_f32(l_arr + 4, vl1[q]);
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        const float32x4_t vinv = vdupq_n_f32(l_arr[g] > 0.0f ? (1.0f / l_arr[g]) : 0.0f);
        float* dst = attn_tokens[q0 + q] + (qh_start + g) * 128;
        for (std::size_t d = 0; d < 128; d += 4) {
          vst1q_f32(dst + d, vmulq_f32(vld1q_f32(o_buf[q][g] + d), vinv));
        }
      }
    }
  }
}

void gqaAttentionSplitKI8PrefixArm64Fp16(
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
  if (head_dim == 128 && num_q_in_group <= 8) {
    alignas(16) float q_buf[8][128];
    alignas(16) float o_buf[8][128];
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      std::memcpy(q_buf[g], q_token + (qh_start + g) * 128, 128 * sizeof(float));
      std::memset(o_buf[g], 0, 128 * sizeof(float));
    }
    float32x4_t vm0 = vdupq_n_f32(-1e30f), vm1 = vdupq_n_f32(-1e30f);
    float32x4_t vl0 = vdupq_n_f32(0.0f), vl1 = vdupq_n_f32(0.0f);
    if (pos_begin < prefix_len && prefix_k_head && prefix_v_head) {
      const std::size_t pe = std::min(pos_end, prefix_len);
      if (pos_begin < pe) gqaScanSegmentI8Dp(q_buf, o_buf, vm0, vm1, vl0, vl1, prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, pos_begin, pe, num_q_in_group, scale);
    }
    if (pos_end > prefix_len && suffix_k_head && suffix_v_head) {
      const std::size_t sb = pos_begin > prefix_len ? (pos_begin - prefix_len) : 0;
      const std::size_t se = std::min(suffix_len, pos_end - prefix_len);
      if (sb < se) gqaScanSegmentI8Dp(q_buf, o_buf, vm0, vm1, vl0, vl1, suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, sb, se, num_q_in_group, scale);
    }
    alignas(16) float m_arr[8], l_arr[8];
    vst1q_f32(m_arr, vm0);
    vst1q_f32(m_arr + 4, vm1);
    vst1q_f32(l_arr, vl0);
    vst1q_f32(l_arr + 4, vl1);
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      partial_m[g] = m_arr[g];
      partial_l[g] = l_arr[g];
      std::memcpy(partial_o + g * 128, o_buf[g], 128 * sizeof(float));
    }
    return;
  }
  gqaAttentionSplitKI8PrefixArm64(
      q_token, prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, prefix_len,
      suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, suffix_len,
      pos_begin, pos_end, num_q_in_group, qh_start, head_dim, scale,
      partial_o, partial_m, partial_l);
}

}  // namespace mtran::hy_mt3::ops::detail
#endif
