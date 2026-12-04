// Baseline ARMv8.0 NEON kernels for HY-MT3 (no DotProd/FP16-arith/I8MM).
// Safe to execute on any AArch64 CPU (Linux, Android, macOS, Windows ARM64).
#include "llm_ops_internal.h"

#if defined(__aarch64__) || defined(_M_ARM64)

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

inline float fp16ToFp32Arm64(std::uint16_t h) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
  const std::uint32_t sign = (static_cast<std::uint32_t>(h & 0x8000u)) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1Fu;
  const std::uint32_t mant = h & 0x3FFu;
  std::uint32_t bits = 0;
  if (exp == 0) {
    if (mant != 0) {
      std::uint32_t m = mant;
      std::uint32_t e = 127 - 15 + 1;
      while ((m & 0x400u) == 0) {
        m <<= 1;
        --e;
      }
      bits = sign | (e << 23) | ((m & 0x3FFu) << 13);
    } else {
      bits = sign;
    }
  } else if (exp == 0x1Fu) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
#else
  uint16x4_t v = vdup_n_u16(h);
  float32x4_t f = vcvt_f32_f16(vreinterpret_f16_u16(v));
  return vgetq_lane_f32(f, 0);
#endif
}

inline std::uint16_t fp32ToFp16Arm64(float f) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
  std::uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  const std::uint32_t sign = (bits >> 16) & 0x8000u;
  const int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 15;
  std::uint32_t mant = bits & 0x7FFFFFu;
  if ((bits & 0x7FFFFFFFu) == 0) return static_cast<std::uint16_t>(sign);
  if (((bits >> 23) & 0xFFu) == 0xFFu) {
    return static_cast<std::uint16_t>(sign | 0x7C00u | (mant ? ((mant >> 13) | 1u) : 0u));
  }
  if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00u);
  if (exp <= 0) {
    if (exp < -10) return static_cast<std::uint16_t>(sign);
    mant = (mant | 0x800000u) >> (1 - exp);
    return static_cast<std::uint16_t>(sign | ((mant + 0x1000u) >> 13));
  }
  const std::uint32_t rounded = ((static_cast<std::uint32_t>(exp) << 10) | (mant >> 13)) +
                                (((mant >> 12) & 1u) & ((mant & 0xFFFu) != 0 || ((mant >> 13) & 1u)));
  return static_cast<std::uint16_t>(sign | rounded);
#else
  float16x4_t h = vcvt_f16_f32(vdupq_n_f32(f));
  return vget_lane_u16(vreinterpret_u16_f16(h), 0);
#endif
}

inline float32x4_t loadF16x4ToF32(const std::uint16_t* ptr) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
  float tmp[4] = {
    fp16ToFp32Arm64(ptr[0]),
    fp16ToFp32Arm64(ptr[1]),
    fp16ToFp32Arm64(ptr[2]),
    fp16ToFp32Arm64(ptr[3]),
  };
  return vld1q_f32(tmp);
#else
  return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(ptr)));
#endif
}

inline float32x4_t fastExpArm64(float32x4_t x) noexcept {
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

inline void ropeNormHeadArm64(
    const float* x,
    const float* cos_row,
    const float* sin_row,
    const float* weight,
    std::size_t head_dim,
    float eps,
    float* out,
    bool qk_norm_before_rope) noexcept {
  const std::size_t half = head_dim / 2;
  if (head_dim == 128) {
    if (qk_norm_before_rope) {
      float32x4_t sq0 = vdupq_n_f32(0.0f);
      float32x4_t sq1 = vdupq_n_f32(0.0f);
      for (std::size_t i = 0; i < 64; i += 4) {
        const float32x4_t x0 = vld1q_f32(x + i);
        const float32x4_t x1 = vld1q_f32(x + 64 + i);
        sq0 = vfmaq_f32(sq0, x0, x0);
        sq1 = vfmaq_f32(sq1, x1, x1);
      }
      const float inv_rms = 1.0f / std::sqrt(vaddvq_f32(vaddq_f32(sq0, sq1)) * (1.0f / 128.0f) + eps);
      const float32x4_t vinv = vdupq_n_f32(inv_rms);
      for (std::size_t i = 0; i < 64; i += 4) {
        const float32x4_t n0 = vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(weight + i));
        const float32x4_t n1 = vmulq_f32(vmulq_f32(vld1q_f32(x + 64 + i), vinv), vld1q_f32(weight + 64 + i));
        const float32x4_t c = vld1q_f32(cos_row + i);
        const float32x4_t s = vld1q_f32(sin_row + i);
        vst1q_f32(out + i, vfmsq_f32(vmulq_f32(n0, c), n1, s));
        vst1q_f32(out + 64 + i, vfmaq_f32(vmulq_f32(n1, c), n0, s));
      }
      return;
    }
    alignas(16) float r_buf[128];
    float32x4_t sq0 = vdupq_n_f32(0.0f);
    float32x4_t sq1 = vdupq_n_f32(0.0f);
    for (std::size_t i = 0; i < 64; i += 4) {
      const float32x4_t x0 = vld1q_f32(x + i);
      const float32x4_t x1 = vld1q_f32(x + 64 + i);
      const float32x4_t c = vld1q_f32(cos_row + i);
      const float32x4_t s = vld1q_f32(sin_row + i);
      const float32x4_t r0 = vfmsq_f32(vmulq_f32(x0, c), x1, s);
      const float32x4_t r1 = vfmaq_f32(vmulq_f32(x1, c), x0, s);
      vst1q_f32(r_buf + i, r0);
      vst1q_f32(r_buf + 64 + i, r1);
      sq0 = vfmaq_f32(sq0, r0, r0);
      sq1 = vfmaq_f32(sq1, r1, r1);
    }
    const float inv_rms = 1.0f / std::sqrt(vaddvq_f32(vaddq_f32(sq0, sq1)) * (1.0f / 128.0f) + eps);
    const float32x4_t vinv = vdupq_n_f32(inv_rms);
    for (std::size_t i = 0; i < 128; i += 4) {
      vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(r_buf + i), vinv), vld1q_f32(weight + i)));
    }
    return;
  }

  std::vector<float> r_vec;
  float r_stack[256];
  float* r_buf = head_dim <= 256 ? r_stack : (r_vec.resize(head_dim), r_vec.data());
  if (qk_norm_before_rope) {
    float32x4_t sq = vdupq_n_f32(0.0f);
    std::size_t d = 0;
    for (; d + 4 <= head_dim; d += 4) {
      const float32x4_t xv = vld1q_f32(x + d);
      sq = vfmaq_f32(sq, xv, xv);
    }
    float sum_sq = vaddvq_f32(sq);
    for (; d < head_dim; ++d) sum_sq += x[d] * x[d];
    const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(head_dim) + eps);
    const float32x4_t vinv = vdupq_n_f32(inv_rms);
    std::size_t i = 0;
    for (; i + 4 <= half; i += 4) {
      const float32x4_t n0 = vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(weight + i));
      const float32x4_t n1 = vmulq_f32(vmulq_f32(vld1q_f32(x + half + i), vinv), vld1q_f32(weight + half + i));
      const float32x4_t c = vld1q_f32(cos_row + i);
      const float32x4_t s = vld1q_f32(sin_row + i);
      vst1q_f32(out + i, vfmsq_f32(vmulq_f32(n0, c), n1, s));
      vst1q_f32(out + half + i, vfmaq_f32(vmulq_f32(n1, c), n0, s));
    }
    for (; i < half; ++i) {
      const float n0 = x[i] * inv_rms * weight[i];
      const float n1 = x[half + i] * inv_rms * weight[half + i];
      const float c = cos_row[i];
      const float s = sin_row[i];
      out[i] = n0 * c - n1 * s;
      out[half + i] = n1 * c + n0 * s;
    }
    return;
  }

  float32x4_t sq = vdupq_n_f32(0.0f);
  std::size_t i = 0;
  for (; i + 4 <= half; i += 4) {
    const float32x4_t x0 = vld1q_f32(x + i);
    const float32x4_t x1 = vld1q_f32(x + half + i);
    const float32x4_t c = vld1q_f32(cos_row + i);
    const float32x4_t s = vld1q_f32(sin_row + i);
    const float32x4_t r0 = vfmsq_f32(vmulq_f32(x0, c), x1, s);
    const float32x4_t r1 = vfmaq_f32(vmulq_f32(x1, c), x0, s);
    vst1q_f32(r_buf + i, r0);
    vst1q_f32(r_buf + half + i, r1);
    sq = vfmaq_f32(sq, r0, r0);
    sq = vfmaq_f32(sq, r1, r1);
  }
  float sum_sq = vaddvq_f32(sq);
  for (; i < half; ++i) {
    const float r0 = x[i] * cos_row[i] - x[half + i] * sin_row[i];
    const float r1 = x[half + i] * cos_row[i] + x[i] * sin_row[i];
    r_buf[i] = r0;
    r_buf[half + i] = r1;
    sum_sq += r0 * r0 + r1 * r1;
  }
  const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(head_dim) + eps);
  const float32x4_t vinv = vdupq_n_f32(inv_rms);
  std::size_t d = 0;
  for (; d + 4 <= head_dim; d += 4) {
    vst1q_f32(out + d, vmulq_f32(vmulq_f32(vld1q_f32(r_buf + d), vinv), vld1q_f32(weight + d)));
  }
  for (; d < head_dim; ++d) out[d] = r_buf[d] * inv_rms * weight[d];
}

inline void quantizeHeadI8Arm64(
    const float* src,
    std::size_t n,
    std::int8_t* dst,
    std::uint16_t* scale_out) noexcept {
  float32x4_t vmax = vdupq_n_f32(0.0f);
  std::size_t d = 0;
  for (; d + 4 <= n; d += 4) {
    vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(src + d)));
  }
  float mx = vmaxvq_f32(vmax);
  for (; d < n; ++d) mx = std::max(mx, std::abs(src[d]));

  const float sc_raw = mx > 0.0f ? (mx / 127.0f) : 1.0f;
  const std::uint16_t sc16 = fp32ToFp16Arm64(sc_raw);
  const float sc_q = fp16ToFp32Arm64(sc16);
  const float inv = (mx > 0.0f && sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
  *scale_out = sc16;

  const float32x4_t vinv = vdupq_n_f32(inv);
  const float32x4_t vmin = vdupq_n_f32(-127.0f);
  const float32x4_t vmax_q = vdupq_n_f32(127.0f);
  d = 0;
  for (; d + 16 <= n; d += 16) {
    const int32x4_t i0 = vcvtnq_s32_f32(vmaxq_f32(vmin, vminq_f32(vmax_q, vmulq_f32(vld1q_f32(src + d + 0), vinv))));
    const int32x4_t i1 = vcvtnq_s32_f32(vmaxq_f32(vmin, vminq_f32(vmax_q, vmulq_f32(vld1q_f32(src + d + 4), vinv))));
    const int32x4_t i2 = vcvtnq_s32_f32(vmaxq_f32(vmin, vminq_f32(vmax_q, vmulq_f32(vld1q_f32(src + d + 8), vinv))));
    const int32x4_t i3 = vcvtnq_s32_f32(vmaxq_f32(vmin, vminq_f32(vmax_q, vmulq_f32(vld1q_f32(src + d + 12), vinv))));
    const int16x8_t p01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
    const int16x8_t p23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
    vst1q_s8(dst + d, vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23)));
  }
  for (; d < n; ++d) {
    dst[d] = static_cast<std::int8_t>(std::clamp(std::nearbyint(src[d] * inv), -127.0f, 127.0f));
  }
}

inline int8x16_t quantize16F32ToS8(const float* src, float32x4_t vinv, float32x4_t vmin, float32x4_t vmax_q) noexcept {
  const int32x4_t i0 = vcvtnq_s32_f32(vmaxq_f32(vmin, vminq_f32(vmax_q, vmulq_f32(vld1q_f32(src + 0), vinv))));
  const int32x4_t i1 = vcvtnq_s32_f32(vmaxq_f32(vmin, vminq_f32(vmax_q, vmulq_f32(vld1q_f32(src + 4), vinv))));
  const int32x4_t i2 = vcvtnq_s32_f32(vmaxq_f32(vmin, vminq_f32(vmax_q, vmulq_f32(vld1q_f32(src + 8), vinv))));
  const int32x4_t i3 = vcvtnq_s32_f32(vmaxq_f32(vmin, vminq_f32(vmax_q, vmulq_f32(vld1q_f32(src + 12), vinv))));
  return vcombine_s8(
      vqmovn_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1))),
      vqmovn_s16(vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3))));
}

inline std::int32_t dotS8x16Neon(int8x16_t a, int8x16_t b) noexcept {
  int16x8_t m = vmull_s8(vget_low_s8(a), vget_low_s8(b));
  m = vmlal_s8(m, vget_high_s8(a), vget_high_s8(b));
  return vaddvq_s32(vpaddlq_s16(m));
}

inline int32x4_t dotQ4BlockNeon(const std::uint8_t* qp, const std::int8_t* xe, const std::int8_t* xo) noexcept {
  const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
  int16x8_t m0 = vdupq_n_s16(0);
  int16x8_t m1 = vdupq_n_s16(0);
  const uint8x16_t p0 = vld1q_u8(qp);
  const int8x16_t we0 = vreinterpretq_s8_u8(vandq_u8(p0, mask_lo));
  const int8x16_t wo0 = vreinterpretq_s8_u8(vshrq_n_u8(p0, 4));
  const int8x16_t ve0 = vld1q_s8(xe);
  const int8x16_t vo0 = vld1q_s8(xo);
  m0 = vmlal_s8(m0, vget_low_s8(we0), vget_low_s8(ve0));
  m0 = vmlal_s8(m0, vget_high_s8(we0), vget_high_s8(ve0));
  m1 = vmlal_s8(m1, vget_low_s8(wo0), vget_low_s8(vo0));
  m1 = vmlal_s8(m1, vget_high_s8(wo0), vget_high_s8(vo0));

  const uint8x16_t p1 = vld1q_u8(qp + 16);
  const int8x16_t we1 = vreinterpretq_s8_u8(vandq_u8(p1, mask_lo));
  const int8x16_t wo1 = vreinterpretq_s8_u8(vshrq_n_u8(p1, 4));
  const int8x16_t ve1 = vld1q_s8(xe + 16);
  const int8x16_t vo1 = vld1q_s8(xo + 16);
  m0 = vmlal_s8(m0, vget_low_s8(we1), vget_low_s8(ve1));
  m0 = vmlal_s8(m0, vget_high_s8(we1), vget_high_s8(ve1));
  m1 = vmlal_s8(m1, vget_low_s8(wo1), vget_low_s8(vo1));
  m1 = vmlal_s8(m1, vget_high_s8(wo1), vget_high_s8(vo1));
  return vaddq_s32(vpaddlq_s16(m0), vpaddlq_s16(m1));
}

inline int32x4_t dotQ2BlockNeon(const std::uint8_t* qp, const std::int8_t* xb) noexcept {
  const uint8x16_t mask2 = vdupq_n_u8(0x03);
  const uint8x16_t p = vld1q_u8(qp);
  const int8x16_t w0 = vreinterpretq_s8_u8(vandq_u8(p, mask2));
  const int8x16_t w1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(p, 2), mask2));
  const int8x16_t w2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(p, 4), mask2));
  const int8x16_t w3 = vreinterpretq_s8_u8(vshrq_n_u8(p, 6));
  const int8x16_t x0 = vld1q_s8(xb + 0);
  const int8x16_t x1 = vld1q_s8(xb + 16);
  const int8x16_t x2 = vld1q_s8(xb + 32);
  const int8x16_t x3 = vld1q_s8(xb + 48);
  int16x8_t m0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
  m0 = vmlal_s8(m0, vget_high_s8(w0), vget_high_s8(x0));
  m0 = vmlal_s8(m0, vget_low_s8(w1), vget_low_s8(x1));
  m0 = vmlal_s8(m0, vget_high_s8(w1), vget_high_s8(x1));
  int16x8_t m1 = vmull_s8(vget_low_s8(w2), vget_low_s8(x2));
  m1 = vmlal_s8(m1, vget_high_s8(w2), vget_high_s8(x2));
  m1 = vmlal_s8(m1, vget_low_s8(w3), vget_low_s8(x3));
  m1 = vmlal_s8(m1, vget_high_s8(w3), vget_high_s8(x3));
  return vaddq_s32(vpaddlq_s16(m0), vpaddlq_s16(m1));
}

inline int32x4_t dotQ3BlockNeon(const std::uint8_t* qp, const std::int8_t* xb) noexcept {
  const uint8x16_t mask2 = vdupq_n_u8(0x03);
  const uint8x16_t v4 = vdupq_n_u8(0x04);
  static constexpr std::uint8_t kBitMask[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
  static constexpr std::uint8_t kIdx0[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
  static constexpr std::uint8_t kIdx1[16] = {2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3};
  static constexpr std::uint8_t kIdx2[16] = {4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5};
  static constexpr std::uint8_t kIdx3[16] = {6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7};
  const uint8x16_t bitmask = vld1q_u8(kBitMask);
  const uint8x8_t hi8 = vld1_u8(qp + 16);
  const uint8x16_t hi16 = vcombine_u8(hi8, hi8);
  const uint8x16_t p = vld1q_u8(qp);

  const uint8x16_t h0 = vandq_u8(vtstq_u8(vqtbl1q_u8(hi16, vld1q_u8(kIdx0)), bitmask), v4);
  const uint8x16_t h1 = vandq_u8(vtstq_u8(vqtbl1q_u8(hi16, vld1q_u8(kIdx1)), bitmask), v4);
  const uint8x16_t h2 = vandq_u8(vtstq_u8(vqtbl1q_u8(hi16, vld1q_u8(kIdx2)), bitmask), v4);
  const uint8x16_t h3 = vandq_u8(vtstq_u8(vqtbl1q_u8(hi16, vld1q_u8(kIdx3)), bitmask), v4);

  const int8x16_t w0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(p, mask2), h0));
  const int8x16_t w1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vshrq_n_u8(p, 2), mask2), h1));
  const int8x16_t w2 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vshrq_n_u8(p, 4), mask2), h2));
  const int8x16_t w3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(p, 6), h3));

  const int8x16_t x0 = vld1q_s8(xb + 0);
  const int8x16_t x1 = vld1q_s8(xb + 16);
  const int8x16_t x2 = vld1q_s8(xb + 32);
  const int8x16_t x3 = vld1q_s8(xb + 48);
  int16x8_t m0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
  m0 = vmlal_s8(m0, vget_high_s8(w0), vget_high_s8(x0));
  m0 = vmlal_s8(m0, vget_low_s8(w1), vget_low_s8(x1));
  m0 = vmlal_s8(m0, vget_high_s8(w1), vget_high_s8(x1));
  int16x8_t m1 = vmull_s8(vget_low_s8(w2), vget_low_s8(x2));
  m1 = vmlal_s8(m1, vget_high_s8(w2), vget_high_s8(x2));
  m1 = vmlal_s8(m1, vget_low_s8(w3), vget_low_s8(x3));
  m1 = vmlal_s8(m1, vget_high_s8(w3), vget_high_s8(x3));
  return vaddq_s32(vpaddlq_s16(m0), vpaddlq_s16(m1));
}

template <bool Fp16Scales>
inline float readScaleArm64(const void* scales, std::size_t idx) noexcept {
  if constexpr (Fp16Scales) {
    return fp16ToFp32Arm64(static_cast<const std::uint16_t*>(scales)[idx]);
  } else {
    return static_cast<const float*>(scales)[idx];
  }
}

inline void gqaUpdateGroup128Arm64(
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

  alignas(16) float alphas[8] = {};
  alignas(16) float betas[8] = {};
  {
    const float32x4_t sc0 = vld1q_f32(scores);
    const float32x4_t m_new0 = vmaxq_f32(vm0, sc0);
    const float32x4_t a0 = fastExpArm64(vsubq_f32(vm0, m_new0));
    const float32x4_t b0 = fastExpArm64(vsubq_f32(sc0, m_new0));
    vl0 = vfmaq_f32(b0, vl0, a0);
    vm0 = m_new0;
    vst1q_f32(alphas, a0);
    vst1q_f32(betas, b0);
  }
  if (num_q_in_group > 4) {
    const float32x4_t sc1 = vld1q_f32(scores + 4);
    const float32x4_t m_new1 = vmaxq_f32(vm1, sc1);
    const float32x4_t a1 = fastExpArm64(vsubq_f32(vm1, m_new1));
    const float32x4_t b1 = fastExpArm64(vsubq_f32(sc1, m_new1));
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

inline void gqaScanSegmentF16Arm64(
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
    for (std::size_t d = 0; d < 32; ++d) {
      kf[d] = loadF16x4ToF32(kt + d * 4);
      vf[d] = loadF16x4ToF32(vt + d * 4);
    }
    gqaUpdateGroup128Arm64(q_buf, o_buf, vm0, vm1, vl0, vl1, kf, vf, num_q_in_group, scale);
  }
}

inline void gqaScanSegmentI8Arm64(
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
    const float32x4_t vksc = vdupq_n_f32(fp16ToFp32Arm64(k_scales[t]));
    const float32x4_t vvsc = vdupq_n_f32(fp16ToFp32Arm64(v_scales[t]));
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
    gqaUpdateGroup128Arm64(q_buf, o_buf, vm0, vm1, vl0, vl1, kf, vf, num_q_in_group, scale);
  }
}

}  // namespace

void ropeQkNormTokenArm64(
    const float* qkv,
    const float* cos_row,
    const float* sin_row,
    const float* q_w,
    const float* k_w,
    std::size_t num_q_heads,
    std::size_t num_kv_heads,
    std::size_t head_dim,
    float eps,
    float* q_out,
    float* k_out,
    float* v_out,
    bool qk_norm_before_rope) noexcept {
  const std::size_t q_dim = num_q_heads * head_dim;
  const std::size_t kv_dim = num_kv_heads * head_dim;
  for (std::size_t h = 0; h < num_q_heads; ++h) {
    ropeNormHeadArm64(qkv + h * head_dim, cos_row, sin_row, q_w, head_dim, eps, q_out + h * head_dim, qk_norm_before_rope);
  }
  const float* k_in = qkv + q_dim;
  for (std::size_t h = 0; h < num_kv_heads; ++h) {
    ropeNormHeadArm64(k_in + h * head_dim, cos_row, sin_row, k_w, head_dim, eps, k_out + h * head_dim, qk_norm_before_rope);
  }
  std::memcpy(v_out, qkv + q_dim + kv_dim, kv_dim * sizeof(float));
}

void ropeQkNormWriteKvF16TokenArm64(
    const float* qkv,
    const float* cos_row,
    const float* sin_row,
    const float* q_w,
    const float* k_w,
    std::size_t num_q_heads,
    std::size_t num_kv_heads,
    std::size_t head_dim,
    float eps,
    float* q_out,
    std::uint16_t* k_cache_base,
    std::uint16_t* v_cache_base,
    std::size_t kv_head_stride,
    std::size_t kv_wpos,
    bool qk_norm_before_rope) noexcept {
  const std::size_t q_dim = num_q_heads * head_dim;
  const std::size_t kv_dim = num_kv_heads * head_dim;
  for (std::size_t h = 0; h < num_q_heads; ++h) {
    ropeNormHeadArm64(qkv + h * head_dim, cos_row, sin_row, q_w, head_dim, eps, q_out + h * head_dim, qk_norm_before_rope);
  }
  const float* k_in = qkv + q_dim;
  const float* v_in = qkv + q_dim + kv_dim;
  std::vector<float> k_tmp_vec;
  float k_stack[256];
  float* k_tmp = head_dim <= 256 ? k_stack : (k_tmp_vec.resize(head_dim), k_tmp_vec.data());
  for (std::size_t h = 0; h < num_kv_heads; ++h) {
    ropeNormHeadArm64(k_in + h * head_dim, cos_row, sin_row, k_w, head_dim, eps, k_tmp, qk_norm_before_rope);
    const std::size_t off = (h * kv_head_stride + kv_wpos) * head_dim;
    f32ToF16VecArm64(k_tmp, k_cache_base + off, head_dim);
    f32ToF16VecArm64(v_in + h * head_dim, v_cache_base + off, head_dim);
  }
}

void ropeQkNormWriteKvI8TokenArm64(
    const float* qkv,
    const float* cos_row,
    const float* sin_row,
    const float* q_w,
    const float* k_w,
    std::size_t num_q_heads,
    std::size_t num_kv_heads,
    std::size_t head_dim,
    float eps,
    float* q_out,
    std::int8_t* k_cache_base,
    std::uint16_t* k_scale_base,
    std::int8_t* v_cache_base,
    std::uint16_t* v_scale_base,
    std::size_t kv_head_stride,
    std::size_t kv_wpos,
    bool qk_norm_before_rope) noexcept {
  const std::size_t q_dim = num_q_heads * head_dim;
  const std::size_t kv_dim = num_kv_heads * head_dim;
  for (std::size_t h = 0; h < num_q_heads; ++h) {
    ropeNormHeadArm64(qkv + h * head_dim, cos_row, sin_row, q_w, head_dim, eps, q_out + h * head_dim, qk_norm_before_rope);
  }
  const float* k_in = qkv + q_dim;
  const float* v_in = qkv + q_dim + kv_dim;
  std::vector<float> k_tmp_vec;
  float k_stack[256];
  float* k_tmp = head_dim <= 256 ? k_stack : (k_tmp_vec.resize(head_dim), k_tmp_vec.data());
  for (std::size_t h = 0; h < num_kv_heads; ++h) {
    ropeNormHeadArm64(k_in + h * head_dim, cos_row, sin_row, k_w, head_dim, eps, k_tmp, qk_norm_before_rope);
    const std::size_t sc_off = h * kv_head_stride + kv_wpos;
    const std::size_t off = sc_off * head_dim;
    quantizeHeadI8Arm64(k_tmp, head_dim, k_cache_base + off, k_scale_base + sc_off);
    quantizeHeadI8Arm64(v_in + h * head_dim, head_dim, v_cache_base + off, v_scale_base + sc_off);
  }
}

void swigluRowArm64(
    const float* gate,
    const float* up,
    std::size_t inter,
    float* out) noexcept {
  const float32x4_t one = vdupq_n_f32(1.0f);
  std::size_t i = 0;
  for (; i + 4 <= inter; i += 4) {
    const float32x4_t g = vld1q_f32(gate + i);
    const float32x4_t u = vld1q_f32(up + i);
    const float32x4_t denom = vaddq_f32(one, fastExpArm64(vnegq_f32(g)));
    vst1q_f32(out + i, vmulq_f32(vdivq_f32(g, denom), u));
  }
  for (; i < inter; ++i) {
    const float g = gate[i];
    out[i] = (g / (1.0f + std::exp(-g))) * up[i];
  }
}

void quantizeRowBlock64EvenOddArm64(
    const float* x,
    std::size_t H,
    std::int8_t* x_q_eo,
    float* x_scales,
    std::int32_t* x_sums8) noexcept {
  const std::size_t nb = H / 64;
  const float32x4_t vmin = vdupq_n_f32(-127.0f);
  const float32x4_t vmax_q = vdupq_n_f32(127.0f);
  for (std::size_t b = 0; b < nb; ++b) {
    const float* xb = x + b * 64;
    float32x4_t vmax0 = vdupq_n_f32(0.0f);
    float32x4_t vmax1 = vdupq_n_f32(0.0f);
    for (std::size_t j = 0; j < 64; j += 8) {
      vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(xb + j)));
      vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(xb + j + 4)));
    }
    const float mx = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
    const float scale = mx > 0.0f ? (mx / 127.0f) : 1.0f;
    const float inv_scale = mx > 0.0f ? (127.0f / mx) : 0.0f;
    x_scales[b] = scale;

    const float32x4_t vinv = vdupq_n_f32(inv_scale);
    const int8x16_t q0 = quantize16F32ToS8(xb + 0, vinv, vmin, vmax_q);
    const int8x16_t q1 = quantize16F32ToS8(xb + 16, vinv, vmin, vmax_q);
    const int8x16_t q2 = quantize16F32ToS8(xb + 32, vinv, vmin, vmax_q);
    const int8x16_t q3 = quantize16F32ToS8(xb + 48, vinv, vmin, vmax_q);

    int16x8_t s16 = vpaddlq_s8(q0);
    s16 = vpadalq_s8(s16, q1);
    s16 = vpadalq_s8(s16, q2);
    s16 = vpadalq_s8(s16, q3);
    x_sums8[b] = 8 * vaddvq_s32(vpaddlq_s16(s16));

    vst1q_s8(x_q_eo + b * 64 + 0, vuzp1q_s8(q0, q1));
    vst1q_s8(x_q_eo + b * 64 + 16, vuzp1q_s8(q2, q3));
    vst1q_s8(x_q_eo + b * 64 + 32, vuzp2q_s8(q0, q1));
    vst1q_s8(x_q_eo + b * 64 + 48, vuzp2q_s8(q2, q3));
  }
}

void quantizeRowBlock64Mod4Arm64(
    const float* x,
    std::size_t H,
    std::int8_t* x_q_m4,
    float* x_scales,
    std::int32_t* x_sums2) noexcept {
  const std::size_t nb = H / 64;
  const float32x4_t vmin = vdupq_n_f32(-127.0f);
  const float32x4_t vmax_q = vdupq_n_f32(127.0f);
  for (std::size_t b = 0; b < nb; ++b) {
    const float* xb = x + b * 64;
    float32x4_t vmax0 = vdupq_n_f32(0.0f);
    float32x4_t vmax1 = vdupq_n_f32(0.0f);
    for (std::size_t j = 0; j < 64; j += 8) {
      vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(xb + j)));
      vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(xb + j + 4)));
    }
    const float mx = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
    const float scale = mx > 0.0f ? (mx / 127.0f) : 1.0f;
    const float inv_scale = mx > 0.0f ? (127.0f / mx) : 0.0f;
    x_scales[b] = scale;

    const float32x4_t vinv = vdupq_n_f32(inv_scale);
    const int8x16_t q0 = quantize16F32ToS8(xb + 0, vinv, vmin, vmax_q);
    const int8x16_t q1 = quantize16F32ToS8(xb + 16, vinv, vmin, vmax_q);
    const int8x16_t q2 = quantize16F32ToS8(xb + 32, vinv, vmin, vmax_q);
    const int8x16_t q3 = quantize16F32ToS8(xb + 48, vinv, vmin, vmax_q);

    int16x8_t s16 = vpaddlq_s8(q0);
    s16 = vpadalq_s8(s16, q1);
    s16 = vpadalq_s8(s16, q2);
    s16 = vpadalq_s8(s16, q3);
    x_sums2[b] = 2 * vaddvq_s32(vpaddlq_s16(s16));

    const int8x16_t e01 = vuzp1q_s8(q0, q1);
    const int8x16_t o01 = vuzp2q_s8(q0, q1);
    const int8x16_t e23 = vuzp1q_s8(q2, q3);
    const int8x16_t o23 = vuzp2q_s8(q2, q3);
    vst1q_s8(x_q_m4 + b * 64 + 0, vuzp1q_s8(e01, e23));
    vst1q_s8(x_q_m4 + b * 64 + 16, vuzp1q_s8(o01, o23));
    vst1q_s8(x_q_m4 + b * 64 + 32, vuzp2q_s8(e01, e23));
    vst1q_s8(x_q_m4 + b * 64 + 48, vuzp2q_s8(o01, o23));
  }
}

void swigluQuantizeBlock64EvenOddArm64(
    const float* gate,
    const float* up,
    std::size_t inter,
    std::int8_t* x_q_eo,
    float* x_scales,
    std::int32_t* x_sums8) noexcept {
  const std::size_t nb = inter / 64;
  const float32x4_t one = vdupq_n_f32(1.0f);
  alignas(16) float tmp[64];
  for (std::size_t b = 0; b < nb; ++b) {
    const float* gb = gate + b * 64;
    const float* ub = up + b * 64;
    for (std::size_t j = 0; j < 64; j += 4) {
      const float32x4_t g = vld1q_f32(gb + j);
      const float32x4_t u = vld1q_f32(ub + j);
      const float32x4_t denom = vaddq_f32(one, fastExpArm64(vnegq_f32(g)));
      vst1q_f32(tmp + j, vmulq_f32(vdivq_f32(g, denom), u));
    }
    quantizeRowBlock64EvenOddArm64(tmp, 64, x_q_eo + b * 64, x_scales + b, x_sums8 + b);
  }
}

void swigluQuantizeBlock64Mod4Arm64(
    const float* gate,
    const float* up,
    std::size_t inter,
    std::int8_t* x_q_m4,
    float* x_scales,
    std::int32_t* x_sums2) noexcept {
  const std::size_t nb = inter / 64;
  const float32x4_t one = vdupq_n_f32(1.0f);
  alignas(16) float tmp[64];
  for (std::size_t b = 0; b < nb; ++b) {
    const float* gb = gate + b * 64;
    const float* ub = up + b * 64;
    for (std::size_t j = 0; j < 64; j += 4) {
      const float32x4_t g = vld1q_f32(gb + j);
      const float32x4_t u = vld1q_f32(ub + j);
      const float32x4_t denom = vaddq_f32(one, fastExpArm64(vnegq_f32(g)));
      vst1q_f32(tmp + j, vmulq_f32(vdivq_f32(g, denom), u));
    }
    quantizeRowBlock64Mod4Arm64(tmp, 64, x_q_m4 + b * 64, x_scales + b, x_sums2 + b);
  }
}

void rmsNormRowArm64(
    const float* x,
    const float* w,
    std::size_t H,
    float eps,
    float* out) noexcept {
  float32x4_t v0 = vdupq_n_f32(0.0f);
  float32x4_t v1 = vdupq_n_f32(0.0f);
  std::size_t i = 0;
  for (; i + 8 <= H; i += 8) {
    const float32x4_t a = vld1q_f32(x + i);
    const float32x4_t b = vld1q_f32(x + i + 4);
    v0 = vfmaq_f32(v0, a, a);
    v1 = vfmaq_f32(v1, b, b);
  }
  float sum_sq = vaddvq_f32(vaddq_f32(v0, v1));
  for (; i < H; ++i) sum_sq += x[i] * x[i];
  const float inv = 1.0f / std::sqrt(sum_sq / static_cast<float>(H) + eps);
  const float32x4_t vinv = vdupq_n_f32(inv);
  for (i = 0; i + 4 <= H; i += 4) {
    vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i)));
  }
  for (; i < H; ++i) out[i] = x[i] * inv * w[i];
}

void skipRmsNormRowArm64(
    float* residual,
    const float* branch_out,
    const float* w,
    std::size_t H,
    float eps,
    float* normed_out) noexcept {
  float32x4_t v0 = vdupq_n_f32(0.0f);
  float32x4_t v1 = vdupq_n_f32(0.0f);
  std::size_t i = 0;
  for (; i + 8 <= H; i += 8) {
    const float32x4_t s0 = vaddq_f32(vld1q_f32(residual + i), vld1q_f32(branch_out + i));
    const float32x4_t s1 = vaddq_f32(vld1q_f32(residual + i + 4), vld1q_f32(branch_out + i + 4));
    vst1q_f32(residual + i, s0);
    vst1q_f32(residual + i + 4, s1);
    v0 = vfmaq_f32(v0, s0, s0);
    v1 = vfmaq_f32(v1, s1, s1);
  }
  float sum_sq = vaddvq_f32(vaddq_f32(v0, v1));
  for (; i < H; ++i) {
    const float s = residual[i] + branch_out[i];
    residual[i] = s;
    sum_sq += s * s;
  }
  const float inv = 1.0f / std::sqrt(sum_sq / static_cast<float>(H) + eps);
  const float32x4_t vinv = vdupq_n_f32(inv);
  for (i = 0; i + 4 <= H; i += 4) {
    vst1q_f32(normed_out + i, vmulq_f32(vmulq_f32(vld1q_f32(residual + i), vinv), vld1q_f32(w + i)));
  }
  for (; i < H; ++i) normed_out[i] = residual[i] * inv * w[i];
}

void skipRmsNormQuantizeBlock64EvenOddArm64(
    float* residual,
    const float* branch_out,
    const float* w,
    std::size_t H,
    float eps,
    float* normed_out,
    std::int8_t* x_q_eo,
    float* x_scales,
    std::int32_t* x_sums8) noexcept {
  float32x4_t v0 = vdupq_n_f32(0.0f);
  float32x4_t v1 = vdupq_n_f32(0.0f);
  std::size_t i = 0;
  for (; i + 8 <= H; i += 8) {
    const float32x4_t s0 = vaddq_f32(vld1q_f32(residual + i), vld1q_f32(branch_out + i));
    const float32x4_t s1 = vaddq_f32(vld1q_f32(residual + i + 4), vld1q_f32(branch_out + i + 4));
    vst1q_f32(residual + i, s0);
    vst1q_f32(residual + i + 4, s1);
    v0 = vfmaq_f32(v0, s0, s0);
    v1 = vfmaq_f32(v1, s1, s1);
  }
  float sum_sq = vaddvq_f32(vaddq_f32(v0, v1));
  for (; i < H; ++i) {
    const float s = residual[i] + branch_out[i];
    residual[i] = s;
    sum_sq += s * s;
  }
  const float inv = 1.0f / std::sqrt(sum_sq / static_cast<float>(H) + eps);
  const float32x4_t vinv = vdupq_n_f32(inv);
  const std::size_t nb = H / 64;
  for (std::size_t b = 0; b < nb; ++b) {
    alignas(16) float blk[64];
    const std::size_t off = b * 64;
    for (std::size_t j = 0; j < 64; j += 4) {
      const float32x4_t nv = vmulq_f32(vmulq_f32(vld1q_f32(residual + off + j), vinv), vld1q_f32(w + off + j));
      vst1q_f32(blk + j, nv);
      vst1q_f32(normed_out + off + j, nv);
    }
    quantizeRowBlock64EvenOddArm64(blk, 64, x_q_eo + off, x_scales + b, x_sums8 + b);
  }
}

void f32ToF16VecArm64(const float* src, std::uint16_t* dst, std::size_t n) noexcept {
  std::size_t i = 0;
#if !(defined(_MSC_VER) && !defined(__clang__))
  for (; i + 4 <= n; i += 4) {
    vst1_u16(dst + i, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(src + i))));
  }
#endif
  for (; i < n; ++i) dst[i] = fp32ToFp16Arm64(src[i]);
}

float dotF32Arm64(const float* a, const float* b, std::size_t n) noexcept {
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  std::size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
  }
  float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
  for (; i < n; ++i) sum += a[i] * b[i];
  return sum;
}

void vecAccumScaledArm64(float* dst, const float* src, float w, std::size_t n) noexcept {
  const float32x4_t vw = vdupq_n_f32(w);
  std::size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vw, vld1q_f32(src + i)));
    vst1q_f32(dst + i + 4, vfmaq_f32(vld1q_f32(dst + i + 4), vw, vld1q_f32(src + i + 4)));
  }
  for (; i + 4 <= n; i += 4) {
    vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vw, vld1q_f32(src + i)));
  }
  for (; i < n; ++i) dst[i] += w * src[i];
}

inline float blockQ4DotF32Arm64(const std::uint8_t* qp, const float* x) noexcept {
  const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
  const int16x8_t v8 = vdupq_n_s16(8);
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  for (std::size_t half = 0; half < 2; ++half) {
    const uint8x16_t p = vld1q_u8(qp + half * 16);
    const uint8x16_t e = vandq_u8(p, mask_lo);
    const uint8x16_t o = vshrq_n_u8(p, 4);
    // Interleave even/odd pairs [e0,o0,e1,o1,...] to match x[0..31]
    const uint8x16x2_t eo = vzipq_u8(e, o);
    for (int part = 0; part < 2; ++part) {
      const uint8x16_t u = eo.val[part];
      const int16x8_t s_lo = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(u))), v8);
      const int16x8_t s_hi = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(u))), v8);
      const float* xp = x + half * 32 + part * 16;
      acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s_lo))), vld1q_f32(xp + 0));
      acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s_lo))), vld1q_f32(xp + 4));
      acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s_hi))), vld1q_f32(xp + 8));
      acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s_hi))), vld1q_f32(xp + 12));
    }
  }
  return vaddvq_f32(vaddq_f32(acc0, acc1));
}

inline float blockQ2DotF32Arm64(const std::uint8_t* qp, const float* x) noexcept {
  const uint8x16_t mask2 = vdupq_n_u8(0x03);
  const int16x8_t v2 = vdupq_n_s16(2);
  const uint8x16_t p = vld1q_u8(qp);
  const uint8x16_t b0 = vandq_u8(p, mask2);
  const uint8x16_t b1 = vandq_u8(vshrq_n_u8(p, 2), mask2);
  const uint8x16_t b2 = vandq_u8(vshrq_n_u8(p, 4), mask2);
  const uint8x16_t b3 = vshrq_n_u8(p, 6);
  const uint8x16x2_t z01 = vzipq_u8(b0, b1);
  const uint8x16x2_t z23 = vzipq_u8(b2, b3);
  const uint16x8x2_t q01 = vzipq_u16(vreinterpretq_u16_u8(z01.val[0]), vreinterpretq_u16_u8(z23.val[0]));
  const uint16x8x2_t q23 = vzipq_u16(vreinterpretq_u16_u8(z01.val[1]), vreinterpretq_u16_u8(z23.val[1]));
  const uint8x16_t chunks[4] = {
      vreinterpretq_u8_u16(q01.val[0]), vreinterpretq_u8_u16(q01.val[1]),
      vreinterpretq_u8_u16(q23.val[0]), vreinterpretq_u8_u16(q23.val[1])};
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  for (int c = 0; c < 4; ++c) {
    const int16x8_t s_lo = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(chunks[c]))), v2);
    const int16x8_t s_hi = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(chunks[c]))), v2);
    const float* xp = x + c * 16;
    acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s_lo))), vld1q_f32(xp + 0));
    acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s_lo))), vld1q_f32(xp + 4));
    acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s_hi))), vld1q_f32(xp + 8));
    acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s_hi))), vld1q_f32(xp + 12));
  }
  return vaddvq_f32(vaddq_f32(acc0, acc1));
}

inline float blockQ3DotF32Arm64(const std::uint8_t* qp, const float* x) noexcept {
  const uint8x16_t mask2 = vdupq_n_u8(0x03);
  const uint8x16_t v4 = vdupq_n_u8(0x04);
  const int16x8_t v4_16 = vdupq_n_s16(4);
  static constexpr std::uint8_t kBitMask[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
  static constexpr std::uint8_t kIdx0[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
  static constexpr std::uint8_t kIdx1[16] = {2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3};
  static constexpr std::uint8_t kIdx2[16] = {4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5};
  static constexpr std::uint8_t kIdx3[16] = {6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7};
  const uint8x16_t bitmask = vld1q_u8(kBitMask);
  const uint8x8_t hi8 = vld1_u8(qp + 16);
  const uint8x16_t hi16 = vcombine_u8(hi8, hi8);
  const uint8x16_t p = vld1q_u8(qp);
  const uint8x16_t b0 = vorrq_u8(vandq_u8(p, mask2), vandq_u8(vtstq_u8(vqtbl1q_u8(hi16, vld1q_u8(kIdx0)), bitmask), v4));
  const uint8x16_t b1 = vorrq_u8(vandq_u8(vshrq_n_u8(p, 2), mask2), vandq_u8(vtstq_u8(vqtbl1q_u8(hi16, vld1q_u8(kIdx1)), bitmask), v4));
  const uint8x16_t b2 = vorrq_u8(vandq_u8(vshrq_n_u8(p, 4), mask2), vandq_u8(vtstq_u8(vqtbl1q_u8(hi16, vld1q_u8(kIdx2)), bitmask), v4));
  const uint8x16_t b3 = vorrq_u8(vshrq_n_u8(p, 6), vandq_u8(vtstq_u8(vqtbl1q_u8(hi16, vld1q_u8(kIdx3)), bitmask), v4));
  const uint8x16x2_t z01 = vzipq_u8(b0, b1);
  const uint8x16x2_t z23 = vzipq_u8(b2, b3);
  const uint16x8x2_t q01 = vzipq_u16(vreinterpretq_u16_u8(z01.val[0]), vreinterpretq_u16_u8(z23.val[0]));
  const uint16x8x2_t q23 = vzipq_u16(vreinterpretq_u16_u8(z01.val[1]), vreinterpretq_u16_u8(z23.val[1]));
  const uint8x16_t chunks[4] = {
      vreinterpretq_u8_u16(q01.val[0]), vreinterpretq_u8_u16(q01.val[1]),
      vreinterpretq_u8_u16(q23.val[0]), vreinterpretq_u8_u16(q23.val[1])};
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  for (int c = 0; c < 4; ++c) {
    const int16x8_t s_lo = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(chunks[c]))), v4_16);
    const int16x8_t s_hi = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(chunks[c]))), v4_16);
    const float* xp = x + c * 16;
    acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s_lo))), vld1q_f32(xp + 0));
    acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s_lo))), vld1q_f32(xp + 4));
    acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s_hi))), vld1q_f32(xp + 8));
    acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s_hi))), vld1q_f32(xp + 12));
  }
  return vaddvq_f32(vaddq_f32(acc0, acc1));
}

inline float blockQ2G16DotF32Arm64(const std::uint8_t* qp, const float* x) noexcept {
  const uint8x16_t mask2 = vdupq_n_u8(0x03);
  const int16x8_t v2 = vdupq_n_s16(2);
  const uint8x16_t p = vld1q_u8(qp);
  const std::int8_t* sub = reinterpret_cast<const std::int8_t*>(qp + 16);
  const uint8x16_t b0 = vandq_u8(p, mask2);
  const uint8x16_t b1 = vandq_u8(vshrq_n_u8(p, 2), mask2);
  const uint8x16_t b2 = vandq_u8(vshrq_n_u8(p, 4), mask2);
  const uint8x16_t b3 = vshrq_n_u8(p, 6);
  const uint8x16x2_t z01 = vzipq_u8(b0, b1);
  const uint8x16x2_t z23 = vzipq_u8(b2, b3);
  const uint16x8x2_t q01 = vzipq_u16(vreinterpretq_u16_u8(z01.val[0]), vreinterpretq_u16_u8(z23.val[0]));
  const uint16x8x2_t q23 = vzipq_u16(vreinterpretq_u16_u8(z01.val[1]), vreinterpretq_u16_u8(z23.val[1]));
  const uint8x16_t chunks[4] = {
      vreinterpretq_u8_u16(q01.val[0]), vreinterpretq_u8_u16(q01.val[1]),
      vreinterpretq_u8_u16(q23.val[0]), vreinterpretq_u8_u16(q23.val[1])};
  float sum = 0.0f;
  for (int c = 0; c < 4; ++c) {
    const int16x8_t s_lo = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(chunks[c]))), v2);
    const int16x8_t s_hi = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(chunks[c]))), v2);
    const float* xp = x + c * 16;
    float32x4_t acc0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s_lo))), vld1q_f32(xp + 0));
    float32x4_t acc1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s_lo))), vld1q_f32(xp + 4));
    acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s_hi))), vld1q_f32(xp + 8));
    acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s_hi))), vld1q_f32(xp + 12));
    sum += vaddvq_f32(vaddq_f32(acc0, acc1)) * static_cast<float>(sub[c]);
  }
  return sum;
}

inline const std::int32_t* ensureXSums16Arm64(
    const std::int8_t* x_q_m4,
    const std::int32_t* x_sums16,
    std::size_t M,
    std::size_t K,
    std::int32_t* stack_buf,
    std::size_t stack_cap) noexcept {
  if (x_sums16) return x_sums16;
  thread_local std::vector<std::int32_t> heap_buf;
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

void computeRowSums16Mod4Arm64(
    const std::int8_t* x_q_m4,
    std::size_t M,
    std::size_t K,
    std::int32_t* out_sums16) noexcept {
  const std::size_t nb = K / 64;
  for (std::size_t m = 0; m < M; ++m) {
    const std::int8_t* xm = x_q_m4 + m * K;
    std::int32_t* dm = out_sums16 + m * nb * 4;
    for (std::size_t b = 0; b < nb; ++b) {
      const std::int8_t* xb = xm + b * 64;
      const int16x8_t s01 = vaddq_s16(vpaddlq_s8(vld1q_s8(xb + 0)), vpaddlq_s8(vld1q_s8(xb + 16)));
      const int16x8_t s23 = vaddq_s16(vpaddlq_s8(vld1q_s8(xb + 32)), vpaddlq_s8(vld1q_s8(xb + 48)));
      const int32x4_t sums4 = vshlq_n_s32(vpaddlq_s16(vaddq_s16(s01, s23)), 1);
      vst1q_s32(dm + b * 4, sums4);
    }
  }
}

void moeExpertMatvecQ2G16Arm64(
    const float* x,
    const std::uint8_t* qdata,
    const void* scales,
    bool fp16_scales,
    std::size_t rows,
    std::size_t cols,
    float* out) noexcept {
  const std::size_t nb = cols / 64;
  for (std::size_t r = 0; r < rows; ++r) {
    const std::uint8_t* rq = qdata + r * nb * 20;
    const std::size_t sb = r * nb;
    float sum = 0.0f;
    for (std::size_t b = 0; b < nb; ++b) {
      const float sc = fp16_scales ? readScaleArm64<true>(scales, sb + b) : readScaleArm64<false>(scales, sb + b);
      sum += blockQ2G16DotF32Arm64(rq + b * 20, x + b * 64) * sc;
    }
    out[r] = sum;
  }
}

void moeExpertMatvecQ4Arm64(
    const float* x,
    const std::uint8_t* qdata,
    const void* scales,
    bool fp16_scales,
    std::size_t rows,
    std::size_t cols,
    float* out) noexcept {
  const std::size_t nb = cols / 64;
  for (std::size_t r = 0; r < rows; ++r) {
    const std::uint8_t* rq = qdata + r * nb * 32;
    const std::size_t sb = r * nb;
    float sum = 0.0f;
    for (std::size_t b = 0; b < nb; ++b) {
      const float sc = fp16_scales ? readScaleArm64<true>(scales, sb + b) : readScaleArm64<false>(scales, sb + b);
      sum += blockQ4DotF32Arm64(rq + b * 32, x + b * 64) * sc;
    }
    out[r] = sum;
  }
}

void moeExpertMatvecQ3Arm64(
    const float* x,
    const std::uint8_t* qdata,
    const void* scales,
    bool fp16_scales,
    std::size_t rows,
    std::size_t cols,
    float* out) noexcept {
  const std::size_t nb = cols / 64;
  for (std::size_t r = 0; r < rows; ++r) {
    const std::uint8_t* rq = qdata + r * nb * 24;
    const std::size_t sb = r * nb;
    float sum = 0.0f;
    for (std::size_t b = 0; b < nb; ++b) {
      const float sc = fp16_scales ? readScaleArm64<true>(scales, sb + b) : readScaleArm64<false>(scales, sb + b);
      sum += blockQ3DotF32Arm64(rq + b * 24, x + b * 64) * sc;
    }
    out[r] = sum;
  }
}

void moeExpertMatvecQ2Arm64(
    const float* x,
    const std::uint8_t* qdata,
    const void* scales,
    bool fp16_scales,
    std::size_t rows,
    std::size_t cols,
    float* out) noexcept {
  const std::size_t nb = cols / 64;
  for (std::size_t r = 0; r < rows; ++r) {
    const std::uint8_t* rq = qdata + r * nb * 16;
    const std::size_t sb = r * nb;
    float sum = 0.0f;
    for (std::size_t b = 0; b < nb; ++b) {
      const float sc = fp16_scales ? readScaleArm64<true>(scales, sb + b) : readScaleArm64<false>(scales, sb + b);
      sum += blockQ2DotF32Arm64(rq + b * 16, x + b * 64) * sc;
    }
    out[r] = sum;
  }
}

void lmHeadQ4ScoreTileArm64(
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
        const std::int32_t dot = vaddvq_s32(dotQ4BlockNeon(wq + b * 32, xq + b * 64, xq + b * 64 + 32)) - xsum[b];
        acc += static_cast<float>(dot) * (xs[b] * ws[b]);
      }
      out_logits[k * out_stride + (idx - begin)] = acc;
    }
  }
}

void lmHeadN8K8ScoreTileArm64(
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
  for (std::size_t r = begin; r < end; r += 8) {
    const std::size_t rn = r / 8;
    const std::size_t r_lim = std::min<std::size_t>(8, end - r);
    const std::uint8_t* wp_base = w_n8k8 + rn * nb * 256;
    const std::uint16_t* ws_base = w_scales_t + rn * nb * 8;
    for (std::size_t k = 0; k < K_tile; ++k) {
      const std::int8_t* xq = x_q_eo[k];
      const float* xs = x_scales[k];
      const std::int32_t* xsum = x_sums8[k];
      float32x4_t af0 = vdupq_n_f32(0.0f);
      float32x4_t af1 = vdupq_n_f32(0.0f);
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = wp_base + b * 256;
        const std::int8_t* xe = xq + b * 64;
        const std::int8_t* xo = xe + 32;
        int32x4_t ai0 = vdupq_n_s32(0);
        int32x4_t ai1 = vdupq_n_s32(0);
        for (std::size_t g = 0; g < 8; ++g) {
          const uint8x16_t q_lo = vld1q_u8(blk + g * 32 + 0);
          const uint8x16_t q_hi = vld1q_u8(blk + g * 32 + 16);
          std::int32_t ve, vo;
          std::memcpy(&ve, xe + g * 4, 4);
          std::memcpy(&vo, xo + g * 4, 4);
          const int8x16_t xe_rep = vreinterpretq_s8_s32(vdupq_n_s32(ve));
          const int8x16_t xo_rep = vreinterpretq_s8_s32(vdupq_n_s32(vo));

          const int8x16_t we0 = vreinterpretq_s8_u8(vandq_u8(q_lo, mask_lo));
          const int8x16_t wo0 = vreinterpretq_s8_u8(vshrq_n_u8(q_lo, 4));
          int16x8_t m0 = vaddq_s16(
              vmull_s8(vget_low_s8(we0), vget_low_s8(xe_rep)),
              vmull_s8(vget_low_s8(wo0), vget_low_s8(xo_rep)));
          int16x8_t m1 = vaddq_s16(
              vmull_s8(vget_high_s8(we0), vget_high_s8(xe_rep)),
              vmull_s8(vget_high_s8(wo0), vget_high_s8(xo_rep)));
          ai0 = vaddq_s32(ai0, vpaddq_s32(vpaddlq_s16(m0), vpaddlq_s16(m1)));

          const int8x16_t we1 = vreinterpretq_s8_u8(vandq_u8(q_hi, mask_lo));
          const int8x16_t wo1 = vreinterpretq_s8_u8(vshrq_n_u8(q_hi, 4));
          int16x8_t m2 = vaddq_s16(
              vmull_s8(vget_low_s8(we1), vget_low_s8(xe_rep)),
              vmull_s8(vget_low_s8(wo1), vget_low_s8(xo_rep)));
          int16x8_t m3 = vaddq_s16(
              vmull_s8(vget_high_s8(we1), vget_high_s8(xe_rep)),
              vmull_s8(vget_high_s8(wo1), vget_high_s8(xo_rep)));
          ai1 = vaddq_s32(ai1, vpaddq_s32(vpaddlq_s16(m2), vpaddlq_s16(m3)));
        }
        const int32x4_t vxsum = vdupq_n_s32(xsum[b]);
        const float32x4_t vxs = vdupq_n_f32(xs[b]);
        const float32x4_t ws0 = loadF16x4ToF32(ws_base + b * 8 + 0);
        const float32x4_t ws1 = loadF16x4ToF32(ws_base + b * 8 + 4);
        af0 = vfmaq_f32(af0, vcvtq_f32_s32(vsubq_s32(ai0, vxsum)), vmulq_f32(ws0, vxs));
        af1 = vfmaq_f32(af1, vcvtq_f32_s32(vsubq_s32(ai1, vxsum)), vmulq_f32(ws1, vxs));
      }
      alignas(16) float tmp[8];
      vst1q_f32(tmp + 0, af0);
      vst1q_f32(tmp + 4, af1);
      for (std::size_t i = 0; i < r_lim; ++i) {
        out_logits[k * out_stride + (r + i - begin)] = tmp[i];
      }
    }
  }
}

void matmulQ4Block64RangeArm64(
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
        const std::int32_t dot = vaddvq_s32(dotQ4BlockNeon(wq + b * 32, xq + b * 64, xq + b * 64 + 32)) - xsum[b];
        const float ws = fp16_scales ? readScaleArm64<true>(w_scales, sb + b) : readScaleArm64<false>(w_scales, sb + b);
        acc += static_cast<float>(dot) * (xs[b] * ws);
      }
      const float val = acc + bval;
      float& dst = out[m * out_stride + r];
      if (accum) dst += accum_weight * val;
      else dst = val;
    }
  }
}

void matmulQ3Block64RangeArm64(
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
  for (std::size_t r = row_begin; r < row_end; ++r) {
    const std::uint8_t* wq = w_q3 + r * row_qbytes;
    const std::size_t sb = r * nb;
    const float bval = bias ? bias[r] : 0.0f;
    for (std::size_t m = 0; m < M; ++m) {
      const std::int8_t* xq = x_q_m4 + m * K;
      const float* xs = x_scales + m * nb;
      const std::int32_t* xsum = x_sums2 + m * nb;
      float acc = 0.0f;
      for (std::size_t b = 0; b < nb; ++b) {
        const std::int32_t dot = vaddvq_s32(dotQ3BlockNeon(wq + b * 24, xq + b * 64)) - 2 * xsum[b];
        const float ws = fp16_scales ? readScaleArm64<true>(w_scales, sb + b) : readScaleArm64<false>(w_scales, sb + b);
        acc += static_cast<float>(dot) * (xs[b] * ws);
      }
      const float val = acc + bval;
      float& dst = out[m * out_stride + r];
      if (accum) dst += accum_weight * val;
      else dst = val;
    }
  }
}

void matmulQ2Block64RangeArm64(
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
        const std::int32_t dot = vaddvq_s32(dotQ2BlockNeon(wq + b * 16, xq + b * 64)) - xsum[b];
        const float ws = fp16_scales ? readScaleArm64<true>(w_scales, sb + b) : readScaleArm64<false>(w_scales, sb + b);
        acc += static_cast<float>(dot) * (xs[b] * ws);
      }
      const float val = acc + bval;
      float& dst = out[m * out_stride + r];
      if (accum) dst += accum_weight * val;
      else dst = val;
    }
  }
}

void matmulQ4N8K8RangeArm64(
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
  for (std::size_t r = row_begin; r < row_end; r += 8) {
    const std::size_t rn = r / 8;
    const std::size_t r_lim = std::min<std::size_t>(8, row_end - r);
    const std::uint8_t* wp_base = w_n8k8 + rn * nb * 256;
    const std::uint16_t* ws_base = w_scales_t + rn * nb * 8;
    for (std::size_t m = 0; m < M; ++m) {
      const std::int8_t* xq = x_q_eo + m * K;
      const float* xs = x_scales + m * nb;
      const std::int32_t* xsum = x_sums8 + m * nb;
      float32x4_t af0 = vdupq_n_f32(0.0f);
      float32x4_t af1 = vdupq_n_f32(0.0f);
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = wp_base + b * 256;
        const std::int8_t* xe = xq + b * 64;
        const std::int8_t* xo = xe + 32;
        int32x4_t ai0 = vdupq_n_s32(0);
        int32x4_t ai1 = vdupq_n_s32(0);
        for (std::size_t g = 0; g < 8; ++g) {
          const uint8x16_t q_lo = vld1q_u8(blk + g * 32 + 0);
          const uint8x16_t q_hi = vld1q_u8(blk + g * 32 + 16);
          std::int32_t ve = 0, vo = 0;
          std::memcpy(&ve, xe + g * 4, 4);
          std::memcpy(&vo, xo + g * 4, 4);
          const int8x16_t xe_rep = vreinterpretq_s8_s32(vdupq_n_s32(ve));
          const int8x16_t xo_rep = vreinterpretq_s8_s32(vdupq_n_s32(vo));

          const int8x16_t we0 = vreinterpretq_s8_u8(vandq_u8(q_lo, mask_lo));
          const int8x16_t wo0 = vreinterpretq_s8_u8(vshrq_n_u8(q_lo, 4));
          int16x8_t m0 = vaddq_s16(
              vmull_s8(vget_low_s8(we0), vget_low_s8(xe_rep)),
              vmull_s8(vget_low_s8(wo0), vget_low_s8(xo_rep)));
          int16x8_t m1 = vaddq_s16(
              vmull_s8(vget_high_s8(we0), vget_high_s8(xe_rep)),
              vmull_s8(vget_high_s8(wo0), vget_high_s8(xo_rep)));
          ai0 = vaddq_s32(ai0, vpaddq_s32(vpaddlq_s16(m0), vpaddlq_s16(m1)));

          const int8x16_t we1 = vreinterpretq_s8_u8(vandq_u8(q_hi, mask_lo));
          const int8x16_t wo1 = vreinterpretq_s8_u8(vshrq_n_u8(q_hi, 4));
          int16x8_t m2 = vaddq_s16(
              vmull_s8(vget_low_s8(we1), vget_low_s8(xe_rep)),
              vmull_s8(vget_low_s8(wo1), vget_low_s8(xo_rep)));
          int16x8_t m3 = vaddq_s16(
              vmull_s8(vget_high_s8(we1), vget_high_s8(xe_rep)),
              vmull_s8(vget_high_s8(wo1), vget_high_s8(xo_rep)));
          ai1 = vaddq_s32(ai1, vpaddq_s32(vpaddlq_s16(m2), vpaddlq_s16(m3)));
        }
        const int32x4_t vxsum = vdupq_n_s32(xsum[b]);
        const float32x4_t vxs = vdupq_n_f32(xs[b]);
        const float32x4_t ws0 = loadF16x4ToF32(ws_base + b * 8 + 0);
        const float32x4_t ws1 = loadF16x4ToF32(ws_base + b * 8 + 4);
        af0 = vfmaq_f32(af0, vcvtq_f32_s32(vsubq_s32(ai0, vxsum)), vmulq_f32(ws0, vxs));
        af1 = vfmaq_f32(af1, vcvtq_f32_s32(vsubq_s32(ai1, vxsum)), vmulq_f32(ws1, vxs));
      }
      alignas(16) float tmp[8];
      vst1q_f32(tmp + 0, af0);
      vst1q_f32(tmp + 4, af1);
      for (std::size_t i = 0; i < r_lim; ++i) {
        const float val = tmp[i] + (bias ? bias[r + i] : 0.0f);
        float& dst = out[m * out_stride + r + i];
        if (accum) dst += accum_weight * val;
        else dst = val;
      }
    }
  }
}

void matmulQ3N8K16RangeArm64(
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

  for (std::size_t r = row_begin; r < row_end; r += 8) {
    const std::size_t rn = r / 8;
    const std::size_t r_lim = std::min<std::size_t>(8, row_end - r);
    const std::uint8_t* wp_base = w_n8k16 + rn * nb * 192;
    const std::uint16_t* ws_base = w_scales_t + rn * nb * 8;
    for (std::size_t m = 0; m < M; ++m) {
      const std::int8_t* xq = x_q_m4 + m * K;
      const float* xs = x_scales + m * nb;
      const std::int32_t* xsum = x_sums2 + m * nb;
      float32x4_t af0 = vdupq_n_f32(0.0f);
      float32x4_t af1 = vdupq_n_f32(0.0f);
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = wp_base + b * 192;
        const std::uint8_t* hi_blk = blk + 128;
        const std::int8_t* xb = xq + b * 64;
        int32x4_t ai0 = vdupq_n_s32(0);
        int32x4_t ai1 = vdupq_n_s32(0);
        for (std::size_t g = 0; g < 4; ++g) {
          const uint8x16_t q_lo = vld1q_u8(blk + g * 32 + 0);
          const uint8x16_t q_hi = vld1q_u8(blk + g * 32 + 16);
          const uint8x16_t hi16 = vld1q_u8(hi_blk + g * 16);
          for (std::size_t lane = 0; lane < 4; ++lane) {
            std::int32_t xv;
            std::memcpy(&xv, xb + lane * 16 + g * 4, 4);
            const int8x16_t x_rep = vreinterpretq_s8_s32(vdupq_n_s32(xv));
            const uint8x16_t lo_a = (lane == 0) ? vandq_u8(q_lo, mask2) : vandq_u8(vshrq_n_u8(q_lo, static_cast<int>(lane * 2)), mask2);
            const uint8x16_t lo_b = (lane == 0) ? vandq_u8(q_hi, mask2) : vandq_u8(vshrq_n_u8(q_hi, static_cast<int>(lane * 2)), mask2);
            const uint8x16_t h_a = vandq_u8(vtstq_u8(vqtbl1q_u8(hi16, vld1q_u8(kIdxLo[lane])), bitmask), v4);
            const uint8x16_t h_b = vandq_u8(vtstq_u8(vqtbl1q_u8(hi16, vld1q_u8(kIdxHi[lane])), bitmask), v4);
            const int8x16_t wa = vreinterpretq_s8_u8(vorrq_u8(lo_a, h_a));
            const int8x16_t wb = vreinterpretq_s8_u8(vorrq_u8(lo_b, h_b));
            const int16x8_t m0 = vmull_s8(vget_low_s8(wa), vget_low_s8(x_rep));
            const int16x8_t m1 = vmull_s8(vget_high_s8(wa), vget_high_s8(x_rep));
            const int16x8_t m2 = vmull_s8(vget_low_s8(wb), vget_low_s8(x_rep));
            const int16x8_t m3 = vmull_s8(vget_high_s8(wb), vget_high_s8(x_rep));
            ai0 = vaddq_s32(ai0, vpaddq_s32(vpaddlq_s16(m0), vpaddlq_s16(m1)));
            ai1 = vaddq_s32(ai1, vpaddq_s32(vpaddlq_s16(m2), vpaddlq_s16(m3)));
          }
        }
        const int32x4_t vxsum = vdupq_n_s32(2 * xsum[b]);
        const float32x4_t vxs = vdupq_n_f32(xs[b]);
        const float32x4_t ws0 = loadF16x4ToF32(ws_base + b * 8 + 0);
        const float32x4_t ws1 = loadF16x4ToF32(ws_base + b * 8 + 4);
        af0 = vfmaq_f32(af0, vcvtq_f32_s32(vsubq_s32(ai0, vxsum)), vmulq_f32(ws0, vxs));
        af1 = vfmaq_f32(af1, vcvtq_f32_s32(vsubq_s32(ai1, vxsum)), vmulq_f32(ws1, vxs));
      }
      alignas(16) float tmp[8];
      vst1q_f32(tmp + 0, af0);
      vst1q_f32(tmp + 4, af1);
      for (std::size_t i = 0; i < r_lim; ++i) {
        const float val = tmp[i] + (bias ? bias[r + i] : 0.0f);
        float& dst = out[m * out_stride + r + i];
        if (accum) dst += accum_weight * val;
        else dst = val;
      }
    }
  }
}

void matmulQ2N8K16RangeArm64(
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
  for (std::size_t r = row_begin; r < row_end; r += 8) {
    const std::size_t rn = r / 8;
    const std::size_t r_lim = std::min<std::size_t>(8, row_end - r);
    const std::uint8_t* wp_base = w_n8k16 + rn * nb * 128;
    const std::uint16_t* ws_base = w_scales_t + rn * nb * 8;
    for (std::size_t m = 0; m < M; ++m) {
      const std::int8_t* xq = x_q_m4 + m * K;
      const float* xs = x_scales + m * nb;
      const std::int32_t* xsum = x_sums2 + m * nb;
      float32x4_t af0 = vdupq_n_f32(0.0f);
      float32x4_t af1 = vdupq_n_f32(0.0f);
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = wp_base + b * 128;
        const std::int8_t* xb = xq + b * 64;
        int32x4_t ai0 = vdupq_n_s32(0);
        int32x4_t ai1 = vdupq_n_s32(0);
        for (std::size_t g = 0; g < 4; ++g) {
          const uint8x16_t q_lo = vld1q_u8(blk + g * 32 + 0);
          const uint8x16_t q_hi = vld1q_u8(blk + g * 32 + 16);
          for (std::size_t lane = 0; lane < 4; ++lane) {
            std::int32_t xv;
            std::memcpy(&xv, xb + lane * 16 + g * 4, 4);
            const int8x16_t x_rep = vreinterpretq_s8_s32(vdupq_n_s32(xv));
            const int8x16_t wa = vreinterpretq_s8_u8(
                (lane == 0) ? vandq_u8(q_lo, mask2) : vandq_u8(vshrq_n_u8(q_lo, static_cast<int>(lane * 2)), mask2));
            const int8x16_t wb = vreinterpretq_s8_u8(
                (lane == 0) ? vandq_u8(q_hi, mask2) : vandq_u8(vshrq_n_u8(q_hi, static_cast<int>(lane * 2)), mask2));
            const int16x8_t m0 = vmull_s8(vget_low_s8(wa), vget_low_s8(x_rep));
            const int16x8_t m1 = vmull_s8(vget_high_s8(wa), vget_high_s8(x_rep));
            const int16x8_t m2 = vmull_s8(vget_low_s8(wb), vget_low_s8(x_rep));
            const int16x8_t m3 = vmull_s8(vget_high_s8(wb), vget_high_s8(x_rep));
            ai0 = vaddq_s32(ai0, vpaddq_s32(vpaddlq_s16(m0), vpaddlq_s16(m1)));
            ai1 = vaddq_s32(ai1, vpaddq_s32(vpaddlq_s16(m2), vpaddlq_s16(m3)));
          }
        }
        const int32x4_t vxsum = vdupq_n_s32(xsum[b]);
        const float32x4_t vxs = vdupq_n_f32(xs[b]);
        const float32x4_t ws0 = loadF16x4ToF32(ws_base + b * 8 + 0);
        const float32x4_t ws1 = loadF16x4ToF32(ws_base + b * 8 + 4);
        af0 = vfmaq_f32(af0, vcvtq_f32_s32(vsubq_s32(ai0, vxsum)), vmulq_f32(ws0, vxs));
        af1 = vfmaq_f32(af1, vcvtq_f32_s32(vsubq_s32(ai1, vxsum)), vmulq_f32(ws1, vxs));
      }
      alignas(16) float tmp[8];
      vst1q_f32(tmp + 0, af0);
      vst1q_f32(tmp + 4, af1);
      for (std::size_t i = 0; i < r_lim; ++i) {
        const float val = tmp[i] + (bias ? bias[r + i] : 0.0f);
        float& dst = out[m * out_stride + r + i];
        if (accum) dst += accum_weight * val;
        else dst = val;
      }
    }
  }
}

void matmulQ2G16RangeArm64(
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
  std::int32_t stack_sums[1024];
  const std::int32_t* sums16 = ensureXSums16Arm64(x_q_m4, x_sums16, M, K, stack_sums, 1024);
  const uint8x16_t mask2 = vdupq_n_u8(0x03);
  for (std::size_t r = row_begin; r < row_end; ++r) {
    const std::uint8_t* wq = w_q2_g16 + r * row_qbytes;
    const std::size_t sb = r * nb;
    const float bval = bias ? bias[r] : 0.0f;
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
        const int8x16_t x0 = vld1q_s8(xb + 0);
        const int8x16_t x1 = vld1q_s8(xb + 16);
        const int8x16_t x2 = vld1q_s8(xb + 32);
        const int8x16_t x3 = vld1q_s8(xb + 48);
        int16x8_t m_lo = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
        m_lo = vmlal_s8(m_lo, vget_low_s8(w1), vget_low_s8(x1));
        m_lo = vmlal_s8(m_lo, vget_low_s8(w2), vget_low_s8(x2));
        m_lo = vmlal_s8(m_lo, vget_low_s8(w3), vget_low_s8(x3));
        int16x8_t m_hi = vmull_s8(vget_high_s8(w0), vget_high_s8(x0));
        m_hi = vmlal_s8(m_hi, vget_high_s8(w1), vget_high_s8(x1));
        m_hi = vmlal_s8(m_hi, vget_high_s8(w2), vget_high_s8(x2));
        m_hi = vmlal_s8(m_hi, vget_high_s8(w3), vget_high_s8(x3));
        const int32x4_t dg4 = vpaddq_s32(vpaddlq_s16(m_lo), vpaddlq_s16(m_hi));
        const int32x4_t diff4 = vsubq_s32(dg4, vld1q_s32(xsum + b * 4));
        const int32x4_t sub4 = {sub[0], sub[1], sub[2], sub[3]};
        const std::int32_t dot = vaddvq_s32(vmulq_s32(diff4, sub4));
        const float ws = fp16_scales ? readScaleArm64<true>(w_scales, sb + b) : readScaleArm64<false>(w_scales, sb + b);
        acc += static_cast<float>(dot) * (xs[b] * ws);
      }
      const float val = acc + bval;
      float& dst = out[m * out_stride + r];
      if (accum) dst += accum_weight * val;
      else dst = val;
    }
  }
}

void matmulQ2G16N8K16RangeArm64(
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
  const std::int32_t* sums16 = ensureXSums16Arm64(x_q_m4, x_sums16, M, K, stack_sums, 1024);
  const uint8x16_t mask2 = vdupq_n_u8(0x03);
  for (std::size_t r = row_begin; r < row_end; r += 8) {
    const std::size_t rn = r / 8;
    const std::size_t r_lim = std::min<std::size_t>(8, row_end - r);
    const std::uint8_t* wp_base = w_n8k16 + rn * nb * 160;
    const std::uint16_t* ws_base = w_scales_t + rn * nb * 8;
    for (std::size_t m = 0; m < M; ++m) {
      const std::int8_t* xq = x_q_m4 + m * K;
      const float* xs = x_scales + m * nb;
      const std::int32_t* xsum = sums16 + m * nb * 4;
      float32x4_t af0 = vdupq_n_f32(0.0f);
      float32x4_t af1 = vdupq_n_f32(0.0f);
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = wp_base + b * 160;
        const std::int8_t* xb = xq + b * 64;
        int32x4_t ai0 = vdupq_n_s32(0);
        int32x4_t ai1 = vdupq_n_s32(0);
        for (std::size_t g = 0; g < 4; ++g) {
          int32x4_t d0 = vdupq_n_s32(0);
          int32x4_t d1 = vdupq_n_s32(0);
          const uint8x16_t q_lo = vld1q_u8(blk + g * 32 + 0);
          const uint8x16_t q_hi = vld1q_u8(blk + g * 32 + 16);
          for (std::size_t lane = 0; lane < 4; ++lane) {
            std::int32_t xv;
            std::memcpy(&xv, xb + lane * 16 + g * 4, 4);
            const int8x16_t x_rep = vreinterpretq_s8_s32(vdupq_n_s32(xv));
            const int8x16_t wa = vreinterpretq_s8_u8(
                (lane == 0) ? vandq_u8(q_lo, mask2) : vandq_u8(vshrq_n_u8(q_lo, static_cast<int>(lane * 2)), mask2));
            const int8x16_t wb = vreinterpretq_s8_u8(
                (lane == 0) ? vandq_u8(q_hi, mask2) : vandq_u8(vshrq_n_u8(q_hi, static_cast<int>(lane * 2)), mask2));
            const int16x8_t m0 = vmull_s8(vget_low_s8(wa), vget_low_s8(x_rep));
            const int16x8_t m1 = vmull_s8(vget_high_s8(wa), vget_high_s8(x_rep));
            const int16x8_t m2 = vmull_s8(vget_low_s8(wb), vget_low_s8(x_rep));
            const int16x8_t m3 = vmull_s8(vget_high_s8(wb), vget_high_s8(x_rep));
            d0 = vaddq_s32(d0, vpaddq_s32(vpaddlq_s16(m0), vpaddlq_s16(m1)));
            d1 = vaddq_s32(d1, vpaddq_s32(vpaddlq_s16(m2), vpaddlq_s16(m3)));
          }
          const int32x4_t vxsum = vdupq_n_s32(xsum[b * 4 + g]);
          const int16x8_t sub16 = vmovl_s8(vld1_s8(reinterpret_cast<const std::int8_t*>(blk + 128 + g * 8)));
          ai0 = vmlaq_s32(ai0, vsubq_s32(d0, vxsum), vmovl_s16(vget_low_s16(sub16)));
          ai1 = vmlaq_s32(ai1, vsubq_s32(d1, vxsum), vmovl_s16(vget_high_s16(sub16)));
        }
        const float32x4_t vxs = vdupq_n_f32(xs[b]);
        const float32x4_t ws0 = loadF16x4ToF32(ws_base + b * 8 + 0);
        const float32x4_t ws1 = loadF16x4ToF32(ws_base + b * 8 + 4);
        af0 = vfmaq_f32(af0, vcvtq_f32_s32(ai0), vmulq_f32(ws0, vxs));
        af1 = vfmaq_f32(af1, vcvtq_f32_s32(ai1), vmulq_f32(ws1, vxs));
      }
      alignas(16) float tmp[8];
      vst1q_f32(tmp + 0, af0);
      vst1q_f32(tmp + 4, af1);
      for (std::size_t i = 0; i < r_lim; ++i) {
        const float val = tmp[i] + (bias ? bias[r + i] : 0.0f);
        float& dst = out[m * out_stride + r + i];
        if (accum) dst += accum_weight * val;
        else dst = val;
      }
    }
  }
}

void matmulQ8N8K8RouterArm64(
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
    for (std::size_t m = 0; m < M; ++m) {
      const std::int8_t* xq = x_q_eo + m * K;
      const float* xs = x_scales + m * nb;
      float32x4_t af0 = vdupq_n_f32(0.0f);
      float32x4_t af1 = vdupq_n_f32(0.0f);
      for (std::size_t b = 0; b < nb; ++b) {
        const std::int8_t* blk = wp_base + b * 512;
        const std::int8_t* xe = xq + b * 64;
        const std::int8_t* xo = xe + 32;
        int32x4_t ai0 = vdupq_n_s32(0);
        int32x4_t ai1 = vdupq_n_s32(0);
        for (std::size_t g = 0; g < 8; ++g) {
          std::int32_t ve, vo;
          std::memcpy(&ve, xe + g * 4, 4);
          std::memcpy(&vo, xo + g * 4, 4);
          const int8x16_t xe_rep = vreinterpretq_s8_s32(vdupq_n_s32(ve));
          const int8x16_t xo_rep = vreinterpretq_s8_s32(vdupq_n_s32(vo));
          const int8x16_t we0 = vld1q_s8(blk + g * 64 + 0);
          const int8x16_t we1 = vld1q_s8(blk + g * 64 + 16);
          const int8x16_t wo0 = vld1q_s8(blk + g * 64 + 32);
          const int8x16_t wo1 = vld1q_s8(blk + g * 64 + 48);
          int16x8_t m0 = vaddq_s16(
              vmull_s8(vget_low_s8(we0), vget_low_s8(xe_rep)),
              vmull_s8(vget_low_s8(wo0), vget_low_s8(xo_rep)));
          int16x8_t m1 = vaddq_s16(
              vmull_s8(vget_high_s8(we0), vget_high_s8(xe_rep)),
              vmull_s8(vget_high_s8(wo0), vget_high_s8(xo_rep)));
          int16x8_t m2 = vaddq_s16(
              vmull_s8(vget_low_s8(we1), vget_low_s8(xe_rep)),
              vmull_s8(vget_low_s8(wo1), vget_low_s8(xo_rep)));
          int16x8_t m3 = vaddq_s16(
              vmull_s8(vget_high_s8(we1), vget_high_s8(xe_rep)),
              vmull_s8(vget_high_s8(wo1), vget_high_s8(xo_rep)));
          ai0 = vaddq_s32(ai0, vpaddq_s32(vpaddlq_s16(m0), vpaddlq_s16(m1)));
          ai1 = vaddq_s32(ai1, vpaddq_s32(vpaddlq_s16(m2), vpaddlq_s16(m3)));
        }
        const float32x4_t vxs = vdupq_n_f32(xs[b]);
        af0 = vfmaq_f32(af0, vcvtq_f32_s32(ai0), vmulq_f32(vld1q_f32(ws_base + b * 8 + 0), vxs));
        af1 = vfmaq_f32(af1, vcvtq_f32_s32(ai1), vmulq_f32(vld1q_f32(ws_base + b * 8 + 4), vxs));
      }
      alignas(16) float tmp[8];
      vst1q_f32(tmp + 0, af0);
      vst1q_f32(tmp + 4, af1);
      for (std::size_t i = 0; i < r_lim; ++i) {
        out[m * out_stride + r + i] = tmp[i] + (bias ? bias[r + i] : 0.0f);
      }
    }
  }
}

void gqaAttentionGroupF16PrefixArm64(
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
      gqaScanSegmentF16Arm64(q_buf, o_buf, vm0, vm1, vl0, vl1, prefix_k_head, prefix_v_head, 0, prefix_len, num_q_in_group, scale);
    }
    if (suffix_len > 0 && suffix_k_head && suffix_v_head) {
      gqaScanSegmentF16Arm64(q_buf, o_buf, vm0, vm1, vl0, vl1, suffix_k_head, suffix_v_head, 0, suffix_len, num_q_in_group, scale);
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

  std::vector<float> o_buf(num_q_in_group * head_dim, 0.0f);
  std::vector<float> m_arr(num_q_in_group, -1e30f);
  std::vector<float> l_arr(num_q_in_group, 0.0f);
  std::vector<float> kf(head_dim), vf(head_dim);
  auto scan = [&](const std::uint16_t* kb, const std::uint16_t* vb, std::size_t len) {
    for (std::size_t t = 0; t < len; ++t) {
      const std::uint16_t* kt = kb + t * head_dim;
      const std::uint16_t* vt = vb + t * head_dim;
      std::size_t d = 0;
      for (; d + 4 <= head_dim; d += 4) {
        vst1q_f32(kf.data() + d, loadF16x4ToF32(kt + d));
        vst1q_f32(vf.data() + d, loadF16x4ToF32(vt + d));
      }
      for (; d < head_dim; ++d) {
        kf[d] = fp16ToFp32Arm64(kt[d]);
        vf[d] = fp16ToFp32Arm64(vt[d]);
      }
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        const float* qg = q_token + (qh_start + g) * head_dim;
        const float score = dotF32Arm64(qg, kf.data(), head_dim) * scale;
        const float m_new = std::max(m_arr[g], score);
        const float alpha = std::exp(m_arr[g] - m_new);
        const float beta = std::exp(score - m_new);
        l_arr[g] = l_arr[g] * alpha + beta;
        m_arr[g] = m_new;
        float* og = o_buf.data() + g * head_dim;
        const float32x4_t va = vdupq_n_f32(alpha);
        const float32x4_t vb_v = vdupq_n_f32(beta);
        std::size_t dd = 0;
        for (; dd + 4 <= head_dim; dd += 4) {
          vst1q_f32(og + dd, vfmaq_f32(vmulq_f32(vld1q_f32(og + dd), va), vb_v, vld1q_f32(vf.data() + dd)));
        }
        for (; dd < head_dim; ++dd) og[dd] = og[dd] * alpha + beta * vf[dd];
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

void gqaAttentionBatchGroupF16PrefixArm64(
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
      gqaAttentionGroupF16PrefixArm64(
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
        for (std::size_t d = 0; d < 32; ++d) {
          kf[d] = loadF16x4ToF32(kt + d * 4);
          vf[d] = loadF16x4ToF32(vt + d * 4);
        }
        for (std::size_t q = 0; q < qt_cnt; ++q) {
          if (check_causal && t >= q_valid_suffix_lens[q0 + q]) continue;
          gqaUpdateGroup128Arm64(q_buf[q], o_buf[q], vm0[q], vm1[q], vl0[q], vl1[q], kf, vf, num_q_in_group, scale);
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

void gqaAttentionSplitKF16PrefixArm64(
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
      if (pos_begin < pe) {
        gqaScanSegmentF16Arm64(q_buf, o_buf, vm0, vm1, vl0, vl1, prefix_k_head, prefix_v_head, pos_begin, pe, num_q_in_group, scale);
      }
    }
    if (pos_end > prefix_len && suffix_k_head && suffix_v_head) {
      const std::size_t sb = pos_begin > prefix_len ? (pos_begin - prefix_len) : 0;
      const std::size_t se = std::min(suffix_len, pos_end - prefix_len);
      if (sb < se) {
        gqaScanSegmentF16Arm64(q_buf, o_buf, vm0, vm1, vl0, vl1, suffix_k_head, suffix_v_head, sb, se, num_q_in_group, scale);
      }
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
    std::size_t d = 0;
    for (; d + 4 <= head_dim; d += 4) {
      vst1q_f32(kf.data() + d, loadF16x4ToF32(kt + d));
      vst1q_f32(vf.data() + d, loadF16x4ToF32(vt + d));
    }
    for (; d < head_dim; ++d) {
      kf[d] = fp16ToFp32Arm64(kt[d]);
      vf[d] = fp16ToFp32Arm64(vt[d]);
    }
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      const float* qg = q_token + (qh_start + g) * head_dim;
      const float score = dotF32Arm64(qg, kf.data(), head_dim) * scale;
      const float m_new = std::max(partial_m[g], score);
      const float alpha = std::exp(partial_m[g] - m_new);
      const float beta = std::exp(score - m_new);
      partial_l[g] = partial_l[g] * alpha + beta;
      partial_m[g] = m_new;
      float* og = partial_o + g * head_dim;
      for (std::size_t dd = 0; dd < head_dim; ++dd) og[dd] = og[dd] * alpha + beta * vf[dd];
    }
  }
}

void gqaAttentionGroupI8PrefixArm64(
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
      gqaScanSegmentI8Arm64(q_buf, o_buf, vm0, vm1, vl0, vl1, prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, 0, prefix_len, num_q_in_group, scale);
    }
    if (suffix_len > 0 && suffix_k_head && suffix_v_head) {
      gqaScanSegmentI8Arm64(q_buf, o_buf, vm0, vm1, vl0, vl1, suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, 0, suffix_len, num_q_in_group, scale);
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

  std::vector<float> o_buf(num_q_in_group * head_dim, 0.0f);
  std::vector<float> m_arr(num_q_in_group, -1e30f);
  std::vector<float> l_arr(num_q_in_group, 0.0f);
  std::vector<float> kf(head_dim), vf(head_dim);
  auto scan = [&](const std::int8_t* kb, const std::uint16_t* ks,
                  const std::int8_t* vb, const std::uint16_t* vs, std::size_t len) {
    for (std::size_t t = 0; t < len; ++t) {
      const std::int8_t* kt = kb + t * head_dim;
      const std::int8_t* vt = vb + t * head_dim;
      const float ksc = fp16ToFp32Arm64(ks[t]);
      const float vsc = fp16ToFp32Arm64(vs[t]);
      for (std::size_t d = 0; d < head_dim; ++d) {
        kf[d] = static_cast<float>(kt[d]) * ksc;
        vf[d] = static_cast<float>(vt[d]) * vsc;
      }
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        const float* qg = q_token + (qh_start + g) * head_dim;
        const float score = dotF32Arm64(qg, kf.data(), head_dim) * scale;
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
  if (prefix_len > 0 && prefix_k_head && prefix_v_head) scan(prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, prefix_len);
  if (suffix_len > 0 && suffix_k_head && suffix_v_head) scan(suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, suffix_len);
  for (std::size_t g = 0; g < num_q_in_group; ++g) {
    const float inv_l = l_arr[g] > 0.0f ? (1.0f / l_arr[g]) : 0.0f;
    float* dst = attn_token + (qh_start + g) * head_dim;
    const float* og = o_buf.data() + g * head_dim;
    for (std::size_t d = 0; d < head_dim; ++d) dst[d] = og[d] * inv_l;
  }
}

void gqaAttentionBatchGroupI8PrefixArm64(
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
      gqaAttentionGroupI8PrefixArm64(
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
        const float32x4_t vksc = vdupq_n_f32(fp16ToFp32Arm64(k_sc[t]));
        const float32x4_t vvsc = vdupq_n_f32(fp16ToFp32Arm64(v_sc[t]));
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
          gqaUpdateGroup128Arm64(q_buf[q], o_buf[q], vm0[q], vm1[q], vl0[q], vl1[q], kf, vf, num_q_in_group, scale);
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

void gqaAttentionSplitKI8PrefixArm64(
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
      if (pos_begin < pe) {
        gqaScanSegmentI8Arm64(q_buf, o_buf, vm0, vm1, vl0, vl1, prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, pos_begin, pe, num_q_in_group, scale);
      }
    }
    if (pos_end > prefix_len && suffix_k_head && suffix_v_head) {
      const std::size_t sb = pos_begin > prefix_len ? (pos_begin - prefix_len) : 0;
      const std::size_t se = std::min(suffix_len, pos_end - prefix_len);
      if (sb < se) {
        gqaScanSegmentI8Arm64(q_buf, o_buf, vm0, vm1, vl0, vl1, suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, sb, se, num_q_in_group, scale);
      }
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
    const float ksc = fp16ToFp32Arm64((is_pre ? prefix_k_scales : suffix_k_scales)[t]);
    const float vsc = fp16ToFp32Arm64((is_pre ? prefix_v_scales : suffix_v_scales)[t]);
    for (std::size_t d = 0; d < head_dim; ++d) {
      kf[d] = static_cast<float>(kt[d]) * ksc;
      vf[d] = static_cast<float>(vt[d]) * vsc;
    }
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      const float* qg = q_token + (qh_start + g) * head_dim;
      const float score = dotF32Arm64(qg, kf.data(), head_dim) * scale;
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

}  // namespace mtran::hy_mt3::ops::detail
#endif  // __aarch64__ || _M_ARM64
