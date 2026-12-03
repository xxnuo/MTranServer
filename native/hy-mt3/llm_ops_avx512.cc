// Compile this TU strictly isolated with:
//   -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni -mavx512vbmi -mfma -mf16c -ffp-contract=off
// Callers in baseline TUs must gate every call via runtime CPUID detection.
#include "llm_ops_internal.h"

#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef _MSC_VER
#pragma fp_contract(off)
#endif

namespace mtran::hy_mt3::ops::detail {
namespace {

#if defined(__GNUC__) || defined(__clang__)
#define MTRAN_AVX512_NOINLINE __attribute__((noinline))
#else
#define MTRAN_AVX512_NOINLINE
#endif

inline float hsum512Ps(__m512 v) noexcept {
  const __m256 lo = _mm512_castps512_ps256(v);
  const __m256 hi = _mm512_extractf32x8_ps(v, 1);
  const __m256 s8 = _mm256_add_ps(lo, hi);
  const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
  const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
  const __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
  return _mm_cvtss_f32(s1);
}

inline __m128 hsum4x512Ps(__m512 d0, __m512 d1, __m512 d2, __m512 d3) noexcept {
  const __m512 s01 = _mm512_add_ps(_mm512_unpacklo_ps(d0, d1), _mm512_unpackhi_ps(d0, d1));
  const __m512 s23 = _mm512_add_ps(_mm512_unpacklo_ps(d2, d3), _mm512_unpackhi_ps(d2, d3));
  const __m512i i01 = _mm512_castps_si512(s01);
  const __m512i i23 = _mm512_castps_si512(s23);
  const __m512 s8 = _mm512_add_ps(
      _mm512_castsi512_ps(_mm512_unpacklo_epi64(i01, i23)),
      _mm512_castsi512_ps(_mm512_unpackhi_epi64(i01, i23)));
  const __m256 s256 = _mm256_add_ps(_mm512_castps512_ps256(s8), _mm512_extractf32x8_ps(s8, 1));
  return _mm_add_ps(_mm256_castps256_ps128(s256), _mm256_extractf128_ps(s256, 1));
}

inline std::int32_t hsum512Epi32(__m512i v) noexcept {
  const __m256i lo = _mm512_castsi512_si256(v);
  const __m256i hi = _mm512_extracti64x4_epi64(v, 1);
  const __m256i s8 = _mm256_add_epi32(lo, hi);
  __m128i s = _mm_add_epi32(_mm256_castsi256_si128(s8), _mm256_extracti128_si256(s8, 1));
  s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
  s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
  return _mm_cvtsi128_si32(s);
}

inline __m128i hsum4x512Epi32(__m512i d0, __m512i d1, __m512i d2, __m512i d3) noexcept {
  const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(d0, d1), _mm512_unpackhi_epi32(d0, d1));
  const __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(d2, d3), _mm512_unpackhi_epi32(d2, d3));
  const __m512i s8 = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));
  const __m256i s256 = _mm256_add_epi32(_mm512_castsi512_si256(s8), _mm512_extracti64x4_epi64(s8, 1));
  return _mm_add_epi32(_mm256_castsi256_si128(s256), _mm256_extracti128_si256(s256, 1));
}

inline __m512 fastExp512(__m512 x) noexcept {
  const __m512 lo = _mm512_set1_ps(-88.0f);
  const __m512 hi = _mm512_set1_ps(88.0f);
  x = _mm512_max_ps(x, lo);
  x = _mm512_min_ps(x, hi);

  const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
  const __m512 ln2_hi = _mm512_set1_ps(0.693359375f);
  const __m512 ln2_lo = _mm512_set1_ps(-2.12194440e-4f);
  const __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m512 r = _mm512_fnmadd_ps(fx, ln2_hi, x);
  r = _mm512_fnmadd_ps(fx, ln2_lo, r);

  const __m512 c5 = _mm512_set1_ps(1.9875691500E-4f);
  const __m512 c4 = _mm512_set1_ps(1.3981999507E-3f);
  const __m512 c3 = _mm512_set1_ps(8.3334519073E-3f);
  const __m512 c2 = _mm512_set1_ps(4.1665795894E-2f);
  const __m512 c1 = _mm512_set1_ps(1.6666665459E-1f);
  const __m512 c0 = _mm512_set1_ps(5.0000001201E-1f);
  const __m512 one = _mm512_set1_ps(1.0f);

  __m512 p = _mm512_fmadd_ps(c5, r, c4);
  p = _mm512_fmadd_ps(p, r, c3);
  p = _mm512_fmadd_ps(p, r, c2);
  p = _mm512_fmadd_ps(p, r, c1);
  p = _mm512_fmadd_ps(p, r, c0);
  p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, one));

  const __m512i n = _mm512_cvtps_epi32(fx);
  const __m512i pow2n_i = _mm512_slli_epi32(_mm512_add_epi32(n, _mm512_set1_epi32(127)), 23);
  return _mm512_mul_ps(p, _mm512_castsi512_ps(pow2n_i));
}

inline float fp16ToFp32Scalar512(std::uint16_t h) noexcept {
  return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

template <bool Fp16Scales>
inline float readScale512(const void* scales, std::size_t idx) noexcept {
  if constexpr (Fp16Scales) {
    return fp16ToFp32Scalar512(static_cast<const std::uint16_t*>(scales)[idx]);
  } else {
    return static_cast<const float*>(scales)[idx];
  }
}

template <bool Fp16Scales>
inline __m128 loadScales4_512(
    const void* scales, std::size_t sb0, std::size_t sb1, std::size_t sb2, std::size_t sb3, std::size_t b) noexcept {
  if constexpr (Fp16Scales) {
    const auto* s16 = static_cast<const std::uint16_t*>(scales);
    const __m128i h = _mm_setr_epi16(
        static_cast<short>(s16[sb0 + b]), static_cast<short>(s16[sb1 + b]),
        static_cast<short>(s16[sb2 + b]), static_cast<short>(s16[sb3 + b]),
        0, 0, 0, 0);
    return _mm_cvtph_ps(h);
  } else {
    const auto* s32 = static_cast<const float*>(scales);
    return _mm_setr_ps(s32[sb0 + b], s32[sb1 + b], s32[sb2 + b], s32[sb3 + b]);
  }
}

template <bool Fp16Scales>
inline __m256 loadScales8_512(const void* scales, const std::size_t* sb, std::size_t b) noexcept {
  if constexpr (Fp16Scales) {
    const auto* s16 = static_cast<const std::uint16_t*>(scales);
    const __m128i h = _mm_setr_epi16(
        static_cast<short>(s16[sb[0] + b]), static_cast<short>(s16[sb[1] + b]),
        static_cast<short>(s16[sb[2] + b]), static_cast<short>(s16[sb[3] + b]),
        static_cast<short>(s16[sb[4] + b]), static_cast<short>(s16[sb[5] + b]),
        static_cast<short>(s16[sb[6] + b]), static_cast<short>(s16[sb[7] + b]));
    return _mm256_cvtph_ps(h);
  } else {
    const auto* s32 = static_cast<const float*>(scales);
    return _mm256_setr_ps(
        s32[sb[0] + b], s32[sb[1] + b], s32[sb[2] + b], s32[sb[3] + b],
        s32[sb[4] + b], s32[sb[5] + b], s32[sb[6] + b], s32[sb[7] + b]);
  }
}

inline __m512i loadPermEo64() noexcept {
  return _mm512_set_epi8(
      63, 61, 59, 57, 55, 53, 51, 49, 47, 45, 43, 41, 39, 37, 35, 33,
      31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11,  9,  7,  5,  3,  1,
      62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32,
      30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10,  8,  6,  4,  2,  0);
}

inline __m512i loadPermMod4_64() noexcept {
  return _mm512_set_epi8(
      63, 59, 55, 51, 47, 43, 39, 35, 31, 27, 23, 19, 15, 11,  7,  3,
      62, 58, 54, 50, 46, 42, 38, 34, 30, 26, 22, 18, 14, 10,  6,  2,
      61, 57, 53, 49, 45, 41, 37, 33, 29, 25, 21, 17, 13,  9,  5,  1,
      60, 56, 52, 48, 44, 40, 36, 32, 28, 24, 20, 16, 12,  8,  4,  0);
}

inline void quantizeBlock64ToVec(__m512 v0, __m512 v1, __m512 v2, __m512 v3, float& out_scale, __m512i& out_q64) noexcept {
  const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
  __m512 vmax = _mm512_max_ps(
      _mm512_max_ps(_mm512_and_ps(v0, abs_mask), _mm512_and_ps(v1, abs_mask)),
      _mm512_max_ps(_mm512_and_ps(v2, abs_mask), _mm512_and_ps(v3, abs_mask)));
  const __m256 m8 = _mm256_max_ps(_mm512_castps512_ps256(vmax), _mm512_extractf32x8_ps(vmax, 1));
  __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(m8), _mm256_extractf128_ps(m8, 1));
  m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
  m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
  const float mx = _mm_cvtss_f32(m4);
  out_scale = mx > 0.0f ? mx / 127.0f : 1.0f;
  const float inv_scale = mx > 0.0f ? 127.0f / mx : 0.0f;
  const __m512 vinv = _mm512_set1_ps(inv_scale);
  const __m512 vmin = _mm512_set1_ps(-127.0f);
  const __m512 vmax_q = _mm512_set1_ps(127.0f);
  auto q16 = [&](__m512 v) noexcept -> __m128i {
    __m512 r = _mm512_mul_ps(v, vinv);
    r = _mm512_max_ps(vmin, _mm512_min_ps(vmax_q, r));
    r = _mm512_roundscale_ps(r, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(r));
  };
  __m512i q64 = _mm512_castsi128_si512(q16(v0));
  q64 = _mm512_inserti32x4(q64, q16(v1), 1);
  q64 = _mm512_inserti32x4(q64, q16(v2), 2);
  q64 = _mm512_inserti32x4(q64, q16(v3), 3);
  out_q64 = q64;
}

inline void ropeNormSingleHead128Avx512(
    const float* x,
    const float* cos_row,
    const float* sin_row,
    const float* weight,
    float eps,
    float* out,
    bool qk_norm_before_rope) noexcept {
  // 64 pairs -> 4 iterations of 16 floats (512-bit).
  if (qk_norm_before_rope) {
    __m512 sq0 = _mm512_setzero_ps();
    __m512 sq1 = _mm512_setzero_ps();
    for (std::size_t i = 0; i < 64; i += 16) {
      const __m512 x0 = _mm512_loadu_ps(x + i);
      const __m512 x1 = _mm512_loadu_ps(x + 64 + i);
      sq0 = _mm512_fmadd_ps(x0, x0, sq0);
      sq1 = _mm512_fmadd_ps(x1, x1, sq1);
    }
    const float sum_sq = hsum512Ps(_mm512_add_ps(sq0, sq1));
    const __m512 vinv = _mm512_set1_ps(1.0f / std::sqrt(sum_sq * (1.0f / 128.0f) + eps));
    for (std::size_t i = 0; i < 64; i += 16) {
      const __m512 n0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i), vinv), _mm512_loadu_ps(weight + i));
      const __m512 n1 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + 64 + i), vinv), _mm512_loadu_ps(weight + 64 + i));
      const __m512 c = _mm512_loadu_ps(cos_row + i);
      const __m512 s = _mm512_loadu_ps(sin_row + i);
      _mm512_storeu_ps(out + i, _mm512_fmsub_ps(n0, c, _mm512_mul_ps(n1, s)));
      _mm512_storeu_ps(out + 64 + i, _mm512_fmadd_ps(n1, c, _mm512_mul_ps(n0, s)));
    }
    return;
  }
  __m512 r0[4], r1[4];
  __m512 sq0 = _mm512_setzero_ps();
  __m512 sq1 = _mm512_setzero_ps();
  for (std::size_t k = 0; k < 4; ++k) {
    const std::size_t i = k * 16;
    const __m512 x0 = _mm512_loadu_ps(x + i);
    const __m512 x1 = _mm512_loadu_ps(x + 64 + i);
    const __m512 c = _mm512_loadu_ps(cos_row + i);
    const __m512 s = _mm512_loadu_ps(sin_row + i);
    r0[k] = _mm512_fmsub_ps(x0, c, _mm512_mul_ps(x1, s));
    r1[k] = _mm512_fmadd_ps(x1, c, _mm512_mul_ps(x0, s));
    sq0 = _mm512_fmadd_ps(r0[k], r0[k], sq0);
    sq1 = _mm512_fmadd_ps(r1[k], r1[k], sq1);
  }
  const float sum_sq = hsum512Ps(_mm512_add_ps(sq0, sq1));
  const __m512 vinv = _mm512_set1_ps(1.0f / std::sqrt(sum_sq * (1.0f / 128.0f) + eps));
  for (std::size_t k = 0; k < 4; ++k) {
    const std::size_t i = k * 16;
    _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_mul_ps(r0[k], vinv), _mm512_loadu_ps(weight + i)));
    _mm512_storeu_ps(out + 64 + i, _mm512_mul_ps(_mm512_mul_ps(r1[k], vinv), _mm512_loadu_ps(weight + 64 + i)));
  }
}

inline void ropeNormSingleHead128WriteI8Avx512(
    const float* x,
    const float* cos_row,
    const float* sin_row,
    const float* weight,
    float eps,
    std::int8_t* dst_i8,
    std::uint16_t& dst_scale_f16,
    bool qk_norm_before_rope) noexcept {
  __m512 v0[4], v1[4];
  if (qk_norm_before_rope) {
    __m512 sq0 = _mm512_setzero_ps();
    __m512 sq1 = _mm512_setzero_ps();
    for (std::size_t k = 0; k < 4; ++k) {
      const std::size_t i = k * 16;
      const __m512 x0 = _mm512_loadu_ps(x + i);
      const __m512 x1 = _mm512_loadu_ps(x + 64 + i);
      sq0 = _mm512_fmadd_ps(x0, x0, sq0);
      sq1 = _mm512_fmadd_ps(x1, x1, sq1);
    }
    const __m512 vinv = _mm512_set1_ps(1.0f / std::sqrt(hsum512Ps(_mm512_add_ps(sq0, sq1)) * (1.0f / 128.0f) + eps));
    for (std::size_t k = 0; k < 4; ++k) {
      const std::size_t i = k * 16;
      const __m512 n0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i), vinv), _mm512_loadu_ps(weight + i));
      const __m512 n1 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + 64 + i), vinv), _mm512_loadu_ps(weight + 64 + i));
      const __m512 c = _mm512_loadu_ps(cos_row + i);
      const __m512 s = _mm512_loadu_ps(sin_row + i);
      v0[k] = _mm512_fmsub_ps(n0, c, _mm512_mul_ps(n1, s));
      v1[k] = _mm512_fmadd_ps(n1, c, _mm512_mul_ps(n0, s));
    }
  } else {
    __m512 r0[4], r1[4];
    __m512 sq0 = _mm512_setzero_ps();
    __m512 sq1 = _mm512_setzero_ps();
    for (std::size_t k = 0; k < 4; ++k) {
      const std::size_t i = k * 16;
      const __m512 x0 = _mm512_loadu_ps(x + i);
      const __m512 x1 = _mm512_loadu_ps(x + 64 + i);
      const __m512 c = _mm512_loadu_ps(cos_row + i);
      const __m512 s = _mm512_loadu_ps(sin_row + i);
      r0[k] = _mm512_fmsub_ps(x0, c, _mm512_mul_ps(x1, s));
      r1[k] = _mm512_fmadd_ps(x1, c, _mm512_mul_ps(x0, s));
      sq0 = _mm512_fmadd_ps(r0[k], r0[k], sq0);
      sq1 = _mm512_fmadd_ps(r1[k], r1[k], sq1);
    }
    const __m512 vinv = _mm512_set1_ps(1.0f / std::sqrt(hsum512Ps(_mm512_add_ps(sq0, sq1)) * (1.0f / 128.0f) + eps));
    for (std::size_t k = 0; k < 4; ++k) {
      const std::size_t i = k * 16;
      v0[k] = _mm512_mul_ps(_mm512_mul_ps(r0[k], vinv), _mm512_loadu_ps(weight + i));
      v1[k] = _mm512_mul_ps(_mm512_mul_ps(r1[k], vinv), _mm512_loadu_ps(weight + 64 + i));
    }
  }
  const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
  __m512 vmax = _mm512_setzero_ps();
  for (std::size_t k = 0; k < 4; ++k) {
    vmax = _mm512_max_ps(vmax, _mm512_max_ps(_mm512_and_ps(v0[k], abs_mask), _mm512_and_ps(v1[k], abs_mask)));
  }
  const __m256 m8 = _mm256_max_ps(_mm512_castps512_ps256(vmax), _mm512_extractf32x8_ps(vmax, 1));
  __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(m8), _mm256_extractf128_ps(m8, 1));
  m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
  m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
  const float mx = _mm_cvtss_f32(m4);
  const float scale = mx > 0.0f ? (mx / 127.0f) : 1.0f;
  const __m128i sc_h = _mm_cvtps_ph(_mm_set_ss(scale), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  dst_scale_f16 = static_cast<std::uint16_t>(_mm_extract_epi16(sc_h, 0));
  const float eff_scale = _mm_cvtss_f32(_mm_cvtph_ps(sc_h));
  const float inv = eff_scale > 0.0f ? (1.0f / eff_scale) : 0.0f;
  const __m512 vinv_q = _mm512_set1_ps(inv);
  const __m512 vmin = _mm512_set1_ps(-127.0f);
  const __m512 vmax_q = _mm512_set1_ps(127.0f);
  for (std::size_t k = 0; k < 4; ++k) {
    __m512 qf0 = _mm512_roundscale_ps(_mm512_max_ps(vmin, _mm512_min_ps(vmax_q, _mm512_mul_ps(v0[k], vinv_q))),
                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 qf1 = _mm512_roundscale_ps(_mm512_max_ps(vmin, _mm512_min_ps(vmax_q, _mm512_mul_ps(v1[k], vinv_q))),
                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_i8 + k * 16), _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(qf0)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_i8 + 64 + k * 16), _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(qf1)));
  }
}

inline void quantizeVec128ToI8Avx512(const float* src, std::int8_t* dst, std::uint16_t& dst_scale_f16) noexcept {
  const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
  __m512 x[8];
  __m512 vmax = _mm512_setzero_ps();
  for (std::size_t k = 0; k < 8; ++k) {
    x[k] = _mm512_loadu_ps(src + k * 16);
    vmax = _mm512_max_ps(vmax, _mm512_and_ps(x[k], abs_mask));
  }
  const __m256 m8 = _mm256_max_ps(_mm512_castps512_ps256(vmax), _mm512_extractf32x8_ps(vmax, 1));
  __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(m8), _mm256_extractf128_ps(m8, 1));
  m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
  m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
  const float mx = _mm_cvtss_f32(m4);
  const float scale = mx > 0.0f ? (mx / 127.0f) : 1.0f;
  const __m128i sc_h = _mm_cvtps_ph(_mm_set_ss(scale), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  dst_scale_f16 = static_cast<std::uint16_t>(_mm_extract_epi16(sc_h, 0));
  const float eff_scale = _mm_cvtss_f32(_mm_cvtph_ps(sc_h));
  const float inv = eff_scale > 0.0f ? (1.0f / eff_scale) : 0.0f;
  const __m512 vinv = _mm512_set1_ps(inv);
  const __m512 vmin = _mm512_set1_ps(-127.0f);
  const __m512 vmax_q = _mm512_set1_ps(127.0f);
  for (std::size_t k = 0; k < 8; ++k) {
    const __m512 qf = _mm512_roundscale_ps(_mm512_max_ps(vmin, _mm512_min_ps(vmax_q, _mm512_mul_ps(x[k], vinv))),
                                            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + k * 16), _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(qf)));
  }
}

}  // namespace

void quantizeRowBlock64EvenOddAvx512(
    const float* x,
    std::size_t H,
    std::int8_t* x_q_eo,
    float* x_scales,
    std::int32_t* x_sums8) noexcept {
  const std::size_t nb = H / 64;
  const __m512i eight8 = _mm512_set1_epi8(8);
  const __m512i perm_eo = loadPermEo64();
  for (std::size_t b = 0; b < nb; ++b) {
    const float* xb = x + b * 64;
    __m512i q64;
    quantizeBlock64ToVec(
        _mm512_loadu_ps(xb + 0), _mm512_loadu_ps(xb + 16),
        _mm512_loadu_ps(xb + 32), _mm512_loadu_ps(xb + 48),
        x_scales[b], q64);
    x_sums8[b] = hsum512Epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), eight8, q64));
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(x_q_eo + b * 64), _mm512_permutexvar_epi8(perm_eo, q64));
  }
}

void quantizeRowBlock64Mod4Avx512(
    const float* x,
    std::size_t H,
    std::int8_t* x_q_m4,
    float* x_scales,
    std::int32_t* x_sums2) noexcept {
  const std::size_t nb = H / 64;
  const __m512i two8 = _mm512_set1_epi8(2);
  const __m512i perm_m4 = loadPermMod4_64();
  for (std::size_t b = 0; b < nb; ++b) {
    const float* xb = x + b * 64;
    __m512i q64;
    quantizeBlock64ToVec(
        _mm512_loadu_ps(xb + 0), _mm512_loadu_ps(xb + 16),
        _mm512_loadu_ps(xb + 32), _mm512_loadu_ps(xb + 48),
        x_scales[b], q64);
    x_sums2[b] = hsum512Epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), two8, q64));
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(x_q_m4 + b * 64), _mm512_permutexvar_epi8(perm_m4, q64));
  }
}

void ropeQkNormToken128Avx512(
    const float* qkv,
    const float* cos_row,
    const float* sin_row,
    const float* q_w,
    const float* k_w,
    std::size_t num_q_heads,
    std::size_t num_kv_heads,
    float eps,
    float* q_out,
    float* k_out,
    float* v_out,
    bool qk_norm_before_rope) noexcept {
  const std::size_t q_dim = num_q_heads * 128;
  const std::size_t kv_dim = num_kv_heads * 128;
  for (std::size_t h = 0; h < num_q_heads; ++h) {
    ropeNormSingleHead128Avx512(qkv + h * 128, cos_row, sin_row, q_w, eps, q_out + h * 128, qk_norm_before_rope);
  }
  const float* k_in = qkv + q_dim;
  for (std::size_t h = 0; h < num_kv_heads; ++h) {
    ropeNormSingleHead128Avx512(k_in + h * 128, cos_row, sin_row, k_w, eps, k_out + h * 128, qk_norm_before_rope);
  }
  std::memcpy(v_out, qkv + q_dim + kv_dim, kv_dim * sizeof(float));
}

void ropeQkNormWriteKvF16Token128Avx512(
    const float* qkv,
    const float* cos_row,
    const float* sin_row,
    const float* q_w,
    const float* k_w,
    std::size_t num_q_heads,
    std::size_t num_kv_heads,
    float eps,
    float* q_out,
    std::uint16_t* k_cache_base,
    std::uint16_t* v_cache_base,
    std::size_t kv_head_stride,
    std::size_t kv_wpos,
    bool qk_norm_before_rope) noexcept {
  const std::size_t q_dim = num_q_heads * 128;
  const std::size_t kv_dim = num_kv_heads * 128;
  for (std::size_t h = 0; h < num_q_heads; ++h) {
    ropeNormSingleHead128Avx512(qkv + h * 128, cos_row, sin_row, q_w, eps, q_out + h * 128, qk_norm_before_rope);
  }
  const float* k_in = qkv + q_dim;
  const float* v_in = qkv + q_dim + kv_dim;
  alignas(64) float k_tmp[128];
  for (std::size_t h = 0; h < num_kv_heads; ++h) {
    ropeNormSingleHead128Avx512(k_in + h * 128, cos_row, sin_row, k_w, eps, k_tmp, qk_norm_before_rope);
    const std::size_t cache_off = (h * kv_head_stride + kv_wpos) * 128;
    f32ToF16VecAvx512(k_tmp, k_cache_base + cache_off, 128);
    f32ToF16VecAvx512(v_in + h * 128, v_cache_base + cache_off, 128);
  }
}

void ropeQkNormWriteKvI8Token128Avx512(
    const float* qkv,
    const float* cos_row,
    const float* sin_row,
    const float* q_w,
    const float* k_w,
    std::size_t num_q_heads,
    std::size_t num_kv_heads,
    float eps,
    float* q_out,
    std::int8_t* k_cache_base,
    std::uint16_t* k_scale_base,
    std::int8_t* v_cache_base,
    std::uint16_t* v_scale_base,
    std::size_t kv_head_stride,
    std::size_t kv_wpos,
    bool qk_norm_before_rope) noexcept {
  const std::size_t q_dim = num_q_heads * 128;
  const std::size_t kv_dim = num_kv_heads * 128;
  for (std::size_t h = 0; h < num_q_heads; ++h) {
    ropeNormSingleHead128Avx512(qkv + h * 128, cos_row, sin_row, q_w, eps, q_out + h * 128, qk_norm_before_rope);
  }
  const float* k_in = qkv + q_dim;
  const float* v_in = qkv + q_dim + kv_dim;
  for (std::size_t h = 0; h < num_kv_heads; ++h) {
    const std::size_t scale_off = h * kv_head_stride + kv_wpos;
    const std::size_t cache_off = scale_off * 128;
    ropeNormSingleHead128WriteI8Avx512(
        k_in + h * 128, cos_row, sin_row, k_w, eps,
        k_cache_base + cache_off, k_scale_base[scale_off], qk_norm_before_rope);
    quantizeVec128ToI8Avx512(v_in + h * 128, v_cache_base + cache_off, v_scale_base[scale_off]);
  }
}

void swigluRowAvx512(
    const float* gate,
    const float* up,
    std::size_t inter,
    float* out) noexcept {
  const __m512 one = _mm512_set1_ps(1.0f);
  const __m512 neg_zero = _mm512_set1_ps(-0.0f);
  std::size_t i = 0;
  for (; i + 16 <= inter; i += 16) {
    const __m512 g = _mm512_loadu_ps(gate + i);
    const __m512 u = _mm512_loadu_ps(up + i);
    const __m512 neg_g = _mm512_castsi512_ps(_mm512_xor_epi32(_mm512_castps_si512(g), _mm512_castps_si512(neg_zero)));
    const __m512 denom = _mm512_add_ps(one, fastExp512(neg_g));
    _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_div_ps(g, denom), u));
  }
  for (; i < inter; ++i) {
    const float g = gate[i];
    out[i] = (g / (1.0f + std::exp(-g))) * up[i];
  }
}

void swigluQuantizeBlock64EvenOddAvx512(
    const float* gate,
    const float* up,
    std::size_t inter,
    std::int8_t* x_q_eo,
    float* x_scales,
    std::int32_t* x_sums8) noexcept {
  const std::size_t nb = inter / 64;
  const __m512 one = _mm512_set1_ps(1.0f);
  const __m512i neg_zero_i = _mm512_set1_epi32(static_cast<int>(0x80000000u));
  const __m512i eight8 = _mm512_set1_epi8(8);
  const __m512i perm_eo = loadPermEo64();
  for (std::size_t b = 0; b < nb; ++b) {
    const float* gb = gate + b * 64;
    const float* ub = up + b * 64;
    __m512 v[4];
    for (std::size_t k = 0; k < 4; ++k) {
      const __m512 g = _mm512_loadu_ps(gb + k * 16);
      const __m512 u = _mm512_loadu_ps(ub + k * 16);
      const __m512 neg_g = _mm512_castsi512_ps(_mm512_xor_epi32(_mm512_castps_si512(g), neg_zero_i));
      const __m512 denom = _mm512_add_ps(one, fastExp512(neg_g));
      v[k] = _mm512_mul_ps(_mm512_div_ps(g, denom), u);
    }
    __m512i q64;
    quantizeBlock64ToVec(v[0], v[1], v[2], v[3], x_scales[b], q64);
    x_sums8[b] = hsum512Epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), eight8, q64));
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(x_q_eo + b * 64), _mm512_permutexvar_epi8(perm_eo, q64));
  }
}

void swigluQuantizeBlock64Mod4Avx512(
    const float* gate,
    const float* up,
    std::size_t inter,
    std::int8_t* x_q_m4,
    float* x_scales,
    std::int32_t* x_sums2) noexcept {
  const std::size_t nb = inter / 64;
  const __m512 one = _mm512_set1_ps(1.0f);
  const __m512i neg_zero_i = _mm512_set1_epi32(static_cast<int>(0x80000000u));
  const __m512i two8 = _mm512_set1_epi8(2);
  const __m512i perm_m4 = loadPermMod4_64();
  for (std::size_t b = 0; b < nb; ++b) {
    const float* gb = gate + b * 64;
    const float* ub = up + b * 64;
    __m512 v[4];
    for (std::size_t k = 0; k < 4; ++k) {
      const __m512 g = _mm512_loadu_ps(gb + k * 16);
      const __m512 u = _mm512_loadu_ps(ub + k * 16);
      const __m512 neg_g = _mm512_castsi512_ps(_mm512_xor_epi32(_mm512_castps_si512(g), neg_zero_i));
      const __m512 denom = _mm512_add_ps(one, fastExp512(neg_g));
      v[k] = _mm512_mul_ps(_mm512_div_ps(g, denom), u);
    }
    __m512i q64;
    quantizeBlock64ToVec(v[0], v[1], v[2], v[3], x_scales[b], q64);
    x_sums2[b] = hsum512Epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), two8, q64));
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(x_q_m4 + b * 64), _mm512_permutexvar_epi8(perm_m4, q64));
  }
}

void rmsNormRowAvx512(
    const float* x,
    const float* w,
    std::size_t H,
    float eps,
    float* out) noexcept {
  __m512 sq0 = _mm512_setzero_ps();
  __m512 sq1 = _mm512_setzero_ps();
  std::size_t i = 0;
  for (; i + 32 <= H; i += 32) {
    const __m512 v0 = _mm512_loadu_ps(x + i);
    const __m512 v1 = _mm512_loadu_ps(x + i + 16);
    sq0 = _mm512_fmadd_ps(v0, v0, sq0);
    sq1 = _mm512_fmadd_ps(v1, v1, sq1);
  }
  __m512 sq = _mm512_add_ps(sq0, sq1);
  for (; i + 16 <= H; i += 16) {
    const __m512 v = _mm512_loadu_ps(x + i);
    sq = _mm512_fmadd_ps(v, v, sq);
  }
  float sum_sq = hsum512Ps(sq);
  for (; i < H; ++i) sum_sq += x[i] * x[i];
  const float inv = 1.0f / std::sqrt(sum_sq / static_cast<float>(H) + eps);
  const __m512 vinv = _mm512_set1_ps(inv);
  i = 0;
  for (; i + 32 <= H; i += 32) {
    _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i), vinv), _mm512_loadu_ps(w + i)));
    _mm512_storeu_ps(out + i + 16, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i + 16), vinv), _mm512_loadu_ps(w + i + 16)));
  }
  for (; i + 16 <= H; i += 16) {
    _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i), vinv), _mm512_loadu_ps(w + i)));
  }
  for (; i < H; ++i) out[i] = x[i] * inv * w[i];
}

void skipRmsNormRowAvx512(
    float* residual,
    const float* branch_out,
    const float* w,
    std::size_t H,
    float eps,
    float* normed_out) noexcept {
  __m512 sq0 = _mm512_setzero_ps();
  __m512 sq1 = _mm512_setzero_ps();
  std::size_t i = 0;
  for (; i + 32 <= H; i += 32) {
    const __m512 s0 = _mm512_add_ps(_mm512_loadu_ps(residual + i), _mm512_loadu_ps(branch_out + i));
    const __m512 s1 = _mm512_add_ps(_mm512_loadu_ps(residual + i + 16), _mm512_loadu_ps(branch_out + i + 16));
    _mm512_storeu_ps(residual + i, s0);
    _mm512_storeu_ps(residual + i + 16, s1);
    sq0 = _mm512_fmadd_ps(s0, s0, sq0);
    sq1 = _mm512_fmadd_ps(s1, s1, sq1);
  }
  __m512 sq = _mm512_add_ps(sq0, sq1);
  for (; i + 16 <= H; i += 16) {
    const __m512 s = _mm512_add_ps(_mm512_loadu_ps(residual + i), _mm512_loadu_ps(branch_out + i));
    _mm512_storeu_ps(residual + i, s);
    sq = _mm512_fmadd_ps(s, s, sq);
  }
  float sum_sq = hsum512Ps(sq);
  for (; i < H; ++i) {
    const float s = residual[i] + branch_out[i];
    residual[i] = s;
    sum_sq += s * s;
  }
  const float inv = 1.0f / std::sqrt(sum_sq / static_cast<float>(H) + eps);
  const __m512 vinv = _mm512_set1_ps(inv);
  i = 0;
  for (; i + 32 <= H; i += 32) {
    _mm512_storeu_ps(normed_out + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(residual + i), vinv), _mm512_loadu_ps(w + i)));
    _mm512_storeu_ps(normed_out + i + 16, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(residual + i + 16), vinv), _mm512_loadu_ps(w + i + 16)));
  }
  for (; i + 16 <= H; i += 16) {
    _mm512_storeu_ps(normed_out + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(residual + i), vinv), _mm512_loadu_ps(w + i)));
  }
  for (; i < H; ++i) normed_out[i] = residual[i] * inv * w[i];
}

void skipRmsNormQuantizeBlock64EvenOddAvx512(
    float* residual,
    const float* branch_out,
    const float* w,
    std::size_t H,
    float eps,
    float* normed_out,
    std::int8_t* x_q_eo,
    float* x_scales,
    std::int32_t* x_sums8) noexcept {
  __m512 sq0 = _mm512_setzero_ps();
  __m512 sq1 = _mm512_setzero_ps();
  std::size_t i = 0;
  for (; i + 32 <= H; i += 32) {
    const __m512 s0 = _mm512_add_ps(_mm512_loadu_ps(residual + i), _mm512_loadu_ps(branch_out + i));
    const __m512 s1 = _mm512_add_ps(_mm512_loadu_ps(residual + i + 16), _mm512_loadu_ps(branch_out + i + 16));
    _mm512_storeu_ps(residual + i, s0);
    _mm512_storeu_ps(residual + i + 16, s1);
    sq0 = _mm512_fmadd_ps(s0, s0, sq0);
    sq1 = _mm512_fmadd_ps(s1, s1, sq1);
  }
  __m512 sq = _mm512_add_ps(sq0, sq1);
  for (; i + 16 <= H; i += 16) {
    const __m512 s = _mm512_add_ps(_mm512_loadu_ps(residual + i), _mm512_loadu_ps(branch_out + i));
    _mm512_storeu_ps(residual + i, s);
    sq = _mm512_fmadd_ps(s, s, sq);
  }
  float sum_sq = hsum512Ps(sq);
  for (; i < H; ++i) {
    const float s = residual[i] + branch_out[i];
    residual[i] = s;
    sum_sq += s * s;
  }
  const float inv = 1.0f / std::sqrt(sum_sq / static_cast<float>(H) + eps);
  const __m512 vinv = _mm512_set1_ps(inv);
  const __m512i eight8 = _mm512_set1_epi8(8);
  const __m512i perm_eo = loadPermEo64();
  const std::size_t nb = H / 64;
  for (std::size_t b = 0; b < nb; ++b) {
    const std::size_t off = b * 64;
    __m512 n[4];
    for (std::size_t k = 0; k < 4; ++k) {
      const std::size_t j = off + k * 16;
      n[k] = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(residual + j), vinv), _mm512_loadu_ps(w + j));
      _mm512_storeu_ps(normed_out + j, n[k]);
    }
    __m512i q64;
    quantizeBlock64ToVec(n[0], n[1], n[2], n[3], x_scales[b], q64);
    x_sums8[b] = hsum512Epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), eight8, q64));
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(x_q_eo + off), _mm512_permutexvar_epi8(perm_eo, q64));
  }
}

void skipRmsNormQuantizeBlock64Mod4Avx512(
    float* residual,
    const float* branch_out,
    const float* w,
    std::size_t H,
    float eps,
    float* normed_out,
    std::int8_t* x_q_m4,
    float* x_scales,
    std::int32_t* x_sums2) noexcept {
  __m512 sq0 = _mm512_setzero_ps();
  __m512 sq1 = _mm512_setzero_ps();
  std::size_t i = 0;
  for (; i + 32 <= H; i += 32) {
    const __m512 s0 = _mm512_add_ps(_mm512_loadu_ps(residual + i), _mm512_loadu_ps(branch_out + i));
    const __m512 s1 = _mm512_add_ps(_mm512_loadu_ps(residual + i + 16), _mm512_loadu_ps(branch_out + i + 16));
    _mm512_storeu_ps(residual + i, s0);
    _mm512_storeu_ps(residual + i + 16, s1);
    sq0 = _mm512_fmadd_ps(s0, s0, sq0);
    sq1 = _mm512_fmadd_ps(s1, s1, sq1);
  }
  __m512 sq = _mm512_add_ps(sq0, sq1);
  for (; i + 16 <= H; i += 16) {
    const __m512 s = _mm512_add_ps(_mm512_loadu_ps(residual + i), _mm512_loadu_ps(branch_out + i));
    _mm512_storeu_ps(residual + i, s);
    sq = _mm512_fmadd_ps(s, s, sq);
  }
  float sum_sq = hsum512Ps(sq);
  for (; i < H; ++i) {
    const float s = residual[i] + branch_out[i];
    residual[i] = s;
    sum_sq += s * s;
  }
  const float inv = 1.0f / std::sqrt(sum_sq / static_cast<float>(H) + eps);
  const __m512 vinv = _mm512_set1_ps(inv);
  const __m512i two8 = _mm512_set1_epi8(2);
  const __m512i perm_m4 = loadPermMod4_64();
  const std::size_t nb = H / 64;
  for (std::size_t b = 0; b < nb; ++b) {
    const std::size_t off = b * 64;
    __m512 n[4];
    for (std::size_t k = 0; k < 4; ++k) {
      const std::size_t j = off + k * 16;
      n[k] = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(residual + j), vinv), _mm512_loadu_ps(w + j));
      _mm512_storeu_ps(normed_out + j, n[k]);
    }
    __m512i q64;
    quantizeBlock64ToVec(n[0], n[1], n[2], n[3], x_scales[b], q64);
    x_sums2[b] = hsum512Epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), two8, q64));
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(x_q_m4 + off), _mm512_permutexvar_epi8(perm_m4, q64));
  }
}

void f32ToF16VecAvx512(const float* src, std::uint16_t* dst, std::size_t n) noexcept {
  std::size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    _mm256_storeu_si256(
        reinterpret_cast<__m256i*>(dst + i),
        _mm512_cvtps_ph(_mm512_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  }
  for (; i + 8 <= n; i += 8) {
    _mm_storeu_si128(
        reinterpret_cast<__m128i*>(dst + i),
        _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  }
  for (; i < n; ++i) {
    const __m128i h = _mm_cvtps_ph(_mm_set_ss(src[i]), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    dst[i] = static_cast<std::uint16_t>(_mm_extract_epi16(h, 0));
  }
}

float dotF32Avx512(const float* a, const float* b, std::size_t n) noexcept {
  __m512 s0 = _mm512_setzero_ps();
  __m512 s1 = _mm512_setzero_ps();
  std::size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
    s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
  }
  __m512 sum = _mm512_add_ps(s0, s1);
  for (; i + 16 <= n; i += 16) {
    sum = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), sum);
  }
  float res = hsum512Ps(sum);
  for (; i < n; ++i) res += a[i] * b[i];
  return res;
}

void vecAccumScaledAvx512(float* dst, const float* src, float w, std::size_t n) noexcept {
  const __m512 vw = _mm512_set1_ps(w);
  std::size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    _mm512_storeu_ps(dst + i, _mm512_fmadd_ps(vw, _mm512_loadu_ps(src + i), _mm512_loadu_ps(dst + i)));
    _mm512_storeu_ps(dst + i + 16, _mm512_fmadd_ps(vw, _mm512_loadu_ps(src + i + 16), _mm512_loadu_ps(dst + i + 16)));
  }
  for (; i + 16 <= n; i += 16) {
    _mm512_storeu_ps(dst + i, _mm512_fmadd_ps(vw, _mm512_loadu_ps(src + i), _mm512_loadu_ps(dst + i)));
  }
  for (; i < n; ++i) dst[i] += w * src[i];
}

// --- MoE FP32-input Expert Matvec (Q4 & Q2) ---

namespace {

// Unpack raw 32B Q4 block [even, odd nibbles] -> 64 floats in [0..63] order (4 ZMMs).
inline __m512 blockQ4DotF32Avx512(const std::uint8_t* qptr, const float* x) noexcept {
  const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qptr));
  const __m256i mask_lo = _mm256_set1_epi8(0x0F);
  const __m256i e = _mm256_and_si256(p, mask_lo);
  const __m256i o = _mm256_and_si256(_mm256_srli_epi16(p, 4), mask_lo);
  // In-lane unpack: eo_lo lanes hold [0..15] and [32..47]; eo_hi lanes hold [16..31] and [48..63].
  const __m256i eo_lo = _mm256_unpacklo_epi8(e, o);
  const __m256i eo_hi = _mm256_unpackhi_epi8(e, o);
  const __m512i v8 = _mm512_set1_epi32(8);
  const __m512 f0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(eo_lo)), v8));
  const __m512 f1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(eo_hi)), v8));
  const __m512 f2 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(eo_lo, 1)), v8));
  const __m512 f3 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(eo_hi, 1)), v8));
  __m512 acc = _mm512_mul_ps(f0, _mm512_loadu_ps(x + 0));
  acc = _mm512_fmadd_ps(f1, _mm512_loadu_ps(x + 16), acc);
  acc = _mm512_fmadd_ps(f2, _mm512_loadu_ps(x + 32), acc);
  acc = _mm512_fmadd_ps(f3, _mm512_loadu_ps(x + 48), acc);
  return acc;
}

inline __m512 blockQ2DotF32Avx512(const std::uint8_t* qptr, const float* x) noexcept {
  const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qptr));
  const __m128i mask2 = _mm_set1_epi8(0x03);
  const __m128i b0 = _mm_and_si128(p, mask2);
  const __m128i b1 = _mm_and_si128(_mm_srli_epi16(p, 2), mask2);
  const __m128i b2 = _mm_and_si128(_mm_srli_epi16(p, 4), mask2);
  const __m128i b3 = _mm_and_si128(_mm_srli_epi16(p, 6), mask2);
  const __m128i lo01 = _mm_unpacklo_epi8(b0, b1);
  const __m128i hi01 = _mm_unpackhi_epi8(b0, b1);
  const __m128i lo23 = _mm_unpacklo_epi8(b2, b3);
  const __m128i hi23 = _mm_unpackhi_epi8(b2, b3);
  const __m128i q0 = _mm_unpacklo_epi16(lo01, lo23);
  const __m128i q1 = _mm_unpackhi_epi16(lo01, lo23);
  const __m128i q2 = _mm_unpacklo_epi16(hi01, hi23);
  const __m128i q3 = _mm_unpackhi_epi16(hi01, hi23);
  const __m512i v2 = _mm512_set1_epi32(2);
  __m512 acc = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(q0), v2)), _mm512_loadu_ps(x + 0));
  acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(q1), v2)), _mm512_loadu_ps(x + 16), acc);
  acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(q2), v2)), _mm512_loadu_ps(x + 32), acc);
  acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(q3), v2)), _mm512_loadu_ps(x + 48), acc);
  return acc;
}

}  // namespace

void moeExpertMatvecQ4Avx512(
    const float* x,
    const std::uint8_t* qdata,
    const float* scales,
    std::size_t rows,
    std::size_t cols,
    float* out) noexcept {
  const std::size_t nb = cols / 64;
  for (std::size_t r = 0; r < rows; ++r) {
    const std::uint8_t* rq = qdata + r * nb * 32;
    const float* rs = scales + r * nb;
    __m512 vsum = _mm512_setzero_ps();
    for (std::size_t b = 0; b < nb; ++b) {
      vsum = _mm512_fmadd_ps(blockQ4DotF32Avx512(rq + b * 32, x + b * 64), _mm512_set1_ps(rs[b]), vsum);
    }
    out[r] = hsum512Ps(vsum);
  }
}

void moeExpertMatvecQ2Avx512(
    const float* x,
    const std::uint8_t* qdata,
    const float* scales,
    std::size_t rows,
    std::size_t cols,
    float* out) noexcept {
  const std::size_t nb = cols / 64;
  for (std::size_t r = 0; r < rows; ++r) {
    const std::uint8_t* rq = qdata + r * nb * 16;
    const float* rs = scales + r * nb;
    __m512 vsum = _mm512_setzero_ps();
    for (std::size_t b = 0; b < nb; ++b) {
      vsum = _mm512_fmadd_ps(blockQ2DotF32Avx512(rq + b * 16, x + b * 64), _mm512_set1_ps(rs[b]), vsum);
    }
    out[r] = hsum512Ps(vsum);
  }
}

// --- Raw Block64 MatMul (Q4, Q2, Q3) ---

namespace {

inline __m512i unpackQ4BlockTo64(__m256i p, __m512i mask_lo) noexcept {
  const __m512i pp = _mm512_broadcast_i64x4(p);
  const __m512i shifted = _mm512_mask_srli_epi16(pp, __mmask32(0xFFFF0000u), pp, 4);
  // Low 256 bits = even nibbles, high 256 bits = odd nibbles -> matches x_q_eo[0..63].
  return _mm512_and_si512(shifted, mask_lo);
}

inline __m512i unpackQ2BlockTo64(const std::uint8_t* ptr, __m512i sh0246, __m512i mask2) noexcept {
  const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr));
  const __m512i pr = _mm512_broadcast_i32x4(p);
  return _mm512_and_si512(_mm512_srlv_epi32(pr, sh0246), mask2);
}

inline __m512i unpackQ3BlockTo64(const std::uint8_t* ptr, __m512i sh0246, __m512i mask2, __m512i vfour) noexcept {
  const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr));
  const __m512i pr = _mm512_broadcast_i32x4(p);
  const __m512i w_lo = _mm512_and_si512(_mm512_srlv_epi32(pr, sh0246), mask2);
  __mmask64 khi = 0;
  std::memcpy(&khi, ptr + 16, 8);
  return _mm512_mask_add_epi8(w_lo, khi, w_lo, vfour);
}

template <bool Fp16Scales>
MTRAN_AVX512_NOINLINE void matmulQ4Block64RangeAvx512Impl(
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
  const __m512i mask_lo = _mm512_set1_epi8(0x0F);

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
      __m128 acc4 = _mm_setzero_ps();
      for (std::size_t b = 0; b < nb; ++b) {
        if (b + 2 < nb) {
          _mm_prefetch(reinterpret_cast<const char*>(wq0 + (b + 2) * 32), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(wq1 + (b + 2) * 32), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(wq2 + (b + 2) * 32), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(wq3 + (b + 2) * 32), _MM_HINT_T0);
        }
        const __m512i x64 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_eo + b * 64));
        const __m512i d0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpackQ4BlockTo64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq0 + b * 32)), mask_lo), x64);
        const __m512i d1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpackQ4BlockTo64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq1 + b * 32)), mask_lo), x64);
        const __m512i d2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpackQ4BlockTo64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq2 + b * 32)), mask_lo), x64);
        const __m512i d3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpackQ4BlockTo64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq3 + b * 32)), mask_lo), x64);
        const __m128i sum4 = _mm_sub_epi32(hsum4x512Epi32(d0, d1, d2, d3), _mm_set1_epi32(x_sums8[b]));
        const __m128 ws4 = loadScales4_512<Fp16Scales>(w_scales, sb0, sb1, sb2, sb3, b);
        acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4), _mm_mul_ps(ws4, _mm_set1_ps(x_scales[b])), acc4);
      }
      alignas(16) float res[4];
      _mm_store_ps(res, acc4);
      for (std::size_t i = 0; i < 4; ++i) writeOut(0, r + i, res[i]);
    }
    for (; r < row_end; ++r) {
      const std::uint8_t* wq = w_q4 + r * row_qbytes;
      const std::size_t sb = r * nb;
      float acc = 0.0f;
      for (std::size_t b = 0; b < nb; ++b) {
        const __m512i x64 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_eo + b * 64));
        const __m512i w64 = unpackQ4BlockTo64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq + b * 32)), mask_lo);
        const __m512i d = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w64, x64);
        const std::int32_t dot = hsum512Epi32(d) - x_sums8[b];
        acc += static_cast<float>(dot) * (x_scales[b] * readScale512<Fp16Scales>(w_scales, sb + b));
      }
      writeOut(0, r, acc);
    }
    return;
  }

  auto runRowTile = [&](std::size_t r, std::size_t nr) noexcept {
    const std::uint8_t* wq[8];
    std::size_t sb[8];
    for (std::size_t i = 0; i < nr; ++i) {
      wq[i] = w_q4 + (r + i) * row_qbytes;
      sb[i] = (r + i) * nb;
    }
    for (std::size_t m0 = 0; m0 < M; m0 += 16) {
      const std::size_t tile_m = std::min<std::size_t>(16, M - m0);
      alignas(64) float acc_t[8][16] = {};
      for (std::size_t b = 0; b < nb; ++b) {
        alignas(32) float ws_arr[8];
        _mm_store_ps(ws_arr, loadScales4_512<Fp16Scales>(w_scales, sb[0], sb[1], sb[2], sb[3], b));
        if (nr == 8) _mm_store_ps(ws_arr + 4, loadScales4_512<Fp16Scales>(w_scales, sb[4], sb[5], sb[6], sb[7], b));
        std::size_t k = 0;
        for (; k + 4 <= tile_m; k += 4) {
          const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_eo + (m0 + k + 0) * K + b * 64));
          const __m512i x1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_eo + (m0 + k + 1) * K + b * 64));
          const __m512i x2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_eo + (m0 + k + 2) * K + b * 64));
          const __m512i x3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_eo + (m0 + k + 3) * K + b * 64));
          const __m128i xsum4 = _mm_setr_epi32(
              x_sums8[(m0 + k + 0) * nb + b], x_sums8[(m0 + k + 1) * nb + b],
              x_sums8[(m0 + k + 2) * nb + b], x_sums8[(m0 + k + 3) * nb + b]);
          const __m128 xs4 = _mm_setr_ps(
              x_scales[(m0 + k + 0) * nb + b], x_scales[(m0 + k + 1) * nb + b],
              x_scales[(m0 + k + 2) * nb + b], x_scales[(m0 + k + 3) * nb + b]);
          for (std::size_t row = 0; row < nr; ++row) {
            const __m512i w64 = unpackQ4BlockTo64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq[row] + b * 32)), mask_lo);
            const __m512i d0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w64, x0);
            const __m512i d1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w64, x1);
            const __m512i d2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w64, x2);
            const __m512i d3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w64, x3);
            const __m128 s = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4x512Epi32(d0, d1, d2, d3), xsum4));
            _mm_store_ps(&acc_t[row][k], _mm_fmadd_ps(s, _mm_mul_ps(xs4, _mm_set1_ps(ws_arr[row])), _mm_load_ps(&acc_t[row][k])));
          }
        }
        for (; k < tile_m; ++k) {
          const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_eo + (m0 + k) * K + b * 64));
          const std::int32_t xsum = x_sums8[(m0 + k) * nb + b];
          const float xs = x_scales[(m0 + k) * nb + b];
          for (std::size_t row = 0; row < nr; row += 4) {
            const __m512i d0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpackQ4BlockTo64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq[row + 0] + b * 32)), mask_lo), x0);
            const __m512i d1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpackQ4BlockTo64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq[row + 1] + b * 32)), mask_lo), x0);
            const __m512i d2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpackQ4BlockTo64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq[row + 2] + b * 32)), mask_lo), x0);
            const __m512i d3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpackQ4BlockTo64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq[row + 3] + b * 32)), mask_lo), x0);
            const __m128 s = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4x512Epi32(d0, d1, d2, d3), _mm_set1_epi32(xsum)));
            alignas(16) float delta[4];
            _mm_store_ps(delta, _mm_mul_ps(s, _mm_mul_ps(_mm_set1_ps(xs), _mm_load_ps(ws_arr + row))));
            for (std::size_t j = 0; j < 4; ++j) acc_t[row + j][k] += delta[j];
          }
        }
      }
      for (std::size_t row = 0; row < nr; ++row) {
        for (std::size_t k = 0; k < tile_m; ++k) writeOut(m0 + k, r + row, acc_t[row][k]);
      }
    }
  };

  std::size_t r = row_begin;
  for (; r + 8 <= row_end; r += 8) runRowTile(r, 8);
  for (; r + 4 <= row_end; r += 4) runRowTile(r, 4);
  for (; r < row_end; ++r) {
    const std::uint8_t* wq = w_q4 + r * row_qbytes;
    const std::size_t sb = r * nb;
    for (std::size_t m0 = 0; m0 < M; m0 += 16) {
      const std::size_t tile_m = std::min<std::size_t>(16, M - m0);
      alignas(16) float acc_t[16] = {};
      for (std::size_t b = 0; b < nb; ++b) {
        const __m512i w64 = unpackQ4BlockTo64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq + b * 32)), mask_lo);
        const float ws_b = readScale512<Fp16Scales>(w_scales, sb + b);
        const __m128 vws = _mm_set1_ps(ws_b);
        std::size_t k = 0;
        for (; k + 4 <= tile_m; k += 4) {
          const __m512i d0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w64, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_eo + (m0 + k + 0) * K + b * 64)));
          const __m512i d1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w64, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_eo + (m0 + k + 1) * K + b * 64)));
          const __m512i d2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w64, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_eo + (m0 + k + 2) * K + b * 64)));
          const __m512i d3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w64, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_eo + (m0 + k + 3) * K + b * 64)));
          const __m128i xsum4 = _mm_setr_epi32(
              x_sums8[(m0 + k + 0) * nb + b], x_sums8[(m0 + k + 1) * nb + b],
              x_sums8[(m0 + k + 2) * nb + b], x_sums8[(m0 + k + 3) * nb + b]);
          const __m128 xs4 = _mm_setr_ps(
              x_scales[(m0 + k + 0) * nb + b], x_scales[(m0 + k + 1) * nb + b],
              x_scales[(m0 + k + 2) * nb + b], x_scales[(m0 + k + 3) * nb + b]);
          const __m128 s = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4x512Epi32(d0, d1, d2, d3), xsum4));
          _mm_store_ps(&acc_t[k], _mm_fmadd_ps(s, _mm_mul_ps(xs4, vws), _mm_load_ps(&acc_t[k])));
        }
        for (; k < tile_m; ++k) {
          const __m512i d = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w64, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_eo + (m0 + k) * K + b * 64)));
          const std::int32_t dot = hsum512Epi32(d) - x_sums8[(m0 + k) * nb + b];
          acc_t[k] += static_cast<float>(dot) * (x_scales[(m0 + k) * nb + b] * ws_b);
        }
      }
      for (std::size_t k = 0; k < tile_m; ++k) writeOut(m0 + k, r, acc_t[k]);
    }
  }
}

template <bool Fp16Scales, int Bits>
MTRAN_AVX512_NOINLINE void matmulQ2OrQ3Block64RangeAvx512Impl(
    const std::int8_t* x_q_m4,
    const float* x_scales,
    const std::int32_t* x_sums2,
    std::size_t M,
    std::size_t K,
    const std::uint8_t* w_q,
    const void* w_scales,
    const float* bias,
    std::size_t row_begin,
    std::size_t row_end,
    float* out,
    std::size_t out_stride,
    float accum_weight,
    bool accum) noexcept {
  const std::size_t nb = K / 64;
  constexpr std::size_t bpb = (Bits == 3) ? 24 : 16;
  const std::size_t row_qbytes = nb * bpb;
  const __m512i mask2 = _mm512_set1_epi8(0x03);
  const __m512i vfour = _mm512_set1_epi8(0x04);
  const __m512i sh0246 = _mm512_set_epi32(
      6, 6, 6, 6, 4, 4, 4, 4, 2, 2, 2, 2, 0, 0, 0, 0);

  auto unpackBlock = [&](const std::uint8_t* ptr) noexcept -> __m512i {
    if constexpr (Bits == 3) {
      return unpackQ3BlockTo64(ptr, sh0246, mask2, vfour);
    } else {
      return unpackQ2BlockTo64(ptr, sh0246, mask2);
    }
  };
  auto zpSum = [&](std::int32_t s2) noexcept -> std::int32_t {
    if constexpr (Bits == 3) return s2 * 2;
    else return s2;
  };
  auto writeOut = [&](std::size_t m, std::size_t r, float v) noexcept {
    if (bias) v += bias[r];
    float& dst = out[m * out_stride + r];
    if (accum) dst += accum_weight * v;
    else dst = v;
  };

  if (M == 1) {
    std::size_t r = row_begin;
    for (; r + 4 <= row_end; r += 4) {
      const std::uint8_t* wq0 = w_q + (r + 0) * row_qbytes;
      const std::uint8_t* wq1 = w_q + (r + 1) * row_qbytes;
      const std::uint8_t* wq2 = w_q + (r + 2) * row_qbytes;
      const std::uint8_t* wq3 = w_q + (r + 3) * row_qbytes;
      const std::size_t sb0 = (r + 0) * nb;
      const std::size_t sb1 = (r + 1) * nb;
      const std::size_t sb2 = (r + 2) * nb;
      const std::size_t sb3 = (r + 3) * nb;
      __m128 acc4 = _mm_setzero_ps();
      for (std::size_t b = 0; b < nb; ++b) {
        const __m512i x64 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_m4 + b * 64));
        const __m512i d0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpackBlock(wq0 + b * bpb), x64);
        const __m512i d1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpackBlock(wq1 + b * bpb), x64);
        const __m512i d2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpackBlock(wq2 + b * bpb), x64);
        const __m512i d3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpackBlock(wq3 + b * bpb), x64);
        const __m128i sum4 = _mm_sub_epi32(hsum4x512Epi32(d0, d1, d2, d3), _mm_set1_epi32(zpSum(x_sums2[b])));
        const __m128 ws4 = loadScales4_512<Fp16Scales>(w_scales, sb0, sb1, sb2, sb3, b);
        acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4), _mm_mul_ps(ws4, _mm_set1_ps(x_scales[b])), acc4);
      }
      alignas(16) float res[4];
      _mm_store_ps(res, acc4);
      for (std::size_t i = 0; i < 4; ++i) writeOut(0, r + i, res[i]);
    }
    for (; r < row_end; ++r) {
      const std::uint8_t* wq = w_q + r * row_qbytes;
      const std::size_t sb = r * nb;
      float acc = 0.0f;
      for (std::size_t b = 0; b < nb; ++b) {
        const __m512i x64 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_m4 + b * 64));
        const __m512i d = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpackBlock(wq + b * bpb), x64);
        const std::int32_t dot = hsum512Epi32(d) - zpSum(x_sums2[b]);
        acc += static_cast<float>(dot) * (x_scales[b] * readScale512<Fp16Scales>(w_scales, sb + b));
      }
      writeOut(0, r, acc);
    }
    return;
  }

  auto runRowTile = [&](std::size_t r, std::size_t nr) noexcept {
    const std::uint8_t* wq[8];
    std::size_t sb[8];
    for (std::size_t i = 0; i < nr; ++i) {
      wq[i] = w_q + (r + i) * row_qbytes;
      sb[i] = (r + i) * nb;
    }
    for (std::size_t m0 = 0; m0 < M; m0 += 16) {
      const std::size_t tile_m = std::min<std::size_t>(16, M - m0);
      alignas(64) float acc_t[8][16] = {};
      for (std::size_t b = 0; b < nb; ++b) {
        alignas(32) float ws_arr[8];
        _mm_store_ps(ws_arr, loadScales4_512<Fp16Scales>(w_scales, sb[0], sb[1], sb[2], sb[3], b));
        if (nr == 8) _mm_store_ps(ws_arr + 4, loadScales4_512<Fp16Scales>(w_scales, sb[4], sb[5], sb[6], sb[7], b));
        std::size_t k = 0;
        for (; k + 4 <= tile_m; k += 4) {
          const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_m4 + (m0 + k + 0) * K + b * 64));
          const __m512i x1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_m4 + (m0 + k + 1) * K + b * 64));
          const __m512i x2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_m4 + (m0 + k + 2) * K + b * 64));
          const __m512i x3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_m4 + (m0 + k + 3) * K + b * 64));
          const __m128i xsum4 = _mm_setr_epi32(
              zpSum(x_sums2[(m0 + k + 0) * nb + b]), zpSum(x_sums2[(m0 + k + 1) * nb + b]),
              zpSum(x_sums2[(m0 + k + 2) * nb + b]), zpSum(x_sums2[(m0 + k + 3) * nb + b]));
          const __m128 xs4 = _mm_setr_ps(
              x_scales[(m0 + k + 0) * nb + b], x_scales[(m0 + k + 1) * nb + b],
              x_scales[(m0 + k + 2) * nb + b], x_scales[(m0 + k + 3) * nb + b]);
          for (std::size_t row = 0; row < nr; ++row) {
            const __m512i w64 = unpackBlock(wq[row] + b * bpb);
            const __m512i d0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w64, x0);
            const __m512i d1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w64, x1);
            const __m512i d2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w64, x2);
            const __m512i d3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w64, x3);
            const __m128 s = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4x512Epi32(d0, d1, d2, d3), xsum4));
            _mm_store_ps(&acc_t[row][k], _mm_fmadd_ps(s, _mm_mul_ps(xs4, _mm_set1_ps(ws_arr[row])), _mm_load_ps(&acc_t[row][k])));
          }
        }
        for (; k < tile_m; ++k) {
          const __m512i x0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_m4 + (m0 + k) * K + b * 64));
          const std::int32_t xsum = zpSum(x_sums2[(m0 + k) * nb + b]);
          const float xs = x_scales[(m0 + k) * nb + b];
          for (std::size_t row = 0; row < nr; row += 4) {
            const __m512i d0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpackBlock(wq[row + 0] + b * bpb), x0);
            const __m512i d1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpackBlock(wq[row + 1] + b * bpb), x0);
            const __m512i d2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpackBlock(wq[row + 2] + b * bpb), x0);
            const __m512i d3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpackBlock(wq[row + 3] + b * bpb), x0);
            const __m128 s = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4x512Epi32(d0, d1, d2, d3), _mm_set1_epi32(xsum)));
            alignas(16) float delta[4];
            _mm_store_ps(delta, _mm_mul_ps(s, _mm_mul_ps(_mm_set1_ps(xs), _mm_load_ps(ws_arr + row))));
            for (std::size_t j = 0; j < 4; ++j) acc_t[row + j][k] += delta[j];
          }
        }
      }
      for (std::size_t row = 0; row < nr; ++row) {
        for (std::size_t k = 0; k < tile_m; ++k) writeOut(m0 + k, r + row, acc_t[row][k]);
      }
    }
  };

  std::size_t r = row_begin;
  for (; r + 8 <= row_end; r += 8) runRowTile(r, 8);
  for (; r + 4 <= row_end; r += 4) runRowTile(r, 4);
  for (; r < row_end; ++r) {
    const std::uint8_t* wq = w_q + r * row_qbytes;
    const std::size_t sb = r * nb;
    for (std::size_t m0 = 0; m0 < M; m0 += 16) {
      const std::size_t tile_m = std::min<std::size_t>(16, M - m0);
      alignas(16) float acc_t[16] = {};
      for (std::size_t b = 0; b < nb; ++b) {
        const __m512i w64 = unpackBlock(wq + b * bpb);
        const float ws_b = readScale512<Fp16Scales>(w_scales, sb + b);
        const __m128 vws = _mm_set1_ps(ws_b);
        std::size_t k = 0;
        for (; k + 4 <= tile_m; k += 4) {
          const __m512i d0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w64, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_m4 + (m0 + k + 0) * K + b * 64)));
          const __m512i d1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w64, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_m4 + (m0 + k + 1) * K + b * 64)));
          const __m512i d2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w64, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_m4 + (m0 + k + 2) * K + b * 64)));
          const __m512i d3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w64, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_m4 + (m0 + k + 3) * K + b * 64)));
          const __m128i xsum4 = _mm_setr_epi32(
              zpSum(x_sums2[(m0 + k + 0) * nb + b]), zpSum(x_sums2[(m0 + k + 1) * nb + b]),
              zpSum(x_sums2[(m0 + k + 2) * nb + b]), zpSum(x_sums2[(m0 + k + 3) * nb + b]));
          const __m128 xs4 = _mm_setr_ps(
              x_scales[(m0 + k + 0) * nb + b], x_scales[(m0 + k + 1) * nb + b],
              x_scales[(m0 + k + 2) * nb + b], x_scales[(m0 + k + 3) * nb + b]);
          const __m128 s = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4x512Epi32(d0, d1, d2, d3), xsum4));
          _mm_store_ps(&acc_t[k], _mm_fmadd_ps(s, _mm_mul_ps(xs4, vws), _mm_load_ps(&acc_t[k])));
        }
        for (; k < tile_m; ++k) {
          const __m512i d = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w64, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_m4 + (m0 + k) * K + b * 64)));
          const std::int32_t dot = hsum512Epi32(d) - zpSum(x_sums2[(m0 + k) * nb + b]);
          acc_t[k] += static_cast<float>(dot) * (x_scales[(m0 + k) * nb + b] * ws_b);
        }
      }
      for (std::size_t k = 0; k < tile_m; ++k) writeOut(m0 + k, r, acc_t[k]);
    }
  }
}

}  // namespace

void matmulQ4Block64RangeAvx512(
    const std::int8_t* x_q_eo, const float* x_scales, const std::int32_t* x_sums8,
    std::size_t M, std::size_t K, const std::uint8_t* w_q4, const void* w_scales, bool fp16_scales,
    const float* bias, std::size_t row_begin, std::size_t row_end,
    float* out, std::size_t out_stride, float accum_weight, bool accum) noexcept {
  if (fp16_scales) {
    matmulQ4Block64RangeAvx512Impl<true>(x_q_eo, x_scales, x_sums8, M, K, w_q4, w_scales, bias, row_begin, row_end, out, out_stride, accum_weight, accum);
  } else {
    matmulQ4Block64RangeAvx512Impl<false>(x_q_eo, x_scales, x_sums8, M, K, w_q4, w_scales, bias, row_begin, row_end, out, out_stride, accum_weight, accum);
  }
}

void matmulQ2Block64RangeAvx512(
    const std::int8_t* x_q_m4, const float* x_scales, const std::int32_t* x_sums2,
    std::size_t M, std::size_t K, const std::uint8_t* w_q2, const void* w_scales, bool fp16_scales,
    const float* bias, std::size_t row_begin, std::size_t row_end,
    float* out, std::size_t out_stride, float accum_weight, bool accum) noexcept {
  if (fp16_scales) {
    matmulQ2OrQ3Block64RangeAvx512Impl<true, 2>(x_q_m4, x_scales, x_sums2, M, K, w_q2, w_scales, bias, row_begin, row_end, out, out_stride, accum_weight, accum);
  } else {
    matmulQ2OrQ3Block64RangeAvx512Impl<false, 2>(x_q_m4, x_scales, x_sums2, M, K, w_q2, w_scales, bias, row_begin, row_end, out, out_stride, accum_weight, accum);
  }
}

void matmulQ3Block64RangeAvx512(
    const std::int8_t* x_q_m4, const float* x_scales, const std::int32_t* x_sums2,
    std::size_t M, std::size_t K, const std::uint8_t* w_q3, const void* w_scales, bool fp16_scales,
    const float* bias, std::size_t row_begin, std::size_t row_end,
    float* out, std::size_t out_stride, float accum_weight, bool accum) noexcept {
  if (fp16_scales) {
    matmulQ2OrQ3Block64RangeAvx512Impl<true, 3>(x_q_m4, x_scales, x_sums2, M, K, w_q3, w_scales, bias, row_begin, row_end, out, out_stride, accum_weight, accum);
  } else {
    matmulQ2OrQ3Block64RangeAvx512Impl<false, 3>(x_q_m4, x_scales, x_sums2, M, K, w_q3, w_scales, bias, row_begin, row_end, out, out_stride, accum_weight, accum);
  }
}

// --- Packed N16K8 (Q4) / N16K16 (Q2 & Q3) 24-ZMM Register-Tiled L1/L2 Cache-Blocked GEMM ---

namespace {

inline void store16Avx512(
    std::size_t m, std::size_t r, std::size_t row_end, const float* bias,
    float* out, std::size_t out_stride, float accum_weight, bool accum, __m512 val) noexcept {
  if (r + 16 <= row_end) {
    if (bias) val = _mm512_add_ps(val, _mm512_loadu_ps(bias + r));
    float* dst = out + m * out_stride + r;
    if (accum) val = _mm512_fmadd_ps(val, _mm512_set1_ps(accum_weight), _mm512_loadu_ps(dst));
    _mm512_storeu_ps(dst, val);
  } else {
    const std::size_t rem = row_end - r;
    const __mmask16 mask = static_cast<__mmask16>((1u << rem) - 1u);
    if (bias) val = _mm512_add_ps(val, _mm512_maskz_loadu_ps(mask, bias + r));
    float* dst = out + m * out_stride + r;
    if (accum) val = _mm512_fmadd_ps(val, _mm512_set1_ps(accum_weight), _mm512_maskz_loadu_ps(mask, dst));
    _mm512_mask_storeu_ps(dst, mask, val);
  }
}

// 16 rows x Tm tokens register-tiled Q4 N16K8 over block range [b_begin, b_end).
// Uses up to 24 ZMMs for accumulators (Tm <= 12: 12 acc_f + 12 acc_i).
template <std::size_t Tm, bool WriteDirect>
inline void runQ4N16K8Micro(
    const std::int8_t* x_q_eo,
    const float* x_scales,
    const std::int32_t* x_sums8,
    std::size_t K,
    std::size_t nb,
    std::size_t m0,
    std::size_t b_begin,
    std::size_t b_end,
    const std::uint8_t* wp,
    const std::uint16_t* ws,
    float acc_buf[][16],
    std::size_t buf_off,
    std::size_t r,
    std::size_t row_end,
    const float* bias,
    float* out,
    std::size_t out_stride,
    float accum_weight,
    bool accum) noexcept {
  const __m512i mask_lo = _mm512_set1_epi8(0x0F);
  __m512 af[Tm];
  for (std::size_t k = 0; k < Tm; ++k) {
    if constexpr (WriteDirect) af[k] = _mm512_setzero_ps();
    else af[k] = _mm512_load_ps(acc_buf[buf_off + k]);
  }
  for (std::size_t b = b_begin; b < b_end; ++b) {
    const std::uint8_t* p = wp + b * 512;
    if (b + 2 < b_end) {
      _mm_prefetch(reinterpret_cast<const char*>(wp + (b + 2) * 512), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(wp + (b + 2) * 512 + 256), _MM_HINT_T0);
    }
    __m512i ai[Tm];
    for (std::size_t k = 0; k < Tm; ++k) ai[k] = _mm512_setzero_si512();
    for (std::size_t g = 0; g < 8; ++g) {
      const __m512i q = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p + g * 64));
      const __m512i we = _mm512_and_si512(q, mask_lo);
      for (std::size_t k = 0; k < Tm; ++k) {
        std::int32_t ve;
        std::memcpy(&ve, x_q_eo + (m0 + k) * K + b * 64 + g * 4, 4);
        ai[k] = _mm512_dpbusd_epi32(ai[k], we, _mm512_set1_epi32(ve));
      }
      const __m512i wo = _mm512_and_si512(_mm512_srli_epi16(q, 4), mask_lo);
      for (std::size_t k = 0; k < Tm; ++k) {
        std::int32_t vo;
        std::memcpy(&vo, x_q_eo + (m0 + k) * K + b * 64 + 32 + g * 4, 4);
        ai[k] = _mm512_dpbusd_epi32(ai[k], wo, _mm512_set1_epi32(vo));
      }
    }
    const __m512 vws = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws + b * 16)));
    for (std::size_t k = 0; k < Tm; ++k) {
      const __m512i vxsum = _mm512_set1_epi32(x_sums8[(m0 + k) * nb + b]);
      const __m512 vxs = _mm512_set1_ps(x_scales[(m0 + k) * nb + b]);
      const __m512 f = _mm512_cvtepi32_ps(_mm512_sub_epi32(ai[k], vxsum));
      af[k] = _mm512_fmadd_ps(f, _mm512_mul_ps(vws, vxs), af[k]);
    }
  }
  for (std::size_t k = 0; k < Tm; ++k) {
    if constexpr (WriteDirect) store16Avx512(m0 + k, r, row_end, bias, out, out_stride, accum_weight, accum, af[k]);
    else _mm512_store_ps(acc_buf[buf_off + k], af[k]);
  }
}

// 32 rows (2 panels) x Tm tokens (Tm <= 6: 12 acc_f + 12 acc_i = 24 ZMMs) for small/medium M.
template <std::size_t Tm>
inline void runQ4N16K8DualMicro(
    const std::int8_t* x_q_eo,
    const float* x_scales,
    const std::int32_t* x_sums8,
    std::size_t K,
    std::size_t nb,
    std::size_t m0,
    const std::uint8_t* wp0,
    const std::uint8_t* wp1,
    const std::uint16_t* ws0,
    const std::uint16_t* ws1,
    std::size_t r,
    std::size_t row_end,
    const float* bias,
    float* out,
    std::size_t out_stride,
    float accum_weight,
    bool accum) noexcept {
  const __m512i mask_lo = _mm512_set1_epi8(0x0F);
  __m512 af0[Tm], af1[Tm];
  for (std::size_t k = 0; k < Tm; ++k) {
    af0[k] = _mm512_setzero_ps();
    af1[k] = _mm512_setzero_ps();
  }
  for (std::size_t b = 0; b < nb; ++b) {
    const std::uint8_t* p0 = wp0 + b * 512;
    const std::uint8_t* p1 = wp1 + b * 512;
    if (b + 2 < nb) {
      _mm_prefetch(reinterpret_cast<const char*>(wp0 + (b + 2) * 512), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(wp1 + (b + 2) * 512), _MM_HINT_T0);
    }
    __m512i a0[Tm], a1[Tm];
    for (std::size_t k = 0; k < Tm; ++k) {
      a0[k] = _mm512_setzero_si512();
      a1[k] = _mm512_setzero_si512();
    }
    for (std::size_t g = 0; g < 8; ++g) {
      __m512i xve[Tm], xvo[Tm];
      for (std::size_t k = 0; k < Tm; ++k) {
        std::int32_t ve, vo;
        const std::int8_t* xq = x_q_eo + (m0 + k) * K + b * 64 + g * 4;
        std::memcpy(&ve, xq, 4);
        std::memcpy(&vo, xq + 32, 4);
        xve[k] = _mm512_set1_epi32(ve);
        xvo[k] = _mm512_set1_epi32(vo);
      }
      const __m512i q0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + g * 64));
      {
        const __m512i we0 = _mm512_and_si512(q0, mask_lo);
        for (std::size_t k = 0; k < Tm; ++k) a0[k] = _mm512_dpbusd_epi32(a0[k], we0, xve[k]);
        const __m512i wo0 = _mm512_and_si512(_mm512_srli_epi16(q0, 4), mask_lo);
        for (std::size_t k = 0; k < Tm; ++k) a0[k] = _mm512_dpbusd_epi32(a0[k], wo0, xvo[k]);
      }
      const __m512i q1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + g * 64));
      {
        const __m512i we1 = _mm512_and_si512(q1, mask_lo);
        for (std::size_t k = 0; k < Tm; ++k) a1[k] = _mm512_dpbusd_epi32(a1[k], we1, xve[k]);
        const __m512i wo1 = _mm512_and_si512(_mm512_srli_epi16(q1, 4), mask_lo);
        for (std::size_t k = 0; k < Tm; ++k) a1[k] = _mm512_dpbusd_epi32(a1[k], wo1, xvo[k]);
      }
    }
    const __m512 vws0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws0 + b * 16)));
    const __m512 vws1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws1 + b * 16)));
    for (std::size_t k = 0; k < Tm; ++k) {
      const __m512i vxsum = _mm512_set1_epi32(x_sums8[(m0 + k) * nb + b]);
      const __m512 vxs = _mm512_set1_ps(x_scales[(m0 + k) * nb + b]);
      const __m512 f0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(a0[k], vxsum));
      const __m512 f1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(a1[k], vxsum));
      af0[k] = _mm512_fmadd_ps(f0, _mm512_mul_ps(vws0, vxs), af0[k]);
      af1[k] = _mm512_fmadd_ps(f1, _mm512_mul_ps(vws1, vxs), af1[k]);
    }
  }
  for (std::size_t k = 0; k < Tm; ++k) {
    store16Avx512(m0 + k, r + 0, row_end, bias, out, out_stride, accum_weight, accum, af0[k]);
    store16Avx512(m0 + k, r + 16, row_end, bias, out, out_stride, accum_weight, accum, af1[k]);
  }
}

template <std::size_t Tm, bool WriteDirect, int Bits>
inline void runQ2OrQ3N16K16Micro(
    const std::int8_t* x_q_m4,
    const float* x_scales,
    const std::int32_t* x_sums2,
    std::size_t K,
    std::size_t nb,
    std::size_t m0,
    std::size_t b_begin,
    std::size_t b_end,
    const std::uint8_t* wp,
    const std::uint16_t* ws,
    float acc_buf[][16],
    std::size_t buf_off,
    std::size_t r,
    std::size_t row_end,
    const float* bias,
    float* out,
    std::size_t out_stride,
    float accum_weight,
    bool accum) noexcept {
  constexpr std::size_t blk_bytes = (Bits == 3) ? 384 : 256;
  const __m512i mask2 = _mm512_set1_epi8(0x03);
  const __m512i vfour = _mm512_set1_epi8(0x04);
  __m512 af[Tm];
  for (std::size_t k = 0; k < Tm; ++k) {
    if constexpr (WriteDirect) af[k] = _mm512_setzero_ps();
    else af[k] = _mm512_load_ps(acc_buf[buf_off + k]);
  }
  for (std::size_t b = b_begin; b < b_end; ++b) {
    const std::uint8_t* p = wp + b * blk_bytes;
    if (b + 2 < b_end) {
      _mm_prefetch(reinterpret_cast<const char*>(wp + (b + 2) * blk_bytes), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(wp + (b + 2) * blk_bytes + 192), _MM_HINT_T0);
    }
    __m512i ai[Tm];
    for (std::size_t k = 0; k < Tm; ++k) ai[k] = _mm512_setzero_si512();
    const std::uint8_t* hi_ptr = p + 256;
    for (std::size_t g = 0; g < 4; ++g) {
      const __m512i q = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p + g * 64));
      for (std::size_t lane = 0; lane < 4; ++lane) {
        __m512i w = (lane == 0)
            ? _mm512_and_si512(q, mask2)
            : _mm512_and_si512(_mm512_srli_epi16(q, static_cast<int>(lane * 2)), mask2);
        if constexpr (Bits == 3) {
          __mmask64 km = 0;
          std::memcpy(&km, hi_ptr + g * 32 + lane * 8, 8);
          w = _mm512_mask_add_epi8(w, km, w, vfour);
        }
        for (std::size_t k = 0; k < Tm; ++k) {
          std::int32_t vx;
          std::memcpy(&vx, x_q_m4 + (m0 + k) * K + b * 64 + lane * 16 + g * 4, 4);
          ai[k] = _mm512_dpbusd_epi32(ai[k], w, _mm512_set1_epi32(vx));
        }
      }
    }
    const __m512 vws = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws + b * 16)));
    for (std::size_t k = 0; k < Tm; ++k) {
      __m512i vxsum = _mm512_set1_epi32(x_sums2[(m0 + k) * nb + b]);
      if constexpr (Bits == 3) vxsum = _mm512_slli_epi32(vxsum, 1);
      const __m512 vxs = _mm512_set1_ps(x_scales[(m0 + k) * nb + b]);
      const __m512 f = _mm512_cvtepi32_ps(_mm512_sub_epi32(ai[k], vxsum));
      af[k] = _mm512_fmadd_ps(f, _mm512_mul_ps(vws, vxs), af[k]);
    }
  }
  for (std::size_t k = 0; k < Tm; ++k) {
    if constexpr (WriteDirect) store16Avx512(m0 + k, r, row_end, bias, out, out_stride, accum_weight, accum, af[k]);
    else _mm512_store_ps(acc_buf[buf_off + k], af[k]);
  }
}

template <std::size_t Tm, int Bits>
inline void runQ2OrQ3N16K16DualMicro(
    const std::int8_t* x_q_m4,
    const float* x_scales,
    const std::int32_t* x_sums2,
    std::size_t K,
    std::size_t nb,
    std::size_t m0,
    const std::uint8_t* wp0,
    const std::uint8_t* wp1,
    const std::uint16_t* ws0,
    const std::uint16_t* ws1,
    std::size_t r,
    std::size_t row_end,
    const float* bias,
    float* out,
    std::size_t out_stride,
    float accum_weight,
    bool accum) noexcept {
  constexpr std::size_t blk_bytes = (Bits == 3) ? 384 : 256;
  const __m512i mask2 = _mm512_set1_epi8(0x03);
  const __m512i vfour = _mm512_set1_epi8(0x04);
  __m512 af0[Tm], af1[Tm];
  for (std::size_t k = 0; k < Tm; ++k) {
    af0[k] = _mm512_setzero_ps();
    af1[k] = _mm512_setzero_ps();
  }
  for (std::size_t b = 0; b < nb; ++b) {
    const std::uint8_t* p0 = wp0 + b * blk_bytes;
    const std::uint8_t* p1 = wp1 + b * blk_bytes;
    if (b + 2 < nb) {
      _mm_prefetch(reinterpret_cast<const char*>(wp0 + (b + 2) * blk_bytes), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(wp1 + (b + 2) * blk_bytes), _MM_HINT_T0);
    }
    __m512i a0[Tm], a1[Tm];
    for (std::size_t k = 0; k < Tm; ++k) {
      a0[k] = _mm512_setzero_si512();
      a1[k] = _mm512_setzero_si512();
    }
    const std::uint8_t* hi0 = p0 + 256;
    const std::uint8_t* hi1 = p1 + 256;
    for (std::size_t g = 0; g < 4; ++g) {
      const __m512i q0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + g * 64));
      const __m512i q1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + g * 64));
      for (std::size_t lane = 0; lane < 4; ++lane) {
        __m512i w0 = (lane == 0)
            ? _mm512_and_si512(q0, mask2)
            : _mm512_and_si512(_mm512_srli_epi16(q0, static_cast<int>(lane * 2)), mask2);
        __m512i w1 = (lane == 0)
            ? _mm512_and_si512(q1, mask2)
            : _mm512_and_si512(_mm512_srli_epi16(q1, static_cast<int>(lane * 2)), mask2);
        if constexpr (Bits == 3) {
          __mmask64 km0 = 0, km1 = 0;
          std::memcpy(&km0, hi0 + g * 32 + lane * 8, 8);
          std::memcpy(&km1, hi1 + g * 32 + lane * 8, 8);
          w0 = _mm512_mask_add_epi8(w0, km0, w0, vfour);
          w1 = _mm512_mask_add_epi8(w1, km1, w1, vfour);
        }
        for (std::size_t k = 0; k < Tm; ++k) {
          std::int32_t vx;
          std::memcpy(&vx, x_q_m4 + (m0 + k) * K + b * 64 + lane * 16 + g * 4, 4);
          const __m512i xvb = _mm512_set1_epi32(vx);
          a0[k] = _mm512_dpbusd_epi32(a0[k], w0, xvb);
          a1[k] = _mm512_dpbusd_epi32(a1[k], w1, xvb);
        }
      }
    }
    const __m512 vws0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws0 + b * 16)));
    const __m512 vws1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws1 + b * 16)));
    for (std::size_t k = 0; k < Tm; ++k) {
      __m512i vxsum = _mm512_set1_epi32(x_sums2[(m0 + k) * nb + b]);
      if constexpr (Bits == 3) vxsum = _mm512_slli_epi32(vxsum, 1);
      const __m512 vxs = _mm512_set1_ps(x_scales[(m0 + k) * nb + b]);
      const __m512 f0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(a0[k], vxsum));
      const __m512 f1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(a1[k], vxsum));
      af0[k] = _mm512_fmadd_ps(f0, _mm512_mul_ps(vws0, vxs), af0[k]);
      af1[k] = _mm512_fmadd_ps(f1, _mm512_mul_ps(vws1, vxs), af1[k]);
    }
  }
  for (std::size_t k = 0; k < Tm; ++k) {
    store16Avx512(m0 + k, r + 0, row_end, bias, out, out_stride, accum_weight, accum, af0[k]);
    store16Avx512(m0 + k, r + 16, row_end, bias, out, out_stride, accum_weight, accum, af1[k]);
  }
}

template <typename MicroFn>
inline void dispatchM12(std::size_t tm, MicroFn&& fn) noexcept {
  switch (tm) {
    case 12: fn.template operator()<12>(); break;
    case 11: fn.template operator()<11>(); break;
    case 10: fn.template operator()<10>(); break;
    case 9: fn.template operator()<9>(); break;
    case 8: fn.template operator()<8>(); break;
    case 7: fn.template operator()<7>(); break;
    case 6: fn.template operator()<6>(); break;
    case 5: fn.template operator()<5>(); break;
    case 4: fn.template operator()<4>(); break;
    case 3: fn.template operator()<3>(); break;
    case 2: fn.template operator()<2>(); break;
    case 1: fn.template operator()<1>(); break;
    default: break;
  }
}

template <typename MicroFn>
inline void dispatchM6(std::size_t tm, MicroFn&& fn) noexcept {
  switch (tm) {
    case 6: fn.template operator()<6>(); break;
    case 5: fn.template operator()<5>(); break;
    case 4: fn.template operator()<4>(); break;
    case 3: fn.template operator()<3>(); break;
    case 2: fn.template operator()<2>(); break;
    case 1: fn.template operator()<1>(); break;
    default: break;
  }
}

// --- BLIS-Style L2 Panel Packing (Kc=256 = 4 blocks x 64, Nr=32 = 2x16 rows, Mr=6/12) ---

constexpr std::size_t kAvx512BlisKcBlk = 4;

struct Avx512BlisScratch {
  alignas(64) std::uint8_t w_panel[kAvx512BlisKcBlk][16][2][64];
  alignas(64) std::int32_t w_sum128[kAvx512BlisKcBlk][2][16];
  alignas(64) float w_sc[kAvx512BlisKcBlk][2][16];
  std::vector<std::uint8_t> x_u8;
  std::vector<float> acc_buf;
};

inline Avx512BlisScratch& avx512BlisScratch() {
  thread_local Avx512BlisScratch s;
  return s;
}

inline void prepareXu8BlisAvx512(
    const std::int8_t* x_q_m4, std::size_t M, std::size_t K, std::size_t b0, std::size_t kb_cnt,
    Avx512BlisScratch& sc) {
  const std::size_t need = M * kb_cnt * 64;
  if (sc.x_u8.size() < need) sc.x_u8.resize(need);
  const __m512i v80 = _mm512_set1_epi8(-128);
  for (std::size_t m = 0; m < M; ++m) {
    const std::int8_t* src = x_q_m4 + m * K + b0 * 64;
    std::uint8_t* dst = sc.x_u8.data() + m * kb_cnt * 64;
    for (std::size_t bi = 0; bi < kb_cnt; ++bi) {
      const __m512i v = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + bi * 64));
      _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + bi * 64), _mm512_xor_si512(v, v80));
    }
  }
}

inline void unpackQ4N16K8BlisAvx512(
    const std::uint8_t* wp0, const std::uint8_t* wp1,
    const std::uint16_t* ws0, const std::uint16_t* ws1,
    std::size_t b0, std::size_t kb_cnt, bool dual, Avx512BlisScratch& sc) noexcept {
  const __m512i mask_lo = _mm512_set1_epi8(0x0F);
  for (std::size_t bi = 0; bi < kb_cnt; ++bi) {
    const std::size_t b = b0 + bi;
    const std::uint8_t* p0 = wp0 + b * 512;
    for (std::size_t g = 0; g < 8; ++g) {
      const __m512i q0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + g * 64));
      _mm512_store_si512(reinterpret_cast<__m512i*>(sc.w_panel[bi][g][0]), _mm512_and_si512(q0, mask_lo));
      _mm512_store_si512(reinterpret_cast<__m512i*>(sc.w_panel[bi][8 + g][0]), _mm512_and_si512(_mm512_srli_epi16(q0, 4), mask_lo));
    }
    _mm512_store_ps(sc.w_sc[bi][0], _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws0 + b * 16))));
    if (dual) {
      const std::uint8_t* p1 = wp1 + b * 512;
      for (std::size_t g = 0; g < 8; ++g) {
        const __m512i q1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + g * 64));
        _mm512_store_si512(reinterpret_cast<__m512i*>(sc.w_panel[bi][g][1]), _mm512_and_si512(q1, mask_lo));
        _mm512_store_si512(reinterpret_cast<__m512i*>(sc.w_panel[bi][8 + g][1]), _mm512_and_si512(_mm512_srli_epi16(q1, 4), mask_lo));
      }
      _mm512_store_ps(sc.w_sc[bi][1], _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws1 + b * 16))));
    }
  }
}

template <int Bits>
inline void unpackQ2OrQ3N16K16BlisAvx512(
    const std::uint8_t* wp0, const std::uint8_t* wp1,
    const std::uint16_t* ws0, const std::uint16_t* ws1,
    std::size_t b0, std::size_t kb_cnt, bool dual, Avx512BlisScratch& sc) noexcept {
  constexpr std::size_t blk_bytes = (Bits == 3) ? 384 : 256;
  const __m512i mask2 = _mm512_set1_epi8(0x03);
  const __m512i vfour = _mm512_set1_epi8(0x04);
  for (std::size_t bi = 0; bi < kb_cnt; ++bi) {
    const std::size_t b = b0 + bi;
    auto unpack_one = [&](const std::uint8_t* p, const std::uint16_t* ws, std::size_t panel_idx) noexcept {
      const std::uint8_t* hi_ptr = p + 256;
      for (std::size_t g = 0; g < 4; ++g) {
        const __m512i q = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p + g * 64));
        auto do_lane = [&]<int Lane>() noexcept {
          __m512i w = (Lane == 0) ? _mm512_and_si512(q, mask2)
                                  : _mm512_and_si512(_mm512_srli_epi16(q, Lane * 2), mask2);
          if constexpr (Bits == 3) {
            __mmask64 km = 0;
            std::memcpy(&km, hi_ptr + g * 32 + Lane * 8, 8);
            w = _mm512_mask_add_epi8(w, km, w, vfour);
          }
          _mm512_store_si512(reinterpret_cast<__m512i*>(sc.w_panel[bi][Lane * 4 + g][panel_idx]), w);
        };
        do_lane.template operator()<0>();
        do_lane.template operator()<1>();
        do_lane.template operator()<2>();
        do_lane.template operator()<3>();
      }
      _mm512_store_ps(sc.w_sc[bi][panel_idx], _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws))));
    };
    unpack_one(wp0 + b * blk_bytes, ws0 + b * 16, 0);
    if (dual) unpack_one(wp1 + b * blk_bytes, ws1 + b * 16, 1);
  }
}

inline void unpackQ2G16N16K16BlisAvx512(
    const std::uint8_t* wp0, const std::uint8_t* wp1,
    const std::uint16_t* ws0, const std::uint16_t* ws1,
    std::size_t b0, std::size_t kb_cnt, bool dual, Avx512BlisScratch& sc) noexcept {
  const __m512i mask2 = _mm512_set1_epi8(0x03);
  const __m512i ones = _mm512_set1_epi8(1);
  const __m512i twos = _mm512_set1_epi8(2);
  const __m512i rep4 = _mm512_set1_epi32(0x01010101);
  const __m512i zero = _mm512_setzero_si512();
  for (std::size_t bi = 0; bi < kb_cnt; ++bi) {
    const std::size_t b = b0 + bi;
    auto unpack_one = [&](const std::uint8_t* p, const std::uint16_t* ws, std::size_t panel_idx) noexcept {
      const std::uint8_t* sub_ptr = p + 256;
      __m512i wsum = _mm512_setzero_si512();
      for (std::size_t g = 0; g < 4; ++g) {
        const __m512i sub_u32 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sub_ptr + g * 16)));
        const __m512i sub_rep = _mm512_mullo_epi32(sub_u32, rep4);
        const __m512i neg2s = _mm512_sub_epi8(zero, _mm512_add_epi8(sub_rep, sub_rep));
        const __m512i q = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p + g * 64));
        auto do_lane = [&]<int Lane>() noexcept {
          const __m512i w = (Lane == 0) ? _mm512_and_si512(q, mask2)
                                        : _mm512_and_si512(_mm512_srli_epi16(q, Lane * 2), mask2);
          const __mmask64 m0 = _mm512_test_epi8_mask(w, ones);
          const __mmask64 m1 = _mm512_testn_epi8_mask(w, twos);
          __m512i wi8 = _mm512_maskz_mov_epi8(m0, sub_rep);
          wi8 = _mm512_mask_add_epi8(wi8, m1, wi8, neg2s);
          wsum = _mm512_dpbusd_epi32(wsum, ones, wi8);
          _mm512_store_si512(reinterpret_cast<__m512i*>(sc.w_panel[bi][Lane * 4 + g][panel_idx]), wi8);
        };
        do_lane.template operator()<0>();
        do_lane.template operator()<1>();
        do_lane.template operator()<2>();
        do_lane.template operator()<3>();
      }
      _mm512_store_si512(reinterpret_cast<__m512i*>(sc.w_sum128[bi][panel_idx]), _mm512_slli_epi32(wsum, 7));
      _mm512_store_ps(sc.w_sc[bi][panel_idx], _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws))));
    };
    unpack_one(wp0 + b * 320, ws0 + b * 16, 0);
    if (dual) unpack_one(wp1 + b * 320, ws1 + b * 16, 1);
  }
}

template <bool SignedWeight, int SumShift, std::size_t Tm, bool FirstK, bool LastK>
inline void runBlisNr32MicroAvx512(
    const Avx512BlisScratch& sc,
    const std::int8_t* x_q_base,
    const float* x_scales,
    const std::int32_t* x_sums,
    std::size_t K,
    std::size_t nb,
    std::size_t m0,
    std::size_t b0,
    std::size_t kb_cnt,
    float* acc_buf,
    std::size_t r,
    std::size_t row_end,
    const float* bias,
    float* out,
    std::size_t out_stride,
    float accum_weight,
    bool accum) noexcept {
  __m512 af0[Tm], af1[Tm];
  for (std::size_t k = 0; k < Tm; ++k) {
    if constexpr (FirstK) {
      af0[k] = _mm512_setzero_ps();
      af1[k] = _mm512_setzero_ps();
    } else {
      af0[k] = _mm512_loadu_ps(acc_buf + (m0 + k) * 32 + 0);
      af1[k] = _mm512_loadu_ps(acc_buf + (m0 + k) * 32 + 16);
    }
  }
  for (std::size_t bi = 0; bi < kb_cnt; ++bi) {
    const std::size_t b = b0 + bi;
    __m512i a0[Tm], a1[Tm];
    for (std::size_t k = 0; k < Tm; ++k) {
      a0[k] = _mm512_setzero_si512();
      a1[k] = _mm512_setzero_si512();
    }
    for (std::size_t s = 0; s < 16; ++s) {
      const __m512i w0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sc.w_panel[bi][s][0]));
      const __m512i w1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sc.w_panel[bi][s][1]));
      for (std::size_t k = 0; k < Tm; ++k) {
        std::int32_t vx = 0;
        if constexpr (SignedWeight) {
          std::memcpy(&vx, sc.x_u8.data() + ((m0 + k) * kb_cnt + bi) * 64 + s * 4, 4);
          const __m512i xvb = _mm512_set1_epi32(vx);
          a0[k] = _mm512_dpbusd_epi32(a0[k], xvb, w0);
          a1[k] = _mm512_dpbusd_epi32(a1[k], xvb, w1);
        } else {
          std::memcpy(&vx, x_q_base + (m0 + k) * K + b * 64 + s * 4, 4);
          const __m512i xvb = _mm512_set1_epi32(vx);
          a0[k] = _mm512_dpbusd_epi32(a0[k], w0, xvb);
          a1[k] = _mm512_dpbusd_epi32(a1[k], w1, xvb);
        }
      }
    }
    const __m512 vws0 = _mm512_load_ps(sc.w_sc[bi][0]);
    const __m512 vws1 = _mm512_load_ps(sc.w_sc[bi][1]);
    if constexpr (SignedWeight) {
      const __m512i wsum0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sc.w_sum128[bi][0]));
      const __m512i wsum1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sc.w_sum128[bi][1]));
      for (std::size_t k = 0; k < Tm; ++k) {
        const __m512 vxs = _mm512_set1_ps(x_scales[(m0 + k) * nb + b]);
        const __m512 f0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(a0[k], wsum0));
        const __m512 f1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(a1[k], wsum1));
        af0[k] = _mm512_fmadd_ps(f0, _mm512_mul_ps(vws0, vxs), af0[k]);
        af1[k] = _mm512_fmadd_ps(f1, _mm512_mul_ps(vws1, vxs), af1[k]);
      }
    } else {
      for (std::size_t k = 0; k < Tm; ++k) {
        __m512i vxsum = _mm512_set1_epi32(x_sums[(m0 + k) * nb + b]);
        if constexpr (SumShift > 0) vxsum = _mm512_slli_epi32(vxsum, SumShift);
        const __m512 vxs = _mm512_set1_ps(x_scales[(m0 + k) * nb + b]);
        const __m512 f0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(a0[k], vxsum));
        const __m512 f1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(a1[k], vxsum));
        af0[k] = _mm512_fmadd_ps(f0, _mm512_mul_ps(vws0, vxs), af0[k]);
        af1[k] = _mm512_fmadd_ps(f1, _mm512_mul_ps(vws1, vxs), af1[k]);
      }
    }
  }
  for (std::size_t k = 0; k < Tm; ++k) {
    if constexpr (LastK) {
      store16Avx512(m0 + k, r + 0, row_end, bias, out, out_stride, accum_weight, accum, af0[k]);
      store16Avx512(m0 + k, r + 16, row_end, bias, out, out_stride, accum_weight, accum, af1[k]);
    } else {
      _mm512_storeu_ps(acc_buf + (m0 + k) * 32 + 0, af0[k]);
      _mm512_storeu_ps(acc_buf + (m0 + k) * 32 + 16, af1[k]);
    }
  }
}

template <bool SignedWeight, int SumShift, std::size_t Tm, bool FirstK, bool LastK>
inline void runBlisNr16MicroAvx512(
    const Avx512BlisScratch& sc,
    const std::int8_t* x_q_base,
    const float* x_scales,
    const std::int32_t* x_sums,
    std::size_t K,
    std::size_t nb,
    std::size_t m0,
    std::size_t b0,
    std::size_t kb_cnt,
    float* acc_buf,
    std::size_t r,
    std::size_t row_end,
    const float* bias,
    float* out,
    std::size_t out_stride,
    float accum_weight,
    bool accum) noexcept {
  __m512 af[Tm];
  for (std::size_t k = 0; k < Tm; ++k) {
    if constexpr (FirstK) af[k] = _mm512_setzero_ps();
    else af[k] = _mm512_loadu_ps(acc_buf + (m0 + k) * 16);
  }
  for (std::size_t bi = 0; bi < kb_cnt; ++bi) {
    const std::size_t b = b0 + bi;
    __m512i a[Tm];
    for (std::size_t k = 0; k < Tm; ++k) a[k] = _mm512_setzero_si512();
    for (std::size_t s = 0; s < 16; ++s) {
      const __m512i w0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sc.w_panel[bi][s][0]));
      for (std::size_t k = 0; k < Tm; ++k) {
        std::int32_t vx = 0;
        if constexpr (SignedWeight) {
          std::memcpy(&vx, sc.x_u8.data() + ((m0 + k) * kb_cnt + bi) * 64 + s * 4, 4);
          a[k] = _mm512_dpbusd_epi32(a[k], _mm512_set1_epi32(vx), w0);
        } else {
          std::memcpy(&vx, x_q_base + (m0 + k) * K + b * 64 + s * 4, 4);
          a[k] = _mm512_dpbusd_epi32(a[k], w0, _mm512_set1_epi32(vx));
        }
      }
    }
    const __m512 vws = _mm512_load_ps(sc.w_sc[bi][0]);
    if constexpr (SignedWeight) {
      const __m512i wsum0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sc.w_sum128[bi][0]));
      for (std::size_t k = 0; k < Tm; ++k) {
        const __m512 vxs = _mm512_set1_ps(x_scales[(m0 + k) * nb + b]);
        const __m512 f = _mm512_cvtepi32_ps(_mm512_sub_epi32(a[k], wsum0));
        af[k] = _mm512_fmadd_ps(f, _mm512_mul_ps(vws, vxs), af[k]);
      }
    } else {
      for (std::size_t k = 0; k < Tm; ++k) {
        __m512i vxsum = _mm512_set1_epi32(x_sums[(m0 + k) * nb + b]);
        if constexpr (SumShift > 0) vxsum = _mm512_slli_epi32(vxsum, SumShift);
        const __m512 vxs = _mm512_set1_ps(x_scales[(m0 + k) * nb + b]);
        const __m512 f = _mm512_cvtepi32_ps(_mm512_sub_epi32(a[k], vxsum));
        af[k] = _mm512_fmadd_ps(f, _mm512_mul_ps(vws, vxs), af[k]);
      }
    }
  }
  for (std::size_t k = 0; k < Tm; ++k) {
    if constexpr (LastK) store16Avx512(m0 + k, r, row_end, bias, out, out_stride, accum_weight, accum, af[k]);
    else _mm512_storeu_ps(acc_buf + (m0 + k) * 16, af[k]);
  }
}

template <bool SignedWeight, int SumShift, typename PackPanelFn>
inline void runBlisN16LoopAvx512(
    const std::int8_t* x_q_base,
    const float* x_scales,
    const std::int32_t* x_sums,
    std::size_t M,
    std::size_t K,
    std::size_t nb,
    std::size_t w_stride_blk,
    std::size_t s_stride_blk,
    const std::uint8_t* w_base,
    const std::uint16_t* ws_base,
    std::size_t row_begin,
    std::size_t row_end,
    const float* bias,
    float* out,
    std::size_t out_stride,
    float accum_weight,
    bool accum,
    PackPanelFn&& pack_fn) noexcept {
  Avx512BlisScratch& sc = avx512BlisScratch();
  if (sc.acc_buf.size() < M * 32) sc.acc_buf.resize(M * 32);

  std::size_t r = row_begin;
  for (; r + 32 <= row_end; r += 32) {
    const std::size_t rn = r / 16;
    const std::uint8_t* wp0 = w_base + rn * nb * w_stride_blk;
    const std::uint8_t* wp1 = wp0 + nb * w_stride_blk;
    const std::uint16_t* ws0 = ws_base + rn * nb * s_stride_blk;
    const std::uint16_t* ws1 = ws0 + nb * s_stride_blk;
    for (std::size_t b0 = 0; b0 < nb; b0 += kAvx512BlisKcBlk) {
      const std::size_t b_end = std::min<std::size_t>(nb, b0 + kAvx512BlisKcBlk);
      const std::size_t kb_cnt = b_end - b0;
      const bool first_k = (b0 == 0);
      const bool last_k = (b_end == nb);
      if constexpr (SignedWeight) prepareXu8BlisAvx512(x_q_base, M, K, b0, kb_cnt, sc);
      pack_fn(wp0, wp1, ws0, ws1, b0, kb_cnt, true, sc);
      for (std::size_t m0 = 0; m0 < M; m0 += 6) {
        const std::size_t tm = std::min<std::size_t>(6, M - m0);
        dispatchM6(tm, [&]<std::size_t Tm>() {
          if (first_k && last_k) runBlisNr32MicroAvx512<SignedWeight, SumShift, Tm, true, true>(sc, x_q_base, x_scales, x_sums, K, nb, m0, b0, kb_cnt, sc.acc_buf.data(), r, row_end, bias, out, out_stride, accum_weight, accum);
          else if (first_k) runBlisNr32MicroAvx512<SignedWeight, SumShift, Tm, true, false>(sc, x_q_base, x_scales, x_sums, K, nb, m0, b0, kb_cnt, sc.acc_buf.data(), r, row_end, bias, out, out_stride, accum_weight, accum);
          else if (last_k) runBlisNr32MicroAvx512<SignedWeight, SumShift, Tm, false, true>(sc, x_q_base, x_scales, x_sums, K, nb, m0, b0, kb_cnt, sc.acc_buf.data(), r, row_end, bias, out, out_stride, accum_weight, accum);
          else runBlisNr32MicroAvx512<SignedWeight, SumShift, Tm, false, false>(sc, x_q_base, x_scales, x_sums, K, nb, m0, b0, kb_cnt, sc.acc_buf.data(), r, row_end, bias, out, out_stride, accum_weight, accum);
        });
      }
    }
  }
  for (; r < row_end; r += 16) {
    const std::size_t rn = r / 16;
    const std::uint8_t* wp0 = w_base + rn * nb * w_stride_blk;
    const std::uint16_t* ws0 = ws_base + rn * nb * s_stride_blk;
    for (std::size_t b0 = 0; b0 < nb; b0 += kAvx512BlisKcBlk) {
      const std::size_t b_end = std::min<std::size_t>(nb, b0 + kAvx512BlisKcBlk);
      const std::size_t kb_cnt = b_end - b0;
      const bool first_k = (b0 == 0);
      const bool last_k = (b_end == nb);
      if constexpr (SignedWeight) prepareXu8BlisAvx512(x_q_base, M, K, b0, kb_cnt, sc);
      pack_fn(wp0, wp0, ws0, ws0, b0, kb_cnt, false, sc);
      for (std::size_t m0 = 0; m0 < M; m0 += 12) {
        const std::size_t tm = std::min<std::size_t>(12, M - m0);
        dispatchM12(tm, [&]<std::size_t Tm>() {
          if (first_k && last_k) runBlisNr16MicroAvx512<SignedWeight, SumShift, Tm, true, true>(sc, x_q_base, x_scales, x_sums, K, nb, m0, b0, kb_cnt, sc.acc_buf.data(), r, row_end, bias, out, out_stride, accum_weight, accum);
          else if (first_k) runBlisNr16MicroAvx512<SignedWeight, SumShift, Tm, true, false>(sc, x_q_base, x_scales, x_sums, K, nb, m0, b0, kb_cnt, sc.acc_buf.data(), r, row_end, bias, out, out_stride, accum_weight, accum);
          else if (last_k) runBlisNr16MicroAvx512<SignedWeight, SumShift, Tm, false, true>(sc, x_q_base, x_scales, x_sums, K, nb, m0, b0, kb_cnt, sc.acc_buf.data(), r, row_end, bias, out, out_stride, accum_weight, accum);
          else runBlisNr16MicroAvx512<SignedWeight, SumShift, Tm, false, false>(sc, x_q_base, x_scales, x_sums, K, nb, m0, b0, kb_cnt, sc.acc_buf.data(), r, row_end, bias, out, out_stride, accum_weight, accum);
        });
      }
    }
  }
}

}  // namespace

void matmulQ4N16K8RangeAvx512(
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
  const std::size_t nb = K / 64;
  if (M == 1) {
    std::size_t r = row_begin;
    for (; r + 32 <= row_end; r += 32) {
      const std::size_t rn = r / 16;
      const std::uint8_t* wp0 = w_n16k8 + rn * nb * 512;
      const std::uint8_t* wp1 = wp0 + nb * 512;
      const std::uint16_t* ws0 = w_scales_t + rn * nb * 16;
      const std::uint16_t* ws1 = ws0 + nb * 16;
      runQ4N16K8DualMicro<1>(x_q_eo, x_scales, x_sums8, K, nb, 0, wp0, wp1, ws0, ws1, r, row_end, bias, out, out_stride, accum_weight, accum);
    }
    for (; r < row_end; r += 16) {
      const std::size_t rn = r / 16;
      runQ4N16K8Micro<1, true>(
          x_q_eo, x_scales, x_sums8, K, nb, 0, 0, nb,
          w_n16k8 + rn * nb * 512, w_scales_t + rn * nb * 16,
          nullptr, 0, r, row_end, bias, out, out_stride, accum_weight, accum);
    }
    return;
  }

  if (M <= 6) {
    std::size_t r = row_begin;
    for (; r + 32 <= row_end; r += 32) {
      const std::size_t rn = r / 16;
      const std::uint8_t* wp0 = w_n16k8 + rn * nb * 512;
      const std::uint8_t* wp1 = wp0 + nb * 512;
      const std::uint16_t* ws0 = w_scales_t + rn * nb * 16;
      const std::uint16_t* ws1 = ws0 + nb * 16;
      dispatchM6(M, [&]<std::size_t Tm>() {
        runQ4N16K8DualMicro<Tm>(x_q_eo, x_scales, x_sums8, K, nb, 0, wp0, wp1, ws0, ws1, r, row_end, bias, out, out_stride, accum_weight, accum);
      });
    }
    for (; r < row_end; r += 16) {
      const std::size_t rn = r / 16;
      const std::uint8_t* wp = w_n16k8 + rn * nb * 512;
      const std::uint16_t* ws = w_scales_t + rn * nb * 16;
      dispatchM6(M, [&]<std::size_t Tm>() {
        runQ4N16K8Micro<Tm, true>(x_q_eo, x_scales, x_sums8, K, nb, 0, 0, nb, wp, ws, nullptr, 0, r, row_end, bias, out, out_stride, accum_weight, accum);
      });
    }
    return;
  }

  if (M >= 16) {
    runBlisN16LoopAvx512<false, 0>(
        x_q_eo, x_scales, x_sums8, M, K, nb, 512, 16, w_n16k8, w_scales_t,
        row_begin, row_end, bias, out, out_stride, accum_weight, accum,
        [](const std::uint8_t* wp0, const std::uint8_t* wp1,
           const std::uint16_t* ws0, const std::uint16_t* ws1,
           std::size_t b0, std::size_t kb_cnt, bool dual, Avx512BlisScratch& sc) noexcept {
          unpackQ4N16K8BlisAvx512(wp0, wp1, ws0, ws1, b0, kb_cnt, dual, sc);
        });
    return;
  }

  for (std::size_t r = row_begin; r < row_end; r += 16) {
    const std::size_t rn = r / 16;
    const std::uint8_t* wp = w_n16k8 + rn * nb * 512;
    const std::uint16_t* ws = w_scales_t + rn * nb * 16;
    for (std::size_t m0 = 0; m0 < M; m0 += 12) {
      const std::size_t tm = std::min<std::size_t>(12, M - m0);
      dispatchM12(tm, [&]<std::size_t Tm>() {
        runQ4N16K8Micro<Tm, true>(x_q_eo, x_scales, x_sums8, K, nb, m0, 0, nb, wp, ws, nullptr, 0, r, row_end, bias, out, out_stride, accum_weight, accum);
      });
    }
  }
}

template <int Bits>
inline void matmulQ2OrQ3N16K16RangeAvx512Impl(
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
  const std::size_t nb = K / 64;
  constexpr std::size_t blk_bytes = (Bits == 3) ? 384 : 256;
  if (M == 1) {
    std::size_t r = row_begin;
    for (; r + 32 <= row_end; r += 32) {
      const std::size_t rn = r / 16;
      const std::uint8_t* wp0 = w_n16k16 + rn * nb * blk_bytes;
      const std::uint8_t* wp1 = wp0 + nb * blk_bytes;
      const std::uint16_t* ws0 = w_scales_t + rn * nb * 16;
      const std::uint16_t* ws1 = ws0 + nb * 16;
      runQ2OrQ3N16K16DualMicro<1, Bits>(x_q_m4, x_scales, x_sums2, K, nb, 0, wp0, wp1, ws0, ws1, r, row_end, bias, out, out_stride, accum_weight, accum);
    }
    for (; r < row_end; r += 16) {
      const std::size_t rn = r / 16;
      runQ2OrQ3N16K16Micro<1, true, Bits>(
          x_q_m4, x_scales, x_sums2, K, nb, 0, 0, nb,
          w_n16k16 + rn * nb * blk_bytes, w_scales_t + rn * nb * 16,
          nullptr, 0, r, row_end, bias, out, out_stride, accum_weight, accum);
    }
    return;
  }

  if (M <= 6) {
    std::size_t r = row_begin;
    for (; r + 32 <= row_end; r += 32) {
      const std::size_t rn = r / 16;
      const std::uint8_t* wp0 = w_n16k16 + rn * nb * blk_bytes;
      const std::uint8_t* wp1 = wp0 + nb * blk_bytes;
      const std::uint16_t* ws0 = w_scales_t + rn * nb * 16;
      const std::uint16_t* ws1 = ws0 + nb * 16;
      dispatchM6(M, [&]<std::size_t Tm>() {
        runQ2OrQ3N16K16DualMicro<Tm, Bits>(x_q_m4, x_scales, x_sums2, K, nb, 0, wp0, wp1, ws0, ws1, r, row_end, bias, out, out_stride, accum_weight, accum);
      });
    }
    for (; r < row_end; r += 16) {
      const std::size_t rn = r / 16;
      const std::uint8_t* wp = w_n16k16 + rn * nb * blk_bytes;
      const std::uint16_t* ws = w_scales_t + rn * nb * 16;
      dispatchM6(M, [&]<std::size_t Tm>() {
        runQ2OrQ3N16K16Micro<Tm, true, Bits>(x_q_m4, x_scales, x_sums2, K, nb, 0, 0, nb, wp, ws, nullptr, 0, r, row_end, bias, out, out_stride, accum_weight, accum);
      });
    }
    return;
  }

  if (M >= 16) {
    runBlisN16LoopAvx512<false, (Bits == 3 ? 1 : 0)>(
        x_q_m4, x_scales, x_sums2, M, K, nb, blk_bytes, 16, w_n16k16, w_scales_t,
        row_begin, row_end, bias, out, out_stride, accum_weight, accum,
        [](const std::uint8_t* wp0, const std::uint8_t* wp1,
           const std::uint16_t* ws0, const std::uint16_t* ws1,
           std::size_t b0, std::size_t kb_cnt, bool dual, Avx512BlisScratch& sc) noexcept {
          unpackQ2OrQ3N16K16BlisAvx512<Bits>(wp0, wp1, ws0, ws1, b0, kb_cnt, dual, sc);
        });
    return;
  }

  for (std::size_t r = row_begin; r < row_end; r += 16) {
    const std::size_t rn = r / 16;
    const std::uint8_t* wp = w_n16k16 + rn * nb * blk_bytes;
    const std::uint16_t* ws = w_scales_t + rn * nb * 16;
    for (std::size_t m0 = 0; m0 < M; m0 += 12) {
      const std::size_t tm = std::min<std::size_t>(12, M - m0);
      dispatchM12(tm, [&]<std::size_t Tm>() {
        runQ2OrQ3N16K16Micro<Tm, true, Bits>(x_q_m4, x_scales, x_sums2, K, nb, m0, 0, nb, wp, ws, nullptr, 0, r, row_end, bias, out, out_stride, accum_weight, accum);
      });
    }
  }
}

void matmulQ2N16K16RangeAvx512(
    const std::int8_t* x_q_m4, const float* x_scales, const std::int32_t* x_sums2,
    std::size_t M, std::size_t K, const std::uint8_t* w_n16k16, const std::uint16_t* w_scales_t,
    const float* bias, std::size_t row_begin, std::size_t row_end,
    float* out, std::size_t out_stride, float accum_weight, bool accum) noexcept {
  matmulQ2OrQ3N16K16RangeAvx512Impl<2>(
      x_q_m4, x_scales, x_sums2, M, K, w_n16k16, w_scales_t, bias, row_begin, row_end, out, out_stride, accum_weight, accum);
}

void matmulQ3N16K16RangeAvx512(
    const std::int8_t* x_q_m4, const float* x_scales, const std::int32_t* x_sums2,
    std::size_t M, std::size_t K, const std::uint8_t* w_n16k16, const std::uint16_t* w_scales_t,
    const float* bias, std::size_t row_begin, std::size_t row_end,
    float* out, std::size_t out_stride, float accum_weight, bool accum) noexcept {
  matmulQ2OrQ3N16K16RangeAvx512Impl<3>(
      x_q_m4, x_scales, x_sums2, M, K, w_n16k16, w_scales_t, bias, row_begin, row_end, out, out_stride, accum_weight, accum);
}

// --- N8K8 / N8K16 AVX-512 implementations (when caller uses N8-packed buffers on AVX-512) ---

namespace {

inline void store8Avx512(
    std::size_t m, std::size_t r, std::size_t row_end, const float* bias,
    float* out, std::size_t out_stride, float accum_weight, bool accum, __m256 val) noexcept {
  if (r + 8 <= row_end) {
    if (bias) val = _mm256_add_ps(val, _mm256_loadu_ps(bias + r));
    float* dst = out + m * out_stride + r;
    if (accum) val = _mm256_fmadd_ps(val, _mm256_set1_ps(accum_weight), _mm256_loadu_ps(dst));
    _mm256_storeu_ps(dst, val);
  } else {
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, val);
    for (std::size_t i = 0; r + i < row_end; ++i) {
      const float bval = bias ? bias[r + i] : 0.0f;
      float& dst = out[m * out_stride + r + i];
      if (accum) dst += accum_weight * (tmp[i] + bval);
      else dst = tmp[i] + bval;
    }
  }
}

template <std::size_t Tm, bool WriteDirect>
inline void runQ4N8K8DualMicroAvx512(
    const std::int8_t* x_q_eo,
    const float* x_scales,
    const std::int32_t* x_sums8,
    std::size_t K,
    std::size_t nb,
    std::size_t m0,
    std::size_t b_begin,
    std::size_t b_end,
    const std::uint8_t* wp0,
    const std::uint8_t* wp1,
    const std::uint16_t* ws0,
    const std::uint16_t* ws1,
    float acc_buf[][16],
    std::size_t buf_off,
    std::size_t r,
    std::size_t row_end,
    const float* bias,
    float* out,
    std::size_t out_stride,
    float accum_weight,
    bool accum) noexcept {
  const __m512i mask_lo = _mm512_set1_epi8(0x0F);
  __m512 af[Tm];
  for (std::size_t k = 0; k < Tm; ++k) {
    if constexpr (WriteDirect) af[k] = _mm512_setzero_ps();
    else af[k] = _mm512_load_ps(acc_buf[buf_off + k]);
  }
  for (std::size_t b = b_begin; b < b_end; ++b) {
    const std::uint8_t* p0 = wp0 + b * 256;
    const std::uint8_t* p1 = wp1 + b * 256;
    if (b + 2 < b_end) {
      _mm_prefetch(reinterpret_cast<const char*>(wp0 + (b + 2) * 256), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(wp1 + (b + 2) * 256), _MM_HINT_T0);
    }
    __m512i ai[Tm];
    for (std::size_t k = 0; k < Tm; ++k) ai[k] = _mm512_setzero_si512();
    for (std::size_t g = 0; g < 8; ++g) {
      const __m512i q = _mm512_inserti64x4(
          _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + g * 32))),
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + g * 32)), 1);
      const __m512i we = _mm512_and_si512(q, mask_lo);
      for (std::size_t k = 0; k < Tm; ++k) {
        std::int32_t ve;
        std::memcpy(&ve, x_q_eo + (m0 + k) * K + b * 64 + g * 4, 4);
        ai[k] = _mm512_dpbusd_epi32(ai[k], we, _mm512_set1_epi32(ve));
      }
      const __m512i wo = _mm512_and_si512(_mm512_srli_epi16(q, 4), mask_lo);
      for (std::size_t k = 0; k < Tm; ++k) {
        std::int32_t vo;
        std::memcpy(&vo, x_q_eo + (m0 + k) * K + b * 64 + 32 + g * 4, 4);
        ai[k] = _mm512_dpbusd_epi32(ai[k], wo, _mm512_set1_epi32(vo));
      }
    }
    const __m256i hs = _mm256_set_m128i(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(ws1 + b * 8)),
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(ws0 + b * 8)));
    const __m512 vws = _mm512_cvtph_ps(hs);
    for (std::size_t k = 0; k < Tm; ++k) {
      const __m512i vxsum = _mm512_set1_epi32(x_sums8[(m0 + k) * nb + b]);
      const __m512 vxs = _mm512_set1_ps(x_scales[(m0 + k) * nb + b]);
      const __m512 f = _mm512_cvtepi32_ps(_mm512_sub_epi32(ai[k], vxsum));
      af[k] = _mm512_fmadd_ps(f, _mm512_mul_ps(vws, vxs), af[k]);
    }
  }
  for (std::size_t k = 0; k < Tm; ++k) {
    if constexpr (WriteDirect) store16Avx512(m0 + k, r, row_end, bias, out, out_stride, accum_weight, accum, af[k]);
    else _mm512_store_ps(acc_buf[buf_off + k], af[k]);
  }
}

template <std::size_t Tm, bool WriteDirect, int Bits>
inline void runQ2OrQ3N8K16DualMicroAvx512(
    const std::int8_t* x_q_m4,
    const float* x_scales,
    const std::int32_t* x_sums2,
    std::size_t K,
    std::size_t nb,
    std::size_t m0,
    std::size_t b_begin,
    std::size_t b_end,
    const std::uint8_t* wp0,
    const std::uint8_t* wp1,
    const std::uint16_t* ws0,
    const std::uint16_t* ws1,
    float acc_buf[][16],
    std::size_t buf_off,
    std::size_t r,
    std::size_t row_end,
    const float* bias,
    float* out,
    std::size_t out_stride,
    float accum_weight,
    bool accum) noexcept {
  constexpr std::size_t blk_bytes = (Bits == 3) ? 192 : 128;
  const __m512i mask2 = _mm512_set1_epi8(0x03);
  const __m512i vfour = _mm512_set1_epi8(0x04);
  __m512 af[Tm];
  for (std::size_t k = 0; k < Tm; ++k) {
    if constexpr (WriteDirect) af[k] = _mm512_setzero_ps();
    else af[k] = _mm512_load_ps(acc_buf[buf_off + k]);
  }
  for (std::size_t b = b_begin; b < b_end; ++b) {
    const std::uint8_t* p0 = wp0 + b * blk_bytes;
    const std::uint8_t* p1 = wp1 + b * blk_bytes;
    if (b + 2 < b_end) {
      _mm_prefetch(reinterpret_cast<const char*>(wp0 + (b + 2) * blk_bytes), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(wp1 + (b + 2) * blk_bytes), _MM_HINT_T0);
    }
    __m512i ai[Tm];
    for (std::size_t k = 0; k < Tm; ++k) ai[k] = _mm512_setzero_si512();
    const std::uint8_t* hi0 = p0 + 128;
    const std::uint8_t* hi1 = p1 + 128;
    for (std::size_t g = 0; g < 4; ++g) {
      const __m512i q = _mm512_inserti64x4(
          _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + g * 32))),
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + g * 32)), 1);
      for (std::size_t lane = 0; lane < 4; ++lane) {
        __m512i w = (lane == 0)
            ? _mm512_and_si512(q, mask2)
            : _mm512_and_si512(_mm512_srli_epi16(q, static_cast<int>(lane * 2)), mask2);
        if constexpr (Bits == 3) {
          std::uint32_t m_lo = 0, m_hi = 0;
          std::memcpy(&m_lo, hi0 + g * 16 + lane * 4, 4);
          std::memcpy(&m_hi, hi1 + g * 16 + lane * 4, 4);
          const __mmask64 km = static_cast<__mmask64>(m_lo) | (static_cast<__mmask64>(m_hi) << 32);
          w = _mm512_mask_add_epi8(w, km, w, vfour);
        }
        for (std::size_t k = 0; k < Tm; ++k) {
          std::int32_t vx;
          std::memcpy(&vx, x_q_m4 + (m0 + k) * K + b * 64 + lane * 16 + g * 4, 4);
          ai[k] = _mm512_dpbusd_epi32(ai[k], w, _mm512_set1_epi32(vx));
        }
      }
    }
    const __m256i hs = _mm256_set_m128i(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(ws1 + b * 8)),
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(ws0 + b * 8)));
    const __m512 vws = _mm512_cvtph_ps(hs);
    for (std::size_t k = 0; k < Tm; ++k) {
      __m512i vxsum = _mm512_set1_epi32(x_sums2[(m0 + k) * nb + b]);
      if constexpr (Bits == 3) vxsum = _mm512_slli_epi32(vxsum, 1);
      const __m512 vxs = _mm512_set1_ps(x_scales[(m0 + k) * nb + b]);
      const __m512 f = _mm512_cvtepi32_ps(_mm512_sub_epi32(ai[k], vxsum));
      af[k] = _mm512_fmadd_ps(f, _mm512_mul_ps(vws, vxs), af[k]);
    }
  }
  for (std::size_t k = 0; k < Tm; ++k) {
    if constexpr (WriteDirect) store16Avx512(m0 + k, r, row_end, bias, out, out_stride, accum_weight, accum, af[k]);
    else _mm512_store_ps(acc_buf[buf_off + k], af[k]);
  }
}

}  // namespace

void matmulQ4N8K8RangeAvx512(
    const std::int8_t* x_q_eo, const float* x_scales, const std::int32_t* x_sums8,
    std::size_t M, std::size_t K, const std::uint8_t* w_n8k8, const std::uint16_t* w_scales_t,
    const float* bias, std::size_t row_begin, std::size_t row_end,
    float* out, std::size_t out_stride, float accum_weight, bool accum) noexcept {
  const std::size_t nb = K / 64;
  const __m256i mask_lo256 = _mm256_set1_epi8(0x0F);
  const __m512i mask_lo = _mm512_set1_epi8(0x0F);
  Avx512BlisScratch& sc = avx512BlisScratch();
  if (M >= 16 && sc.acc_buf.size() < M * 32) sc.acc_buf.resize(M * 32);

  std::size_t r = row_begin;
  if (M >= 16) {
    for (; r + 32 <= row_end; r += 32) {
      const std::size_t rn = r / 8;
      const std::uint8_t* wp0 = w_n8k8 + rn * nb * 256;
      const std::uint8_t* wp1 = wp0 + nb * 256;
      const std::uint8_t* wp2 = wp1 + nb * 256;
      const std::uint8_t* wp3 = wp2 + nb * 256;
      const std::uint16_t* ws0 = w_scales_t + rn * nb * 8;
      const std::uint16_t* ws1 = ws0 + nb * 8;
      const std::uint16_t* ws2 = ws1 + nb * 8;
      const std::uint16_t* ws3 = ws2 + nb * 8;
      for (std::size_t b0 = 0; b0 < nb; b0 += kAvx512BlisKcBlk) {
        const std::size_t b_end = std::min<std::size_t>(nb, b0 + kAvx512BlisKcBlk);
        const std::size_t kb_cnt = b_end - b0;
        const bool first_k = (b0 == 0);
        const bool last_k = (b_end == nb);
        for (std::size_t bi = 0; bi < kb_cnt; ++bi) {
          const std::size_t b = b0 + bi;
          for (std::size_t g = 0; g < 8; ++g) {
            const __m512i q0 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp0 + b * 256 + g * 32))),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp1 + b * 256 + g * 32)), 1);
            const __m512i q1 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp2 + b * 256 + g * 32))),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp3 + b * 256 + g * 32)), 1);
            _mm512_store_si512(reinterpret_cast<__m512i*>(sc.w_panel[bi][g][0]), _mm512_and_si512(q0, mask_lo));
            _mm512_store_si512(reinterpret_cast<__m512i*>(sc.w_panel[bi][8 + g][0]), _mm512_and_si512(_mm512_srli_epi16(q0, 4), mask_lo));
            _mm512_store_si512(reinterpret_cast<__m512i*>(sc.w_panel[bi][g][1]), _mm512_and_si512(q1, mask_lo));
            _mm512_store_si512(reinterpret_cast<__m512i*>(sc.w_panel[bi][8 + g][1]), _mm512_and_si512(_mm512_srli_epi16(q1, 4), mask_lo));
          }
          _mm512_store_ps(sc.w_sc[bi][0], _mm512_cvtph_ps(_mm256_set_m128i(
              _mm_loadu_si128(reinterpret_cast<const __m128i*>(ws1 + b * 8)),
              _mm_loadu_si128(reinterpret_cast<const __m128i*>(ws0 + b * 8)))));
          _mm512_store_ps(sc.w_sc[bi][1], _mm512_cvtph_ps(_mm256_set_m128i(
              _mm_loadu_si128(reinterpret_cast<const __m128i*>(ws3 + b * 8)),
              _mm_loadu_si128(reinterpret_cast<const __m128i*>(ws2 + b * 8)))));
        }
        for (std::size_t m0 = 0; m0 < M; m0 += 6) {
          const std::size_t tm = std::min<std::size_t>(6, M - m0);
          dispatchM6(tm, [&]<std::size_t Tm>() {
            if (first_k && last_k) runBlisNr32MicroAvx512<false, 0, Tm, true, true>(sc, x_q_eo, x_scales, x_sums8, K, nb, m0, b0, kb_cnt, sc.acc_buf.data(), r, row_end, bias, out, out_stride, accum_weight, accum);
            else if (first_k) runBlisNr32MicroAvx512<false, 0, Tm, true, false>(sc, x_q_eo, x_scales, x_sums8, K, nb, m0, b0, kb_cnt, sc.acc_buf.data(), r, row_end, bias, out, out_stride, accum_weight, accum);
            else if (last_k) runBlisNr32MicroAvx512<false, 0, Tm, false, true>(sc, x_q_eo, x_scales, x_sums8, K, nb, m0, b0, kb_cnt, sc.acc_buf.data(), r, row_end, bias, out, out_stride, accum_weight, accum);
            else runBlisNr32MicroAvx512<false, 0, Tm, false, false>(sc, x_q_eo, x_scales, x_sums8, K, nb, m0, b0, kb_cnt, sc.acc_buf.data(), r, row_end, bias, out, out_stride, accum_weight, accum);
          });
        }
      }
    }
  }
  constexpr std::size_t kMBlk = 32;
  constexpr std::size_t kKb = 16;
  for (; r + 16 <= row_end; r += 16) {
    const std::size_t rn = r / 8;
    const std::uint8_t* wp0 = w_n8k8 + rn * nb * 256;
    const std::uint8_t* wp1 = wp0 + nb * 256;
    const std::uint16_t* ws0 = w_scales_t + rn * nb * 8;
    const std::uint16_t* ws1 = ws0 + nb * 8;
    if (M > 6 && nb > kKb) {
      for (std::size_t m_outer = 0; m_outer < M; m_outer += kMBlk) {
        const std::size_t m_cnt = std::min<std::size_t>(kMBlk, M - m_outer);
        alignas(64) float acc_buf[kMBlk][16] = {};
        for (std::size_t b0 = 0; b0 < nb; b0 += kKb) {
          const std::size_t b_end = std::min<std::size_t>(nb, b0 + kKb);
          for (std::size_t mk = 0; mk < m_cnt; mk += 12) {
            const std::size_t tm = std::min<std::size_t>(12, m_cnt - mk);
            dispatchM12(tm, [&]<std::size_t Tm>() {
              runQ4N8K8DualMicroAvx512<Tm, false>(x_q_eo, x_scales, x_sums8, K, nb, m_outer + mk, b0, b_end, wp0, wp1, ws0, ws1, acc_buf, mk, r, row_end, bias, out, out_stride, accum_weight, accum);
            });
          }
        }
        for (std::size_t mk = 0; mk < m_cnt; ++mk) {
          store16Avx512(m_outer + mk, r, row_end, bias, out, out_stride, accum_weight, accum, _mm512_load_ps(acc_buf[mk]));
        }
      }
    } else {
      for (std::size_t m0 = 0; m0 < M; m0 += 12) {
        const std::size_t tm = std::min<std::size_t>(12, M - m0);
        dispatchM12(tm, [&]<std::size_t Tm>() {
          runQ4N8K8DualMicroAvx512<Tm, true>(x_q_eo, x_scales, x_sums8, K, nb, m0, 0, nb, wp0, wp1, ws0, ws1, nullptr, 0, r, row_end, bias, out, out_stride, accum_weight, accum);
        });
      }
    }
  }
  for (; r < row_end; r += 8) {
    const std::size_t rn = r / 8;
    const std::uint8_t* wp = w_n8k8 + rn * nb * 256;
    const std::uint16_t* ws = w_scales_t + rn * nb * 8;
    for (std::size_t m0 = 0; m0 < M; m0 += 6) {
      const std::size_t tm = std::min<std::size_t>(6, M - m0);
      dispatchM6(tm, [&]<std::size_t Tm>() {
        __m256 af[Tm];
        for (std::size_t k = 0; k < Tm; ++k) af[k] = _mm256_setzero_ps();
        for (std::size_t b = 0; b < nb; ++b) {
          const std::uint8_t* p = wp + b * 256;
          __m256i ai[Tm];
          for (std::size_t k = 0; k < Tm; ++k) ai[k] = _mm256_setzero_si256();
          for (std::size_t g = 0; g < 8; ++g) {
            const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + g * 32));
            const __m256i we = _mm256_and_si256(q, mask_lo256);
            const __m256i wo = _mm256_and_si256(_mm256_srli_epi16(q, 4), mask_lo256);
            for (std::size_t k = 0; k < Tm; ++k) {
              const std::int8_t* xq = x_q_eo + (m0 + k) * K + b * 64 + g * 4;
              std::int32_t ve, vo;
              std::memcpy(&ve, xq, 4);
              std::memcpy(&vo, xq + 32, 4);
              ai[k] = _mm256_dpbusd_epi32(ai[k], we, _mm256_set1_epi32(ve));
              ai[k] = _mm256_dpbusd_epi32(ai[k], wo, _mm256_set1_epi32(vo));
            }
          }
          const __m256 vws = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws + b * 8)));
          for (std::size_t k = 0; k < Tm; ++k) {
            const __m256i vxsum = _mm256_set1_epi32(x_sums8[(m0 + k) * nb + b]);
            const __m256 vxs = _mm256_set1_ps(x_scales[(m0 + k) * nb + b]);
            const __m256 f = _mm256_cvtepi32_ps(_mm256_sub_epi32(ai[k], vxsum));
            af[k] = _mm256_fmadd_ps(f, _mm256_mul_ps(vws, vxs), af[k]);
          }
        }
        for (std::size_t k = 0; k < Tm; ++k) {
          store8Avx512(m0 + k, r, row_end, bias, out, out_stride, accum_weight, accum, af[k]);
        }
      });
    }
  }
}

template <int Bits>
inline void matmulQ2OrQ3N8K16RangeAvx512Impl(
    const std::int8_t* x_q_m4, const float* x_scales, const std::int32_t* x_sums2,
    std::size_t M, std::size_t K, const std::uint8_t* w_n8k16, const std::uint16_t* w_scales_t,
    const float* bias, std::size_t row_begin, std::size_t row_end,
    float* out, std::size_t out_stride, float accum_weight, bool accum) noexcept {
  const std::size_t nb = K / 64;
  constexpr std::size_t blk_bytes = (Bits == 3) ? 192 : 128;
  const __m256i mask2_256 = _mm256_set1_epi8(0x03);
  const __m256i vfour_256 = _mm256_set1_epi8(0x04);
  constexpr std::size_t kMBlk = 36;
  constexpr std::size_t kKb = 16;

  const __m512i mask2_512 = _mm512_set1_epi8(0x03);
  const __m512i vfour_512 = _mm512_set1_epi8(0x04);
  Avx512BlisScratch& sc = avx512BlisScratch();
  if (M >= 16 && sc.acc_buf.size() < M * 32) sc.acc_buf.resize(M * 32);

  std::size_t r = row_begin;
  if (M >= 16) {
    for (; r + 32 <= row_end; r += 32) {
      const std::size_t rn = r / 8;
      const std::uint8_t* wp0 = w_n8k16 + rn * nb * blk_bytes;
      const std::uint8_t* wp1 = wp0 + nb * blk_bytes;
      const std::uint8_t* wp2 = wp1 + nb * blk_bytes;
      const std::uint8_t* wp3 = wp2 + nb * blk_bytes;
      const std::uint16_t* ws0 = w_scales_t + rn * nb * 8;
      const std::uint16_t* ws1 = ws0 + nb * 8;
      const std::uint16_t* ws2 = ws1 + nb * 8;
      const std::uint16_t* ws3 = ws2 + nb * 8;
      for (std::size_t b0 = 0; b0 < nb; b0 += kAvx512BlisKcBlk) {
        const std::size_t b_end = std::min<std::size_t>(nb, b0 + kAvx512BlisKcBlk);
        const std::size_t kb_cnt = b_end - b0;
        const bool first_k = (b0 == 0);
        const bool last_k = (b_end == nb);
        for (std::size_t bi = 0; bi < kb_cnt; ++bi) {
          const std::size_t b = b0 + bi;
          auto pack_pair = [&](const std::uint8_t* pa, const std::uint8_t* pb, const std::uint16_t* sa, const std::uint16_t* sb, std::size_t panel_idx) noexcept {
            const std::uint8_t* ha = pa + 128;
            const std::uint8_t* hb = pb + 128;
            for (std::size_t g = 0; g < 4; ++g) {
              const __m512i q = _mm512_inserti64x4(
                  _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa + g * 32))),
                  _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb + g * 32)), 1);
              auto do_lane = [&]<int Lane>() noexcept {
                __m512i w = (Lane == 0) ? _mm512_and_si512(q, mask2_512)
                                        : _mm512_and_si512(_mm512_srli_epi16(q, Lane * 2), mask2_512);
                if constexpr (Bits == 3) {
                  std::uint32_t m_lo = 0, m_hi = 0;
                  std::memcpy(&m_lo, ha + g * 16 + Lane * 4, 4);
                  std::memcpy(&m_hi, hb + g * 16 + Lane * 4, 4);
                  const __mmask64 km = static_cast<__mmask64>(m_lo) | (static_cast<__mmask64>(m_hi) << 32);
                  w = _mm512_mask_add_epi8(w, km, w, vfour_512);
                }
                _mm512_store_si512(reinterpret_cast<__m512i*>(sc.w_panel[bi][Lane * 4 + g][panel_idx]), w);
              };
              do_lane.template operator()<0>();
              do_lane.template operator()<1>();
              do_lane.template operator()<2>();
              do_lane.template operator()<3>();
            }
            _mm512_store_ps(sc.w_sc[bi][panel_idx], _mm512_cvtph_ps(_mm256_set_m128i(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(sb)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(sa)))));
          };
          pack_pair(wp0 + b * blk_bytes, wp1 + b * blk_bytes, ws0 + b * 8, ws1 + b * 8, 0);
          pack_pair(wp2 + b * blk_bytes, wp3 + b * blk_bytes, ws2 + b * 8, ws3 + b * 8, 1);
        }
        for (std::size_t m0 = 0; m0 < M; m0 += 6) {
          const std::size_t tm = std::min<std::size_t>(6, M - m0);
          dispatchM6(tm, [&]<std::size_t Tm>() {
            if (first_k && last_k) runBlisNr32MicroAvx512<false, (Bits == 3 ? 1 : 0), Tm, true, true>(sc, x_q_m4, x_scales, x_sums2, K, nb, m0, b0, kb_cnt, sc.acc_buf.data(), r, row_end, bias, out, out_stride, accum_weight, accum);
            else if (first_k) runBlisNr32MicroAvx512<false, (Bits == 3 ? 1 : 0), Tm, true, false>(sc, x_q_m4, x_scales, x_sums2, K, nb, m0, b0, kb_cnt, sc.acc_buf.data(), r, row_end, bias, out, out_stride, accum_weight, accum);
            else if (last_k) runBlisNr32MicroAvx512<false, (Bits == 3 ? 1 : 0), Tm, false, true>(sc, x_q_m4, x_scales, x_sums2, K, nb, m0, b0, kb_cnt, sc.acc_buf.data(), r, row_end, bias, out, out_stride, accum_weight, accum);
            else runBlisNr32MicroAvx512<false, (Bits == 3 ? 1 : 0), Tm, false, false>(sc, x_q_m4, x_scales, x_sums2, K, nb, m0, b0, kb_cnt, sc.acc_buf.data(), r, row_end, bias, out, out_stride, accum_weight, accum);
          });
        }
      }
    }
  }
  for (; r + 16 <= row_end; r += 16) {
    const std::size_t rn = r / 8;
    const std::uint8_t* wp0 = w_n8k16 + rn * nb * blk_bytes;
    const std::uint8_t* wp1 = wp0 + nb * blk_bytes;
    const std::uint16_t* ws0 = w_scales_t + rn * nb * 8;
    const std::uint16_t* ws1 = ws0 + nb * 8;
    if (M > 6 && nb > kKb) {
      for (std::size_t m_outer = 0; m_outer < M; m_outer += kMBlk) {
        const std::size_t m_cnt = std::min<std::size_t>(kMBlk, M - m_outer);
        alignas(64) float acc_buf[kMBlk][16] = {};
        for (std::size_t b0 = 0; b0 < nb; b0 += kKb) {
          const std::size_t b_end = std::min<std::size_t>(nb, b0 + kKb);
          for (std::size_t mk = 0; mk < m_cnt; mk += 12) {
            const std::size_t tm = std::min<std::size_t>(12, m_cnt - mk);
            dispatchM12(tm, [&]<std::size_t Tm>() {
              runQ2OrQ3N8K16DualMicroAvx512<Tm, false, Bits>(x_q_m4, x_scales, x_sums2, K, nb, m_outer + mk, b0, b_end, wp0, wp1, ws0, ws1, acc_buf, mk, r, row_end, bias, out, out_stride, accum_weight, accum);
            });
          }
        }
        for (std::size_t mk = 0; mk < m_cnt; ++mk) {
          store16Avx512(m_outer + mk, r, row_end, bias, out, out_stride, accum_weight, accum, _mm512_load_ps(acc_buf[mk]));
        }
      }
    } else {
      for (std::size_t m0 = 0; m0 < M; m0 += 12) {
        const std::size_t tm = std::min<std::size_t>(12, M - m0);
        dispatchM12(tm, [&]<std::size_t Tm>() {
          runQ2OrQ3N8K16DualMicroAvx512<Tm, true, Bits>(x_q_m4, x_scales, x_sums2, K, nb, m0, 0, nb, wp0, wp1, ws0, ws1, nullptr, 0, r, row_end, bias, out, out_stride, accum_weight, accum);
        });
      }
    }
  }
  for (; r < row_end; r += 8) {
    const std::size_t rn = r / 8;
    const std::uint8_t* wp = w_n8k16 + rn * nb * blk_bytes;
    const std::uint16_t* ws = w_scales_t + rn * nb * 8;
    for (std::size_t m0 = 0; m0 < M; m0 += 6) {
      const std::size_t tm = std::min<std::size_t>(6, M - m0);
      dispatchM6(tm, [&]<std::size_t Tm>() {
        __m256 af[Tm];
        for (std::size_t k = 0; k < Tm; ++k) af[k] = _mm256_setzero_ps();
        for (std::size_t b = 0; b < nb; ++b) {
          const std::uint8_t* p = wp + b * blk_bytes;
          __m256i ai[Tm];
          for (std::size_t k = 0; k < Tm; ++k) ai[k] = _mm256_setzero_si256();
          const std::uint8_t* hi = p + 128;
          for (std::size_t g = 0; g < 4; ++g) {
            const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + g * 32));
            for (std::size_t lane = 0; lane < 4; ++lane) {
              __m256i w = (lane == 0)
                  ? _mm256_and_si256(q, mask2_256)
                  : _mm256_and_si256(_mm256_srli_epi16(q, static_cast<int>(lane * 2)), mask2_256);
              if constexpr (Bits == 3) {
                std::uint32_t m_lo = 0;
                std::memcpy(&m_lo, hi + g * 16 + lane * 4, 4);
                w = _mm256_mask_add_epi8(w, static_cast<__mmask32>(m_lo), w, vfour_256);
              }
              for (std::size_t k = 0; k < Tm; ++k) {
                std::int32_t vx;
                std::memcpy(&vx, x_q_m4 + (m0 + k) * K + b * 64 + lane * 16 + g * 4, 4);
                ai[k] = _mm256_dpbusd_epi32(ai[k], w, _mm256_set1_epi32(vx));
              }
            }
          }
          const __m256 vws = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws + b * 8)));
          for (std::size_t k = 0; k < Tm; ++k) {
            __m256i vxsum = _mm256_set1_epi32(x_sums2[(m0 + k) * nb + b]);
            if constexpr (Bits == 3) vxsum = _mm256_slli_epi32(vxsum, 1);
            const __m256 vxs = _mm256_set1_ps(x_scales[(m0 + k) * nb + b]);
            const __m256 f = _mm256_cvtepi32_ps(_mm256_sub_epi32(ai[k], vxsum));
            af[k] = _mm256_fmadd_ps(f, _mm256_mul_ps(vws, vxs), af[k]);
          }
        }
        for (std::size_t k = 0; k < Tm; ++k) {
          store8Avx512(m0 + k, r, row_end, bias, out, out_stride, accum_weight, accum, af[k]);
        }
      });
    }
  }
}

void matmulQ2N8K16RangeAvx512(
    const std::int8_t* x_q_m4, const float* x_scales, const std::int32_t* x_sums2,
    std::size_t M, std::size_t K, const std::uint8_t* w_n8k16, const std::uint16_t* w_scales_t,
    const float* bias, std::size_t row_begin, std::size_t row_end,
    float* out, std::size_t out_stride, float accum_weight, bool accum) noexcept {
  matmulQ2OrQ3N8K16RangeAvx512Impl<2>(
      x_q_m4, x_scales, x_sums2, M, K, w_n8k16, w_scales_t, bias, row_begin, row_end, out, out_stride, accum_weight, accum);
}

void matmulQ3N8K16RangeAvx512(
    const std::int8_t* x_q_m4, const float* x_scales, const std::int32_t* x_sums2,
    std::size_t M, std::size_t K, const std::uint8_t* w_n8k16, const std::uint16_t* w_scales_t,
    const float* bias, std::size_t row_begin, std::size_t row_end,
    float* out, std::size_t out_stride, float accum_weight, bool accum) noexcept {
  matmulQ2OrQ3N8K16RangeAvx512Impl<3>(
      x_q_m4, x_scales, x_sums2, M, K, w_n8k16, w_scales_t, bias, row_begin, row_end, out, out_stride, accum_weight, accum);
}

void matmulQ8N8K8RouterAvx512(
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
  const std::size_t nb = K / 64;
  std::size_t r = row_begin;
  for (; r + 16 <= row_end; r += 16) {
    const std::size_t rn = r / 8;
    const std::int8_t* wp0 = w_n8k8 + rn * nb * 512;
    const std::int8_t* wp1 = wp0 + nb * 512;
    const float* ws0 = w_scales_t + rn * nb * 8;
    const float* ws1 = ws0 + nb * 8;
    const std::int32_t* wsum0 = w_sum128_t + rn * nb * 8;
    const std::int32_t* wsum1 = wsum0 + nb * 8;
    for (std::size_t m0 = 0; m0 < M; m0 += 12) {
      const std::size_t tm = std::min<std::size_t>(12, M - m0);
      dispatchM12(tm, [&]<std::size_t Tm>() {
        __m512 acc_f[Tm];
        for (std::size_t k = 0; k < Tm; ++k) acc_f[k] = _mm512_setzero_ps();
        for (std::size_t b = 0; b < nb; ++b) {
          const std::int8_t* p0 = wp0 + b * 512;
          const std::int8_t* p1 = wp1 + b * 512;
          __m512i acc_i[Tm];
          for (std::size_t k = 0; k < Tm; ++k) acc_i[k] = _mm512_setzero_si512();
          for (std::size_t g = 0; g < 8; ++g) {
            const __m512i we = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + g * 64))),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + g * 64)), 1);
            const __m512i wo = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + g * 64 + 32))),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + g * 64 + 32)), 1);
            for (std::size_t k = 0; k < Tm; ++k) {
              const std::uint8_t* xe = reinterpret_cast<const std::uint8_t*>(x_q_eo + (m0 + k) * K + b * 64 + g * 4);
              std::uint32_t ve = 0, vo = 0;
              std::memcpy(&ve, xe, 4);
              std::memcpy(&vo, xe + 32, 4);
              ve ^= 0x80808080u;
              vo ^= 0x80808080u;
              acc_i[k] = _mm512_dpbusd_epi32(acc_i[k], _mm512_set1_epi32(static_cast<int>(ve)), we);
              acc_i[k] = _mm512_dpbusd_epi32(acc_i[k], _mm512_set1_epi32(static_cast<int>(vo)), wo);
            }
          }
          const __m512 vws = _mm512_insertf32x8(
              _mm512_castps256_ps512(_mm256_loadu_ps(ws0 + b * 8)),
              _mm256_loadu_ps(ws1 + b * 8), 1);
          const __m512i vwsum = _mm512_inserti64x4(
              _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wsum0 + b * 8))),
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wsum1 + b * 8)), 1);
          for (std::size_t k = 0; k < Tm; ++k) {
            const __m512 vxs = _mm512_set1_ps(x_scales[(m0 + k) * nb + b]);
            const __m512 f = _mm512_cvtepi32_ps(_mm512_sub_epi32(acc_i[k], vwsum));
            acc_f[k] = _mm512_fmadd_ps(f, _mm512_mul_ps(vws, vxs), acc_f[k]);
          }
        }
        for (std::size_t k = 0; k < Tm; ++k) {
          store16Avx512(m0 + k, r, row_end, bias, out, out_stride, 1.0f, false, acc_f[k]);
        }
      });
    }
  }
  for (; r < row_end; r += 8) {
    const std::size_t rn = r / 8;
    const std::int8_t* wp = w_n8k8 + rn * nb * 512;
    const float* ws = w_scales_t + rn * nb * 8;
    const std::int32_t* wsum = w_sum128_t + rn * nb * 8;
    for (std::size_t m0 = 0; m0 < M; m0 += 12) {
      const std::size_t tm = std::min<std::size_t>(12, M - m0);
      dispatchM12(tm, [&]<std::size_t Tm>() {
        __m256 acc_f[Tm];
        for (std::size_t k = 0; k < Tm; ++k) acc_f[k] = _mm256_setzero_ps();
        for (std::size_t b = 0; b < nb; ++b) {
          const std::int8_t* p = wp + b * 512;
          __m256i acc_i[Tm];
          for (std::size_t k = 0; k < Tm; ++k) acc_i[k] = _mm256_setzero_si256();
          for (std::size_t g = 0; g < 8; ++g) {
            const __m256i we = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + g * 64));
            const __m256i wo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + g * 64 + 32));
            for (std::size_t k = 0; k < Tm; ++k) {
              const std::uint8_t* xe = reinterpret_cast<const std::uint8_t*>(x_q_eo + (m0 + k) * K + b * 64 + g * 4);
              std::uint32_t ve = 0, vo = 0;
              std::memcpy(&ve, xe, 4);
              std::memcpy(&vo, xe + 32, 4);
              ve ^= 0x80808080u;
              vo ^= 0x80808080u;
              acc_i[k] = _mm256_dpbusd_epi32(acc_i[k], _mm256_set1_epi32(static_cast<int>(ve)), we);
              acc_i[k] = _mm256_dpbusd_epi32(acc_i[k], _mm256_set1_epi32(static_cast<int>(vo)), wo);
            }
          }
          const __m256 vws = _mm256_loadu_ps(ws + b * 8);
          const __m256i vwsum = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wsum + b * 8));
          for (std::size_t k = 0; k < Tm; ++k) {
            const __m256 vxs = _mm256_set1_ps(x_scales[(m0 + k) * nb + b]);
            const __m256 f = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc_i[k], vwsum));
            acc_f[k] = _mm256_fmadd_ps(f, _mm256_mul_ps(vws, vxs), acc_f[k]);
          }
        }
        for (std::size_t k = 0; k < Tm; ++k) {
          store8Avx512(m0 + k, r, row_end, bias, out, out_stride, 1.0f, false, acc_f[k]);
        }
      });
    }
  }
}

// --- LM-Head Score Tile Kernels (Q4, N8K8, N16K8) ---

void lmHeadQ4ScoreTileAvx512(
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
  const __m512i mask_lo = _mm512_set1_epi8(0x0F);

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
      __m128 acc4 = _mm_setzero_ps();
      for (std::size_t b = 0; b < nb; ++b) {
        const __m512i x64 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq + b * 64));
        const __m512i d0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpackQ4BlockTo64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq0 + b * 32)), mask_lo), x64);
        const __m512i d1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpackQ4BlockTo64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq1 + b * 32)), mask_lo), x64);
        const __m512i d2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpackQ4BlockTo64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq2 + b * 32)), mask_lo), x64);
        const __m512i d3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpackQ4BlockTo64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq3 + b * 32)), mask_lo), x64);
        const __m128i sum4 = _mm_sub_epi32(hsum4x512Epi32(d0, d1, d2, d3), _mm_set1_epi32(xsum[b]));
        const __m128 ws4 = _mm_setr_ps(ws0[b], ws1[b], ws2[b], ws3[b]);
        acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4), _mm_mul_ps(ws4, _mm_set1_ps(xs[b])), acc4);
      }
      _mm_storeu_ps(out_logits + (idx - begin), acc4);
    }
    for (; idx < end; ++idx) {
      const std::size_t v = shortlist_ids ? static_cast<std::size_t>(shortlist_ids[idx]) : idx;
      const std::uint8_t* wq = lm_q4 + v * row_qbytes;
      const float* ws = lm_scales + v * nb;
      float acc = 0.0f;
      for (std::size_t b = 0; b < nb; ++b) {
        const __m512i x64 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq + b * 64));
        const __m512i d = _mm512_dpbusd_epi32(_mm512_setzero_si512(), unpackQ4BlockTo64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq + b * 32)), mask_lo), x64);
        acc += static_cast<float>(hsum512Epi32(d) - xsum[b]) * (xs[b] * ws[b]);
      }
      out_logits[idx - begin] = acc;
    }
    return;
  }

  std::size_t idx = begin;
  for (; idx + 2 <= end; idx += 2) {
    const std::size_t v0 = shortlist_ids ? static_cast<std::size_t>(shortlist_ids[idx + 0]) : (idx + 0);
    const std::size_t v1 = shortlist_ids ? static_cast<std::size_t>(shortlist_ids[idx + 1]) : (idx + 1);
    const std::uint8_t* wq0 = lm_q4 + v0 * row_qbytes;
    const std::uint8_t* wq1 = lm_q4 + v1 * row_qbytes;
    const float* ws0 = lm_scales + v0 * nb;
    const float* ws1 = lm_scales + v1 * nb;
    alignas(16) float acc_t[2][32] = {};
    for (std::size_t b = 0; b < nb; ++b) {
      const __m512i w0 = unpackQ4BlockTo64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq0 + b * 32)), mask_lo);
      const __m512i w1 = unpackQ4BlockTo64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq1 + b * 32)), mask_lo);
      const __m128 vws0 = _mm_set1_ps(ws0[b]);
      const __m128 vws1 = _mm_set1_ps(ws1[b]);
      std::size_t k = 0;
      for (; k + 4 <= K_tile; k += 4) {
        __m512i d0[4], d1[4];
        for (std::size_t j = 0; j < 4; ++j) {
          const __m512i x64 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_eo[k + j] + b * 64));
          d0[j] = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w0, x64);
          d1[j] = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w1, x64);
        }
        const __m128i xsum4 = _mm_setr_epi32(
            x_sums8[k + 0][b], x_sums8[k + 1][b], x_sums8[k + 2][b], x_sums8[k + 3][b]);
        const __m128 xs4 = _mm_setr_ps(
            x_scales[k + 0][b], x_scales[k + 1][b], x_scales[k + 2][b], x_scales[k + 3][b]);
        const __m128 s0 = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4x512Epi32(d0[0], d0[1], d0[2], d0[3]), xsum4));
        const __m128 s1 = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4x512Epi32(d1[0], d1[1], d1[2], d1[3]), xsum4));
        _mm_store_ps(&acc_t[0][k], _mm_fmadd_ps(s0, _mm_mul_ps(xs4, vws0), _mm_load_ps(&acc_t[0][k])));
        _mm_store_ps(&acc_t[1][k], _mm_fmadd_ps(s1, _mm_mul_ps(xs4, vws1), _mm_load_ps(&acc_t[1][k])));
      }
      for (; k < K_tile; ++k) {
        const __m512i x64 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_eo[k] + b * 64));
        const std::int32_t xsum = x_sums8[k][b];
        const float xs = x_scales[k][b];
        acc_t[0][k] += static_cast<float>(hsum512Epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w0, x64)) - xsum) * (xs * ws0[b]);
        acc_t[1][k] += static_cast<float>(hsum512Epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w1, x64)) - xsum) * (xs * ws1[b]);
      }
    }
    for (std::size_t k = 0; k < K_tile; ++k) {
      out_logits[k * out_stride + (idx + 0 - begin)] = acc_t[0][k];
      out_logits[k * out_stride + (idx + 1 - begin)] = acc_t[1][k];
    }
  }
  for (; idx < end; ++idx) {
    const std::size_t v = shortlist_ids ? static_cast<std::size_t>(shortlist_ids[idx]) : idx;
    const std::uint8_t* wq = lm_q4 + v * row_qbytes;
    const float* ws = lm_scales + v * nb;
    alignas(16) float acc[32] = {};
    for (std::size_t b = 0; b < nb; ++b) {
      const __m512i w0 = unpackQ4BlockTo64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq + b * 32)), mask_lo);
      const float wsb = ws[b];
      for (std::size_t k = 0; k < K_tile; ++k) {
        const __m512i x64 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_eo[k] + b * 64));
        const std::int32_t dot = hsum512Epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w0, x64)) - x_sums8[k][b];
        acc[k] += static_cast<float>(dot) * (x_scales[k][b] * wsb);
      }
    }
    for (std::size_t k = 0; k < K_tile; ++k) out_logits[k * out_stride + (idx - begin)] = acc[k];
  }
}

void lmHeadN8K8ScoreTileAvx512(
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
  const __m512i mask_lo = _mm512_set1_epi8(0x0F);
  const __m256i mask_lo256 = _mm256_set1_epi8(0x0F);

  auto store16 = [&](std::size_t k, std::size_t r, __m512 val) noexcept {
    if (r + 16 <= end) {
      _mm512_storeu_ps(out_logits + k * out_stride + (r - begin), val);
    } else {
      const __mmask16 km = static_cast<__mmask16>((1u << (end - r)) - 1u);
      _mm512_mask_storeu_ps(out_logits + k * out_stride + (r - begin), km, val);
    }
  };
  auto store8 = [&](std::size_t k, std::size_t r, __m256 val) noexcept {
    if (r + 8 <= end) {
      _mm256_storeu_ps(out_logits + k * out_stride + (r - begin), val);
    } else {
      alignas(32) float tmp[8];
      _mm256_store_ps(tmp, val);
      for (std::size_t i = 0; r + i < end; ++i) out_logits[k * out_stride + (r - begin) + i] = tmp[i];
    }
  };

  std::size_t r = begin;
  for (; r + 16 <= end; r += 16) {
    const std::size_t rn = r / 8;
    const std::uint8_t* wp0 = w_n8k8 + rn * nb * 256;
    const std::uint8_t* wp1 = wp0 + nb * 256;
    const std::uint16_t* ws0 = w_scales_t + rn * nb * 8;
    const std::uint16_t* ws1 = ws0 + nb * 8;
    for (std::size_t k0 = 0; k0 < K_tile; k0 += 12) {
      const std::size_t tk = std::min<std::size_t>(12, K_tile - k0);
      dispatchM12(tk, [&]<std::size_t Tm>() {
        __m512 af[Tm];
        for (std::size_t j = 0; j < Tm; ++j) af[j] = _mm512_setzero_ps();
        for (std::size_t b = 0; b < nb; ++b) {
          const std::uint8_t* p0 = wp0 + b * 256;
          const std::uint8_t* p1 = wp1 + b * 256;
          if (b + 2 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(wp0 + (b + 2) * 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(wp1 + (b + 2) * 256), _MM_HINT_T0);
          }
          __m512i ai[Tm];
          for (std::size_t j = 0; j < Tm; ++j) ai[j] = _mm512_setzero_si512();
          for (std::size_t g = 0; g < 8; ++g) {
            const __m512i q = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + g * 32))),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + g * 32)), 1);
            const __m512i we = _mm512_and_si512(q, mask_lo);
            for (std::size_t j = 0; j < Tm; ++j) {
              std::int32_t ve;
              std::memcpy(&ve, x_q_eo[k0 + j] + b * 64 + g * 4, 4);
              ai[j] = _mm512_dpbusd_epi32(ai[j], we, _mm512_set1_epi32(ve));
            }
            const __m512i wo = _mm512_and_si512(_mm512_srli_epi16(q, 4), mask_lo);
            for (std::size_t j = 0; j < Tm; ++j) {
              std::int32_t vo;
              std::memcpy(&vo, x_q_eo[k0 + j] + b * 64 + 32 + g * 4, 4);
              ai[j] = _mm512_dpbusd_epi32(ai[j], wo, _mm512_set1_epi32(vo));
            }
          }
          const __m256i hs = _mm256_set_m128i(
              _mm_loadu_si128(reinterpret_cast<const __m128i*>(ws1 + b * 8)),
              _mm_loadu_si128(reinterpret_cast<const __m128i*>(ws0 + b * 8)));
          const __m512 vws = _mm512_cvtph_ps(hs);
          for (std::size_t j = 0; j < Tm; ++j) {
            const __m512i vxsum = _mm512_set1_epi32(x_sums8[k0 + j][b]);
            const __m512 vxs = _mm512_set1_ps(x_scales[k0 + j][b]);
            const __m512 f = _mm512_cvtepi32_ps(_mm512_sub_epi32(ai[j], vxsum));
            af[j] = _mm512_fmadd_ps(f, _mm512_mul_ps(vws, vxs), af[j]);
          }
        }
        for (std::size_t j = 0; j < Tm; ++j) store16(k0 + j, r, af[j]);
      });
    }
  }
  for (; r < end; r += 8) {
    const std::size_t rn = r / 8;
    const std::uint8_t* wp = w_n8k8 + rn * nb * 256;
    const std::uint16_t* ws = w_scales_t + rn * nb * 8;
    for (std::size_t k0 = 0; k0 < K_tile; k0 += 6) {
      const std::size_t tk = std::min<std::size_t>(6, K_tile - k0);
      dispatchM6(tk, [&]<std::size_t Tm>() {
        __m256 af[Tm];
        for (std::size_t j = 0; j < Tm; ++j) af[j] = _mm256_setzero_ps();
        for (std::size_t b = 0; b < nb; ++b) {
          const std::uint8_t* p = wp + b * 256;
          __m256i ai[Tm];
          for (std::size_t j = 0; j < Tm; ++j) ai[j] = _mm256_setzero_si256();
          for (std::size_t g = 0; g < 8; ++g) {
            const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + g * 32));
            const __m256i we = _mm256_and_si256(q, mask_lo256);
            const __m256i wo = _mm256_and_si256(_mm256_srli_epi16(q, 4), mask_lo256);
            for (std::size_t j = 0; j < Tm; ++j) {
              const std::int8_t* xq = x_q_eo[k0 + j] + b * 64 + g * 4;
              std::int32_t ve, vo;
              std::memcpy(&ve, xq, 4);
              std::memcpy(&vo, xq + 32, 4);
              ai[j] = _mm256_dpbusd_epi32(ai[j], we, _mm256_set1_epi32(ve));
              ai[j] = _mm256_dpbusd_epi32(ai[j], wo, _mm256_set1_epi32(vo));
            }
          }
          const __m256 vws = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws + b * 8)));
          for (std::size_t j = 0; j < Tm; ++j) {
            const __m256i vxsum = _mm256_set1_epi32(x_sums8[k0 + j][b]);
            const __m256 vxs = _mm256_set1_ps(x_scales[k0 + j][b]);
            const __m256 f = _mm256_cvtepi32_ps(_mm256_sub_epi32(ai[j], vxsum));
            af[j] = _mm256_fmadd_ps(f, _mm256_mul_ps(vws, vxs), af[j]);
          }
        }
        for (std::size_t j = 0; j < Tm; ++j) store8(k0 + j, r, af[j]);
      });
    }
  }
}

void lmHeadN16K8ScoreTileAvx512(
    const std::int8_t* const* x_q_eo,
    const float* const* x_scales,
    const std::int32_t* const* x_sums8,
    std::size_t K_tile,
    std::size_t H,
    const std::uint8_t* w_n16k8,
    const std::uint16_t* w_scales_t,
    std::size_t begin,
    std::size_t end,
    float* out_logits,
    std::size_t out_stride) noexcept {
  const std::size_t nb = H / 64;
  const __m512i mask_lo = _mm512_set1_epi8(0x0F);

  auto store16 = [&](std::size_t k, std::size_t r, __m512 val) noexcept {
    if (r + 16 <= end) {
      _mm512_storeu_ps(out_logits + k * out_stride + (r - begin), val);
    } else {
      const __mmask16 km = static_cast<__mmask16>((1u << (end - r)) - 1u);
      _mm512_mask_storeu_ps(out_logits + k * out_stride + (r - begin), km, val);
    }
  };

  std::size_t r = begin;
  if (K_tile >= 8 && K_tile <= 16) {
    Avx512BlisScratch& sc = avx512BlisScratch();
    alignas(64) float acc_lm[16][32];
    for (; r + 32 <= end; r += 32) {
      const std::size_t rn = r / 16;
      const std::uint8_t* wp0 = w_n16k8 + rn * nb * 512;
      const std::uint8_t* wp1 = wp0 + nb * 512;
      const std::uint16_t* ws0 = w_scales_t + rn * nb * 16;
      const std::uint16_t* ws1 = ws0 + nb * 16;
      for (std::size_t b0 = 0; b0 < nb; b0 += kAvx512BlisKcBlk) {
        const std::size_t b_end = std::min<std::size_t>(nb, b0 + kAvx512BlisKcBlk);
        const std::size_t kb_cnt = b_end - b0;
        const bool first_k = (b0 == 0);
        const bool last_k = (b_end == nb);
        unpackQ4N16K8BlisAvx512(wp0, wp1, ws0, ws1, b0, kb_cnt, true, sc);
        for (std::size_t k0 = 0; k0 < K_tile; k0 += 6) {
          const std::size_t tk = std::min<std::size_t>(6, K_tile - k0);
          dispatchM6(tk, [&]<std::size_t Tm>() {
            __m512 af0[Tm], af1[Tm];
            for (std::size_t j = 0; j < Tm; ++j) {
              if (first_k) {
                af0[j] = _mm512_setzero_ps();
                af1[j] = _mm512_setzero_ps();
              } else {
                af0[j] = _mm512_load_ps(acc_lm[k0 + j] + 0);
                af1[j] = _mm512_load_ps(acc_lm[k0 + j] + 16);
              }
            }
            for (std::size_t bi = 0; bi < kb_cnt; ++bi) {
              const std::size_t b = b0 + bi;
              __m512i a0[Tm], a1[Tm];
              for (std::size_t j = 0; j < Tm; ++j) {
                a0[j] = _mm512_setzero_si512();
                a1[j] = _mm512_setzero_si512();
              }
              for (std::size_t s = 0; s < 16; ++s) {
                const __m512i w0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sc.w_panel[bi][s][0]));
                const __m512i w1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(sc.w_panel[bi][s][1]));
                for (std::size_t j = 0; j < Tm; ++j) {
                  std::int32_t vx = 0;
                  std::memcpy(&vx, x_q_eo[k0 + j] + b * 64 + s * 4, 4);
                  const __m512i xvb = _mm512_set1_epi32(vx);
                  a0[j] = _mm512_dpbusd_epi32(a0[j], w0, xvb);
                  a1[j] = _mm512_dpbusd_epi32(a1[j], w1, xvb);
                }
              }
              const __m512 vws0 = _mm512_load_ps(sc.w_sc[bi][0]);
              const __m512 vws1 = _mm512_load_ps(sc.w_sc[bi][1]);
              for (std::size_t j = 0; j < Tm; ++j) {
                const __m512i vxsum = _mm512_set1_epi32(x_sums8[k0 + j][b]);
                const __m512 vxs = _mm512_set1_ps(x_scales[k0 + j][b]);
                const __m512 f0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(a0[j], vxsum));
                const __m512 f1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(a1[j], vxsum));
                af0[j] = _mm512_fmadd_ps(f0, _mm512_mul_ps(vws0, vxs), af0[j]);
                af1[j] = _mm512_fmadd_ps(f1, _mm512_mul_ps(vws1, vxs), af1[j]);
              }
            }
            for (std::size_t j = 0; j < Tm; ++j) {
              if (last_k) {
                store16(k0 + j, r + 0, af0[j]);
                store16(k0 + j, r + 16, af1[j]);
              } else {
                _mm512_store_ps(acc_lm[k0 + j] + 0, af0[j]);
                _mm512_store_ps(acc_lm[k0 + j] + 16, af1[j]);
              }
            }
          });
        }
      }
    }
  }
  for (; r < end; r += 16) {
    const std::size_t rn = r / 16;
    const std::uint8_t* wp = w_n16k8 + rn * nb * 512;
    const std::uint16_t* ws = w_scales_t + rn * nb * 16;
    for (std::size_t k0 = 0; k0 < K_tile; k0 += 12) {
      const std::size_t tk = std::min<std::size_t>(12, K_tile - k0);
      dispatchM12(tk, [&]<std::size_t Tm>() {
        __m512 af[Tm];
        for (std::size_t j = 0; j < Tm; ++j) af[j] = _mm512_setzero_ps();
        for (std::size_t b = 0; b < nb; ++b) {
          const std::uint8_t* p = wp + b * 512;
          if (b + 2 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(wp + (b + 2) * 512), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(wp + (b + 2) * 512 + 256), _MM_HINT_T0);
          }
          __m512i ai[Tm];
          for (std::size_t j = 0; j < Tm; ++j) ai[j] = _mm512_setzero_si512();
          for (std::size_t g = 0; g < 8; ++g) {
            const __m512i q = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p + g * 64));
            const __m512i we = _mm512_and_si512(q, mask_lo);
            for (std::size_t j = 0; j < Tm; ++j) {
              std::int32_t ve;
              std::memcpy(&ve, x_q_eo[k0 + j] + b * 64 + g * 4, 4);
              ai[j] = _mm512_dpbusd_epi32(ai[j], we, _mm512_set1_epi32(ve));
            }
            const __m512i wo = _mm512_and_si512(_mm512_srli_epi16(q, 4), mask_lo);
            for (std::size_t j = 0; j < Tm; ++j) {
              std::int32_t vo;
              std::memcpy(&vo, x_q_eo[k0 + j] + b * 64 + 32 + g * 4, 4);
              ai[j] = _mm512_dpbusd_epi32(ai[j], wo, _mm512_set1_epi32(vo));
            }
          }
          const __m512 vws = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws + b * 16)));
          for (std::size_t j = 0; j < Tm; ++j) {
            const __m512i vxsum = _mm512_set1_epi32(x_sums8[k0 + j][b]);
            const __m512 vxs = _mm512_set1_ps(x_scales[k0 + j][b]);
            const __m512 f = _mm512_cvtepi32_ps(_mm512_sub_epi32(ai[j], vxsum));
            af[j] = _mm512_fmadd_ps(f, _mm512_mul_ps(vws, vxs), af[j]);
          }
        }
        for (std::size_t j = 0; j < Tm; ++j) store16(k0 + j, r, af[j]);
      });
    }
  }
}

// --- 512-bit Flash-GQA (FP16 KV + INT8 KV) ---

namespace {

inline void gqaScanSegment128F16Avx512(
    const float q_buf[16][128],
    float o_buf[16][128],
    __m512& vm,
    __m512& vl,
    const std::uint16_t* k_head_base,
    const std::uint16_t* v_head_base,
    std::size_t t_begin,
    std::size_t t_end,
    std::size_t num_q_in_group,
    float scale) noexcept {
  const __m512 vscale = _mm512_set1_ps(scale);
  std::size_t t = t_begin;
  for (; t + 4 <= t_end; t += 4) {
    if (t + 8 <= t_end) {
      _mm_prefetch(reinterpret_cast<const char*>(k_head_base + (t + 4) * 128), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(v_head_base + (t + 4) * 128), _MM_HINT_T0);
    }
    alignas(64) float sc[4][16] = {};
    for (std::size_t u = 0; u < 4; ++u) {
      const std::uint16_t* kt = k_head_base + (t + u) * 128;
      __m512 kf[8];
      for (std::size_t d = 0; d < 8; ++d) {
        kf[d] = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(kt + d * 16)));
      }
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        __m512 s0 = _mm512_setzero_ps();
        __m512 s1 = _mm512_setzero_ps();
        for (std::size_t d = 0; d < 8; d += 2) {
          s0 = _mm512_fmadd_ps(_mm512_load_ps(q_buf[g] + d * 16), kf[d], s0);
          s1 = _mm512_fmadd_ps(_mm512_load_ps(q_buf[g] + (d + 1) * 16), kf[d + 1], s1);
        }
        sc[u][g] = hsum512Ps(_mm512_add_ps(s0, s1));
      }
    }
    const __m512 vs0 = _mm512_mul_ps(_mm512_load_ps(sc[0]), vscale);
    const __m512 vs1 = _mm512_mul_ps(_mm512_load_ps(sc[1]), vscale);
    const __m512 vs2 = _mm512_mul_ps(_mm512_load_ps(sc[2]), vscale);
    const __m512 vs3 = _mm512_mul_ps(_mm512_load_ps(sc[3]), vscale);
    const __m512 vmax4 = _mm512_max_ps(_mm512_max_ps(vs0, vs1), _mm512_max_ps(vs2, vs3));
    const __m512 vm_new = _mm512_max_ps(vm, vmax4);
    const __m512 valpha = fastExp512(_mm512_sub_ps(vm, vm_new));
    const __m512 vb0 = fastExp512(_mm512_sub_ps(vs0, vm_new));
    const __m512 vb1 = fastExp512(_mm512_sub_ps(vs1, vm_new));
    const __m512 vb2 = fastExp512(_mm512_sub_ps(vs2, vm_new));
    const __m512 vb3 = fastExp512(_mm512_sub_ps(vs3, vm_new));
    const __m512 bsum = _mm512_add_ps(_mm512_add_ps(vb0, vb1), _mm512_add_ps(vb2, vb3));
    vl = _mm512_fmadd_ps(vl, valpha, bsum);
    vm = vm_new;

    alignas(64) float alphas[16], b0[16], b1[16], b2[16], b3[16];
    _mm512_store_ps(alphas, valpha);
    _mm512_store_ps(b0, vb0);
    _mm512_store_ps(b1, vb1);
    _mm512_store_ps(b2, vb2);
    _mm512_store_ps(b3, vb3);
    const std::uint16_t* vt0 = v_head_base + (t + 0) * 128;
    const std::uint16_t* vt1 = v_head_base + (t + 1) * 128;
    const std::uint16_t* vt2 = v_head_base + (t + 2) * 128;
    const std::uint16_t* vt3 = v_head_base + (t + 3) * 128;
    for (std::size_t d = 0; d < 128; d += 16) {
      const __m512 v0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vt0 + d)));
      const __m512 v1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vt1 + d)));
      const __m512 v2 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vt2 + d)));
      const __m512 v3 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vt3 + d)));
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        __m512 vo = _mm512_mul_ps(_mm512_load_ps(o_buf[g] + d), _mm512_set1_ps(alphas[g]));
        vo = _mm512_fmadd_ps(_mm512_set1_ps(b0[g]), v0, vo);
        vo = _mm512_fmadd_ps(_mm512_set1_ps(b1[g]), v1, vo);
        vo = _mm512_fmadd_ps(_mm512_set1_ps(b2[g]), v2, vo);
        vo = _mm512_fmadd_ps(_mm512_set1_ps(b3[g]), v3, vo);
        _mm512_store_ps(o_buf[g] + d, vo);
      }
    }
  }
  for (; t < t_end; ++t) {
    const std::uint16_t* kt = k_head_base + t * 128;
    __m512 kf[8];
    for (std::size_t d = 0; d < 8; ++d) {
      kf[d] = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(kt + d * 16)));
    }
    alignas(64) float sc[16] = {};
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      __m512 s0 = _mm512_setzero_ps();
      __m512 s1 = _mm512_setzero_ps();
      for (std::size_t d = 0; d < 8; d += 2) {
        s0 = _mm512_fmadd_ps(_mm512_load_ps(q_buf[g] + d * 16), kf[d], s0);
        s1 = _mm512_fmadd_ps(_mm512_load_ps(q_buf[g] + (d + 1) * 16), kf[d + 1], s1);
      }
      sc[g] = hsum512Ps(_mm512_add_ps(s0, s1));
    }
    const __m512 vscore = _mm512_mul_ps(_mm512_load_ps(sc), vscale);
    const __m512 vm_new = _mm512_max_ps(vm, vscore);
    const __m512 valpha = fastExp512(_mm512_sub_ps(vm, vm_new));
    const __m512 vbeta = fastExp512(_mm512_sub_ps(vscore, vm_new));
    vl = _mm512_fmadd_ps(vl, valpha, vbeta);
    vm = vm_new;
    alignas(64) float alphas[16], betas[16];
    _mm512_store_ps(alphas, valpha);
    _mm512_store_ps(betas, vbeta);
    const std::uint16_t* vt = v_head_base + t * 128;
    for (std::size_t d = 0; d < 128; d += 16) {
      const __m512 vv = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vt + d)));
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        const __m512 vo = _mm512_load_ps(o_buf[g] + d);
        _mm512_store_ps(o_buf[g] + d,
                        _mm512_fmadd_ps(_mm512_set1_ps(betas[g]), vv,
                                        _mm512_mul_ps(vo, _mm512_set1_ps(alphas[g]))));
      }
    }
  }
}

inline void gqaScanSegment128I8Avx512(
    const float q_buf[16][128],
    float o_buf[16][128],
    __m512& vm,
    __m512& vl,
    const std::int8_t* k_head_base,
    const std::uint16_t* k_scales,
    const std::int8_t* v_head_base,
    const std::uint16_t* v_scales,
    std::size_t t_begin,
    std::size_t t_end,
    std::size_t num_q_in_group,
    float scale) noexcept {
  std::size_t t = t_begin;
  for (; t + 4 <= t_end; t += 4) {
    if (t + 8 <= t_end) {
      _mm_prefetch(reinterpret_cast<const char*>(k_head_base + (t + 4) * 128), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(v_head_base + (t + 4) * 128), _MM_HINT_T0);
    }
    alignas(64) float sc[4][16] = {};
    for (std::size_t u = 0; u < 4; ++u) {
      const std::int8_t* kt = k_head_base + (t + u) * 128;
      const float ks = scale * fp16ToFp32Scalar512(k_scales[t + u]);
      __m512 kf[8];
      for (std::size_t d = 0; d < 8; ++d) {
        kf[d] = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kt + d * 16))));
      }
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        __m512 s0 = _mm512_setzero_ps();
        __m512 s1 = _mm512_setzero_ps();
        for (std::size_t d = 0; d < 8; d += 2) {
          s0 = _mm512_fmadd_ps(_mm512_load_ps(q_buf[g] + d * 16), kf[d], s0);
          s1 = _mm512_fmadd_ps(_mm512_load_ps(q_buf[g] + (d + 1) * 16), kf[d + 1], s1);
        }
        sc[u][g] = hsum512Ps(_mm512_add_ps(s0, s1)) * ks;
      }
    }
    const __m512 vs0 = _mm512_load_ps(sc[0]);
    const __m512 vs1 = _mm512_load_ps(sc[1]);
    const __m512 vs2 = _mm512_load_ps(sc[2]);
    const __m512 vs3 = _mm512_load_ps(sc[3]);
    const __m512 vmax4 = _mm512_max_ps(_mm512_max_ps(vs0, vs1), _mm512_max_ps(vs2, vs3));
    const __m512 vm_new = _mm512_max_ps(vm, vmax4);
    const __m512 valpha = fastExp512(_mm512_sub_ps(vm, vm_new));
    const __m512 vb0 = fastExp512(_mm512_sub_ps(vs0, vm_new));
    const __m512 vb1 = fastExp512(_mm512_sub_ps(vs1, vm_new));
    const __m512 vb2 = fastExp512(_mm512_sub_ps(vs2, vm_new));
    const __m512 vb3 = fastExp512(_mm512_sub_ps(vs3, vm_new));
    const __m512 bsum = _mm512_add_ps(_mm512_add_ps(vb0, vb1), _mm512_add_ps(vb2, vb3));
    vl = _mm512_fmadd_ps(vl, valpha, bsum);
    vm = vm_new;

    const __m512 bv0 = _mm512_mul_ps(vb0, _mm512_set1_ps(fp16ToFp32Scalar512(v_scales[t + 0])));
    const __m512 bv1 = _mm512_mul_ps(vb1, _mm512_set1_ps(fp16ToFp32Scalar512(v_scales[t + 1])));
    const __m512 bv2 = _mm512_mul_ps(vb2, _mm512_set1_ps(fp16ToFp32Scalar512(v_scales[t + 2])));
    const __m512 bv3 = _mm512_mul_ps(vb3, _mm512_set1_ps(fp16ToFp32Scalar512(v_scales[t + 3])));
    alignas(64) float alphas[16], b0[16], b1[16], b2[16], b3[16];
    _mm512_store_ps(alphas, valpha);
    _mm512_store_ps(b0, bv0);
    _mm512_store_ps(b1, bv1);
    _mm512_store_ps(b2, bv2);
    _mm512_store_ps(b3, bv3);
    const std::int8_t* vt0 = v_head_base + (t + 0) * 128;
    const std::int8_t* vt1 = v_head_base + (t + 1) * 128;
    const std::int8_t* vt2 = v_head_base + (t + 2) * 128;
    const std::int8_t* vt3 = v_head_base + (t + 3) * 128;
    for (std::size_t d = 0; d < 128; d += 16) {
      const __m512 v0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(vt0 + d))));
      const __m512 v1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(vt1 + d))));
      const __m512 v2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(vt2 + d))));
      const __m512 v3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(vt3 + d))));
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        __m512 vo = _mm512_mul_ps(_mm512_load_ps(o_buf[g] + d), _mm512_set1_ps(alphas[g]));
        vo = _mm512_fmadd_ps(_mm512_set1_ps(b0[g]), v0, vo);
        vo = _mm512_fmadd_ps(_mm512_set1_ps(b1[g]), v1, vo);
        vo = _mm512_fmadd_ps(_mm512_set1_ps(b2[g]), v2, vo);
        vo = _mm512_fmadd_ps(_mm512_set1_ps(b3[g]), v3, vo);
        _mm512_store_ps(o_buf[g] + d, vo);
      }
    }
  }
  for (; t < t_end; ++t) {
    const std::int8_t* kt = k_head_base + t * 128;
    const float ks = scale * fp16ToFp32Scalar512(k_scales[t]);
    const float vs = fp16ToFp32Scalar512(v_scales[t]);
    __m512 kf[8];
    for (std::size_t d = 0; d < 8; ++d) {
      kf[d] = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kt + d * 16))));
    }
    alignas(64) float sc[16] = {};
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      __m512 s0 = _mm512_setzero_ps();
      __m512 s1 = _mm512_setzero_ps();
      for (std::size_t d = 0; d < 8; d += 2) {
        s0 = _mm512_fmadd_ps(_mm512_load_ps(q_buf[g] + d * 16), kf[d], s0);
        s1 = _mm512_fmadd_ps(_mm512_load_ps(q_buf[g] + (d + 1) * 16), kf[d + 1], s1);
      }
      sc[g] = hsum512Ps(_mm512_add_ps(s0, s1)) * ks;
    }
    const __m512 vscore = _mm512_load_ps(sc);
    const __m512 vm_new = _mm512_max_ps(vm, vscore);
    const __m512 valpha = fastExp512(_mm512_sub_ps(vm, vm_new));
    const __m512 vbeta = fastExp512(_mm512_sub_ps(vscore, vm_new));
    vl = _mm512_fmadd_ps(vl, valpha, vbeta);
    vm = vm_new;
    alignas(64) float alphas[16], betas[16];
    _mm512_store_ps(alphas, valpha);
    _mm512_store_ps(betas, _mm512_mul_ps(vbeta, _mm512_set1_ps(vs)));
    const std::int8_t* vt = v_head_base + t * 128;
    for (std::size_t d = 0; d < 128; d += 16) {
      const __m512 vv = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(vt + d))));
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        const __m512 vo = _mm512_load_ps(o_buf[g] + d);
        _mm512_store_ps(o_buf[g] + d,
                        _mm512_fmadd_ps(_mm512_set1_ps(betas[g]), vv,
                                        _mm512_mul_ps(vo, _mm512_set1_ps(alphas[g]))));
      }
    }
  }
}

}  // namespace

void gqaAttentionGroupF16PrefixAvx512(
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
  if (head_dim == 128 && num_q_in_group <= 16) {
    alignas(64) float q_buf[16][128];
    alignas(64) float o_buf[16][128];
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      std::memcpy(q_buf[g], q_token + (qh_start + g) * 128, 128 * sizeof(float));
      std::memset(o_buf[g], 0, 128 * sizeof(float));
    }
    __m512 vm = _mm512_set1_ps(-1e30f);
    __m512 vl = _mm512_setzero_ps();
    if (prefix_len > 0 && prefix_k_head && prefix_v_head) {
      gqaScanSegment128F16Avx512(q_buf, o_buf, vm, vl, prefix_k_head, prefix_v_head, 0, prefix_len, num_q_in_group, scale);
    }
    if (suffix_len > 0 && suffix_k_head && suffix_v_head) {
      gqaScanSegment128F16Avx512(q_buf, o_buf, vm, vl, suffix_k_head, suffix_v_head, 0, suffix_len, num_q_in_group, scale);
    }
    alignas(64) float l_arr[16];
    _mm512_store_ps(l_arr, vl);
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      const __m512 vinv = _mm512_set1_ps(l_arr[g] > 0.0f ? (1.0f / l_arr[g]) : 0.0f);
      float* dst = attn_token + (qh_start + g) * 128;
      for (std::size_t d = 0; d < 128; d += 16) {
        _mm512_storeu_ps(dst + d, _mm512_mul_ps(_mm512_load_ps(o_buf[g] + d), vinv));
      }
    }
    return;
  }

  std::vector<float> o_buf(num_q_in_group * head_dim, 0.0f);
  std::vector<float> m_arr(num_q_in_group, -1e30f);
  std::vector<float> l_arr(num_q_in_group, 0.0f);
  std::vector<float> kf(head_dim), vf(head_dim);
  auto scan_generic = [&](const std::uint16_t* kb, const std::uint16_t* vb, std::size_t len) {
    for (std::size_t t = 0; t < len; ++t) {
      const std::uint16_t* kt = kb + t * head_dim;
      const std::uint16_t* vt = vb + t * head_dim;
      for (std::size_t d = 0; d < head_dim; ++d) {
        kf[d] = fp16ToFp32Scalar512(kt[d]);
        vf[d] = fp16ToFp32Scalar512(vt[d]);
      }
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        const float score = dotF32Avx512(q_token + (qh_start + g) * head_dim, kf.data(), head_dim) * scale;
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
  if (prefix_len > 0 && prefix_k_head && prefix_v_head) scan_generic(prefix_k_head, prefix_v_head, prefix_len);
  if (suffix_len > 0 && suffix_k_head && suffix_v_head) scan_generic(suffix_k_head, suffix_v_head, suffix_len);
  for (std::size_t g = 0; g < num_q_in_group; ++g) {
    const float inv_l = l_arr[g] > 0.0f ? (1.0f / l_arr[g]) : 0.0f;
    float* dst = attn_token + (qh_start + g) * head_dim;
    const float* og = o_buf.data() + g * head_dim;
    for (std::size_t d = 0; d < head_dim; ++d) dst[d] = og[d] * inv_l;
  }
}

void gqaAttentionBatchGroupF16PrefixAvx512(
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
  if (head_dim != 128 || num_q_in_group > 16 || num_q_tokens <= 1) {
    for (std::size_t qt = 0; qt < num_q_tokens; ++qt) {
      gqaAttentionGroupF16PrefixAvx512(
          q_tokens[qt], prefix_k_head, prefix_v_head, prefix_len,
          suffix_k_head, suffix_v_head, q_valid_suffix_lens[qt],
          num_q_in_group, qh_start, head_dim, scale, attn_tokens[qt]);
    }
    return;
  }

  const __m512 vscale = _mm512_set1_ps(scale);
  for (std::size_t q0 = 0; q0 < num_q_tokens; q0 += 4) {
    const std::size_t qt_cnt = std::min<std::size_t>(4, num_q_tokens - q0);
    alignas(64) float q_buf[4][16][128];
    alignas(64) float o_buf[4][16][128];
    __m512 vm[4], vl[4];
    std::size_t tile_max_suf = 0;
    for (std::size_t q = 0; q < qt_cnt; ++q) {
      vm[q] = _mm512_set1_ps(-1e30f);
      vl[q] = _mm512_setzero_ps();
      tile_max_suf = std::max(tile_max_suf, q_valid_suffix_lens[q0 + q]);
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        std::memcpy(q_buf[q][g], q_tokens[q0 + q] + (qh_start + g) * 128, 128 * sizeof(float));
        std::memset(o_buf[q][g], 0, 128 * sizeof(float));
      }
    }

    auto process_kv = [&](const std::uint16_t* kb, const std::uint16_t* vb, std::size_t len, bool check_causal) {
      for (std::size_t t = 0; t < len; ++t) {
        const std::uint16_t* kt = kb + t * 128;
        const std::uint16_t* vt = vb + t * 128;
        if (t + 2 < len) {
          _mm_prefetch(reinterpret_cast<const char*>(kt + 256), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(vt + 256), _MM_HINT_T0);
        }
        __m512 kf[8], vf[8];
        for (std::size_t d = 0; d < 8; ++d) {
          kf[d] = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(kt + d * 16)));
          vf[d] = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vt + d * 16)));
        }
        for (std::size_t q = 0; q < qt_cnt; ++q) {
          if (check_causal && t >= q_valid_suffix_lens[q0 + q]) continue;
          alignas(64) float sc[16] = {};
          for (std::size_t g = 0; g < num_q_in_group; ++g) {
            __m512 s0 = _mm512_setzero_ps();
            __m512 s1 = _mm512_setzero_ps();
            for (std::size_t d = 0; d < 8; d += 2) {
              s0 = _mm512_fmadd_ps(_mm512_load_ps(q_buf[q][g] + d * 16), kf[d], s0);
              s1 = _mm512_fmadd_ps(_mm512_load_ps(q_buf[q][g] + (d + 1) * 16), kf[d + 1], s1);
            }
            sc[g] = hsum512Ps(_mm512_add_ps(s0, s1));
          }
          const __m512 vscore = _mm512_mul_ps(_mm512_load_ps(sc), vscale);
          const __m512 vm_new = _mm512_max_ps(vm[q], vscore);
          const __m512 valpha = fastExp512(_mm512_sub_ps(vm[q], vm_new));
          const __m512 vbeta = fastExp512(_mm512_sub_ps(vscore, vm_new));
          vl[q] = _mm512_fmadd_ps(vl[q], valpha, vbeta);
          vm[q] = vm_new;
          alignas(64) float alphas[16], betas[16];
          _mm512_store_ps(alphas, valpha);
          _mm512_store_ps(betas, vbeta);
          for (std::size_t g = 0; g < num_q_in_group; ++g) {
            const __m512 va = _mm512_set1_ps(alphas[g]);
            const __m512 vb = _mm512_set1_ps(betas[g]);
            for (std::size_t d = 0; d < 8; ++d) {
              const __m512 vo = _mm512_load_ps(o_buf[q][g] + d * 16);
              _mm512_store_ps(o_buf[q][g] + d * 16, _mm512_fmadd_ps(vb, vf[d], _mm512_mul_ps(vo, va)));
            }
          }
        }
      }
    };

    if (prefix_len > 0 && prefix_k_head && prefix_v_head) process_kv(prefix_k_head, prefix_v_head, prefix_len, false);
    const std::size_t suf_lim = std::min(max_suffix_len, tile_max_suf);
    if (suf_lim > 0 && suffix_k_head && suffix_v_head) process_kv(suffix_k_head, suffix_v_head, suf_lim, true);

    for (std::size_t q = 0; q < qt_cnt; ++q) {
      alignas(64) float l_arr[16];
      _mm512_store_ps(l_arr, vl[q]);
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        const __m512 vinv = _mm512_set1_ps(l_arr[g] > 0.0f ? (1.0f / l_arr[g]) : 0.0f);
        float* dst = attn_tokens[q0 + q] + (qh_start + g) * 128;
        for (std::size_t d = 0; d < 128; d += 16) {
          _mm512_storeu_ps(dst + d, _mm512_mul_ps(_mm512_load_ps(o_buf[q][g] + d), vinv));
        }
      }
    }
  }
}

void gqaAttentionSplitKF16PrefixAvx512(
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
  if (head_dim == 128 && num_q_in_group <= 16) {
    alignas(64) float q_buf[16][128];
    alignas(64) float o_buf[16][128];
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      std::memcpy(q_buf[g], q_token + (qh_start + g) * 128, 128 * sizeof(float));
      std::memset(o_buf[g], 0, 128 * sizeof(float));
    }
    __m512 vm = _mm512_set1_ps(-1e30f);
    __m512 vl = _mm512_setzero_ps();
    if (pos_begin < prefix_len && prefix_k_head && prefix_v_head) {
      const std::size_t pe = std::min(pos_end, prefix_len);
      if (pos_begin < pe) {
        gqaScanSegment128F16Avx512(q_buf, o_buf, vm, vl, prefix_k_head, prefix_v_head, pos_begin, pe, num_q_in_group, scale);
      }
    }
    if (pos_end > prefix_len && suffix_k_head && suffix_v_head) {
      const std::size_t sb = pos_begin > prefix_len ? (pos_begin - prefix_len) : 0;
      const std::size_t se = std::min(suffix_len, pos_end - prefix_len);
      if (sb < se) {
        gqaScanSegment128F16Avx512(q_buf, o_buf, vm, vl, suffix_k_head, suffix_v_head, sb, se, num_q_in_group, scale);
      }
    }
    alignas(64) float m_arr[16], l_arr[16];
    _mm512_store_ps(m_arr, vm);
    _mm512_store_ps(l_arr, vl);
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
    for (std::size_t d = 0; d < head_dim; ++d) {
      kf[d] = fp16ToFp32Scalar512(kt[d]);
      vf[d] = fp16ToFp32Scalar512(vt[d]);
    }
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      const float score = dotF32Avx512(q_token + (qh_start + g) * head_dim, kf.data(), head_dim) * scale;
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

void gqaAttentionGroupI8PrefixAvx512(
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
  if (head_dim == 128 && num_q_in_group <= 16) {
    alignas(64) float q_buf[16][128];
    alignas(64) float o_buf[16][128];
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      std::memcpy(q_buf[g], q_token + (qh_start + g) * 128, 128 * sizeof(float));
      std::memset(o_buf[g], 0, 128 * sizeof(float));
    }
    __m512 vm = _mm512_set1_ps(-1e30f);
    __m512 vl = _mm512_setzero_ps();
    if (prefix_len > 0 && prefix_k_head && prefix_v_head && prefix_k_scales && prefix_v_scales) {
      gqaScanSegment128I8Avx512(q_buf, o_buf, vm, vl, prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, 0, prefix_len, num_q_in_group, scale);
    }
    if (suffix_len > 0 && suffix_k_head && suffix_v_head && suffix_k_scales && suffix_v_scales) {
      gqaScanSegment128I8Avx512(q_buf, o_buf, vm, vl, suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, 0, suffix_len, num_q_in_group, scale);
    }
    alignas(64) float l_arr[16];
    _mm512_store_ps(l_arr, vl);
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      const __m512 vinv = _mm512_set1_ps(l_arr[g] > 0.0f ? (1.0f / l_arr[g]) : 0.0f);
      float* dst = attn_token + (qh_start + g) * 128;
      for (std::size_t d = 0; d < 128; d += 16) {
        _mm512_storeu_ps(dst + d, _mm512_mul_ps(_mm512_load_ps(o_buf[g] + d), vinv));
      }
    }
    return;
  }

  std::vector<float> o_buf(num_q_in_group * head_dim, 0.0f);
  std::vector<float> m_arr(num_q_in_group, -1e30f);
  std::vector<float> l_arr(num_q_in_group, 0.0f);
  std::vector<float> kf(head_dim), vf(head_dim);
  auto scan_generic = [&](const std::int8_t* kb, const std::uint16_t* ks_p,
                          const std::int8_t* vb, const std::uint16_t* vs_p, std::size_t len) {
    for (std::size_t t = 0; t < len; ++t) {
      const std::int8_t* kt = kb + t * head_dim;
      const std::int8_t* vt = vb + t * head_dim;
      const float ks = fp16ToFp32Scalar512(ks_p[t]);
      const float vs = fp16ToFp32Scalar512(vs_p[t]);
      for (std::size_t d = 0; d < head_dim; ++d) {
        kf[d] = static_cast<float>(kt[d]) * ks;
        vf[d] = static_cast<float>(vt[d]) * vs;
      }
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        const float score = dotF32Avx512(q_token + (qh_start + g) * head_dim, kf.data(), head_dim) * scale;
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
  if (prefix_len > 0 && prefix_k_head && prefix_v_head) scan_generic(prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, prefix_len);
  if (suffix_len > 0 && suffix_k_head && suffix_v_head) scan_generic(suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, suffix_len);
  for (std::size_t g = 0; g < num_q_in_group; ++g) {
    const float inv_l = l_arr[g] > 0.0f ? (1.0f / l_arr[g]) : 0.0f;
    float* dst = attn_token + (qh_start + g) * head_dim;
    const float* og = o_buf.data() + g * head_dim;
    for (std::size_t d = 0; d < head_dim; ++d) dst[d] = og[d] * inv_l;
  }
}

void gqaAttentionBatchGroupI8PrefixAvx512(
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
  if (head_dim != 128 || num_q_in_group > 16 || num_q_tokens <= 1) {
    for (std::size_t qt = 0; qt < num_q_tokens; ++qt) {
      gqaAttentionGroupI8PrefixAvx512(
          q_tokens[qt], prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, prefix_len,
          suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, q_valid_suffix_lens[qt],
          num_q_in_group, qh_start, head_dim, scale, attn_tokens[qt]);
    }
    return;
  }

  for (std::size_t q0 = 0; q0 < num_q_tokens; q0 += 4) {
    const std::size_t qt_cnt = std::min<std::size_t>(4, num_q_tokens - q0);
    alignas(64) float q_buf[4][16][128];
    alignas(64) float o_buf[4][16][128];
    __m512 vm[4], vl[4];
    std::size_t tile_max_suf = 0;
    for (std::size_t q = 0; q < qt_cnt; ++q) {
      vm[q] = _mm512_set1_ps(-1e30f);
      vl[q] = _mm512_setzero_ps();
      tile_max_suf = std::max(tile_max_suf, q_valid_suffix_lens[q0 + q]);
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        std::memcpy(q_buf[q][g], q_tokens[q0 + q] + (qh_start + g) * 128, 128 * sizeof(float));
        std::memset(o_buf[q][g], 0, 128 * sizeof(float));
      }
    }

    auto process_kv = [&](const std::int8_t* kb, const std::uint16_t* ks_p,
                          const std::int8_t* vb, const std::uint16_t* vs_p,
                          std::size_t len, bool check_causal) {
      for (std::size_t t = 0; t < len; ++t) {
        const std::int8_t* kt = kb + t * 128;
        const std::int8_t* vt = vb + t * 128;
        const float ks = scale * fp16ToFp32Scalar512(ks_p[t]);
        const float vs = fp16ToFp32Scalar512(vs_p[t]);
        if (t + 2 < len) {
          _mm_prefetch(reinterpret_cast<const char*>(kt + 256), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(vt + 256), _MM_HINT_T0);
        }
        __m512 kf[8], vf[8];
        for (std::size_t d = 0; d < 8; ++d) {
          kf[d] = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kt + d * 16))));
          vf[d] = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(vt + d * 16))));
        }
        for (std::size_t q = 0; q < qt_cnt; ++q) {
          if (check_causal && t >= q_valid_suffix_lens[q0 + q]) continue;
          alignas(64) float sc[16] = {};
          for (std::size_t g = 0; g < num_q_in_group; ++g) {
            __m512 s0 = _mm512_setzero_ps();
            __m512 s1 = _mm512_setzero_ps();
            for (std::size_t d = 0; d < 8; d += 2) {
              s0 = _mm512_fmadd_ps(_mm512_load_ps(q_buf[q][g] + d * 16), kf[d], s0);
              s1 = _mm512_fmadd_ps(_mm512_load_ps(q_buf[q][g] + (d + 1) * 16), kf[d + 1], s1);
            }
            sc[g] = hsum512Ps(_mm512_add_ps(s0, s1)) * ks;
          }
          const __m512 vscore = _mm512_load_ps(sc);
          const __m512 vm_new = _mm512_max_ps(vm[q], vscore);
          const __m512 valpha = fastExp512(_mm512_sub_ps(vm[q], vm_new));
          const __m512 vbeta = fastExp512(_mm512_sub_ps(vscore, vm_new));
          vl[q] = _mm512_fmadd_ps(vl[q], valpha, vbeta);
          vm[q] = vm_new;
          alignas(64) float alphas[16], betas[16];
          _mm512_store_ps(alphas, valpha);
          _mm512_store_ps(betas, _mm512_mul_ps(vbeta, _mm512_set1_ps(vs)));
          for (std::size_t g = 0; g < num_q_in_group; ++g) {
            const __m512 va = _mm512_set1_ps(alphas[g]);
            const __m512 vb = _mm512_set1_ps(betas[g]);
            for (std::size_t d = 0; d < 8; ++d) {
              const __m512 vo = _mm512_load_ps(o_buf[q][g] + d * 16);
              _mm512_store_ps(o_buf[q][g] + d * 16, _mm512_fmadd_ps(vb, vf[d], _mm512_mul_ps(vo, va)));
            }
          }
        }
      }
    };

    if (prefix_len > 0 && prefix_k_head && prefix_v_head && prefix_k_scales && prefix_v_scales) {
      process_kv(prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, prefix_len, false);
    }
    const std::size_t suf_lim = std::min(max_suffix_len, tile_max_suf);
    if (suf_lim > 0 && suffix_k_head && suffix_v_head && suffix_k_scales && suffix_v_scales) {
      process_kv(suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, suf_lim, true);
    }

    for (std::size_t q = 0; q < qt_cnt; ++q) {
      alignas(64) float l_arr[16];
      _mm512_store_ps(l_arr, vl[q]);
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        const __m512 vinv = _mm512_set1_ps(l_arr[g] > 0.0f ? (1.0f / l_arr[g]) : 0.0f);
        float* dst = attn_tokens[q0 + q] + (qh_start + g) * 128;
        for (std::size_t d = 0; d < 128; d += 16) {
          _mm512_storeu_ps(dst + d, _mm512_mul_ps(_mm512_load_ps(o_buf[q][g] + d), vinv));
        }
      }
    }
  }
}

void gqaAttentionSplitKI8PrefixAvx512(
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
  if (head_dim == 128 && num_q_in_group <= 16) {
    alignas(64) float q_buf[16][128];
    alignas(64) float o_buf[16][128];
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      std::memcpy(q_buf[g], q_token + (qh_start + g) * 128, 128 * sizeof(float));
      std::memset(o_buf[g], 0, 128 * sizeof(float));
    }
    __m512 vm = _mm512_set1_ps(-1e30f);
    __m512 vl = _mm512_setzero_ps();
    if (pos_begin < prefix_len && prefix_k_head && prefix_v_head && prefix_k_scales && prefix_v_scales) {
      const std::size_t pe = std::min(pos_end, prefix_len);
      if (pos_begin < pe) {
        gqaScanSegment128I8Avx512(q_buf, o_buf, vm, vl, prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, pos_begin, pe, num_q_in_group, scale);
      }
    }
    if (pos_end > prefix_len && suffix_k_head && suffix_v_head && suffix_k_scales && suffix_v_scales) {
      const std::size_t sb = pos_begin > prefix_len ? (pos_begin - prefix_len) : 0;
      const std::size_t se = std::min(suffix_len, pos_end - prefix_len);
      if (sb < se) {
        gqaScanSegment128I8Avx512(q_buf, o_buf, vm, vl, suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, sb, se, num_q_in_group, scale);
      }
    }
    alignas(64) float m_arr[16], l_arr[16];
    _mm512_store_ps(m_arr, vm);
    _mm512_store_ps(l_arr, vl);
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
    const float ks = fp16ToFp32Scalar512((is_pre ? prefix_k_scales : suffix_k_scales)[t]);
    const float vs = fp16ToFp32Scalar512((is_pre ? prefix_v_scales : suffix_v_scales)[t]);
    for (std::size_t d = 0; d < head_dim; ++d) {
      kf[d] = static_cast<float>(kt[d]) * ks;
      vf[d] = static_cast<float>(vt[d]) * vs;
    }
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      const float score = dotF32Avx512(q_token + (qh_start + g) * head_dim, kf.data(), head_dim) * scale;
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

// --- Q2_G16 AVX-512 Kernels (20B/blk raw, 160B/blk N8K16, 320B/blk N16K16) ---

namespace {

inline __m128i reduce512Lanes4Epi32(__m512i d) noexcept {
  const __m256i s256 = _mm256_add_epi32(_mm512_castsi512_si256(d), _mm512_extracti64x4_epi64(d, 1));
  return _mm_add_epi32(_mm256_castsi256_si128(s256), _mm256_extracti128_si256(s256, 1));
}

inline const std::int32_t* resolveXSums16Avx512(
    const std::int8_t* x_q_m4, std::size_t M, std::size_t K, const std::int32_t* x_sums16,
    std::vector<std::int32_t>& scratch) noexcept {
  if (x_sums16) return x_sums16;
  const std::size_t nb = K / 64;
  scratch.resize(M * nb * 4);
  const __m256i ones = _mm256_set1_epi16(1);
  for (std::size_t m = 0; m < M; ++m) {
    const std::int8_t* xm = x_q_m4 + m * K;
    std::int32_t* dst = scratch.data() + m * nb * 4;
    for (std::size_t b = 0; b < nb; ++b) {
      const std::int8_t* xb = xm + b * 64;
      const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + 0));
      const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + 16));
      const __m128i x2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + 32));
      const __m128i x3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + 48));
      const __m128i t0 = _mm_unpacklo_epi32(x0, x1);
      const __m128i t1 = _mm_unpackhi_epi32(x0, x1);
      const __m128i t2 = _mm_unpacklo_epi32(x2, x3);
      const __m128i t3 = _mm_unpackhi_epi32(x2, x3);
      const __m128i grp[4] = {
          _mm_unpacklo_epi64(t0, t2),
          _mm_unpackhi_epi64(t0, t2),
          _mm_unpacklo_epi64(t1, t3),
          _mm_unpackhi_epi64(t1, t3),
      };
      for (std::size_t g = 0; g < 4; ++g) {
        const __m256i sum32 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(grp[g]), ones);
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(sum32), _mm256_extracti128_si256(sum32, 1));
        s = _mm_hadd_epi32(s, s);
        s = _mm_hadd_epi32(s, s);
        dst[b * 4 + g] = _mm_cvtsi128_si32(s) * 2;
      }
    }
  }
  return scratch.data();
}

template <bool Fp16Scales>
MTRAN_AVX512_NOINLINE void matmulQ2G16RangeAvx512Impl(
    const std::int8_t* x_q_m4,
    const float* x_scales,
    const std::int32_t* x_sums16,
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
  const __m512i mask2 = _mm512_set1_epi8(0x03);
  const __m512i sh0246 = _mm512_set_epi32(6, 6, 6, 6, 4, 4, 4, 4, 2, 2, 2, 2, 0, 0, 0, 0);

  auto writeOut = [&](std::size_t m, std::size_t r, float v) noexcept {
    if (bias) v += bias[r];
    float& dst = out[m * out_stride + r];
    if (accum) dst += accum_weight * v;
    else dst = v;
  };
  auto rowBlockWeightedDot = [&](const std::uint8_t* blk, const __m512i& x64, const __m128i& xsum4) noexcept -> std::int32_t {
    const __m128i dot4 = reduce512Lanes4Epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), unpackQ2BlockTo64(blk, sh0246, mask2), x64));
    std::int32_t s32 = 0;
    std::memcpy(&s32, blk + 16, 4);
    const __m128i sub4 = _mm_cvtepi8_epi32(_mm_cvtsi32_si128(s32));
    const __m128i w4 = _mm_mullo_epi32(_mm_sub_epi32(dot4, xsum4), sub4);
    const __m128i h1 = _mm_hadd_epi32(w4, w4);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(h1, h1));
  };

  if (M == 1) {
    std::size_t r = row_begin;
    for (; r + 4 <= row_end; r += 4) {
      const std::uint8_t* wq0 = w_q2_g16 + (r + 0) * row_qbytes;
      const std::uint8_t* wq1 = w_q2_g16 + (r + 1) * row_qbytes;
      const std::uint8_t* wq2 = w_q2_g16 + (r + 2) * row_qbytes;
      const std::uint8_t* wq3 = w_q2_g16 + (r + 3) * row_qbytes;
      const std::size_t sb0 = (r + 0) * nb;
      const std::size_t sb1 = (r + 1) * nb;
      const std::size_t sb2 = (r + 2) * nb;
      const std::size_t sb3 = (r + 3) * nb;
      __m128 acc4 = _mm_setzero_ps();
      for (std::size_t b = 0; b < nb; ++b) {
        const __m512i x64 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_m4 + b * 64));
        const __m128i xsum4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_sums16 + b * 4));
        auto row_gdot = [&](const std::uint8_t* blk) noexcept {
          const __m128i dot4 = reduce512Lanes4Epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), unpackQ2BlockTo64(blk, sh0246, mask2), x64));
          std::int32_t s32 = 0;
          std::memcpy(&s32, blk + 16, 4);
          return _mm_mullo_epi32(_mm_sub_epi32(dot4, xsum4), _mm_cvtepi8_epi32(_mm_cvtsi32_si128(s32)));
        };
        const __m128i w0 = row_gdot(wq0 + b * 20);
        const __m128i w1 = row_gdot(wq1 + b * 20);
        const __m128i w2 = row_gdot(wq2 + b * 20);
        const __m128i w3 = row_gdot(wq3 + b * 20);
        const __m128i sum4 = _mm_hadd_epi32(_mm_hadd_epi32(w0, w1), _mm_hadd_epi32(w2, w3));
        const __m128 ws4 = loadScales4_512<Fp16Scales>(w_scales, sb0, sb1, sb2, sb3, b);
        acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4), _mm_mul_ps(ws4, _mm_set1_ps(x_scales[b])), acc4);
      }
      alignas(16) float res[4];
      _mm_store_ps(res, acc4);
      for (std::size_t i = 0; i < 4; ++i) writeOut(0, r + i, res[i]);
    }
    for (; r < row_end; ++r) {
      const std::uint8_t* wq = w_q2_g16 + r * row_qbytes;
      const std::size_t sb = r * nb;
      float acc = 0.0f;
      for (std::size_t b = 0; b < nb; ++b) {
        const __m512i x64 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_m4 + b * 64));
        const __m128i xsum4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_sums16 + b * 4));
        const std::int32_t bsum = rowBlockWeightedDot(wq + b * 20, x64, xsum4);
        acc += static_cast<float>(bsum) * (x_scales[b] * readScale512<Fp16Scales>(w_scales, sb + b));
      }
      writeOut(0, r, acc);
    }
    return;
  }

  for (std::size_t r = row_begin; r < row_end; ++r) {
    const std::uint8_t* wq = w_q2_g16 + r * row_qbytes;
    const std::size_t sb = r * nb;
    for (std::size_t m0 = 0; m0 < M; m0 += 16) {
      const std::size_t tile_m = std::min<std::size_t>(16, M - m0);
      alignas(64) float acc_t[16] = {};
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = wq + b * 20;
        const __m512i w64 = unpackQ2BlockTo64(blk, sh0246, mask2);
        std::int32_t s32 = 0;
        std::memcpy(&s32, blk + 16, 4);
        const __m128i sub4 = _mm_cvtepi8_epi32(_mm_cvtsi32_si128(s32));
        const float ws = readScale512<Fp16Scales>(w_scales, sb + b);
        const __m128 vws = _mm_set1_ps(ws);
        std::size_t k = 0;
        for (; k + 4 <= tile_m; k += 4) {
          const __m128i w0 = _mm_mullo_epi32(_mm_sub_epi32(reduce512Lanes4Epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w64, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_m4 + (m0 + k + 0) * K + b * 64)))), _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_sums16 + (m0 + k + 0) * nb * 4 + b * 4))), sub4);
          const __m128i w1 = _mm_mullo_epi32(_mm_sub_epi32(reduce512Lanes4Epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w64, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_m4 + (m0 + k + 1) * K + b * 64)))), _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_sums16 + (m0 + k + 1) * nb * 4 + b * 4))), sub4);
          const __m128i w2 = _mm_mullo_epi32(_mm_sub_epi32(reduce512Lanes4Epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w64, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_m4 + (m0 + k + 2) * K + b * 64)))), _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_sums16 + (m0 + k + 2) * nb * 4 + b * 4))), sub4);
          const __m128i w3 = _mm_mullo_epi32(_mm_sub_epi32(reduce512Lanes4Epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w64, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_m4 + (m0 + k + 3) * K + b * 64)))), _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_sums16 + (m0 + k + 3) * nb * 4 + b * 4))), sub4);
          const __m128i sum4 = _mm_hadd_epi32(_mm_hadd_epi32(w0, w1), _mm_hadd_epi32(w2, w3));
          const __m128 xs4 = _mm_setr_ps(
              x_scales[(m0 + k + 0) * nb + b], x_scales[(m0 + k + 1) * nb + b],
              x_scales[(m0 + k + 2) * nb + b], x_scales[(m0 + k + 3) * nb + b]);
          _mm_store_ps(acc_t + k, _mm_fmadd_ps(_mm_cvtepi32_ps(sum4), _mm_mul_ps(xs4, vws), _mm_load_ps(acc_t + k)));
        }
        for (; k < tile_m; ++k) {
          const __m512i x64 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q_m4 + (m0 + k) * K + b * 64));
          const __m128i xsum4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_sums16 + (m0 + k) * nb * 4 + b * 4));
          const __m128i wk = _mm_mullo_epi32(_mm_sub_epi32(reduce512Lanes4Epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w64, x64)), xsum4), sub4);
          const __m128i h1 = _mm_hadd_epi32(wk, wk);
          const std::int32_t bsum = _mm_cvtsi128_si32(_mm_hadd_epi32(h1, h1));
          acc_t[k] += static_cast<float>(bsum) * (x_scales[(m0 + k) * nb + b] * ws);
        }
      }
      for (std::size_t k = 0; k < tile_m; ++k) writeOut(m0 + k, r, acc_t[k]);
    }
  }
}

}  // namespace

void matmulQ2G16RangeAvx512(
    const std::int8_t* x_q_m4, const float* x_scales, const std::int32_t* x_sums16,
    std::size_t M, std::size_t K, const std::uint8_t* w_q2_g16, const void* w_scales, bool fp16_scales,
    const float* bias, std::size_t row_begin, std::size_t row_end,
    float* out, std::size_t out_stride, float accum_weight, bool accum) noexcept {
  if (fp16_scales) {
    matmulQ2G16RangeAvx512Impl<true>(x_q_m4, x_scales, x_sums16, M, K, w_q2_g16, w_scales, bias, row_begin, row_end, out, out_stride, accum_weight, accum);
  } else {
    matmulQ2G16RangeAvx512Impl<false>(x_q_m4, x_scales, x_sums16, M, K, w_q2_g16, w_scales, bias, row_begin, row_end, out, out_stride, accum_weight, accum);
  }
}

void matmulQ2G16N16K16RangeAvx512(
    const std::int8_t* x_q_m4, const float* x_scales, const std::int32_t* x_sums16,
    std::size_t M, std::size_t K, const std::uint8_t* w_n16k16, const std::uint16_t* w_scales_t,
    const float* bias, std::size_t row_begin, std::size_t row_end,
    float* out, std::size_t out_stride, float accum_weight, bool accum) noexcept {
  const std::size_t nb = K / 64;
  if (M >= 16) {
    runBlisN16LoopAvx512<true, 0>(
        x_q_m4, x_scales, nullptr, M, K, nb, 320, 16, w_n16k16, w_scales_t,
        row_begin, row_end, bias, out, out_stride, accum_weight, accum,
        [](const std::uint8_t* wp0, const std::uint8_t* wp1,
           const std::uint16_t* ws0, const std::uint16_t* ws1,
           std::size_t b0, std::size_t kb_cnt, bool dual, Avx512BlisScratch& sc) noexcept {
          unpackQ2G16N16K16BlisAvx512(wp0, wp1, ws0, ws1, b0, kb_cnt, dual, sc);
        });
    return;
  }

  const __m512i mask2 = _mm512_set1_epi8(0x03);
  if (M == 1) {
    std::size_t r = row_begin;
    for (; r + 32 <= row_end; r += 32) {
      const std::size_t rn = r / 16;
      const std::uint8_t* wp0 = w_n16k16 + rn * nb * 320;
      const std::uint8_t* wp1 = wp0 + nb * 320;
      const std::uint16_t* ws0 = w_scales_t + rn * nb * 16;
      const std::uint16_t* ws1 = ws0 + nb * 16;
      __m512 af0 = _mm512_setzero_ps(), af1 = _mm512_setzero_ps();
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* p0 = wp0 + b * 320;
        const std::uint8_t* p1 = wp1 + b * 320;
        if (b + 2 < nb) {
          _mm_prefetch(reinterpret_cast<const char*>(wp0 + (b + 2) * 320), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(wp1 + (b + 2) * 320), _MM_HINT_T0);
        }
        __m512i ai0 = _mm512_setzero_si512(), ai1 = _mm512_setzero_si512();
        for (std::size_t g = 0; g < 4; ++g) {
          const __m512i q0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p0 + g * 64));
          const __m512i q1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p1 + g * 64));
          __m512i ag0 = _mm512_setzero_si512(), ag1 = _mm512_setzero_si512();
          for (std::size_t lane = 0; lane < 4; ++lane) {
            std::int32_t vx = 0;
            std::memcpy(&vx, x_q_m4 + b * 64 + lane * 16 + g * 4, 4);
            const __m512i xvb = _mm512_set1_epi32(vx);
            const __m512i w0 = (lane == 0) ? _mm512_and_si512(q0, mask2) : _mm512_and_si512(_mm512_srli_epi16(q0, static_cast<int>(lane * 2)), mask2);
            const __m512i w1 = (lane == 0) ? _mm512_and_si512(q1, mask2) : _mm512_and_si512(_mm512_srli_epi16(q1, static_cast<int>(lane * 2)), mask2);
            ag0 = _mm512_dpbusd_epi32(ag0, w0, xvb);
            ag1 = _mm512_dpbusd_epi32(ag1, w1, xvb);
          }
          const __m512i xsum = _mm512_set1_epi32(x_sums16[b * 4 + g]);
          const __m512i s0 = _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + 256 + g * 16)));
          const __m512i s1 = _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + 256 + g * 16)));
          ai0 = _mm512_add_epi32(ai0, _mm512_mullo_epi32(_mm512_sub_epi32(ag0, xsum), s0));
          ai1 = _mm512_add_epi32(ai1, _mm512_mullo_epi32(_mm512_sub_epi32(ag1, xsum), s1));
        }
        const __m512 vxs = _mm512_set1_ps(x_scales[b]);
        const __m512 vws0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws0 + b * 16)));
        const __m512 vws1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws1 + b * 16)));
        af0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ai0), _mm512_mul_ps(vws0, vxs), af0);
        af1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ai1), _mm512_mul_ps(vws1, vxs), af1);
      }
      store16Avx512(0, r + 0, row_end, bias, out, out_stride, accum_weight, accum, af0);
      store16Avx512(0, r + 16, row_end, bias, out, out_stride, accum_weight, accum, af1);
    }
    for (; r < row_end; r += 16) {
      const std::size_t rn = r / 16;
      const std::uint8_t* wp = w_n16k16 + rn * nb * 320;
      const std::uint16_t* ws = w_scales_t + rn * nb * 16;
      __m512 af = _mm512_setzero_ps();
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* p = wp + b * 320;
        __m512i ai = _mm512_setzero_si512();
        for (std::size_t g = 0; g < 4; ++g) {
          const __m512i q = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p + g * 64));
          __m512i ag = _mm512_setzero_si512();
          for (std::size_t lane = 0; lane < 4; ++lane) {
            std::int32_t vx = 0;
            std::memcpy(&vx, x_q_m4 + b * 64 + lane * 16 + g * 4, 4);
            const __m512i w = (lane == 0) ? _mm512_and_si512(q, mask2) : _mm512_and_si512(_mm512_srli_epi16(q, static_cast<int>(lane * 2)), mask2);
            ag = _mm512_dpbusd_epi32(ag, w, _mm512_set1_epi32(vx));
          }
          const __m512i xsum = _mm512_set1_epi32(x_sums16[b * 4 + g]);
          const __m512i s = _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 256 + g * 16)));
          ai = _mm512_add_epi32(ai, _mm512_mullo_epi32(_mm512_sub_epi32(ag, xsum), s));
        }
        const __m512 vws = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws + b * 16)));
        af = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ai), _mm512_mul_ps(vws, _mm512_set1_ps(x_scales[b])), af);
      }
      store16Avx512(0, r, row_end, bias, out, out_stride, accum_weight, accum, af);
    }
    return;
  }

  for (std::size_t r = row_begin; r < row_end; r += 16) {
    const std::size_t rn = r / 16;
    const std::uint8_t* wp = w_n16k16 + rn * nb * 320;
    const std::uint16_t* ws = w_scales_t + rn * nb * 16;
    for (std::size_t m0 = 0; m0 < M; m0 += 6) {
      const std::size_t tm = std::min<std::size_t>(6, M - m0);
      dispatchM6(tm, [&]<std::size_t Tm>() {
        __m512 af[Tm];
        for (std::size_t k = 0; k < Tm; ++k) af[k] = _mm512_setzero_ps();
        for (std::size_t b = 0; b < nb; ++b) {
          const std::uint8_t* p = wp + b * 320;
          __m512i ai[Tm];
          for (std::size_t k = 0; k < Tm; ++k) ai[k] = _mm512_setzero_si512();
          for (std::size_t g = 0; g < 4; ++g) {
            const __m512i q = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p + g * 64));
            __m512i ag[Tm];
            for (std::size_t k = 0; k < Tm; ++k) ag[k] = _mm512_setzero_si512();
            for (std::size_t lane = 0; lane < 4; ++lane) {
              const __m512i w = (lane == 0) ? _mm512_and_si512(q, mask2) : _mm512_and_si512(_mm512_srli_epi16(q, static_cast<int>(lane * 2)), mask2);
              for (std::size_t k = 0; k < Tm; ++k) {
                std::int32_t vx = 0;
                std::memcpy(&vx, x_q_m4 + (m0 + k) * K + b * 64 + lane * 16 + g * 4, 4);
                ag[k] = _mm512_dpbusd_epi32(ag[k], w, _mm512_set1_epi32(vx));
              }
            }
            const __m512i sub_g = _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 256 + g * 16)));
            for (std::size_t k = 0; k < Tm; ++k) {
              const __m512i xsum = _mm512_set1_epi32(x_sums16[(m0 + k) * nb * 4 + b * 4 + g]);
              ai[k] = _mm512_add_epi32(ai[k], _mm512_mullo_epi32(_mm512_sub_epi32(ag[k], xsum), sub_g));
            }
          }
          const __m512 vws = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws + b * 16)));
          for (std::size_t k = 0; k < Tm; ++k) {
            af[k] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ai[k]), _mm512_mul_ps(vws, _mm512_set1_ps(x_scales[(m0 + k) * nb + b])), af[k]);
          }
        }
        for (std::size_t k = 0; k < Tm; ++k) store16Avx512(m0 + k, r, row_end, bias, out, out_stride, accum_weight, accum, af[k]);
      });
    }
  }
}

void matmulQ2G16N8K16RangeAvx512(
    const std::int8_t* x_q_m4, const float* x_scales, const std::int32_t* x_sums16,
    std::size_t M, std::size_t K, const std::uint8_t* w_n8k16, const std::uint16_t* w_scales_t,
    const float* bias, std::size_t row_begin, std::size_t row_end,
    float* out, std::size_t out_stride, float accum_weight, bool accum) noexcept {
  const std::size_t nb = K / 64;
  const __m512i mask2 = _mm512_set1_epi8(0x03);
  const __m256i mask2_256 = _mm256_set1_epi8(0x03);
  std::size_t r = row_begin;

  if (M >= 16) {
    Avx512BlisScratch& sc = avx512BlisScratch();
    if (sc.acc_buf.size() < M * 32) sc.acc_buf.resize(M * 32);
    const __m512i ones = _mm512_set1_epi8(1);
    const __m512i twos = _mm512_set1_epi8(2);
    const __m512i rep4 = _mm512_set1_epi32(0x01010101);
    const __m512i zero = _mm512_setzero_si512();
    auto pack_n8_pair = [&](const std::uint8_t* pa, const std::uint8_t* pb, const std::uint16_t* sa, const std::uint16_t* sb, std::size_t bi, std::size_t panel_idx) noexcept {
      __m512i wsum = _mm512_setzero_si512();
      for (std::size_t g = 0; g < 4; ++g) {
        std::int64_t s0 = 0, s1 = 0;
        std::memcpy(&s0, pa + 128 + g * 8, 8);
        std::memcpy(&s1, pb + 128 + g * 8, 8);
        const __m128i s_both = _mm_set_epi64x(s1, s0);
        const __m512i sub_u32 = _mm512_cvtepu8_epi32(s_both);
        const __m512i sub_rep = _mm512_mullo_epi32(sub_u32, rep4);
        const __m512i neg2s = _mm512_sub_epi8(zero, _mm512_add_epi8(sub_rep, sub_rep));
        const __m512i q = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa + g * 32))),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb + g * 32)), 1);
        auto do_lane = [&]<int Lane>() noexcept {
          const __m512i w = (Lane == 0) ? _mm512_and_si512(q, mask2) : _mm512_and_si512(_mm512_srli_epi16(q, Lane * 2), mask2);
          const __mmask64 m0 = _mm512_test_epi8_mask(w, ones);
          const __mmask64 m1 = _mm512_testn_epi8_mask(w, twos);
          __m512i wi8 = _mm512_maskz_mov_epi8(m0, sub_rep);
          wi8 = _mm512_mask_add_epi8(wi8, m1, wi8, neg2s);
          wsum = _mm512_dpbusd_epi32(wsum, ones, wi8);
          _mm512_store_si512(reinterpret_cast<__m512i*>(sc.w_panel[bi][Lane * 4 + g][panel_idx]), wi8);
        };
        do_lane.template operator()<0>();
        do_lane.template operator()<1>();
        do_lane.template operator()<2>();
        do_lane.template operator()<3>();
      }
      _mm512_store_si512(reinterpret_cast<__m512i*>(sc.w_sum128[bi][panel_idx]), _mm512_slli_epi32(wsum, 7));
      _mm512_store_ps(sc.w_sc[bi][panel_idx], _mm512_cvtph_ps(_mm256_set_m128i(
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(sb)),
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(sa)))));
    };
    for (; r + 32 <= row_end; r += 32) {
      const std::size_t rn = r / 8;
      const std::uint8_t* wp0 = w_n8k16 + rn * nb * 160;
      const std::uint8_t* wp1 = wp0 + nb * 160;
      const std::uint8_t* wp2 = wp1 + nb * 160;
      const std::uint8_t* wp3 = wp2 + nb * 160;
      const std::uint16_t* ws0 = w_scales_t + rn * nb * 8;
      const std::uint16_t* ws1 = ws0 + nb * 8;
      const std::uint16_t* ws2 = ws1 + nb * 8;
      const std::uint16_t* ws3 = ws2 + nb * 8;
      for (std::size_t b0 = 0; b0 < nb; b0 += kAvx512BlisKcBlk) {
        const std::size_t b_end = std::min<std::size_t>(nb, b0 + kAvx512BlisKcBlk);
        const std::size_t kb_cnt = b_end - b0;
        const bool first_k = (b0 == 0), last_k = (b_end == nb);
        prepareXu8BlisAvx512(x_q_m4, M, K, b0, kb_cnt, sc);
        for (std::size_t bi = 0; bi < kb_cnt; ++bi) {
          const std::size_t b = b0 + bi;
          pack_n8_pair(wp0 + b * 160, wp1 + b * 160, ws0 + b * 8, ws1 + b * 8, bi, 0);
          pack_n8_pair(wp2 + b * 160, wp3 + b * 160, ws2 + b * 8, ws3 + b * 8, bi, 1);
        }
        for (std::size_t m0 = 0; m0 < M; m0 += 6) {
          const std::size_t tm = std::min<std::size_t>(6, M - m0);
          dispatchM6(tm, [&]<std::size_t Tm>() {
            if (first_k && last_k) runBlisNr32MicroAvx512<true, 0, Tm, true, true>(sc, x_q_m4, x_scales, nullptr, K, nb, m0, b0, kb_cnt, sc.acc_buf.data(), r, row_end, bias, out, out_stride, accum_weight, accum);
            else if (first_k) runBlisNr32MicroAvx512<true, 0, Tm, true, false>(sc, x_q_m4, x_scales, nullptr, K, nb, m0, b0, kb_cnt, sc.acc_buf.data(), r, row_end, bias, out, out_stride, accum_weight, accum);
            else if (last_k) runBlisNr32MicroAvx512<true, 0, Tm, false, true>(sc, x_q_m4, x_scales, nullptr, K, nb, m0, b0, kb_cnt, sc.acc_buf.data(), r, row_end, bias, out, out_stride, accum_weight, accum);
            else runBlisNr32MicroAvx512<true, 0, Tm, false, false>(sc, x_q_m4, x_scales, nullptr, K, nb, m0, b0, kb_cnt, sc.acc_buf.data(), r, row_end, bias, out, out_stride, accum_weight, accum);
          });
        }
      }
    }
    for (; r + 16 <= row_end; r += 16) {
      const std::size_t rn = r / 8;
      const std::uint8_t* wp0 = w_n8k16 + rn * nb * 160;
      const std::uint8_t* wp1 = wp0 + nb * 160;
      const std::uint16_t* ws0 = w_scales_t + rn * nb * 8;
      const std::uint16_t* ws1 = ws0 + nb * 8;
      for (std::size_t b0 = 0; b0 < nb; b0 += kAvx512BlisKcBlk) {
        const std::size_t b_end = std::min<std::size_t>(nb, b0 + kAvx512BlisKcBlk);
        const std::size_t kb_cnt = b_end - b0;
        const bool first_k = (b0 == 0), last_k = (b_end == nb);
        prepareXu8BlisAvx512(x_q_m4, M, K, b0, kb_cnt, sc);
        for (std::size_t bi = 0; bi < kb_cnt; ++bi) {
          const std::size_t b = b0 + bi;
          pack_n8_pair(wp0 + b * 160, wp1 + b * 160, ws0 + b * 8, ws1 + b * 8, bi, 0);
        }
        for (std::size_t m0 = 0; m0 < M; m0 += 12) {
          const std::size_t tm = std::min<std::size_t>(12, M - m0);
          dispatchM12(tm, [&]<std::size_t Tm>() {
            if (first_k && last_k) runBlisNr16MicroAvx512<true, 0, Tm, true, true>(sc, x_q_m4, x_scales, nullptr, K, nb, m0, b0, kb_cnt, sc.acc_buf.data(), r, row_end, bias, out, out_stride, accum_weight, accum);
            else if (first_k) runBlisNr16MicroAvx512<true, 0, Tm, true, false>(sc, x_q_m4, x_scales, nullptr, K, nb, m0, b0, kb_cnt, sc.acc_buf.data(), r, row_end, bias, out, out_stride, accum_weight, accum);
            else if (last_k) runBlisNr16MicroAvx512<true, 0, Tm, false, true>(sc, x_q_m4, x_scales, nullptr, K, nb, m0, b0, kb_cnt, sc.acc_buf.data(), r, row_end, bias, out, out_stride, accum_weight, accum);
            else runBlisNr16MicroAvx512<true, 0, Tm, false, false>(sc, x_q_m4, x_scales, nullptr, K, nb, m0, b0, kb_cnt, sc.acc_buf.data(), r, row_end, bias, out, out_stride, accum_weight, accum);
          });
        }
      }
    }
    if (r >= row_end) return;
  }

  thread_local std::vector<std::int32_t> xsum_tl;
  x_sums16 = resolveXSums16Avx512(x_q_m4, M, K, x_sums16, xsum_tl);

  for (; r + 16 <= row_end; r += 16) {
    const std::size_t rn = r / 8;
    const std::uint8_t* wp0 = w_n8k16 + rn * nb * 160;
    const std::uint8_t* wp1 = wp0 + nb * 160;
    const std::uint16_t* ws0 = w_scales_t + rn * nb * 8;
    const std::uint16_t* ws1 = ws0 + nb * 8;
    for (std::size_t m0 = 0; m0 < M; m0 += 6) {
      const std::size_t tm = std::min<std::size_t>(6, M - m0);
      dispatchM6(tm, [&]<std::size_t Tm>() {
        __m512 af[Tm];
        for (std::size_t k = 0; k < Tm; ++k) af[k] = _mm512_setzero_ps();
        for (std::size_t b = 0; b < nb; ++b) {
          const std::uint8_t* p0 = wp0 + b * 160;
          const std::uint8_t* p1 = wp1 + b * 160;
          __m512i ai[Tm];
          for (std::size_t k = 0; k < Tm; ++k) ai[k] = _mm512_setzero_si512();
          for (std::size_t g = 0; g < 4; ++g) {
            const __m512i q = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + g * 32))),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + g * 32)), 1);
            __m512i ag[Tm];
            for (std::size_t k = 0; k < Tm; ++k) ag[k] = _mm512_setzero_si512();
            for (std::size_t lane = 0; lane < 4; ++lane) {
              const __m512i w = (lane == 0) ? _mm512_and_si512(q, mask2) : _mm512_and_si512(_mm512_srli_epi16(q, static_cast<int>(lane * 2)), mask2);
              for (std::size_t k = 0; k < Tm; ++k) {
                std::int32_t vx = 0;
                std::memcpy(&vx, x_q_m4 + (m0 + k) * K + b * 64 + lane * 16 + g * 4, 4);
                ag[k] = _mm512_dpbusd_epi32(ag[k], w, _mm512_set1_epi32(vx));
              }
            }
            std::int64_t s0 = 0, s1 = 0;
            std::memcpy(&s0, p0 + 128 + g * 8, 8);
            std::memcpy(&s1, p1 + 128 + g * 8, 8);
            const __m512i sub_g = _mm512_cvtepi8_epi32(_mm_set_epi64x(s1, s0));
            for (std::size_t k = 0; k < Tm; ++k) {
              const __m512i xsum = _mm512_set1_epi32(x_sums16[(m0 + k) * nb * 4 + b * 4 + g]);
              ai[k] = _mm512_add_epi32(ai[k], _mm512_mullo_epi32(_mm512_sub_epi32(ag[k], xsum), sub_g));
            }
          }
          const __m256i hs = _mm256_set_m128i(
              _mm_loadu_si128(reinterpret_cast<const __m128i*>(ws1 + b * 8)),
              _mm_loadu_si128(reinterpret_cast<const __m128i*>(ws0 + b * 8)));
          const __m512 vws = _mm512_cvtph_ps(hs);
          for (std::size_t k = 0; k < Tm; ++k) {
            af[k] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ai[k]), _mm512_mul_ps(vws, _mm512_set1_ps(x_scales[(m0 + k) * nb + b])), af[k]);
          }
        }
        for (std::size_t k = 0; k < Tm; ++k) store16Avx512(m0 + k, r, row_end, bias, out, out_stride, accum_weight, accum, af[k]);
      });
    }
  }
  for (; r < row_end; r += 8) {
    const std::size_t rn = r / 8;
    const std::uint8_t* wp = w_n8k16 + rn * nb * 160;
    const std::uint16_t* ws = w_scales_t + rn * nb * 8;
    for (std::size_t m0 = 0; m0 < M; m0 += 6) {
      const std::size_t tm = std::min<std::size_t>(6, M - m0);
      dispatchM6(tm, [&]<std::size_t Tm>() {
        __m256 af[Tm];
        for (std::size_t k = 0; k < Tm; ++k) af[k] = _mm256_setzero_ps();
        for (std::size_t b = 0; b < nb; ++b) {
          const std::uint8_t* p = wp + b * 160;
          __m256i ai[Tm];
          for (std::size_t k = 0; k < Tm; ++k) ai[k] = _mm256_setzero_si256();
          for (std::size_t g = 0; g < 4; ++g) {
            const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + g * 32));
            __m256i ag[Tm];
            for (std::size_t k = 0; k < Tm; ++k) ag[k] = _mm256_setzero_si256();
            for (std::size_t lane = 0; lane < 4; ++lane) {
              const __m256i w = (lane == 0) ? _mm256_and_si256(q, mask2_256) : _mm256_and_si256(_mm256_srli_epi16(q, static_cast<int>(lane * 2)), mask2_256);
              for (std::size_t k = 0; k < Tm; ++k) {
                std::int32_t vx = 0;
                std::memcpy(&vx, x_q_m4 + (m0 + k) * K + b * 64 + lane * 16 + g * 4, 4);
                ag[k] = _mm256_dpbusd_epi32(ag[k], w, _mm256_set1_epi32(vx));
              }
            }
            const __m256i sub_g = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 128 + g * 8)));
            for (std::size_t k = 0; k < Tm; ++k) {
              const __m256i xsum = _mm256_set1_epi32(x_sums16[(m0 + k) * nb * 4 + b * 4 + g]);
              ai[k] = _mm256_add_epi32(ai[k], _mm256_mullo_epi32(_mm256_sub_epi32(ag[k], xsum), sub_g));
            }
          }
          const __m256 vws = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws + b * 8)));
          for (std::size_t k = 0; k < Tm; ++k) {
            af[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ai[k]), _mm256_mul_ps(vws, _mm256_set1_ps(x_scales[(m0 + k) * nb + b])), af[k]);
          }
        }
        for (std::size_t k = 0; k < Tm; ++k) store8Avx512(m0 + k, r, row_end, bias, out, out_stride, accum_weight, accum, af[k]);
      });
    }
  }
}

}  // namespace mtran::hy_mt3::ops::detail
