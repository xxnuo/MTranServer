// Compile this TU with -mavx2 -mavxvnni -mfma -mf16c (or /arch:AVX2 + clang flags).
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

inline std::int32_t hsum256Epi32Vnni(__m256i v) noexcept {
  const __m128i lo = _mm256_castsi256_si128(v);
  const __m128i hi = _mm256_extracti128_si256(v, 1);
  __m128i s = _mm_add_epi32(lo, hi);
  s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
  s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
  return _mm_cvtsi128_si32(s);
}

// Horizontal sum of 4 __m256i vectors avoiding port-5-only vphaddd.
inline __m128i hsum4x256Epi32Vnni(__m256i d0, __m256i d1, __m256i d2, __m256i d3) noexcept {
  const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(d0, d1), _mm256_unpackhi_epi32(d0, d1));
  const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(d2, d3), _mm256_unpackhi_epi32(d2, d3));
  const __m256i sum8 = _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
  return _mm_add_epi32(_mm256_castsi256_si128(sum8), _mm256_extracti128_si256(sum8, 1));
}

template <bool Fp16Scales>
inline float readScale(const void* scales, std::size_t idx) noexcept {
  if constexpr (Fp16Scales) {
    const std::uint16_t h = static_cast<const std::uint16_t*>(scales)[idx];
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
  } else {
    return static_cast<const float*>(scales)[idx];
  }
}

template <bool Fp16Scales>
inline __m128 loadScales4(const void* scales, std::size_t sb0, std::size_t sb1, std::size_t sb2, std::size_t sb3, std::size_t b) noexcept {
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
inline __m256 loadScales8(const void* scales, const std::size_t* sb, std::size_t b) noexcept {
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

#if defined(__GNUC__) || defined(__clang__)
#define MTRAN_NOINLINE __attribute__((noinline))
#else
#define MTRAN_NOINLINE
#endif

template <bool Fp16Scales>
MTRAN_NOINLINE void matmulQ4Block64M1Vnni(
    const std::int8_t* x_q_eo,
    const float* x_scales,
    const std::int32_t* x_sums8,
    std::size_t K,
    const std::uint8_t* w_q4,
    const void* w_scales,
    const float* bias,
    std::size_t row_begin,
    std::size_t row_end,
    float* out,
    float accum_weight,
    bool accum) noexcept {
  const std::size_t nb = K / 64;
  const std::size_t row_qbytes = nb * 32;
  const __m256i mask_lo = _mm256_set1_epi8(0x0F);

  auto writeOut0 = [&](std::size_t r, float v) noexcept {
    if (bias) v += bias[r];
    float& dst = out[r];
    if (accum) dst += accum_weight * v;
    else dst = v;
  };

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
      const __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q_eo + b * 64));
      const __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q_eo + b * 64 + 32));

      const __m256i p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq0 + b * 32));
      __m256i d0 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_and_si256(p0, mask_lo), xe);
      d0 = _mm256_dpbusd_avx_epi32(d0, _mm256_and_si256(_mm256_srli_epi16(p0, 4), mask_lo), xo);

      const __m256i p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq1 + b * 32));
      __m256i d1 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_and_si256(p1, mask_lo), xe);
      d1 = _mm256_dpbusd_avx_epi32(d1, _mm256_and_si256(_mm256_srli_epi16(p1, 4), mask_lo), xo);

      const __m256i p2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq2 + b * 32));
      __m256i d2 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_and_si256(p2, mask_lo), xe);
      d2 = _mm256_dpbusd_avx_epi32(d2, _mm256_and_si256(_mm256_srli_epi16(p2, 4), mask_lo), xo);

      const __m256i p3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq3 + b * 32));
      __m256i d3 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_and_si256(p3, mask_lo), xe);
      d3 = _mm256_dpbusd_avx_epi32(d3, _mm256_and_si256(_mm256_srli_epi16(p3, 4), mask_lo), xo);

      const __m128i sum4 = _mm_sub_epi32(hsum4x256Epi32Vnni(d0, d1, d2, d3), _mm_set1_epi32(x_sums8[b]));
      const __m128 ws4 = loadScales4<Fp16Scales>(w_scales, sb0, sb1, sb2, sb3, b);
      acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4), _mm_mul_ps(ws4, _mm_set1_ps(x_scales[b])), acc4);
    }
    alignas(16) float res[4];
    _mm_store_ps(res, acc4);
    writeOut0(r + 0, res[0]);
    writeOut0(r + 1, res[1]);
    writeOut0(r + 2, res[2]);
    writeOut0(r + 3, res[3]);
  }
  for (; r < row_end; ++r) {
    const std::uint8_t* wq = w_q4 + r * row_qbytes;
    const std::size_t sb = r * nb;
    float acc = 0.0f;
    for (std::size_t b = 0; b < nb; ++b) {
      const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq + b * 32));
      const __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q_eo + b * 64));
      const __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q_eo + b * 64 + 32));
      __m256i d = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_and_si256(p, mask_lo), xe);
      d = _mm256_dpbusd_avx_epi32(d, _mm256_and_si256(_mm256_srli_epi16(p, 4), mask_lo), xo);
      const std::int32_t dot = hsum256Epi32Vnni(d) - x_sums8[b];
      acc += static_cast<float>(dot) * (x_scales[b] * readScale<Fp16Scales>(w_scales, sb + b));
    }
    writeOut0(r, acc);
  }
}

template <bool Fp16Scales>
MTRAN_NOINLINE void matmulQ4Block64MultiVnni(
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
  const __m256i mask_lo = _mm256_set1_epi8(0x0F);

  auto writeOut = [&](std::size_t m, std::size_t r, float v) noexcept {
    if (bias) v += bias[r];
    float& dst = out[m * out_stride + r];
    if (accum) dst += accum_weight * v;
    else dst = v;
  };

  if (M == 2) {
    // Specialized 4 rows x 2 tokens register-only fast path (zero stack tile buffer).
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
      __m128 acc01 = _mm_setzero_ps();  // [r0_t0, r0_t1, r1_t0, r1_t1]
      __m128 acc23 = _mm_setzero_ps();  // [r2_t0, r2_t1, r3_t0, r3_t1]
      for (std::size_t b = 0; b < nb; ++b) {
        const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q_eo + 0 * K + b * 64));
        const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q_eo + 0 * K + b * 64 + 32));
        const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q_eo + 1 * K + b * 64));
        const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q_eo + 1 * K + b * 64 + 32));
        const __m128i xsum01 = _mm_setr_epi32(
            x_sums8[0 * nb + b], x_sums8[1 * nb + b], x_sums8[0 * nb + b], x_sums8[1 * nb + b]);
        const __m128 xs01 = _mm_setr_ps(
            x_scales[0 * nb + b], x_scales[1 * nb + b], x_scales[0 * nb + b], x_scales[1 * nb + b]);
        const __m128 ws4 = loadScales4<Fp16Scales>(w_scales, sb0, sb1, sb2, sb3, b);

        auto dotPair = [&](const std::uint8_t* wa, const std::uint8_t* wb) noexcept -> __m128 {
          const __m256i pa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wa + b * 32));
          const __m256i pb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb + b * 32));
          const __m256i wea = _mm256_and_si256(pa, mask_lo);
          const __m256i woa = _mm256_and_si256(_mm256_srli_epi16(pa, 4), mask_lo);
          const __m256i web = _mm256_and_si256(pb, mask_lo);
          const __m256i wob = _mm256_and_si256(_mm256_srli_epi16(pb, 4), mask_lo);
          const __m256i da0 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), wea, xe0), woa, xo0);
          const __m256i da1 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), wea, xe1), woa, xo1);
          const __m256i db0 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), web, xe0), wob, xo0);
          const __m256i db1 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), web, xe1), wob, xo1);
          return _mm_cvtepi32_ps(_mm_sub_epi32(hsum4x256Epi32Vnni(da0, da1, db0, db1), xsum01));
        };

        const __m128 ws01 = _mm_shuffle_ps(ws4, ws4, _MM_SHUFFLE(1, 1, 0, 0));
        const __m128 ws23 = _mm_shuffle_ps(ws4, ws4, _MM_SHUFFLE(3, 3, 2, 2));
        acc01 = _mm_fmadd_ps(dotPair(wq0, wq1), _mm_mul_ps(xs01, ws01), acc01);
        acc23 = _mm_fmadd_ps(dotPair(wq2, wq3), _mm_mul_ps(xs01, ws23), acc23);
      }
      alignas(16) float v01[4], v23[4];
      _mm_store_ps(v01, acc01);
      _mm_store_ps(v23, acc23);
      writeOut(0, r + 0, v01[0]);
      writeOut(1, r + 0, v01[1]);
      writeOut(0, r + 1, v01[2]);
      writeOut(1, r + 1, v01[3]);
      writeOut(0, r + 2, v23[0]);
      writeOut(1, r + 2, v23[1]);
      writeOut(0, r + 3, v23[2]);
      writeOut(1, r + 3, v23[3]);
    }
    for (; r < row_end; ++r) {
      const std::uint8_t* wq = w_q4 + r * row_qbytes;
      const std::size_t sb = r * nb;
      float acc0 = 0.0f, acc1 = 0.0f;
      for (std::size_t b = 0; b < nb; ++b) {
        const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq + b * 32));
        const __m256i we = _mm256_and_si256(p, mask_lo);
        const __m256i wo = _mm256_and_si256(_mm256_srli_epi16(p, 4), mask_lo);
        const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q_eo + 0 * K + b * 64));
        const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q_eo + 0 * K + b * 64 + 32));
        const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q_eo + 1 * K + b * 64));
        const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q_eo + 1 * K + b * 64 + 32));
        const __m256i d0 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we, xe0), wo, xo0);
        const __m256i d1 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we, xe1), wo, xo1);
        const __m128i xsum2 = _mm_setr_epi32(x_sums8[0 * nb + b], x_sums8[1 * nb + b], 0, 0);
        const __m128i s = _mm_sub_epi32(hsum4x256Epi32Vnni(d0, d1, _mm256_setzero_si256(), _mm256_setzero_si256()), xsum2);
        const float ws_b = readScale<Fp16Scales>(w_scales, sb + b);
        acc0 += static_cast<float>(_mm_cvtsi128_si32(s)) * (x_scales[0 * nb + b] * ws_b);
        acc1 += static_cast<float>(_mm_extract_epi32(s, 1)) * (x_scales[1 * nb + b] * ws_b);
      }
      writeOut(0, r, acc0);
      writeOut(1, r, acc1);
    }
    return;
  }

  // M >= 3: pinned-X 8-row and 4-row microkernels reusing 4/3/2 tokens in YMMs across all rows.
  auto runRowTile = [&](std::size_t r, std::size_t nr) noexcept {
    // nr is 4 or 8
    const std::uint8_t* wq[8];
    std::size_t sb[8];
    for (std::size_t i = 0; i < nr; ++i) {
      wq[i] = w_q4 + (r + i) * row_qbytes;
      sb[i] = (r + i) * nb;
    }
    for (std::size_t m0 = 0; m0 < M; m0 += 16) {
      const std::size_t tile_m = std::min<std::size_t>(16, M - m0);
      alignas(16) float acc_t[8][16] = {};
      for (std::size_t b = 0; b < nb; ++b) {
        alignas(16) float ws_arr[8];
        _mm_store_ps(ws_arr, loadScales4<Fp16Scales>(w_scales, sb[0], sb[1], sb[2], sb[3], b));
        if (nr == 8) {
          _mm_store_ps(ws_arr + 4, loadScales4<Fp16Scales>(w_scales, sb[4], sb[5], sb[6], sb[7], b));
        }

        std::size_t k = 0;
        for (; k + 4 <= tile_m; k += 4) {
          const std::int8_t* xq0 = x_q_eo + (m0 + k + 0) * K + b * 64;
          const std::int8_t* xq1 = x_q_eo + (m0 + k + 1) * K + b * 64;
          const std::int8_t* xq2 = x_q_eo + (m0 + k + 2) * K + b * 64;
          const std::int8_t* xq3 = x_q_eo + (m0 + k + 3) * K + b * 64;
          const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq0));
          const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq0 + 32));
          const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq1));
          const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq1 + 32));
          const __m256i xe2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq2));
          const __m256i xo2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq2 + 32));
          const __m256i xe3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq3));
          const __m256i xo3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq3 + 32));
          const __m128i xsum4 = _mm_setr_epi32(
              x_sums8[(m0 + k + 0) * nb + b], x_sums8[(m0 + k + 1) * nb + b],
              x_sums8[(m0 + k + 2) * nb + b], x_sums8[(m0 + k + 3) * nb + b]);
          const __m128 xs4 = _mm_setr_ps(
              x_scales[(m0 + k + 0) * nb + b], x_scales[(m0 + k + 1) * nb + b],
              x_scales[(m0 + k + 2) * nb + b], x_scales[(m0 + k + 3) * nb + b]);

          for (std::size_t row = 0; row < nr; ++row) {
            const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq[row] + b * 32));
            const __m256i we = _mm256_and_si256(p, mask_lo);
            const __m256i wo = _mm256_and_si256(_mm256_srli_epi16(p, 4), mask_lo);
            const __m256i d0 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we, xe0), wo, xo0);
            const __m256i d1 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we, xe1), wo, xo1);
            const __m256i d2 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we, xe2), wo, xo2);
            const __m256i d3 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we, xe3), wo, xo3);
            const __m128 s = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4x256Epi32Vnni(d0, d1, d2, d3), xsum4));
            const __m128 vws = _mm_set1_ps(ws_arr[row]);
            _mm_store_ps(&acc_t[row][k], _mm_fmadd_ps(s, _mm_mul_ps(xs4, vws), _mm_load_ps(&acc_t[row][k])));
          }
        }
        if (k + 3 <= tile_m) {
          const std::int8_t* xq0 = x_q_eo + (m0 + k + 0) * K + b * 64;
          const std::int8_t* xq1 = x_q_eo + (m0 + k + 1) * K + b * 64;
          const std::int8_t* xq2 = x_q_eo + (m0 + k + 2) * K + b * 64;
          const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq0));
          const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq0 + 32));
          const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq1));
          const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq1 + 32));
          const __m256i xe2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq2));
          const __m256i xo2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq2 + 32));
          const __m128i xsum3 = _mm_setr_epi32(
              x_sums8[(m0 + k + 0) * nb + b], x_sums8[(m0 + k + 1) * nb + b],
              x_sums8[(m0 + k + 2) * nb + b], 0);
          const __m128 xs3 = _mm_setr_ps(
              x_scales[(m0 + k + 0) * nb + b], x_scales[(m0 + k + 1) * nb + b],
              x_scales[(m0 + k + 2) * nb + b], 0.0f);
          for (std::size_t row = 0; row < nr; ++row) {
            const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq[row] + b * 32));
            const __m256i we = _mm256_and_si256(p, mask_lo);
            const __m256i wo = _mm256_and_si256(_mm256_srli_epi16(p, 4), mask_lo);
            const __m256i d0 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we, xe0), wo, xo0);
            const __m256i d1 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we, xe1), wo, xo1);
            const __m256i d2 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we, xe2), wo, xo2);
            const __m128 s = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4x256Epi32Vnni(d0, d1, d2, _mm256_setzero_si256()), xsum3));
            alignas(16) float delta[4];
            _mm_store_ps(delta, _mm_mul_ps(s, _mm_mul_ps(xs3, _mm_set1_ps(ws_arr[row]))));
            acc_t[row][k + 0] += delta[0];
            acc_t[row][k + 1] += delta[1];
            acc_t[row][k + 2] += delta[2];
          }
          k += 3;
        } else if (k + 2 <= tile_m) {
          const std::int8_t* xq0 = x_q_eo + (m0 + k + 0) * K + b * 64;
          const std::int8_t* xq1 = x_q_eo + (m0 + k + 1) * K + b * 64;
          const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq0));
          const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq0 + 32));
          const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq1));
          const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq1 + 32));
          const __m128i xsum2 = _mm_setr_epi32(
              x_sums8[(m0 + k + 0) * nb + b], x_sums8[(m0 + k + 1) * nb + b],
              x_sums8[(m0 + k + 0) * nb + b], x_sums8[(m0 + k + 1) * nb + b]);
          const __m128 xs2 = _mm_setr_ps(
              x_scales[(m0 + k + 0) * nb + b], x_scales[(m0 + k + 1) * nb + b],
              x_scales[(m0 + k + 0) * nb + b], x_scales[(m0 + k + 1) * nb + b]);
          for (std::size_t row = 0; row < nr; row += 2) {
            const __m256i pa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq[row] + b * 32));
            const __m256i pb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq[row + 1] + b * 32));
            const __m256i wea = _mm256_and_si256(pa, mask_lo);
            const __m256i woa = _mm256_and_si256(_mm256_srli_epi16(pa, 4), mask_lo);
            const __m256i web = _mm256_and_si256(pb, mask_lo);
            const __m256i wob = _mm256_and_si256(_mm256_srli_epi16(pb, 4), mask_lo);
            const __m256i da0 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), wea, xe0), woa, xo0);
            const __m256i da1 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), wea, xe1), woa, xo1);
            const __m256i db0 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), web, xe0), wob, xo0);
            const __m256i db1 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), web, xe1), wob, xo1);
            const __m128 ws2 = _mm_setr_ps(ws_arr[row], ws_arr[row], ws_arr[row + 1], ws_arr[row + 1]);
            const __m128 s = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4x256Epi32Vnni(da0, da1, db0, db1), xsum2));
            alignas(16) float delta[4];
            _mm_store_ps(delta, _mm_mul_ps(s, _mm_mul_ps(xs2, ws2)));
            acc_t[row + 0][k + 0] += delta[0];
            acc_t[row + 0][k + 1] += delta[1];
            acc_t[row + 1][k + 0] += delta[2];
            acc_t[row + 1][k + 1] += delta[3];
          }
          k += 2;
        }
        if (k < tile_m) {
          const std::int8_t* xq0 = x_q_eo + (m0 + k) * K + b * 64;
          const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq0));
          const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq0 + 32));
          const __m128i xsum1 = _mm_set1_epi32(x_sums8[(m0 + k) * nb + b]);
          const __m128 xs1 = _mm_set1_ps(x_scales[(m0 + k) * nb + b]);
          for (std::size_t row = 0; row < nr; row += 4) {
            const __m256i p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq[row + 0] + b * 32));
            const __m256i p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq[row + 1] + b * 32));
            const __m256i p2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq[row + 2] + b * 32));
            const __m256i p3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq[row + 3] + b * 32));
            const __m256i d0 = _mm256_dpbusd_avx_epi32(
                _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_and_si256(p0, mask_lo), xe0),
                _mm256_and_si256(_mm256_srli_epi16(p0, 4), mask_lo), xo0);
            const __m256i d1 = _mm256_dpbusd_avx_epi32(
                _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_and_si256(p1, mask_lo), xe0),
                _mm256_and_si256(_mm256_srli_epi16(p1, 4), mask_lo), xo0);
            const __m256i d2 = _mm256_dpbusd_avx_epi32(
                _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_and_si256(p2, mask_lo), xe0),
                _mm256_and_si256(_mm256_srli_epi16(p2, 4), mask_lo), xo0);
            const __m256i d3 = _mm256_dpbusd_avx_epi32(
                _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_and_si256(p3, mask_lo), xe0),
                _mm256_and_si256(_mm256_srli_epi16(p3, 4), mask_lo), xo0);
            const __m128 ws4 = _mm_load_ps(ws_arr + row);
            const __m128 s = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4x256Epi32Vnni(d0, d1, d2, d3), xsum1));
            alignas(16) float delta[4];
            _mm_store_ps(delta, _mm_mul_ps(s, _mm_mul_ps(xs1, ws4)));
            acc_t[row + 0][k] += delta[0];
            acc_t[row + 1][k] += delta[1];
            acc_t[row + 2][k] += delta[2];
            acc_t[row + 3][k] += delta[3];
          }
        }
      }
      for (std::size_t row = 0; row < nr; ++row) {
        for (std::size_t k = 0; k < tile_m; ++k) {
          writeOut(m0 + k, r + row, acc_t[row][k]);
        }
      }
    }
  };

  std::size_t r = row_begin;
  for (; r + 8 <= row_end; r += 8) runRowTile(r, 8);
  for (; r + 4 <= row_end; r += 4) runRowTile(r, 4);
  for (; r < row_end; ++r) {
    const std::uint8_t* wq = w_q4 + r * row_qbytes;
    const std::size_t sb = r * nb;
    for (std::size_t m0 = 0; m0 < M; m0 += 32) {
      const std::size_t tile_m = std::min<std::size_t>(32, M - m0);
      alignas(16) float acc_t[32] = {};
      for (std::size_t b = 0; b < nb; ++b) {
        const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq + b * 32));
        const __m256i we = _mm256_and_si256(p, mask_lo);
        const __m256i wo = _mm256_and_si256(_mm256_srli_epi16(p, 4), mask_lo);
        const float ws_b = readScale<Fp16Scales>(w_scales, sb + b);
        const __m128 vws = _mm_set1_ps(ws_b);
        std::size_t k = 0;
        for (; k + 4 <= tile_m; k += 4) {
          __m256i d[4];
          for (std::size_t j = 0; j < 4; ++j) {
            const std::int8_t* xq = x_q_eo + (m0 + k + j) * K + b * 64;
            d[j] = _mm256_dpbusd_avx_epi32(
                _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq))),
                wo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32)));
          }
          const __m128i xsum4 = _mm_setr_epi32(
              x_sums8[(m0 + k + 0) * nb + b], x_sums8[(m0 + k + 1) * nb + b],
              x_sums8[(m0 + k + 2) * nb + b], x_sums8[(m0 + k + 3) * nb + b]);
          const __m128 xs4 = _mm_setr_ps(
              x_scales[(m0 + k + 0) * nb + b], x_scales[(m0 + k + 1) * nb + b],
              x_scales[(m0 + k + 2) * nb + b], x_scales[(m0 + k + 3) * nb + b]);
          const __m128 s = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4x256Epi32Vnni(d[0], d[1], d[2], d[3]), xsum4));
          _mm_store_ps(&acc_t[k], _mm_fmadd_ps(s, _mm_mul_ps(xs4, vws), _mm_load_ps(&acc_t[k])));
        }
        for (; k < tile_m; ++k) {
          const std::int8_t* xq = x_q_eo + (m0 + k) * K + b * 64;
          __m256i d = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq)));
          d = _mm256_dpbusd_avx_epi32(d, wo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32)));
          const std::int32_t dot = hsum256Epi32Vnni(d) - x_sums8[(m0 + k) * nb + b];
          acc_t[k] += static_cast<float>(dot) * (x_scales[(m0 + k) * nb + b] * ws_b);
        }
      }
      for (std::size_t k = 0; k < tile_m; ++k) writeOut(m0 + k, r, acc_t[k]);
    }
  }
}

template <bool Fp16Scales>
inline void matmulQ4Block64RangeVnniImpl(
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
  if (M == 1) {
    matmulQ4Block64M1Vnni<Fp16Scales>(
        x_q_eo, x_scales, x_sums8, K, w_q4, w_scales, bias,
        row_begin, row_end, out, accum_weight, accum);
  } else {
    matmulQ4Block64MultiVnni<Fp16Scales>(
        x_q_eo, x_scales, x_sums8, M, K, w_q4, w_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
  }
}

template <bool Fp16Scales>
MTRAN_NOINLINE void matmulQ2Block64M1Vnni(
    const std::int8_t* x_q_m4,
    const float* x_scales,
    const std::int32_t* x_sums2,
    std::size_t K,
    const std::uint8_t* w_q2,
    const void* w_scales,
    const float* bias,
    std::size_t row_begin,
    std::size_t row_end,
    float* out,
    float accum_weight,
    bool accum) noexcept {
  const std::size_t nb = K / 64;
  const std::size_t row_qbytes = nb * 16;
  const __m256i mask2_256 = _mm256_set1_epi8(0x03);
  const __m256i sh01 = _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2);
  const __m256i sh23 = _mm256_setr_epi32(4, 4, 4, 4, 6, 6, 6, 6);

  auto unpackQ2Fast = [&](const std::uint8_t* ptr, __m256i& w01, __m256i& w23) noexcept {
    const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr));
    const __m256i pr = _mm256_set_m128i(p, p);
    w01 = _mm256_and_si256(_mm256_srlv_epi32(pr, sh01), mask2_256);
    w23 = _mm256_and_si256(_mm256_srlv_epi32(pr, sh23), mask2_256);
  };

  auto writeOut0 = [&](std::size_t r, float v) noexcept {
    if (bias) v += bias[r];
    float& dst = out[r];
    if (accum) dst += accum_weight * v;
    else dst = v;
  };

  std::size_t r = row_begin;
  for (; r + 8 <= row_end; r += 8) {
    const std::uint8_t* wq[8];
    std::size_t sb[8];
    for (std::size_t i = 0; i < 8; ++i) {
      wq[i] = w_q2 + (r + i) * row_qbytes;
      sb[i] = (r + i) * nb;
    }
    __m256 acc8 = _mm256_setzero_ps();
    for (std::size_t b = 0; b < nb; ++b) {
      const __m256i y0 = _mm256_set_m128i(
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq[4] + b * 16)),
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq[0] + b * 16)));
      const __m256i y1 = _mm256_set_m128i(
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq[5] + b * 16)),
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq[1] + b * 16)));
      const __m256i y2 = _mm256_set_m128i(
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq[6] + b * 16)),
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq[2] + b * 16)));
      const __m256i y3 = _mm256_set_m128i(
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq[7] + b * 16)),
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq[3] + b * 16)));
      const __m256i t0 = _mm256_unpacklo_epi32(y0, y1);
      const __m256i t1 = _mm256_unpackhi_epi32(y0, y1);
      const __m256i t2 = _mm256_unpacklo_epi32(y2, y3);
      const __m256i t3 = _mm256_unpackhi_epi32(y2, y3);
      const __m256i c[4] = {
          _mm256_unpacklo_epi64(t0, t2),
          _mm256_unpackhi_epi64(t0, t2),
          _mm256_unpacklo_epi64(t1, t3),
          _mm256_unpackhi_epi64(t1, t3),
      };
      const std::int8_t* xq = x_q_m4 + b * 64;
      __m256i ai = _mm256_setzero_si256();
      for (std::size_t g = 0; g < 4; ++g) {
        std::int32_t v0, v1, v2, v3;
        std::memcpy(&v0, xq + 0 + g * 4, 4);
        std::memcpy(&v1, xq + 16 + g * 4, 4);
        std::memcpy(&v2, xq + 32 + g * 4, 4);
        std::memcpy(&v3, xq + 48 + g * 4, 4);
        const __m256i cg = c[g];
        ai = _mm256_dpbusd_avx_epi32(ai, _mm256_and_si256(cg, mask2_256), _mm256_set1_epi32(v0));
        ai = _mm256_dpbusd_avx_epi32(ai, _mm256_and_si256(_mm256_srli_epi16(cg, 2), mask2_256), _mm256_set1_epi32(v1));
        ai = _mm256_dpbusd_avx_epi32(ai, _mm256_and_si256(_mm256_srli_epi16(cg, 4), mask2_256), _mm256_set1_epi32(v2));
        ai = _mm256_dpbusd_avx_epi32(ai, _mm256_and_si256(_mm256_srli_epi16(cg, 6), mask2_256), _mm256_set1_epi32(v3));
      }
      const __m256i sum8 = _mm256_sub_epi32(ai, _mm256_set1_epi32(x_sums2[b]));
      const __m256 ws8 = loadScales8<Fp16Scales>(w_scales, sb, b);
      acc8 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum8), _mm256_mul_ps(ws8, _mm256_set1_ps(x_scales[b])), acc8);
    }
    if (bias) acc8 = _mm256_add_ps(acc8, _mm256_loadu_ps(bias + r));
    if (accum) {
      acc8 = _mm256_fmadd_ps(acc8, _mm256_set1_ps(accum_weight), _mm256_loadu_ps(out + r));
    }
    _mm256_storeu_ps(out + r, acc8);
  }
  for (; r + 4 <= row_end; r += 4) {
    const std::uint8_t* wq0 = w_q2 + (r + 0) * row_qbytes;
    const std::uint8_t* wq1 = w_q2 + (r + 1) * row_qbytes;
    const std::uint8_t* wq2 = w_q2 + (r + 2) * row_qbytes;
    const std::uint8_t* wq3 = w_q2 + (r + 3) * row_qbytes;
    const std::size_t sb0 = (r + 0) * nb;
    const std::size_t sb1 = (r + 1) * nb;
    const std::size_t sb2 = (r + 2) * nb;
    const std::size_t sb3 = (r + 3) * nb;
    __m128 acc4 = _mm_setzero_ps();
    for (std::size_t b = 0; b < nb; ++b) {
      const __m256i x01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q_m4 + b * 64));
      const __m256i x23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q_m4 + b * 64 + 32));
      __m256i w01, w23;
      unpackQ2Fast(wq0 + b * 16, w01, w23);
      __m256i d0 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w01, x01), w23, x23);
      unpackQ2Fast(wq1 + b * 16, w01, w23);
      __m256i d1 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w01, x01), w23, x23);
      unpackQ2Fast(wq2 + b * 16, w01, w23);
      __m256i d2 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w01, x01), w23, x23);
      unpackQ2Fast(wq3 + b * 16, w01, w23);
      __m256i d3 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w01, x01), w23, x23);

      const __m128i sum4 = _mm_sub_epi32(hsum4x256Epi32Vnni(d0, d1, d2, d3), _mm_set1_epi32(x_sums2[b]));
      const __m128 ws4 = loadScales4<Fp16Scales>(w_scales, sb0, sb1, sb2, sb3, b);
      acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4), _mm_mul_ps(ws4, _mm_set1_ps(x_scales[b])), acc4);
    }
    alignas(16) float res[4];
    _mm_store_ps(res, acc4);
    writeOut0(r + 0, res[0]);
    writeOut0(r + 1, res[1]);
    writeOut0(r + 2, res[2]);
    writeOut0(r + 3, res[3]);
  }
  for (; r < row_end; ++r) {
    const std::uint8_t* wq = w_q2 + r * row_qbytes;
    const std::size_t sb = r * nb;
    float acc = 0.0f;
    for (std::size_t b = 0; b < nb; ++b) {
      __m256i w01, w23;
      unpackQ2Fast(wq + b * 16, w01, w23);
      const __m256i x01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q_m4 + b * 64));
      const __m256i x23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q_m4 + b * 64 + 32));
      __m256i d = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w01, x01), w23, x23);
      const std::int32_t dot = hsum256Epi32Vnni(d) - x_sums2[b];
      acc += static_cast<float>(dot) * (x_scales[b] * readScale<Fp16Scales>(w_scales, sb + b));
    }
    writeOut0(r, acc);
  }
}

template <bool Fp16Scales>
MTRAN_NOINLINE void matmulQ2Block64MultiVnni(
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
  const __m256i mask2_256 = _mm256_set1_epi8(0x03);
  const __m128i mask2_128 = _mm_set1_epi8(0x03);
  const __m256i sh01 = _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2);
  const __m256i sh23 = _mm256_setr_epi32(4, 4, 4, 4, 6, 6, 6, 6);

  auto unpackQ2Fast = [&](const std::uint8_t* ptr, __m256i& w01, __m256i& w23) noexcept {
    const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr));
    const __m256i pr = _mm256_set_m128i(p, p);
    w01 = _mm256_and_si256(_mm256_srlv_epi32(pr, sh01), mask2_256);
    w23 = _mm256_and_si256(_mm256_srlv_epi32(pr, sh23), mask2_256);
  };

  auto writeOut = [&](std::size_t m, std::size_t r, float v) noexcept {
    if (bias) v += bias[r];
    float& dst = out[m * out_stride + r];
    if (accum) dst += accum_weight * v;
    else dst = v;
  };

  // In-register 8x4 byte-word transpose + 8 rows x Tm tokens register-tiled VNNI microkernel (no hsum!).
  auto runBlock8 = [&]<std::size_t Tm>(std::size_t m0, std::size_t r, const std::uint8_t* const* wq,
                                       const std::size_t* sb) noexcept {
    __m256 acc_f[Tm];
    for (std::size_t k = 0; k < Tm; ++k) acc_f[k] = _mm256_setzero_ps();
    for (std::size_t b = 0; b < nb; ++b) {
      const __m256i y0 = _mm256_set_m128i(
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq[4] + b * 16)),
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq[0] + b * 16)));
      const __m256i y1 = _mm256_set_m128i(
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq[5] + b * 16)),
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq[1] + b * 16)));
      const __m256i y2 = _mm256_set_m128i(
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq[6] + b * 16)),
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq[2] + b * 16)));
      const __m256i y3 = _mm256_set_m128i(
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq[7] + b * 16)),
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq[3] + b * 16)));
      const __m256i t0 = _mm256_unpacklo_epi32(y0, y1);
      const __m256i t1 = _mm256_unpackhi_epi32(y0, y1);
      const __m256i t2 = _mm256_unpacklo_epi32(y2, y3);
      const __m256i t3 = _mm256_unpackhi_epi32(y2, y3);
      const __m256i c[4] = {
          _mm256_unpacklo_epi64(t0, t2),
          _mm256_unpackhi_epi64(t0, t2),
          _mm256_unpacklo_epi64(t1, t3),
          _mm256_unpackhi_epi64(t1, t3),
      };
      __m256i ai[Tm];
      for (std::size_t k = 0; k < Tm; ++k) ai[k] = _mm256_setzero_si256();
      for (std::size_t g = 0; g < 4; ++g) {
        const __m256i cg = c[g];
        {
          const __m256i w0 = _mm256_and_si256(cg, mask2_256);
          for (std::size_t k = 0; k < Tm; ++k) {
            std::int32_t v0;
            std::memcpy(&v0, x_q_m4 + (m0 + k) * K + b * 64 + 0 + g * 4, 4);
            ai[k] = _mm256_dpbusd_avx_epi32(ai[k], w0, _mm256_set1_epi32(v0));
          }
        }
        {
          const __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(cg, 2), mask2_256);
          for (std::size_t k = 0; k < Tm; ++k) {
            std::int32_t v1;
            std::memcpy(&v1, x_q_m4 + (m0 + k) * K + b * 64 + 16 + g * 4, 4);
            ai[k] = _mm256_dpbusd_avx_epi32(ai[k], w1, _mm256_set1_epi32(v1));
          }
        }
        {
          const __m256i w2 = _mm256_and_si256(_mm256_srli_epi16(cg, 4), mask2_256);
          for (std::size_t k = 0; k < Tm; ++k) {
            std::int32_t v2;
            std::memcpy(&v2, x_q_m4 + (m0 + k) * K + b * 64 + 32 + g * 4, 4);
            ai[k] = _mm256_dpbusd_avx_epi32(ai[k], w2, _mm256_set1_epi32(v2));
          }
        }
        {
          const __m256i w3 = _mm256_and_si256(_mm256_srli_epi16(cg, 6), mask2_256);
          for (std::size_t k = 0; k < Tm; ++k) {
            std::int32_t v3;
            std::memcpy(&v3, x_q_m4 + (m0 + k) * K + b * 64 + 48 + g * 4, 4);
            ai[k] = _mm256_dpbusd_avx_epi32(ai[k], w3, _mm256_set1_epi32(v3));
          }
        }
      }
      const __m256 vws = loadScales8<Fp16Scales>(w_scales, sb, b);
      for (std::size_t k = 0; k < Tm; ++k) {
        const __m256i vxsum = _mm256_set1_epi32(x_sums2[(m0 + k) * nb + b]);
        const __m256 vxs = _mm256_set1_ps(x_scales[(m0 + k) * nb + b]);
        const __m256 f = _mm256_cvtepi32_ps(_mm256_sub_epi32(ai[k], vxsum));
        acc_f[k] = _mm256_fmadd_ps(f, _mm256_mul_ps(vws, vxs), acc_f[k]);
      }
    }
    for (std::size_t k = 0; k < Tm; ++k) {
      __m256 val = acc_f[k];
      if (bias) val = _mm256_add_ps(val, _mm256_loadu_ps(bias + r));
      float* dst = out + (m0 + k) * out_stride + r;
      if (accum) val = _mm256_fmadd_ps(val, _mm256_set1_ps(accum_weight), _mm256_loadu_ps(dst));
      _mm256_storeu_ps(dst, val);
    }
  };

  auto runBlock4 = [&]<std::size_t Tm>(std::size_t m0, std::size_t r, const std::uint8_t* const* wq,
                                       const std::size_t* sb) noexcept {
    __m128 acc_f[Tm];
    for (std::size_t k = 0; k < Tm; ++k) acc_f[k] = _mm_setzero_ps();
    for (std::size_t b = 0; b < nb; ++b) {
      const __m128i y0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq[0] + b * 16));
      const __m128i y1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq[1] + b * 16));
      const __m128i y2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq[2] + b * 16));
      const __m128i y3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq[3] + b * 16));
      const __m128i t0 = _mm_unpacklo_epi32(y0, y1);
      const __m128i t1 = _mm_unpackhi_epi32(y0, y1);
      const __m128i t2 = _mm_unpacklo_epi32(y2, y3);
      const __m128i t3 = _mm_unpackhi_epi32(y2, y3);
      const __m128i c[4] = {
          _mm_unpacklo_epi64(t0, t2),
          _mm_unpackhi_epi64(t0, t2),
          _mm_unpacklo_epi64(t1, t3),
          _mm_unpackhi_epi64(t1, t3),
      };
      __m128i ai[Tm];
      for (std::size_t k = 0; k < Tm; ++k) ai[k] = _mm_setzero_si128();
      for (std::size_t g = 0; g < 4; ++g) {
        const __m128i cg = c[g];
        const __m128i w0 = _mm_and_si128(cg, mask2_128);
        const __m128i w1 = _mm_and_si128(_mm_srli_epi16(cg, 2), mask2_128);
        const __m128i w2 = _mm_and_si128(_mm_srli_epi16(cg, 4), mask2_128);
        const __m128i w3 = _mm_and_si128(_mm_srli_epi16(cg, 6), mask2_128);
        for (std::size_t k = 0; k < Tm; ++k) {
          const std::int8_t* xq = x_q_m4 + (m0 + k) * K + b * 64 + g * 4;
          std::int32_t v0, v1, v2, v3;
          std::memcpy(&v0, xq + 0, 4);
          std::memcpy(&v1, xq + 16, 4);
          std::memcpy(&v2, xq + 32, 4);
          std::memcpy(&v3, xq + 48, 4);
          ai[k] = _mm_dpbusd_avx_epi32(ai[k], w0, _mm_set1_epi32(v0));
          ai[k] = _mm_dpbusd_avx_epi32(ai[k], w1, _mm_set1_epi32(v1));
          ai[k] = _mm_dpbusd_avx_epi32(ai[k], w2, _mm_set1_epi32(v2));
          ai[k] = _mm_dpbusd_avx_epi32(ai[k], w3, _mm_set1_epi32(v3));
        }
      }
      const __m128 vws = loadScales4<Fp16Scales>(w_scales, sb[0], sb[1], sb[2], sb[3], b);
      for (std::size_t k = 0; k < Tm; ++k) {
        const __m128i vxsum = _mm_set1_epi32(x_sums2[(m0 + k) * nb + b]);
        const __m128 vxs = _mm_set1_ps(x_scales[(m0 + k) * nb + b]);
        const __m128 f = _mm_cvtepi32_ps(_mm_sub_epi32(ai[k], vxsum));
        acc_f[k] = _mm_fmadd_ps(f, _mm_mul_ps(vws, vxs), acc_f[k]);
      }
    }
    for (std::size_t k = 0; k < Tm; ++k) {
      __m128 val = acc_f[k];
      if (bias) val = _mm_add_ps(val, _mm_loadu_ps(bias + r));
      float* dst = out + (m0 + k) * out_stride + r;
      if (accum) val = _mm_fmadd_ps(val, _mm_set1_ps(accum_weight), _mm_loadu_ps(dst));
      _mm_storeu_ps(dst, val);
    }
  };

  std::size_t r = row_begin;
  for (; r + 8 <= row_end; r += 8) {
    const std::uint8_t* wq[8];
    std::size_t sb[8];
    for (std::size_t i = 0; i < 8; ++i) {
      wq[i] = w_q2 + (r + i) * row_qbytes;
      sb[i] = (r + i) * nb;
    }
    std::size_t m0 = 0;
    for (; m0 + 4 <= M; m0 += 4) runBlock8.template operator()<4>(m0, r, wq, sb);
    switch (M - m0) {
      case 3: runBlock8.template operator()<3>(m0, r, wq, sb); break;
      case 2: runBlock8.template operator()<2>(m0, r, wq, sb); break;
      case 1: runBlock8.template operator()<1>(m0, r, wq, sb); break;
      default: break;
    }
  }
  for (; r + 4 <= row_end; r += 4) {
    const std::uint8_t* wq[4];
    std::size_t sb[4];
    for (std::size_t i = 0; i < 4; ++i) {
      wq[i] = w_q2 + (r + i) * row_qbytes;
      sb[i] = (r + i) * nb;
    }
    std::size_t m0 = 0;
    for (; m0 + 4 <= M; m0 += 4) runBlock4.template operator()<4>(m0, r, wq, sb);
    switch (M - m0) {
      case 3: runBlock4.template operator()<3>(m0, r, wq, sb); break;
      case 2: runBlock4.template operator()<2>(m0, r, wq, sb); break;
      case 1: runBlock4.template operator()<1>(m0, r, wq, sb); break;
      default: break;
    }
  }
  for (; r < row_end; ++r) {
    const std::uint8_t* wq = w_q2 + r * row_qbytes;
    const std::size_t sb = r * nb;
    for (std::size_t m0 = 0; m0 < M; m0 += 32) {
      const std::size_t tile_m = std::min<std::size_t>(32, M - m0);
      alignas(16) float acc_t[32] = {};
      for (std::size_t b = 0; b < nb; ++b) {
        __m256i w01, w23;
        unpackQ2Fast(wq + b * 16, w01, w23);
        const float ws_b = readScale<Fp16Scales>(w_scales, sb + b);
        const __m128 vws = _mm_set1_ps(ws_b);
        std::size_t k = 0;
        for (; k + 4 <= tile_m; k += 4) {
          __m256i d[4];
          for (std::size_t j = 0; j < 4; ++j) {
            const std::int8_t* xq = x_q_m4 + (m0 + k + j) * K + b * 64;
            d[j] = _mm256_dpbusd_avx_epi32(
                _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w01, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq))),
                w23, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32)));
          }
          const __m128i xsum4 = _mm_setr_epi32(
              x_sums2[(m0 + k + 0) * nb + b], x_sums2[(m0 + k + 1) * nb + b],
              x_sums2[(m0 + k + 2) * nb + b], x_sums2[(m0 + k + 3) * nb + b]);
          const __m128 xs4 = _mm_setr_ps(
              x_scales[(m0 + k + 0) * nb + b], x_scales[(m0 + k + 1) * nb + b],
              x_scales[(m0 + k + 2) * nb + b], x_scales[(m0 + k + 3) * nb + b]);
          const __m128 s = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4x256Epi32Vnni(d[0], d[1], d[2], d[3]), xsum4));
          _mm_store_ps(&acc_t[k], _mm_fmadd_ps(s, _mm_mul_ps(xs4, vws), _mm_load_ps(&acc_t[k])));
        }
        for (; k < tile_m; ++k) {
          const std::int8_t* xq = x_q_m4 + (m0 + k) * K + b * 64;
          __m256i d = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w01, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq)));
          d = _mm256_dpbusd_avx_epi32(d, w23, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32)));
          const std::int32_t dot = hsum256Epi32Vnni(d) - x_sums2[(m0 + k) * nb + b];
          acc_t[k] += static_cast<float>(dot) * (x_scales[(m0 + k) * nb + b] * ws_b);
        }
      }
      for (std::size_t k = 0; k < tile_m; ++k) writeOut(m0 + k, r, acc_t[k]);
    }
  }
}

template <bool Fp16Scales>
inline void matmulQ2Block64RangeVnniImpl(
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
  if (M == 1) {
    matmulQ2Block64M1Vnni<Fp16Scales>(
        x_q_m4, x_scales, x_sums2, K, w_q2, w_scales, bias,
        row_begin, row_end, out, accum_weight, accum);
  } else {
    matmulQ2Block64MultiVnni<Fp16Scales>(
        x_q_m4, x_scales, x_sums2, M, K, w_q2, w_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
  }
}

}  // namespace

void lmHeadQ4ScoreTileVnni(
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
  const __m256i mask_lo = _mm256_set1_epi8(0x0F);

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
        const __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + b * 64));
        const __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + b * 64 + 32));
        const __m256i p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq0 + b * 32));
        __m256i d0 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_and_si256(p0, mask_lo), xe), _mm256_and_si256(_mm256_srli_epi16(p0, 4), mask_lo), xo);
        const __m256i p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq1 + b * 32));
        __m256i d1 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_and_si256(p1, mask_lo), xe), _mm256_and_si256(_mm256_srli_epi16(p1, 4), mask_lo), xo);
        const __m256i p2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq2 + b * 32));
        __m256i d2 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_and_si256(p2, mask_lo), xe), _mm256_and_si256(_mm256_srli_epi16(p2, 4), mask_lo), xo);
        const __m256i p3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq3 + b * 32));
        __m256i d3 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_and_si256(p3, mask_lo), xe), _mm256_and_si256(_mm256_srli_epi16(p3, 4), mask_lo), xo);
        const __m128i sum4 = _mm_sub_epi32(hsum4x256Epi32Vnni(d0, d1, d2, d3), _mm_set1_epi32(xsum[b]));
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
        const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq + b * 32));
        const __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + b * 64));
        const __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + b * 64 + 32));
        __m256i d = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_and_si256(p, mask_lo), xe);
        d = _mm256_dpbusd_avx_epi32(d, _mm256_and_si256(_mm256_srli_epi16(p, 4), mask_lo), xo);
        const std::int32_t dot = hsum256Epi32Vnni(d) - xsum[b];
        acc += static_cast<float>(dot) * (xs[b] * ws[b]);
      }
      out_logits[idx - begin] = acc;
    }
    return;
  }

  // K_tile in [2..32]: process 2 vocab rows at a time with b-outer and hsum4 across k += 4.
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
      const __m256i p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq0 + b * 32));
      const __m256i p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq1 + b * 32));
      const __m256i we0 = _mm256_and_si256(p0, mask_lo);
      const __m256i wo0 = _mm256_and_si256(_mm256_srli_epi16(p0, 4), mask_lo);
      const __m256i we1 = _mm256_and_si256(p1, mask_lo);
      const __m256i wo1 = _mm256_and_si256(_mm256_srli_epi16(p1, 4), mask_lo);
      const float ws0b = ws0[b], ws1b = ws1[b];
      const __m128 vws0 = _mm_set1_ps(ws0b);
      const __m128 vws1 = _mm_set1_ps(ws1b);

      std::size_t k = 0;
      for (; k + 4 <= K_tile; k += 4) {
        __m256i d0[4], d1[4];
        for (std::size_t j = 0; j < 4; ++j) {
          const __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q_eo[k + j] + b * 64));
          const __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q_eo[k + j] + b * 64 + 32));
          d0[j] = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we0, xe), wo0, xo);
          d1[j] = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we1, xe), wo1, xo);
        }
        const __m128i xsum4 = _mm_setr_epi32(
            x_sums8[k + 0][b], x_sums8[k + 1][b], x_sums8[k + 2][b], x_sums8[k + 3][b]);
        const __m128 xs4 = _mm_setr_ps(
            x_scales[k + 0][b], x_scales[k + 1][b], x_scales[k + 2][b], x_scales[k + 3][b]);
        const __m128 s0 = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4x256Epi32Vnni(d0[0], d0[1], d0[2], d0[3]), xsum4));
        const __m128 s1 = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4x256Epi32Vnni(d1[0], d1[1], d1[2], d1[3]), xsum4));
        _mm_store_ps(&acc_t[0][k], _mm_fmadd_ps(s0, _mm_mul_ps(xs4, vws0), _mm_load_ps(&acc_t[0][k])));
        _mm_store_ps(&acc_t[1][k], _mm_fmadd_ps(s1, _mm_mul_ps(xs4, vws1), _mm_load_ps(&acc_t[1][k])));
      }
      for (; k < K_tile; ++k) {
        const __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q_eo[k] + b * 64));
        const __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q_eo[k] + b * 64 + 32));
        const __m256i d0 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we0, xe), wo0, xo);
        const __m256i d1 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we1, xe), wo1, xo);
        const std::int32_t xsum = x_sums8[k][b];
        const float xs = x_scales[k][b];
        acc_t[0][k] += static_cast<float>(hsum256Epi32Vnni(d0) - xsum) * (xs * ws0b);
        acc_t[1][k] += static_cast<float>(hsum256Epi32Vnni(d1) - xsum) * (xs * ws1b);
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
      const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq + b * 32));
      const __m256i we = _mm256_and_si256(p, mask_lo);
      const __m256i wo = _mm256_and_si256(_mm256_srli_epi16(p, 4), mask_lo);
      const float wsb = ws[b];
      for (std::size_t k = 0; k < K_tile; ++k) {
        const __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q_eo[k] + b * 64));
        const __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q_eo[k] + b * 64 + 32));
        __m256i d = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we, xe), wo, xo);
        const std::int32_t dot = hsum256Epi32Vnni(d) - x_sums8[k][b];
        acc[k] += static_cast<float>(dot) * (x_scales[k][b] * wsb);
      }
    }
    for (std::size_t k = 0; k < K_tile; ++k) {
      out_logits[k * out_stride + (idx - begin)] = acc[k];
    }
  }
}

void matmulQ4Block64RangeVnni(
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
    matmulQ4Block64RangeVnniImpl<true>(
        x_q_eo, x_scales, x_sums8, M, K, w_q4, w_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
  } else {
    matmulQ4Block64RangeVnniImpl<false>(
        x_q_eo, x_scales, x_sums8, M, K, w_q4, w_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
  }
}

void matmulQ2Block64RangeVnni(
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
    matmulQ2Block64RangeVnniImpl<true>(
        x_q_m4, x_scales, x_sums2, M, K, w_q2, w_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
  } else {
    matmulQ2Block64RangeVnniImpl<false>(
        x_q_m4, x_scales, x_sums2, M, K, w_q2, w_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
  }
}

namespace {

template <typename MicroFn>
inline void dispatchM6Vnni(std::size_t tm, MicroFn&& fn) noexcept {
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

inline void store8Vnni(
    std::size_t m,
    std::size_t r,
    std::size_t row_end,
    const float* bias,
    float* out,
    std::size_t out_stride,
    float accum_weight,
    bool accum,
    __m256 val) noexcept {
  if (bias) {
    if (r + 8 <= row_end) {
      val = _mm256_add_ps(val, _mm256_loadu_ps(bias + r));
    } else {
      alignas(32) float b_arr[8] = {};
      for (std::size_t i = 0; r + i < row_end; ++i) b_arr[i] = bias[r + i];
      val = _mm256_add_ps(val, _mm256_load_ps(b_arr));
    }
  }
  if (r + 8 <= row_end) {
    float* dst = out + m * out_stride + r;
    if (accum) {
      val = _mm256_fmadd_ps(val, _mm256_set1_ps(accum_weight), _mm256_loadu_ps(dst));
    }
    _mm256_storeu_ps(dst, val);
  } else {
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, val);
    for (std::size_t i = 0; r + i < row_end; ++i) {
      float& dst = out[m * out_stride + r + i];
      if (accum) dst += accum_weight * tmp[i];
      else dst = tmp[i];
    }
  }
}

constexpr std::size_t kVnniBlisKcBlk = 4;  // Kc = 256 (4 x 64) -> 4 KB L1 weight panel
constexpr std::size_t kVnniBlisMBlk = 24;  // Fits 12 KB L1D even under SMT / E-cores

struct VnniBlisScratch {
  alignas(64) std::uint8_t w_panel[kVnniBlisKcBlk][16][2][32];
  alignas(32) float w_sc[kVnniBlisKcBlk][2][8];
  alignas(32) std::int32_t w_sum128[kVnniBlisKcBlk][2][8];
  alignas(32) std::int8_t x_u8[kVnniBlisMBlk * kVnniBlisKcBlk * 64];
  alignas(32) float acc_buf[kVnniBlisMBlk * 16];
};

inline void prepareXu8BlisVnni(
    const std::int8_t* x_q_m4,
    std::size_t m0,
    std::size_t m_cnt,
    std::size_t K,
    std::size_t b0,
    std::size_t kcnt,
    std::int8_t* x_u8) noexcept {
  const std::size_t row_bytes = kcnt * 64;
  const __m256i xbias = _mm256_set1_epi8(static_cast<char>(0x80));
  for (std::size_t m = 0; m < m_cnt; ++m) {
    const std::int8_t* src = x_q_m4 + (m0 + m) * K + b0 * 64;
    std::int8_t* dst = x_u8 + m * row_bytes;
    for (std::size_t c = 0; c < row_bytes; c += 32) {
      const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + c));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + c), _mm256_xor_si256(v, xbias));
    }
  }
}

inline const std::int32_t* resolveXSums16Vnni(
    const std::int8_t* x_q_m4,
    const std::int32_t* x_sums16,
    std::size_t M,
    std::size_t K,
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

inline void unpackQ4N8K8BlisVnni(
    const std::uint8_t* wp0,
    const std::uint8_t* wp1,
    const std::uint16_t* ws0,
    const std::uint16_t* ws1,
    std::size_t b0,
    std::size_t kcnt,
    VnniBlisScratch& s) noexcept {
  const __m256i mask_lo = _mm256_set1_epi8(0x0F);
  for (std::size_t bi = 0; bi < kcnt; ++bi) {
    const std::size_t b = b0 + bi;
    const std::uint8_t* p0 = wp0 + b * 256;
    const std::uint8_t* p1 = wp1 + b * 256;
    _mm256_store_ps(s.w_sc[bi][0], _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws0 + b * 8))));
    _mm256_store_ps(s.w_sc[bi][1], _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws1 + b * 8))));
    for (std::size_t g = 0; g < 8; ++g) {
      const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + g * 32));
      const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + g * 32));
      _mm256_store_si256(reinterpret_cast<__m256i*>(s.w_panel[bi][g][0]), _mm256_and_si256(q0, mask_lo));
      _mm256_store_si256(reinterpret_cast<__m256i*>(s.w_panel[bi][g][1]), _mm256_and_si256(q1, mask_lo));
      _mm256_store_si256(
          reinterpret_cast<__m256i*>(s.w_panel[bi][g + 8][0]),
          _mm256_and_si256(_mm256_srli_epi16(q0, 4), mask_lo));
      _mm256_store_si256(
          reinterpret_cast<__m256i*>(s.w_panel[bi][g + 8][1]),
          _mm256_and_si256(_mm256_srli_epi16(q1, 4), mask_lo));
    }
  }
}

inline void unpackQ2N8K16BlisVnni(
    const std::uint8_t* wp0,
    const std::uint8_t* wp1,
    const std::uint16_t* ws0,
    const std::uint16_t* ws1,
    std::size_t b0,
    std::size_t kcnt,
    VnniBlisScratch& s) noexcept {
  const __m256i mask2 = _mm256_set1_epi8(0x03);
  for (std::size_t bi = 0; bi < kcnt; ++bi) {
    const std::size_t b = b0 + bi;
    const std::uint8_t* p0 = wp0 + b * 128;
    const std::uint8_t* p1 = wp1 + b * 128;
    _mm256_store_ps(s.w_sc[bi][0], _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws0 + b * 8))));
    _mm256_store_ps(s.w_sc[bi][1], _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws1 + b * 8))));
    for (std::size_t g = 0; g < 4; ++g) {
      const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + g * 32));
      const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + g * 32));
      _mm256_store_si256(reinterpret_cast<__m256i*>(s.w_panel[bi][0 + g][0]), _mm256_and_si256(q0, mask2));
      _mm256_store_si256(reinterpret_cast<__m256i*>(s.w_panel[bi][0 + g][1]), _mm256_and_si256(q1, mask2));
      _mm256_store_si256(
          reinterpret_cast<__m256i*>(s.w_panel[bi][4 + g][0]),
          _mm256_and_si256(_mm256_srli_epi16(q0, 2), mask2));
      _mm256_store_si256(
          reinterpret_cast<__m256i*>(s.w_panel[bi][4 + g][1]),
          _mm256_and_si256(_mm256_srli_epi16(q1, 2), mask2));
      _mm256_store_si256(
          reinterpret_cast<__m256i*>(s.w_panel[bi][8 + g][0]),
          _mm256_and_si256(_mm256_srli_epi16(q0, 4), mask2));
      _mm256_store_si256(
          reinterpret_cast<__m256i*>(s.w_panel[bi][8 + g][1]),
          _mm256_and_si256(_mm256_srli_epi16(q1, 4), mask2));
      _mm256_store_si256(
          reinterpret_cast<__m256i*>(s.w_panel[bi][12 + g][0]),
          _mm256_and_si256(_mm256_srli_epi16(q0, 6), mask2));
      _mm256_store_si256(
          reinterpret_cast<__m256i*>(s.w_panel[bi][12 + g][1]),
          _mm256_and_si256(_mm256_srli_epi16(q1, 6), mask2));
    }
  }
}

inline void unpackQ2G16N8K16BlisVnni(
    const std::uint8_t* wp0,
    const std::uint8_t* wp1,
    const std::uint16_t* ws0,
    const std::uint16_t* ws1,
    std::size_t b0,
    std::size_t kcnt,
    VnniBlisScratch& s) noexcept {
  const __m256i zero = _mm256_setzero_si256();
  const __m256i ones = _mm256_set1_epi8(1);
  const __m256i rep4 = _mm256_set1_epi32(0x01010101);
  for (std::size_t bi = 0; bi < kcnt; ++bi) {
    const std::size_t b = b0 + bi;
    const std::uint8_t* p0 = wp0 + b * 160;
    const std::uint8_t* p1 = wp1 + b * 160;
    const std::uint8_t* sg0 = p0 + 128;
    const std::uint8_t* sg1 = p1 + 128;
    _mm256_store_ps(s.w_sc[bi][0], _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws0 + b * 8))));
    _mm256_store_ps(s.w_sc[bi][1], _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws1 + b * 8))));
    __m256i sum0 = _mm256_setzero_si256();
    __m256i sum1 = _mm256_setzero_si256();
    // Sub-scales per 16-elem contiguous group g=0..3: broadcast unsigned byte to all 4 bytes of each int32 row lane.
    for (std::size_t g = 0; g < 4; ++g) {
      const __m256i sv0 = _mm256_mullo_epi32(
          _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sg0 + g * 8))), rep4);
      const __m256i sv1 = _mm256_mullo_epi32(
          _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sg1 + g * 8))), rep4);
      const __m256i n2s0 = _mm256_sub_epi8(zero, _mm256_add_epi8(sv0, sv0));
      const __m256i n2s1 = _mm256_sub_epi8(zero, _mm256_add_epi8(sv1, sv1));
      const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + g * 32));
      const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + g * 32));
      auto emit_lane = [&]<std::size_t Lane>() noexcept {
        const __m256i m0_0 = _mm256_slli_epi16(q0, 7 - Lane * 2);
        const __m256i m1_0 = _mm256_slli_epi16(q0, 6 - Lane * 2);
        const __m256i wi0 = _mm256_add_epi8(
            _mm256_blendv_epi8(zero, sv0, m0_0),
            _mm256_blendv_epi8(n2s0, zero, m1_0));
        const __m256i m0_1 = _mm256_slli_epi16(q1, 7 - Lane * 2);
        const __m256i m1_1 = _mm256_slli_epi16(q1, 6 - Lane * 2);
        const __m256i wi1 = _mm256_add_epi8(
            _mm256_blendv_epi8(zero, sv1, m0_1),
            _mm256_blendv_epi8(n2s1, zero, m1_1));
        _mm256_store_si256(reinterpret_cast<__m256i*>(s.w_panel[bi][Lane * 4 + g][0]), wi0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(s.w_panel[bi][Lane * 4 + g][1]), wi1);
        sum0 = _mm256_dpbusd_avx_epi32(sum0, ones, wi0);
        sum1 = _mm256_dpbusd_avx_epi32(sum1, ones, wi1);
      };
      emit_lane.template operator()<0>();
      emit_lane.template operator()<1>();
      emit_lane.template operator()<2>();
      emit_lane.template operator()<3>();
    }
    _mm256_store_si256(reinterpret_cast<__m256i*>(s.w_sum128[bi][0]), _mm256_slli_epi32(sum0, 7));
    _mm256_store_si256(reinterpret_cast<__m256i*>(s.w_sum128[bi][1]), _mm256_slli_epi32(sum1, 7));
  }
}

template <std::size_t Tm, bool SignedWeight, bool ZeroInit>
inline void runBlisN16MicroVnni(
    const VnniBlisScratch& s,
    std::size_t kcnt,
    const std::int8_t* const* xp,
    const float* const* xsp,
    const std::int32_t* const* xsup,
    std::size_t b0_x,
    float* acc_row,
    std::size_t acc_stride) noexcept {
  __m256 af0[Tm], af1[Tm];
  for (std::size_t k = 0; k < Tm; ++k) {
    if constexpr (ZeroInit) {
      af0[k] = _mm256_setzero_ps();
      af1[k] = _mm256_setzero_ps();
    } else {
      af0[k] = _mm256_load_ps(acc_row + k * acc_stride + 0);
      af1[k] = _mm256_load_ps(acc_row + k * acc_stride + 8);
    }
  }
  for (std::size_t bi = 0; bi < kcnt; ++bi) {
    __m256i a0[Tm], a1[Tm];
    for (std::size_t k = 0; k < Tm; ++k) {
      a0[k] = _mm256_setzero_si256();
      a1[k] = _mm256_setzero_si256();
    }
    for (std::size_t g = 0; g < 16; ++g) {
      const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(s.w_panel[bi][g][0]));
      const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(s.w_panel[bi][g][1]));
      for (std::size_t k = 0; k < Tm; ++k) {
        std::int32_t xv = 0;
        std::memcpy(&xv, xp[k] + (b0_x + bi) * 64 + g * 4, 4);
        const __m256i xvv = _mm256_set1_epi32(xv);
        if constexpr (SignedWeight) {
          a0[k] = _mm256_dpbusd_avx_epi32(a0[k], xvv, w0);
          a1[k] = _mm256_dpbusd_avx_epi32(a1[k], xvv, w1);
        } else {
          a0[k] = _mm256_dpbusd_avx_epi32(a0[k], w0, xvv);
          a1[k] = _mm256_dpbusd_avx_epi32(a1[k], w1, xvv);
        }
      }
    }
    const __m256 vws0 = _mm256_load_ps(s.w_sc[bi][0]);
    const __m256 vws1 = _mm256_load_ps(s.w_sc[bi][1]);
    const __m256i wsum0 = SignedWeight
        ? _mm256_load_si256(reinterpret_cast<const __m256i*>(s.w_sum128[bi][0]))
        : _mm256_setzero_si256();
    const __m256i wsum1 = SignedWeight
        ? _mm256_load_si256(reinterpret_cast<const __m256i*>(s.w_sum128[bi][1]))
        : _mm256_setzero_si256();
    for (std::size_t k = 0; k < Tm; ++k) {
      const __m256 vxs = _mm256_set1_ps(xsp[k][b0_x + bi]);
      const __m256i adj0 = SignedWeight ? wsum0 : _mm256_set1_epi32(xsup[k][b0_x + bi]);
      const __m256i adj1 = SignedWeight ? wsum1 : adj0;
      const __m256 f0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(a0[k], adj0));
      const __m256 f1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(a1[k], adj1));
      af0[k] = _mm256_fmadd_ps(f0, _mm256_mul_ps(vws0, vxs), af0[k]);
      af1[k] = _mm256_fmadd_ps(f1, _mm256_mul_ps(vws1, vxs), af1[k]);
    }
  }
  for (std::size_t k = 0; k < Tm; ++k) {
    _mm256_store_ps(acc_row + k * acc_stride + 0, af0[k]);
    _mm256_store_ps(acc_row + k * acc_stride + 8, af1[k]);
  }
}

template <bool SignedWeight, int XSumMult, typename UnpackFn>
inline void runBlisN16LoopVnni(
    const std::int8_t* x_q,
    const float* x_scales,
    const std::int32_t* x_sums,
    std::size_t M,
    std::size_t K,
    std::size_t nb,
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
    bool accum,
    UnpackFn&& unpack_fn) noexcept {
  thread_local VnniBlisScratch s;
  if constexpr (!SignedWeight) {
    static_cast<void>(0);
  }
  for (std::size_t m_outer = 0; m_outer < M; m_outer += kVnniBlisMBlk) {
    const std::size_t m_cnt = std::min<std::size_t>(kVnniBlisMBlk, M - m_outer);
    for (std::size_t b0 = 0; b0 < nb; b0 += kVnniBlisKcBlk) {
      const std::size_t kcnt = std::min<std::size_t>(kVnniBlisKcBlk, nb - b0);
      unpack_fn(wp0, wp1, ws0, ws1, b0, kcnt, s);
      if constexpr (SignedWeight) {
        prepareXu8BlisVnni(x_q, m_outer, m_cnt, K, b0, kcnt, s.x_u8);
      }
      for (std::size_t mk = 0; mk < m_cnt; mk += 3) {
        const std::size_t tm = std::min<std::size_t>(3, m_cnt - mk);
        dispatchM6Vnni(tm, [&]<std::size_t Tm>() {
          const std::int8_t* xp[Tm];
          const float* xsp[Tm];
          const std::int32_t* xsup[Tm];
          alignas(16) std::int32_t tmp_xsum[Tm][kVnniBlisKcBlk];
          for (std::size_t k = 0; k < Tm; ++k) {
            if constexpr (SignedWeight) {
              xp[k] = s.x_u8 + (mk + k) * kcnt * 64;
              xsup[k] = nullptr;
            } else {
              xp[k] = x_q + (m_outer + mk + k) * K + b0 * 64;
              if constexpr (XSumMult == 1) {
                xsup[k] = x_sums + (m_outer + mk + k) * nb + b0;
              } else {
                const std::int32_t* src_s = x_sums + (m_outer + mk + k) * nb + b0;
                for (std::size_t bi = 0; bi < kcnt; ++bi) tmp_xsum[k][bi] = src_s[bi] * XSumMult;
                xsup[k] = tmp_xsum[k];
              }
            }
            xsp[k] = x_scales + (m_outer + mk + k) * nb + b0;
          }
          if (b0 == 0) {
            runBlisN16MicroVnni<Tm, SignedWeight, true>(
                s, kcnt, xp, xsp, xsup, 0, s.acc_buf + mk * 16, 16);
          } else {
            runBlisN16MicroVnni<Tm, SignedWeight, false>(
                s, kcnt, xp, xsp, xsup, 0, s.acc_buf + mk * 16, 16);
          }
        });
      }
    }
    for (std::size_t mk = 0; mk < m_cnt; ++mk) {
      store8Vnni(m_outer + mk, r + 0, row_end, bias, out, out_stride, accum_weight, accum,
                 _mm256_load_ps(s.acc_buf + mk * 16 + 0));
      store8Vnni(m_outer + mk, r + 8, row_end, bias, out, out_stride, accum_weight, accum,
                 _mm256_load_ps(s.acc_buf + mk * 16 + 8));
    }
  }
}

}  // namespace

void matmulQ4N8K8RangeVnni(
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
  const __m256i mask_lo = _mm256_set1_epi8(0x0F);

  auto store8 = [&](std::size_t m, std::size_t r, __m256 val) noexcept {
    if (bias) {
      if (r + 8 <= row_end) {
        val = _mm256_add_ps(val, _mm256_loadu_ps(bias + r));
      } else {
        alignas(32) float b_arr[8] = {};
        for (std::size_t i = 0; r + i < row_end; ++i) b_arr[i] = bias[r + i];
        val = _mm256_add_ps(val, _mm256_load_ps(b_arr));
      }
    }
    if (r + 8 <= row_end) {
      float* dst = out + m * out_stride + r;
      if (accum) {
        val = _mm256_fmadd_ps(val, _mm256_set1_ps(accum_weight), _mm256_loadu_ps(dst));
      }
      _mm256_storeu_ps(dst, val);
    } else {
      alignas(32) float tmp[8];
      _mm256_store_ps(tmp, val);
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
      const std::uint8_t* wp0 = w_n8k8 + rn * nb * 8 * 32;
      const std::uint8_t* wp1 = wp0 + nb * 8 * 32;
      const std::uint16_t* ws0 = w_scales_t + rn * nb * 8;
      const std::uint16_t* ws1 = ws0 + nb * 8;
      __m256 af0 = _mm256_setzero_ps();
      __m256 af1 = _mm256_setzero_ps();
      for (std::size_t b = 0; b < nb; ++b) {
        if (b + 2 < nb) {
          _mm_prefetch(reinterpret_cast<const char*>(wp0 + (b + 2) * 8 * 32), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(wp1 + (b + 2) * 8 * 32), _MM_HINT_T0);
        }
        const std::uint8_t* p0 = wp0 + b * 8 * 32;
        const std::uint8_t* p1 = wp1 + b * 8 * 32;
        const std::int8_t* xe = x_q_eo + b * 64;
        const std::int8_t* xo = xe + 32;
        __m256i ai0 = _mm256_setzero_si256();
        __m256i ai1 = _mm256_setzero_si256();
        for (std::size_t g = 0; g < 8; ++g) {
          std::int32_t ve, vo;
          std::memcpy(&ve, xe + g * 4, 4);
          std::memcpy(&vo, xo + g * 4, 4);
          const __m256i xve = _mm256_set1_epi32(ve);
          const __m256i xvo = _mm256_set1_epi32(vo);
          const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + g * 32));
          const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + g * 32));
          ai0 = _mm256_dpbusd_avx_epi32(ai0, _mm256_and_si256(q0, mask_lo), xve);
          ai0 = _mm256_dpbusd_avx_epi32(ai0, _mm256_and_si256(_mm256_srli_epi16(q0, 4), mask_lo), xvo);
          ai1 = _mm256_dpbusd_avx_epi32(ai1, _mm256_and_si256(q1, mask_lo), xve);
          ai1 = _mm256_dpbusd_avx_epi32(ai1, _mm256_and_si256(_mm256_srli_epi16(q1, 4), mask_lo), xvo);
        }
        const __m256i vxsum = _mm256_set1_epi32(x_sums8[b]);
        const __m256 vxs = _mm256_set1_ps(x_scales[b]);
        const __m256 vws0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws0 + b * 8)));
        const __m256 vws1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws1 + b * 8)));
        af0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ai0, vxsum)), _mm256_mul_ps(vws0, vxs), af0);
        af1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ai1, vxsum)), _mm256_mul_ps(vws1, vxs), af1);
      }
      store8(0, r + 0, af0);
      store8(0, r + 8, af1);
    }
    for (; r < row_end; r += 8) {
      const std::size_t rn = r / 8;
      const std::uint8_t* wp0 = w_n8k8 + rn * nb * 8 * 32;
      const std::uint16_t* ws0 = w_scales_t + rn * nb * 8;
      __m256 af0 = _mm256_setzero_ps();
      for (std::size_t b = 0; b < nb; ++b) {
        if (b + 2 < nb) {
          _mm_prefetch(reinterpret_cast<const char*>(wp0 + (b + 2) * 8 * 32), _MM_HINT_T0);
        }
        const std::uint8_t* p0 = wp0 + b * 8 * 32;
        const std::int8_t* xe = x_q_eo + b * 64;
        const std::int8_t* xo = xe + 32;
        __m256i ai0 = _mm256_setzero_si256();
        for (std::size_t g = 0; g < 8; ++g) {
          std::int32_t ve, vo;
          std::memcpy(&ve, xe + g * 4, 4);
          std::memcpy(&vo, xo + g * 4, 4);
          const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + g * 32));
          ai0 = _mm256_dpbusd_avx_epi32(ai0, _mm256_and_si256(q0, mask_lo), _mm256_set1_epi32(ve));
          ai0 = _mm256_dpbusd_avx_epi32(ai0, _mm256_and_si256(_mm256_srli_epi16(q0, 4), mask_lo), _mm256_set1_epi32(vo));
        }
        const __m256i vxsum = _mm256_set1_epi32(x_sums8[b]);
        const __m256 vxs = _mm256_set1_ps(x_scales[b]);
        const __m256 vws0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws0 + b * 8)));
        af0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ai0, vxsum)), _mm256_mul_ps(vws0, vxs), af0);
      }
      store8(0, r, af0);
    }
    return;
  }

  // M > 1: register-tiled + L1/L2 K-blocked microkernels.
  // For M <= 6: 16 rows x Tm tokens; for M > 6: 8 rows x Tm=6 register-resident with K-blocking (Kb=16, M_blk=32).
  auto runBlock8Range = [&]<std::size_t Tm, bool WriteDirect>(
      std::size_t m0, std::size_t r, std::size_t b_begin, std::size_t b_end,
      const std::uint8_t* wp_base, const std::uint16_t* ws_base,
      float acc_buf[][8], std::size_t buf_off) noexcept {
    __m256 acc_f[Tm];
    for (std::size_t k = 0; k < Tm; ++k) {
      if constexpr (WriteDirect) acc_f[k] = _mm256_setzero_ps();
      else acc_f[k] = _mm256_load_ps(acc_buf[buf_off + k]);
    }
    for (std::size_t b = b_begin; b < b_end; ++b) {
      const std::uint8_t* wp = wp_base + b * 8 * 32;
      if (b + 2 < b_end) {
        _mm_prefetch(reinterpret_cast<const char*>(wp_base + (b + 2) * 8 * 32), _MM_HINT_T0);
      }
      if constexpr (Tm <= 4) {
        __m256i ai_e[Tm], ai_o[Tm];
        for (std::size_t k = 0; k < Tm; ++k) {
          ai_e[k] = _mm256_setzero_si256();
          ai_o[k] = _mm256_setzero_si256();
        }
        for (std::size_t g = 0; g < 8; ++g) {
          const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + g * 32));
          const __m256i w0 = _mm256_and_si256(p, mask_lo);
          for (std::size_t k = 0; k < Tm; ++k) {
            std::int32_t ve;
            std::memcpy(&ve, x_q_eo + (m0 + k) * K + b * 64 + g * 4, 4);
            ai_e[k] = _mm256_dpbusd_avx_epi32(ai_e[k], w0, _mm256_set1_epi32(ve));
          }
          const __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(p, 4), mask_lo);
          for (std::size_t k = 0; k < Tm; ++k) {
            std::int32_t vo;
            std::memcpy(&vo, x_q_eo + (m0 + k) * K + b * 64 + 32 + g * 4, 4);
            ai_o[k] = _mm256_dpbusd_avx_epi32(ai_o[k], w1, _mm256_set1_epi32(vo));
          }
        }
        const __m256 vws = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws_base + b * 8)));
        for (std::size_t k = 0; k < Tm; ++k) {
          const __m256i vxsum = _mm256_set1_epi32(x_sums8[(m0 + k) * nb + b]);
          const __m256 vxs = _mm256_set1_ps(x_scales[(m0 + k) * nb + b]);
          const __m256i ai = _mm256_add_epi32(ai_e[k], ai_o[k]);
          const __m256 f = _mm256_cvtepi32_ps(_mm256_sub_epi32(ai, vxsum));
          acc_f[k] = _mm256_fmadd_ps(f, _mm256_mul_ps(vws, vxs), acc_f[k]);
        }
      } else {
        __m256i acc_i[Tm];
        for (std::size_t k = 0; k < Tm; ++k) acc_i[k] = _mm256_setzero_si256();
        for (std::size_t g = 0; g < 8; ++g) {
          const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + g * 32));
          const __m256i w0 = _mm256_and_si256(p, mask_lo);
          for (std::size_t k = 0; k < Tm; ++k) {
            std::int32_t ve;
            std::memcpy(&ve, x_q_eo + (m0 + k) * K + b * 64 + g * 4, 4);
            acc_i[k] = _mm256_dpbusd_avx_epi32(acc_i[k], w0, _mm256_set1_epi32(ve));
          }
          const __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(p, 4), mask_lo);
          for (std::size_t k = 0; k < Tm; ++k) {
            std::int32_t vo;
            std::memcpy(&vo, x_q_eo + (m0 + k) * K + b * 64 + 32 + g * 4, 4);
            acc_i[k] = _mm256_dpbusd_avx_epi32(acc_i[k], w1, _mm256_set1_epi32(vo));
          }
        }
        const __m256 vws = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws_base + b * 8)));
        for (std::size_t k = 0; k < Tm; ++k) {
          const __m256i vxsum = _mm256_set1_epi32(x_sums8[(m0 + k) * nb + b]);
          const __m256 vxs = _mm256_set1_ps(x_scales[(m0 + k) * nb + b]);
          const __m256 f = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc_i[k], vxsum));
          acc_f[k] = _mm256_fmadd_ps(f, _mm256_mul_ps(vws, vxs), acc_f[k]);
        }
      }
    }
    for (std::size_t k = 0; k < Tm; ++k) {
      if constexpr (WriteDirect) store8(m0 + k, r, acc_f[k]);
      else _mm256_store_ps(acc_buf[buf_off + k], acc_f[k]);
    }
  };

  auto dispatchM6 = [&](std::size_t tm, auto&& fn) noexcept {
    switch (tm) {
      case 6: fn.template operator()<6>(); break;
      case 5: fn.template operator()<5>(); break;
      case 4: fn.template operator()<4>(); break;
      case 3: fn.template operator()<3>(); break;
      case 2: fn.template operator()<2>(); break;
      case 1: fn.template operator()<1>(); break;
      default: break;
    }
  };

  if (M > 6 && nb > 16) {
    constexpr std::size_t kMBlk = 32;
    constexpr std::size_t kKb = 16;
    for (std::size_t r = row_begin; r < row_end; r += 8) {
      const std::size_t rn = r / 8;
      const std::uint8_t* wp_base = w_n8k8 + rn * nb * 8 * 32;
      const std::uint16_t* ws_base = w_scales_t + rn * nb * 8;
      for (std::size_t m_outer = 0; m_outer < M; m_outer += kMBlk) {
        const std::size_t m_cnt = std::min<std::size_t>(kMBlk, M - m_outer);
        alignas(32) float acc_buf[kMBlk][8] = {};
        for (std::size_t b0 = 0; b0 < nb; b0 += kKb) {
          const std::size_t b_end = std::min<std::size_t>(nb, b0 + kKb);
          for (std::size_t mk = 0; mk < m_cnt; mk += 6) {
            const std::size_t tm = std::min<std::size_t>(6, m_cnt - mk);
            dispatchM6(tm, [&]<std::size_t Tm>() {
              runBlock8Range.template operator()<Tm, false>(m_outer + mk, r, b0, b_end, wp_base, ws_base, acc_buf, mk);
            });
          }
        }
        for (std::size_t mk = 0; mk < m_cnt; ++mk) store8(m_outer + mk, r, _mm256_load_ps(acc_buf[mk]));
      }
    }
    return;
  }

  auto runBlock16M4 = [&]<std::size_t Tm>(std::size_t m0, std::size_t r, const std::uint8_t* wp0, const std::uint8_t* wp1,
                                          const std::uint16_t* ws0, const std::uint16_t* ws1) noexcept {
    alignas(32) float acc_f0[Tm][8] = {};
    alignas(32) float acc_f1[Tm][8] = {};
    for (std::size_t b = 0; b < nb; ++b) {
      const std::uint8_t* p0 = wp0 + b * 256;
      const std::uint8_t* p1 = wp1 + b * 256;
      if (b + 2 < nb) {
        _mm_prefetch(reinterpret_cast<const char*>(wp0 + (b + 2) * 256), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(wp1 + (b + 2) * 256), _MM_HINT_T0);
      }
      __m256i a0[Tm], a1[Tm];
      for (std::size_t k = 0; k < Tm; ++k) {
        a0[k] = _mm256_setzero_si256();
        a1[k] = _mm256_setzero_si256();
      }
      for (std::size_t g = 0; g < 8; ++g) {
        const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + g * 32));
        const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + g * 32));
        const __m256i we0 = _mm256_and_si256(q0, mask_lo);
        const __m256i we1 = _mm256_and_si256(q1, mask_lo);
        for (std::size_t k = 0; k < Tm; ++k) {
          std::int32_t ve;
          std::memcpy(&ve, x_q_eo + (m0 + k) * K + b * 64 + g * 4, 4);
          const __m256i xve = _mm256_set1_epi32(ve);
          a0[k] = _mm256_dpbusd_avx_epi32(a0[k], we0, xve);
          a1[k] = _mm256_dpbusd_avx_epi32(a1[k], we1, xve);
        }
        const __m256i wo0 = _mm256_and_si256(_mm256_srli_epi16(q0, 4), mask_lo);
        const __m256i wo1 = _mm256_and_si256(_mm256_srli_epi16(q1, 4), mask_lo);
        for (std::size_t k = 0; k < Tm; ++k) {
          std::int32_t vo;
          std::memcpy(&vo, x_q_eo + (m0 + k) * K + b * 64 + 32 + g * 4, 4);
          const __m256i xvo = _mm256_set1_epi32(vo);
          a0[k] = _mm256_dpbusd_avx_epi32(a0[k], wo0, xvo);
          a1[k] = _mm256_dpbusd_avx_epi32(a1[k], wo1, xvo);
        }
      }
      const __m256 vws0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws0 + b * 8)));
      const __m256 vws1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws1 + b * 8)));
      for (std::size_t k = 0; k < Tm; ++k) {
        const __m256i vxsum = _mm256_set1_epi32(x_sums8[(m0 + k) * nb + b]);
        const __m256 vxs = _mm256_set1_ps(x_scales[(m0 + k) * nb + b]);
        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(a0[k], vxsum));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(a1[k], vxsum));
        _mm256_store_ps(acc_f0[k], _mm256_fmadd_ps(f0, _mm256_mul_ps(vws0, vxs), _mm256_load_ps(acc_f0[k])));
        _mm256_store_ps(acc_f1[k], _mm256_fmadd_ps(f1, _mm256_mul_ps(vws1, vxs), _mm256_load_ps(acc_f1[k])));
      }
    }
    for (std::size_t k = 0; k < Tm; ++k) {
      store8(m0 + k, r + 0, _mm256_load_ps(acc_f0[k]));
      store8(m0 + k, r + 8, _mm256_load_ps(acc_f1[k]));
    }
  };

  auto runBlock8 = [&]<std::size_t Tm>(std::size_t m0, std::size_t r, const std::uint8_t* wp_base,
                                       const std::uint16_t* ws_base) noexcept {
    runBlock8Range.template operator()<Tm, true>(m0, r, 0, nb, wp_base, ws_base, nullptr, 0);
  };

  std::size_t r = row_begin;
  if (M >= 16) {
    for (; r + 16 <= row_end; r += 16) {
      const std::size_t rn = r / 8;
      const std::uint8_t* wp0 = w_n8k8 + rn * nb * 256;
      const std::uint8_t* wp1 = wp0 + nb * 256;
      const std::uint16_t* ws0 = w_scales_t + rn * nb * 8;
      const std::uint16_t* ws1 = ws0 + nb * 8;
      runBlisN16LoopVnni<false, 1>(
          x_q_eo, x_scales, x_sums8, M, K, nb, wp0, wp1, ws0, ws1,
          r, row_end, bias, out, out_stride, accum_weight, accum, unpackQ4N8K8BlisVnni);
    }
  } else if (M <= 4) {
    for (; r + 16 <= row_end; r += 16) {
      const std::size_t rn = r / 8;
      const std::uint8_t* wp0 = w_n8k8 + rn * nb * 256;
      const std::uint8_t* wp1 = wp0 + nb * 256;
      const std::uint16_t* ws0 = w_scales_t + rn * nb * 8;
      const std::uint16_t* ws1 = ws0 + nb * 8;
      switch (M) {
        case 4: runBlock16M4.template operator()<4>(0, r, wp0, wp1, ws0, ws1); break;
        case 3: runBlock16M4.template operator()<3>(0, r, wp0, wp1, ws0, ws1); break;
        case 2: runBlock16M4.template operator()<2>(0, r, wp0, wp1, ws0, ws1); break;
        default: break;
      }
    }
  }
  for (; r < row_end; r += 8) {
    const std::size_t rn = r / 8;
    const std::uint8_t* wp_base = w_n8k8 + rn * nb * 8 * 32;
    const std::uint16_t* ws_base = w_scales_t + rn * nb * 8;
    for (std::size_t m0 = 0; m0 < M; m0 += 6) {
      const std::size_t tm = std::min<std::size_t>(6, M - m0);
      dispatchM6(tm, [&]<std::size_t Tm>() {
        runBlock8.template operator()<Tm>(m0, r, wp_base, ws_base);
      });
    }
  }
}

void matmulQ2N8K16RangeVnni(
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
  const __m256i mask2 = _mm256_set1_epi8(0x03);

  auto store8 = [&](std::size_t m, std::size_t r, __m256 val) noexcept {
    if (bias) {
      if (r + 8 <= row_end) {
        val = _mm256_add_ps(val, _mm256_loadu_ps(bias + r));
      } else {
        alignas(32) float b_arr[8] = {};
        for (std::size_t i = 0; r + i < row_end; ++i) b_arr[i] = bias[r + i];
        val = _mm256_add_ps(val, _mm256_load_ps(b_arr));
      }
    }
    if (r + 8 <= row_end) {
      float* dst = out + m * out_stride + r;
      if (accum) val = _mm256_fmadd_ps(val, _mm256_set1_ps(accum_weight), _mm256_loadu_ps(dst));
      _mm256_storeu_ps(dst, val);
    } else {
      alignas(32) float tmp[8];
      _mm256_store_ps(tmp, val);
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
      const std::uint8_t* wp0 = w_n8k16 + rn * nb * 128;
      const std::uint8_t* wp1 = wp0 + nb * 128;
      const std::uint16_t* ws0 = w_scales_t + rn * nb * 8;
      const std::uint16_t* ws1 = ws0 + nb * 8;
      __m256 af0 = _mm256_setzero_ps();
      __m256 af1 = _mm256_setzero_ps();
      for (std::size_t b = 0; b < nb; ++b) {
        if (b + 2 < nb) {
          _mm_prefetch(reinterpret_cast<const char*>(wp0 + (b + 2) * 128), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(wp1 + (b + 2) * 128), _MM_HINT_T0);
        }
        const std::uint8_t* p0 = wp0 + b * 128;
        const std::uint8_t* p1 = wp1 + b * 128;
        const std::int8_t* xq = x_q_m4 + b * 64;
        __m256i ai0 = _mm256_setzero_si256();
        __m256i ai1 = _mm256_setzero_si256();
        for (std::size_t g = 0; g < 4; ++g) {
          std::int32_t v0, v1, v2, v3;
          std::memcpy(&v0, xq + 0 + g * 4, 4);
          std::memcpy(&v1, xq + 16 + g * 4, 4);
          std::memcpy(&v2, xq + 32 + g * 4, 4);
          std::memcpy(&v3, xq + 48 + g * 4, 4);
          const __m256i xv0 = _mm256_set1_epi32(v0);
          const __m256i xv1 = _mm256_set1_epi32(v1);
          const __m256i xv2 = _mm256_set1_epi32(v2);
          const __m256i xv3 = _mm256_set1_epi32(v3);
          const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + g * 32));
          const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + g * 32));
          ai0 = _mm256_dpbusd_avx_epi32(ai0, _mm256_and_si256(q0, mask2), xv0);
          ai0 = _mm256_dpbusd_avx_epi32(ai0, _mm256_and_si256(_mm256_srli_epi16(q0, 2), mask2), xv1);
          ai0 = _mm256_dpbusd_avx_epi32(ai0, _mm256_and_si256(_mm256_srli_epi16(q0, 4), mask2), xv2);
          ai0 = _mm256_dpbusd_avx_epi32(ai0, _mm256_and_si256(_mm256_srli_epi16(q0, 6), mask2), xv3);
          ai1 = _mm256_dpbusd_avx_epi32(ai1, _mm256_and_si256(q1, mask2), xv0);
          ai1 = _mm256_dpbusd_avx_epi32(ai1, _mm256_and_si256(_mm256_srli_epi16(q1, 2), mask2), xv1);
          ai1 = _mm256_dpbusd_avx_epi32(ai1, _mm256_and_si256(_mm256_srli_epi16(q1, 4), mask2), xv2);
          ai1 = _mm256_dpbusd_avx_epi32(ai1, _mm256_and_si256(_mm256_srli_epi16(q1, 6), mask2), xv3);
        }
        const __m256i vxsum = _mm256_set1_epi32(x_sums2[b]);
        const __m256 vxs = _mm256_set1_ps(x_scales[b]);
        const __m256 vws0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws0 + b * 8)));
        const __m256 vws1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws1 + b * 8)));
        af0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ai0, vxsum)), _mm256_mul_ps(vws0, vxs), af0);
        af1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ai1, vxsum)), _mm256_mul_ps(vws1, vxs), af1);
      }
      store8(0, r + 0, af0);
      store8(0, r + 8, af1);
    }
    for (; r < row_end; r += 8) {
      const std::size_t rn = r / 8;
      const std::uint8_t* wp0 = w_n8k16 + rn * nb * 128;
      const std::uint16_t* ws0 = w_scales_t + rn * nb * 8;
      __m256 af0 = _mm256_setzero_ps();
      for (std::size_t b = 0; b < nb; ++b) {
        if (b + 2 < nb) {
          _mm_prefetch(reinterpret_cast<const char*>(wp0 + (b + 2) * 128), _MM_HINT_T0);
        }
        const std::uint8_t* p0 = wp0 + b * 128;
        const std::int8_t* xq = x_q_m4 + b * 64;
        __m256i ai0 = _mm256_setzero_si256();
        for (std::size_t g = 0; g < 4; ++g) {
          std::int32_t v0, v1, v2, v3;
          std::memcpy(&v0, xq + 0 + g * 4, 4);
          std::memcpy(&v1, xq + 16 + g * 4, 4);
          std::memcpy(&v2, xq + 32 + g * 4, 4);
          std::memcpy(&v3, xq + 48 + g * 4, 4);
          const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + g * 32));
          ai0 = _mm256_dpbusd_avx_epi32(ai0, _mm256_and_si256(q0, mask2), _mm256_set1_epi32(v0));
          ai0 = _mm256_dpbusd_avx_epi32(ai0, _mm256_and_si256(_mm256_srli_epi16(q0, 2), mask2), _mm256_set1_epi32(v1));
          ai0 = _mm256_dpbusd_avx_epi32(ai0, _mm256_and_si256(_mm256_srli_epi16(q0, 4), mask2), _mm256_set1_epi32(v2));
          ai0 = _mm256_dpbusd_avx_epi32(ai0, _mm256_and_si256(_mm256_srli_epi16(q0, 6), mask2), _mm256_set1_epi32(v3));
        }
        const __m256i vxsum = _mm256_set1_epi32(x_sums2[b]);
        const __m256 vxs = _mm256_set1_ps(x_scales[b]);
        const __m256 vws0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws0 + b * 8)));
        af0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ai0, vxsum)), _mm256_mul_ps(vws0, vxs), af0);
      }
      store8(0, r, af0);
    }
    return;
  }

  auto runBlock8Range = [&]<std::size_t Tm, bool WriteDirect>(
      std::size_t m0, std::size_t r, std::size_t b_begin, std::size_t b_end,
      const std::uint8_t* wp_base, const std::uint16_t* ws_base,
      float acc_buf[][8], std::size_t buf_off) noexcept {
    __m256 acc_f[Tm];
    for (std::size_t k = 0; k < Tm; ++k) {
      if constexpr (WriteDirect) acc_f[k] = _mm256_setzero_ps();
      else acc_f[k] = _mm256_load_ps(acc_buf[buf_off + k]);
    }
    for (std::size_t b = b_begin; b < b_end; ++b) {
      const std::uint8_t* wp = wp_base + b * 128;
      if (b + 2 < b_end) _mm_prefetch(reinterpret_cast<const char*>(wp_base + (b + 2) * 128), _MM_HINT_T0);
      __m256i acc_i[Tm];
      for (std::size_t k = 0; k < Tm; ++k) acc_i[k] = _mm256_setzero_si256();
      for (std::size_t g = 0; g < 4; ++g) {
        const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + g * 32));
        for (std::size_t lane = 0; lane < 4; ++lane) {
          const __m256i w = (lane == 0)
              ? _mm256_and_si256(q, mask2)
              : _mm256_and_si256(_mm256_srli_epi16(q, static_cast<int>(lane * 2)), mask2);
          for (std::size_t k = 0; k < Tm; ++k) {
            std::int32_t vx;
            std::memcpy(&vx, x_q_m4 + (m0 + k) * K + b * 64 + lane * 16 + g * 4, 4);
            acc_i[k] = _mm256_dpbusd_avx_epi32(acc_i[k], w, _mm256_set1_epi32(vx));
          }
        }
      }
      const __m256 vws = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws_base + b * 8)));
      for (std::size_t k = 0; k < Tm; ++k) {
        const __m256i vxsum = _mm256_set1_epi32(x_sums2[(m0 + k) * nb + b]);
        const __m256 vxs = _mm256_set1_ps(x_scales[(m0 + k) * nb + b]);
        const __m256 f = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc_i[k], vxsum));
        acc_f[k] = _mm256_fmadd_ps(f, _mm256_mul_ps(vws, vxs), acc_f[k]);
      }
    }
    for (std::size_t k = 0; k < Tm; ++k) {
      if constexpr (WriteDirect) store8(m0 + k, r, acc_f[k]);
      else _mm256_store_ps(acc_buf[buf_off + k], acc_f[k]);
    }
  };

  auto dispatchM6 = [&](std::size_t tm, auto&& fn) noexcept {
    switch (tm) {
      case 6: fn.template operator()<6>(); break;
      case 5: fn.template operator()<5>(); break;
      case 4: fn.template operator()<4>(); break;
      case 3: fn.template operator()<3>(); break;
      case 2: fn.template operator()<2>(); break;
      case 1: fn.template operator()<1>(); break;
      default: break;
    }
  };

  std::size_t r = row_begin;
  if (M >= 16) {
    for (; r + 16 <= row_end; r += 16) {
      const std::size_t rn = r / 8;
      const std::uint8_t* wp0 = w_n8k16 + rn * nb * 128;
      const std::uint8_t* wp1 = wp0 + nb * 128;
      const std::uint16_t* ws0 = w_scales_t + rn * nb * 8;
      const std::uint16_t* ws1 = ws0 + nb * 8;
      runBlisN16LoopVnni<false, 1>(
          x_q_m4, x_scales, x_sums2, M, K, nb, wp0, wp1, ws0, ws1,
          r, row_end, bias, out, out_stride, accum_weight, accum, unpackQ2N8K16BlisVnni);
    }
  }
  for (; r < row_end; r += 8) {
    const std::size_t rn = r / 8;
    const std::uint8_t* wp_base = w_n8k16 + rn * nb * 128;
    const std::uint16_t* ws_base = w_scales_t + rn * nb * 8;
    if (M > 6 && nb > 16) {
      constexpr std::size_t kMBlk = 32;
      constexpr std::size_t kKb = 16;
      for (std::size_t m_outer = 0; m_outer < M; m_outer += kMBlk) {
        const std::size_t m_cnt = std::min<std::size_t>(kMBlk, M - m_outer);
        alignas(32) float acc_buf[kMBlk][8] = {};
        for (std::size_t b0 = 0; b0 < nb; b0 += kKb) {
          const std::size_t b_end = std::min<std::size_t>(nb, b0 + kKb);
          for (std::size_t mk = 0; mk < m_cnt; mk += 6) {
            const std::size_t tm = std::min<std::size_t>(6, m_cnt - mk);
            dispatchM6(tm, [&]<std::size_t Tm>() {
              runBlock8Range.template operator()<Tm, false>(m_outer + mk, r, b0, b_end, wp_base, ws_base, acc_buf, mk);
            });
          }
        }
        for (std::size_t mk = 0; mk < m_cnt; ++mk) store8(m_outer + mk, r, _mm256_load_ps(acc_buf[mk]));
      }
    } else {
      for (std::size_t m0 = 0; m0 < M; m0 += 6) {
        const std::size_t tm = std::min<std::size_t>(6, M - m0);
        dispatchM6(tm, [&]<std::size_t Tm>() {
          runBlock8Range.template operator()<Tm, true>(m0, r, 0, nb, wp_base, ws_base, nullptr, 0);
        });
      }
    }
  }
}

void matmulQ8N8K8RouterVnni(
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
  for (std::size_t r = row_begin; r < row_end; r += 8) {
    const std::size_t rn = r / 8;
    const std::int8_t* wp_base = w_n8k8 + rn * nb * 8 * 64;
    const float* ws_base = w_scales_t + rn * nb * 8;
    const std::int32_t* wsum_base = w_sum128_t + rn * nb * 8;
    for (std::size_t m0 = 0; m0 < M; m0 += 8) {
      const std::size_t tm = std::min<std::size_t>(8, M - m0);
      __m256 acc_f[8];
      for (std::size_t k = 0; k < tm; ++k) acc_f[k] = _mm256_setzero_ps();
      for (std::size_t b = 0; b < nb; ++b) {
        const std::int8_t* wp = wp_base + b * 8 * 64;
        __m256i acc_i[8];
        for (std::size_t k = 0; k < tm; ++k) acc_i[k] = _mm256_setzero_si256();
        for (std::size_t g = 0; g < 8; ++g) {
          const __m256i we = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + g * 64 + 0));
          const __m256i wo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + g * 64 + 32));
          for (std::size_t k = 0; k < tm; ++k) {
            const std::uint8_t* xe = reinterpret_cast<const std::uint8_t*>(x_q_eo + (m0 + k) * K + b * 64 + g * 4);
            const std::uint8_t* xo = xe + 32;
            std::uint32_t ve = 0, vo = 0;
            std::memcpy(&ve, xe, 4);
            std::memcpy(&vo, xo, 4);
            ve ^= 0x80808080u;
            vo ^= 0x80808080u;
            acc_i[k] = _mm256_dpbusd_avx_epi32(acc_i[k], _mm256_set1_epi32(static_cast<int>(ve)), we);
            acc_i[k] = _mm256_dpbusd_avx_epi32(acc_i[k], _mm256_set1_epi32(static_cast<int>(vo)), wo);
          }
        }
        const __m256 vws = _mm256_loadu_ps(ws_base + b * 8);
        const __m256i vwsum = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wsum_base + b * 8));
        for (std::size_t k = 0; k < tm; ++k) {
          const __m256 vxs = _mm256_set1_ps(x_scales[(m0 + k) * nb + b]);
          const __m256 f = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc_i[k], vwsum));
          acc_f[k] = _mm256_fmadd_ps(f, _mm256_mul_ps(vws, vxs), acc_f[k]);
        }
      }
      for (std::size_t k = 0; k < tm; ++k) {
        __m256 val = acc_f[k];
        if (bias) {
          if (r + 8 <= row_end) {
            val = _mm256_add_ps(val, _mm256_loadu_ps(bias + r));
          } else {
            alignas(32) float b_arr[8] = {};
            for (std::size_t i = 0; r + i < row_end; ++i) b_arr[i] = bias[r + i];
            val = _mm256_add_ps(val, _mm256_load_ps(b_arr));
          }
        }
        if (r + 8 <= row_end) {
          _mm256_storeu_ps(out + (m0 + k) * out_stride + r, val);
        } else {
          alignas(32) float tmp[8];
          _mm256_store_ps(tmp, val);
          for (std::size_t i = 0; r + i < row_end; ++i) out[(m0 + k) * out_stride + r + i] = tmp[i];
        }
      }
    }
  }
}

void lmHeadN8K8ScoreTileVnni(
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
  const __m256i mask_lo = _mm256_set1_epi8(0x0F);

  auto storeOut = [&](std::size_t k, std::size_t r, __m256 val) noexcept {
    if (r + 8 <= end) {
      _mm256_storeu_ps(out_logits + k * out_stride + (r - begin), val);
    } else {
      alignas(32) float tmp[8];
      _mm256_store_ps(tmp, val);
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
      const std::uint8_t* wp0 = w_n8k8 + rn * nb * 8 * 32;
      const std::uint8_t* wp1 = wp0 + nb * 8 * 32;
      const std::uint16_t* ws0 = w_scales_t + rn * nb * 8;
      const std::uint16_t* ws1 = ws0 + nb * 8;
      __m256 af0 = _mm256_setzero_ps();
      __m256 af1 = _mm256_setzero_ps();
      for (std::size_t b = 0; b < nb; ++b) {
        if (b + 2 < nb) {
          _mm_prefetch(reinterpret_cast<const char*>(wp0 + (b + 2) * 8 * 32), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(wp1 + (b + 2) * 8 * 32), _MM_HINT_T0);
        }
        const std::uint8_t* p0 = wp0 + b * 8 * 32;
        const std::uint8_t* p1 = wp1 + b * 8 * 32;
        const std::int8_t* xe = xq + b * 64;
        const std::int8_t* xo = xe + 32;
        __m256i ai0 = _mm256_setzero_si256();
        __m256i ai1 = _mm256_setzero_si256();
        for (std::size_t g = 0; g < 8; ++g) {
          std::int32_t ve, vo;
          std::memcpy(&ve, xe + g * 4, 4);
          std::memcpy(&vo, xo + g * 4, 4);
          const __m256i xve = _mm256_set1_epi32(ve);
          const __m256i xvo = _mm256_set1_epi32(vo);
          const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + g * 32));
          const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + g * 32));
          ai0 = _mm256_dpbusd_avx_epi32(ai0, _mm256_and_si256(q0, mask_lo), xve);
          ai0 = _mm256_dpbusd_avx_epi32(ai0, _mm256_and_si256(_mm256_srli_epi16(q0, 4), mask_lo), xvo);
          ai1 = _mm256_dpbusd_avx_epi32(ai1, _mm256_and_si256(q1, mask_lo), xve);
          ai1 = _mm256_dpbusd_avx_epi32(ai1, _mm256_and_si256(_mm256_srli_epi16(q1, 4), mask_lo), xvo);
        }
        const __m256i vxsum = _mm256_set1_epi32(xsum[b]);
        const __m256 vxs = _mm256_set1_ps(xs[b]);
        const __m256 vws0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws0 + b * 8)));
        const __m256 vws1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws1 + b * 8)));
        af0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ai0, vxsum)), _mm256_mul_ps(vws0, vxs), af0);
        af1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ai1, vxsum)), _mm256_mul_ps(vws1, vxs), af1);
      }
      storeOut(0, r + 0, af0);
      storeOut(0, r + 8, af1);
    }
    for (; r < end; r += 8) {
      const std::size_t rn = r / 8;
      const std::uint8_t* wp0 = w_n8k8 + rn * nb * 8 * 32;
      const std::uint16_t* ws0 = w_scales_t + rn * nb * 8;
      __m256 af0 = _mm256_setzero_ps();
      for (std::size_t b = 0; b < nb; ++b) {
        if (b + 2 < nb) {
          _mm_prefetch(reinterpret_cast<const char*>(wp0 + (b + 2) * 8 * 32), _MM_HINT_T0);
        }
        const std::uint8_t* p0 = wp0 + b * 8 * 32;
        const std::int8_t* xe = xq + b * 64;
        const std::int8_t* xo = xe + 32;
        __m256i ai0 = _mm256_setzero_si256();
        for (std::size_t g = 0; g < 8; ++g) {
          std::int32_t ve, vo;
          std::memcpy(&ve, xe + g * 4, 4);
          std::memcpy(&vo, xo + g * 4, 4);
          const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + g * 32));
          ai0 = _mm256_dpbusd_avx_epi32(ai0, _mm256_and_si256(q0, mask_lo), _mm256_set1_epi32(ve));
          ai0 = _mm256_dpbusd_avx_epi32(ai0, _mm256_and_si256(_mm256_srli_epi16(q0, 4), mask_lo), _mm256_set1_epi32(vo));
        }
        const __m256i vxsum = _mm256_set1_epi32(xsum[b]);
        const __m256 vxs = _mm256_set1_ps(xs[b]);
        const __m256 vws0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws0 + b * 8)));
        af0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ai0, vxsum)), _mm256_mul_ps(vws0, vxs), af0);
      }
      storeOut(0, r, af0);
    }
    return;
  }

  std::size_t r = begin;
  if (K_tile >= 8 && nb > 0) {
    thread_local VnniBlisScratch s;
    for (; r + 16 <= end; r += 16) {
      const std::size_t rn = r / 8;
      const std::uint8_t* wp0 = w_n8k8 + rn * nb * 256;
      const std::uint8_t* wp1 = wp0 + nb * 256;
      const std::uint16_t* ws0 = w_scales_t + rn * nb * 8;
      const std::uint16_t* ws1 = ws0 + nb * 8;
      for (std::size_t k_outer = 0; k_outer < K_tile; k_outer += kVnniBlisMBlk) {
        const std::size_t k_cnt = std::min<std::size_t>(kVnniBlisMBlk, K_tile - k_outer);
        for (std::size_t b0 = 0; b0 < nb; b0 += kVnniBlisKcBlk) {
          const std::size_t kcnt = std::min<std::size_t>(kVnniBlisKcBlk, nb - b0);
          unpackQ4N8K8BlisVnni(wp0, wp1, ws0, ws1, b0, kcnt, s);
          for (std::size_t mk = 0; mk < k_cnt; mk += 3) {
            const std::size_t tm = std::min<std::size_t>(3, k_cnt - mk);
            dispatchM6Vnni(tm, [&]<std::size_t Tm>() {
              const std::int8_t* xp[Tm];
              const float* xsp[Tm];
              const std::int32_t* xsup[Tm];
              for (std::size_t j = 0; j < Tm; ++j) {
                xp[j] = x_q_eo[k_outer + mk + j] + b0 * 64;
                xsp[j] = x_scales[k_outer + mk + j] + b0;
                xsup[j] = x_sums8[k_outer + mk + j] + b0;
              }
              if (b0 == 0) {
                runBlisN16MicroVnni<Tm, false, true>(
                    s, kcnt, xp, xsp, xsup, 0, s.acc_buf + mk * 16, 16);
              } else {
                runBlisN16MicroVnni<Tm, false, false>(
                    s, kcnt, xp, xsp, xsup, 0, s.acc_buf + mk * 16, 16);
              }
            });
          }
        }
        for (std::size_t mk = 0; mk < k_cnt; ++mk) {
          storeOut(k_outer + mk, r + 0, _mm256_load_ps(s.acc_buf + mk * 16 + 0));
          storeOut(k_outer + mk, r + 8, _mm256_load_ps(s.acc_buf + mk * 16 + 8));
        }
      }
    }
  }
  for (; r + 16 <= end; r += 16) {
    const std::size_t rn = r / 8;
    const std::uint8_t* wp0 = w_n8k8 + rn * nb * 256;
    const std::uint8_t* wp1 = wp0 + nb * 256;
    const std::uint16_t* ws0 = w_scales_t + rn * nb * 8;
    const std::uint16_t* ws1 = ws0 + nb * 8;
    for (std::size_t k0 = 0; k0 < K_tile; k0 += 4) {
      const std::size_t tk = std::min<std::size_t>(4, K_tile - k0);
      dispatchM6Vnni(tk, [&]<std::size_t Tm>() {
        const std::int8_t* xp[Tm];
        const float* xsp[Tm];
        const std::int32_t* xsup[Tm];
        for (std::size_t j = 0; j < Tm; ++j) {
          xp[j] = x_q_eo[k0 + j];
          xsp[j] = x_scales[k0 + j];
          xsup[j] = x_sums8[k0 + j];
        }
        alignas(32) float acc_f0[Tm][8] = {};
        alignas(32) float acc_f1[Tm][8] = {};
        for (std::size_t b = 0; b < nb; ++b) {
          const std::uint8_t* p0 = wp0 + b * 256;
          const std::uint8_t* p1 = wp1 + b * 256;
          if (b + 2 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(wp0 + (b + 2) * 256), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(wp1 + (b + 2) * 256), _MM_HINT_T0);
          }
          __m256i a0[Tm], a1[Tm];
          for (std::size_t j = 0; j < Tm; ++j) {
            a0[j] = _mm256_setzero_si256();
            a1[j] = _mm256_setzero_si256();
          }
          for (std::size_t g = 0; g < 8; ++g) {
            const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + g * 32));
            const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + g * 32));
            const __m256i we0 = _mm256_and_si256(q0, mask_lo);
            const __m256i we1 = _mm256_and_si256(q1, mask_lo);
            for (std::size_t j = 0; j < Tm; ++j) {
              std::int32_t ve;
              std::memcpy(&ve, xp[j] + b * 64 + g * 4, 4);
              const __m256i xve = _mm256_set1_epi32(ve);
              a0[j] = _mm256_dpbusd_avx_epi32(a0[j], we0, xve);
              a1[j] = _mm256_dpbusd_avx_epi32(a1[j], we1, xve);
            }
            const __m256i wo0 = _mm256_and_si256(_mm256_srli_epi16(q0, 4), mask_lo);
            const __m256i wo1 = _mm256_and_si256(_mm256_srli_epi16(q1, 4), mask_lo);
            for (std::size_t j = 0; j < Tm; ++j) {
              std::int32_t vo;
              std::memcpy(&vo, xp[j] + b * 64 + 32 + g * 4, 4);
              const __m256i xvo = _mm256_set1_epi32(vo);
              a0[j] = _mm256_dpbusd_avx_epi32(a0[j], wo0, xvo);
              a1[j] = _mm256_dpbusd_avx_epi32(a1[j], wo1, xvo);
            }
          }
          const __m256 vws0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws0 + b * 8)));
          const __m256 vws1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws1 + b * 8)));
          for (std::size_t j = 0; j < Tm; ++j) {
            const __m256i vxsum = _mm256_set1_epi32(xsup[j][b]);
            const __m256 vxs = _mm256_set1_ps(xsp[j][b]);
            const __m256 f0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(a0[j], vxsum));
            const __m256 f1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(a1[j], vxsum));
            _mm256_store_ps(acc_f0[j], _mm256_fmadd_ps(f0, _mm256_mul_ps(vws0, vxs), _mm256_load_ps(acc_f0[j])));
            _mm256_store_ps(acc_f1[j], _mm256_fmadd_ps(f1, _mm256_mul_ps(vws1, vxs), _mm256_load_ps(acc_f1[j])));
          }
        }
        for (std::size_t j = 0; j < Tm; ++j) {
          storeOut(k0 + j, r + 0, _mm256_load_ps(acc_f0[j]));
          storeOut(k0 + j, r + 8, _mm256_load_ps(acc_f1[j]));
        }
      });
    }
  }
  for (; r < end; r += 8) {
    const std::size_t rn = r / 8;
    const std::uint8_t* wp_base = w_n8k8 + rn * nb * 8 * 32;
    const std::uint16_t* ws_base = w_scales_t + rn * nb * 8;
    for (std::size_t k0 = 0; k0 < K_tile; k0 += 6) {
      const std::size_t tk = std::min<std::size_t>(6, K_tile - k0);
      dispatchM6Vnni(tk, [&]<std::size_t Tm>() {
        const std::int8_t* xp[Tm];
        const float* xsp[Tm];
        const std::int32_t* xsup[Tm];
        for (std::size_t j = 0; j < Tm; ++j) {
          xp[j] = x_q_eo[k0 + j];
          xsp[j] = x_scales[k0 + j];
          xsup[j] = x_sums8[k0 + j];
        }
        __m256 acc_f[Tm];
        for (std::size_t j = 0; j < Tm; ++j) acc_f[j] = _mm256_setzero_ps();
        for (std::size_t b = 0; b < nb; ++b) {
          const std::uint8_t* wp = wp_base + b * 8 * 32;
          if (b + 2 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(wp_base + (b + 2) * 8 * 32), _MM_HINT_T0);
          }
          __m256i acc_i[Tm];
          for (std::size_t j = 0; j < Tm; ++j) acc_i[j] = _mm256_setzero_si256();
          for (std::size_t g = 0; g < 8; ++g) {
            const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + g * 32));
            const __m256i w0 = _mm256_and_si256(p, mask_lo);
            for (std::size_t j = 0; j < Tm; ++j) {
              std::int32_t ve;
              std::memcpy(&ve, xp[j] + b * 64 + g * 4, 4);
              acc_i[j] = _mm256_dpbusd_avx_epi32(acc_i[j], w0, _mm256_set1_epi32(ve));
            }
            const __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(p, 4), mask_lo);
            for (std::size_t j = 0; j < Tm; ++j) {
              std::int32_t vo;
              std::memcpy(&vo, xp[j] + b * 64 + 32 + g * 4, 4);
              acc_i[j] = _mm256_dpbusd_avx_epi32(acc_i[j], w1, _mm256_set1_epi32(vo));
            }
          }
          const __m256 vws = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws_base + b * 8)));
          for (std::size_t j = 0; j < Tm; ++j) {
            const __m256i vxsum = _mm256_set1_epi32(xsup[j][b]);
            const __m256 vxs = _mm256_set1_ps(xsp[j][b]);
            const __m256 f = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc_i[j], vxsum));
            acc_f[j] = _mm256_fmadd_ps(f, _mm256_mul_ps(vws, vxs), acc_f[j]);
          }
        }
        for (std::size_t j = 0; j < Tm; ++j) storeOut(k0 + j, r, acc_f[j]);
      });
    }
  }
}

namespace {

inline __m256i expandHi32Vnni(std::uint32_t m) noexcept {
  const __m256i shuf_m = _mm256_setr_epi8(
      0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
      2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
  const __m256i bit_m = _mm256_setr_epi8(
      1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
      1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
  const __m256i four = _mm256_set1_epi8(4);
  const __m256i vm = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(m)), shuf_m);
  const __m256i hit = _mm256_cmpeq_epi8(_mm256_and_si256(vm, bit_m), bit_m);
  return _mm256_and_si256(hit, four);
}

template <bool Fp16Scales>
MTRAN_NOINLINE void matmulQ3Block64RangeVnniImpl(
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
  const __m256i mask2 = _mm256_set1_epi8(0x03);
  const __m256i sh01 = _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2);
  const __m256i sh23 = _mm256_setr_epi32(4, 4, 4, 4, 6, 6, 6, 6);

  auto unpackQ3 = [&](const std::uint8_t* ptr, __m256i& w01, __m256i& w23) noexcept {
    const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr));
    const __m256i pr = _mm256_set_m128i(p, p);
    std::uint32_t h01 = 0, h23 = 0;
    std::memcpy(&h01, ptr + 16, 4);
    std::memcpy(&h23, ptr + 20, 4);
    w01 = _mm256_or_si256(_mm256_and_si256(_mm256_srlv_epi32(pr, sh01), mask2), expandHi32Vnni(h01));
    w23 = _mm256_or_si256(_mm256_and_si256(_mm256_srlv_epi32(pr, sh23), mask2), expandHi32Vnni(h23));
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
      const std::uint8_t* wq0 = w_q3 + (r + 0) * row_qbytes;
      const std::uint8_t* wq1 = w_q3 + (r + 1) * row_qbytes;
      const std::uint8_t* wq2 = w_q3 + (r + 2) * row_qbytes;
      const std::uint8_t* wq3 = w_q3 + (r + 3) * row_qbytes;
      const std::size_t sb0 = (r + 0) * nb;
      const std::size_t sb1 = (r + 1) * nb;
      const std::size_t sb2 = (r + 2) * nb;
      const std::size_t sb3 = (r + 3) * nb;
      __m128 acc4 = _mm_setzero_ps();
      for (std::size_t b = 0; b < nb; ++b) {
        const __m256i x01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q_m4 + b * 64));
        const __m256i x23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q_m4 + b * 64 + 32));
        __m256i w01, w23;
        unpackQ3(wq0 + b * 24, w01, w23);
        const __m256i d0 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w01, x01), w23, x23);
        unpackQ3(wq1 + b * 24, w01, w23);
        const __m256i d1 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w01, x01), w23, x23);
        unpackQ3(wq2 + b * 24, w01, w23);
        const __m256i d2 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w01, x01), w23, x23);
        unpackQ3(wq3 + b * 24, w01, w23);
        const __m256i d3 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w01, x01), w23, x23);
        const __m128i sum4 = _mm_sub_epi32(hsum4x256Epi32Vnni(d0, d1, d2, d3), _mm_set1_epi32(x_sums2[b] * 2));
        const __m128 ws4 = loadScales4<Fp16Scales>(w_scales, sb0, sb1, sb2, sb3, b);
        acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4), _mm_mul_ps(ws4, _mm_set1_ps(x_scales[b])), acc4);
      }
      alignas(16) float res[4];
      _mm_store_ps(res, acc4);
      for (std::size_t i = 0; i < 4; ++i) writeOut(0, r + i, res[i]);
    }
    for (; r < row_end; ++r) {
      const std::uint8_t* wq = w_q3 + r * row_qbytes;
      const std::size_t sb = r * nb;
      float acc = 0.0f;
      for (std::size_t b = 0; b < nb; ++b) {
        __m256i w01, w23;
        unpackQ3(wq + b * 24, w01, w23);
        const __m256i x01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q_m4 + b * 64));
        const __m256i x23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q_m4 + b * 64 + 32));
        const __m256i d = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w01, x01), w23, x23);
        const std::int32_t dot = hsum256Epi32Vnni(d) - x_sums2[b] * 2;
        acc += static_cast<float>(dot) * (x_scales[b] * readScale<Fp16Scales>(w_scales, sb + b));
      }
      writeOut(0, r, acc);
    }
    return;
  }

  for (std::size_t r = row_begin; r < row_end; ++r) {
    const std::uint8_t* wq = w_q3 + r * row_qbytes;
    const std::size_t sb = r * nb;
    for (std::size_t m0 = 0; m0 < M; m0 += 16) {
      const std::size_t tile_m = std::min<std::size_t>(16, M - m0);
      alignas(16) float acc_t[16] = {};
      for (std::size_t b = 0; b < nb; ++b) {
        __m256i w01, w23;
        unpackQ3(wq + b * 24, w01, w23);
        const float ws_b = readScale<Fp16Scales>(w_scales, sb + b);
        const __m128 vws = _mm_set1_ps(ws_b);
        std::size_t k = 0;
        for (; k + 4 <= tile_m; k += 4) {
          __m256i d[4];
          for (std::size_t j = 0; j < 4; ++j) {
            const std::int8_t* xq = x_q_m4 + (m0 + k + j) * K + b * 64;
            d[j] = _mm256_dpbusd_avx_epi32(
                _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w01, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq))),
                w23, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32)));
          }
          const __m128i xsum4 = _mm_setr_epi32(
              x_sums2[(m0 + k + 0) * nb + b] * 2, x_sums2[(m0 + k + 1) * nb + b] * 2,
              x_sums2[(m0 + k + 2) * nb + b] * 2, x_sums2[(m0 + k + 3) * nb + b] * 2);
          const __m128 xs4 = _mm_setr_ps(
              x_scales[(m0 + k + 0) * nb + b], x_scales[(m0 + k + 1) * nb + b],
              x_scales[(m0 + k + 2) * nb + b], x_scales[(m0 + k + 3) * nb + b]);
          const __m128 s = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4x256Epi32Vnni(d[0], d[1], d[2], d[3]), xsum4));
          _mm_store_ps(&acc_t[k], _mm_fmadd_ps(s, _mm_mul_ps(xs4, vws), _mm_load_ps(&acc_t[k])));
        }
        for (; k < tile_m; ++k) {
          const std::int8_t* xq = x_q_m4 + (m0 + k) * K + b * 64;
          const __m256i d = _mm256_dpbusd_avx_epi32(
              _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w01, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq))),
              w23, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32)));
          const std::int32_t dot = hsum256Epi32Vnni(d) - x_sums2[(m0 + k) * nb + b] * 2;
          acc_t[k] += static_cast<float>(dot) * (x_scales[(m0 + k) * nb + b] * ws_b);
        }
      }
      for (std::size_t k = 0; k < tile_m; ++k) writeOut(m0 + k, r, acc_t[k]);
    }
  }
}

inline float hsum256PsVnni(__m256 v) noexcept {
  const __m128 lo = _mm256_castps256_ps128(v);
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}

inline __m256 fastExp256Vnni(__m256 x) noexcept {
  const __m256 lo = _mm256_set1_ps(-88.0f);
  const __m256 hi = _mm256_set1_ps(88.0f);
  x = _mm256_max_ps(x, lo);
  x = _mm256_min_ps(x, hi);
  const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
  const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
  const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
  const __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r = _mm256_fnmadd_ps(fx, ln2_hi, x);
  r = _mm256_fnmadd_ps(fx, ln2_lo, r);
  const __m256 c5 = _mm256_set1_ps(1.9875691500E-4f);
  const __m256 c4 = _mm256_set1_ps(1.3981999507E-3f);
  const __m256 c3 = _mm256_set1_ps(8.3334519073E-3f);
  const __m256 c2 = _mm256_set1_ps(4.1665795894E-2f);
  const __m256 c1 = _mm256_set1_ps(1.6666665459E-1f);
  const __m256 c0 = _mm256_set1_ps(5.0000001201E-1f);
  const __m256 one = _mm256_set1_ps(1.0f);
  __m256 p = _mm256_fmadd_ps(c5, r, c4);
  p = _mm256_fmadd_ps(p, r, c3);
  p = _mm256_fmadd_ps(p, r, c2);
  p = _mm256_fmadd_ps(p, r, c1);
  p = _mm256_fmadd_ps(p, r, c0);
  p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, one));
  const __m256i n = _mm256_cvtps_epi32(fx);
  const __m256i pow2n_i = _mm256_slli_epi32(_mm256_add_epi32(n, _mm256_set1_epi32(127)), 23);
  return _mm256_mul_ps(p, _mm256_castsi256_ps(pow2n_i));
}

inline float dotF32Vnni(const float* a, const float* b, std::size_t n) noexcept {
  __m256 s0 = _mm256_setzero_ps();
  __m256 s1 = _mm256_setzero_ps();
  std::size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
  }
  __m256 sum = _mm256_add_ps(s0, s1);
  for (; i + 8 <= n; i += 8) sum = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), sum);
  float res = hsum256PsVnni(sum);
  for (; i < n; ++i) res += a[i] * b[i];
  return res;
}

inline void gqaScanSegment128F16Vnni(
    const float q_buf[8][128],
    float o_buf[8][128],
    __m256& vm,
    __m256& vl,
    const std::uint16_t* k_head_base,
    const std::uint16_t* v_head_base,
    std::size_t t_begin,
    std::size_t t_end,
    std::size_t num_q_in_group,
    float scale) noexcept {
  const __m256 vscale = _mm256_set1_ps(scale);
  std::size_t t = t_begin;
  for (; t + 4 <= t_end; t += 4) {
    if (t + 8 <= t_end) {
      _mm_prefetch(reinterpret_cast<const char*>(k_head_base + (t + 4) * 128), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(v_head_base + (t + 4) * 128), _MM_HINT_T0);
    }
    alignas(32) float sc[4][8] = {};
    for (std::size_t u = 0; u < 4; ++u) {
      const std::uint16_t* kt = k_head_base + (t + u) * 128;
      __m256 kf[16];
      for (std::size_t d = 0; d < 16; ++d) {
        kf[d] = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kt + d * 8)));
      }
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        __m256 s0 = _mm256_setzero_ps();
        __m256 s1 = _mm256_setzero_ps();
        for (std::size_t d = 0; d < 16; d += 2) {
          s0 = _mm256_fmadd_ps(_mm256_load_ps(q_buf[g] + d * 8), kf[d], s0);
          s1 = _mm256_fmadd_ps(_mm256_load_ps(q_buf[g] + (d + 1) * 8), kf[d + 1], s1);
        }
        sc[u][g] = hsum256PsVnni(_mm256_add_ps(s0, s1));
      }
    }
    const __m256 vs0 = _mm256_mul_ps(_mm256_load_ps(sc[0]), vscale);
    const __m256 vs1 = _mm256_mul_ps(_mm256_load_ps(sc[1]), vscale);
    const __m256 vs2 = _mm256_mul_ps(_mm256_load_ps(sc[2]), vscale);
    const __m256 vs3 = _mm256_mul_ps(_mm256_load_ps(sc[3]), vscale);
    const __m256 vm_new = _mm256_max_ps(vm, _mm256_max_ps(_mm256_max_ps(vs0, vs1), _mm256_max_ps(vs2, vs3)));
    const __m256 valpha = fastExp256Vnni(_mm256_sub_ps(vm, vm_new));
    const __m256 vb0 = fastExp256Vnni(_mm256_sub_ps(vs0, vm_new));
    const __m256 vb1 = fastExp256Vnni(_mm256_sub_ps(vs1, vm_new));
    const __m256 vb2 = fastExp256Vnni(_mm256_sub_ps(vs2, vm_new));
    const __m256 vb3 = fastExp256Vnni(_mm256_sub_ps(vs3, vm_new));
    vl = _mm256_fmadd_ps(vl, valpha, _mm256_add_ps(_mm256_add_ps(vb0, vb1), _mm256_add_ps(vb2, vb3)));
    vm = vm_new;

    alignas(32) float alphas[8], b0[8], b1[8], b2[8], b3[8];
    _mm256_store_ps(alphas, valpha);
    _mm256_store_ps(b0, vb0);
    _mm256_store_ps(b1, vb1);
    _mm256_store_ps(b2, vb2);
    _mm256_store_ps(b3, vb3);
    const std::uint16_t* vt0 = v_head_base + (t + 0) * 128;
    const std::uint16_t* vt1 = v_head_base + (t + 1) * 128;
    const std::uint16_t* vt2 = v_head_base + (t + 2) * 128;
    const std::uint16_t* vt3 = v_head_base + (t + 3) * 128;
    for (std::size_t d = 0; d < 128; d += 8) {
      const __m256 v0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(vt0 + d)));
      const __m256 v1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(vt1 + d)));
      const __m256 v2 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(vt2 + d)));
      const __m256 v3 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(vt3 + d)));
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        __m256 vo = _mm256_mul_ps(_mm256_load_ps(o_buf[g] + d), _mm256_set1_ps(alphas[g]));
        vo = _mm256_fmadd_ps(_mm256_set1_ps(b0[g]), v0, vo);
        vo = _mm256_fmadd_ps(_mm256_set1_ps(b1[g]), v1, vo);
        vo = _mm256_fmadd_ps(_mm256_set1_ps(b2[g]), v2, vo);
        vo = _mm256_fmadd_ps(_mm256_set1_ps(b3[g]), v3, vo);
        _mm256_store_ps(o_buf[g] + d, vo);
      }
    }
  }
  for (; t < t_end; ++t) {
    const std::uint16_t* kt = k_head_base + t * 128;
    __m256 kf[16];
    for (std::size_t d = 0; d < 16; ++d) {
      kf[d] = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kt + d * 8)));
    }
    alignas(32) float scores[8] = {};
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      __m256 s0 = _mm256_setzero_ps();
      __m256 s1 = _mm256_setzero_ps();
      for (std::size_t d = 0; d < 16; d += 2) {
        s0 = _mm256_fmadd_ps(_mm256_load_ps(q_buf[g] + d * 8), kf[d], s0);
        s1 = _mm256_fmadd_ps(_mm256_load_ps(q_buf[g] + (d + 1) * 8), kf[d + 1], s1);
      }
      scores[g] = hsum256PsVnni(_mm256_add_ps(s0, s1));
    }
    const __m256 vscore = _mm256_mul_ps(_mm256_load_ps(scores), vscale);
    const __m256 vm_new = _mm256_max_ps(vm, vscore);
    const __m256 valpha = fastExp256Vnni(_mm256_sub_ps(vm, vm_new));
    const __m256 vbeta = fastExp256Vnni(_mm256_sub_ps(vscore, vm_new));
    vl = _mm256_fmadd_ps(vl, valpha, vbeta);
    vm = vm_new;
    alignas(32) float alphas[8], betas[8];
    _mm256_store_ps(alphas, valpha);
    _mm256_store_ps(betas, vbeta);
    const std::uint16_t* vt = v_head_base + t * 128;
    for (std::size_t d = 0; d < 128; d += 8) {
      const __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(vt + d)));
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        const __m256 vo = _mm256_load_ps(o_buf[g] + d);
        _mm256_store_ps(o_buf[g] + d,
                        _mm256_fmadd_ps(_mm256_set1_ps(betas[g]), vv,
                                        _mm256_mul_ps(vo, _mm256_set1_ps(alphas[g]))));
      }
    }
  }
}

inline void gqaScanSegment128I8Vnni(
    const float q_buf[8][128],
    float o_buf[8][128],
    __m256& vm,
    __m256& vl,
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
    alignas(32) float sc[4][8] = {};
    for (std::size_t u = 0; u < 4; ++u) {
      const std::int8_t* kt = k_head_base + (t + u) * 128;
      const float ks = scale * readScale<true>(k_scales, t + u);
      __m256 kf[16];
      for (std::size_t d = 0; d < 16; ++d) {
        kf[d] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(kt + d * 8))));
      }
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        __m256 s0 = _mm256_setzero_ps();
        __m256 s1 = _mm256_setzero_ps();
        for (std::size_t d = 0; d < 16; d += 2) {
          s0 = _mm256_fmadd_ps(_mm256_load_ps(q_buf[g] + d * 8), kf[d], s0);
          s1 = _mm256_fmadd_ps(_mm256_load_ps(q_buf[g] + (d + 1) * 8), kf[d + 1], s1);
        }
        sc[u][g] = hsum256PsVnni(_mm256_add_ps(s0, s1)) * ks;
      }
    }
    const __m256 vs0 = _mm256_load_ps(sc[0]);
    const __m256 vs1 = _mm256_load_ps(sc[1]);
    const __m256 vs2 = _mm256_load_ps(sc[2]);
    const __m256 vs3 = _mm256_load_ps(sc[3]);
    const __m256 vm_new = _mm256_max_ps(vm, _mm256_max_ps(_mm256_max_ps(vs0, vs1), _mm256_max_ps(vs2, vs3)));
    const __m256 valpha = fastExp256Vnni(_mm256_sub_ps(vm, vm_new));
    const __m256 vb0 = fastExp256Vnni(_mm256_sub_ps(vs0, vm_new));
    const __m256 vb1 = fastExp256Vnni(_mm256_sub_ps(vs1, vm_new));
    const __m256 vb2 = fastExp256Vnni(_mm256_sub_ps(vs2, vm_new));
    const __m256 vb3 = fastExp256Vnni(_mm256_sub_ps(vs3, vm_new));
    vl = _mm256_fmadd_ps(vl, valpha, _mm256_add_ps(_mm256_add_ps(vb0, vb1), _mm256_add_ps(vb2, vb3)));
    vm = vm_new;

    alignas(32) float alphas[8], b0[8], b1[8], b2[8], b3[8];
    _mm256_store_ps(alphas, valpha);
    _mm256_store_ps(b0, _mm256_mul_ps(vb0, _mm256_set1_ps(readScale<true>(v_scales, t + 0))));
    _mm256_store_ps(b1, _mm256_mul_ps(vb1, _mm256_set1_ps(readScale<true>(v_scales, t + 1))));
    _mm256_store_ps(b2, _mm256_mul_ps(vb2, _mm256_set1_ps(readScale<true>(v_scales, t + 2))));
    _mm256_store_ps(b3, _mm256_mul_ps(vb3, _mm256_set1_ps(readScale<true>(v_scales, t + 3))));
    const std::int8_t* vt0 = v_head_base + (t + 0) * 128;
    const std::int8_t* vt1 = v_head_base + (t + 1) * 128;
    const std::int8_t* vt2 = v_head_base + (t + 2) * 128;
    const std::int8_t* vt3 = v_head_base + (t + 3) * 128;
    for (std::size_t d = 0; d < 128; d += 8) {
      const __m256 v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(vt0 + d))));
      const __m256 v1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(vt1 + d))));
      const __m256 v2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(vt2 + d))));
      const __m256 v3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(vt3 + d))));
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        __m256 vo = _mm256_mul_ps(_mm256_load_ps(o_buf[g] + d), _mm256_set1_ps(alphas[g]));
        vo = _mm256_fmadd_ps(_mm256_set1_ps(b0[g]), v0, vo);
        vo = _mm256_fmadd_ps(_mm256_set1_ps(b1[g]), v1, vo);
        vo = _mm256_fmadd_ps(_mm256_set1_ps(b2[g]), v2, vo);
        vo = _mm256_fmadd_ps(_mm256_set1_ps(b3[g]), v3, vo);
        _mm256_store_ps(o_buf[g] + d, vo);
      }
    }
  }
  for (; t < t_end; ++t) {
    const std::int8_t* kt = k_head_base + t * 128;
    const float ks = scale * readScale<true>(k_scales, t);
    const float vs = readScale<true>(v_scales, t);
    __m256 kf[16];
    for (std::size_t d = 0; d < 16; ++d) {
      kf[d] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(kt + d * 8))));
    }
    alignas(32) float scores[8] = {};
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      __m256 s0 = _mm256_setzero_ps();
      __m256 s1 = _mm256_setzero_ps();
      for (std::size_t d = 0; d < 16; d += 2) {
        s0 = _mm256_fmadd_ps(_mm256_load_ps(q_buf[g] + d * 8), kf[d], s0);
        s1 = _mm256_fmadd_ps(_mm256_load_ps(q_buf[g] + (d + 1) * 8), kf[d + 1], s1);
      }
      scores[g] = hsum256PsVnni(_mm256_add_ps(s0, s1)) * ks;
    }
    const __m256 vscore = _mm256_load_ps(scores);
    const __m256 vm_new = _mm256_max_ps(vm, vscore);
    const __m256 valpha = fastExp256Vnni(_mm256_sub_ps(vm, vm_new));
    const __m256 vbeta = fastExp256Vnni(_mm256_sub_ps(vscore, vm_new));
    vl = _mm256_fmadd_ps(vl, valpha, vbeta);
    vm = vm_new;
    alignas(32) float alphas[8], betas[8];
    _mm256_store_ps(alphas, valpha);
    _mm256_store_ps(betas, _mm256_mul_ps(vbeta, _mm256_set1_ps(vs)));
    const std::int8_t* vt = v_head_base + t * 128;
    for (std::size_t d = 0; d < 128; d += 8) {
      const __m256 vv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(vt + d))));
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        const __m256 vo = _mm256_load_ps(o_buf[g] + d);
        _mm256_store_ps(o_buf[g] + d,
                        _mm256_fmadd_ps(_mm256_set1_ps(betas[g]), vv,
                                        _mm256_mul_ps(vo, _mm256_set1_ps(alphas[g]))));
      }
    }
  }
}

}  // namespace

void matmulQ3Block64RangeVnni(
    const std::int8_t* x_q_m4, const float* x_scales, const std::int32_t* x_sums2,
    std::size_t M, std::size_t K, const std::uint8_t* w_q3, const void* w_scales, bool fp16_scales,
    const float* bias, std::size_t row_begin, std::size_t row_end,
    float* out, std::size_t out_stride, float accum_weight, bool accum) noexcept {
  if (fp16_scales) {
    matmulQ3Block64RangeVnniImpl<true>(x_q_m4, x_scales, x_sums2, M, K, w_q3, w_scales, bias, row_begin, row_end, out, out_stride, accum_weight, accum);
  } else {
    matmulQ3Block64RangeVnniImpl<false>(x_q_m4, x_scales, x_sums2, M, K, w_q3, w_scales, bias, row_begin, row_end, out, out_stride, accum_weight, accum);
  }
}

void matmulQ3N8K16RangeVnni(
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
  const __m256i mask2 = _mm256_set1_epi8(0x03);
  const __m256i shuf_m = _mm256_setr_epi8(
      0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
      2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
  const __m256i bit_m = _mm256_setr_epi8(
      1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
      1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
  const __m256i four = _mm256_set1_epi8(4);
  auto expandHi = [&](const std::uint8_t* ptr) noexcept {
    std::uint32_t m = 0;
    std::memcpy(&m, ptr, 4);
    const __m256i vm = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(m)), shuf_m);
    return _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(vm, bit_m), bit_m), four);
  };

  auto store8 = [&](std::size_t m, std::size_t r, __m256 val) noexcept {
    if (bias) {
      if (r + 8 <= row_end) {
        val = _mm256_add_ps(val, _mm256_loadu_ps(bias + r));
      } else {
        alignas(32) float b_arr[8] = {};
        for (std::size_t i = 0; r + i < row_end; ++i) b_arr[i] = bias[r + i];
        val = _mm256_add_ps(val, _mm256_load_ps(b_arr));
      }
    }
    if (r + 8 <= row_end) {
      float* dst = out + m * out_stride + r;
      if (accum) val = _mm256_fmadd_ps(val, _mm256_set1_ps(accum_weight), _mm256_loadu_ps(dst));
      _mm256_storeu_ps(dst, val);
    } else {
      alignas(32) float tmp[8];
      _mm256_store_ps(tmp, val);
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
      const std::uint8_t* wp0 = w_n8k16 + rn * nb * 192;
      const std::uint8_t* wp1 = wp0 + nb * 192;
      const std::uint16_t* ws0 = w_scales_t + rn * nb * 8;
      const std::uint16_t* ws1 = ws0 + nb * 8;
      __m256 af0 = _mm256_setzero_ps();
      __m256 af1 = _mm256_setzero_ps();
      for (std::size_t b = 0; b < nb; ++b) {
        if (b + 2 < nb) {
          _mm_prefetch(reinterpret_cast<const char*>(wp0 + (b + 2) * 192), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(wp1 + (b + 2) * 192), _MM_HINT_T0);
        }
        const std::uint8_t* p0 = wp0 + b * 192;
        const std::uint8_t* p1 = wp1 + b * 192;
        const std::uint8_t* h0 = p0 + 128;
        const std::uint8_t* h1 = p1 + 128;
        const std::int8_t* xq = x_q_m4 + b * 64;
        __m256i ai0 = _mm256_setzero_si256();
        __m256i ai1 = _mm256_setzero_si256();
        for (std::size_t g = 0; g < 4; ++g) {
          std::int32_t vx0 = 0, vx1 = 0, vx2 = 0, vx3 = 0;
          std::memcpy(&vx0, xq + 0 * 16 + g * 4, 4);
          std::memcpy(&vx1, xq + 1 * 16 + g * 4, 4);
          std::memcpy(&vx2, xq + 2 * 16 + g * 4, 4);
          std::memcpy(&vx3, xq + 3 * 16 + g * 4, 4);
          const __m256i xv0 = _mm256_set1_epi32(vx0);
          const __m256i xv1 = _mm256_set1_epi32(vx1);
          const __m256i xv2 = _mm256_set1_epi32(vx2);
          const __m256i xv3 = _mm256_set1_epi32(vx3);
          {
            const std::uint8_t* hg = h0 + g * 16;
            const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + g * 32));
            ai0 = _mm256_dpbusd_avx_epi32(ai0, _mm256_or_si256(_mm256_and_si256(q, mask2), expandHi(hg + 0)), xv0);
            ai0 = _mm256_dpbusd_avx_epi32(ai0, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 2), mask2), expandHi(hg + 4)), xv1);
            ai0 = _mm256_dpbusd_avx_epi32(ai0, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 4), mask2), expandHi(hg + 8)), xv2);
            ai0 = _mm256_dpbusd_avx_epi32(ai0, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 6), mask2), expandHi(hg + 12)), xv3);
          }
          {
            const std::uint8_t* hg = h1 + g * 16;
            const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + g * 32));
            ai1 = _mm256_dpbusd_avx_epi32(ai1, _mm256_or_si256(_mm256_and_si256(q, mask2), expandHi(hg + 0)), xv0);
            ai1 = _mm256_dpbusd_avx_epi32(ai1, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 2), mask2), expandHi(hg + 4)), xv1);
            ai1 = _mm256_dpbusd_avx_epi32(ai1, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 4), mask2), expandHi(hg + 8)), xv2);
            ai1 = _mm256_dpbusd_avx_epi32(ai1, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 6), mask2), expandHi(hg + 12)), xv3);
          }
        }
        const __m256i vxsum = _mm256_set1_epi32(x_sums2[b] * 2);
        const __m256 vxs = _mm256_set1_ps(x_scales[b]);
        const __m256 vws0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws0 + b * 8)));
        const __m256 vws1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws1 + b * 8)));
        af0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ai0, vxsum)), _mm256_mul_ps(vws0, vxs), af0);
        af1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ai1, vxsum)), _mm256_mul_ps(vws1, vxs), af1);
      }
      store8(0, r + 0, af0);
      store8(0, r + 8, af1);
    }
    for (; r < row_end; r += 8) {
      const std::size_t rn = r / 8;
      const std::uint8_t* wp0 = w_n8k16 + rn * nb * 192;
      const std::uint16_t* ws0 = w_scales_t + rn * nb * 8;
      __m256 af0 = _mm256_setzero_ps();
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* p0 = wp0 + b * 192;
        const std::uint8_t* h0 = p0 + 128;
        const std::int8_t* xq = x_q_m4 + b * 64;
        __m256i ai0 = _mm256_setzero_si256();
        for (std::size_t g = 0; g < 4; ++g) {
          std::int32_t vx0 = 0, vx1 = 0, vx2 = 0, vx3 = 0;
          std::memcpy(&vx0, xq + 0 * 16 + g * 4, 4);
          std::memcpy(&vx1, xq + 1 * 16 + g * 4, 4);
          std::memcpy(&vx2, xq + 2 * 16 + g * 4, 4);
          std::memcpy(&vx3, xq + 3 * 16 + g * 4, 4);
          const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + g * 32));
          const std::uint8_t* hg0 = h0 + g * 16;
          ai0 = _mm256_dpbusd_avx_epi32(ai0, _mm256_or_si256(_mm256_and_si256(q0, mask2), expandHi(hg0 + 0)), _mm256_set1_epi32(vx0));
          ai0 = _mm256_dpbusd_avx_epi32(ai0, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q0, 2), mask2), expandHi(hg0 + 4)), _mm256_set1_epi32(vx1));
          ai0 = _mm256_dpbusd_avx_epi32(ai0, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q0, 4), mask2), expandHi(hg0 + 8)), _mm256_set1_epi32(vx2));
          ai0 = _mm256_dpbusd_avx_epi32(ai0, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q0, 6), mask2), expandHi(hg0 + 12)), _mm256_set1_epi32(vx3));
        }
        const __m256i vxsum = _mm256_set1_epi32(x_sums2[b] * 2);
        const __m256 vxs = _mm256_set1_ps(x_scales[b]);
        const __m256 vws0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws0 + b * 8)));
        af0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ai0, vxsum)), _mm256_mul_ps(vws0, vxs), af0);
      }
      store8(0, r, af0);
    }
    return;
  }

  auto runBlock8Range = [&]<std::size_t Tm, bool WriteDirect>(
      std::size_t m0, std::size_t r, std::size_t b_begin, std::size_t b_end,
      const std::uint8_t* wp_base, const std::uint16_t* ws_base,
      float acc_buf[][8], std::size_t buf_off) noexcept {
    __m256 acc_f[Tm];
    for (std::size_t k = 0; k < Tm; ++k) {
      if constexpr (WriteDirect) acc_f[k] = _mm256_setzero_ps();
      else acc_f[k] = _mm256_load_ps(acc_buf[buf_off + k]);
    }
    for (std::size_t b = b_begin; b < b_end; ++b) {
      const std::uint8_t* wp = wp_base + b * 192;
      const std::uint8_t* hi = wp + 128;
      if (b + 2 < b_end) _mm_prefetch(reinterpret_cast<const char*>(wp_base + (b + 2) * 192), _MM_HINT_T0);
      __m256i acc_i[Tm];
      for (std::size_t k = 0; k < Tm; ++k) acc_i[k] = _mm256_setzero_si256();
      for (std::size_t g = 0; g < 4; ++g) {
        const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + g * 32));
        const std::uint8_t* hg = hi + g * 16;
        auto do_lane = [&]<int Lane>() noexcept {
          const __m256i lo = (Lane == 0) ? _mm256_and_si256(q, mask2)
                                         : _mm256_and_si256(_mm256_srli_epi16(q, Lane * 2), mask2);
          const __m256i w = _mm256_or_si256(lo, expandHi(hg + Lane * 4));
          for (std::size_t k = 0; k < Tm; ++k) {
            std::int32_t vx = 0;
            std::memcpy(&vx, x_q_m4 + (m0 + k) * K + b * 64 + Lane * 16 + g * 4, 4);
            acc_i[k] = _mm256_dpbusd_avx_epi32(acc_i[k], w, _mm256_set1_epi32(vx));
          }
        };
        do_lane.template operator()<0>();
        do_lane.template operator()<1>();
        do_lane.template operator()<2>();
        do_lane.template operator()<3>();
      }
      const __m256 vws = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws_base + b * 8)));
      for (std::size_t k = 0; k < Tm; ++k) {
        const __m256i vxsum = _mm256_set1_epi32(x_sums2[(m0 + k) * nb + b] * 2);
        const __m256 vxs = _mm256_set1_ps(x_scales[(m0 + k) * nb + b]);
        const __m256 f = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc_i[k], vxsum));
        acc_f[k] = _mm256_fmadd_ps(f, _mm256_mul_ps(vws, vxs), acc_f[k]);
      }
    }
    for (std::size_t k = 0; k < Tm; ++k) {
      if constexpr (WriteDirect) store8(m0 + k, r, acc_f[k]);
      else _mm256_store_ps(acc_buf[buf_off + k], acc_f[k]);
    }
  };

  auto dispatchM6 = [&](std::size_t tm, auto&& fn) noexcept {
    switch (tm) {
      case 6: fn.template operator()<6>(); break;
      case 5: fn.template operator()<5>(); break;
      case 4: fn.template operator()<4>(); break;
      case 3: fn.template operator()<3>(); break;
      case 2: fn.template operator()<2>(); break;
      case 1: fn.template operator()<1>(); break;
      default: break;
    }
  };

  std::size_t r = row_begin;
  if (M >= 16) {
    auto unpack_q3 = [&](const std::uint8_t* wp0, const std::uint8_t* wp1,
                         const std::uint16_t* ws0, const std::uint16_t* ws1,
                         std::size_t b0, std::size_t kcnt, VnniBlisScratch& s) noexcept {
      for (std::size_t bi = 0; bi < kcnt; ++bi) {
        const std::size_t b = b0 + bi;
        const std::uint8_t* p0 = wp0 + b * 192;
        const std::uint8_t* p1 = wp1 + b * 192;
        const std::uint8_t* h0 = p0 + 128;
        const std::uint8_t* h1 = p1 + 128;
        _mm256_store_ps(s.w_sc[bi][0], _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws0 + b * 8))));
        _mm256_store_ps(s.w_sc[bi][1], _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws1 + b * 8))));
        for (std::size_t g = 0; g < 4; ++g) {
          const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + g * 32));
          const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + g * 32));
          const std::uint8_t* hg0 = h0 + g * 16;
          const std::uint8_t* hg1 = h1 + g * 16;
          auto emit = [&]<std::size_t Lane>() noexcept {
            const __m256i lo0 = (Lane == 0) ? _mm256_and_si256(q0, mask2)
                                            : _mm256_and_si256(_mm256_srli_epi16(q0, Lane * 2), mask2);
            const __m256i lo1 = (Lane == 0) ? _mm256_and_si256(q1, mask2)
                                            : _mm256_and_si256(_mm256_srli_epi16(q1, Lane * 2), mask2);
            _mm256_store_si256(
                reinterpret_cast<__m256i*>(s.w_panel[bi][Lane * 4 + g][0]),
                _mm256_or_si256(lo0, expandHi(hg0 + Lane * 4)));
            _mm256_store_si256(
                reinterpret_cast<__m256i*>(s.w_panel[bi][Lane * 4 + g][1]),
                _mm256_or_si256(lo1, expandHi(hg1 + Lane * 4)));
          };
          emit.template operator()<0>();
          emit.template operator()<1>();
          emit.template operator()<2>();
          emit.template operator()<3>();
        }
      }
    };
    for (; r + 16 <= row_end; r += 16) {
      const std::size_t rn = r / 8;
      const std::uint8_t* wp0 = w_n8k16 + rn * nb * 192;
      const std::uint8_t* wp1 = wp0 + nb * 192;
      const std::uint16_t* ws0 = w_scales_t + rn * nb * 8;
      const std::uint16_t* ws1 = ws0 + nb * 8;
      runBlisN16LoopVnni<false, 2>(
          x_q_m4, x_scales, x_sums2, M, K, nb, wp0, wp1, ws0, ws1,
          r, row_end, bias, out, out_stride, accum_weight, accum, unpack_q3);
    }
  }
  for (; r < row_end; r += 8) {
    const std::size_t rn = r / 8;
    const std::uint8_t* wp_base = w_n8k16 + rn * nb * 192;
    const std::uint16_t* ws_base = w_scales_t + rn * nb * 8;
    if (M > 6 && nb > 16) {
      constexpr std::size_t kMBlk = 32;
      constexpr std::size_t kKb = 16;
      for (std::size_t m_outer = 0; m_outer < M; m_outer += kMBlk) {
        const std::size_t m_cnt = std::min<std::size_t>(kMBlk, M - m_outer);
        alignas(32) float acc_buf[kMBlk][8] = {};
        for (std::size_t b0 = 0; b0 < nb; b0 += kKb) {
          const std::size_t b_end = std::min<std::size_t>(nb, b0 + kKb);
          for (std::size_t mk = 0; mk < m_cnt; mk += 6) {
            const std::size_t tm = std::min<std::size_t>(6, m_cnt - mk);
            dispatchM6(tm, [&]<std::size_t Tm>() {
              runBlock8Range.template operator()<Tm, false>(m_outer + mk, r, b0, b_end, wp_base, ws_base, acc_buf, mk);
            });
          }
        }
        for (std::size_t mk = 0; mk < m_cnt; ++mk) store8(m_outer + mk, r, _mm256_load_ps(acc_buf[mk]));
      }
    } else {
      for (std::size_t m0 = 0; m0 < M; m0 += 6) {
        const std::size_t tm = std::min<std::size_t>(6, M - m0);
        dispatchM6(tm, [&]<std::size_t Tm>() {
          runBlock8Range.template operator()<Tm, true>(m0, r, 0, nb, wp_base, ws_base, nullptr, 0);
        });
      }
    }
  }
}

void gqaAttentionGroupF16PrefixVnni(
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
    alignas(32) float q_buf[8][128];
    alignas(32) float o_buf[8][128];
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      std::memcpy(q_buf[g], q_token + (qh_start + g) * 128, 128 * sizeof(float));
      std::memset(o_buf[g], 0, 128 * sizeof(float));
    }
    __m256 vm = _mm256_set1_ps(-1e30f);
    __m256 vl = _mm256_setzero_ps();
    if (prefix_len > 0 && prefix_k_head && prefix_v_head) {
      gqaScanSegment128F16Vnni(q_buf, o_buf, vm, vl, prefix_k_head, prefix_v_head, 0, prefix_len, num_q_in_group, scale);
    }
    if (suffix_len > 0 && suffix_k_head && suffix_v_head) {
      gqaScanSegment128F16Vnni(q_buf, o_buf, vm, vl, suffix_k_head, suffix_v_head, 0, suffix_len, num_q_in_group, scale);
    }
    alignas(32) float l_arr[8];
    _mm256_store_ps(l_arr, vl);
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      const __m256 vinv = _mm256_set1_ps(l_arr[g] > 0.0f ? (1.0f / l_arr[g]) : 0.0f);
      float* dst = attn_token + (qh_start + g) * 128;
      for (std::size_t d = 0; d < 128; d += 8) _mm256_storeu_ps(dst + d, _mm256_mul_ps(_mm256_load_ps(o_buf[g] + d), vinv));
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
        kf[d] = _cvtsh_ss(kt[d]);
        vf[d] = _cvtsh_ss(vt[d]);
      }
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        const float score = dotF32Vnni(q_token + (qh_start + g) * head_dim, kf.data(), head_dim) * scale;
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

void gqaAttentionBatchGroupF16PrefixVnni(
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
      gqaAttentionGroupF16PrefixVnni(
          q_tokens[qt], prefix_k_head, prefix_v_head, prefix_len,
          suffix_k_head, suffix_v_head, q_valid_suffix_lens[qt],
          num_q_in_group, qh_start, head_dim, scale, attn_tokens[qt]);
    }
    return;
  }

  const __m256 vscale = _mm256_set1_ps(scale);
  for (std::size_t q0 = 0; q0 < num_q_tokens; q0 += 4) {
    const std::size_t qt_cnt = std::min<std::size_t>(4, num_q_tokens - q0);
    alignas(32) float q_buf[4][8][128];
    alignas(32) float o_buf[4][8][128];
    __m256 vm[4], vl[4];
    std::size_t tile_max_suf = 0;
    for (std::size_t q = 0; q < qt_cnt; ++q) {
      vm[q] = _mm256_set1_ps(-1e30f);
      vl[q] = _mm256_setzero_ps();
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
        __m256 kf[16], vf[16];
        for (std::size_t d = 0; d < 16; ++d) {
          kf[d] = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kt + d * 8)));
          vf[d] = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(vt + d * 8)));
        }
        for (std::size_t q = 0; q < qt_cnt; ++q) {
          if (check_causal && t >= q_valid_suffix_lens[q0 + q]) continue;
          alignas(32) float scores[8] = {};
          for (std::size_t g = 0; g < num_q_in_group; ++g) {
            __m256 s0 = _mm256_setzero_ps();
            __m256 s1 = _mm256_setzero_ps();
            for (std::size_t d = 0; d < 16; d += 2) {
              s0 = _mm256_fmadd_ps(_mm256_load_ps(q_buf[q][g] + d * 8), kf[d], s0);
              s1 = _mm256_fmadd_ps(_mm256_load_ps(q_buf[q][g] + (d + 1) * 8), kf[d + 1], s1);
            }
            scores[g] = hsum256PsVnni(_mm256_add_ps(s0, s1));
          }
          const __m256 vscore = _mm256_mul_ps(_mm256_load_ps(scores), vscale);
          const __m256 vm_new = _mm256_max_ps(vm[q], vscore);
          const __m256 valpha = fastExp256Vnni(_mm256_sub_ps(vm[q], vm_new));
          const __m256 vbeta = fastExp256Vnni(_mm256_sub_ps(vscore, vm_new));
          vl[q] = _mm256_fmadd_ps(vl[q], valpha, vbeta);
          vm[q] = vm_new;
          alignas(32) float alphas[8], betas[8];
          _mm256_store_ps(alphas, valpha);
          _mm256_store_ps(betas, vbeta);
          for (std::size_t g = 0; g < num_q_in_group; ++g) {
            const __m256 va = _mm256_set1_ps(alphas[g]);
            const __m256 vb = _mm256_set1_ps(betas[g]);
            for (std::size_t d = 0; d < 16; ++d) {
              const __m256 vo = _mm256_load_ps(o_buf[q][g] + d * 8);
              _mm256_store_ps(o_buf[q][g] + d * 8, _mm256_fmadd_ps(vb, vf[d], _mm256_mul_ps(vo, va)));
            }
          }
        }
      }
    };
    if (prefix_len > 0 && prefix_k_head && prefix_v_head) process_kv(prefix_k_head, prefix_v_head, prefix_len, false);
    const std::size_t suf_lim = std::min(max_suffix_len, tile_max_suf);
    if (suf_lim > 0 && suffix_k_head && suffix_v_head) process_kv(suffix_k_head, suffix_v_head, suf_lim, true);
    for (std::size_t q = 0; q < qt_cnt; ++q) {
      alignas(32) float l_arr[8];
      _mm256_store_ps(l_arr, vl[q]);
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        const __m256 vinv = _mm256_set1_ps(l_arr[g] > 0.0f ? (1.0f / l_arr[g]) : 0.0f);
        float* dst = attn_tokens[q0 + q] + (qh_start + g) * 128;
        for (std::size_t d = 0; d < 128; d += 8) _mm256_storeu_ps(dst + d, _mm256_mul_ps(_mm256_load_ps(o_buf[q][g] + d), vinv));
      }
    }
  }
}

void gqaAttentionSplitKF16PrefixVnni(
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
    alignas(32) float q_buf[8][128];
    alignas(32) float o_buf[8][128];
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      std::memcpy(q_buf[g], q_token + (qh_start + g) * 128, 128 * sizeof(float));
      std::memset(o_buf[g], 0, 128 * sizeof(float));
    }
    __m256 vm = _mm256_set1_ps(-1e30f);
    __m256 vl = _mm256_setzero_ps();
    if (pos_begin < prefix_len && prefix_k_head && prefix_v_head) {
      const std::size_t pe = std::min(pos_end, prefix_len);
      if (pos_begin < pe) gqaScanSegment128F16Vnni(q_buf, o_buf, vm, vl, prefix_k_head, prefix_v_head, pos_begin, pe, num_q_in_group, scale);
    }
    if (pos_end > prefix_len && suffix_k_head && suffix_v_head) {
      const std::size_t sb = pos_begin > prefix_len ? (pos_begin - prefix_len) : 0;
      const std::size_t se = std::min(suffix_len, pos_end - prefix_len);
      if (sb < se) gqaScanSegment128F16Vnni(q_buf, o_buf, vm, vl, suffix_k_head, suffix_v_head, sb, se, num_q_in_group, scale);
    }
    alignas(32) float m_arr[8], l_arr[8];
    _mm256_store_ps(m_arr, vm);
    _mm256_store_ps(l_arr, vl);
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
      kf[d] = _cvtsh_ss(kt[d]);
      vf[d] = _cvtsh_ss(vt[d]);
    }
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      const float score = dotF32Vnni(q_token + (qh_start + g) * head_dim, kf.data(), head_dim) * scale;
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

void gqaAttentionGroupI8PrefixVnni(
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
    alignas(32) float q_buf[8][128];
    alignas(32) float o_buf[8][128];
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      std::memcpy(q_buf[g], q_token + (qh_start + g) * 128, 128 * sizeof(float));
      std::memset(o_buf[g], 0, 128 * sizeof(float));
    }
    __m256 vm = _mm256_set1_ps(-1e30f);
    __m256 vl = _mm256_setzero_ps();
    if (prefix_len > 0 && prefix_k_head && prefix_v_head && prefix_k_scales && prefix_v_scales) {
      gqaScanSegment128I8Vnni(q_buf, o_buf, vm, vl, prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, 0, prefix_len, num_q_in_group, scale);
    }
    if (suffix_len > 0 && suffix_k_head && suffix_v_head && suffix_k_scales && suffix_v_scales) {
      gqaScanSegment128I8Vnni(q_buf, o_buf, vm, vl, suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, 0, suffix_len, num_q_in_group, scale);
    }
    alignas(32) float l_arr[8];
    _mm256_store_ps(l_arr, vl);
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      const __m256 vinv = _mm256_set1_ps(l_arr[g] > 0.0f ? (1.0f / l_arr[g]) : 0.0f);
      float* dst = attn_token + (qh_start + g) * 128;
      for (std::size_t d = 0; d < 128; d += 8) _mm256_storeu_ps(dst + d, _mm256_mul_ps(_mm256_load_ps(o_buf[g] + d), vinv));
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
      const float ks = readScale<true>(ks_p, t);
      const float vs = readScale<true>(vs_p, t);
      for (std::size_t d = 0; d < head_dim; ++d) {
        kf[d] = static_cast<float>(kt[d]) * ks;
        vf[d] = static_cast<float>(vt[d]) * vs;
      }
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        const float score = dotF32Vnni(q_token + (qh_start + g) * head_dim, kf.data(), head_dim) * scale;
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

void gqaAttentionBatchGroupI8PrefixVnni(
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
      gqaAttentionGroupI8PrefixVnni(
          q_tokens[qt], prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, prefix_len,
          suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, q_valid_suffix_lens[qt],
          num_q_in_group, qh_start, head_dim, scale, attn_tokens[qt]);
    }
    return;
  }

  for (std::size_t q0 = 0; q0 < num_q_tokens; q0 += 4) {
    const std::size_t qt_cnt = std::min<std::size_t>(4, num_q_tokens - q0);
    alignas(32) float q_buf[4][8][128];
    alignas(32) float o_buf[4][8][128];
    __m256 vm[4], vl[4];
    std::size_t tile_max_suf = 0;
    for (std::size_t q = 0; q < qt_cnt; ++q) {
      vm[q] = _mm256_set1_ps(-1e30f);
      vl[q] = _mm256_setzero_ps();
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
        const float ks = scale * readScale<true>(ks_p, t);
        const float vs = readScale<true>(vs_p, t);
        __m256 kf[16], vf[16];
        for (std::size_t d = 0; d < 16; ++d) {
          kf[d] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(kt + d * 8))));
          vf[d] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(vt + d * 8))));
        }
        for (std::size_t q = 0; q < qt_cnt; ++q) {
          if (check_causal && t >= q_valid_suffix_lens[q0 + q]) continue;
          alignas(32) float scores[8] = {};
          for (std::size_t g = 0; g < num_q_in_group; ++g) {
            __m256 s0 = _mm256_setzero_ps();
            __m256 s1 = _mm256_setzero_ps();
            for (std::size_t d = 0; d < 16; d += 2) {
              s0 = _mm256_fmadd_ps(_mm256_load_ps(q_buf[q][g] + d * 8), kf[d], s0);
              s1 = _mm256_fmadd_ps(_mm256_load_ps(q_buf[q][g] + (d + 1) * 8), kf[d + 1], s1);
            }
            scores[g] = hsum256PsVnni(_mm256_add_ps(s0, s1)) * ks;
          }
          const __m256 vscore = _mm256_load_ps(scores);
          const __m256 vm_new = _mm256_max_ps(vm[q], vscore);
          const __m256 valpha = fastExp256Vnni(_mm256_sub_ps(vm[q], vm_new));
          const __m256 vbeta = fastExp256Vnni(_mm256_sub_ps(vscore, vm_new));
          vl[q] = _mm256_fmadd_ps(vl[q], valpha, vbeta);
          vm[q] = vm_new;
          alignas(32) float alphas[8], betas[8];
          _mm256_store_ps(alphas, valpha);
          _mm256_store_ps(betas, _mm256_mul_ps(vbeta, _mm256_set1_ps(vs)));
          for (std::size_t g = 0; g < num_q_in_group; ++g) {
            const __m256 va = _mm256_set1_ps(alphas[g]);
            const __m256 vb = _mm256_set1_ps(betas[g]);
            for (std::size_t d = 0; d < 16; ++d) {
              const __m256 vo = _mm256_load_ps(o_buf[q][g] + d * 8);
              _mm256_store_ps(o_buf[q][g] + d * 8, _mm256_fmadd_ps(vb, vf[d], _mm256_mul_ps(vo, va)));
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
      alignas(32) float l_arr[8];
      _mm256_store_ps(l_arr, vl[q]);
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        const __m256 vinv = _mm256_set1_ps(l_arr[g] > 0.0f ? (1.0f / l_arr[g]) : 0.0f);
        float* dst = attn_tokens[q0 + q] + (qh_start + g) * 128;
        for (std::size_t d = 0; d < 128; d += 8) _mm256_storeu_ps(dst + d, _mm256_mul_ps(_mm256_load_ps(o_buf[q][g] + d), vinv));
      }
    }
  }
}

void gqaAttentionSplitKI8PrefixVnni(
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
    alignas(32) float q_buf[8][128];
    alignas(32) float o_buf[8][128];
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      std::memcpy(q_buf[g], q_token + (qh_start + g) * 128, 128 * sizeof(float));
      std::memset(o_buf[g], 0, 128 * sizeof(float));
    }
    __m256 vm = _mm256_set1_ps(-1e30f);
    __m256 vl = _mm256_setzero_ps();
    if (pos_begin < prefix_len && prefix_k_head && prefix_v_head && prefix_k_scales && prefix_v_scales) {
      const std::size_t pe = std::min(pos_end, prefix_len);
      if (pos_begin < pe) gqaScanSegment128I8Vnni(q_buf, o_buf, vm, vl, prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, pos_begin, pe, num_q_in_group, scale);
    }
    if (pos_end > prefix_len && suffix_k_head && suffix_v_head && suffix_k_scales && suffix_v_scales) {
      const std::size_t sb = pos_begin > prefix_len ? (pos_begin - prefix_len) : 0;
      const std::size_t se = std::min(suffix_len, pos_end - prefix_len);
      if (sb < se) gqaScanSegment128I8Vnni(q_buf, o_buf, vm, vl, suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, sb, se, num_q_in_group, scale);
    }
    alignas(32) float m_arr[8], l_arr[8];
    _mm256_store_ps(m_arr, vm);
    _mm256_store_ps(l_arr, vl);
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
    const float ks = readScale<true>((is_pre ? prefix_k_scales : suffix_k_scales), t);
    const float vs = readScale<true>((is_pre ? prefix_v_scales : suffix_v_scales), t);
    for (std::size_t d = 0; d < head_dim; ++d) {
      kf[d] = static_cast<float>(kt[d]) * ks;
      vf[d] = static_cast<float>(vt[d]) * vs;
    }
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      const float score = dotF32Vnni(q_token + (qh_start + g) * head_dim, kf.data(), head_dim) * scale;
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

namespace {

template <bool Fp16Scales>
void matmulQ2G16RangeVnniImpl(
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
  if (row_begin >= row_end || M == 0 || K == 0) return;
  const std::size_t nb = K / 64;
  const std::size_t row_bytes = nb * 20;
  const __m256i mask2 = _mm256_set1_epi8(0x03);
  thread_local std::vector<std::int32_t> xsum_scratch;
  const std::int32_t* xsum16 = resolveXSums16Vnni(x_q_m4, x_sums16, M, K, xsum_scratch);

  auto loadWs8 = [&](const std::size_t sb[8], std::size_t b) noexcept -> __m256 {
    if constexpr (Fp16Scales) {
      const auto* ws16 = static_cast<const std::uint16_t*>(w_scales);
      const __m128i h = _mm_setr_epi16(
          static_cast<short>(ws16[sb[0] + b]), static_cast<short>(ws16[sb[1] + b]),
          static_cast<short>(ws16[sb[2] + b]), static_cast<short>(ws16[sb[3] + b]),
          static_cast<short>(ws16[sb[4] + b]), static_cast<short>(ws16[sb[5] + b]),
          static_cast<short>(ws16[sb[6] + b]), static_cast<short>(ws16[sb[7] + b]));
      return _mm256_cvtph_ps(h);
    } else {
      const auto* ws32 = static_cast<const float*>(w_scales);
      return _mm256_setr_ps(
          ws32[sb[0] + b], ws32[sb[1] + b], ws32[sb[2] + b], ws32[sb[3] + b],
          ws32[sb[4] + b], ws32[sb[5] + b], ws32[sb[6] + b], ws32[sb[7] + b]);
    }
  };

  auto runBlock8 = [&]<std::size_t Tm>(
      std::size_t m0, std::size_t r, const std::uint8_t* const wq[8], const std::size_t sb[8]) noexcept {
    __m256 acc_f[Tm];
    for (std::size_t k = 0; k < Tm; ++k) acc_f[k] = _mm256_setzero_ps();
    for (std::size_t b = 0; b < nb; ++b) {
      const std::size_t bo = b * 20;
      const __m256i y0 = _mm256_set_m128i(
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq[4] + bo)),
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq[0] + bo)));
      const __m256i y1 = _mm256_set_m128i(
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq[5] + bo)),
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq[1] + bo)));
      const __m256i y2 = _mm256_set_m128i(
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq[6] + bo)),
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq[2] + bo)));
      const __m256i y3 = _mm256_set_m128i(
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq[7] + bo)),
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(wq[3] + bo)));
      const __m256i t0 = _mm256_unpacklo_epi32(y0, y1);
      const __m256i t1 = _mm256_unpackhi_epi32(y0, y1);
      const __m256i t2 = _mm256_unpacklo_epi32(y2, y3);
      const __m256i t3 = _mm256_unpackhi_epi32(y2, y3);
      const __m256i c[4] = {
          _mm256_unpacklo_epi64(t0, t2),
          _mm256_unpackhi_epi64(t0, t2),
          _mm256_unpacklo_epi64(t1, t3),
          _mm256_unpackhi_epi64(t1, t3),
      };
      __m256i ai[Tm];
      for (std::size_t k = 0; k < Tm; ++k) ai[k] = _mm256_setzero_si256();
      std::int32_t sub32[8];
      for (std::size_t i = 0; i < 8; ++i) std::memcpy(&sub32[i], wq[i] + bo + 16, 4);
      const __m256i subp = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sub32));
      const __m256i sub_g[4] = {
          _mm256_srai_epi32(_mm256_slli_epi32(subp, 24), 24),
          _mm256_srai_epi32(_mm256_slli_epi32(subp, 16), 24),
          _mm256_srai_epi32(_mm256_slli_epi32(subp, 8), 24),
          _mm256_srai_epi32(subp, 24),
      };
      for (std::size_t g = 0; g < 4; ++g) {
        const __m256i cg = c[g];
        const __m256i w0 = _mm256_and_si256(cg, mask2);
        const __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(cg, 2), mask2);
        const __m256i w2 = _mm256_and_si256(_mm256_srli_epi16(cg, 4), mask2);
        const __m256i w3 = _mm256_and_si256(_mm256_srli_epi16(cg, 6), mask2);
        __m256i ag[Tm];
        for (std::size_t k = 0; k < Tm; ++k) {
          const std::int8_t* xbg = x_q_m4 + (m0 + k) * K + b * 64 + g * 4;
          std::int32_t v0 = 0, v1 = 0, v2 = 0, v3 = 0;
          std::memcpy(&v0, xbg + 0, 4);
          std::memcpy(&v1, xbg + 16, 4);
          std::memcpy(&v2, xbg + 32, 4);
          std::memcpy(&v3, xbg + 48, 4);
          __m256i dg = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w0, _mm256_set1_epi32(v0));
          dg = _mm256_dpbusd_avx_epi32(dg, w1, _mm256_set1_epi32(v1));
          dg = _mm256_dpbusd_avx_epi32(dg, w2, _mm256_set1_epi32(v2));
          ag[k] = _mm256_dpbusd_avx_epi32(dg, w3, _mm256_set1_epi32(v3));
        }
        for (std::size_t k = 0; k < Tm; ++k) {
          const __m256i xs = _mm256_set1_epi32(xsum16[((m0 + k) * nb + b) * 4 + g]);
          ai[k] = _mm256_add_epi32(ai[k], _mm256_mullo_epi32(_mm256_sub_epi32(ag[k], xs), sub_g[g]));
        }
      }
      const __m256 vws = loadWs8(sb, b);
      for (std::size_t k = 0; k < Tm; ++k) {
        const __m256 vxs = _mm256_set1_ps(x_scales[(m0 + k) * nb + b]);
        acc_f[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ai[k]), _mm256_mul_ps(vws, vxs), acc_f[k]);
      }
    }
    for (std::size_t k = 0; k < Tm; ++k) {
      store8Vnni(m0 + k, r, row_end, bias, out, out_stride, accum_weight, accum, acc_f[k]);
    }
  };

  for (std::size_t r = row_begin; r < row_end; r += 8) {
    const std::size_t cnt = std::min<std::size_t>(8, row_end - r);
    const std::uint8_t* wq[8];
    std::size_t sb[8];
    for (std::size_t i = 0; i < cnt; ++i) {
      wq[i] = w_q2_g16 + (r + i) * row_bytes;
      sb[i] = (r + i) * nb;
    }
    for (std::size_t i = cnt; i < 8; ++i) {
      wq[i] = wq[0];
      sb[i] = sb[0];
    }
    if (M == 1) {
      runBlock8.template operator()<1>(0, r, wq, sb);
    } else {
      for (std::size_t m0 = 0; m0 < M; m0 += 4) {
        const std::size_t tm = std::min<std::size_t>(4, M - m0);
        dispatchM6Vnni(tm, [&]<std::size_t Tm>() {
          runBlock8.template operator()<Tm>(m0, r, wq, sb);
        });
      }
    }
  }
}

}  // namespace

void matmulQ2G16RangeVnni(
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
  if (fp16_scales) {
    matmulQ2G16RangeVnniImpl<true>(
        x_q_m4, x_scales, x_sums16, M, K, w_q2_g16, w_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
  } else {
    matmulQ2G16RangeVnniImpl<false>(
        x_q_m4, x_scales, x_sums16, M, K, w_q2_g16, w_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
  }
}

void matmulQ2G16N8K16RangeVnni(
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
  if (row_begin >= row_end || M == 0 || K == 0) return;
  const std::size_t nb = K / 64;
  const __m256i mask2 = _mm256_set1_epi8(0x03);
  std::size_t r = row_begin;

  if (M >= 16) {
    for (; r + 16 <= row_end; r += 16) {
      const std::size_t rn = r / 8;
      const std::uint8_t* wp0 = w_n8k16 + rn * nb * 160;
      const std::uint8_t* wp1 = wp0 + nb * 160;
      const std::uint16_t* ws0 = w_scales_t + rn * nb * 8;
      const std::uint16_t* ws1 = ws0 + nb * 8;
      runBlisN16LoopVnni<true, 1>(
          x_q_m4, x_scales, nullptr, M, K, nb, wp0, wp1, ws0, ws1,
          r, row_end, bias, out, out_stride, accum_weight, accum, unpackQ2G16N8K16BlisVnni);
    }
    if (r >= row_end) return;
  }

  thread_local std::vector<std::int32_t> xsum_scratch;
  const std::int32_t* xsum16 = resolveXSums16Vnni(x_q_m4, x_sums16, M, K, xsum_scratch);

  if (M == 1) {
    for (; r + 16 <= row_end; r += 16) {
      const std::size_t rn = r / 8;
      const std::uint8_t* wp0 = w_n8k16 + rn * nb * 160;
      const std::uint8_t* wp1 = wp0 + nb * 160;
      const std::uint16_t* ws0 = w_scales_t + rn * nb * 8;
      const std::uint16_t* ws1 = ws0 + nb * 8;
      __m256 af0 = _mm256_setzero_ps();
      __m256 af1 = _mm256_setzero_ps();
      for (std::size_t b = 0; b < nb; ++b) {
        if (b + 2 < nb) {
          _mm_prefetch(reinterpret_cast<const char*>(wp0 + (b + 2) * 160), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(wp1 + (b + 2) * 160), _MM_HINT_T0);
        }
        const std::uint8_t* p0 = wp0 + b * 160;
        const std::uint8_t* p1 = wp1 + b * 160;
        const std::int8_t* xq = x_q_m4 + b * 64;
        __m256i ai0 = _mm256_setzero_si256(), ai1 = _mm256_setzero_si256();
        for (std::size_t g = 0; g < 4; ++g) {
          std::int32_t vx0 = 0, vx1 = 0, vx2 = 0, vx3 = 0;
          std::memcpy(&vx0, xq + 0 + g * 4, 4);
          std::memcpy(&vx1, xq + 16 + g * 4, 4);
          std::memcpy(&vx2, xq + 32 + g * 4, 4);
          std::memcpy(&vx3, xq + 48 + g * 4, 4);
          const __m256i xv0 = _mm256_set1_epi32(vx0), xv1 = _mm256_set1_epi32(vx1);
          const __m256i xv2 = _mm256_set1_epi32(vx2), xv3 = _mm256_set1_epi32(vx3);
          const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + g * 32));
          const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + g * 32));
          __m256i ag0 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_and_si256(q0, mask2), xv0);
          ag0 = _mm256_dpbusd_avx_epi32(ag0, _mm256_and_si256(_mm256_srli_epi16(q0, 2), mask2), xv1);
          ag0 = _mm256_dpbusd_avx_epi32(ag0, _mm256_and_si256(_mm256_srli_epi16(q0, 4), mask2), xv2);
          ag0 = _mm256_dpbusd_avx_epi32(ag0, _mm256_and_si256(_mm256_srli_epi16(q0, 6), mask2), xv3);
          __m256i ag1 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_and_si256(q1, mask2), xv0);
          ag1 = _mm256_dpbusd_avx_epi32(ag1, _mm256_and_si256(_mm256_srli_epi16(q1, 2), mask2), xv1);
          ag1 = _mm256_dpbusd_avx_epi32(ag1, _mm256_and_si256(_mm256_srli_epi16(q1, 4), mask2), xv2);
          ag1 = _mm256_dpbusd_avx_epi32(ag1, _mm256_and_si256(_mm256_srli_epi16(q1, 6), mask2), xv3);
          const __m256i xs = _mm256_set1_epi32(xsum16[b * 4 + g]);
          const __m256i s0 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p0 + 128 + g * 8)));
          const __m256i s1 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p1 + 128 + g * 8)));
          ai0 = _mm256_add_epi32(ai0, _mm256_mullo_epi32(_mm256_sub_epi32(ag0, xs), s0));
          ai1 = _mm256_add_epi32(ai1, _mm256_mullo_epi32(_mm256_sub_epi32(ag1, xs), s1));
        }
        const __m256 vxs = _mm256_set1_ps(x_scales[b]);
        const __m256 vws0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws0 + b * 8)));
        const __m256 vws1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws1 + b * 8)));
        af0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ai0), _mm256_mul_ps(vws0, vxs), af0);
        af1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ai1), _mm256_mul_ps(vws1, vxs), af1);
      }
      store8Vnni(0, r + 0, row_end, bias, out, out_stride, accum_weight, accum, af0);
      store8Vnni(0, r + 8, row_end, bias, out, out_stride, accum_weight, accum, af1);
    }
  }

  auto runN8 = [&]<std::size_t Tm>(
      std::size_t m0, std::size_t rn_r, const std::uint8_t* wp_base, const std::uint16_t* ws_base) noexcept {
    __m256 acc_f[Tm];
    for (std::size_t k = 0; k < Tm; ++k) acc_f[k] = _mm256_setzero_ps();
    for (std::size_t b = 0; b < nb; ++b) {
      if (b + 2 < nb) _mm_prefetch(reinterpret_cast<const char*>(wp_base + (b + 2) * 160), _MM_HINT_T0);
      const std::uint8_t* p = wp_base + b * 160;
      __m256i ai[Tm];
      for (std::size_t k = 0; k < Tm; ++k) ai[k] = _mm256_setzero_si256();
      for (std::size_t g = 0; g < 4; ++g) {
        const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + g * 32));
        const __m256i w0 = _mm256_and_si256(q, mask2);
        const __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(q, 2), mask2);
        const __m256i w2 = _mm256_and_si256(_mm256_srli_epi16(q, 4), mask2);
        const __m256i w3 = _mm256_and_si256(_mm256_srli_epi16(q, 6), mask2);
        __m256i ag[Tm];
        for (std::size_t k = 0; k < Tm; ++k) {
          const std::int8_t* xbg = x_q_m4 + (m0 + k) * K + b * 64 + g * 4;
          std::int32_t v0 = 0, v1 = 0, v2 = 0, v3 = 0;
          std::memcpy(&v0, xbg + 0, 4);
          std::memcpy(&v1, xbg + 16, 4);
          std::memcpy(&v2, xbg + 32, 4);
          std::memcpy(&v3, xbg + 48, 4);
          __m256i dg = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w0, _mm256_set1_epi32(v0));
          dg = _mm256_dpbusd_avx_epi32(dg, w1, _mm256_set1_epi32(v1));
          dg = _mm256_dpbusd_avx_epi32(dg, w2, _mm256_set1_epi32(v2));
          ag[k] = _mm256_dpbusd_avx_epi32(dg, w3, _mm256_set1_epi32(v3));
        }
        const __m256i sg = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 128 + g * 8)));
        for (std::size_t k = 0; k < Tm; ++k) {
          const __m256i xs = _mm256_set1_epi32(xsum16[((m0 + k) * nb + b) * 4 + g]);
          ai[k] = _mm256_add_epi32(ai[k], _mm256_mullo_epi32(_mm256_sub_epi32(ag[k], xs), sg));
        }
      }
      const __m256 vws = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws_base + b * 8)));
      for (std::size_t k = 0; k < Tm; ++k) {
        const __m256 vxs = _mm256_set1_ps(x_scales[(m0 + k) * nb + b]);
        acc_f[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ai[k]), _mm256_mul_ps(vws, vxs), acc_f[k]);
      }
    }
    for (std::size_t k = 0; k < Tm; ++k) {
      store8Vnni(m0 + k, rn_r, row_end, bias, out, out_stride, accum_weight, accum, acc_f[k]);
    }
  };

  for (; r < row_end; r += 8) {
    const std::size_t rn = r / 8;
    const std::uint8_t* wp_base = w_n8k16 + rn * nb * 160;
    const std::uint16_t* ws_base = w_scales_t + rn * nb * 8;
    for (std::size_t m0 = 0; m0 < M; m0 += 4) {
      const std::size_t tm = std::min<std::size_t>(4, M - m0);
      dispatchM6Vnni(tm, [&]<std::size_t Tm>() {
        runN8.template operator()<Tm>(m0, r, wp_base, ws_base);
      });
    }
  }
}

}  // namespace mtran::hy_mt3::ops::detail
