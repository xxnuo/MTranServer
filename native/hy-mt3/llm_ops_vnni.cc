// Compile this TU with -mavx2 -mavxvnni -mfma -mf16c (or /arch:AVX2 + clang flags).
// Callers in baseline TUs must gate every call via runtime CPUID detection.
#include "llm_ops_internal.h"

#include <immintrin.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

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
void matmulQ4Block64RangeVnniImpl(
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
      writeOut(0, r + 0, res[0]);
      writeOut(0, r + 1, res[1]);
      writeOut(0, r + 2, res[2]);
      writeOut(0, r + 3, res[3]);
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
      writeOut(0, r, acc);
    }
    return;
  }

  // M > 1: r += 4, chunk m0 += 32, b-outer so weights are unpacked ONCE per 32 tokens.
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

    for (std::size_t m0 = 0; m0 < M; m0 += 32) {
      const std::size_t tile_m = std::min<std::size_t>(32, M - m0);
      alignas(16) float acc_t[4][32] = {};

      for (std::size_t b = 0; b < nb; ++b) {
        alignas(16) float ws_arr[4];
        _mm_store_ps(ws_arr, loadScales4<Fp16Scales>(w_scales, sb0, sb1, sb2, sb3, b));

        // Process rows (0, 1) keeping 4 unpacked YMM weight regs live across tile_m (zero spills).
        {
          const __m256i p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq0 + b * 32));
          const __m256i p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq1 + b * 32));
          const __m256i we0 = _mm256_and_si256(p0, mask_lo);
          const __m256i wo0 = _mm256_and_si256(_mm256_srli_epi16(p0, 4), mask_lo);
          const __m256i we1 = _mm256_and_si256(p1, mask_lo);
          const __m256i wo1 = _mm256_and_si256(_mm256_srli_epi16(p1, 4), mask_lo);
          const __m128 vws0 = _mm_set1_ps(ws_arr[0]);
          const __m128 vws1 = _mm_set1_ps(ws_arr[1]);

          std::size_t k = 0;
          for (; k + 4 <= tile_m; k += 4) {
            __m256i d0[4], d1[4];
            for (std::size_t j = 0; j < 4; ++j) {
              const std::int8_t* xq = x_q_eo + (m0 + k + j) * K + b * 64;
              const __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq));
              const __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32));
              d0[j] = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we0, xe), wo0, xo);
              d1[j] = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we1, xe), wo1, xo);
            }
            const __m128i xsum4 = _mm_setr_epi32(
                x_sums8[(m0 + k + 0) * nb + b], x_sums8[(m0 + k + 1) * nb + b],
                x_sums8[(m0 + k + 2) * nb + b], x_sums8[(m0 + k + 3) * nb + b]);
            const __m128 xs4 = _mm_setr_ps(
                x_scales[(m0 + k + 0) * nb + b], x_scales[(m0 + k + 1) * nb + b],
                x_scales[(m0 + k + 2) * nb + b], x_scales[(m0 + k + 3) * nb + b]);
            const __m128 s0 = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4x256Epi32Vnni(d0[0], d0[1], d0[2], d0[3]), xsum4));
            const __m128 s1 = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4x256Epi32Vnni(d1[0], d1[1], d1[2], d1[3]), xsum4));
            _mm_store_ps(&acc_t[0][k], _mm_fmadd_ps(s0, _mm_mul_ps(xs4, vws0), _mm_load_ps(&acc_t[0][k])));
            _mm_store_ps(&acc_t[1][k], _mm_fmadd_ps(s1, _mm_mul_ps(xs4, vws1), _mm_load_ps(&acc_t[1][k])));
          }
          for (; k + 2 <= tile_m; k += 2) {
            __m256i d0[2], d1[2];
            for (std::size_t j = 0; j < 2; ++j) {
              const std::int8_t* xq = x_q_eo + (m0 + k + j) * K + b * 64;
              const __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq));
              const __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32));
              d0[j] = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we0, xe), wo0, xo);
              d1[j] = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we1, xe), wo1, xo);
            }
            const __m128i xsum4 = _mm_setr_epi32(
                x_sums8[(m0 + k + 0) * nb + b], x_sums8[(m0 + k + 1) * nb + b],
                x_sums8[(m0 + k + 0) * nb + b], x_sums8[(m0 + k + 1) * nb + b]);
            const __m128 xs4 = _mm_setr_ps(
                x_scales[(m0 + k + 0) * nb + b], x_scales[(m0 + k + 1) * nb + b],
                x_scales[(m0 + k + 0) * nb + b], x_scales[(m0 + k + 1) * nb + b]);
            const __m128 ws4 = _mm_setr_ps(ws_arr[0], ws_arr[0], ws_arr[1], ws_arr[1]);
            const __m128 s01 = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4x256Epi32Vnni(d0[0], d0[1], d1[0], d1[1]), xsum4));
            alignas(16) float delta[4];
            _mm_store_ps(delta, _mm_mul_ps(s01, _mm_mul_ps(xs4, ws4)));
            acc_t[0][k + 0] += delta[0];
            acc_t[0][k + 1] += delta[1];
            acc_t[1][k + 0] += delta[2];
            acc_t[1][k + 1] += delta[3];
          }
          for (; k < tile_m; ++k) {
            const std::int8_t* xq = x_q_eo + (m0 + k) * K + b * 64;
            const __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq));
            const __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32));
            const __m256i d0 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we0, xe), wo0, xo);
            const __m256i d1 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we1, xe), wo1, xo);
            const std::int32_t xsum = x_sums8[(m0 + k) * nb + b];
            const float xs = x_scales[(m0 + k) * nb + b];
            acc_t[0][k] += static_cast<float>(hsum256Epi32Vnni(d0) - xsum) * (xs * ws_arr[0]);
            acc_t[1][k] += static_cast<float>(hsum256Epi32Vnni(d1) - xsum) * (xs * ws_arr[1]);
          }
        }

        // Process rows (2, 3) with x_q_eo hot in L1D.
        {
          const __m256i p2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq2 + b * 32));
          const __m256i p3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq3 + b * 32));
          const __m256i we2 = _mm256_and_si256(p2, mask_lo);
          const __m256i wo2 = _mm256_and_si256(_mm256_srli_epi16(p2, 4), mask_lo);
          const __m256i we3 = _mm256_and_si256(p3, mask_lo);
          const __m256i wo3 = _mm256_and_si256(_mm256_srli_epi16(p3, 4), mask_lo);
          const __m128 vws2 = _mm_set1_ps(ws_arr[2]);
          const __m128 vws3 = _mm_set1_ps(ws_arr[3]);

          std::size_t k = 0;
          for (; k + 4 <= tile_m; k += 4) {
            __m256i d2[4], d3[4];
            for (std::size_t j = 0; j < 4; ++j) {
              const std::int8_t* xq = x_q_eo + (m0 + k + j) * K + b * 64;
              const __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq));
              const __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32));
              d2[j] = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we2, xe), wo2, xo);
              d3[j] = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we3, xe), wo3, xo);
            }
            const __m128i xsum4 = _mm_setr_epi32(
                x_sums8[(m0 + k + 0) * nb + b], x_sums8[(m0 + k + 1) * nb + b],
                x_sums8[(m0 + k + 2) * nb + b], x_sums8[(m0 + k + 3) * nb + b]);
            const __m128 xs4 = _mm_setr_ps(
                x_scales[(m0 + k + 0) * nb + b], x_scales[(m0 + k + 1) * nb + b],
                x_scales[(m0 + k + 2) * nb + b], x_scales[(m0 + k + 3) * nb + b]);
            const __m128 s2 = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4x256Epi32Vnni(d2[0], d2[1], d2[2], d2[3]), xsum4));
            const __m128 s3 = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4x256Epi32Vnni(d3[0], d3[1], d3[2], d3[3]), xsum4));
            _mm_store_ps(&acc_t[2][k], _mm_fmadd_ps(s2, _mm_mul_ps(xs4, vws2), _mm_load_ps(&acc_t[2][k])));
            _mm_store_ps(&acc_t[3][k], _mm_fmadd_ps(s3, _mm_mul_ps(xs4, vws3), _mm_load_ps(&acc_t[3][k])));
          }
          for (; k + 2 <= tile_m; k += 2) {
            __m256i d2[2], d3[2];
            for (std::size_t j = 0; j < 2; ++j) {
              const std::int8_t* xq = x_q_eo + (m0 + k + j) * K + b * 64;
              const __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq));
              const __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32));
              d2[j] = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we2, xe), wo2, xo);
              d3[j] = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we3, xe), wo3, xo);
            }
            const __m128i xsum4 = _mm_setr_epi32(
                x_sums8[(m0 + k + 0) * nb + b], x_sums8[(m0 + k + 1) * nb + b],
                x_sums8[(m0 + k + 0) * nb + b], x_sums8[(m0 + k + 1) * nb + b]);
            const __m128 xs4 = _mm_setr_ps(
                x_scales[(m0 + k + 0) * nb + b], x_scales[(m0 + k + 1) * nb + b],
                x_scales[(m0 + k + 0) * nb + b], x_scales[(m0 + k + 1) * nb + b]);
            const __m128 ws4 = _mm_setr_ps(ws_arr[2], ws_arr[2], ws_arr[3], ws_arr[3]);
            const __m128 s23 = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4x256Epi32Vnni(d2[0], d2[1], d3[0], d3[1]), xsum4));
            alignas(16) float delta[4];
            _mm_store_ps(delta, _mm_mul_ps(s23, _mm_mul_ps(xs4, ws4)));
            acc_t[2][k + 0] += delta[0];
            acc_t[2][k + 1] += delta[1];
            acc_t[3][k + 0] += delta[2];
            acc_t[3][k + 1] += delta[3];
          }
          for (; k < tile_m; ++k) {
            const std::int8_t* xq = x_q_eo + (m0 + k) * K + b * 64;
            const __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq));
            const __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32));
            const __m256i d2 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we2, xe), wo2, xo);
            const __m256i d3 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we3, xe), wo3, xo);
            const std::int32_t xsum = x_sums8[(m0 + k) * nb + b];
            const float xs = x_scales[(m0 + k) * nb + b];
            acc_t[2][k] += static_cast<float>(hsum256Epi32Vnni(d2) - xsum) * (xs * ws_arr[2]);
            acc_t[3][k] += static_cast<float>(hsum256Epi32Vnni(d3) - xsum) * (xs * ws_arr[3]);
          }
        }
      }

      for (std::size_t k = 0; k < tile_m; ++k) {
        writeOut(m0 + k, r + 0, acc_t[0][k]);
        writeOut(m0 + k, r + 1, acc_t[1][k]);
        writeOut(m0 + k, r + 2, acc_t[2][k]);
        writeOut(m0 + k, r + 3, acc_t[3][k]);
      }
    }
  }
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
void matmulQ2Block64RangeVnniImpl(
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
  const __m128i mask2 = _mm_set1_epi8(0x03);

  auto unpackQ2 = [&](const std::uint8_t* ptr, __m256i& w01, __m256i& w23) noexcept {
    const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr));
    const __m128i b0 = _mm_and_si128(p, mask2);
    const __m128i b1 = _mm_and_si128(_mm_srli_epi16(p, 2), mask2);
    const __m128i b2 = _mm_and_si128(_mm_srli_epi16(p, 4), mask2);
    const __m128i b3 = _mm_and_si128(_mm_srli_epi16(p, 6), mask2);
    w01 = _mm256_inserti128_si256(_mm256_castsi128_si256(b0), b1, 1);
    w23 = _mm256_inserti128_si256(_mm256_castsi128_si256(b2), b3, 1);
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
        unpackQ2(wq0 + b * 16, w01, w23);
        __m256i d0 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w01, x01), w23, x23);
        unpackQ2(wq1 + b * 16, w01, w23);
        __m256i d1 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w01, x01), w23, x23);
        unpackQ2(wq2 + b * 16, w01, w23);
        __m256i d2 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w01, x01), w23, x23);
        unpackQ2(wq3 + b * 16, w01, w23);
        __m256i d3 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w01, x01), w23, x23);

        const __m128i sum4 = _mm_sub_epi32(hsum4x256Epi32Vnni(d0, d1, d2, d3), _mm_set1_epi32(x_sums2[b]));
        const __m128 ws4 = loadScales4<Fp16Scales>(w_scales, sb0, sb1, sb2, sb3, b);
        acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4), _mm_mul_ps(ws4, _mm_set1_ps(x_scales[b])), acc4);
      }
      alignas(16) float res[4];
      _mm_store_ps(res, acc4);
      writeOut(0, r + 0, res[0]);
      writeOut(0, r + 1, res[1]);
      writeOut(0, r + 2, res[2]);
      writeOut(0, r + 3, res[3]);
    }
    for (; r < row_end; ++r) {
      const std::uint8_t* wq = w_q2 + r * row_qbytes;
      const std::size_t sb = r * nb;
      float acc = 0.0f;
      for (std::size_t b = 0; b < nb; ++b) {
        __m256i w01, w23;
        unpackQ2(wq + b * 16, w01, w23);
        const __m256i x01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q_m4 + b * 64));
        const __m256i x23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q_m4 + b * 64 + 32));
        __m256i d = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w01, x01), w23, x23);
        const std::int32_t dot = hsum256Epi32Vnni(d) - x_sums2[b];
        acc += static_cast<float>(dot) * (x_scales[b] * readScale<Fp16Scales>(w_scales, sb + b));
      }
      writeOut(0, r, acc);
    }
    return;
  }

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

    for (std::size_t m0 = 0; m0 < M; m0 += 32) {
      const std::size_t tile_m = std::min<std::size_t>(32, M - m0);
      alignas(16) float acc_t[4][32] = {};
      for (std::size_t b = 0; b < nb; ++b) {
        alignas(16) float ws_arr[4];
        _mm_store_ps(ws_arr, loadScales4<Fp16Scales>(w_scales, sb0, sb1, sb2, sb3, b));
        {
          __m256i w0_01, w0_23, w1_01, w1_23;
          unpackQ2(wq0 + b * 16, w0_01, w0_23);
          unpackQ2(wq1 + b * 16, w1_01, w1_23);
          const __m128 vws0 = _mm_set1_ps(ws_arr[0]);
          const __m128 vws1 = _mm_set1_ps(ws_arr[1]);
          std::size_t k = 0;
          for (; k + 4 <= tile_m; k += 4) {
            __m256i d0[4], d1[4];
            for (std::size_t j = 0; j < 4; ++j) {
              const std::int8_t* xq = x_q_m4 + (m0 + k + j) * K + b * 64;
              const __m256i x01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq));
              const __m256i x23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32));
              d0[j] = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w0_01, x01), w0_23, x23);
              d1[j] = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w1_01, x01), w1_23, x23);
            }
            const __m128i xsum4 = _mm_setr_epi32(
                x_sums2[(m0 + k + 0) * nb + b], x_sums2[(m0 + k + 1) * nb + b],
                x_sums2[(m0 + k + 2) * nb + b], x_sums2[(m0 + k + 3) * nb + b]);
            const __m128 xs4 = _mm_setr_ps(
                x_scales[(m0 + k + 0) * nb + b], x_scales[(m0 + k + 1) * nb + b],
                x_scales[(m0 + k + 2) * nb + b], x_scales[(m0 + k + 3) * nb + b]);
            const __m128 s0 = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4x256Epi32Vnni(d0[0], d0[1], d0[2], d0[3]), xsum4));
            const __m128 s1 = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4x256Epi32Vnni(d1[0], d1[1], d1[2], d1[3]), xsum4));
            _mm_store_ps(&acc_t[0][k], _mm_fmadd_ps(s0, _mm_mul_ps(xs4, vws0), _mm_load_ps(&acc_t[0][k])));
            _mm_store_ps(&acc_t[1][k], _mm_fmadd_ps(s1, _mm_mul_ps(xs4, vws1), _mm_load_ps(&acc_t[1][k])));
          }
          for (; k + 2 <= tile_m; k += 2) {
            __m256i d0[2], d1[2];
            for (std::size_t j = 0; j < 2; ++j) {
              const std::int8_t* xq = x_q_m4 + (m0 + k + j) * K + b * 64;
              const __m256i x01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq));
              const __m256i x23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32));
              d0[j] = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w0_01, x01), w0_23, x23);
              d1[j] = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w1_01, x01), w1_23, x23);
            }
            const __m128i xsum4 = _mm_setr_epi32(
                x_sums2[(m0 + k + 0) * nb + b], x_sums2[(m0 + k + 1) * nb + b],
                x_sums2[(m0 + k + 0) * nb + b], x_sums2[(m0 + k + 1) * nb + b]);
            const __m128 xs4 = _mm_setr_ps(
                x_scales[(m0 + k + 0) * nb + b], x_scales[(m0 + k + 1) * nb + b],
                x_scales[(m0 + k + 0) * nb + b], x_scales[(m0 + k + 1) * nb + b]);
            const __m128 ws4 = _mm_setr_ps(ws_arr[0], ws_arr[0], ws_arr[1], ws_arr[1]);
            const __m128 s01 = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4x256Epi32Vnni(d0[0], d0[1], d1[0], d1[1]), xsum4));
            alignas(16) float delta[4];
            _mm_store_ps(delta, _mm_mul_ps(s01, _mm_mul_ps(xs4, ws4)));
            acc_t[0][k + 0] += delta[0];
            acc_t[0][k + 1] += delta[1];
            acc_t[1][k + 0] += delta[2];
            acc_t[1][k + 1] += delta[3];
          }
          for (; k < tile_m; ++k) {
            const std::int8_t* xq = x_q_m4 + (m0 + k) * K + b * 64;
            const __m256i x01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq));
            const __m256i x23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32));
            const __m256i d0 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w0_01, x01), w0_23, x23);
            const __m256i d1 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w1_01, x01), w1_23, x23);
            const std::int32_t xsum = x_sums2[(m0 + k) * nb + b];
            const float xs = x_scales[(m0 + k) * nb + b];
            acc_t[0][k] += static_cast<float>(hsum256Epi32Vnni(d0) - xsum) * (xs * ws_arr[0]);
            acc_t[1][k] += static_cast<float>(hsum256Epi32Vnni(d1) - xsum) * (xs * ws_arr[1]);
          }
        }
        {
          __m256i w2_01, w2_23, w3_01, w3_23;
          unpackQ2(wq2 + b * 16, w2_01, w2_23);
          unpackQ2(wq3 + b * 16, w3_01, w3_23);
          const __m128 vws2 = _mm_set1_ps(ws_arr[2]);
          const __m128 vws3 = _mm_set1_ps(ws_arr[3]);
          std::size_t k = 0;
          for (; k + 4 <= tile_m; k += 4) {
            __m256i d2[4], d3[4];
            for (std::size_t j = 0; j < 4; ++j) {
              const std::int8_t* xq = x_q_m4 + (m0 + k + j) * K + b * 64;
              const __m256i x01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq));
              const __m256i x23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32));
              d2[j] = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w2_01, x01), w2_23, x23);
              d3[j] = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w3_01, x01), w3_23, x23);
            }
            const __m128i xsum4 = _mm_setr_epi32(
                x_sums2[(m0 + k + 0) * nb + b], x_sums2[(m0 + k + 1) * nb + b],
                x_sums2[(m0 + k + 2) * nb + b], x_sums2[(m0 + k + 3) * nb + b]);
            const __m128 xs4 = _mm_setr_ps(
                x_scales[(m0 + k + 0) * nb + b], x_scales[(m0 + k + 1) * nb + b],
                x_scales[(m0 + k + 2) * nb + b], x_scales[(m0 + k + 3) * nb + b]);
            const __m128 s2 = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4x256Epi32Vnni(d2[0], d2[1], d2[2], d2[3]), xsum4));
            const __m128 s3 = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4x256Epi32Vnni(d3[0], d3[1], d3[2], d3[3]), xsum4));
            _mm_store_ps(&acc_t[2][k], _mm_fmadd_ps(s2, _mm_mul_ps(xs4, vws2), _mm_load_ps(&acc_t[2][k])));
            _mm_store_ps(&acc_t[3][k], _mm_fmadd_ps(s3, _mm_mul_ps(xs4, vws3), _mm_load_ps(&acc_t[3][k])));
          }
          for (; k + 2 <= tile_m; k += 2) {
            __m256i d2[2], d3[2];
            for (std::size_t j = 0; j < 2; ++j) {
              const std::int8_t* xq = x_q_m4 + (m0 + k + j) * K + b * 64;
              const __m256i x01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq));
              const __m256i x23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32));
              d2[j] = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w2_01, x01), w2_23, x23);
              d3[j] = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w3_01, x01), w3_23, x23);
            }
            const __m128i xsum4 = _mm_setr_epi32(
                x_sums2[(m0 + k + 0) * nb + b], x_sums2[(m0 + k + 1) * nb + b],
                x_sums2[(m0 + k + 0) * nb + b], x_sums2[(m0 + k + 1) * nb + b]);
            const __m128 xs4 = _mm_setr_ps(
                x_scales[(m0 + k + 0) * nb + b], x_scales[(m0 + k + 1) * nb + b],
                x_scales[(m0 + k + 0) * nb + b], x_scales[(m0 + k + 1) * nb + b]);
            const __m128 ws4 = _mm_setr_ps(ws_arr[2], ws_arr[2], ws_arr[3], ws_arr[3]);
            const __m128 s23 = _mm_cvtepi32_ps(_mm_sub_epi32(hsum4x256Epi32Vnni(d2[0], d2[1], d3[0], d3[1]), xsum4));
            alignas(16) float delta[4];
            _mm_store_ps(delta, _mm_mul_ps(s23, _mm_mul_ps(xs4, ws4)));
            acc_t[2][k + 0] += delta[0];
            acc_t[2][k + 1] += delta[1];
            acc_t[3][k + 0] += delta[2];
            acc_t[3][k + 1] += delta[3];
          }
          for (; k < tile_m; ++k) {
            const std::int8_t* xq = x_q_m4 + (m0 + k) * K + b * 64;
            const __m256i x01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq));
            const __m256i x23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32));
            const __m256i d2 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w2_01, x01), w2_23, x23);
            const __m256i d3 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w3_01, x01), w3_23, x23);
            const std::int32_t xsum = x_sums2[(m0 + k) * nb + b];
            const float xs = x_scales[(m0 + k) * nb + b];
            acc_t[2][k] += static_cast<float>(hsum256Epi32Vnni(d2) - xsum) * (xs * ws_arr[2]);
            acc_t[3][k] += static_cast<float>(hsum256Epi32Vnni(d3) - xsum) * (xs * ws_arr[3]);
          }
        }
      }
      for (std::size_t k = 0; k < tile_m; ++k) {
        writeOut(m0 + k, r + 0, acc_t[0][k]);
        writeOut(m0 + k, r + 1, acc_t[1][k]);
        writeOut(m0 + k, r + 2, acc_t[2][k]);
        writeOut(m0 + k, r + 3, acc_t[3][k]);
      }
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
        unpackQ2(wq + b * 16, w01, w23);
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

  // M > 1: 8 rows x 8 tokens in registers.
  for (std::size_t r = row_begin; r < row_end; r += 8) {
    const std::size_t rn = r / 8;
    const std::uint8_t* wp_base = w_n8k8 + rn * nb * 8 * 32;
    const std::uint16_t* ws_base = w_scales_t + rn * nb * 8;
    for (std::size_t m0 = 0; m0 < M; m0 += 8) {
      const std::size_t tm = std::min<std::size_t>(8, M - m0);
      __m256 acc_f[8];
      for (std::size_t k = 0; k < tm; ++k) acc_f[k] = _mm256_setzero_ps();
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* wp = wp_base + b * 8 * 32;
        __m256i acc_i[8];
        for (std::size_t k = 0; k < tm; ++k) acc_i[k] = _mm256_setzero_si256();
        for (std::size_t g = 0; g < 8; ++g) {
          const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + g * 32));
          const __m256i w0 = _mm256_and_si256(p, mask_lo);
          const __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(p, 4), mask_lo);
          for (std::size_t k = 0; k < tm; ++k) {
            const std::int8_t* xe = x_q_eo + (m0 + k) * K + b * 64 + g * 4;
            const std::int8_t* xo = xe + 32;
            std::int32_t ve, vo;
            std::memcpy(&ve, xe, 4);
            std::memcpy(&vo, xo, 4);
            acc_i[k] = _mm256_dpbusd_avx_epi32(acc_i[k], w0, _mm256_set1_epi32(ve));
            acc_i[k] = _mm256_dpbusd_avx_epi32(acc_i[k], w1, _mm256_set1_epi32(vo));
          }
        }
        const __m256 vws = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws_base + b * 8)));
        for (std::size_t k = 0; k < tm; ++k) {
          const __m256i vxsum = _mm256_set1_epi32(x_sums8[(m0 + k) * nb + b]);
          const __m256 vxs = _mm256_set1_ps(x_scales[(m0 + k) * nb + b]);
          const __m256 f = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc_i[k], vxsum));
          acc_f[k] = _mm256_fmadd_ps(f, _mm256_mul_ps(vws, vxs), acc_f[k]);
        }
      }
      for (std::size_t k = 0; k < tm; ++k) store8(m0 + k, r, acc_f[k]);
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

  for (std::size_t r = begin; r < end; r += 8) {
    const std::size_t rn = r / 8;
    const std::uint8_t* wp_base = w_n8k8 + rn * nb * 8 * 32;
    const std::uint16_t* ws_base = w_scales_t + rn * nb * 8;
    for (std::size_t k0 = 0; k0 < K_tile; k0 += 8) {
      const std::size_t tk = std::min<std::size_t>(8, K_tile - k0);
      __m256 acc_f[8];
      for (std::size_t j = 0; j < tk; ++j) acc_f[j] = _mm256_setzero_ps();
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* wp = wp_base + b * 8 * 32;
        __m256i acc_i[8];
        for (std::size_t j = 0; j < tk; ++j) acc_i[j] = _mm256_setzero_si256();
        for (std::size_t g = 0; g < 8; ++g) {
          const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + g * 32));
          const __m256i w0 = _mm256_and_si256(p, mask_lo);
          const __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(p, 4), mask_lo);
          for (std::size_t j = 0; j < tk; ++j) {
            const std::int8_t* xe = x_q_eo[k0 + j] + b * 64 + g * 4;
            const std::int8_t* xo = xe + 32;
            std::int32_t ve, vo;
            std::memcpy(&ve, xe, 4);
            std::memcpy(&vo, xo, 4);
            acc_i[j] = _mm256_dpbusd_avx_epi32(acc_i[j], w0, _mm256_set1_epi32(ve));
            acc_i[j] = _mm256_dpbusd_avx_epi32(acc_i[j], w1, _mm256_set1_epi32(vo));
          }
        }
        const __m256 vws = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ws_base + b * 8)));
        for (std::size_t j = 0; j < tk; ++j) {
          const __m256i vxsum = _mm256_set1_epi32(x_sums8[k0 + j][b]);
          const __m256 vxs = _mm256_set1_ps(x_scales[k0 + j][b]);
          const __m256 f = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc_i[j], vxsum));
          acc_f[j] = _mm256_fmadd_ps(f, _mm256_mul_ps(vws, vxs), acc_f[j]);
        }
      }
      for (std::size_t j = 0; j < tk; ++j) storeOut(k0 + j, r, acc_f[j]);
    }
  }
}

}  // namespace mtran::hy_mt3::ops::detail
