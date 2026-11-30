// Compile this TU with -mavx2 -mavxvnni -mfma (or /arch:AVX2 + clang flags).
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

inline __m128i hsum4x256Epi32Vnni(__m256i d0, __m256i d1, __m256i d2, __m256i d3) noexcept {
  const __m256i t01 = _mm256_hadd_epi32(d0, d1);
  const __m256i t23 = _mm256_hadd_epi32(d2, d3);
  const __m256i t = _mm256_hadd_epi32(t01, t23);
  return _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
}

inline float fp16ToFp32Local(std::uint16_t h) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1Fu;
  const std::uint32_t mant = h & 0x03FFu;
  std::uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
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

template <bool Fp16Scales>
inline float readScale(const void* scales, std::size_t idx) noexcept {
  if constexpr (Fp16Scales) {
    return fp16ToFp32Local(static_cast<const std::uint16_t*>(scales)[idx]);
  } else {
    return static_cast<const float*>(scales)[idx];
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
        const __m128 ws4 = _mm_setr_ps(
            readScale<Fp16Scales>(w_scales, sb0 + b),
            readScale<Fp16Scales>(w_scales, sb1 + b),
            readScale<Fp16Scales>(w_scales, sb2 + b),
            readScale<Fp16Scales>(w_scales, sb3 + b));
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

  std::size_t r = row_begin;
  for (; r + 2 <= row_end; r += 2) {
    const std::uint8_t* wq0 = w_q4 + (r + 0) * row_qbytes;
    const std::uint8_t* wq1 = w_q4 + (r + 1) * row_qbytes;
    const std::size_t sb0 = (r + 0) * nb;
    const std::size_t sb1 = (r + 1) * nb;

    std::size_t m0 = 0;
    for (; m0 + 4 <= M; m0 += 4) {
      __m128 acc_r0 = _mm_setzero_ps();
      __m128 acc_r1 = _mm_setzero_ps();
      for (std::size_t b = 0; b < nb; ++b) {
        const __m256i p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq0 + b * 32));
        const __m256i p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq1 + b * 32));
        const __m256i we0 = _mm256_and_si256(p0, mask_lo);
        const __m256i wo0 = _mm256_and_si256(_mm256_srli_epi16(p0, 4), mask_lo);
        const __m256i we1 = _mm256_and_si256(p1, mask_lo);
        const __m256i wo1 = _mm256_and_si256(_mm256_srli_epi16(p1, 4), mask_lo);

        __m256i d0[4], d1[4];
        for (std::size_t k = 0; k < 4; ++k) {
          const std::int8_t* xq = x_q_eo + (m0 + k) * K + b * 64;
          const __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq));
          const __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32));
          d0[k] = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we0, xe), wo0, xo);
          d1[k] = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we1, xe), wo1, xo);
        }

        const __m128i xsum4 = _mm_setr_epi32(
            x_sums8[(m0 + 0) * nb + b], x_sums8[(m0 + 1) * nb + b],
            x_sums8[(m0 + 2) * nb + b], x_sums8[(m0 + 3) * nb + b]);
        const __m128 xs4 = _mm_setr_ps(
            x_scales[(m0 + 0) * nb + b], x_scales[(m0 + 1) * nb + b],
            x_scales[(m0 + 2) * nb + b], x_scales[(m0 + 3) * nb + b]);

        const __m128i sum0 = _mm_sub_epi32(hsum4x256Epi32Vnni(d0[0], d0[1], d0[2], d0[3]), xsum4);
        const __m128i sum1 = _mm_sub_epi32(hsum4x256Epi32Vnni(d1[0], d1[1], d1[2], d1[3]), xsum4);
        acc_r0 = _mm_fmadd_ps(_mm_cvtepi32_ps(sum0), _mm_mul_ps(xs4, _mm_set1_ps(readScale<Fp16Scales>(w_scales, sb0 + b))), acc_r0);
        acc_r1 = _mm_fmadd_ps(_mm_cvtepi32_ps(sum1), _mm_mul_ps(xs4, _mm_set1_ps(readScale<Fp16Scales>(w_scales, sb1 + b))), acc_r1);
      }
      alignas(16) float res0[4], res1[4];
      _mm_store_ps(res0, acc_r0);
      _mm_store_ps(res1, acc_r1);
      for (std::size_t k = 0; k < 4; ++k) {
        writeOut(m0 + k, r + 0, res0[k]);
        writeOut(m0 + k, r + 1, res1[k]);
      }
    }
    if (m0 < M) {
      const std::size_t rem = M - m0;
      float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (std::size_t b = 0; b < nb; ++b) {
        const __m256i p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq0 + b * 32));
        const __m256i p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq1 + b * 32));
        const __m256i we0 = _mm256_and_si256(p0, mask_lo);
        const __m256i wo0 = _mm256_and_si256(_mm256_srli_epi16(p0, 4), mask_lo);
        const __m256i we1 = _mm256_and_si256(p1, mask_lo);
        const __m256i wo1 = _mm256_and_si256(_mm256_srli_epi16(p1, 4), mask_lo);
        const float ws0 = readScale<Fp16Scales>(w_scales, sb0 + b);
        const float ws1 = readScale<Fp16Scales>(w_scales, sb1 + b);
        for (std::size_t k = 0; k < rem; ++k) {
          const std::int8_t* xq = x_q_eo + (m0 + k) * K + b * 64;
          const __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq));
          const __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32));
          const __m256i d0 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we0, xe), wo0, xo);
          const __m256i d1 = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we1, xe), wo1, xo);
          const std::int32_t xsum = x_sums8[(m0 + k) * nb + b];
          const float xs = x_scales[(m0 + k) * nb + b];
          acc0[k] += static_cast<float>(hsum256Epi32Vnni(d0) - xsum) * (xs * ws0);
          acc1[k] += static_cast<float>(hsum256Epi32Vnni(d1) - xsum) * (xs * ws1);
        }
      }
      for (std::size_t k = 0; k < rem; ++k) {
        writeOut(m0 + k, r + 0, acc0[k]);
        writeOut(m0 + k, r + 1, acc1[k]);
      }
    }
  }
  for (; r < row_end; ++r) {
    const std::uint8_t* wq = w_q4 + r * row_qbytes;
    const std::size_t sb = r * nb;
    std::size_t m0 = 0;
    for (; m0 + 4 <= M; m0 += 4) {
      __m128 acc = _mm_setzero_ps();
      for (std::size_t b = 0; b < nb; ++b) {
        const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq + b * 32));
        const __m256i we = _mm256_and_si256(p, mask_lo);
        const __m256i wo = _mm256_and_si256(_mm256_srli_epi16(p, 4), mask_lo);
        __m256i d[4];
        for (std::size_t k = 0; k < 4; ++k) {
          const std::int8_t* xq = x_q_eo + (m0 + k) * K + b * 64;
          d[k] = _mm256_dpbusd_avx_epi32(
              _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq))),
              wo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32)));
        }
        const __m128i xsum4 = _mm_setr_epi32(
            x_sums8[(m0 + 0) * nb + b], x_sums8[(m0 + 1) * nb + b],
            x_sums8[(m0 + 2) * nb + b], x_sums8[(m0 + 3) * nb + b]);
        const __m128 xs4 = _mm_setr_ps(
            x_scales[(m0 + 0) * nb + b], x_scales[(m0 + 1) * nb + b],
            x_scales[(m0 + 2) * nb + b], x_scales[(m0 + 3) * nb + b]);
        const __m128i sum = _mm_sub_epi32(hsum4x256Epi32Vnni(d[0], d[1], d[2], d[3]), xsum4);
        acc = _mm_fmadd_ps(_mm_cvtepi32_ps(sum), _mm_mul_ps(xs4, _mm_set1_ps(readScale<Fp16Scales>(w_scales, sb + b))), acc);
      }
      alignas(16) float res[4];
      _mm_store_ps(res, acc);
      for (std::size_t k = 0; k < 4; ++k) writeOut(m0 + k, r, res[k]);
    }
    if (m0 < M) {
      const std::size_t rem = M - m0;
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (std::size_t b = 0; b < nb; ++b) {
        const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq + b * 32));
        const __m256i we = _mm256_and_si256(p, mask_lo);
        const __m256i wo = _mm256_and_si256(_mm256_srli_epi16(p, 4), mask_lo);
        const float ws = readScale<Fp16Scales>(w_scales, sb + b);
        for (std::size_t k = 0; k < rem; ++k) {
          const std::int8_t* xq = x_q_eo + (m0 + k) * K + b * 64;
          __m256i d = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), we, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq)));
          d = _mm256_dpbusd_avx_epi32(d, wo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32)));
          const std::int32_t dot = hsum256Epi32Vnni(d) - x_sums8[(m0 + k) * nb + b];
          acc[k] += static_cast<float>(dot) * (x_scales[(m0 + k) * nb + b] * ws);
        }
      }
      for (std::size_t k = 0; k < rem; ++k) writeOut(m0 + k, r, acc[k]);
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
        const __m128 ws4 = _mm_setr_ps(
            readScale<Fp16Scales>(w_scales, sb0 + b),
            readScale<Fp16Scales>(w_scales, sb1 + b),
            readScale<Fp16Scales>(w_scales, sb2 + b),
            readScale<Fp16Scales>(w_scales, sb3 + b));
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

  for (std::size_t r = row_begin; r < row_end; ++r) {
    const std::uint8_t* wq = w_q2 + r * row_qbytes;
    const std::size_t sb = r * nb;
    for (std::size_t m0 = 0; m0 < M; m0 += 4) {
      const std::size_t tile = std::min<std::size_t>(4, M - m0);
      if (tile == 4) {
        __m128 acc = _mm_setzero_ps();
        for (std::size_t b = 0; b < nb; ++b) {
          __m256i w01, w23;
          unpackQ2(wq + b * 16, w01, w23);
          __m256i d[4];
          for (std::size_t k = 0; k < 4; ++k) {
            const std::int8_t* xq = x_q_m4 + (m0 + k) * K + b * 64;
            d[k] = _mm256_dpbusd_avx_epi32(
                _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w01, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq))),
                w23, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32)));
          }
          const __m128i xsum4 = _mm_setr_epi32(
              x_sums2[(m0 + 0) * nb + b], x_sums2[(m0 + 1) * nb + b],
              x_sums2[(m0 + 2) * nb + b], x_sums2[(m0 + 3) * nb + b]);
          const __m128 xs4 = _mm_setr_ps(
              x_scales[(m0 + 0) * nb + b], x_scales[(m0 + 1) * nb + b],
              x_scales[(m0 + 2) * nb + b], x_scales[(m0 + 3) * nb + b]);
          const __m128i sum = _mm_sub_epi32(hsum4x256Epi32Vnni(d[0], d[1], d[2], d[3]), xsum4);
          acc = _mm_fmadd_ps(_mm_cvtepi32_ps(sum), _mm_mul_ps(xs4, _mm_set1_ps(readScale<Fp16Scales>(w_scales, sb + b))), acc);
        }
        alignas(16) float res[4];
        _mm_store_ps(res, acc);
        for (std::size_t k = 0; k < 4; ++k) writeOut(m0 + k, r, res[k]);
      } else {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (std::size_t b = 0; b < nb; ++b) {
          __m256i w01, w23;
          unpackQ2(wq + b * 16, w01, w23);
          const float ws = readScale<Fp16Scales>(w_scales, sb + b);
          for (std::size_t k = 0; k < tile; ++k) {
            const std::int8_t* xq = x_q_m4 + (m0 + k) * K + b * 64;
            __m256i d = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w01, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq)));
            d = _mm256_dpbusd_avx_epi32(d, w23, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32)));
            const std::int32_t dot = hsum256Epi32Vnni(d) - x_sums2[(m0 + k) * nb + b];
            acc[k] += static_cast<float>(dot) * (x_scales[(m0 + k) * nb + b] * ws);
          }
        }
        for (std::size_t k = 0; k < tile; ++k) writeOut(m0 + k, r, acc[k]);
      }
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

  for (std::size_t idx = begin; idx < end; ++idx) {
    const std::size_t v = shortlist_ids ? static_cast<std::size_t>(shortlist_ids[idx]) : idx;
    const std::uint8_t* wq = lm_q4 + v * row_qbytes;
    const float* ws = lm_scales + v * nb;

    if (K_tile == 1) {
      const std::int8_t* xq = x_q_eo[0];
      const float* xs = x_scales[0];
      const std::int32_t* xsum = x_sums8[0];
      float acc = 0.0f;
      for (std::size_t b = 0; b < nb; ++b) {
        const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq + b * 32));
        const __m256i w_even = _mm256_and_si256(p, mask_lo);
        const __m256i w_odd = _mm256_and_si256(_mm256_srli_epi16(p, 4), mask_lo);
        const __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + b * 64));
        const __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + b * 64 + 32));
        __m256i d = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w_even, xe);
        d = _mm256_dpbusd_avx_epi32(d, w_odd, xo);
        const std::int32_t dot = hsum256Epi32Vnni(d) - xsum[b];
        acc += static_cast<float>(dot) * (xs[b] * ws[b]);
      }
      out_logits[idx - begin] = acc;
    } else {
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (std::size_t b = 0; b < nb; ++b) {
        const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq + b * 32));
        const __m256i w_even = _mm256_and_si256(p, mask_lo);
        const __m256i w_odd = _mm256_and_si256(_mm256_srli_epi16(p, 4), mask_lo);
        const float wsb = ws[b];
        for (std::size_t k = 0; k < K_tile; ++k) {
          const __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q_eo[k] + b * 64));
          const __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q_eo[k] + b * 64 + 32));
          __m256i d = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w_even, xe);
          d = _mm256_dpbusd_avx_epi32(d, w_odd, xo);
          const std::int32_t dot = hsum256Epi32Vnni(d) - x_sums8[k][b];
          acc[k] += static_cast<float>(dot) * (x_scales[k][b] * wsb);
        }
      }
      for (std::size_t k = 0; k < K_tile; ++k) {
        out_logits[k * out_stride + (idx - begin)] = acc[k];
      }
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

}  // namespace mtran::hy_mt3::ops::detail
