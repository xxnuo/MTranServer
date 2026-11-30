// Compile this TU with -mavx2 -mavxvnni -mfma (or /arch:AVX2 + clang flags).
// Callers in baseline TUs must gate every call via runtime CPUID detection.
#include "llm_ops_internal.h"

#include <immintrin.h>
#include <cstddef>
#include <cstdint>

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

}  // namespace mtran::hy_mt3::ops::detail
