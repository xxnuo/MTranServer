// Compile this TU with -mavx2 -mfma (or /arch:AVX2 on MSVC).
// Callers in baseline TUs must gate every call via runtime CPUID detection.
#include "llm_ops_internal.h"

#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifdef _MSC_VER
#pragma fp_contract(off)
#endif

namespace mtran::hy_mt3::ops::detail {
namespace {

inline float hsum256Ps(__m256 v) noexcept {
  const __m128 lo = _mm256_castps256_ps128(v);
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}

inline __m256 fastExp256(__m256 x) noexcept {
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

inline void ropeNormSingleHead128(
    const float* x,
    const float* cos_row,
    const float* sin_row,
    const float* weight,
    float eps,
    float* out) noexcept {
  // NeoX half-split: 64 pairs (i, i+64), 8 iterations of 8 floats.
  alignas(32) float r0_buf[64];
  alignas(32) float r1_buf[64];
  __m256 sq0 = _mm256_setzero_ps();
  __m256 sq1 = _mm256_setzero_ps();
  for (std::size_t i = 0; i < 64; i += 8) {
    const __m256 x0 = _mm256_loadu_ps(x + i);
    const __m256 x1 = _mm256_loadu_ps(x + 64 + i);
    const __m256 c = _mm256_loadu_ps(cos_row + i);
    const __m256 s = _mm256_loadu_ps(sin_row + i);
    const __m256 r0 = _mm256_fmsub_ps(x0, c, _mm256_mul_ps(x1, s));
    const __m256 r1 = _mm256_fmadd_ps(x1, c, _mm256_mul_ps(x0, s));
    _mm256_store_ps(r0_buf + i, r0);
    _mm256_store_ps(r1_buf + i, r1);
    sq0 = _mm256_fmadd_ps(r0, r0, sq0);
    sq1 = _mm256_fmadd_ps(r1, r1, sq1);
  }
  const float sum_sq = hsum256Ps(_mm256_add_ps(sq0, sq1));
  const float inv_rms = 1.0f / std::sqrt(sum_sq * (1.0f / 128.0f) + eps);
  const __m256 vinv = _mm256_set1_ps(inv_rms);
  for (std::size_t i = 0; i < 64; i += 8) {
    const __m256 r0 = _mm256_load_ps(r0_buf + i);
    const __m256 r1 = _mm256_load_ps(r1_buf + i);
    const __m256 w0 = _mm256_loadu_ps(weight + i);
    const __m256 w1 = _mm256_loadu_ps(weight + 64 + i);
    _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(r0, vinv), w0));
    _mm256_storeu_ps(out + 64 + i, _mm256_mul_ps(_mm256_mul_ps(r1, vinv), w1));
  }
}

inline int32_t hsum256Epi32(__m256i v) noexcept {
  const __m128i lo = _mm256_castsi256_si128(v);
  const __m128i hi = _mm256_extracti128_si256(v, 1);
  __m128i s = _mm_add_epi32(lo, hi);
  s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
  s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
  return _mm_cvtsi128_si32(s);
}

// Compute dot(q4_block_32B, x[64]) in FP32 without quantizing x.
inline __m256 blockQ4DotF32Avx2(const std::uint8_t* qptr, const float* x) noexcept {
  const __m128i mask_lo = _mm_set1_epi8(0x0F);
  const __m256i v8 = _mm256_set1_epi32(8);

  const __m128i p0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qptr));
  const __m128i e0 = _mm_and_si128(p0, mask_lo);
  const __m128i o0 = _mm_and_si128(_mm_srli_epi16(p0, 4), mask_lo);
  const __m128i u0a = _mm_unpacklo_epi8(e0, o0);
  const __m128i u0b = _mm_unpackhi_epi8(e0, o0);

  const __m256 f0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(u0a), v8));
  const __m256 f1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(u0a, 8)), v8));
  const __m256 f2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(u0b), v8));
  const __m256 f3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(u0b, 8)), v8));

  __m256 acc = _mm256_mul_ps(f0, _mm256_loadu_ps(x + 0));
  acc = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x + 8), acc);
  acc = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x + 16), acc);
  acc = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x + 24), acc);

  const __m128i p1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qptr + 16));
  const __m128i e1 = _mm_and_si128(p1, mask_lo);
  const __m128i o1 = _mm_and_si128(_mm_srli_epi16(p1, 4), mask_lo);
  const __m128i u1a = _mm_unpacklo_epi8(e1, o1);
  const __m128i u1b = _mm_unpackhi_epi8(e1, o1);

  const __m256 g0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(u1a), v8));
  const __m256 g1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(u1a, 8)), v8));
  const __m256 g2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(u1b), v8));
  const __m256 g3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(u1b, 8)), v8));

  acc = _mm256_fmadd_ps(g0, _mm256_loadu_ps(x + 32), acc);
  acc = _mm256_fmadd_ps(g1, _mm256_loadu_ps(x + 40), acc);
  acc = _mm256_fmadd_ps(g2, _mm256_loadu_ps(x + 48), acc);
  acc = _mm256_fmadd_ps(g3, _mm256_loadu_ps(x + 56), acc);
  return acc;
}

// Compute dot(q2_block_16B, x[64]) in FP32 without quantizing x.
inline __m256 blockQ2DotF32Avx2(const std::uint8_t* qptr, const float* x) noexcept {
  const __m128i mask2 = _mm_set1_epi8(0x03);
  const __m256i v2 = _mm256_set1_epi32(2);

  const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qptr));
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

  __m256 acc = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(q0), v2)), _mm256_loadu_ps(x + 0));
  acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(q0, 8)), v2)), _mm256_loadu_ps(x + 8), acc);
  acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(q1), v2)), _mm256_loadu_ps(x + 16), acc);
  acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(q1, 8)), v2)), _mm256_loadu_ps(x + 24), acc);
  acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(q2), v2)), _mm256_loadu_ps(x + 32), acc);
  acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(q2, 8)), v2)), _mm256_loadu_ps(x + 40), acc);
  acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(q3), v2)), _mm256_loadu_ps(x + 48), acc);
  acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(q3, 8)), v2)), _mm256_loadu_ps(x + 56), acc);
  return acc;
}

}  // namespace

void ropeQkNormToken128Avx2(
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
    float* v_out) noexcept {
  const std::size_t q_dim = num_q_heads * 128;
  const std::size_t kv_dim = num_kv_heads * 128;
  for (std::size_t h = 0; h < num_q_heads; ++h) {
    ropeNormSingleHead128(qkv + h * 128, cos_row, sin_row, q_w, eps, q_out + h * 128);
  }
  const float* k_in = qkv + q_dim;
  for (std::size_t h = 0; h < num_kv_heads; ++h) {
    ropeNormSingleHead128(k_in + h * 128, cos_row, sin_row, k_w, eps, k_out + h * 128);
  }
  std::memcpy(v_out, qkv + q_dim + kv_dim, kv_dim * sizeof(float));
}

void swigluRowAvx2(
    const float* gate,
    const float* up,
    std::size_t inter,
    float* out) noexcept {
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 neg_zero = _mm256_set1_ps(-0.0f);
  std::size_t i = 0;
  for (; i + 8 <= inter; i += 8) {
    const __m256 g = _mm256_loadu_ps(gate + i);
    const __m256 u = _mm256_loadu_ps(up + i);
    const __m256 neg_g = _mm256_xor_ps(g, neg_zero);
    const __m256 denom = _mm256_add_ps(one, fastExp256(neg_g));
    const __m256 silu = _mm256_div_ps(g, denom);
    _mm256_storeu_ps(out + i, _mm256_mul_ps(silu, u));
  }
  for (; i < inter; ++i) {
    const float g = gate[i];
    const float silu = g / (1.0f + std::exp(-g));
    out[i] = silu * up[i];
  }
}

void quantizeRowBlock64EvenOddAvx2(
    const float* x,
    std::size_t H,
    std::int8_t* x_q_eo,
    float* x_scales,
    std::int32_t* x_sums8) noexcept {
  const std::size_t nb = H / 64;
  const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  const __m256i ones16 = _mm256_set1_epi16(1);
  const __m256i eight8 = _mm256_set1_epi8(8);
  // Permute [0,2,4,6, 8,10,12,14 | 1,3,5,7, 9,11,13,15] in 32-bit lanes after byte-deinterleave.
  const __m256i shuf_eo = _mm256_setr_epi8(
      0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
      0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
  const __m256i perm_eo = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);

  for (std::size_t b = 0; b < nb; ++b) {
    const float* xb = x + b * 64;
    __m256 vmax = _mm256_setzero_ps();
    for (std::size_t j = 0; j < 64; j += 8) {
      vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(xb + j), abs_mask));
    }
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
    const float mx = _mm_cvtss_f32(m4);
    const float scale = mx > 0.0f ? mx / 127.0f : 1.0f;
    const float inv_scale = mx > 0.0f ? 127.0f / mx : 0.0f;
    x_scales[b] = scale;

    const __m256 vinv = _mm256_set1_ps(inv_scale);
    const __m256 vmin = _mm256_set1_ps(-127.0f);
    const __m256 vmax_q = _mm256_set1_ps(127.0f);
    __m256i q_vecs[2];
    for (std::size_t half = 0; half < 2; ++half) {
      const float* xh = xb + half * 32;
      __m256i qi[4];
      for (int g = 0; g < 4; ++g) {
        __m256 v = _mm256_mul_ps(_mm256_loadu_ps(xh + g * 8), vinv);
        v = _mm256_max_ps(vmin, _mm256_min_ps(vmax_q, v));
        v = _mm256_round_ps(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        qi[g] = _mm256_cvtps_epi32(v);
      }
      const __m256i p01 = _mm256_packs_epi32(qi[0], qi[1]);
      const __m256i p23 = _mm256_packs_epi32(qi[2], qi[3]);
      const __m256i packed_i8 = _mm256_packs_epi16(p01, p23);
      // Fix in-lane packs order [0,4,1,5,2,6,3,7] -> contiguous [0..31].
      const __m256i perm_contig = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
      q_vecs[half] = _mm256_permutevar8x32_epi32(packed_i8, perm_contig);
    }

    const __m256i sum16 = _mm256_add_epi16(
        _mm256_maddubs_epi16(eight8, q_vecs[0]),
        _mm256_maddubs_epi16(eight8, q_vecs[1]));
    x_sums8[b] = hsum256Epi32(_mm256_madd_epi16(sum16, ones16));

    // Reorder [0..31] and [32..63] into [even 0..62 (32B), odd 1..63 (32B)].
    const __m256i s0 = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(q_vecs[0], shuf_eo), perm_eo);
    const __m256i s1 = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(q_vecs[1], shuf_eo), perm_eo);
    const __m256i even32 = _mm256_permute2x128_si256(s0, s1, 0x20);
    const __m256i odd32 = _mm256_permute2x128_si256(s0, s1, 0x31);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(x_q_eo + b * 64 + 0), even32);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(x_q_eo + b * 64 + 32), odd32);
  }
}

void lmHeadQ4ScoreTileAvx2(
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
  const __m256i ones16 = _mm256_set1_epi16(1);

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
        const __m256i d16 = _mm256_add_epi16(_mm256_maddubs_epi16(w_even, xe), _mm256_maddubs_epi16(w_odd, xo));
        const std::int32_t dot = hsum256Epi32(_mm256_madd_epi16(d16, ones16)) - xsum[b];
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
          const __m256i d16 = _mm256_add_epi16(_mm256_maddubs_epi16(w_even, xe), _mm256_maddubs_epi16(w_odd, xo));
          const std::int32_t dot = hsum256Epi32(_mm256_madd_epi16(d16, ones16)) - x_sums8[k][b];
          acc[k] += static_cast<float>(dot) * (x_scales[k][b] * wsb);
        }
      }
      for (std::size_t k = 0; k < K_tile; ++k) {
        out_logits[k * out_stride + (idx - begin)] = acc[k];
      }
    }
  }
}

void moeExpertMatvecQ4Avx2(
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
    __m256 vsum = _mm256_setzero_ps();
    for (std::size_t b = 0; b < nb; ++b) {
      const __m256 bacc = blockQ4DotF32Avx2(rq + b * 32, x + b * 64);
      vsum = _mm256_fmadd_ps(bacc, _mm256_set1_ps(rs[b]), vsum);
    }
    out[r] = hsum256Ps(vsum);
  }
}

void moeExpertMatvecQ2Avx2(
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
    __m256 vsum = _mm256_setzero_ps();
    for (std::size_t b = 0; b < nb; ++b) {
      const __m256 bacc = blockQ2DotF32Avx2(rq + b * 16, x + b * 64);
      vsum = _mm256_fmadd_ps(bacc, _mm256_set1_ps(rs[b]), vsum);
    }
    out[r] = hsum256Ps(vsum);
  }
}

void moeExpertMatvecQ4AccumAvx2(
    const float* x,
    const std::uint8_t* qdata,
    const float* scales,
    std::size_t rows,
    std::size_t cols,
    float weight,
    float* out) noexcept {
  const std::size_t nb = cols / 64;
  for (std::size_t r = 0; r < rows; ++r) {
    const std::uint8_t* rq = qdata + r * nb * 32;
    const float* rs = scales + r * nb;
    __m256 vsum = _mm256_setzero_ps();
    for (std::size_t b = 0; b < nb; ++b) {
      const __m256 bacc = blockQ4DotF32Avx2(rq + b * 32, x + b * 64);
      vsum = _mm256_fmadd_ps(bacc, _mm256_set1_ps(rs[b]), vsum);
    }
    out[r] += weight * hsum256Ps(vsum);
  }
}

void moeExpertMatvecQ2AccumAvx2(
    const float* x,
    const std::uint8_t* qdata,
    const float* scales,
    std::size_t rows,
    std::size_t cols,
    float weight,
    float* out) noexcept {
  const std::size_t nb = cols / 64;
  for (std::size_t r = 0; r < rows; ++r) {
    const std::uint8_t* rq = qdata + r * nb * 16;
    const float* rs = scales + r * nb;
    __m256 vsum = _mm256_setzero_ps();
    for (std::size_t b = 0; b < nb; ++b) {
      const __m256 bacc = blockQ2DotF32Avx2(rq + b * 16, x + b * 64);
      vsum = _mm256_fmadd_ps(bacc, _mm256_set1_ps(rs[b]), vsum);
    }
    out[r] += weight * hsum256Ps(vsum);
  }
}

float dotF32Avx2(const float* a, const float* b, std::size_t n) noexcept {
  __m256 s0 = _mm256_setzero_ps();
  __m256 s1 = _mm256_setzero_ps();
  std::size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
  }
  __m256 sum = _mm256_add_ps(s0, s1);
  for (; i + 8 <= n; i += 8) {
    sum = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), sum);
  }
  float res = hsum256Ps(sum);
  for (; i < n; ++i) {
    res += a[i] * b[i];
  }
  return res;
}

}  // namespace mtran::hy_mt3::ops::detail
