// Compile this TU with -mavx2 -mfma (or /arch:AVX2 on MSVC).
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
    float* out,
    bool qk_norm_before_rope) noexcept {
  // NeoX half-split: 64 pairs (i, i+64), 8 iterations of 8 floats.
  if (qk_norm_before_rope) {
    __m256 sq0 = _mm256_setzero_ps();
    __m256 sq1 = _mm256_setzero_ps();
    for (std::size_t i = 0; i < 64; i += 8) {
      const __m256 x0 = _mm256_loadu_ps(x + i);
      const __m256 x1 = _mm256_loadu_ps(x + 64 + i);
      sq0 = _mm256_fmadd_ps(x0, x0, sq0);
      sq1 = _mm256_fmadd_ps(x1, x1, sq1);
    }
    const float sum_sq = hsum256Ps(_mm256_add_ps(sq0, sq1));
    const __m256 vinv = _mm256_set1_ps(1.0f / std::sqrt(sum_sq * (1.0f / 128.0f) + eps));
    for (std::size_t i = 0; i < 64; i += 8) {
      const __m256 n0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), vinv), _mm256_loadu_ps(weight + i));
      const __m256 n1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + 64 + i), vinv), _mm256_loadu_ps(weight + 64 + i));
      const __m256 c = _mm256_loadu_ps(cos_row + i);
      const __m256 s = _mm256_loadu_ps(sin_row + i);
      _mm256_storeu_ps(out + i, _mm256_fmsub_ps(n0, c, _mm256_mul_ps(n1, s)));
      _mm256_storeu_ps(out + 64 + i, _mm256_fmadd_ps(n1, c, _mm256_mul_ps(n0, s)));
    }
    return;
  }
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
    float* v_out,
    bool qk_norm_before_rope) noexcept {
  const std::size_t q_dim = num_q_heads * 128;
  const std::size_t kv_dim = num_kv_heads * 128;
  for (std::size_t h = 0; h < num_q_heads; ++h) {
    ropeNormSingleHead128(qkv + h * 128, cos_row, sin_row, q_w, eps, q_out + h * 128, qk_norm_before_rope);
  }
  const float* k_in = qkv + q_dim;
  for (std::size_t h = 0; h < num_kv_heads; ++h) {
    ropeNormSingleHead128(k_in + h * 128, cos_row, sin_row, k_w, eps, k_out + h * 128, qk_norm_before_rope);
  }
  std::memcpy(v_out, qkv + q_dim + kv_dim, kv_dim * sizeof(float));
}

void ropeQkNormWriteKvF16Token128Avx2(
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
    ropeNormSingleHead128(qkv + h * 128, cos_row, sin_row, q_w, eps, q_out + h * 128, qk_norm_before_rope);
  }
  const float* k_in = qkv + q_dim;
  const float* v_in = qkv + q_dim + kv_dim;
  alignas(32) float k_tmp[128];
  for (std::size_t h = 0; h < num_kv_heads; ++h) {
    ropeNormSingleHead128(k_in + h * 128, cos_row, sin_row, k_w, eps, k_tmp, qk_norm_before_rope);
    const std::size_t cache_off = (h * kv_head_stride + kv_wpos) * 128;
    f32ToF16VecAvx2(k_tmp, k_cache_base + cache_off, 128);
    f32ToF16VecAvx2(v_in + h * 128, v_cache_base + cache_off, 128);
  }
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

void swigluQuantizeBlock64EvenOddAvx2(
    const float* gate,
    const float* up,
    std::size_t inter,
    std::int8_t* x_q_eo,
    float* x_scales,
    std::int32_t* x_sums8) noexcept {
  const std::size_t nb = inter / 64;
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 neg_zero = _mm256_set1_ps(-0.0f);
  alignas(32) float tmp[64];
  for (std::size_t b = 0; b < nb; ++b) {
    const float* gb = gate + b * 64;
    const float* ub = up + b * 64;
    for (std::size_t j = 0; j < 64; j += 8) {
      const __m256 g = _mm256_loadu_ps(gb + j);
      const __m256 u = _mm256_loadu_ps(ub + j);
      const __m256 neg_g = _mm256_xor_ps(g, neg_zero);
      const __m256 denom = _mm256_add_ps(one, fastExp256(neg_g));
      _mm256_store_ps(tmp + j, _mm256_mul_ps(_mm256_div_ps(g, denom), u));
    }
    quantizeRowBlock64EvenOddAvx2(tmp, 64, x_q_eo + b * 64, x_scales + b, x_sums8 + b);
  }
}

void swigluQuantizeBlock64Mod4Avx2(
    const float* gate,
    const float* up,
    std::size_t inter,
    std::int8_t* x_q_m4,
    float* x_scales,
    std::int32_t* x_sums2) noexcept {
  const std::size_t nb = inter / 64;
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 neg_zero = _mm256_set1_ps(-0.0f);
  alignas(32) float tmp[64];
  for (std::size_t b = 0; b < nb; ++b) {
    const float* gb = gate + b * 64;
    const float* ub = up + b * 64;
    for (std::size_t j = 0; j < 64; j += 8) {
      const __m256 g = _mm256_loadu_ps(gb + j);
      const __m256 u = _mm256_loadu_ps(ub + j);
      const __m256 neg_g = _mm256_xor_ps(g, neg_zero);
      const __m256 denom = _mm256_add_ps(one, fastExp256(neg_g));
      _mm256_store_ps(tmp + j, _mm256_mul_ps(_mm256_div_ps(g, denom), u));
    }
    quantizeRowBlock64Mod4Avx2(tmp, 64, x_q_m4 + b * 64, x_scales + b, x_sums2 + b);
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
      float acc[32] = {};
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

void vecAccumScaledAvx2(float* dst, const float* src, float w, std::size_t n) noexcept {
  const __m256 vw = _mm256_set1_ps(w);
  std::size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + i), _mm256_loadu_ps(dst + i)));
    _mm256_storeu_ps(dst + i + 8, _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + i + 8), _mm256_loadu_ps(dst + i + 8)));
  }
  for (; i + 8 <= n; i += 8) {
    _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + i), _mm256_loadu_ps(dst + i)));
  }
  for (; i < n; ++i) dst[i] += w * src[i];
}

namespace {

inline __m128i hsum4x256Epi32Avx2(__m256i d0, __m256i d1, __m256i d2, __m256i d3) noexcept {
  const __m256i t01 = _mm256_hadd_epi32(d0, d1);
  const __m256i t23 = _mm256_hadd_epi32(d2, d3);
  const __m256i t = _mm256_hadd_epi32(t01, t23);
  return _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
}

inline float fp16ToFp32Avx2Scalar(std::uint16_t h) noexcept {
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
inline float readScaleAvx2(const void* scales, std::size_t idx) noexcept {
  if constexpr (Fp16Scales) {
    return fp16ToFp32Avx2Scalar(static_cast<const std::uint16_t*>(scales)[idx]);
  } else {
    return static_cast<const float*>(scales)[idx];
  }
}

inline __m256 cvtF16x8ToF32x8Avx2(const std::uint16_t* ptr) noexcept {
#if defined(__F16C__) || defined(_MSC_VER)
  return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr)));
#else
  const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr));
  const __m256i u = _mm256_cvtepu16_epi32(h);
  const __m256i sign = _mm256_slli_epi32(_mm256_and_si256(u, _mm256_set1_epi32(0x8000)), 16);
  const __m256i em = _mm256_and_si256(u, _mm256_set1_epi32(0x7FFF));
  const __m256i is_sub = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x0400), em);
  const __m256i f_norm = _mm256_add_epi32(_mm256_slli_epi32(em, 13), _mm256_set1_epi32(0x38000000));
  const __m256i magic_i = _mm256_set1_epi32(0x3F000000);
  const __m256 sub_f = _mm256_sub_ps(_mm256_castsi256_ps(_mm256_or_si256(magic_i, em)), _mm256_castsi256_ps(magic_i));
  const __m256i mag_bits = _mm256_blendv_epi8(f_norm, _mm256_castps_si256(sub_f), is_sub);
  return _mm256_castsi256_ps(_mm256_or_si256(sign, mag_bits));
#endif
}

template <bool Fp16Scales>
void matmulQ4Block64RangeAvx2Impl(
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
  const __m256i ones16 = _mm256_set1_epi16(1);

  auto dotQ4 = [&](__m256i we, __m256i wo, __m256i xe, __m256i xo) noexcept {
    const __m256i d16 = _mm256_add_epi16(_mm256_maddubs_epi16(we, xe), _mm256_maddubs_epi16(wo, xo));
    return _mm256_madd_epi16(d16, ones16);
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
        const __m256i p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq1 + b * 32));
        const __m256i p2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq2 + b * 32));
        const __m256i p3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq3 + b * 32));
        const __m256i d0 = dotQ4(_mm256_and_si256(p0, mask_lo), _mm256_and_si256(_mm256_srli_epi16(p0, 4), mask_lo), xe, xo);
        const __m256i d1 = dotQ4(_mm256_and_si256(p1, mask_lo), _mm256_and_si256(_mm256_srli_epi16(p1, 4), mask_lo), xe, xo);
        const __m256i d2 = dotQ4(_mm256_and_si256(p2, mask_lo), _mm256_and_si256(_mm256_srli_epi16(p2, 4), mask_lo), xe, xo);
        const __m256i d3 = dotQ4(_mm256_and_si256(p3, mask_lo), _mm256_and_si256(_mm256_srli_epi16(p3, 4), mask_lo), xe, xo);
        const __m128i sum4 = _mm_sub_epi32(hsum4x256Epi32Avx2(d0, d1, d2, d3), _mm_set1_epi32(x_sums8[b]));
        const __m128 ws4 = _mm_setr_ps(
            readScaleAvx2<Fp16Scales>(w_scales, sb0 + b),
            readScaleAvx2<Fp16Scales>(w_scales, sb1 + b),
            readScaleAvx2<Fp16Scales>(w_scales, sb2 + b),
            readScaleAvx2<Fp16Scales>(w_scales, sb3 + b));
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
        const __m256i d = dotQ4(_mm256_and_si256(p, mask_lo), _mm256_and_si256(_mm256_srli_epi16(p, 4), mask_lo), xe, xo);
        const std::int32_t dot = hsum256Epi32(d) - x_sums8[b];
        acc += static_cast<float>(dot) * (x_scales[b] * readScaleAvx2<Fp16Scales>(w_scales, sb + b));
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
        __m128 acc = _mm_setzero_ps();
        for (std::size_t b = 0; b < nb; ++b) {
          const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq + b * 32));
          const __m256i we = _mm256_and_si256(p, mask_lo);
          const __m256i wo = _mm256_and_si256(_mm256_srli_epi16(p, 4), mask_lo);
          __m256i d[4];
          for (std::size_t k = 0; k < 4; ++k) {
            const std::int8_t* xq = x_q_eo + (m0 + k) * K + b * 64;
            d[k] = dotQ4(we, wo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq)),
                         _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32)));
          }
          const __m128i xsum4 = _mm_setr_epi32(
              x_sums8[(m0 + 0) * nb + b], x_sums8[(m0 + 1) * nb + b],
              x_sums8[(m0 + 2) * nb + b], x_sums8[(m0 + 3) * nb + b]);
          const __m128 xs4 = _mm_setr_ps(
              x_scales[(m0 + 0) * nb + b], x_scales[(m0 + 1) * nb + b],
              x_scales[(m0 + 2) * nb + b], x_scales[(m0 + 3) * nb + b]);
          const __m128i sum = _mm_sub_epi32(hsum4x256Epi32Avx2(d[0], d[1], d[2], d[3]), xsum4);
          acc = _mm_fmadd_ps(_mm_cvtepi32_ps(sum), _mm_mul_ps(xs4, _mm_set1_ps(readScaleAvx2<Fp16Scales>(w_scales, sb + b))), acc);
        }
        alignas(16) float res[4];
        _mm_store_ps(res, acc);
        for (std::size_t k = 0; k < 4; ++k) writeOut(m0 + k, r, res[k]);
      } else {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (std::size_t b = 0; b < nb; ++b) {
          const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wq + b * 32));
          const __m256i we = _mm256_and_si256(p, mask_lo);
          const __m256i wo = _mm256_and_si256(_mm256_srli_epi16(p, 4), mask_lo);
          const float ws = readScaleAvx2<Fp16Scales>(w_scales, sb + b);
          for (std::size_t k = 0; k < tile; ++k) {
            const std::int8_t* xq = x_q_eo + (m0 + k) * K + b * 64;
            const __m256i d = dotQ4(we, wo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq)),
                                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32)));
            const std::int32_t dot = hsum256Epi32(d) - x_sums8[(m0 + k) * nb + b];
            acc[k] += static_cast<float>(dot) * (x_scales[(m0 + k) * nb + b] * ws);
          }
        }
        for (std::size_t k = 0; k < tile; ++k) writeOut(m0 + k, r, acc[k]);
      }
    }
  }
}

template <bool Fp16Scales>
void matmulQ2Block64RangeAvx2Impl(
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
  const __m256i ones16 = _mm256_set1_epi16(1);

  auto unpackQ2 = [&](const std::uint8_t* ptr, __m256i& w01, __m256i& w23) noexcept {
    const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr));
    w01 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(p, mask2)),
                                  _mm_and_si128(_mm_srli_epi16(p, 2), mask2), 1);
    w23 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(_mm_srli_epi16(p, 4), mask2)),
                                  _mm_and_si128(_mm_srli_epi16(p, 6), mask2), 1);
  };

  auto dotQ2 = [&](__m256i w01, __m256i w23, __m256i x01, __m256i x23) noexcept {
    const __m256i d16 = _mm256_add_epi16(_mm256_maddubs_epi16(w01, x01), _mm256_maddubs_epi16(w23, x23));
    return _mm256_madd_epi16(d16, ones16);
  };

  auto writeOut = [&](std::size_t m, std::size_t r, float v) noexcept {
    if (bias) v += bias[r];
    float& dst = out[m * out_stride + r];
    if (accum) dst += accum_weight * v;
    else dst = v;
  };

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
            d[k] = dotQ2(w01, w23, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq)),
                         _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32)));
          }
          const __m128i xsum4 = _mm_setr_epi32(
              x_sums2[(m0 + 0) * nb + b], x_sums2[(m0 + 1) * nb + b],
              x_sums2[(m0 + 2) * nb + b], x_sums2[(m0 + 3) * nb + b]);
          const __m128 xs4 = _mm_setr_ps(
              x_scales[(m0 + 0) * nb + b], x_scales[(m0 + 1) * nb + b],
              x_scales[(m0 + 2) * nb + b], x_scales[(m0 + 3) * nb + b]);
          const __m128i sum = _mm_sub_epi32(hsum4x256Epi32Avx2(d[0], d[1], d[2], d[3]), xsum4);
          acc = _mm_fmadd_ps(_mm_cvtepi32_ps(sum), _mm_mul_ps(xs4, _mm_set1_ps(readScaleAvx2<Fp16Scales>(w_scales, sb + b))), acc);
        }
        alignas(16) float res[4];
        _mm_store_ps(res, acc);
        for (std::size_t k = 0; k < 4; ++k) writeOut(m0 + k, r, res[k]);
      } else {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (std::size_t b = 0; b < nb; ++b) {
          __m256i w01, w23;
          unpackQ2(wq + b * 16, w01, w23);
          const float ws = readScaleAvx2<Fp16Scales>(w_scales, sb + b);
          for (std::size_t k = 0; k < tile; ++k) {
            const std::int8_t* xq = x_q_m4 + (m0 + k) * K + b * 64;
            const __m256i d = dotQ2(w01, w23, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq)),
                                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32)));
            const std::int32_t dot = hsum256Epi32(d) - x_sums2[(m0 + k) * nb + b];
            acc[k] += static_cast<float>(dot) * (x_scales[(m0 + k) * nb + b] * ws);
          }
        }
        for (std::size_t k = 0; k < tile; ++k) writeOut(m0 + k, r, acc[k]);
      }
    }
  }
}

}  // namespace

void quantizeRowBlock64Mod4Avx2(
    const float* x,
    std::size_t H,
    std::int8_t* x_q_m4,
    float* x_scales,
    std::int32_t* x_sums2) noexcept {
  const std::size_t nb = H / 64;
  const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  const __m256i ones16 = _mm256_set1_epi16(1);
  const __m256i two8 = _mm256_set1_epi8(2);
  const __m256i shuf_m4 = _mm256_setr_epi8(
      0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
      0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
  const __m256i perm_contig = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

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
      q_vecs[half] = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm_contig);
    }

    const __m256i sum16 = _mm256_add_epi16(
        _mm256_maddubs_epi16(two8, q_vecs[0]),
        _mm256_maddubs_epi16(two8, q_vecs[1]));
    x_sums2[b] = hsum256Epi32(_mm256_madd_epi16(sum16, ones16));

    const __m256i s0 = _mm256_shuffle_epi8(q_vecs[0], shuf_m4);
    const __m256i s1 = _mm256_shuffle_epi8(q_vecs[1], shuf_m4);
    const __m256i m01 = _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi32(s0, s1), perm_contig);
    const __m256i m23 = _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi32(s0, s1), perm_contig);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(x_q_m4 + b * 64 + 0), m01);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(x_q_m4 + b * 64 + 32), m23);
  }
}

void matmulQ4Block64RangeAvx2(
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
    matmulQ4Block64RangeAvx2Impl<true>(
        x_q_eo, x_scales, x_sums8, M, K, w_q4, w_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
  } else {
    matmulQ4Block64RangeAvx2Impl<false>(
        x_q_eo, x_scales, x_sums8, M, K, w_q4, w_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
  }
}

void matmulQ2Block64RangeAvx2(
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
    matmulQ2Block64RangeAvx2Impl<true>(
        x_q_m4, x_scales, x_sums2, M, K, w_q2, w_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
  } else {
    matmulQ2Block64RangeAvx2Impl<false>(
        x_q_m4, x_scales, x_sums2, M, K, w_q2, w_scales, bias,
        row_begin, row_end, out, out_stride, accum_weight, accum);
  }
}

void rmsNormRowAvx2(
    const float* x,
    const float* w,
    std::size_t H,
    float eps,
    float* out) noexcept {
  __m256 sq0 = _mm256_setzero_ps();
  __m256 sq1 = _mm256_setzero_ps();
  std::size_t i = 0;
  for (; i + 16 <= H; i += 16) {
    const __m256 v0 = _mm256_loadu_ps(x + i);
    const __m256 v1 = _mm256_loadu_ps(x + i + 8);
    sq0 = _mm256_fmadd_ps(v0, v0, sq0);
    sq1 = _mm256_fmadd_ps(v1, v1, sq1);
  }
  __m256 sq = _mm256_add_ps(sq0, sq1);
  for (; i + 8 <= H; i += 8) {
    const __m256 v = _mm256_loadu_ps(x + i);
    sq = _mm256_fmadd_ps(v, v, sq);
  }
  float sum_sq = hsum256Ps(sq);
  for (; i < H; ++i) sum_sq += x[i] * x[i];
  const float inv = 1.0f / std::sqrt(sum_sq / static_cast<float>(H) + eps);
  const __m256 vinv = _mm256_set1_ps(inv);
  i = 0;
  for (; i + 16 <= H; i += 16) {
    _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), vinv), _mm256_loadu_ps(w + i)));
    _mm256_storeu_ps(out + i + 8, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i + 8), vinv), _mm256_loadu_ps(w + i + 8)));
  }
  for (; i + 8 <= H; i += 8) {
    _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), vinv), _mm256_loadu_ps(w + i)));
  }
  for (; i < H; ++i) out[i] = x[i] * inv * w[i];
}

void skipRmsNormRowAvx2(
    float* residual,
    const float* branch_out,
    const float* w,
    std::size_t H,
    float eps,
    float* normed_out) noexcept {
  __m256 sq0 = _mm256_setzero_ps();
  __m256 sq1 = _mm256_setzero_ps();
  std::size_t i = 0;
  for (; i + 16 <= H; i += 16) {
    const __m256 s0 = _mm256_add_ps(_mm256_loadu_ps(residual + i), _mm256_loadu_ps(branch_out + i));
    const __m256 s1 = _mm256_add_ps(_mm256_loadu_ps(residual + i + 8), _mm256_loadu_ps(branch_out + i + 8));
    _mm256_storeu_ps(residual + i, s0);
    _mm256_storeu_ps(residual + i + 8, s1);
    sq0 = _mm256_fmadd_ps(s0, s0, sq0);
    sq1 = _mm256_fmadd_ps(s1, s1, sq1);
  }
  __m256 sq = _mm256_add_ps(sq0, sq1);
  for (; i + 8 <= H; i += 8) {
    const __m256 s = _mm256_add_ps(_mm256_loadu_ps(residual + i), _mm256_loadu_ps(branch_out + i));
    _mm256_storeu_ps(residual + i, s);
    sq = _mm256_fmadd_ps(s, s, sq);
  }
  float sum_sq = hsum256Ps(sq);
  for (; i < H; ++i) {
    const float s = residual[i] + branch_out[i];
    residual[i] = s;
    sum_sq += s * s;
  }
  const float inv = 1.0f / std::sqrt(sum_sq / static_cast<float>(H) + eps);
  const __m256 vinv = _mm256_set1_ps(inv);
  i = 0;
  for (; i + 16 <= H; i += 16) {
    _mm256_storeu_ps(normed_out + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(residual + i), vinv), _mm256_loadu_ps(w + i)));
    _mm256_storeu_ps(normed_out + i + 8, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(residual + i + 8), vinv), _mm256_loadu_ps(w + i + 8)));
  }
  for (; i + 8 <= H; i += 8) {
    _mm256_storeu_ps(normed_out + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(residual + i), vinv), _mm256_loadu_ps(w + i)));
  }
  for (; i < H; ++i) normed_out[i] = residual[i] * inv * w[i];
}

void skipRmsNormQuantizeBlock64EvenOddAvx2(
    float* residual,
    const float* branch_out,
    const float* w,
    std::size_t H,
    float eps,
    float* normed_out,
    std::int8_t* x_q_eo,
    float* x_scales,
    std::int32_t* x_sums8) noexcept {
  __m256 sq0 = _mm256_setzero_ps();
  __m256 sq1 = _mm256_setzero_ps();
  std::size_t i = 0;
  for (; i + 16 <= H; i += 16) {
    const __m256 s0 = _mm256_add_ps(_mm256_loadu_ps(residual + i), _mm256_loadu_ps(branch_out + i));
    const __m256 s1 = _mm256_add_ps(_mm256_loadu_ps(residual + i + 8), _mm256_loadu_ps(branch_out + i + 8));
    _mm256_storeu_ps(residual + i, s0);
    _mm256_storeu_ps(residual + i + 8, s1);
    sq0 = _mm256_fmadd_ps(s0, s0, sq0);
    sq1 = _mm256_fmadd_ps(s1, s1, sq1);
  }
  __m256 sq = _mm256_add_ps(sq0, sq1);
  for (; i + 8 <= H; i += 8) {
    const __m256 s = _mm256_add_ps(_mm256_loadu_ps(residual + i), _mm256_loadu_ps(branch_out + i));
    _mm256_storeu_ps(residual + i, s);
    sq = _mm256_fmadd_ps(s, s, sq);
  }
  float sum_sq = hsum256Ps(sq);
  for (; i < H; ++i) {
    const float s = residual[i] + branch_out[i];
    residual[i] = s;
    sum_sq += s * s;
  }
  const float inv = 1.0f / std::sqrt(sum_sq / static_cast<float>(H) + eps);
  const __m256 vinv = _mm256_set1_ps(inv);
  const std::size_t nb = H / 64;
  for (std::size_t b = 0; b < nb; ++b) {
    alignas(32) float blk[64];
    const std::size_t off = b * 64;
    for (std::size_t j = 0; j < 64; j += 16) {
      const __m256 n0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(residual + off + j), vinv), _mm256_loadu_ps(w + off + j));
      const __m256 n1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(residual + off + j + 8), vinv), _mm256_loadu_ps(w + off + j + 8));
      _mm256_store_ps(blk + j, n0);
      _mm256_store_ps(blk + j + 8, n1);
      _mm256_storeu_ps(normed_out + off + j, n0);
      _mm256_storeu_ps(normed_out + off + j + 8, n1);
    }
    quantizeRowBlock64EvenOddAvx2(blk, 64, x_q_eo + off, x_scales + b, x_sums8 + b);
  }
}

void f32ToF16VecAvx2(const float* src, std::uint16_t* dst, std::size_t n) noexcept {
  std::size_t i = 0;
#if defined(__F16C__) || defined(_MSC_VER)
  for (; i + 8 <= n; i += 8) {
    const __m256 v = _mm256_loadu_ps(src + i);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                     _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  }
#endif
  for (; i < n; ++i) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &src[i], sizeof(bits));
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    const std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xFFu) - 112;
    const std::uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
      if (exp < -10) dst[i] = static_cast<std::uint16_t>(sign);
      else {
        const std::uint32_t m = (mant | 0x00800000u) >> static_cast<std::uint32_t>(1 - exp);
        dst[i] = static_cast<std::uint16_t>(sign | ((m + 0x00001000u) >> 13));
      }
    } else if (exp >= 31) {
      dst[i] = static_cast<std::uint16_t>(sign | (((bits & 0x7FFFFFFFu) > 0x7F800000u) ? 0x7E00u : 0x7C00u));
    } else {
      const std::uint32_t rounded = ((static_cast<std::uint32_t>(exp) << 23) | mant) + 0x00001000u;
      const std::uint32_t r_exp = (rounded >> 23) & 0xFFu;
      dst[i] = (r_exp >= 31)
          ? static_cast<std::uint16_t>(sign | 0x7C00u)
          : static_cast<std::uint16_t>(sign | (r_exp << 10) | ((rounded >> 13) & 0x03FFu));
    }
  }
}

namespace {

inline void gqaScanSegment128Avx2(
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
  for (std::size_t t = t_begin; t < t_end; ++t) {
    const std::uint16_t* kt = k_head_base + t * 128;
    __m256 kf[16];
    for (std::size_t d = 0; d < 16; ++d) {
      kf[d] = cvtF16x8ToF32x8Avx2(kt + d * 8);
    }

    alignas(32) float scores[8] = {};
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      __m256 s0 = _mm256_setzero_ps();
      __m256 s1 = _mm256_setzero_ps();
      for (std::size_t d = 0; d < 16; d += 2) {
        s0 = _mm256_fmadd_ps(_mm256_load_ps(q_buf[g] + d * 8), kf[d], s0);
        s1 = _mm256_fmadd_ps(_mm256_load_ps(q_buf[g] + (d + 1) * 8), kf[d + 1], s1);
      }
      scores[g] = hsum256Ps(_mm256_add_ps(s0, s1));
    }
    const __m256 vscore = _mm256_mul_ps(_mm256_load_ps(scores), vscale);
    const __m256 vm_new = _mm256_max_ps(vm, vscore);
    const __m256 valpha = fastExp256(_mm256_sub_ps(vm, vm_new));
    const __m256 vbeta = fastExp256(_mm256_sub_ps(vscore, vm_new));
    vl = _mm256_fmadd_ps(vl, valpha, vbeta);
    vm = vm_new;

    alignas(32) float alphas[8], betas[8];
    _mm256_store_ps(alphas, valpha);
    _mm256_store_ps(betas, vbeta);

    const std::uint16_t* vt = v_head_base + t * 128;
    for (std::size_t d = 0; d < 128; d += 8) {
      const __m256 vv = cvtF16x8ToF32x8Avx2(vt + d);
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

void gqaAttentionGroupF16Avx2(
    const float* q_token,
    const std::uint16_t* k_head_base,
    const std::uint16_t* v_head_base,
    std::size_t valid_len,
    std::size_t num_q_in_group,
    std::size_t qh_start,
    std::size_t head_dim,
    float scale,
    float* attn_token) noexcept {
  gqaAttentionGroupF16PrefixAvx2(
      q_token, nullptr, nullptr, 0, k_head_base, v_head_base, valid_len,
      num_q_in_group, qh_start, head_dim, scale, attn_token);
}

void gqaAttentionGroupF16PrefixAvx2(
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
      gqaScanSegment128Avx2(q_buf, o_buf, vm, vl, prefix_k_head, prefix_v_head, 0, prefix_len, num_q_in_group, scale);
    }
    if (suffix_len > 0 && suffix_k_head && suffix_v_head) {
      gqaScanSegment128Avx2(q_buf, o_buf, vm, vl, suffix_k_head, suffix_v_head, 0, suffix_len, num_q_in_group, scale);
    }

    alignas(32) float l_arr[8];
    _mm256_store_ps(l_arr, vl);
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      const float inv_l = l_arr[g] > 0.0f ? (1.0f / l_arr[g]) : 0.0f;
      const __m256 vinv = _mm256_set1_ps(inv_l);
      float* dst = attn_token + (qh_start + g) * 128;
      for (std::size_t d = 0; d < 128; d += 8) {
        _mm256_storeu_ps(dst + d, _mm256_mul_ps(_mm256_load_ps(o_buf[g] + d), vinv));
      }
    }
    return;
  }

  // Generic head_dim / group fallback.
  std::vector<float> o_buf(num_q_in_group * head_dim, 0.0f);
  std::vector<float> m_arr(num_q_in_group, -1e30f);
  std::vector<float> l_arr(num_q_in_group, 0.0f);
  std::vector<float> kf(head_dim), vf(head_dim);
  auto scan_generic = [&](const std::uint16_t* k_base, const std::uint16_t* v_base, std::size_t len) {
    for (std::size_t t = 0; t < len; ++t) {
      const std::uint16_t* kt = k_base + t * head_dim;
      const std::uint16_t* vt = v_base + t * head_dim;
      for (std::size_t d = 0; d < head_dim; d += 8) {
        if (d + 8 <= head_dim) {
          _mm256_storeu_ps(kf.data() + d, cvtF16x8ToF32x8Avx2(kt + d));
          _mm256_storeu_ps(vf.data() + d, cvtF16x8ToF32x8Avx2(vt + d));
        } else {
          for (std::size_t j = d; j < head_dim; ++j) {
            kf[j] = fp16ToFp32Avx2Scalar(kt[j]);
            vf[j] = fp16ToFp32Avx2Scalar(vt[j]);
          }
        }
      }
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        const float* qg = q_token + (qh_start + g) * head_dim;
        const float score = dotF32Avx2(qg, kf.data(), head_dim) * scale;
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

void gqaAttentionBatchGroupF16PrefixAvx2(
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
      gqaAttentionGroupF16PrefixAvx2(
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

    auto process_kv = [&](const std::uint16_t* k_base, const std::uint16_t* v_base, std::size_t len, bool check_causal) {
      for (std::size_t t = 0; t < len; ++t) {
        const std::uint16_t* kt = k_base + t * 128;
        const std::uint16_t* vt = v_base + t * 128;
        __m256 kf[16], vf[16];
        for (std::size_t d = 0; d < 16; ++d) {
          kf[d] = cvtF16x8ToF32x8Avx2(kt + d * 8);
          vf[d] = cvtF16x8ToF32x8Avx2(vt + d * 8);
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
            scores[g] = hsum256Ps(_mm256_add_ps(s0, s1));
          }
          const __m256 vscore = _mm256_mul_ps(_mm256_load_ps(scores), vscale);
          const __m256 vm_new = _mm256_max_ps(vm[q], vscore);
          const __m256 valpha = fastExp256(_mm256_sub_ps(vm[q], vm_new));
          const __m256 vbeta = fastExp256(_mm256_sub_ps(vscore, vm_new));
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

    if (prefix_len > 0 && prefix_k_head && prefix_v_head) {
      process_kv(prefix_k_head, prefix_v_head, prefix_len, false);
    }
    const std::size_t suf_lim = std::min(max_suffix_len, tile_max_suf);
    if (suf_lim > 0 && suffix_k_head && suffix_v_head) {
      process_kv(suffix_k_head, suffix_v_head, suf_lim, true);
    }

    for (std::size_t q = 0; q < qt_cnt; ++q) {
      alignas(32) float l_arr[8];
      _mm256_store_ps(l_arr, vl[q]);
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        const float inv_l = l_arr[g] > 0.0f ? (1.0f / l_arr[g]) : 0.0f;
        const __m256 vinv = _mm256_set1_ps(inv_l);
        float* dst = attn_tokens[q0 + q] + (qh_start + g) * 128;
        for (std::size_t d = 0; d < 128; d += 8) {
          _mm256_storeu_ps(dst + d, _mm256_mul_ps(_mm256_load_ps(o_buf[q][g] + d), vinv));
        }
      }
    }
  }
}

void gqaAttentionSplitKF16PrefixAvx2(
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
      if (pos_begin < pe) {
        gqaScanSegment128Avx2(q_buf, o_buf, vm, vl, prefix_k_head, prefix_v_head, pos_begin, pe, num_q_in_group, scale);
      }
    }
    if (pos_end > prefix_len && suffix_k_head && suffix_v_head) {
      const std::size_t sb = pos_begin > prefix_len ? (pos_begin - prefix_len) : 0;
      const std::size_t se = std::min(suffix_len, pos_end - prefix_len);
      if (sb < se) {
        gqaScanSegment128Avx2(q_buf, o_buf, vm, vl, suffix_k_head, suffix_v_head, sb, se, num_q_in_group, scale);
      }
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
      kf[d] = fp16ToFp32Avx2Scalar(kt[d]);
      vf[d] = fp16ToFp32Avx2Scalar(vt[d]);
    }
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      const float* qg = q_token + (qh_start + g) * head_dim;
      const float score = dotF32Avx2(qg, kf.data(), head_dim) * scale;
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

void skipRmsNormQuantizeBlock64Mod4Avx2(
    float* residual,
    const float* branch_out,
    const float* w,
    std::size_t H,
    float eps,
    float* normed_out,
    std::int8_t* x_q_m4,
    float* x_scales,
    std::int32_t* x_sums2) noexcept {
  __m256 sq0 = _mm256_setzero_ps();
  __m256 sq1 = _mm256_setzero_ps();
  std::size_t i = 0;
  for (; i + 16 <= H; i += 16) {
    const __m256 s0 = _mm256_add_ps(_mm256_loadu_ps(residual + i), _mm256_loadu_ps(branch_out + i));
    const __m256 s1 = _mm256_add_ps(_mm256_loadu_ps(residual + i + 8), _mm256_loadu_ps(branch_out + i + 8));
    _mm256_storeu_ps(residual + i, s0);
    _mm256_storeu_ps(residual + i + 8, s1);
    sq0 = _mm256_fmadd_ps(s0, s0, sq0);
    sq1 = _mm256_fmadd_ps(s1, s1, sq1);
  }
  __m256 sq = _mm256_add_ps(sq0, sq1);
  for (; i + 8 <= H; i += 8) {
    const __m256 s = _mm256_add_ps(_mm256_loadu_ps(residual + i), _mm256_loadu_ps(branch_out + i));
    _mm256_storeu_ps(residual + i, s);
    sq = _mm256_fmadd_ps(s, s, sq);
  }
  float sum_sq = hsum256Ps(sq);
  for (; i < H; ++i) {
    const float s = residual[i] + branch_out[i];
    residual[i] = s;
    sum_sq += s * s;
  }
  const float inv = 1.0f / std::sqrt(sum_sq / static_cast<float>(H) + eps);
  const __m256 vinv = _mm256_set1_ps(inv);
  const std::size_t nb = H / 64;
  for (std::size_t b = 0; b < nb; ++b) {
    alignas(32) float blk[64];
    const std::size_t off = b * 64;
    for (std::size_t j = 0; j < 64; j += 16) {
      const __m256 n0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(residual + off + j), vinv), _mm256_loadu_ps(w + off + j));
      const __m256 n1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(residual + off + j + 8), vinv), _mm256_loadu_ps(w + off + j + 8));
      _mm256_store_ps(blk + j, n0);
      _mm256_store_ps(blk + j + 8, n1);
      _mm256_storeu_ps(normed_out + off + j, n0);
      _mm256_storeu_ps(normed_out + off + j + 8, n1);
    }
    quantizeRowBlock64Mod4Avx2(blk, 64, x_q_m4 + off, x_scales + b, x_sums2 + b);
  }
}

namespace {

inline __m256i expandHi32Avx2(std::uint32_t m) noexcept {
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
void matmulQ3Block64RangeAvx2Impl(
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
  const __m128i mask2 = _mm_set1_epi8(0x03);
  const __m256i ones16 = _mm256_set1_epi16(1);
  auto unpackQ3 = [&](const std::uint8_t* ptr, __m256i& w01, __m256i& w23) noexcept {
    const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr));
    const __m256i lo01 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_and_si128(p, mask2)),
        _mm_and_si128(_mm_srli_epi16(p, 2), mask2), 1);
    const __m256i lo23 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_and_si128(_mm_srli_epi16(p, 4), mask2)),
        _mm_and_si128(_mm_srli_epi16(p, 6), mask2), 1);
    std::uint32_t h01 = 0, h23 = 0;
    std::memcpy(&h01, ptr + 16, 4);
    std::memcpy(&h23, ptr + 20, 4);
    w01 = _mm256_or_si256(lo01, expandHi32Avx2(h01));
    w23 = _mm256_or_si256(lo23, expandHi32Avx2(h23));
  };
  auto dotQ3 = [&](__m256i w01, __m256i w23, __m256i x01, __m256i x23) noexcept {
    const __m256i d16 = _mm256_add_epi16(_mm256_maddubs_epi16(w01, x01), _mm256_maddubs_epi16(w23, x23));
    return _mm256_madd_epi16(d16, ones16);
  };
  auto writeOut = [&](std::size_t m, std::size_t r, float v) noexcept {
    if (bias) v += bias[r];
    float& dst = out[m * out_stride + r];
    if (accum) dst += accum_weight * v;
    else dst = v;
  };
  for (std::size_t r = row_begin; r < row_end; ++r) {
    const std::uint8_t* wq = w_q3 + r * row_qbytes;
    const std::size_t sb = r * nb;
    for (std::size_t m0 = 0; m0 < M; m0 += 4) {
      const std::size_t tile = std::min<std::size_t>(4, M - m0);
      if (tile == 4) {
        __m128 acc = _mm_setzero_ps();
        for (std::size_t b = 0; b < nb; ++b) {
          __m256i w01, w23;
          unpackQ3(wq + b * 24, w01, w23);
          __m256i d[4];
          for (std::size_t k = 0; k < 4; ++k) {
            const std::int8_t* xq = x_q_m4 + (m0 + k) * K + b * 64;
            d[k] = dotQ3(w01, w23, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq)),
                         _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32)));
          }
          const __m128i xsum4 = _mm_setr_epi32(
              x_sums2[(m0 + 0) * nb + b] * 2, x_sums2[(m0 + 1) * nb + b] * 2,
              x_sums2[(m0 + 2) * nb + b] * 2, x_sums2[(m0 + 3) * nb + b] * 2);
          const __m128 xs4 = _mm_setr_ps(
              x_scales[(m0 + 0) * nb + b], x_scales[(m0 + 1) * nb + b],
              x_scales[(m0 + 2) * nb + b], x_scales[(m0 + 3) * nb + b]);
          const __m128i sum = _mm_sub_epi32(hsum4x256Epi32Avx2(d[0], d[1], d[2], d[3]), xsum4);
          acc = _mm_fmadd_ps(_mm_cvtepi32_ps(sum), _mm_mul_ps(xs4, _mm_set1_ps(readScaleAvx2<Fp16Scales>(w_scales, sb + b))), acc);
        }
        alignas(16) float res[4];
        _mm_store_ps(res, acc);
        for (std::size_t k = 0; k < 4; ++k) writeOut(m0 + k, r, res[k]);
      } else {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (std::size_t b = 0; b < nb; ++b) {
          __m256i w01, w23;
          unpackQ3(wq + b * 24, w01, w23);
          const float ws = readScaleAvx2<Fp16Scales>(w_scales, sb + b);
          for (std::size_t k = 0; k < tile; ++k) {
            const std::int8_t* xq = x_q_m4 + (m0 + k) * K + b * 64;
            const __m256i d = dotQ3(w01, w23, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq)),
                                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 32)));
            const std::int32_t dot = hsum256Epi32(d) - x_sums2[(m0 + k) * nb + b] * 2;
            acc[k] += static_cast<float>(dot) * (x_scales[(m0 + k) * nb + b] * ws);
          }
        }
        for (std::size_t k = 0; k < tile; ++k) writeOut(m0 + k, r, acc[k]);
      }
    }
  }
}

inline std::uint16_t quantizeVec128ToI8Avx2(const float* src, std::int8_t* dst) noexcept {
  const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  __m256 vmax = _mm256_setzero_ps();
  for (std::size_t i = 0; i < 128; i += 8) {
    vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(src + i), abs_mask));
  }
  __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
  m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
  m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
  const float mx = _mm_cvtss_f32(m4);
  const float scale = mx > 0.0f ? (mx / 127.0f) : 1.0f;
  std::uint16_t s16 = 0;
  f32ToF16VecAvx2(&scale, &s16, 1);
  const float eff_scale = fp16ToFp32Avx2Scalar(s16);
  const float inv = eff_scale > 0.0f ? (1.0f / eff_scale) : 0.0f;
  const __m256 vinv = _mm256_set1_ps(inv);
  const __m256 vmin = _mm256_set1_ps(-127.0f);
  const __m256 vmax_q = _mm256_set1_ps(127.0f);
  const __m256i perm_contig = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  for (std::size_t base = 0; base < 128; base += 32) {
    __m256i qi[4];
    for (int g = 0; g < 4; ++g) {
      __m256 v = _mm256_mul_ps(_mm256_loadu_ps(src + base + g * 8), vinv);
      v = _mm256_max_ps(vmin, _mm256_min_ps(vmax_q, v));
      v = _mm256_round_ps(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      qi[g] = _mm256_cvtps_epi32(v);
    }
    const __m256i packed = _mm256_packs_epi16(_mm256_packs_epi32(qi[0], qi[1]), _mm256_packs_epi32(qi[2], qi[3]));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + base), _mm256_permutevar8x32_epi32(packed, perm_contig));
  }
  return s16;
}

inline void gqaScanSegment128I8Avx2(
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
  for (std::size_t t = t_begin; t < t_end; ++t) {
    const std::int8_t* kt = k_head_base + t * 128;
    const float ks = scale * fp16ToFp32Avx2Scalar(k_scales[t]);
    const float vs = fp16ToFp32Avx2Scalar(v_scales[t]);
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
      scores[g] = hsum256Ps(_mm256_add_ps(s0, s1)) * ks;
    }
    const __m256 vscore = _mm256_load_ps(scores);
    const __m256 vm_new = _mm256_max_ps(vm, vscore);
    const __m256 valpha = fastExp256(_mm256_sub_ps(vm, vm_new));
    const __m256 vbeta = fastExp256(_mm256_sub_ps(vscore, vm_new));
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

void matmulQ3Block64RangeAvx2(
    const std::int8_t* x_q_m4, const float* x_scales, const std::int32_t* x_sums2,
    std::size_t M, std::size_t K, const std::uint8_t* w_q3, const void* w_scales, bool fp16_scales,
    const float* bias, std::size_t row_begin, std::size_t row_end,
    float* out, std::size_t out_stride, float accum_weight, bool accum) noexcept {
  if (fp16_scales) {
    matmulQ3Block64RangeAvx2Impl<true>(x_q_m4, x_scales, x_sums2, M, K, w_q3, w_scales, bias, row_begin, row_end, out, out_stride, accum_weight, accum);
  } else {
    matmulQ3Block64RangeAvx2Impl<false>(x_q_m4, x_scales, x_sums2, M, K, w_q3, w_scales, bias, row_begin, row_end, out, out_stride, accum_weight, accum);
  }
}

void ropeQkNormWriteKvI8Token128Avx2(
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
    ropeNormSingleHead128(qkv + h * 128, cos_row, sin_row, q_w, eps, q_out + h * 128, qk_norm_before_rope);
  }
  const float* k_in = qkv + q_dim;
  const float* v_in = qkv + q_dim + kv_dim;
  alignas(32) float k_tmp[128];
  for (std::size_t h = 0; h < num_kv_heads; ++h) {
    ropeNormSingleHead128(k_in + h * 128, cos_row, sin_row, k_w, eps, k_tmp, qk_norm_before_rope);
    const std::size_t scale_off = h * kv_head_stride + kv_wpos;
    const std::size_t cache_off = scale_off * 128;
    k_scale_base[scale_off] = quantizeVec128ToI8Avx2(k_tmp, k_cache_base + cache_off);
    v_scale_base[scale_off] = quantizeVec128ToI8Avx2(v_in + h * 128, v_cache_base + cache_off);
  }
}

void gqaAttentionGroupI8PrefixAvx2(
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
      gqaScanSegment128I8Avx2(q_buf, o_buf, vm, vl, prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, 0, prefix_len, num_q_in_group, scale);
    }
    if (suffix_len > 0 && suffix_k_head && suffix_v_head && suffix_k_scales && suffix_v_scales) {
      gqaScanSegment128I8Avx2(q_buf, o_buf, vm, vl, suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, 0, suffix_len, num_q_in_group, scale);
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
      const float ks = fp16ToFp32Avx2Scalar(ks_p[t]);
      const float vs = fp16ToFp32Avx2Scalar(vs_p[t]);
      for (std::size_t d = 0; d < head_dim; ++d) {
        kf[d] = static_cast<float>(kt[d]) * ks;
        vf[d] = static_cast<float>(vt[d]) * vs;
      }
      for (std::size_t g = 0; g < num_q_in_group; ++g) {
        const float score = dotF32Avx2(q_token + (qh_start + g) * head_dim, kf.data(), head_dim) * scale;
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

void gqaAttentionBatchGroupI8PrefixAvx2(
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
      gqaAttentionGroupI8PrefixAvx2(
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
        const float ks = scale * fp16ToFp32Avx2Scalar(ks_p[t]);
        const float vs = fp16ToFp32Avx2Scalar(vs_p[t]);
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
            scores[g] = hsum256Ps(_mm256_add_ps(s0, s1)) * ks;
          }
          const __m256 vscore = _mm256_load_ps(scores);
          const __m256 vm_new = _mm256_max_ps(vm[q], vscore);
          const __m256 valpha = fastExp256(_mm256_sub_ps(vm[q], vm_new));
          const __m256 vbeta = fastExp256(_mm256_sub_ps(vscore, vm_new));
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

void gqaAttentionSplitKI8PrefixAvx2(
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
      if (pos_begin < pe) gqaScanSegment128I8Avx2(q_buf, o_buf, vm, vl, prefix_k_head, prefix_k_scales, prefix_v_head, prefix_v_scales, pos_begin, pe, num_q_in_group, scale);
    }
    if (pos_end > prefix_len && suffix_k_head && suffix_v_head && suffix_k_scales && suffix_v_scales) {
      const std::size_t sb = pos_begin > prefix_len ? (pos_begin - prefix_len) : 0;
      const std::size_t se = std::min(suffix_len, pos_end - prefix_len);
      if (sb < se) gqaScanSegment128I8Avx2(q_buf, o_buf, vm, vl, suffix_k_head, suffix_k_scales, suffix_v_head, suffix_v_scales, sb, se, num_q_in_group, scale);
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
    const float ks = fp16ToFp32Avx2Scalar((is_pre ? prefix_k_scales : suffix_k_scales)[t]);
    const float vs = fp16ToFp32Avx2Scalar((is_pre ? prefix_v_scales : suffix_v_scales)[t]);
    for (std::size_t d = 0; d < head_dim; ++d) {
      kf[d] = static_cast<float>(kt[d]) * ks;
      vf[d] = static_cast<float>(vt[d]) * vs;
    }
    for (std::size_t g = 0; g < num_q_in_group; ++g) {
      const float score = dotF32Avx2(q_token + (qh_start + g) * head_dim, kf.data(), head_dim) * scale;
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

void computeRowSums16Mod4Avx2(
    const std::int8_t* x_q_m4,
    std::size_t M,
    std::size_t K,
    std::int32_t* out_sums16) noexcept {
  const std::size_t nb = K / 64;
  const __m256i ones = _mm256_set1_epi16(1);
  for (std::size_t m = 0; m < M; ++m) {
    const std::int8_t* xm = x_q_m4 + m * K;
    std::int32_t* dst = out_sums16 + m * nb * 4;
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
}

}  // namespace mtran::hy_mt3::ops::detail
