#pragma once

#include <cstddef>
#include <cstdint>

namespace mtran::hy_mt3::ops::detail {

#if defined(MTRAN_LLM_HAVE_AVX2)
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
    float* v_out) noexcept;

void swigluRowAvx2(
    const float* gate,
    const float* up,
    std::size_t inter,
    float* out) noexcept;

void quantizeRowBlock64EvenOddAvx2(
    const float* x,
    std::size_t H,
    std::int8_t* x_q_eo,
    float* x_scales,
    std::int32_t* x_sums8) noexcept;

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
    std::size_t out_stride) noexcept;

void moeExpertMatvecQ4Avx2(
    const float* x,
    const std::uint8_t* qdata,
    const float* scales,
    std::size_t rows,
    std::size_t cols,
    float* out) noexcept;

void moeExpertMatvecQ2Avx2(
    const float* x,
    const std::uint8_t* qdata,
    const float* scales,
    std::size_t rows,
    std::size_t cols,
    float* out) noexcept;

void moeExpertMatvecQ4AccumAvx2(
    const float* x,
    const std::uint8_t* qdata,
    const float* scales,
    std::size_t rows,
    std::size_t cols,
    float weight,
    float* out) noexcept;

void moeExpertMatvecQ2AccumAvx2(
    const float* x,
    const std::uint8_t* qdata,
    const float* scales,
    std::size_t rows,
    std::size_t cols,
    float weight,
    float* out) noexcept;

float dotF32Avx2(const float* a, const float* b, std::size_t n) noexcept;
#endif  // MTRAN_LLM_HAVE_AVX2

#if defined(MTRAN_LLM_HAVE_VNNI)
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
    std::size_t out_stride) noexcept;
#endif  // MTRAN_LLM_HAVE_VNNI

}  // namespace mtran::hy_mt3::ops::detail
