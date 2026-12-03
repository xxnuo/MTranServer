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
    float* v_out,
    bool qk_norm_before_rope = false) noexcept;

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
    bool qk_norm_before_rope = false) noexcept;

void swigluRowAvx2(
    const float* gate,
    const float* up,
    std::size_t inter,
    float* out) noexcept;

void swigluQuantizeBlock64EvenOddAvx2(
    const float* gate,
    const float* up,
    std::size_t inter,
    std::int8_t* x_q_eo,
    float* x_scales,
    std::int32_t* x_sums8) noexcept;

void swigluQuantizeBlock64Mod4Avx2(
    const float* gate,
    const float* up,
    std::size_t inter,
    std::int8_t* x_q_m4,
    float* x_scales,
    std::int32_t* x_sums2) noexcept;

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

void vecAccumScaledAvx2(float* dst, const float* src, float w, std::size_t n) noexcept;

void quantizeRowBlock64Mod4Avx2(
    const float* x,
    std::size_t H,
    std::int8_t* x_q_m4,
    float* x_scales,
    std::int32_t* x_sums2) noexcept;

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
    bool accum) noexcept;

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
    bool accum) noexcept;

void rmsNormRowAvx2(
    const float* x,
    const float* w,
    std::size_t H,
    float eps,
    float* out) noexcept;

void skipRmsNormRowAvx2(
    float* residual,
    const float* branch_out,
    const float* w,
    std::size_t H,
    float eps,
    float* normed_out) noexcept;

void skipRmsNormQuantizeBlock64EvenOddAvx2(
    float* residual,
    const float* branch_out,
    const float* w,
    std::size_t H,
    float eps,
    float* normed_out,
    std::int8_t* x_q_eo,
    float* x_scales,
    std::int32_t* x_sums8) noexcept;

void computeRowSums16Mod4Avx2(
    const std::int8_t* x_q_m4,
    std::size_t M,
    std::size_t K,
    std::int32_t* out_sums16) noexcept;

void f32ToF16VecAvx2(const float* src, std::uint16_t* dst, std::size_t n) noexcept;

void gqaAttentionGroupF16Avx2(
    const float* q_token,
    const std::uint16_t* k_head_base,
    const std::uint16_t* v_head_base,
    std::size_t valid_len,
    std::size_t num_q_in_group,
    std::size_t qh_start,
    std::size_t head_dim,
    float scale,
    float* attn_token) noexcept;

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
    float* attn_token) noexcept;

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
    float* const* attn_tokens) noexcept;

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
    float* partial_l) noexcept;

void skipRmsNormQuantizeBlock64Mod4Avx2(
    float* residual,
    const float* branch_out,
    const float* w,
    std::size_t H,
    float eps,
    float* normed_out,
    std::int8_t* x_q_m4,
    float* x_scales,
    std::int32_t* x_sums2) noexcept;

void matmulQ3Block64RangeAvx2(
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
    bool accum) noexcept;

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
    bool qk_norm_before_rope = false) noexcept;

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
    float* attn_token) noexcept;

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
    float* const* attn_tokens) noexcept;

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
    float* partial_l) noexcept;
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
    std::size_t out_stride) noexcept;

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
    bool accum) noexcept;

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
    bool accum) noexcept;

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
    std::size_t out_stride) noexcept;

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
    bool accum) noexcept;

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
    bool accum) noexcept;

void matmulQ3Block64RangeVnni(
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
    bool accum) noexcept;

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
    bool accum) noexcept;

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
    bool accum) noexcept;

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
    bool accum) noexcept;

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
    float* attn_token) noexcept;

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
    float* const* attn_tokens) noexcept;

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
    float* partial_l) noexcept;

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
    float* attn_token) noexcept;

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
    float* const* attn_tokens) noexcept;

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
    float* partial_l) noexcept;
#endif  // MTRAN_LLM_HAVE_VNNI

#if defined(MTRAN_LLM_HAVE_AVX512)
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
    bool qk_norm_before_rope = false) noexcept;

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
    bool qk_norm_before_rope = false) noexcept;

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
    bool qk_norm_before_rope = false) noexcept;

void swigluRowAvx512(
    const float* gate,
    const float* up,
    std::size_t inter,
    float* out) noexcept;

void swigluQuantizeBlock64EvenOddAvx512(
    const float* gate,
    const float* up,
    std::size_t inter,
    std::int8_t* x_q_eo,
    float* x_scales,
    std::int32_t* x_sums8) noexcept;

void swigluQuantizeBlock64Mod4Avx512(
    const float* gate,
    const float* up,
    std::size_t inter,
    std::int8_t* x_q_m4,
    float* x_scales,
    std::int32_t* x_sums2) noexcept;

void quantizeRowBlock64EvenOddAvx512(
    const float* x,
    std::size_t H,
    std::int8_t* x_q_eo,
    float* x_scales,
    std::int32_t* x_sums8) noexcept;

void quantizeRowBlock64Mod4Avx512(
    const float* x,
    std::size_t H,
    std::int8_t* x_q_m4,
    float* x_scales,
    std::int32_t* x_sums2) noexcept;

void rmsNormRowAvx512(
    const float* x,
    const float* w,
    std::size_t H,
    float eps,
    float* out) noexcept;

void skipRmsNormRowAvx512(
    float* residual,
    const float* branch_out,
    const float* w,
    std::size_t H,
    float eps,
    float* normed_out) noexcept;

void skipRmsNormQuantizeBlock64EvenOddAvx512(
    float* residual,
    const float* branch_out,
    const float* w,
    std::size_t H,
    float eps,
    float* normed_out,
    std::int8_t* x_q_eo,
    float* x_scales,
    std::int32_t* x_sums8) noexcept;

void skipRmsNormQuantizeBlock64Mod4Avx512(
    float* residual,
    const float* branch_out,
    const float* w,
    std::size_t H,
    float eps,
    float* normed_out,
    std::int8_t* x_q_m4,
    float* x_scales,
    std::int32_t* x_sums2) noexcept;

void f32ToF16VecAvx512(const float* src, std::uint16_t* dst, std::size_t n) noexcept;
float dotF32Avx512(const float* a, const float* b, std::size_t n) noexcept;
void vecAccumScaledAvx512(float* dst, const float* src, float w, std::size_t n) noexcept;

void moeExpertMatvecQ4Avx512(
    const float* x,
    const std::uint8_t* qdata,
    const float* scales,
    std::size_t rows,
    std::size_t cols,
    float* out) noexcept;

void moeExpertMatvecQ2Avx512(
    const float* x,
    const std::uint8_t* qdata,
    const float* scales,
    std::size_t rows,
    std::size_t cols,
    float* out) noexcept;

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
    std::size_t out_stride) noexcept;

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
    std::size_t out_stride) noexcept;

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
    std::size_t out_stride) noexcept;

void matmulQ4Block64RangeAvx512(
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
    bool accum) noexcept;

void matmulQ4N8K8RangeAvx512(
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
    bool accum) noexcept;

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
    bool accum) noexcept;

void matmulQ2Block64RangeAvx512(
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
    bool accum) noexcept;

void matmulQ2N8K16RangeAvx512(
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
    bool accum) noexcept;

void matmulQ2N16K16RangeAvx512(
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
    bool accum) noexcept;

void matmulQ3Block64RangeAvx512(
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
    bool accum) noexcept;

void matmulQ3N8K16RangeAvx512(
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
    bool accum) noexcept;

void matmulQ3N16K16RangeAvx512(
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
    bool accum) noexcept;

void matmulQ2G16RangeAvx512(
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
    bool accum) noexcept;

void matmulQ2G16N8K16RangeAvx512(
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
    bool accum) noexcept;

void matmulQ2G16N16K16RangeAvx512(
    const std::int8_t* x_q_m4,
    const float* x_scales,
    const std::int32_t* x_sums16,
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
    bool accum) noexcept;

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
    std::size_t out_stride) noexcept;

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
    float* attn_token) noexcept;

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
    float* const* attn_tokens) noexcept;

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
    float* partial_l) noexcept;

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
    float* attn_token) noexcept;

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
    float* const* attn_tokens) noexcept;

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
    float* partial_l) noexcept;
#endif  // MTRAN_LLM_HAVE_AVX512

#if defined(MTRAN_LLM_HAVE_ARM64) || defined(MTRAN_LLM_HAVE_ARM64_DOTPROD)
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
    bool qk_norm_before_rope = false) noexcept;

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
    bool qk_norm_before_rope = false) noexcept;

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
    bool qk_norm_before_rope = false) noexcept;

void swigluRowArm64(
    const float* gate,
    const float* up,
    std::size_t inter,
    float* out) noexcept;

void swigluQuantizeBlock64EvenOddArm64(
    const float* gate,
    const float* up,
    std::size_t inter,
    std::int8_t* x_q_eo,
    float* x_scales,
    std::int32_t* x_sums8) noexcept;

void swigluQuantizeBlock64Mod4Arm64(
    const float* gate,
    const float* up,
    std::size_t inter,
    std::int8_t* x_q_m4,
    float* x_scales,
    std::int32_t* x_sums2) noexcept;

void computeRowSums16Mod4Arm64(
    const std::int8_t* x_q_m4,
    std::size_t M,
    std::size_t K,
    std::int32_t* out_sums16) noexcept;

void quantizeRowBlock64EvenOddArm64(
    const float* x,
    std::size_t H,
    std::int8_t* x_q_eo,
    float* x_scales,
    std::int32_t* x_sums8) noexcept;

void quantizeRowBlock64Mod4Arm64(
    const float* x,
    std::size_t H,
    std::int8_t* x_q_m4,
    float* x_scales,
    std::int32_t* x_sums2) noexcept;

void rmsNormRowArm64(
    const float* x,
    const float* w,
    std::size_t H,
    float eps,
    float* out) noexcept;

void skipRmsNormRowArm64(
    float* residual,
    const float* branch_out,
    const float* w,
    std::size_t H,
    float eps,
    float* normed_out) noexcept;

void skipRmsNormQuantizeBlock64EvenOddArm64(
    float* residual,
    const float* branch_out,
    const float* w,
    std::size_t H,
    float eps,
    float* normed_out,
    std::int8_t* x_q_eo,
    float* x_scales,
    std::int32_t* x_sums8) noexcept;

void f32ToF16VecArm64(const float* src, std::uint16_t* dst, std::size_t n) noexcept;
float dotF32Arm64(const float* a, const float* b, std::size_t n) noexcept;
void vecAccumScaledArm64(float* dst, const float* src, float w, std::size_t n) noexcept;

void moeExpertMatvecQ4Arm64(
    const float* x,
    const std::uint8_t* qdata,
    const void* scales,
    bool fp16_scales,
    std::size_t rows,
    std::size_t cols,
    float* out) noexcept;

void moeExpertMatvecQ3Arm64(
    const float* x,
    const std::uint8_t* qdata,
    const void* scales,
    bool fp16_scales,
    std::size_t rows,
    std::size_t cols,
    float* out) noexcept;

void moeExpertMatvecQ2Arm64(
    const float* x,
    const std::uint8_t* qdata,
    const void* scales,
    bool fp16_scales,
    std::size_t rows,
    std::size_t cols,
    float* out) noexcept;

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
    std::size_t out_stride) noexcept;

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
    std::size_t out_stride) noexcept;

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
    bool accum) noexcept;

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
    bool accum) noexcept;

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
    bool accum) noexcept;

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
    bool accum) noexcept;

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
    bool accum) noexcept;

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
    bool accum) noexcept;

void moeExpertMatvecQ2G16Arm64(
    const float* x,
    const std::uint8_t* qdata,
    const void* scales,
    bool fp16_scales,
    std::size_t rows,
    std::size_t cols,
    float* out) noexcept;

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
    bool accum) noexcept;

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
    bool accum) noexcept;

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
    std::size_t out_stride) noexcept;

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
    float* attn_token) noexcept;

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
    float* const* attn_tokens) noexcept;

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
    float* partial_l) noexcept;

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
    float* attn_token) noexcept;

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
    float* const* attn_tokens) noexcept;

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
    float* partial_l) noexcept;
#endif  // MTRAN_LLM_HAVE_ARM64 || MTRAN_LLM_HAVE_ARM64_DOTPROD

#if defined(MTRAN_LLM_HAVE_ARM64_DOTPROD) || defined(MTRAN_LLM_HAVE_ARM64_I8MM)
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
    std::size_t out_stride) noexcept;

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
    std::size_t out_stride) noexcept;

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
    bool accum) noexcept;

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
    bool accum) noexcept;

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
    bool accum) noexcept;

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
    bool accum) noexcept;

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
    bool accum) noexcept;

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
    bool accum) noexcept;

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
    bool accum) noexcept;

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
    bool accum) noexcept;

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
    std::size_t out_stride) noexcept;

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
    float* attn_token) noexcept;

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
    float* const* attn_tokens) noexcept;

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
    float* partial_l) noexcept;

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
    float* attn_token) noexcept;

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
    float* const* attn_tokens) noexcept;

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
    float* partial_l) noexcept;
#endif  // MTRAN_LLM_HAVE_ARM64_DOTPROD || MTRAN_LLM_HAVE_ARM64_I8MM

#if defined(MTRAN_LLM_HAVE_ARM64_I8MM)
void lmHeadN8K8ScoreTileArm64I8mm(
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
    std::size_t out_stride) noexcept;

void matmulQ4Block64RangeArm64I8mm(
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
    bool accum) noexcept;

void matmulQ4N8K8RangeArm64I8mm(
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
    bool accum) noexcept;

void matmulQ3Block64RangeArm64I8mm(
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
    bool accum) noexcept;

void matmulQ3N8K16RangeArm64I8mm(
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
    bool accum) noexcept;

void matmulQ2Block64RangeArm64I8mm(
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
    bool accum) noexcept;

void matmulQ2N8K16RangeArm64I8mm(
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
    bool accum) noexcept;

void matmulQ2G16N8K16RangeArm64I8mm(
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
    bool accum) noexcept;

void matmulQ8N8K8RouterArm64I8mm(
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
    std::size_t out_stride) noexcept;
#endif  // MTRAN_LLM_HAVE_ARM64_I8MM

}  // namespace mtran::hy_mt3::ops::detail
