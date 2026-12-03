#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>
#include "../onnx-async/onnxruntime_c_api.h"

// Creates an OrtCustomOpDomain ("com.mtran") registering the Hy-MT3 LLM ops:
//   - HunyuanRoPEQKNorm
//   - SwiGLU
//   - ShortlistLmHeadQ4
//   - MmapMoE
// Caller owns the returned domain and releases it after all consuming sessions.
OrtCustomOpDomain* createLlmDomain(const OrtApi* api);

// Registers the 4 Hy-MT3 LLM ops onto an existing "com.mtran" OrtCustomOpDomain.
OrtStatus* addLlmOpsToDomain(const OrtApi* api, OrtCustomOpDomain* domain);

// Returns the active SIMD backend for Hy-MT3 LLM ops:
// "avx512vnni", "avxvnni", "avx2", "neon", or "scalar".
// Safe to call from baseline code before any ISA-specific TU is entered.
const char* llmBackend() noexcept;

#define MTRAN_LLM_HAS_Q3_OPS 1
#define MTRAN_LLM_HAS_Q2_G16_OPS 1
#define MTRAN_LLM_HAS_ROW_SUMS16_MOD4 1
#define MTRAN_LLM_HAS_N16_OPS 1
#define MTRAN_LLM_HAS_INT8_KV_OPS 1
#define MTRAN_LLM_HAS_HW_HELPERS 1

namespace mtran::hy_mt3::ops {

bool hasAvxVnni() noexcept;
bool hasAvx512Vnni() noexcept;
bool hasAvx512Vbmi() noexcept;
bool hasFastInt8Matmul() noexcept;
bool hasFastN16Matmul() noexcept;
int detectPcoreCount() noexcept;
void applyPcoreQos() noexcept;

struct ParallelInvoker {
  void* ctx = nullptr;
  void (*run)(void* ctx, std::size_t total, void (*fn)(void* usr, std::size_t idx), void* usr) = nullptr;

  template <typename Fn>
  void parallelFor(std::size_t total, Fn&& fn) const {
    if (total == 0) return;
    if (!run || total == 1) {
      for (std::size_t i = 0; i < total; ++i) fn(i);
      return;
    }
    using FnType = std::remove_reference_t<Fn>;
    struct Adapter {
      FnType* f;
      static void call(void* usr, std::size_t idx) {
        (*static_cast<Adapter*>(usr)->f)(idx);
      }
    } adapter{&fn};
    run(ctx, total, &Adapter::call, &adapter);
  }
};

// 4096-byte binary header for MTMOE001 mapped MoE expert archives.
struct MoeHeader {
  char magic[8];
  std::uint32_t version;
  std::uint32_t numLayers;
  std::uint32_t firstMoELayer;
  std::uint32_t numExperts;
  std::uint32_t topK;
  std::uint32_t hiddenSize;
  std::uint32_t moeInterSize;
  std::uint32_t bits;
  std::uint32_t blockSize;
  float routeScale;
  std::uint32_t flags;
  std::uint8_t reserved[12];
  std::uint64_t layerOffsets[504];
};
static_assert(sizeof(MoeHeader) == 4096, "MoeHeader must be exactly 4096 bytes");

class MmapMoeArchive {
 public:
  MmapMoeArchive() = default;
  ~MmapMoeArchive();
  MmapMoeArchive(const MmapMoeArchive&) = delete;
  MmapMoeArchive& operator=(const MmapMoeArchive&) = delete;

  static std::shared_ptr<MmapMoeArchive> open(const std::string& path);

  const MoeHeader& header() const noexcept { return header_; }
  const std::uint8_t* base() const noexcept { return data_; }
  std::size_t fileSize() const noexcept { return size_; }
  std::size_t expertStride() const noexcept { return expert_stride_; }
  std::size_t gateBytes() const noexcept { return gate_bytes_; }
  std::size_t upBytes() const noexcept { return up_bytes_; }
  std::size_t downBytes() const noexcept { return down_bytes_; }
  std::size_t gateQBytes() const noexcept { return gate_q_bytes_; }
  std::size_t upQBytes() const noexcept { return up_q_bytes_; }
  std::size_t downQBytes() const noexcept { return down_q_bytes_; }
  bool isFp16Scales() const noexcept { return (header_.flags & 1u) != 0; }
  bool isFusedGateUp() const noexcept { return (header_.flags & 2u) != 0; }
  bool isGroup16Scales() const noexcept { return (header_.flags & 4u) != 0 && header_.bits == 2; }

  void adviseLayerDontNeed(std::size_t layer_idx) const noexcept;
  void recordLayerAccess(std::size_t layer_idx, std::size_t mem_limit_mb) const;

 private:
  MoeHeader header_{};
  const std::uint8_t* data_ = nullptr;
  std::size_t size_ = 0;
  std::size_t expert_stride_ = 0;
  std::size_t gate_q_bytes_ = 0;
  std::size_t gate_bytes_ = 0;
  std::size_t up_q_bytes_ = 0;
  std::size_t up_bytes_ = 0;
  std::size_t down_q_bytes_ = 0;
  std::size_t down_bytes_ = 0;
  std::size_t layer_bytes_ = 0;

#ifdef _WIN32
  void* file_handle_ = nullptr;
  void* map_handle_ = nullptr;
#else
  int fd_ = -1;
#endif

  mutable std::mutex lru_mutex_;
  mutable std::vector<std::size_t> active_layers_;
};

class MmapMoeManager {
 public:
  static MmapMoeManager& instance();
  std::shared_ptr<MmapMoeArchive> get(const std::string& path);

 private:
  MmapMoeManager() = default;
  std::mutex mutex_;
  std::unordered_map<std::string, std::weak_ptr<MmapMoeArchive>> cache_;
};

// Pure kernel entrypoints (also used directly by standalone C++ tests).
void hunyuanRopeQkNorm(
    const float* qkv,
    const std::int64_t* pos_ids,
    const float* cos_cache,
    const float* sin_cache,
    std::size_t max_pos,
    const float* q_norm_weight,
    const float* k_norm_weight,
    std::size_t B,
    std::size_t S,
    std::size_t num_q_heads,
    std::size_t num_kv_heads,
    std::size_t head_dim,
    float eps,
    float* q_out,
    float* k_out,
    float* v_out,
    const ParallelInvoker& par = {},
    bool qk_norm_before_rope = false);

void swiglu(
    const float* gate_up,
    std::size_t rows,
    std::size_t inter,
    float* out,
    const ParallelInvoker& par = {});

void shortlistLmHeadQ4(
    const float* final_hidden,
    const std::uint8_t* lm_q4,
    const float* lm_scales,
    std::size_t B,
    std::size_t S,
    std::size_t H,
    std::size_t V,
    const std::int32_t* shortlist_ids,
    std::size_t N_short,
    const std::int32_t* penalized_ids,
    std::size_t N_pen,
    const std::int64_t* input_ids,
    float repetition_penalty,
    std::int64_t* next_tokens,
    const ParallelInvoker& par = {});

void mmapMoeForward(
    const MmapMoeArchive& archive,
    std::size_t layer_idx,
    std::size_t top_k,
    float route_scale,
    const float* hidden,
    std::size_t B,
    std::size_t S,
    const float* router_weight,
    const float* expert_bias,
    float* out,
    std::size_t mem_limit_mb = 0,
    const ParallelInvoker& par = {});

// Direct CPU engine shared quantized/SIMD kernel primitives.
void quantizeRowBlock64EvenOdd(
    const float* x,
    std::size_t H,
    std::int8_t* x_q_eo,
    float* x_scales,
    std::int32_t* x_sums8) noexcept;

void quantizeRowBlock64Mod4(
    const float* x,
    std::size_t H,
    std::int8_t* x_q_m4,
    float* x_scales,
    std::int32_t* x_sums2) noexcept;

void matmulQ4Block64Range(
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
    float accum_weight = 1.0f,
    bool accum = false) noexcept;

void matmulQ2Block64Range(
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
    float accum_weight = 1.0f,
    bool accum = false) noexcept;

void rmsNormRow(
    const float* x,
    const float* w,
    std::size_t H,
    float eps,
    float* out) noexcept;

void skipRmsNormRow(
    float* residual,
    const float* branch_out,
    const float* w,
    std::size_t H,
    float eps,
    float* normed_out) noexcept;

void f32ToF16Vec(const float* src, std::uint16_t* dst, std::size_t n) noexcept;

void gqaAttentionGroupF16(
    const float* q_token,
    const std::uint16_t* k_head_base,
    const std::uint16_t* v_head_base,
    std::size_t valid_len,
    std::size_t num_q_in_group,
    std::size_t qh_start,
    std::size_t head_dim,
    float scale,
    float* attn_token) noexcept;

void lmHeadExactScoreTopK(
    const float* x_fp32,
    const std::uint8_t* lm_q4,
    const float* lm_scales,
    std::size_t H,
    const std::int32_t* shortlist_ids,
    const std::size_t* cand_indices,
    std::size_t keep,
    const std::uint64_t* pen_bits,
    bool do_rep,
    float rep_penalty,
    std::int64_t& out_best_vocab) noexcept;

void shortlistLmHeadQ4Quantized(
    const float* const* row_fp32,
    const std::int8_t* const* row_q_eo,
    const float* const* row_scales,
    const std::int32_t* const* row_sums8,
    const std::uint64_t* const* row_pen_bits,
    const std::int32_t* const* row_extra_pen,
    const std::size_t* row_extra_pen_count,
    std::size_t num_rows,
    const std::uint8_t* lm_q4,
    const float* lm_scales,
    std::size_t H,
    std::size_t V,
    const std::int32_t* shortlist_ids,
    std::size_t N_short,
    float repetition_penalty,
    std::int32_t* out_next_tokens,
    const ParallelInvoker& par = {},
    const std::int32_t* target_draft_ids = nullptr,
    float* out_max_logits = nullptr,
    float* out_target_logits = nullptr,
    float* out_max_probs = nullptr);

void packQ4Block64ToN8K8Eo(
    const std::uint8_t* w_q4,
    const void* w_scales,
    bool fp16_scales,
    std::size_t N,
    std::size_t K,
    std::vector<std::uint8_t>& out_q4,
    std::vector<std::uint16_t>& out_scales_f16);

void packQ4ShortlistToN8K8Eo(
    const std::uint8_t* w_q4,
    const float* w_scales,
    const std::int32_t* shortlist_ids,
    std::size_t count,
    std::size_t K,
    std::vector<std::uint8_t>& out_q4,
    std::vector<std::uint16_t>& out_scales_f16);

void matmulQ4N8K8Range(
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
    float accum_weight = 1.0f,
    bool accum = false) noexcept;

void quantizeRouterQ8N8K8(
    const float* router_w,
    std::size_t E,
    std::size_t H,
    std::vector<std::int8_t>& out_q8,
    std::vector<float>& out_scales_t,
    std::vector<std::int32_t>& out_sum128_t);

void matmulQ8N8K8RouterRange(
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

void shortlistLmHeadN8K8Quantized(
    const float* const* row_fp32,
    const std::int8_t* const* row_q_eo,
    const float* const* row_scales,
    const std::int32_t* const* row_sums8,
    const std::uint64_t* const* row_pen_bits,
    const std::int32_t* const* row_extra_pen,
    const std::size_t* row_extra_pen_count,
    std::size_t num_rows,
    const std::uint8_t* lm_q4,
    const float* lm_scales,
    const std::uint8_t* w_n8k8,
    const std::uint16_t* w_scales_t,
    std::size_t H,
    std::size_t V,
    const std::int32_t* shortlist_ids,
    std::size_t N_short,
    float repetition_penalty,
    std::int32_t* out_next_tokens,
    const ParallelInvoker& par = {},
    const std::int32_t* target_draft_ids = nullptr,
    float* out_max_logits = nullptr,
    float* out_target_logits = nullptr,
    float* out_max_probs = nullptr);

void skipRmsNormQuantizeBlock64EvenOdd(
    float* residual,
    const float* branch_out,
    const float* w,
    std::size_t H,
    float eps,
    float* normed_out,
    std::int8_t* x_q_eo,
    float* x_scales,
    std::int32_t* x_sums8) noexcept;

void swigluQuantizeBlock64EvenOdd(
    const float* gate,
    const float* up,
    std::size_t inter,
    std::int8_t* x_q_eo,
    float* x_scales,
    std::int32_t* x_sums8) noexcept;

void swigluQuantizeBlock64Mod4(
    const float* gate,
    const float* up,
    std::size_t inter,
    std::int8_t* x_q_m4,
    float* x_scales,
    std::int32_t* x_sums2) noexcept;

void packQ2Block64ToN8K16(
    const std::uint8_t* w_q2,
    const void* w_scales,
    bool fp16_scales,
    std::size_t N,
    std::size_t K,
    std::vector<std::uint8_t>& out_q2,
    std::vector<std::uint16_t>& out_scales_f16);

void matmulQ2N8K16Range(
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
    float accum_weight = 1.0f,
    bool accum = false) noexcept;

void ropeQkNormWriteKvF16(
    const float* qkv,
    const std::int64_t* pos_ids,
    const float* cos_cache,
    const float* sin_cache,
    std::size_t max_pos,
    const float* q_norm_weight,
    const float* k_norm_weight,
    std::size_t M,
    std::size_t num_q_heads,
    std::size_t num_kv_heads,
    std::size_t head_dim,
    float eps,
    float* q_out,
    std::uint16_t* const* k_cache_ptrs,
    std::uint16_t* const* v_cache_ptrs,
    std::size_t kv_head_stride,
    const std::size_t* kv_write_pos,
    const ParallelInvoker& par = {},
    bool qk_norm_before_rope = false);

void gqaAttentionGroupF16Prefix(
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

void gqaAttentionBatchGroupF16Prefix(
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

void gqaAttentionSplitKF16Prefix(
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

void gqaAttentionMergeSplitsF16(
    const float* partial_o,
    const float* partial_m,
    const float* partial_l,
    std::size_t num_splits,
    std::size_t num_q_in_group,
    std::size_t qh_start,
    std::size_t head_dim,
    float* attn_token) noexcept;

void vecAccumScaled(float* dst, const float* src, float w, std::size_t n) noexcept;

// Q3_Block64 + N8K16 + N16K8 / N16K16 kernels.
void skipRmsNormQuantizeBlock64Mod4(
    float* residual,
    const float* branch_out,
    const float* w,
    std::size_t H,
    float eps,
    float* normed_out,
    std::int8_t* x_q_m4,
    float* x_scales,
    std::int32_t* x_sums2) noexcept;

void matmulQ3Block64Range(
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
    float accum_weight = 1.0f,
    bool accum = false) noexcept;

void packQ3Block64ToN8K16(
    const std::uint8_t* w_q3,
    const void* w_scales,
    bool fp16_scales,
    std::size_t N,
    std::size_t K,
    std::vector<std::uint8_t>& out_q3,
    std::vector<std::uint16_t>& out_scales_f16);

void matmulQ3N8K16Range(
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
    float accum_weight = 1.0f,
    bool accum = false) noexcept;

void packQ4Block64ToN16K8Eo(
    const std::uint8_t* w_q4,
    const void* w_scales,
    bool fp16_scales,
    std::size_t N,
    std::size_t K,
    std::vector<std::uint8_t>& out_q4,
    std::vector<std::uint16_t>& out_scales_f16);

void packQ4ShortlistToN16K8Eo(
    const std::uint8_t* w_q4,
    const float* w_scales,
    const std::int32_t* shortlist_ids,
    std::size_t count,
    std::size_t K,
    std::vector<std::uint8_t>& out_q4,
    std::vector<std::uint16_t>& out_scales_f16);

void matmulQ4N16K8Range(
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
    float accum_weight = 1.0f,
    bool accum = false) noexcept;

void shortlistLmHeadN16K8Quantized(
    const float* const* row_fp32,
    const std::int8_t* const* row_q_eo,
    const float* const* row_scales,
    const std::int32_t* const* row_sums8,
    const std::uint64_t* const* row_pen_bits,
    const std::int32_t* const* row_extra_pen,
    const std::size_t* row_extra_pen_count,
    std::size_t num_rows,
    const std::uint8_t* lm_q4,
    const float* lm_scales,
    const std::uint8_t* w_n16k8,
    const std::uint16_t* w_scales_t,
    std::size_t H,
    std::size_t V,
    const std::int32_t* shortlist_ids,
    std::size_t N_short,
    float repetition_penalty,
    std::int32_t* out_next_tokens,
    const ParallelInvoker& par = {},
    const std::int32_t* target_draft_ids = nullptr,
    float* out_max_logits = nullptr,
    float* out_target_logits = nullptr,
    float* out_max_probs = nullptr);

void packQ2Block64ToN16K16(
    const std::uint8_t* w_q2,
    const void* w_scales,
    bool fp16_scales,
    std::size_t N,
    std::size_t K,
    std::vector<std::uint8_t>& out_q2,
    std::vector<std::uint16_t>& out_scales_f16);

void matmulQ2N16K16Range(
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
    float accum_weight = 1.0f,
    bool accum = false) noexcept;

void packQ3Block64ToN16K16(
    const std::uint8_t* w_q3,
    const void* w_scales,
    bool fp16_scales,
    std::size_t N,
    std::size_t K,
    std::vector<std::uint8_t>& out_q3,
    std::vector<std::uint16_t>& out_scales_f16);

void matmulQ3N16K16Range(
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
    float accum_weight = 1.0f,
    bool accum = false) noexcept;

// Q2_G16 (20B/64 weights = 16B Mod4 lo2 + 4B signed int8_t sub[4] in [-63..+63], zp=2) + N8K16/N16K16 (160B/320B).
void computeRowSums16Mod4(
    const std::int8_t* x_q_m4,
    std::size_t M,
    std::size_t K,
    std::int32_t* out_sums16) noexcept;

void matmulQ2G16Range(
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
    float accum_weight = 1.0f,
    bool accum = false) noexcept;

void packQ2G16ToN8K16(
    const std::uint8_t* w_q2_g16,
    const void* w_scales,
    bool fp16_scales,
    std::size_t N,
    std::size_t K,
    std::vector<std::uint8_t>& out_q2_g16,
    std::vector<std::uint16_t>& out_scales_f16);

void matmulQ2G16N8K16Range(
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
    float accum_weight = 1.0f,
    bool accum = false) noexcept;

void packQ2G16ToN16K16(
    const std::uint8_t* w_q2_g16,
    const void* w_scales,
    bool fp16_scales,
    std::size_t N,
    std::size_t K,
    std::vector<std::uint8_t>& out_q2_g16,
    std::vector<std::uint16_t>& out_scales_f16);

void matmulQ2G16N16K16Range(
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
    float accum_weight = 1.0f,
    bool accum = false) noexcept;

// INT8 symmetric per-(kv_head, pos) KV cache kernels.
void ropeQkNormWriteKvI8(
    const float* qkv,
    const std::int64_t* pos_ids,
    const float* cos_cache,
    const float* sin_cache,
    std::size_t max_pos,
    const float* q_norm_weight,
    const float* k_norm_weight,
    std::size_t M,
    std::size_t num_q_heads,
    std::size_t num_kv_heads,
    std::size_t head_dim,
    float eps,
    float* q_out,
    std::int8_t* const* k_cache_ptrs,
    std::uint16_t* const* k_scale_ptrs,
    std::int8_t* const* v_cache_ptrs,
    std::uint16_t* const* v_scale_ptrs,
    std::size_t kv_head_stride,
    const std::size_t* kv_write_pos,
    const ParallelInvoker& par = {},
    bool qk_norm_before_rope = false);

void gqaAttentionGroupI8Prefix(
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

void gqaAttentionBatchGroupI8Prefix(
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

void gqaAttentionSplitKI8Prefix(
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

}  // namespace mtran::hy_mt3::ops
