#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "gpu_protocol.h"
#include "llm_ops.h"
#include "llm_session.h"

namespace mtran::hy_mt3 {

class SpinBarrierPool;

class HugeBuffer {
 public:
  HugeBuffer() = default;
  ~HugeBuffer() noexcept { reset(); }
  HugeBuffer(const HugeBuffer&) = delete;
  HugeBuffer& operator=(const HugeBuffer&) = delete;
  HugeBuffer(HugeBuffer&& other) noexcept
      : ptr_(other.ptr_), size_(other.size_), is_mmap_(other.is_mmap_) {
    other.ptr_ = nullptr;
    other.size_ = 0;
    other.is_mmap_ = false;
  }
  HugeBuffer& operator=(HugeBuffer&& other) noexcept {
    if (this != &other) {
      reset();
      ptr_ = other.ptr_;
      size_ = other.size_;
      is_mmap_ = other.is_mmap_;
      other.ptr_ = nullptr;
      other.size_ = 0;
      other.is_mmap_ = false;
    }
    return *this;
  }

  void allocate(std::size_t bytes, bool hugepage = true);
  void reset() noexcept;

  std::uint8_t* data() noexcept { return ptr_; }
  const std::uint8_t* data() const noexcept { return ptr_; }
  std::size_t size() const noexcept { return size_; }

 private:
  std::uint8_t* ptr_ = nullptr;
  std::size_t size_ = 0;
  bool is_mmap_ = false;
};

class DirectCpuLlmEngine {
 public:
  DirectCpuLlmEngine();
  ~DirectCpuLlmEngine() noexcept;
  DirectCpuLlmEngine(const DirectCpuLlmEngine&) = delete;
  DirectCpuLlmEngine& operator=(const DirectCpuLlmEngine&) = delete;

  static bool canUseDirect(const std::string& modelPath, const std::string& provider) noexcept;

  void init(const std::string& modelPath, const LlmSessionOptions& options);
  LlmTranslateResult translate(const LlmTranslateRequest& req);
  LlmBatchTranslateResult translateBatch(const LlmBatchTranslateRequest& req);
  void close() noexcept;

  std::size_t numLayers() const noexcept { return static_cast<std::size_t>(cfg_.numHiddenLayers); }
  std::size_t numKvHeads() const noexcept { return static_cast<std::size_t>(cfg_.numKeyValueHeads); }
  std::size_t headDim() const noexcept { return static_cast<std::size_t>(cfg_.headDim); }
  std::size_t kvCapacity() const noexcept { return kv_seq_cap_; }
  int intraOpThreads() const noexcept { return intra_op_threads_; }
  const std::string& activeProvider() const noexcept { return active_provider_; }

 private:
  enum class QuantKind : std::uint8_t { Q4 = 4, Q3 = 3, Q2 = 2, Q2G16 = 22 };
  enum class PackLayout : std::uint8_t { Raw = 0, N8 = 1, N16 = 2 };

  struct MatrixWeight {
    QuantKind kind = QuantKind::Q4;
    PackLayout layout = PackLayout::Raw;
    const std::uint8_t* raw_q = nullptr;
    const void* raw_s = nullptr;
    bool raw_fp16_s = false;
    const std::uint8_t* packed_q = nullptr;
    const std::uint16_t* packed_s16 = nullptr;
    std::size_t rows = 0;
    std::size_t cols = 0;
  };

  struct CpuLayer {
    const float* ln1 = nullptr;
    const float* ln2 = nullptr;
    const float* qn = nullptr;
    const float* kn = nullptr;
    MatrixWeight qkv;
    const float* qkv_bias = nullptr;
    MatrixWeight o;
    MatrixWeight gu;
    MatrixWeight d;
    int inter = 0;
    bool is_moe = false;
    const float* router_w = nullptr;
    const float* router_bias = nullptr;

    // Q8 N8K8 quantized MoE router weights.
    std::vector<std::int8_t> router_q8;
    std::vector<float> router_s;
    std::vector<std::int32_t> router_sum128;
  };

  struct PrefixEntry {
    std::uint64_t hash = 0;
    std::vector<std::int32_t> prefixIds;
    bool is_int8 = false;
    std::vector<std::vector<std::uint16_t>> keys_f16;
    std::vector<std::vector<std::uint16_t>> values_f16;
    std::vector<std::vector<std::int8_t>> keys_i8;
    std::vector<std::vector<std::int8_t>> values_i8;
    std::vector<std::vector<std::uint16_t>> key_scales;
    std::vector<std::vector<std::uint16_t>> value_scales;
  };

  struct SlotKvCache {
    HugeBuffer arena;
    std::vector<std::uint16_t*> k_f16;
    std::vector<std::uint16_t*> v_f16;
    std::vector<std::int8_t*> k_i8;
    std::vector<std::int8_t*> v_i8;
    std::vector<std::uint16_t*> k_s16;
    std::vector<std::uint16_t*> v_s16;
  };

  struct LmShortlistEntry {
    std::uint64_t hash = 0;
    bool is_n16 = false;
    std::vector<std::int32_t> shortlistIds;
    HugeBuffer w_packed_buf;
    std::vector<std::uint16_t> w_scales_f16;
  };

  struct RouteEntry {
    std::size_t token = 0;
    float weight = 0.0f;
  };

  struct TokenPartialRef {
    std::size_t partial_idx = 0;
    float weight = 0.0f;
  };

  struct MoeThreadScratch {
    std::vector<std::int8_t> ex_q;
    std::vector<float> ex_s;
    std::vector<std::int32_t> ex_sum;
    std::vector<std::int32_t> ex_sum16;
    std::vector<float> e_gu;
    std::vector<float> e_act;
    std::vector<std::int8_t> ea_q;
    std::vector<float> ea_s;
    std::vector<std::int32_t> ea_sum;
    std::vector<std::int32_t> ea_sum16;
  };

  struct EarlyExitLens {
    std::uint32_t layer_k = 0;
    std::uint32_t hidden_size = 0;
    std::vector<std::uint16_t> proj_f16;
    std::vector<float> norm_w;
    bool loaded() const noexcept {
      return layer_k > 0 && hidden_size > 0 &&
             proj_f16.size() == static_cast<std::size_t>(hidden_size) * hidden_size &&
             norm_w.size() == static_cast<std::size_t>(hidden_size);
    }
  };

  struct SlotAttnGroup {
    std::size_t slot = 0;
    std::vector<const float*> q_ptrs;
    std::vector<float*> attn_ptrs;
    std::vector<std::size_t> valid_suf_lens;
    std::size_t max_suf_len = 0;
  };

  struct EngineScratch {
    std::size_t scratch_m = 0;
    HugeBuffer main_arena;
    float* hidden = nullptr;
    float* normed = nullptr;
    float* qkv = nullptr;
    float* q = nullptr;
    float* attn = nullptr;
    float* branch = nullptr;
    float* gu = nullptr;
    std::vector<std::int8_t> xq_eo;
    std::vector<float> xs_eo;
    std::vector<std::int32_t> xsum8;
    std::vector<std::int8_t> xq_m4;
    std::vector<float> xs_m4;
    std::vector<std::int32_t> xsum2;
    std::vector<std::int8_t> moe_xq;
    std::vector<float> moe_xs;
    std::vector<std::int32_t> moe_xsum;
    std::vector<std::int32_t> moe_xsum16;

    std::vector<float> router_logits;
    std::vector<std::size_t> tok_route_exp;
    std::vector<float> tok_route_w;
    std::vector<std::size_t> tok_route_k;
    std::vector<std::size_t> expert_counts;
    std::vector<std::size_t> expert_offsets;
    std::vector<RouteEntry> moe_entries;
    std::vector<std::size_t> active_experts;
    std::vector<std::size_t> expert_partial_offsets;
    std::vector<float> moe_partials;
    std::vector<TokenPartialRef> tok_partial_refs;
    std::vector<std::size_t> tok_partial_offsets;
    std::vector<MoeThreadScratch> moe_thread_scratch;
    std::vector<float> moe_split_gu;
    std::vector<std::int8_t> moe_split_aq;
    std::vector<float> moe_split_as;
    std::vector<std::int32_t> moe_split_asum;
    std::vector<std::int32_t> moe_split_asum16;

    std::vector<float> splitk_o;
    std::vector<float> splitk_m;
    std::vector<float> splitk_l;
    std::vector<std::size_t> local_wpos;
    std::vector<std::uint16_t*> k_ptrs_f16;
    std::vector<std::uint16_t*> v_ptrs_f16;
    std::vector<std::int8_t*> k_ptrs_i8;
    std::vector<std::int8_t*> v_ptrs_i8;
    std::vector<std::uint16_t*> k_scale_ptrs;
    std::vector<std::uint16_t*> v_scale_ptrs;
    std::vector<std::size_t> slot_group_map;
    std::vector<SlotAttnGroup> slot_attn_groups;
    std::vector<std::size_t> moe_cursor;
    std::vector<std::size_t> moe_tok_cur;

    // Reusable LM-head scratch.
    std::vector<const float*> lm_row_fp32;
    std::vector<const std::int8_t*> lm_row_q;
    std::vector<const float*> lm_row_s;
    std::vector<const std::int32_t*> lm_row_sum;
    std::vector<const std::uint64_t*> lm_row_pen;
    std::vector<const std::int32_t*> lm_row_extra;
    std::vector<std::size_t> lm_row_extra_cnt;
    std::vector<std::int32_t> lm_row_drafts;
    std::vector<std::int32_t> lm_grp_out;
    std::vector<float> lm_grp_max;
    std::vector<float> lm_grp_tgt;
    std::vector<float> lm_grp_prob;
  };

  struct ProfileStats {
    double emb_ms = 0;
    double qkv_ms = 0;
    double rope_ms = 0;
    double gqa_ms = 0;
    double q_attn_ms = 0;
    double o_ms = 0;
    double ln2_ms = 0;
    double gu_ms = 0;
    double swiglu_ms = 0;
    double d_ms = 0;
    double moe_ms = 0;
    double post_ln_ms = 0;
    double lm_pack_ms = 0;
    double lm_head_ms = 0;
    double fwd_total_ms = 0;
    std::size_t fwd_calls = 0;
    std::size_t total_tokens = 0;
    void reset() noexcept { *this = ProfileStats{}; }
  };

  void ensureKvSlotsAndSeq(std::size_t num_slots, std::size_t needed_seq_len);
  void ensureTokenScratch(EngineScratch& sc, std::size_t M);
  std::shared_ptr<const PrefixEntry> lookupPrefix(const std::vector<std::int32_t>& prefixIds, std::uint64_t hash);
  void insertPrefix(std::shared_ptr<const PrefixEntry> entry);
  std::shared_ptr<const PrefixEntry> capturePrefixFromSlot(
      std::size_t slot,
      const std::vector<std::int32_t>& prefixIds,
      std::uint64_t hash) const;
  std::shared_ptr<const LmShortlistEntry> findCachedShortlist(
      const std::int32_t* shortlist_ids,
      std::size_t N_short,
      std::uint64_t hash);
  std::shared_ptr<const LmShortlistEntry> getOrPackShortlist(
      SpinBarrierPool* pool,
      const std::int32_t* shortlist_ids,
      std::size_t N_short,
      std::uint64_t hash);

  void runShortlistLmHead(
      SpinBarrierPool* pool,
      EngineScratch& sc,
      const std::size_t* tidx_list,
      const std::uint64_t* const* lm_pen_bits,
      const std::int32_t* const* lm_extra_pen,
      const std::size_t* lm_extra_pen_count,
      const std::int32_t* const* lm_shortlists,
      const std::size_t* lm_shortlist_lens,
      const std::uint64_t* lm_shortlist_hashes,
      const std::int32_t* lm_target_drafts,
      std::size_t num_lm,
      std::size_t screen_limit,
      bool skip_pack_on_miss,
      float rep_penalty,
      bool has_moe,
      std::int32_t* out_next_tokens,
      float* out_max_logits,
      float* out_target_logits,
      float* out_max_probs);

  void refineLmHeadTailRows(
      SpinBarrierPool* pool,
      EngineScratch& sc,
      const std::size_t* tidx_list,
      const std::uint64_t* const* row_pen_bits,
      const std::int32_t* const* row_extra_pen,
      const std::size_t* row_extra_pen_count,
      const std::int32_t* const* tail_shortlists,
      const std::size_t* tail_lens,
      std::size_t num_rows,
      float rep_penalty,
      bool has_moe,
      std::int32_t* io_best_tokens,
      float* io_best_logits,
      float* io_max_probs);

  void screenWithEarlyExitLens(
      SpinBarrierPool* pool,
      EngineScratch& sc,
      const std::size_t* lm_token_indices,
      const std::uint64_t* const* lm_pen_bits,
      const std::int32_t* const* lm_extra_pen,
      const std::size_t* lm_extra_pen_count,
      const std::int32_t* const* lm_shortlists,
      const std::size_t* lm_shortlist_lens,
      const std::uint64_t* lm_shortlist_hashes,
      const std::int32_t* lm_target_drafts,
      std::size_t num_lm,
      std::size_t screen_limit,
      float rep_penalty,
      bool has_moe,
      std::int32_t* out_next_tokens,
      float* out_max_logits,
      float* out_target_logits,
      float* out_max_probs);

  LlmBatchTranslateResult translateBatchImpl(
      const LlmBatchTranslateRequest& req,
      const std::vector<std::int32_t>* item0_penalized_ids);

  LlmBatchTranslateResult translateBatchShard(
      SpinBarrierPool* pool,
      EngineScratch& sc,
      const LlmBatchTranslateRequest& req,
      const std::size_t* slot_indices,
      std::size_t num_items,
      const std::vector<std::int32_t>* item0_penalized_ids);

  void forwardTokens(
      SpinBarrierPool* pool,
      EngineScratch& sc,
      const std::int32_t* token_ids,
      const std::int64_t* pos_ids,
      const std::size_t* slot_ids,
      const std::size_t* kv_write_pos,
      std::size_t M,
      const std::size_t* lm_token_indices,
      const std::uint64_t* const* lm_pen_bits,
      const std::int32_t* const* lm_extra_pen,
      const std::size_t* lm_extra_pen_count,
      const std::int32_t* const* lm_shortlists,
      const std::size_t* lm_shortlist_lens,
      const std::uint64_t* lm_shortlist_hashes,
      const std::int32_t* lm_target_drafts,
      std::size_t num_lm,
      float rep_penalty,
      float moe_topk_threshold,
      int moe_min_topk,
      int exit_layer,
      std::int32_t* out_next_tokens,
      float* out_max_logits,
      float* out_target_logits,
      float* out_max_probs = nullptr,
      std::size_t start_layer = 0,
      std::size_t end_layer = 0,
      std::size_t lm_screen_limit = 0);

  gpu::Manifest manifest_;
  gpu::ArchConfig cfg_;
  gpu::MappedDataFile mapped_;
  std::shared_ptr<ops::MmapMoeArchive> moe_archive_;

  const std::uint8_t* emb_q4_ = nullptr;
  const float* emb_s_ = nullptr;
  const std::uint8_t* lm_q4_ = nullptr;
  const float* lm_s_ = nullptr;
  const float* cos_ = nullptr;
  const float* sin_ = nullptr;
  std::size_t max_pos_ = 0;
  const float* final_ln_ = nullptr;
  HugeBuffer packed_weights_arena_;
  std::vector<CpuLayer> layers_;
  int max_inter_ = 0;
  bool any_mod4_weights_ = false;
  EarlyExitLens early_exit_lens_;
  std::size_t early_exit_layer_ = 0;

  std::unique_ptr<SpinBarrierPool> pool_;
  std::vector<std::unique_ptr<SpinBarrierPool>> ccd_pools_;
  int intra_op_threads_ = 1;
  std::size_t mem_limit_mb_ = 0;
  std::size_t prefix_cache_capacity_ = 128;
  float moe_topk_threshold_ = 1.0f;
  int moe_min_topk_ = 2;
  float spec_judge_margin_ = 0.0f;
  int default_exit_layer_ = 0;
  int ccd_shard_mode_ = -1;  // -1=auto, 0=off, 1=on
  int b1_single_ccd_ = -1;   // -1=auto, 0=off, 1=on
  std::string active_provider_ = "cpu";
  bool use_packed_n8_ = false;
  bool use_packed_n16_ = false;
  bool use_int8_kv_ = false;
  bool prefix_split_shortlist_ = true;
  bool profile_enabled_ = false;
  bool initialized_ = false;

  ProfileStats prof_;

  std::size_t kv_seq_cap_ = 0;
  std::vector<SlotKvCache> slot_kvs_;
  std::vector<std::shared_ptr<const PrefixEntry>> slot_prefixes_;
  std::vector<std::size_t> slot_prefix_lens_;

  std::mutex prefix_mu_;
  std::list<std::shared_ptr<const PrefixEntry>> prefix_lru_;

  std::mutex shortlist_mu_;
  std::list<std::shared_ptr<const LmShortlistEntry>> shortlist_lru_;
  std::shared_ptr<const LmShortlistEntry> full_vocab_lm_;

  std::vector<EngineScratch> scratches_;
};

}  // namespace mtran::hy_mt3
