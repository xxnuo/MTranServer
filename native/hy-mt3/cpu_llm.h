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
  struct CpuLayer {
    const float* ln1 = nullptr;
    const float* ln2 = nullptr;
    const float* qn = nullptr;
    const float* kn = nullptr;
    const std::uint8_t* qkv_q4 = nullptr;
    const float* qkv_s = nullptr;
    const float* qkv_bias = nullptr;
    const std::uint8_t* o_q4 = nullptr;
    const float* o_s = nullptr;
    const std::uint8_t* gu_q4 = nullptr;
    const float* gu_s = nullptr;
    const std::uint8_t* d_q4 = nullptr;
    const float* d_s = nullptr;
    int inter = 0;
    bool is_moe = false;
    const float* router_w = nullptr;
    const float* router_bias = nullptr;

    // Optional K-packed N8K8 + FP16-scale weights for AVX-VNNI.
    std::vector<std::uint8_t> qkv_n8k8;
    std::vector<std::uint16_t> qkv_s16;
    std::vector<std::uint8_t> o_n8k8;
    std::vector<std::uint16_t> o_s16;
    std::vector<std::uint8_t> gu_n8k8;
    std::vector<std::uint16_t> gu_s16;
    std::vector<std::uint8_t> d_n8k8;
    std::vector<std::uint16_t> d_s16;

    // Q8 N8K8 quantized MoE router weights.
    std::vector<std::int8_t> router_q8;
    std::vector<float> router_s;
    std::vector<std::int32_t> router_sum128;
  };

  struct PrefixEntry {
    std::uint64_t hash = 0;
    std::vector<std::int32_t> prefixIds;
    std::vector<std::vector<std::uint16_t>> keys;
    std::vector<std::vector<std::uint16_t>> values;
  };

  struct LmShortlistEntry {
    std::uint64_t hash = 0;
    std::vector<std::int32_t> shortlistIds;
    std::vector<std::uint8_t> w_n8k8;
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
    std::vector<float> e_gu;
    std::vector<float> e_act;
    std::vector<std::int8_t> ea_q;
    std::vector<float> ea_s;
    std::vector<std::int32_t> ea_sum;
  };

  void ensureKvSlotsAndSeq(std::size_t num_slots, std::size_t needed_seq_len);
  void ensureTokenScratch(std::size_t M);
  std::shared_ptr<const PrefixEntry> lookupPrefix(const std::vector<std::int32_t>& prefixIds, std::uint64_t hash);
  void insertPrefix(std::shared_ptr<const PrefixEntry> entry);
  std::shared_ptr<const PrefixEntry> capturePrefixFromSlot(
      std::size_t slot,
      const std::vector<std::int32_t>& prefixIds,
      std::uint64_t hash) const;
  std::shared_ptr<const LmShortlistEntry> getOrPackShortlist(
      const std::int32_t* shortlist_ids,
      std::size_t N_short,
      std::uint64_t hash);

  LlmBatchTranslateResult translateBatchImpl(
      const LlmBatchTranslateRequest& req,
      const std::vector<std::int32_t>* item0_penalized_ids);

  void forwardTokens(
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
      std::int32_t* out_next_tokens,
      float* out_max_logits,
      float* out_target_logits,
      float* out_max_probs = nullptr);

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
  std::vector<CpuLayer> layers_;
  int max_inter_ = 0;

  std::unique_ptr<SpinBarrierPool> pool_;
  int intra_op_threads_ = 1;
  std::size_t mem_limit_mb_ = 0;
  std::size_t prefix_cache_capacity_ = 128;
  float moe_topk_threshold_ = 1.0f;
  int moe_min_topk_ = 2;
  float spec_judge_margin_ = 0.0f;
  std::string active_provider_ = "cpu";
  bool use_n8k8_ = false;
  bool initialized_ = false;

  // FP16 KV caches for suffix+decode tokens: [slot][layer] -> [num_kv_heads, kv_seq_cap_, head_dim]
  std::size_t kv_seq_cap_ = 0;
  std::vector<std::vector<std::vector<std::uint16_t>>> k_caches_;
  std::vector<std::vector<std::vector<std::uint16_t>>> v_caches_;
  std::vector<std::shared_ptr<const PrefixEntry>> slot_prefixes_;
  std::vector<std::size_t> slot_prefix_lens_;
  std::list<std::shared_ptr<const PrefixEntry>> prefix_lru_;
  std::list<std::shared_ptr<const LmShortlistEntry>> shortlist_lru_;

  // Reusable token-batch scratch buffers.
  std::size_t scratch_m_ = 0;
  std::vector<float> hidden_;
  std::vector<float> normed_;
  std::vector<float> qkv_;
  std::vector<float> q_;
  std::vector<float> attn_;
  std::vector<float> branch_;
  std::vector<float> gu_;
  std::vector<std::int8_t> xq_eo_;
  std::vector<float> xs_eo_;
  std::vector<std::int32_t> xsum8_;
  std::vector<std::int8_t> moe_xq_;
  std::vector<float> moe_xs_;
  std::vector<std::int32_t> moe_xsum_;

  // Pre-allocated MoE & attention scratch buffers.
  std::vector<float> router_logits_;
  std::vector<std::size_t> tok_route_exp_;
  std::vector<float> tok_route_w_;
  std::vector<std::size_t> tok_route_k_;
  std::vector<std::size_t> expert_counts_;
  std::vector<std::size_t> expert_offsets_;
  std::vector<RouteEntry> moe_entries_;
  std::vector<std::size_t> active_experts_;
  std::vector<std::size_t> expert_partial_offsets_;
  std::vector<float> moe_partials_;
  std::vector<TokenPartialRef> tok_partial_refs_;
  std::vector<std::size_t> tok_partial_offsets_;
  std::vector<MoeThreadScratch> moe_thread_scratch_;
  std::vector<float> moe_split_gu_;
  std::vector<std::int8_t> moe_split_aq_;
  std::vector<float> moe_split_as_;
  std::vector<std::int32_t> moe_split_asum_;
  struct SlotAttnGroup {
    std::size_t slot = 0;
    std::vector<const float*> q_ptrs;
    std::vector<float*> attn_ptrs;
    std::vector<std::size_t> valid_suf_lens;
    std::size_t max_suf_len = 0;
  };

  std::vector<float> splitk_o_;
  std::vector<float> splitk_m_;
  std::vector<float> splitk_l_;
  std::vector<std::size_t> local_wpos_;
  std::vector<std::uint16_t*> k_ptrs_;
  std::vector<std::uint16_t*> v_ptrs_;
  std::vector<std::size_t> slot_group_map_;
  std::vector<SlotAttnGroup> slot_attn_groups_;
  std::vector<std::size_t> moe_cursor_;
  std::vector<std::size_t> moe_tok_cur_;
};

}  // namespace mtran::hy_mt3
