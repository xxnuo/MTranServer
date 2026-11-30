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
  };

  struct PrefixEntry {
    std::uint64_t hash = 0;
    std::vector<std::int32_t> prefixIds;
    std::vector<std::vector<std::uint16_t>> keys;
    std::vector<std::vector<std::uint16_t>> values;
  };

  void ensureKvSlotsAndSeq(std::size_t num_slots, std::size_t needed_seq_len);
  void ensureTokenScratch(std::size_t M);
  const PrefixEntry* lookupPrefix(const std::vector<std::int32_t>& prefixIds, std::uint64_t hash);
  void insertPrefix(PrefixEntry&& entry);
  void restorePrefixToSlot(std::size_t slot, const PrefixEntry& entry);
  PrefixEntry capturePrefixFromSlot(std::size_t slot, const std::vector<std::int32_t>& prefixIds, std::uint64_t hash) const;
  void copySlotPrefix(std::size_t dst_slot, std::size_t src_slot, std::size_t plen);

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
      std::size_t num_lm,
      const std::int32_t* shortlist_ids,
      std::size_t N_short,
      float rep_penalty,
      std::int32_t* out_next_tokens);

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
  std::size_t prefix_cache_capacity_ = 16;
  std::string active_provider_ = "cpu";
  bool initialized_ = false;

  // FP16 KV caches: [slot][layer] -> [num_kv_heads, kv_seq_cap_, head_dim]
  std::size_t kv_seq_cap_ = 0;
  std::vector<std::vector<std::vector<std::uint16_t>>> k_caches_;
  std::vector<std::vector<std::vector<std::uint16_t>>> v_caches_;
  std::list<PrefixEntry> prefix_lru_;

  // Reusable token-batch scratch buffers.
  std::size_t scratch_m_ = 0;
  std::vector<float> hidden_;
  std::vector<float> normed_;
  std::vector<float> qkv_;
  std::vector<float> q_;
  std::vector<float> k_;
  std::vector<float> v_;
  std::vector<float> attn_;
  std::vector<float> branch_;
  std::vector<float> gu_;
  std::vector<float> act_;
  std::vector<float> moe_out_;
  std::vector<std::int8_t> xq_eo_;
  std::vector<float> xs_eo_;
  std::vector<std::int32_t> xsum8_;
  std::vector<std::int8_t> moe_xq_;
  std::vector<float> moe_xs_;
  std::vector<std::int32_t> moe_xsum_;
};

}  // namespace mtran::hy_mt3
