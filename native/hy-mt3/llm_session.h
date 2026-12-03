#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "../onnx-async/onnxruntime_c_api.h"

namespace mtran::hy_mt3 {

class DirectCpuLlmEngine;

struct LlmSessionOptions {
  int numLayers = 0;               // 0 = auto-detect from past_key_* inputs
  int numKvHeads = 0;              // 0 = auto-detect from past_key_0 shape (fallback 4)
  int headDim = 0;                 // 0 = auto-detect from past_key_0 shape (fallback 128)
  int maxSeqLen = 2048;            // initial KV cache length (auto-grows when symbolic)
  int intraOpThreads = 0;          // 0 = auto heuristic
  int interOpThreads = 1;
  bool useLutGemm = false;         // mlas.use_lut_gemm = "1" when true
  std::size_t prefixCacheCapacity = 128;
  std::size_t memLimitMb = 0;
  std::string provider = "cpu";    // "cpu" | "webgpu" | "cuda" | "dml" | "coreml"
  float moeTopKThreshold = 1.0f;   // 1.0 = fixed topK; < 1.0 = cumulative routing mass cutoff
  int moeMinTopK = 2;
  std::string kvQuant = "f16";     // "f16" | "i8"
  int exitLayer = 0;               // 0 = all layers; > 0 = early-exit after N layers
  bool prepackFullVocab = false;   // true = pre-pack full vocab LM-head during init
  std::vector<std::int32_t> warmupShortlistIds;  // optional shortlist to pre-pack at init
};

struct LlmTranslateRequest {
  std::vector<std::int64_t> prefixIds;
  std::vector<std::int64_t> suffixIds;
  std::vector<std::int32_t> shortlistIds;
  std::vector<std::int32_t> penalizedIds;
  std::int64_t eosTokenId = 0;
  std::vector<std::int64_t> stopTokenIds;
  std::size_t maxNewTokens = 1024;
  float repetitionPenalty = -1.0f;  // < 0 uses manifest recommendedRepetitionPenalty or 1.0
  std::vector<std::int64_t> draftIds;
  bool ngramSpeculative = true;
  std::size_t specDraftLen = 8;
  float specJudgeMargin = 0.0f;    // 0.0 = lossless argmax; > 0 = judge logit margin
  bool oneShotDraftPrefill = true;
  float specJudgeStrictMargin = 0.0f;     // > 0: strict margin when max_prob >= 0.85
  float specJudgeUncertainMargin = 0.0f;  // > 0: wider margin when max_prob < 0.65
  bool specFullPassAccept = false;
  int exitLayer = 0;               // > 0 overrides session exitLayer for shallow probe
  bool collectProbs = false;       // compute meanMaxProb / minMaxProb stats
};

struct LlmBatchTranslateItem {
  std::vector<std::int64_t> prefixIds;
  std::vector<std::int64_t> suffixIds;
  std::vector<std::int32_t> shortlistIds;
  std::vector<std::int64_t> draftIds;
  std::size_t maxNewTokens = 1024;
};

struct LlmBatchTranslateRequest {
  std::vector<std::int64_t> sharedPrefixIds;
  std::vector<LlmBatchTranslateItem> items;
  std::vector<std::int32_t> shortlistIds;
  std::int64_t eosTokenId = 0;
  std::vector<std::int64_t> stopTokenIds;
  float repetitionPenalty = -1.0f;  // < 0 uses manifest recommendedRepetitionPenalty or 1.0
  bool ngramSpeculative = true;
  std::size_t specDraftLen = 8;
  float specJudgeMargin = 0.0f;    // 0.0 = lossless argmax; > 0 = judge logit margin
  bool oneShotDraftPrefill = true;
  float moeTopKThreshold = 1.0f;   // 1.0 = fixed topK; < 1.0 = cumulative routing mass cutoff
  int moeMinTopK = 0;              // > 0 overrides session default moeMinTopK
  float specJudgeStrictMargin = 0.0f;     // > 0: strict margin when max_prob >= 0.85
  float specJudgeUncertainMargin = 0.0f;  // > 0: wider margin when max_prob < 0.65
  bool specFullPassAccept = false;
  int exitLayer = 0;               // > 0 overrides session exitLayer for shallow probe
  bool collectProbs = false;       // compute meanMaxProb / minMaxProb stats
};

struct LlmBatchTranslateStats {
  bool prefixHit = false;
  std::size_t forwardCalls = 0;
  std::size_t promptTokens = 0;
  std::size_t generatedTokens = 0;
  std::size_t acceptedDraftTokens = 0;
  double ttftMs = 0.0;
  double totalMs = 0.0;
  double meanMaxProb = 0.0;
  double minMaxProb = 1.0;
  std::vector<float> itemMeanMaxProbs;
  std::vector<float> itemMinMaxProbs;
};

struct LlmBatchTranslateResult {
  std::vector<std::vector<std::int32_t>> tokens;
  LlmBatchTranslateStats stats;
};

struct LlmTranslateStats {
  bool prefixHit = false;
  std::size_t forwardCalls = 0;
  std::size_t promptTokens = 0;
  std::size_t generatedTokens = 0;
  std::size_t acceptedDraftTokens = 0;
  std::size_t speculativeSteps = 0;
  double ttftMs = 0.0;
  double totalMs = 0.0;
  double meanMaxProb = 0.0;
  double minMaxProb = 1.0;
  std::vector<float> itemMeanMaxProbs;
  std::vector<float> itemMinMaxProbs;
};

struct LlmTranslateResult {
  std::vector<std::int32_t> tokens;
  LlmTranslateStats stats;
};

class LlmSession {
 public:
  LlmSession();
  ~LlmSession() noexcept;
  LlmSession(const LlmSession&) = delete;
  LlmSession& operator=(const LlmSession&) = delete;

  void init(
      const std::basic_string<ORTCHAR_T>& modelPath,
      const std::basic_string<ORTCHAR_T>& ortLibraryPath,
      const LlmSessionOptions& options = {});

  LlmTranslateResult translate(const LlmTranslateRequest& req);
  LlmBatchTranslateResult translateBatch(const LlmBatchTranslateRequest& req);
  void close() noexcept;

  std::size_t numLayers() const noexcept { return num_layers_; }
  std::size_t numKvHeads() const noexcept { return num_kv_heads_; }
  std::size_t headDim() const noexcept { return head_dim_; }
  std::size_t kvCapacity() const noexcept { return kv_capacity_; }
  int intraOpThreads() const noexcept { return intra_op_threads_; }
  const std::string& activeProvider() const noexcept { return active_provider_; }

 private:
  struct PrefixEntry {
    std::uint64_t hash = 0;
    std::vector<std::int64_t> prefixIds;
    std::size_t numLayers = 0;
    std::size_t numKvHeads = 0;
    std::size_t headDim = 0;
    // Per layer: [numKvHeads, prefixLen, headDim] packed contiguously per head.
    std::vector<std::vector<float>> keys;
    std::vector<std::vector<float>> values;
  };

  void check(OrtStatus* status);
  void closeLocked() noexcept;
  LlmTranslateResult translateOrtLocked(const LlmTranslateRequest& req);
  void ensureKvCapacity(std::size_t needed_seq_len);
  void bindStaticKv();
  void runStep(
      const std::int64_t* input_ids,
      const std::int64_t* pos_ids,
      std::size_t S,
      std::int32_t total_seqlen,
      const std::int32_t* shortlist_ids,
      std::size_t N_short,
      const std::int32_t* penalized_ids,
      std::size_t N_pen,
      std::int64_t* out_next_tokens);

  const PrefixEntry* lookupPrefix(const std::vector<std::int64_t>& prefixIds, std::uint64_t hash);
  void insertPrefix(PrefixEntry&& entry);
  void restorePrefixToKv(const PrefixEntry& entry);
  PrefixEntry capturePrefixFromKv(const std::vector<std::int64_t>& prefixIds, std::uint64_t hash) const;

#ifdef _WIN32
  void* lib_ = nullptr;
#else
  void* lib_ = nullptr;
#endif
  const OrtApi* api_ = nullptr;
  OrtEnv* env_ = nullptr;
  OrtCustomOpDomain* domain_ = nullptr;
  OrtSession* session_ = nullptr;
  OrtIoBinding* io_binding_ = nullptr;
  OrtMemoryInfo* memory_ = nullptr;

  std::size_t num_layers_ = 0;
  std::size_t num_kv_heads_ = 4;
  std::size_t head_dim_ = 128;
  std::size_t kv_capacity_ = 2048;
  bool kv_dynamic_seq_ = true;
  int intra_op_threads_ = 1;

  bool has_input_ids_ = false;
  bool has_pos_ids_ = false;
  bool has_seqlens_k_ = false;
  bool has_total_seqlen_ = false;
  bool has_shortlist_ids_ = false;
  bool has_penalized_ids_ = false;
  bool has_next_tokens_ = false;

  std::vector<std::string> past_key_names_;
  std::vector<std::string> past_value_names_;
  std::vector<std::string> present_key_names_;
  std::vector<std::string> present_value_names_;

  std::vector<std::vector<float>> key_caches_;
  std::vector<std::vector<float>> value_caches_;
  std::vector<OrtValue*> key_vals_;
  std::vector<OrtValue*> value_vals_;
  std::vector<std::vector<float>> present_key_caches_;
  std::vector<std::vector<float>> present_value_caches_;
  std::vector<OrtValue*> present_key_vals_;
  std::vector<OrtValue*> present_value_vals_;
  bool separate_kv_outputs_ = false;
  std::string active_provider_ = "cpu";

  std::vector<std::int64_t> next_tokens_buf_;

  std::size_t prefix_cache_capacity_ = 128;
  std::list<PrefixEntry> prefix_lru_;

  std::unique_ptr<DirectCpuLlmEngine> direct_engine_;
  std::mutex exec_mutex_;
};

}  // namespace mtran::hy_mt3
