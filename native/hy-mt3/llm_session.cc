#include "llm_session.h"
#include "cpu_llm.h"
#include "gpu_protocol.h"
#include "llm_ops.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace mtran::hy_mt3 {
namespace {

int computeAutoIntraOpThreads() noexcept {
  const unsigned cores = std::thread::hardware_concurrency();
  if (cores == 0) return 4;
  if (cores >= 12) {
    return std::min<int>(10, std::max<int>(1, static_cast<int>(cores) - 6));
  }
  return std::max<int>(1, static_cast<int>(cores) - 1);
}

std::string ortPathToUtf8(const std::basic_string<ORTCHAR_T>& p) {
#ifdef _WIN32
  if (p.empty()) return {};
  int len = WideCharToMultiByte(CP_UTF8, 0, p.c_str(), static_cast<int>(p.size()), nullptr, 0, nullptr, nullptr);
  if (len <= 0) return {};
  std::string out(static_cast<std::size_t>(len), '\0');
  WideCharToMultiByte(CP_UTF8, 0, p.c_str(), static_cast<int>(p.size()), out.data(), len, nullptr, nullptr);
  return out;
#else
  return p;
#endif
}

std::string parentDirectoryUtf8(const std::basic_string<ORTCHAR_T>& modelPath) {
  const std::string utf8 = ortPathToUtf8(modelPath);
  const std::size_t slash = utf8.find_last_of("/\\");
  if (slash == std::string::npos) return ".";
  if (slash == 0) return "/";
  return utf8.substr(0, slash);
}

std::uint64_t hashPrefix(const std::vector<std::int64_t>& ids) noexcept {
  // FNV-1a 64-bit with golden-ratio mixing.
  std::uint64_t h = 14695981039346656037ULL;
  for (std::int64_t id : ids) {
    std::uint64_t x = static_cast<std::uint64_t>(id);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    h ^= x;
    h *= 1099511628211ULL;
  }
  return h;
}

bool parseLayerKeyIndex(const char* name, const char* prefix, std::size_t& out_idx) noexcept {
  const std::size_t plen = std::strlen(prefix);
  if (std::strncmp(name, prefix, plen) != 0) return false;
  const char* num = name + plen;
  if (!*num) return false;
  std::size_t val = 0;
  for (const char* p = num; *p; ++p) {
    if (*p < '0' || *p > '9') return false;
    val = val * 10 + static_cast<std::size_t>(*p - '0');
  }
  out_idx = val;
  return true;
}

void findNgramDraft(
    const std::vector<std::int64_t>& prompt,
    const std::vector<std::int32_t>& generated,
    std::size_t max_k,
    std::int64_t eos_id,
    const std::unordered_set<std::int64_t>& stop_set,
    std::vector<std::int64_t>& out_draft) {
  out_draft.clear();
  if (max_k == 0 || prompt.size() < 3) return;
  auto is_stop = [&](std::int64_t t) {
    return t == eos_id || stop_set.count(t) != 0;
  };
  // Build tail window of up to 3 tokens from (prompt + generated).
  const std::size_t total_len = prompt.size() + generated.size();
  auto token_at = [&](std::size_t idx) -> std::int64_t {
    if (idx < prompt.size()) return prompt[idx];
    return static_cast<std::int64_t>(generated[idx - prompt.size()]);
  };

  for (std::size_t n = 3; n >= 2; --n) {
    if (total_len < n || prompt.size() <= n) continue;
    std::int64_t key[3] = {};
    for (std::size_t j = 0; j < n; ++j) key[j] = token_at(total_len - n + j);
    // Search backward in prompt so the most recent matching span wins.
    for (std::size_t i = prompt.size() - n; i-- > 0;) {
      bool match = true;
      for (std::size_t j = 0; j < n; ++j) {
        if (prompt[i + j] != key[j]) {
          match = false;
          break;
        }
      }
      if (match) {
        const std::size_t avail = std::min(max_k, prompt.size() - (i + n));
        for (std::size_t j = 0; j < avail; ++j) {
          const std::int64_t cand = prompt[i + n + j];
          if (is_stop(cand)) break;
          out_draft.push_back(cand);
        }
        if (!out_draft.empty()) return;
      }
    }
  }
}

}  // namespace

LlmSession::LlmSession() = default;

LlmSession::~LlmSession() noexcept {
  close();
}

void LlmSession::check(OrtStatus* status) {
  if (!status) return;
  std::unique_ptr<OrtStatus, decltype(api_->ReleaseStatus)> owned(status, api_->ReleaseStatus);
  throw std::runtime_error(api_->GetErrorMessage(status));
}

void LlmSession::close() noexcept {
  std::lock_guard lock(exec_mutex_);
  closeLocked();
}

void LlmSession::closeLocked() noexcept {
  if (direct_engine_) {
    direct_engine_->close();
    direct_engine_.reset();
  }
  if (api_) {
    if (io_binding_) {
      api_->ClearBoundInputs(io_binding_);
      api_->ClearBoundOutputs(io_binding_);
      api_->ReleaseIoBinding(io_binding_);
      io_binding_ = nullptr;
    }
    for (OrtValue* v : key_vals_) {
      if (v) api_->ReleaseValue(v);
    }
    key_vals_.clear();
    for (OrtValue* v : value_vals_) {
      if (v) api_->ReleaseValue(v);
    }
    value_vals_.clear();
    for (OrtValue* v : present_key_vals_) {
      if (v) api_->ReleaseValue(v);
    }
    present_key_vals_.clear();
    for (OrtValue* v : present_value_vals_) {
      if (v) api_->ReleaseValue(v);
    }
    present_value_vals_.clear();
    key_caches_.clear();
    value_caches_.clear();
    present_key_caches_.clear();
    present_value_caches_.clear();
    separate_kv_outputs_ = false;
    active_provider_ = "cpu";
    prefix_lru_.clear();
    if (memory_) {
      api_->ReleaseMemoryInfo(memory_);
      memory_ = nullptr;
    }
    if (session_) {
      api_->ReleaseSession(session_);
      session_ = nullptr;
    }
    if (domain_) {
      api_->ReleaseCustomOpDomain(domain_);
      domain_ = nullptr;
    }
    if (env_) {
      api_->ReleaseEnv(env_);
      env_ = nullptr;
    }
    api_ = nullptr;
  }
  if (lib_) {
#ifdef _WIN32
    FreeLibrary(static_cast<HMODULE>(lib_));
#else
    dlclose(lib_);
#endif
    lib_ = nullptr;
  }
}

void LlmSession::init(
    const std::basic_string<ORTCHAR_T>& modelPath,
    const std::basic_string<ORTCHAR_T>& ortLibraryPath,
    const LlmSessionOptions& options) {
  std::lock_guard lock(exec_mutex_);
  closeLocked();

  try {
    const std::string model_utf8 = ortPathToUtf8(modelPath);
    if (DirectCpuLlmEngine::canUseDirect(model_utf8, options.provider)) {
      auto eng = std::make_unique<DirectCpuLlmEngine>();
      eng->init(model_utf8, options);
      num_layers_ = eng->numLayers();
      num_kv_heads_ = eng->numKvHeads();
      head_dim_ = eng->headDim();
      kv_capacity_ = eng->kvCapacity();
      intra_op_threads_ = eng->intraOpThreads();
      active_provider_ = eng->activeProvider();
      direct_engine_ = std::move(eng);
      return;
    }
#ifdef _WIN32
    HMODULE mod = LoadLibraryW(ortLibraryPath.c_str());
    if (!mod) {
      throw std::runtime_error("Cannot load ORT library (Windows error " + std::to_string(GetLastError()) + ")");
    }
    lib_ = mod;
    auto getApi = reinterpret_cast<decltype(&OrtGetApiBase)>(GetProcAddress(mod, "OrtGetApiBase"));
#else
    void* mod = dlopen(ortLibraryPath.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!mod) throw std::runtime_error(dlerror() ? dlerror() : "dlopen failed");
    lib_ = mod;
    auto getApi = reinterpret_cast<decltype(&OrtGetApiBase)>(dlsym(mod, "OrtGetApiBase"));
#endif
    if (!getApi) throw std::runtime_error("Missing OrtGetApiBase in ORT library");
    auto* base = getApi();
    if (!base) throw std::runtime_error("OrtGetApiBase returned null");
    api_ = base->GetApi(ORT_API_VERSION);
    if (!api_) throw std::runtime_error("Unsupported ORT API version");

    check(api_->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "mtran-hy-mt3", &env_));

    OrtSessionOptions* raw_opts = nullptr;
    check(api_->CreateSessionOptions(&raw_opts));
    std::unique_ptr<OrtSessionOptions, decltype(api_->ReleaseSessionOptions)> opts(
        raw_opts, api_->ReleaseSessionOptions);

    intra_op_threads_ = options.intraOpThreads > 0 ? options.intraOpThreads : computeAutoIntraOpThreads();
    const int inter_threads = options.interOpThreads > 0 ? options.interOpThreads : 1;
    check(api_->SetIntraOpNumThreads(raw_opts, intra_op_threads_));
    check(api_->SetInterOpNumThreads(raw_opts, inter_threads));
    check(api_->SetSessionExecutionMode(raw_opts, ORT_SEQUENTIAL));
    check(api_->SetSessionGraphOptimizationLevel(raw_opts, ORT_ENABLE_ALL));
    check(api_->AddSessionConfigEntry(raw_opts, "session.intra_op.allow_spinning", "1"));
    check(api_->AddSessionConfigEntry(raw_opts, "session.use_ort_model_bytes_for_initializers", "1"));
    if (options.useLutGemm) {
      check(api_->AddSessionConfigEntry(raw_opts, "mlas.use_lut_gemm", "1"));
    }
    const std::string model_dir = parentDirectoryUtf8(modelPath);
    check(api_->AddSessionConfigEntry(raw_opts, "com.mtran.model_dir", model_dir.c_str()));
    if (options.memLimitMb > 0) {
      check(api_->AddSessionConfigEntry(raw_opts, "com.mtran.mem_limit_mb", std::to_string(options.memLimitMb).c_str()));
    }

    domain_ = createLlmDomain(api_);
    check(api_->AddCustomOpDomain(raw_opts, domain_));

    auto tryCreateSessionWithEp = [&](const std::string& prov) -> bool {
      if (prov.empty() || prov == "cpu") return false;
      OrtSessionOptions* ep_opts = nullptr;
      check(api_->CloneSessionOptions(raw_opts, &ep_opts));
      std::unique_ptr<OrtSessionOptions, decltype(api_->ReleaseSessionOptions)> ep_guard(
          ep_opts, api_->ReleaseSessionOptions);

      OrtStatus* ep_st = nullptr;
      if (prov == "webgpu") {
        if (OrtStatus* st = api_->DisableMemPattern(ep_opts)) api_->ReleaseStatus(st);
        ep_st = api_->SessionOptionsAppendExecutionProvider(ep_opts, "WebGPU", nullptr, nullptr, 0);
      } else if (prov == "dml") {
        if (OrtStatus* st = api_->DisableMemPattern(ep_opts)) api_->ReleaseStatus(st);
        ep_st = api_->SessionOptionsAppendExecutionProvider(ep_opts, "DML", nullptr, nullptr, 0);
      } else if (prov == "coreml") {
        ep_st = api_->SessionOptionsAppendExecutionProvider(ep_opts, "CoreML", nullptr, nullptr, 0);
      } else if (prov == "cuda") {
        OrtCUDAProviderOptions cuda_opts{};
        ep_st = api_->SessionOptionsAppendExecutionProvider_CUDA(ep_opts, &cuda_opts);
      } else {
        return false;
      }
      if (ep_st) {
        api_->ReleaseStatus(ep_st);
        return false;
      }
      OrtStatus* sess_st = api_->CreateSession(env_, modelPath.c_str(), ep_opts, &session_);
      if (sess_st) {
        api_->ReleaseStatus(sess_st);
        session_ = nullptr;
        return false;
      }
      active_provider_ = prov;
      separate_kv_outputs_ = true;
      return true;
    };

    if (!tryCreateSessionWithEp(options.provider)) {
      active_provider_ = "cpu";
      separate_kv_outputs_ = false;
      check(api_->CreateSession(env_, modelPath.c_str(), raw_opts, &session_));
    }
    check(api_->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &memory_));
    check(api_->CreateIoBinding(session_, &io_binding_));

    OrtAllocator* allocator = nullptr;
    check(api_->GetAllocatorWithDefaultOptions(&allocator));

    std::size_t in_count = 0;
    check(api_->SessionGetInputCount(session_, &in_count));
    std::size_t detected_layers = 0;
    std::size_t detected_kv_heads = options.numKvHeads > 0 ? static_cast<std::size_t>(options.numKvHeads) : 4;
    std::size_t detected_head_dim = options.headDim > 0 ? static_cast<std::size_t>(options.headDim) : 128;
    std::size_t detected_max_seq = options.maxSeqLen > 0 ? static_cast<std::size_t>(options.maxSeqLen) : 2048;
    bool dynamic_seq = true;

    for (std::size_t i = 0; i < in_count; ++i) {
      char* raw_name = nullptr;
      check(api_->SessionGetInputName(session_, i, allocator, &raw_name));
      std::string name(raw_name ? raw_name : "");
      if (raw_name) allocator->Free(allocator, raw_name);

      if (name == "input_ids") has_input_ids_ = true;
      else if (name == "pos_ids") has_pos_ids_ = true;
      else if (name == "seqlens_k") has_seqlens_k_ = true;
      else if (name == "total_seqlen") has_total_seqlen_ = true;
      else if (name == "shortlist_ids") has_shortlist_ids_ = true;
      else if (name == "penalized_ids") has_penalized_ids_ = true;
      else {
        std::size_t layer_idx = 0;
        if (parseLayerKeyIndex(name.c_str(), "past_key_", layer_idx)) {
          detected_layers = std::max(detected_layers, layer_idx + 1);
          if (layer_idx == 0) {
            OrtTypeInfo* tinfo = nullptr;
            check(api_->SessionGetInputTypeInfo(session_, i, &tinfo));
            std::unique_ptr<OrtTypeInfo, decltype(api_->ReleaseTypeInfo)> owned_tinfo(tinfo, api_->ReleaseTypeInfo);
            const OrtTensorTypeAndShapeInfo* sinfo = nullptr;
            check(api_->CastTypeInfoToTensorInfo(tinfo, &sinfo));
            if (sinfo) {
              std::size_t rank = 0;
              check(api_->GetDimensionsCount(sinfo, &rank));
              if (rank == 4) {
                std::int64_t dims[4] = {};
                check(api_->GetDimensions(sinfo, dims, 4));
                if (options.numKvHeads <= 0 && dims[1] > 0) detected_kv_heads = static_cast<std::size_t>(dims[1]);
                if (options.headDim <= 0 && dims[3] > 0) detected_head_dim = static_cast<std::size_t>(dims[3]);
                if (dims[2] > 0) {
                  detected_max_seq = static_cast<std::size_t>(dims[2]);
                  dynamic_seq = false;
                }
              }
            }
          }
        }
      }
    }

    std::size_t out_count = 0;
    check(api_->SessionGetOutputCount(session_, &out_count));
    for (std::size_t i = 0; i < out_count; ++i) {
      char* raw_name = nullptr;
      check(api_->SessionGetOutputName(session_, i, allocator, &raw_name));
      std::string name(raw_name ? raw_name : "");
      if (raw_name) allocator->Free(allocator, raw_name);
      if (name == "next_tokens") has_next_tokens_ = true;
    }

    if (!has_input_ids_ || !has_next_tokens_) {
      throw std::runtime_error("LLM graph missing required input_ids or next_tokens");
    }

    num_layers_ = options.numLayers > 0 ? static_cast<std::size_t>(options.numLayers) : detected_layers;
    num_kv_heads_ = detected_kv_heads;
    head_dim_ = detected_head_dim;
    kv_capacity_ = detected_max_seq;
    kv_dynamic_seq_ = dynamic_seq;
    prefix_cache_capacity_ = options.prefixCacheCapacity;

    past_key_names_.resize(num_layers_);
    past_value_names_.resize(num_layers_);
    present_key_names_.resize(num_layers_);
    present_value_names_.resize(num_layers_);
    key_caches_.resize(num_layers_);
    value_caches_.resize(num_layers_);
    key_vals_.assign(num_layers_, nullptr);
    value_vals_.assign(num_layers_, nullptr);

    for (std::size_t l = 0; l < num_layers_; ++l) {
      past_key_names_[l] = "past_key_" + std::to_string(l);
      past_value_names_[l] = "past_value_" + std::to_string(l);
      present_key_names_[l] = "present_key_" + std::to_string(l);
      present_value_names_[l] = "present_value_" + std::to_string(l);
    }

    if (num_layers_ > 0) {
      const std::size_t elems = num_kv_heads_ * kv_capacity_ * head_dim_;
      if (separate_kv_outputs_) {
        present_key_caches_.resize(num_layers_);
        present_value_caches_.resize(num_layers_);
        present_key_vals_.assign(num_layers_, nullptr);
        present_value_vals_.assign(num_layers_, nullptr);
      }
      for (std::size_t l = 0; l < num_layers_; ++l) {
        key_caches_[l].assign(elems, 0.0f);
        value_caches_[l].assign(elems, 0.0f);
        if (separate_kv_outputs_) {
          present_key_caches_[l].assign(elems, 0.0f);
          present_value_caches_[l].assign(elems, 0.0f);
        }
      }
      bindStaticKv();
    }
  } catch (...) {
    closeLocked();
    throw;
  }
}

void LlmSession::bindStaticKv() {
  if (num_layers_ == 0) return;
  for (OrtValue* v : key_vals_) {
    if (v) api_->ReleaseValue(v);
  }
  for (OrtValue* v : value_vals_) {
    if (v) api_->ReleaseValue(v);
  }
  for (OrtValue* v : present_key_vals_) {
    if (v) api_->ReleaseValue(v);
  }
  for (OrtValue* v : present_value_vals_) {
    if (v) api_->ReleaseValue(v);
  }
  key_vals_.assign(num_layers_, nullptr);
  value_vals_.assign(num_layers_, nullptr);
  if (separate_kv_outputs_) {
    present_key_vals_.assign(num_layers_, nullptr);
    present_value_vals_.assign(num_layers_, nullptr);
  }

  const std::int64_t kv_dims[4] = {
      1,
      static_cast<std::int64_t>(num_kv_heads_),
      static_cast<std::int64_t>(kv_capacity_),
      static_cast<std::int64_t>(head_dim_),
  };
  const std::size_t bytes = num_kv_heads_ * kv_capacity_ * head_dim_ * sizeof(float);
  for (std::size_t l = 0; l < num_layers_; ++l) {
    check(api_->CreateTensorWithDataAsOrtValue(
        memory_, key_caches_[l].data(), bytes, kv_dims, 4,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &key_vals_[l]));
    check(api_->CreateTensorWithDataAsOrtValue(
        memory_, value_caches_[l].data(), bytes, kv_dims, 4,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &value_vals_[l]));
    if (separate_kv_outputs_) {
      check(api_->CreateTensorWithDataAsOrtValue(
          memory_, present_key_caches_[l].data(), bytes, kv_dims, 4,
          ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &present_key_vals_[l]));
      check(api_->CreateTensorWithDataAsOrtValue(
          memory_, present_value_caches_[l].data(), bytes, kv_dims, 4,
          ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &present_value_vals_[l]));
    }
  }
}

void LlmSession::ensureKvCapacity(std::size_t needed_seq_len) {
  if (num_layers_ == 0 || needed_seq_len <= kv_capacity_) return;
  if (!kv_dynamic_seq_) {
    throw std::runtime_error("Prompt + generation exceeds fixed graph max_seq capacity");
  }
  std::size_t next_cap = kv_capacity_ == 0 ? 512 : kv_capacity_;
  while (next_cap < needed_seq_len) next_cap *= 2;
  const std::size_t old_cap = kv_capacity_;
  const std::size_t new_elems = num_kv_heads_ * next_cap * head_dim_;

  for (std::size_t l = 0; l < num_layers_; ++l) {
    std::vector<float> new_k(new_elems, 0.0f);
    std::vector<float> new_v(new_elems, 0.0f);
    for (std::size_t h = 0; h < num_kv_heads_; ++h) {
      std::memcpy(
          new_k.data() + h * next_cap * head_dim_,
          key_caches_[l].data() + h * old_cap * head_dim_,
          old_cap * head_dim_ * sizeof(float));
      std::memcpy(
          new_v.data() + h * next_cap * head_dim_,
          value_caches_[l].data() + h * old_cap * head_dim_,
          old_cap * head_dim_ * sizeof(float));
    }
    key_caches_[l] = std::move(new_k);
    value_caches_[l] = std::move(new_v);
    if (separate_kv_outputs_) {
      present_key_caches_[l].assign(new_elems, 0.0f);
      present_value_caches_[l].assign(new_elems, 0.0f);
    }
  }
  kv_capacity_ = next_cap;
  bindStaticKv();
}

const LlmSession::PrefixEntry* LlmSession::lookupPrefix(
    const std::vector<std::int64_t>& prefixIds,
    std::uint64_t hash) {
  for (auto it = prefix_lru_.begin(); it != prefix_lru_.end(); ++it) {
    if (it->hash == hash && it->prefixIds == prefixIds) {
      prefix_lru_.splice(prefix_lru_.begin(), prefix_lru_, it);
      return &prefix_lru_.front();
    }
  }
  return nullptr;
}

void LlmSession::insertPrefix(PrefixEntry&& entry) {
  if (prefix_cache_capacity_ == 0) return;
  for (auto it = prefix_lru_.begin(); it != prefix_lru_.end(); ++it) {
    if (it->hash == entry.hash && it->prefixIds == entry.prefixIds) {
      *it = std::move(entry);
      prefix_lru_.splice(prefix_lru_.begin(), prefix_lru_, it);
      return;
    }
  }
  if (prefix_lru_.size() >= prefix_cache_capacity_) {
    prefix_lru_.pop_back();
  }
  prefix_lru_.push_front(std::move(entry));
}

void LlmSession::restorePrefixToKv(const PrefixEntry& entry) {
  if (num_layers_ == 0) return;
  const std::size_t plen = entry.prefixIds.size();
  ensureKvCapacity(plen);
  for (std::size_t l = 0; l < num_layers_; ++l) {
    for (std::size_t h = 0; h < num_kv_heads_; ++h) {
      const std::size_t src_off = h * plen * head_dim_;
      const std::size_t dst_off = h * kv_capacity_ * head_dim_;
      std::memcpy(key_caches_[l].data() + dst_off, entry.keys[l].data() + src_off, plen * head_dim_ * sizeof(float));
      std::memcpy(value_caches_[l].data() + dst_off, entry.values[l].data() + src_off, plen * head_dim_ * sizeof(float));
    }
  }
}

LlmSession::PrefixEntry LlmSession::capturePrefixFromKv(
    const std::vector<std::int64_t>& prefixIds,
    std::uint64_t hash) const {
  PrefixEntry e;
  e.hash = hash;
  e.prefixIds = prefixIds;
  e.numLayers = num_layers_;
  e.numKvHeads = num_kv_heads_;
  e.headDim = head_dim_;
  const std::size_t plen = prefixIds.size();
  e.keys.resize(num_layers_);
  e.values.resize(num_layers_);
  for (std::size_t l = 0; l < num_layers_; ++l) {
    e.keys[l].resize(num_kv_heads_ * plen * head_dim_);
    e.values[l].resize(num_kv_heads_ * plen * head_dim_);
    for (std::size_t h = 0; h < num_kv_heads_; ++h) {
      const std::size_t src_off = h * kv_capacity_ * head_dim_;
      const std::size_t dst_off = h * plen * head_dim_;
      std::memcpy(e.keys[l].data() + dst_off, key_caches_[l].data() + src_off, plen * head_dim_ * sizeof(float));
      std::memcpy(e.values[l].data() + dst_off, value_caches_[l].data() + src_off, plen * head_dim_ * sizeof(float));
    }
  }
  return e;
}

void LlmSession::runStep(
    const std::int64_t* input_ids,
    const std::int64_t* pos_ids,
    std::size_t S,
    std::int32_t total_seqlen,
    const std::int32_t* shortlist_ids,
    std::size_t N_short,
    const std::int32_t* penalized_ids,
    std::size_t N_pen,
    std::int64_t* out_next_tokens) {
  ensureKvCapacity(static_cast<std::size_t>(total_seqlen));

  api_->ClearBoundInputs(io_binding_);
  api_->ClearBoundOutputs(io_binding_);

  struct ValueHolder {
    const OrtApi* api;
    OrtValue* v = nullptr;
    explicit ValueHolder(const OrtApi* a) : api(a) {}
    ~ValueHolder() { if (v) api->ReleaseValue(v); }
  };
  std::vector<ValueHolder> step_vals;
  step_vals.reserve(7);
  auto wrap = [&](void* ptr, std::size_t bytes, const std::int64_t* dims, std::size_t rank,
                  ONNXTensorElementDataType dtype) -> OrtValue* {
    step_vals.emplace_back(api_);
    check(api_->CreateTensorWithDataAsOrtValue(memory_, ptr, bytes, dims, rank, dtype, &step_vals.back().v));
    return step_vals.back().v;
  };

  const std::int64_t bs_dims[2] = {1, static_cast<std::int64_t>(S)};
  const std::int64_t one_dim[1] = {1};
  std::int32_t seqlens_k_val = total_seqlen - 1;
  std::int32_t total_seq_val = total_seqlen;
  std::int32_t dummy_i32 = 0;

  check(api_->BindInput(io_binding_, "input_ids",
      wrap(const_cast<std::int64_t*>(input_ids), S * sizeof(std::int64_t), bs_dims, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64)));

  if (has_pos_ids_) {
    check(api_->BindInput(io_binding_, "pos_ids",
        wrap(const_cast<std::int64_t*>(pos_ids), S * sizeof(std::int64_t), bs_dims, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64)));
  }
  if (has_seqlens_k_) {
    check(api_->BindInput(io_binding_, "seqlens_k",
        wrap(&seqlens_k_val, sizeof(std::int32_t), one_dim, 1, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32)));
  }
  if (has_total_seqlen_) {
    check(api_->BindInput(io_binding_, "total_seqlen",
        wrap(&total_seq_val, sizeof(std::int32_t), one_dim, 1, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32)));
  }
  if (has_shortlist_ids_) {
    const std::int64_t sdim[1] = {static_cast<std::int64_t>(N_short)};
    check(api_->BindInput(io_binding_, "shortlist_ids",
        wrap(N_short ? const_cast<std::int32_t*>(shortlist_ids) : &dummy_i32,
             N_short * sizeof(std::int32_t), sdim, 1, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32)));
  }
  if (has_penalized_ids_) {
    const std::int64_t pdim[1] = {static_cast<std::int64_t>(N_pen)};
    check(api_->BindInput(io_binding_, "penalized_ids",
        wrap(N_pen ? const_cast<std::int32_t*>(penalized_ids) : &dummy_i32,
             N_pen * sizeof(std::int32_t), pdim, 1, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32)));
  }

  for (std::size_t l = 0; l < num_layers_; ++l) {
    check(api_->BindInput(io_binding_, past_key_names_[l].c_str(), key_vals_[l]));
    check(api_->BindInput(io_binding_, past_value_names_[l].c_str(), value_vals_[l]));
  }

  check(api_->BindOutput(io_binding_, "next_tokens",
      wrap(out_next_tokens, S * sizeof(std::int64_t), bs_dims, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64)));

  for (std::size_t l = 0; l < num_layers_; ++l) {
    check(api_->BindOutput(io_binding_, present_key_names_[l].c_str(),
        separate_kv_outputs_ ? present_key_vals_[l] : key_vals_[l]));
    check(api_->BindOutput(io_binding_, present_value_names_[l].c_str(),
        separate_kv_outputs_ ? present_value_vals_[l] : value_vals_[l]));
  }

  check(api_->RunWithBinding(session_, nullptr, io_binding_));

  if (separate_kv_outputs_) {
    for (std::size_t l = 0; l < num_layers_; ++l) {
      std::swap(key_caches_[l], present_key_caches_[l]);
      std::swap(value_caches_[l], present_value_caches_[l]);
      std::swap(key_vals_[l], present_key_vals_[l]);
      std::swap(value_vals_[l], present_value_vals_[l]);
    }
  }
}

LlmTranslateResult LlmSession::translate(const LlmTranslateRequest& req) {
  std::lock_guard lock(exec_mutex_);
  if (direct_engine_) return direct_engine_->translate(req);
  if (!session_) throw std::runtime_error("LLM session is closed");
  return translateOrtLocked(req);
}

LlmBatchTranslateResult LlmSession::translateBatch(const LlmBatchTranslateRequest& req) {
  std::lock_guard lock(exec_mutex_);
  if (direct_engine_) return direct_engine_->translateBatch(req);
  if (!session_) throw std::runtime_error("LLM session is closed");
  if (req.items.empty()) throw std::invalid_argument("LlmSession::translateBatch requires non-empty items");

  const auto t_start = std::chrono::steady_clock::now();
  LlmBatchTranslateResult bres;
  bres.tokens.reserve(req.items.size());
  for (std::size_t i = 0; i < req.items.size(); ++i) {
    LlmTranslateRequest single;
    single.prefixIds = !req.items[i].prefixIds.empty() ? req.items[i].prefixIds : req.sharedPrefixIds;
    single.suffixIds = req.items[i].suffixIds;
    single.shortlistIds = !req.items[i].shortlistIds.empty() ? req.items[i].shortlistIds : req.shortlistIds;
    single.eosTokenId = req.eosTokenId;
    single.stopTokenIds = req.stopTokenIds;
    single.maxNewTokens = req.items[i].maxNewTokens;
    single.repetitionPenalty = req.repetitionPenalty;
    single.draftIds = req.items[i].draftIds;
    single.ngramSpeculative = req.ngramSpeculative;
    single.specDraftLen = req.specDraftLen;
    single.specJudgeMargin = req.specJudgeMargin;
    single.oneShotDraftPrefill = req.oneShotDraftPrefill;
    single.collectProbs = req.collectProbs;
    auto r = translateOrtLocked(single);
    if (i == 0) bres.stats.prefixHit = r.stats.prefixHit;
    bres.stats.forwardCalls += r.stats.forwardCalls;
    bres.stats.promptTokens += r.stats.promptTokens;
    bres.stats.generatedTokens += r.stats.generatedTokens;
    bres.stats.acceptedDraftTokens += r.stats.acceptedDraftTokens;
    bres.tokens.push_back(std::move(r.tokens));
  }
  if (req.collectProbs) {
    bres.stats.itemMeanMaxProbs.assign(req.items.size(), 0.0f);
    bres.stats.itemMinMaxProbs.assign(req.items.size(), 1.0f);
  }
  bres.stats.totalMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
  return bres;
}

LlmTranslateResult LlmSession::translateOrtLocked(const LlmTranslateRequest& req) {
  if (!session_) throw std::runtime_error("LLM session is closed");
  if (req.prefixIds.empty() && req.suffixIds.empty()) {
    throw std::invalid_argument("LlmSession::translate requires non-empty prefixIds or suffixIds");
  }

  const auto t_start = std::chrono::steady_clock::now();
  LlmTranslateResult res;

  std::vector<std::int64_t> effective_prefix = req.prefixIds;
  std::vector<std::int64_t> effective_suffix = req.suffixIds;
  if (effective_suffix.empty()) {
    effective_suffix.push_back(effective_prefix.back());
    effective_prefix.pop_back();
  }

  res.stats.promptTokens = effective_prefix.size() + effective_suffix.size();

  // Grow KV capacity upfront for prompt + decode budget when symbolic.
  if (kv_dynamic_seq_) {
    ensureKvCapacity(res.stats.promptTokens + std::max<std::size_t>(1, req.maxNewTokens) + req.specDraftLen + 1);
  }

  // Track penalized tokens incrementally so S = K + 1 speculative verification matches S = 1 bit-exactly.
  std::vector<std::int32_t> active_penalized;
  std::unordered_set<std::int64_t> pen_seen;
  active_penalized.reserve(req.penalizedIds.size() + res.stats.promptTokens + 64);
  pen_seen.reserve(req.penalizedIds.size() + res.stats.promptTokens + 64);
  auto add_penalized = [&](std::int64_t tok) {
    if (tok >= 0 && tok <= INT32_MAX && pen_seen.insert(tok).second) {
      active_penalized.push_back(static_cast<std::int32_t>(tok));
    }
  };
  for (std::int32_t id : req.penalizedIds) add_penalized(id);

  std::unordered_set<std::int64_t> stop_set(req.stopTokenIds.begin(), req.stopTokenIds.end());
  auto is_stop = [&](std::int64_t tok) {
    return tok == req.eosTokenId || stop_set.count(tok) != 0;
  };

  std::size_t past_len = 0;
  std::vector<std::int64_t> pos_buf;

  // 1) Prefix KV Snapshot lookup / prefill.
  if (!effective_prefix.empty()) {
    const std::uint64_t p_hash = hashPrefix(effective_prefix);
    const PrefixEntry* hit = prefix_cache_capacity_ > 0 ? lookupPrefix(effective_prefix, p_hash) : nullptr;
    if (hit) {
      res.stats.prefixHit = true;
      restorePrefixToKv(*hit);
      past_len = effective_prefix.size();
      for (std::int64_t id : effective_prefix) add_penalized(id);
    } else {
      const std::size_t plen = effective_prefix.size();
      pos_buf.resize(plen);
      for (std::size_t i = 0; i < plen; ++i) pos_buf[i] = static_cast<std::int64_t>(i);
      next_tokens_buf_.resize(plen);
      runStep(
          effective_prefix.data(),
          pos_buf.data(),
          plen,
          static_cast<std::int32_t>(plen),
          req.shortlistIds.data(),
          req.shortlistIds.size(),
          active_penalized.data(),
          active_penalized.size(),
          next_tokens_buf_.data());
      res.stats.forwardCalls++;
      past_len = plen;
      for (std::int64_t id : effective_prefix) add_penalized(id);
      if (prefix_cache_capacity_ > 0 && num_layers_ > 0) {
        insertPrefix(capturePrefixFromKv(effective_prefix, p_hash));
      }
    }
  }

  // 2) Suffix prefill (always >= 1 token).
  const std::size_t slen = effective_suffix.size();
  pos_buf.resize(slen);
  for (std::size_t i = 0; i < slen; ++i) pos_buf[i] = static_cast<std::int64_t>(past_len + i);
  next_tokens_buf_.resize(slen);
  runStep(
      effective_suffix.data(),
      pos_buf.data(),
      slen,
      static_cast<std::int32_t>(past_len + slen),
      req.shortlistIds.data(),
      req.shortlistIds.size(),
      active_penalized.data(),
      active_penalized.size(),
      next_tokens_buf_.data());
  res.stats.forwardCalls++;
  past_len += slen;
  for (std::int64_t id : effective_suffix) add_penalized(id);

  const auto t_first = std::chrono::steady_clock::now();
  res.stats.ttftMs = std::chrono::duration<double, std::milli>(t_first - t_start).count();

  std::int64_t current_tok = next_tokens_buf_[slen - 1];
  gpu::DraftSubsequenceMatcher matcher;
  matcher.reset(req.draftIds);
  const std::size_t spec_k_max = std::clamp<std::size_t>(req.specDraftLen, 0, 64);

  std::vector<std::int64_t> step_inputs;
  std::vector<std::int64_t> step_pos;
  std::vector<std::int64_t> draft_tokens;
  step_inputs.reserve(1 + spec_k_max);
  step_pos.reserve(1 + spec_k_max);
  draft_tokens.reserve(spec_k_max);

  // 3) Autoregressive / Lossless Speculative Decode loop.
  while (!is_stop(current_tok) && res.tokens.size() < req.maxNewTokens) {
    const std::int32_t prev_tok = res.tokens.empty() ? 0 : res.tokens.back();
    const bool has_prev = !res.tokens.empty();
    res.tokens.push_back(static_cast<std::int32_t>(current_tok));
    if (res.tokens.size() >= req.maxNewTokens) break;

    const std::size_t rem = req.maxNewTokens - res.tokens.size();
    const std::size_t k_budget = std::min(spec_k_max, rem);
    draft_tokens.clear();
    bool drafted_from_bergamot = false;

    // Priority 1: Bergamot draftIds 2-gram + 1-gram subsequence matcher.
    if (k_budget > 0 && !matcher.empty()) {
      drafted_from_bergamot = matcher.propose(
          prev_tok, has_prev, static_cast<std::int32_t>(current_tok), k_budget, is_stop, draft_tokens);
    }

    // Priority 2: 2/3-gram source prompt lookup from suffixIds.
    if (draft_tokens.empty() && k_budget > 0 && req.ngramSpeculative) {
      findNgramDraft(effective_suffix, res.tokens, k_budget, req.eosTokenId, stop_set, draft_tokens);
    }

    const std::size_t K = draft_tokens.size();
    const std::size_t S = 1 + K;
    step_inputs.resize(S);
    step_pos.resize(S);
    step_inputs[0] = current_tok;
    step_pos[0] = static_cast<std::int64_t>(past_len);
    for (std::size_t i = 0; i < K; ++i) {
      step_inputs[1 + i] = draft_tokens[i];
      step_pos[1 + i] = static_cast<std::int64_t>(past_len + 1 + i);
    }

    next_tokens_buf_.resize(S);
    runStep(
        step_inputs.data(),
        step_pos.data(),
        S,
        static_cast<std::int32_t>(past_len + S),
        req.shortlistIds.data(),
        req.shortlistIds.size(),
        active_penalized.data(),
        active_penalized.size(),
        next_tokens_buf_.data());
    res.stats.forwardCalls++;

    std::size_t accepted = 0;
    std::int64_t bonus_tok = next_tokens_buf_[0];
    for (std::size_t i = 0; i < K; ++i) {
      const std::int64_t pred = next_tokens_buf_[i];
      if (pred == draft_tokens[i]) {
        accepted++;
        bonus_tok = next_tokens_buf_[i + 1];
      } else {
        bonus_tok = pred;
        break;
      }
    }

    // Commit current_tok + accepted draft tokens; rejected tail is naturally overwritten on next step.
    past_len += 1 + accepted;
    add_penalized(current_tok);
    for (std::size_t i = 0; i < accepted; ++i) {
      res.tokens.push_back(static_cast<std::int32_t>(draft_tokens[i]));
      add_penalized(draft_tokens[i]);
    }
    if (K > 0) {
      res.stats.speculativeSteps++;
      res.stats.acceptedDraftTokens += accepted;
    }
    if (drafted_from_bergamot) {
      matcher.advance(accepted);
    }

    if (res.tokens.size() >= req.maxNewTokens) break;
    current_tok = bonus_tok;
  }

  res.stats.generatedTokens = res.tokens.size();
  const auto t_end = std::chrono::steady_clock::now();
  res.stats.totalMs = std::chrono::duration<double, std::milli>(t_end - t_start).count();
  return res;
}

}  // namespace mtran::hy_mt3
