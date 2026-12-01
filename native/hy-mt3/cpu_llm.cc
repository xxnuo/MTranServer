#include "cpu_llm.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace mtran::hy_mt3 {

namespace {

inline void cpuPause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
  _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
  asm volatile("yield" ::: "memory");
#else
  std::this_thread::yield();
#endif
}

int computeAutoCpuThreads() noexcept {
  const unsigned cores = std::thread::hardware_concurrency();
  if (cores == 0) return 4;
  if (cores >= 12) {
    return std::min<int>(8, std::max<int>(1, static_cast<int>(cores) - 6));
  }
  return std::max<int>(1, static_cast<int>(cores) - 1);
}

inline float dotF32Portable(const float* a, const float* b, std::size_t n) noexcept {
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  std::size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    s0 += a[i + 0] * b[i + 0];
    s1 += a[i + 1] * b[i + 1];
    s2 += a[i + 2] * b[i + 2];
    s3 += a[i + 3] * b[i + 3];
  }
  float s = (s0 + s1) + (s2 + s3);
  for (; i < n; ++i) s += a[i] * b[i];
  return s;
}

}  // namespace

class SpinBarrierPool {
 public:
  explicit SpinBarrierPool(int nthreads) : nthreads_(std::max(1, nthreads)) {
    workers_.reserve(static_cast<std::size_t>(nthreads_ - 1));
    for (int tid = 1; tid < nthreads_; ++tid) {
      workers_.emplace_back([this, tid] { workerLoop(tid); });
    }
  }

  ~SpinBarrierPool() noexcept {
    stop_.store(true, std::memory_order_seq_cst);
    keep_spinning_.store(false, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(mu_);
      cv_.notify_all();
    }
    for (auto& t : workers_) {
      if (t.joinable()) t.join();
    }
  }

  int numThreads() const noexcept { return nthreads_; }

  void setSpinning(bool spin) noexcept {
    keep_spinning_.store(spin, std::memory_order_release);
    if (spin && parked_count_.load(std::memory_order_seq_cst) > 0) {
      std::lock_guard<std::mutex> lk(mu_);
      cv_.notify_all();
    }
  }

  template <typename Fn>
  void parallelFor(std::size_t total, Fn&& fn) {
    if (total == 0) return;
    if (nthreads_ <= 1 || total == 1) {
      for (std::size_t i = 0; i < total; ++i) fn(i);
      return;
    }
    using FnType = std::remove_reference_t<Fn>;
    struct Ctx {
      FnType* f;
      std::size_t total;
    } ctx{&fn, total};

    auto thunk = [](void* raw, int tid, int nthreads) {
      auto* c = static_cast<Ctx*>(raw);
      const std::size_t chunk = (c->total + static_cast<std::size_t>(nthreads) - 1) / static_cast<std::size_t>(nthreads);
      const std::size_t begin = static_cast<std::size_t>(tid) * chunk;
      const std::size_t end = std::min(c->total, begin + chunk);
      for (std::size_t i = begin; i < end; ++i) (*c->f)(i);
    };
    dispatch(thunk, &ctx);
  }

  template <typename Fn>
  void parallelRange(std::size_t total, std::size_t align_step, Fn&& fn) {
    if (total == 0) return;
    if (nthreads_ <= 1 || total <= align_step) {
      fn(0, total);
      return;
    }
    using FnType = std::remove_reference_t<Fn>;
    struct Ctx {
      FnType* f;
      std::size_t total;
      std::size_t align;
    } ctx{&fn, total, align_step};

    auto thunk = [](void* raw, int tid, int nthreads) {
      auto* c = static_cast<Ctx*>(raw);
      const std::size_t units = (c->total + c->align - 1) / c->align;
      const std::size_t u_per = (units + static_cast<std::size_t>(nthreads) - 1) / static_cast<std::size_t>(nthreads);
      const std::size_t begin = std::min(c->total, static_cast<std::size_t>(tid) * u_per * c->align);
      const std::size_t end = std::min(c->total, (static_cast<std::size_t>(tid) + 1) * u_per * c->align);
      if (begin < end) (*c->f)(begin, end);
    };
    dispatch(thunk, &ctx);
  }

  ops::ParallelInvoker invoker() noexcept {
    auto run = [](void* raw, std::size_t total, void (*fn)(void*, std::size_t), void* usr) {
      auto* self = static_cast<SpinBarrierPool*>(raw);
      self->parallelFor(total, [&](std::size_t idx) { fn(usr, idx); });
    };
    return ops::ParallelInvoker{this, run};
  }

 private:
  void dispatch(void (*fn)(void*, int, int), void* ctx) {
    fn_ = fn;
    ctx_ = ctx;
    done_count_.store(0, std::memory_order_release);
    const std::uint64_t gen = job_gen_.load(std::memory_order_relaxed) + 1;
    job_gen_.store(gen, std::memory_order_seq_cst);
    if (parked_count_.load(std::memory_order_seq_cst) > 0) {
      std::lock_guard<std::mutex> lk(mu_);
      cv_.notify_all();
    }
    fn(ctx, 0, nthreads_);
    std::uint32_t spins = 0;
    while (done_count_.load(std::memory_order_acquire) < static_cast<std::uint64_t>(nthreads_ - 1)) {
      if (++spins >= 4096) {
        std::this_thread::yield();
        spins = 0;
      } else {
        cpuPause();
      }
    }
  }

  void workerLoop(int tid) {
    std::uint64_t next_gen = 1;
    while (true) {
      bool ready = false;
      for (int s = 0; s < 100000; ++s) {
        if (stop_.load(std::memory_order_acquire)) return;
        if (job_gen_.load(std::memory_order_acquire) >= next_gen) {
          ready = true;
          break;
        }
        if (!keep_spinning_.load(std::memory_order_relaxed)) break;
        if ((s & 4095) == 4095) {
          std::this_thread::yield();
        } else {
          cpuPause();
        }
      }
      if (!ready) {
        parked_count_.fetch_add(1, std::memory_order_seq_cst);
        {
          std::unique_lock<std::mutex> lk(mu_);
          cv_.wait(lk, [&] {
            return stop_.load(std::memory_order_acquire) ||
                   job_gen_.load(std::memory_order_seq_cst) >= next_gen;
          });
        }
        parked_count_.fetch_sub(1, std::memory_order_relaxed);
        if (stop_.load(std::memory_order_acquire)) return;
      }
      fn_(ctx_, tid, nthreads_);
      ++next_gen;
      done_count_.fetch_add(1, std::memory_order_release);
    }
  }

  int nthreads_ = 1;
  std::vector<std::thread> workers_;
  void (*fn_)(void*, int, int) = nullptr;
  void* ctx_ = nullptr;
  std::atomic<std::uint64_t> job_gen_{0};
  std::atomic<std::uint64_t> done_count_{0};
  std::atomic<int> parked_count_{0};
  std::atomic<bool> keep_spinning_{false};
  std::atomic<bool> stop_{false};
  std::mutex mu_;
  std::condition_variable cv_;
};

DirectCpuLlmEngine::DirectCpuLlmEngine() = default;

DirectCpuLlmEngine::~DirectCpuLlmEngine() noexcept {
  close();
}

bool DirectCpuLlmEngine::canUseDirect(const std::string& modelPath, const std::string& provider) noexcept {
  if (!provider.empty() && provider != "cpu") return false;
  const char* force_ort = std::getenv("MT_HY_MT3_FORCE_ORT");
  if (force_ort && std::strcmp(force_ort, "1") == 0) return false;
  try {
    const std::string dir = gpu::resolveModelDir(modelPath);
    std::error_code ec;
    return std::filesystem::exists(dir + "/manifest.json", ec) &&
           std::filesystem::exists(dir + "/model.onnx.data", ec);
  } catch (...) {
    return false;
  }
}

void DirectCpuLlmEngine::close() noexcept {
  pool_.reset();
  prefix_lru_.clear();
  k_caches_.clear();
  v_caches_.clear();
  layers_.clear();
  moe_archive_.reset();
  mapped_.close();
  initialized_ = false;
  kv_seq_cap_ = 0;
  scratch_m_ = 0;
}

void DirectCpuLlmEngine::init(const std::string& modelPath, const LlmSessionOptions& options) {
  close();
  const std::string dir = gpu::resolveModelDir(modelPath);
  manifest_ = gpu::loadManifest(dir);
  cfg_ = manifest_.config;

  const bool moe_arch = gpu::isMoeArch(cfg_.arch) || cfg_.numExperts > 0;
  if (cfg_.arch != "hunyuan-dense" && !moe_arch) {
    throw std::runtime_error("Unsupported model arch in DirectCpuLlmEngine: " + cfg_.arch);
  }

  mapped_.open(dir + "/model.onnx.data");

  auto getSlicePtr = [&](const std::string& name, const gpu::TensorSlice** out_ts = nullptr) -> const std::uint8_t* {
    auto it = manifest_.tensors.find(name);
    if (it == manifest_.tensors.end()) throw std::runtime_error("Missing tensor in manifest: " + name);
    if (out_ts) *out_ts = &it->second;
    return mapped_.slicePtr(it->second, name);
  };
  auto getOptPtr = [&](const std::string& name) -> const std::uint8_t* {
    auto it = manifest_.tensors.find(name);
    if (it == manifest_.tensors.end()) return nullptr;
    return mapped_.slicePtr(it->second, name);
  };

  emb_q4_ = getSlicePtr("emb_q4");
  emb_s_ = reinterpret_cast<const float*>(getSlicePtr("emb_scales"));

  const auto& emb_ts = manifest_.tensors.at("emb_q4");
  const auto& lm_ts = manifest_.tensors.at("lm_head_q4");
  if (lm_ts.offset == emb_ts.offset) {
    lm_q4_ = emb_q4_;
    lm_s_ = emb_s_;
  } else {
    lm_q4_ = getSlicePtr("lm_head_q4");
    lm_s_ = reinterpret_cast<const float*>(getSlicePtr("lm_head_scales"));
  }

  const gpu::TensorSlice* cos_ts = nullptr;
  cos_ = reinterpret_cast<const float*>(getSlicePtr("cos_cache", &cos_ts));
  sin_ = reinterpret_cast<const float*>(getSlicePtr("sin_cache"));
  max_pos_ = cos_ts && !cos_ts->dims.empty() ? static_cast<std::size_t>(cos_ts->dims[0]) : 0;
  final_ln_ = reinterpret_cast<const float*>(getSlicePtr("final_ln"));

  if (moe_arch) {
    const std::string experts_path = dir + "/experts.mtran.bin";
    if (std::filesystem::exists(experts_path)) {
      moe_archive_ = ops::MmapMoeManager::instance().get(experts_path);
    }
  }

  layers_.resize(static_cast<std::size_t>(cfg_.numHiddenLayers));
  max_inter_ = cfg_.intermediateSize;
  for (int i = 0; i < cfg_.numHiddenLayers; ++i) {
    const std::string p = "l" + std::to_string(i) + "_";
    auto& ly = layers_[static_cast<std::size_t>(i)];
    ly.ln1 = reinterpret_cast<const float*>(getSlicePtr(p + "ln1"));
    ly.ln2 = reinterpret_cast<const float*>(getSlicePtr(p + "ln2"));
    ly.qn = reinterpret_cast<const float*>(getSlicePtr(p + "qn"));
    ly.kn = reinterpret_cast<const float*>(getSlicePtr(p + "kn"));
    ly.qkv_q4 = getSlicePtr(p + "qkv_q4");
    ly.qkv_s = reinterpret_cast<const float*>(getSlicePtr(p + "qkv_scales"));
    ly.qkv_bias = reinterpret_cast<const float*>(getOptPtr(p + "qkv_bias"));
    ly.o_q4 = getSlicePtr(p + "o_q4");
    ly.o_s = reinterpret_cast<const float*>(getSlicePtr(p + "o_scales"));
    const gpu::TensorSlice* gu_ts = nullptr;
    ly.gu_q4 = getSlicePtr(p + "gu_q4", &gu_ts);
    ly.gu_s = reinterpret_cast<const float*>(getSlicePtr(p + "gu_scales"));
    ly.d_q4 = getSlicePtr(p + "d_q4");
    ly.d_s = reinterpret_cast<const float*>(getSlicePtr(p + "d_scales"));

    ly.inter = (gu_ts && !gu_ts->dims.empty())
        ? static_cast<int>(gu_ts->dims[0] / 2)
        : cfg_.intermediateSize;
    max_inter_ = std::max(max_inter_, ly.inter);

    const bool layer_has_moe = moe_archive_ &&
        i >= cfg_.firstMoeLayer &&
        static_cast<std::uint32_t>(i) < moe_archive_->header().numLayers &&
        moe_archive_->header().layerOffsets[i] != 0;
    if (layer_has_moe) {
      const auto* rw = reinterpret_cast<const float*>(getOptPtr(p + "router_w"));
      if (rw) {
        ly.is_moe = true;
        ly.router_w = rw;
        ly.router_bias = reinterpret_cast<const float*>(getOptPtr(p + "router_bias"));
      }
    }
  }

  intra_op_threads_ = options.intraOpThreads > 0 ? options.intraOpThreads : computeAutoCpuThreads();
  mem_limit_mb_ = options.memLimitMb;
  prefix_cache_capacity_ = options.prefixCacheCapacity;
  active_provider_ = "cpu";
  pool_ = std::make_unique<SpinBarrierPool>(intra_op_threads_);
  ensureTokenScratch(8);
  initialized_ = true;
}

void DirectCpuLlmEngine::ensureKvSlotsAndSeq(std::size_t num_slots, std::size_t needed_seq_len) {
  const std::size_t target_seq = std::max<std::size_t>(256, ((needed_seq_len + 255) / 256) * 256);
  const std::size_t L = static_cast<std::size_t>(cfg_.numHiddenLayers);
  const std::size_t kv_heads = static_cast<std::size_t>(cfg_.numKeyValueHeads);
  const std::size_t hd = static_cast<std::size_t>(cfg_.headDim);

  if (target_seq > kv_seq_cap_) {
    const std::size_t old_cap = kv_seq_cap_;
    const std::size_t new_elems = kv_heads * target_seq * hd;
    for (std::size_t s = 0; s < k_caches_.size(); ++s) {
      for (std::size_t l = 0; l < L; ++l) {
        std::vector<std::uint16_t> nk(new_elems, 0);
        std::vector<std::uint16_t> nv(new_elems, 0);
        if (old_cap > 0) {
          for (std::size_t h = 0; h < kv_heads; ++h) {
            std::memcpy(nk.data() + h * target_seq * hd,
                        k_caches_[s][l].data() + h * old_cap * hd,
                        old_cap * hd * sizeof(std::uint16_t));
            std::memcpy(nv.data() + h * target_seq * hd,
                        v_caches_[s][l].data() + h * old_cap * hd,
                        old_cap * hd * sizeof(std::uint16_t));
          }
        }
        k_caches_[s][l] = std::move(nk);
        v_caches_[s][l] = std::move(nv);
      }
    }
    kv_seq_cap_ = target_seq;
  }

  if (num_slots > k_caches_.size()) {
    const std::size_t old_slots = k_caches_.size();
    const std::size_t elems = kv_heads * kv_seq_cap_ * hd;
    k_caches_.resize(num_slots);
    v_caches_.resize(num_slots);
    for (std::size_t s = old_slots; s < num_slots; ++s) {
      k_caches_[s].resize(L);
      v_caches_[s].resize(L);
      for (std::size_t l = 0; l < L; ++l) {
        k_caches_[s][l].assign(elems, 0);
        v_caches_[s][l].assign(elems, 0);
      }
    }
  }
}

void DirectCpuLlmEngine::ensureTokenScratch(std::size_t M) {
  if (M <= scratch_m_) return;
  const std::size_t cap = std::max<std::size_t>(M, 8);
  const std::size_t H = static_cast<std::size_t>(cfg_.hiddenSize);
  const std::size_t q_dim = static_cast<std::size_t>(cfg_.numAttentionHeads) * static_cast<std::size_t>(cfg_.headDim);
  const std::size_t kv_dim = static_cast<std::size_t>(cfg_.numKeyValueHeads) * static_cast<std::size_t>(cfg_.headDim);
  const std::size_t qkv_dim = q_dim + 2 * kv_dim;
  const std::size_t max_k = std::max({H, q_dim, static_cast<std::size_t>(max_inter_)});
  const std::size_t max_nb = max_k / 64;

  hidden_.resize(cap * H);
  normed_.resize(cap * H);
  qkv_.resize(cap * qkv_dim);
  q_.resize(cap * q_dim);
  k_.resize(cap * kv_dim);
  v_.resize(cap * kv_dim);
  attn_.resize(cap * q_dim);
  branch_.resize(cap * H);
  gu_.resize(cap * 2 * static_cast<std::size_t>(max_inter_));
  act_.resize(cap * static_cast<std::size_t>(max_inter_));
  moe_out_.resize(cap * H);
  xq_eo_.resize(cap * max_k);
  xs_eo_.resize(cap * max_nb);
  xsum8_.resize(cap * max_nb);
  if (moe_archive_) {
    const std::size_t moe_i = static_cast<std::size_t>(moe_archive_->header().moeInterSize);
    const std::size_t moe_max_k = std::max(H, moe_i);
    moe_xq_.resize(cap * moe_max_k);
    moe_xs_.resize(cap * (moe_max_k / 64));
    moe_xsum_.resize(cap * (moe_max_k / 64));
  }
  scratch_m_ = cap;
}

const DirectCpuLlmEngine::PrefixEntry* DirectCpuLlmEngine::lookupPrefix(
    const std::vector<std::int32_t>& prefixIds,
    std::uint64_t hash) {
  for (auto it = prefix_lru_.begin(); it != prefix_lru_.end(); ++it) {
    if (it->hash == hash && it->prefixIds == prefixIds) {
      prefix_lru_.splice(prefix_lru_.begin(), prefix_lru_, it);
      return &prefix_lru_.front();
    }
  }
  return nullptr;
}

void DirectCpuLlmEngine::insertPrefix(PrefixEntry&& entry) {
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

void DirectCpuLlmEngine::restorePrefixToSlot(std::size_t slot, const PrefixEntry& entry) {
  const std::size_t L = static_cast<std::size_t>(cfg_.numHiddenLayers);
  const std::size_t kv_heads = static_cast<std::size_t>(cfg_.numKeyValueHeads);
  const std::size_t hd = static_cast<std::size_t>(cfg_.headDim);
  const std::size_t plen = entry.prefixIds.size();
  for (std::size_t l = 0; l < L; ++l) {
    for (std::size_t h = 0; h < kv_heads; ++h) {
      std::memcpy(
          k_caches_[slot][l].data() + h * kv_seq_cap_ * hd,
          entry.keys[l].data() + h * plen * hd,
          plen * hd * sizeof(std::uint16_t));
      std::memcpy(
          v_caches_[slot][l].data() + h * kv_seq_cap_ * hd,
          entry.values[l].data() + h * plen * hd,
          plen * hd * sizeof(std::uint16_t));
    }
  }
}

DirectCpuLlmEngine::PrefixEntry DirectCpuLlmEngine::capturePrefixFromSlot(
    std::size_t slot,
    const std::vector<std::int32_t>& prefixIds,
    std::uint64_t hash) const {
  PrefixEntry e;
  e.hash = hash;
  e.prefixIds = prefixIds;
  const std::size_t L = static_cast<std::size_t>(cfg_.numHiddenLayers);
  const std::size_t kv_heads = static_cast<std::size_t>(cfg_.numKeyValueHeads);
  const std::size_t hd = static_cast<std::size_t>(cfg_.headDim);
  const std::size_t plen = prefixIds.size();
  e.keys.resize(L);
  e.values.resize(L);
  for (std::size_t l = 0; l < L; ++l) {
    e.keys[l].resize(kv_heads * plen * hd);
    e.values[l].resize(kv_heads * plen * hd);
    for (std::size_t h = 0; h < kv_heads; ++h) {
      std::memcpy(
          e.keys[l].data() + h * plen * hd,
          k_caches_[slot][l].data() + h * kv_seq_cap_ * hd,
          plen * hd * sizeof(std::uint16_t));
      std::memcpy(
          e.values[l].data() + h * plen * hd,
          v_caches_[slot][l].data() + h * kv_seq_cap_ * hd,
          plen * hd * sizeof(std::uint16_t));
    }
  }
  return e;
}

void DirectCpuLlmEngine::copySlotPrefix(std::size_t dst_slot, std::size_t src_slot, std::size_t plen) {
  const std::size_t L = static_cast<std::size_t>(cfg_.numHiddenLayers);
  const std::size_t kv_heads = static_cast<std::size_t>(cfg_.numKeyValueHeads);
  const std::size_t hd = static_cast<std::size_t>(cfg_.headDim);
  const std::size_t bytes = plen * hd * sizeof(std::uint16_t);
  for (std::size_t l = 0; l < L; ++l) {
    for (std::size_t h = 0; h < kv_heads; ++h) {
      const std::size_t off = h * kv_seq_cap_ * hd;
      std::memcpy(k_caches_[dst_slot][l].data() + off, k_caches_[src_slot][l].data() + off, bytes);
      std::memcpy(v_caches_[dst_slot][l].data() + off, v_caches_[src_slot][l].data() + off, bytes);
    }
  }
}

void DirectCpuLlmEngine::forwardTokens(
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
    std::int32_t* out_next_tokens) {
  if (M == 0) return;
  ensureTokenScratch(M);

  const std::size_t H = static_cast<std::size_t>(cfg_.hiddenSize);
  const std::size_t nb_h = H / 64;
  const std::size_t V = static_cast<std::size_t>(cfg_.vocabSize);
  const std::size_t nqh = static_cast<std::size_t>(cfg_.numAttentionHeads);
  const std::size_t nkvh = static_cast<std::size_t>(cfg_.numKeyValueHeads);
  const std::size_t hd = static_cast<std::size_t>(cfg_.headDim);
  const std::size_t q_dim = nqh * hd;
  const std::size_t nb_q = q_dim / 64;
  const std::size_t kv_dim = nkvh * hd;
  const std::size_t qkv_dim = q_dim + 2 * kv_dim;
  const std::size_t group_size = nqh / nkvh;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
  const float eps = cfg_.rmsNormEps;
  const std::size_t L = layers_.size();
  const auto par = pool_->invoker();

  // 1. Gather embedding Q4 + initial RMSNorm + Q8 quantize.
  pool_->parallelFor(M, [&](std::size_t t) {
    const std::int32_t tok = token_ids[t];
    float* dst = hidden_.data() + t * H;
    if (tok >= 0 && static_cast<std::size_t>(tok) < V) {
      const std::uint8_t* eq = emb_q4_ + static_cast<std::size_t>(tok) * (H / 2);
      const float* es = emb_s_ + static_cast<std::size_t>(tok) * nb_h;
      for (std::size_t b = 0; b < nb_h; ++b) {
        const float sc = es[b];
        const std::uint8_t* qp = eq + b * 32;
        float* db = dst + b * 64;
        for (std::size_t j = 0; j < 32; ++j) {
          const std::uint8_t p = qp[j];
          db[2 * j] = static_cast<float>(static_cast<int>(p & 0x0Fu) - 8) * sc;
          db[2 * j + 1] = static_cast<float>(static_cast<int>(p >> 4) - 8) * sc;
        }
      }
    } else {
      std::memset(dst, 0, H * sizeof(float));
    }
    float* nrm = normed_.data() + t * H;
    ops::rmsNormRow(dst, layers_[0].ln1, H, eps, nrm);
    ops::quantizeRowBlock64EvenOdd(
        nrm, H, xq_eo_.data() + t * H, xs_eo_.data() + t * nb_h, xsum8_.data() + t * nb_h);
  });

  // 2. Transformer layers.
  for (std::size_t l = 0; l < L; ++l) {
    const auto& ly = layers_[l];
    const std::size_t inter = static_cast<std::size_t>(ly.inter);
    const std::size_t nb_i = inter / 64;

    // 2a. QKV Q4 MatMul.
    pool_->parallelRange(qkv_dim, 4, [&](std::size_t rb, std::size_t re) {
      ops::matmulQ4Block64Range(
          xq_eo_.data(), xs_eo_.data(), xsum8_.data(), M, H,
          ly.qkv_q4, ly.qkv_s, false, ly.qkv_bias, rb, re, qkv_.data(), qkv_dim);
    });

    // 2b. HunyuanRoPEQKNorm.
    ops::hunyuanRopeQkNorm(
        qkv_.data(), pos_ids, cos_, sin_, max_pos_, ly.qn, ly.kn,
        1, M, nqh, nkvh, hd, eps, q_.data(), k_.data(), v_.data(), par, cfg_.qkNormBeforeRope);

    // 2c. Write FP16 KV cache.
    pool_->parallelFor(M * nkvh, [&](std::size_t idx) {
      const std::size_t t = idx / nkvh;
      const std::size_t h = idx % nkvh;
      const std::size_t slot = slot_ids[t];
      const std::size_t wpos = kv_write_pos[t];
      const std::size_t cache_off = (h * kv_seq_cap_ + wpos) * hd;
      ops::f32ToF16Vec(k_.data() + t * kv_dim + h * hd, k_caches_[slot][l].data() + cache_off, hd);
      ops::f32ToF16Vec(v_.data() + t * kv_dim + h * hd, v_caches_[slot][l].data() + cache_off, hd);
    });

    // 2d. Causal GQA on FP16 KV cache.
    if (M * nkvh >= static_cast<std::size_t>(intra_op_threads_)) {
      pool_->parallelFor(M * nkvh, [&](std::size_t idx) {
        const std::size_t t = idx / nkvh;
        const std::size_t kvh = idx % nkvh;
        const std::size_t slot = slot_ids[t];
        const std::size_t valid_len = kv_write_pos[t] + 1;
        const std::uint16_t* kh = k_caches_[slot][l].data() + kvh * kv_seq_cap_ * hd;
        const std::uint16_t* vh = v_caches_[slot][l].data() + kvh * kv_seq_cap_ * hd;
        ops::gqaAttentionGroupF16(
            q_.data() + t * q_dim, kh, vh, valid_len,
            group_size, kvh * group_size, hd, attn_scale, attn_.data() + t * q_dim);
      });
    } else {
      pool_->parallelFor(M * nqh, [&](std::size_t idx) {
        const std::size_t t = idx / nqh;
        const std::size_t qh = idx % nqh;
        const std::size_t kvh = qh / group_size;
        const std::size_t slot = slot_ids[t];
        const std::size_t valid_len = kv_write_pos[t] + 1;
        const std::uint16_t* kh = k_caches_[slot][l].data() + kvh * kv_seq_cap_ * hd;
        const std::uint16_t* vh = v_caches_[slot][l].data() + kvh * kv_seq_cap_ * hd;
        ops::gqaAttentionGroupF16(
            q_.data() + t * q_dim, kh, vh, valid_len,
            1, qh, hd, attn_scale, attn_.data() + t * q_dim);
      });
    }

    // 2e. Quantize attn_ & O_proj.
    pool_->parallelFor(M, [&](std::size_t t) {
      ops::quantizeRowBlock64EvenOdd(
          attn_.data() + t * q_dim, q_dim,
          xq_eo_.data() + t * q_dim, xs_eo_.data() + t * nb_q, xsum8_.data() + t * nb_q);
    });
    pool_->parallelRange(H, 4, [&](std::size_t rb, std::size_t re) {
      ops::matmulQ4Block64Range(
          xq_eo_.data(), xs_eo_.data(), xsum8_.data(), M, q_dim,
          ly.o_q4, ly.o_s, false, nullptr, rb, re, branch_.data(), H);
    });

    // 2f. SkipRMSNorm -> ln2 + QuantizeQ8.
    pool_->parallelFor(M, [&](std::size_t t) {
      float* nrm = normed_.data() + t * H;
      ops::skipRmsNormRow(hidden_.data() + t * H, branch_.data() + t * H, ly.ln2, H, eps, nrm);
      ops::quantizeRowBlock64EvenOdd(
          nrm, H, xq_eo_.data() + t * H, xs_eo_.data() + t * nb_h, xsum8_.data() + t * nb_h);
    });

    // 2g. Dense / Shared Expert FFN.
    pool_->parallelRange(2 * inter, 4, [&](std::size_t rb, std::size_t re) {
      ops::matmulQ4Block64Range(
          xq_eo_.data(), xs_eo_.data(), xsum8_.data(), M, H,
          ly.gu_q4, ly.gu_s, false, nullptr, rb, re, gu_.data(), 2 * inter);
    });
    ops::swiglu(gu_.data(), M, inter, act_.data(), par);
    pool_->parallelFor(M, [&](std::size_t t) {
      ops::quantizeRowBlock64EvenOdd(
          act_.data() + t * inter, inter,
          xq_eo_.data() + t * inter, xs_eo_.data() + t * nb_i, xsum8_.data() + t * nb_i);
    });
    pool_->parallelRange(H, 4, [&](std::size_t rb, std::size_t re) {
      ops::matmulQ4Block64Range(
          xq_eo_.data(), xs_eo_.data(), xsum8_.data(), M, inter,
          ly.d_q4, ly.d_s, false, nullptr, rb, re, branch_.data(), H);
    });

    // 2h. Optional MoE layer (Sigmoid + bias -> Top-K -> unbiased norm * route_scale).
    if (ly.is_moe) {
      const auto& hdr = moe_archive_->header();
      const std::size_t E = hdr.numExperts;
      const std::size_t moe_I = hdr.moeInterSize;
      const std::size_t top_k = static_cast<std::size_t>(cfg_.numExpertsPerTok > 0 ? cfg_.numExpertsPerTok : static_cast<int>(hdr.topK));
      const float route_scale = cfg_.routerScalingFactor > 0.0f ? cfg_.routerScalingFactor : hdr.routeScale;
      const bool is_q4 = (hdr.bits == 4);
      const bool fp16_sc = moe_archive_->isFp16Scales();
      const bool fused_gu = moe_archive_->isFusedGateUp();
      const std::uint8_t* layer_base = moe_archive_->base() + hdr.layerOffsets[l];
      const std::size_t expert_stride = moe_archive_->expertStride();
      const std::size_t gate_q_bytes = moe_archive_->gateQBytes();
      const std::size_t gate_bytes = moe_archive_->gateBytes();
      const std::size_t up_q_bytes = moe_archive_->upQBytes();
      const std::size_t up_bytes = moe_archive_->upBytes();
      const std::size_t down_q_bytes = moe_archive_->downQBytes();
      const std::size_t nb_mi = moe_I / 64;

      pool_->parallelFor(M, [&](std::size_t t) {
        if (is_q4) {
          ops::quantizeRowBlock64EvenOdd(
              normed_.data() + t * H, H,
              moe_xq_.data() + t * H, moe_xs_.data() + t * nb_h, moe_xsum_.data() + t * nb_h);
        } else {
          ops::quantizeRowBlock64Mod4(
              normed_.data() + t * H, H,
              moe_xq_.data() + t * H, moe_xs_.data() + t * nb_h, moe_xsum_.data() + t * nb_h);
        }
      });

      struct RouteEntry {
        std::size_t token;
        float weight;
      };
      std::vector<std::vector<RouteEntry>> expert_tokens(E);
      std::vector<float> probs(M * E);
      for (std::size_t t = 0; t < M; ++t) {
        const float* x = normed_.data() + t * H;
        for (std::size_t e = 0; e < E; ++e) {
          const float logit = dotF32Portable(ly.router_w + e * H, x, H);
          probs[t * E + e] = 1.0f / (1.0f + std::exp(-logit));
        }
        std::vector<std::size_t> indices(E);
        for (std::size_t e = 0; e < E; ++e) indices[e] = e;
        std::partial_sort(
            indices.begin(), indices.begin() + static_cast<std::ptrdiff_t>(top_k), indices.end(),
            [&](std::size_t a, std::size_t b) {
              const float ba = ly.router_bias ? ly.router_bias[a] : 0.0f;
              const float bb = ly.router_bias ? ly.router_bias[b] : 0.0f;
              const float sa = probs[t * E + a] + ba;
              const float sb = probs[t * E + b] + bb;
              if (sa != sb) return sa > sb;
              return a < b;
            });
        float sum_p = 0.0f;
        for (std::size_t k = 0; k < top_k; ++k) sum_p += probs[t * E + indices[k]];
        const float norm = sum_p > 0.0f ? (route_scale / sum_p) : (route_scale / static_cast<float>(top_k));
        for (std::size_t k = 0; k < top_k; ++k) {
          const std::size_t e = indices[k];
          expert_tokens[e].push_back({t, probs[t * E + e] * norm});
        }
      }

      std::vector<std::size_t> active_experts;
      active_experts.reserve(E);
      for (std::size_t e = 0; e < E; ++e) {
        if (!expert_tokens[e].empty()) active_experts.push_back(e);
      }

      const std::size_t kActive = active_experts.size();
      std::vector<std::size_t> expert_out_offsets(kActive + 1, 0);
      for (std::size_t idx = 0; idx < kActive; ++idx) {
        expert_out_offsets[idx + 1] = expert_out_offsets[idx] + expert_tokens[active_experts[idx]].size();
      }
      std::vector<float> partials(expert_out_offsets.back() * H);

      const std::int8_t* xq_src = moe_xq_.data();
      const float* xs_src = moe_xs_.data();
      const std::int32_t* xsum_src = moe_xsum_.data();

      pool_->parallelFor(kActive, [&](std::size_t idx) {
        const std::size_t e = active_experts[idx];
        const auto& entries = expert_tokens[e];
        const std::size_t Me = entries.size();
        const std::uint8_t* e_base = layer_base + e * expert_stride;
        float* out_slice = partials.data() + expert_out_offsets[idx] * H;

        std::vector<std::int8_t> ex_q(Me * H);
        std::vector<float> ex_s(Me * nb_h);
        std::vector<std::int32_t> ex_sum(Me * nb_h);
        for (std::size_t j = 0; j < Me; ++j) {
          const std::size_t tok = entries[j].token;
          std::memcpy(ex_q.data() + j * H, xq_src + tok * H, H);
          std::memcpy(ex_s.data() + j * nb_h, xs_src + tok * nb_h, nb_h * sizeof(float));
          std::memcpy(ex_sum.data() + j * nb_h, xsum_src + tok * nb_h, nb_h * sizeof(std::int32_t));
        }

        std::vector<float> e_gu(Me * 2 * moe_I);
        std::vector<float> e_act(Me * moe_I);
        std::vector<std::int8_t> ea_q(Me * moe_I);
        std::vector<float> ea_s(Me * nb_mi);
        std::vector<std::int32_t> ea_sum(Me * nb_mi);

        if (fused_gu) {
          const std::uint8_t* gu_q = e_base;
          const void* gu_s = gu_q + gate_q_bytes;
          if (is_q4) {
            ops::matmulQ4Block64Range(ex_q.data(), ex_s.data(), ex_sum.data(), Me, H,
                                      gu_q, gu_s, fp16_sc, nullptr, 0, 2 * moe_I, e_gu.data(), 2 * moe_I);
          } else {
            ops::matmulQ2Block64Range(ex_q.data(), ex_s.data(), ex_sum.data(), Me, H,
                                      gu_q, gu_s, fp16_sc, nullptr, 0, 2 * moe_I, e_gu.data(), 2 * moe_I);
          }
        } else {
          const std::uint8_t* gate_q = e_base;
          const void* gate_s = gate_q + gate_q_bytes;
          const std::uint8_t* up_q = e_base + gate_bytes;
          const void* up_s = up_q + up_q_bytes;
          if (is_q4) {
            ops::matmulQ4Block64Range(ex_q.data(), ex_s.data(), ex_sum.data(), Me, H,
                                      gate_q, gate_s, fp16_sc, nullptr, 0, moe_I, e_gu.data(), 2 * moe_I);
            ops::matmulQ4Block64Range(ex_q.data(), ex_s.data(), ex_sum.data(), Me, H,
                                      up_q, up_s, fp16_sc, nullptr, 0, moe_I, e_gu.data() + moe_I, 2 * moe_I);
          } else {
            ops::matmulQ2Block64Range(ex_q.data(), ex_s.data(), ex_sum.data(), Me, H,
                                      gate_q, gate_s, fp16_sc, nullptr, 0, moe_I, e_gu.data(), 2 * moe_I);
            ops::matmulQ2Block64Range(ex_q.data(), ex_s.data(), ex_sum.data(), Me, H,
                                      up_q, up_s, fp16_sc, nullptr, 0, moe_I, e_gu.data() + moe_I, 2 * moe_I);
          }
        }

        ops::swiglu(e_gu.data(), Me, moe_I, e_act.data());
        for (std::size_t j = 0; j < Me; ++j) {
          if (is_q4) {
            ops::quantizeRowBlock64EvenOdd(e_act.data() + j * moe_I, moe_I, ea_q.data() + j * moe_I, ea_s.data() + j * nb_mi, ea_sum.data() + j * nb_mi);
          } else {
            ops::quantizeRowBlock64Mod4(e_act.data() + j * moe_I, moe_I, ea_q.data() + j * moe_I, ea_s.data() + j * nb_mi, ea_sum.data() + j * nb_mi);
          }
        }

        const std::uint8_t* down_q = e_base + gate_bytes + up_bytes;
        const void* down_s = down_q + down_q_bytes;
        if (is_q4) {
          ops::matmulQ4Block64Range(ea_q.data(), ea_s.data(), ea_sum.data(), Me, moe_I,
                                    down_q, down_s, fp16_sc, nullptr, 0, H, out_slice, H);
        } else {
          ops::matmulQ2Block64Range(ea_q.data(), ea_s.data(), ea_sum.data(), Me, moe_I,
                                    down_q, down_s, fp16_sc, nullptr, 0, H, out_slice, H);
        }
      });

      for (std::size_t idx = 0; idx < kActive; ++idx) {
        const auto& entries = expert_tokens[active_experts[idx]];
        const std::size_t base_off = expert_out_offsets[idx];
        for (std::size_t j = 0; j < entries.size(); ++j) {
          const float w = entries[j].weight;
          const float* p = partials.data() + (base_off + j) * H;
          float* dst = branch_.data() + entries[j].token * H;
          for (std::size_t h = 0; h < H; ++h) dst[h] += w * p[h];
        }
      }

      moe_archive_->recordLayerAccess(l, mem_limit_mb_);
    }

    // 2i. Post-FFN SkipRMSNorm -> next layer ln1 (or final_ln_).
    const float* next_ln = (l + 1 < L) ? layers_[l + 1].ln1 : final_ln_;
    pool_->parallelFor(M, [&](std::size_t t) {
      float* nrm = normed_.data() + t * H;
      ops::skipRmsNormRow(hidden_.data() + t * H, branch_.data() + t * H, next_ln, H, eps, nrm);
      if (l + 1 < L || num_lm > 0) {
        ops::quantizeRowBlock64EvenOdd(
            nrm, H, xq_eo_.data() + t * H, xs_eo_.data() + t * nb_h, xsum8_.data() + t * nb_h);
      }
    });
  }

  // 3. Shortlist LM Head Q4 + Argmax on requested token indices.
  if (num_lm > 0 && out_next_tokens) {
    std::vector<const float*> row_fp32(num_lm);
    std::vector<const std::int8_t*> row_q(num_lm);
    std::vector<const float*> row_s(num_lm);
    std::vector<const std::int32_t*> row_sum(num_lm);
    for (std::size_t i = 0; i < num_lm; ++i) {
      const std::size_t tidx = lm_token_indices[i];
      row_fp32[i] = normed_.data() + tidx * H;
      row_q[i] = xq_eo_.data() + tidx * H;
      row_s[i] = xs_eo_.data() + tidx * nb_h;
      row_sum[i] = xsum8_.data() + tidx * nb_h;
    }
    ops::shortlistLmHeadQ4Quantized(
        row_fp32.data(), row_q.data(), row_s.data(), row_sum.data(),
        lm_pen_bits, lm_extra_pen, lm_extra_pen_count, num_lm,
        lm_q4_, lm_s_, H, V, shortlist_ids, N_short, rep_penalty, out_next_tokens, par);
  }
}

LlmTranslateResult DirectCpuLlmEngine::translate(const LlmTranslateRequest& req) {
  if (!initialized_) throw std::runtime_error("LLM session is closed");
  if (req.prefixIds.empty() && req.suffixIds.empty()) {
    throw std::invalid_argument("DirectCpuLlmEngine::translate requires non-empty prefixIds or suffixIds");
  }
  const auto t_start = std::chrono::steady_clock::now();

  LlmBatchTranslateRequest breq;
  breq.sharedPrefixIds = req.prefixIds;
  breq.shortlistIds = req.shortlistIds;
  breq.eosTokenId = req.eosTokenId;
  breq.stopTokenIds = req.stopTokenIds;
  breq.repetitionPenalty = req.repetitionPenalty;
  breq.ngramSpeculative = req.ngramSpeculative;
  breq.specDraftLen = req.specDraftLen;
  LlmBatchTranslateItem item;
  item.suffixIds = req.suffixIds;
  item.draftIds = req.draftIds;
  item.maxNewTokens = req.maxNewTokens;
  breq.items.push_back(std::move(item));

  // If req.penalizedIds was passed explicitly, apply via temporary pre-marking inside translateBatch?
  // Note: translateBatch accepts optional initial penalizedIds internally or we handle it cleanly.
  if (req.penalizedIds.empty()) {
    auto bres = translateBatch(breq);
    LlmTranslateResult res;
    res.tokens = std::move(bres.tokens[0]);
    res.stats.prefixHit = bres.stats.prefixHit;
    res.stats.forwardCalls = bres.stats.forwardCalls;
    res.stats.promptTokens = bres.stats.promptTokens;
    res.stats.generatedTokens = bres.stats.generatedTokens;
    res.stats.acceptedDraftTokens = bres.stats.acceptedDraftTokens;
    res.stats.speculativeSteps = bres.stats.forwardCalls > 0 ? bres.stats.forwardCalls - 1 : 0;
    res.stats.ttftMs = bres.stats.ttftMs;
    res.stats.totalMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    return res;
  }

  // Handle explicit penalizedIds for single-request compatibility.
  // Reuses the same engine primitives with active spin pool.
  struct SpinGuard {
    SpinBarrierPool* p;
    explicit SpinGuard(SpinBarrierPool* pool) : p(pool) { if (p) p->setSpinning(true); }
    ~SpinGuard() { if (p) p->setSpinning(false); }
  } spin_guard(pool_.get());

  std::vector<std::int32_t> eff_prefix;
  eff_prefix.reserve(req.prefixIds.size());
  for (auto v : req.prefixIds) eff_prefix.push_back(static_cast<std::int32_t>(v));
  std::vector<std::int32_t> eff_suffix;
  eff_suffix.reserve(req.suffixIds.size());
  for (auto v : req.suffixIds) eff_suffix.push_back(static_cast<std::int32_t>(v));
  if (eff_suffix.empty()) {
    eff_suffix.push_back(eff_prefix.back());
    eff_prefix.pop_back();
  }

  const std::size_t prompt_len = eff_prefix.size() + eff_suffix.size();
  const std::size_t spec_k_max = std::clamp<std::size_t>(req.specDraftLen, 0, 16);
  ensureKvSlotsAndSeq(1, prompt_len + std::max<std::size_t>(1, req.maxNewTokens) + spec_k_max + 4);

  const float rep_penalty = req.repetitionPenalty > 0.0f
      ? req.repetitionPenalty
      : (cfg_.recommendedRepetitionPenalty > 0.0f ? cfg_.recommendedRepetitionPenalty : 1.0f);
  const std::size_t V = static_cast<std::size_t>(cfg_.vocabSize);
  const std::size_t bitset_words = (V + 63) / 64;
  std::vector<std::uint64_t> pen_bits(bitset_words, 0);
  auto markPen = [&](std::int32_t tok) {
    if (tok >= 0 && static_cast<std::size_t>(tok) < V) {
      pen_bits[static_cast<std::size_t>(tok) >> 6] |= (std::uint64_t{1} << (tok & 63));
    }
  };
  for (std::int32_t tok : req.penalizedIds) markPen(tok);

  LlmTranslateResult res;
  res.stats.promptTokens = prompt_len;
  std::size_t past_len = 0;

  if (!eff_prefix.empty()) {
    const std::uint64_t h = gpu::hashPrefix32(eff_prefix);
    const PrefixEntry* hit = prefix_cache_capacity_ > 0 ? lookupPrefix(eff_prefix, h) : nullptr;
    if (hit) {
      res.stats.prefixHit = true;
      restorePrefixToSlot(0, *hit);
      past_len = eff_prefix.size();
    } else {
      const std::size_t plen = eff_prefix.size();
      std::vector<std::int64_t> ppos(plen);
      std::vector<std::size_t> pslot(plen, 0);
      std::vector<std::size_t> pwpos(plen);
      for (std::size_t i = 0; i < plen; ++i) { ppos[i] = static_cast<std::int64_t>(i); pwpos[i] = i; }
      forwardTokens(eff_prefix.data(), ppos.data(), pslot.data(), pwpos.data(), plen,
                    nullptr, nullptr, nullptr, nullptr, 0,
                    req.shortlistIds.data(), req.shortlistIds.size(), rep_penalty, nullptr);
      res.stats.forwardCalls++;
      past_len = plen;
      if (prefix_cache_capacity_ > 0) insertPrefix(capturePrefixFromSlot(0, eff_prefix, h));
    }
    for (std::int32_t tok : eff_prefix) markPen(tok);
  }

  const std::size_t slen = eff_suffix.size();
  std::vector<std::int64_t> spos(slen);
  std::vector<std::size_t> sslot(slen, 0);
  std::vector<std::size_t> swpos(slen);
  for (std::size_t i = 0; i < slen; ++i) {
    spos[i] = static_cast<std::int64_t>(past_len + i);
    swpos[i] = past_len + i;
  }
  const std::size_t lm_idx = slen - 1;
  const std::uint64_t* pen_ptr = pen_bits.data();
  const std::int32_t* extra_ptr = eff_suffix.data();
  const std::size_t extra_cnt = slen;
  std::int32_t current_tok = 0;
  forwardTokens(eff_suffix.data(), spos.data(), sslot.data(), swpos.data(), slen,
                &lm_idx, &pen_ptr, &extra_ptr, &extra_cnt, 1,
                req.shortlistIds.data(), req.shortlistIds.size(), rep_penalty, &current_tok);
  res.stats.forwardCalls++;
  past_len += slen;
  for (std::int32_t tok : eff_suffix) markPen(tok);

  res.stats.ttftMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();

  std::unordered_set<std::int32_t> stop_set;
  for (auto s : req.stopTokenIds) stop_set.insert(static_cast<std::int32_t>(s));
  const std::int32_t eos_id = static_cast<std::int32_t>(req.eosTokenId);
  auto is_stop = [&](std::int32_t tok) { return tok == eos_id || stop_set.count(tok) != 0; };

  gpu::DraftSubsequenceMatcher matcher;
  matcher.reset(req.draftIds);
  std::vector<std::int32_t> draft_tokens, step_inputs, next_buf;
  std::vector<std::int64_t> step_pos;
  std::vector<std::size_t> step_slot, step_wpos, lm_indices;
  std::vector<const std::uint64_t*> lm_pens;
  std::vector<const std::int32_t*> lm_extras;
  std::vector<std::size_t> lm_extra_cnts;

  while (!is_stop(current_tok) && res.tokens.size() < req.maxNewTokens) {
    const std::int32_t prev_tok = res.tokens.empty() ? 0 : res.tokens.back();
    const bool has_prev = !res.tokens.empty();
    res.tokens.push_back(current_tok);
    if (res.tokens.size() >= req.maxNewTokens) break;

    const std::size_t rem = req.maxNewTokens - res.tokens.size();
    const std::size_t k_budget = std::min(spec_k_max, rem);
    draft_tokens.clear();
    bool from_bergamot = false;
    if (k_budget > 0 && !matcher.empty()) {
      from_bergamot = matcher.propose(prev_tok, has_prev, current_tok, k_budget, is_stop, draft_tokens);
    }
    if (draft_tokens.empty() && k_budget > 0 && req.ngramSpeculative) {
      gpu::findNgramDraft32(eff_suffix, res.tokens, k_budget, eos_id, stop_set, draft_tokens);
    }

    const std::size_t K = draft_tokens.size();
    const std::size_t S = 1 + K;
    step_inputs.resize(S);
    step_pos.resize(S);
    step_slot.assign(S, 0);
    step_wpos.resize(S);
    lm_indices.resize(S);
    lm_pens.assign(S, pen_bits.data());
    lm_extras.resize(S);
    lm_extra_cnts.resize(S);
    step_inputs[0] = current_tok;
    step_pos[0] = static_cast<std::int64_t>(past_len);
    step_wpos[0] = past_len;
    lm_indices[0] = 0;
    lm_extras[0] = step_inputs.data();
    lm_extra_cnts[0] = 1;
    for (std::size_t i = 0; i < K; ++i) {
      step_inputs[1 + i] = draft_tokens[i];
      step_pos[1 + i] = static_cast<std::int64_t>(past_len + 1 + i);
      step_wpos[1 + i] = past_len + 1 + i;
      lm_indices[1 + i] = 1 + i;
      lm_extras[1 + i] = step_inputs.data();
      lm_extra_cnts[1 + i] = 2 + i;
    }

    next_buf.resize(S);
    forwardTokens(step_inputs.data(), step_pos.data(), step_slot.data(), step_wpos.data(), S,
                  lm_indices.data(), lm_pens.data(), lm_extras.data(), lm_extra_cnts.data(), S,
                  req.shortlistIds.data(), req.shortlistIds.size(), rep_penalty, next_buf.data());
    res.stats.forwardCalls++;
    if (K > 0) res.stats.speculativeSteps++;

    std::size_t accepted = 0;
    std::int32_t bonus_tok = next_buf[0];
    for (std::size_t i = 0; i < K; ++i) {
      if (next_buf[i] == draft_tokens[i]) {
        ++accepted;
        bonus_tok = next_buf[i + 1];
      } else {
        bonus_tok = next_buf[i];
        break;
      }
    }
    past_len += 1 + accepted;
    for (std::size_t i = 0; i < 1 + accepted; ++i) markPen(step_inputs[i]);
    for (std::size_t i = 0; i < accepted; ++i) res.tokens.push_back(draft_tokens[i]);
    res.stats.acceptedDraftTokens += accepted;
    if (from_bergamot) matcher.advance(accepted);
    if (res.tokens.size() >= req.maxNewTokens) break;
    current_tok = bonus_tok;
  }

  res.stats.generatedTokens = res.tokens.size();
  res.stats.totalMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
  return res;
}

LlmBatchTranslateResult DirectCpuLlmEngine::translateBatch(const LlmBatchTranslateRequest& req) {
  if (!initialized_) throw std::runtime_error("LLM session is closed");
  if (req.items.empty()) throw std::invalid_argument("translateBatch requires non-empty items");

  struct SpinGuard {
    SpinBarrierPool* p;
    explicit SpinGuard(SpinBarrierPool* pool) : p(pool) { if (p) p->setSpinning(true); }
    ~SpinGuard() { if (p) p->setSpinning(false); }
  } spin_guard(pool_.get());

  const auto t_start = std::chrono::steady_clock::now();
  const std::size_t B = req.items.size();
  const std::size_t spec_k_max = std::clamp<std::size_t>(req.specDraftLen, 0, 16);
  const float rep_penalty = req.repetitionPenalty > 0.0f
      ? req.repetitionPenalty
      : (cfg_.recommendedRepetitionPenalty > 0.0f ? cfg_.recommendedRepetitionPenalty : 1.0f);

  std::vector<std::int32_t> eff_prefix;
  eff_prefix.reserve(req.sharedPrefixIds.size());
  for (auto v : req.sharedPrefixIds) eff_prefix.push_back(static_cast<std::int32_t>(v));

  std::vector<std::vector<std::int32_t>> eff_suffixes(B);
  std::size_t max_item_need = 0;
  std::size_t total_prompt = 0;
  for (std::size_t i = 0; i < B; ++i) {
    if (req.items[i].suffixIds.empty() && eff_prefix.empty()) {
      throw std::invalid_argument("translateBatch item has empty suffixIds with empty sharedPrefixIds");
    }
    eff_suffixes[i].reserve(req.items[i].suffixIds.size());
    for (auto v : req.items[i].suffixIds) eff_suffixes[i].push_back(static_cast<std::int32_t>(v));
  }
  if (!eff_prefix.empty()) {
    bool any_empty = false;
    for (std::size_t i = 0; i < B; ++i) {
      if (eff_suffixes[i].empty()) any_empty = true;
    }
    if (any_empty) {
      const std::int32_t last_p = eff_prefix.back();
      eff_prefix.pop_back();
      for (std::size_t i = 0; i < B; ++i) {
        if (eff_suffixes[i].empty()) {
          eff_suffixes[i].push_back(last_p);
        } else {
          eff_suffixes[i].insert(eff_suffixes[i].begin(), last_p);
        }
      }
    }
  }

  for (std::size_t i = 0; i < B; ++i) {
    total_prompt += eff_prefix.size() + eff_suffixes[i].size();
    max_item_need = std::max(max_item_need,
        eff_prefix.size() + eff_suffixes[i].size() + std::max<std::size_t>(1, req.items[i].maxNewTokens) + spec_k_max + 4);
  }
  ensureKvSlotsAndSeq(B, max_item_need);

  LlmBatchTranslateResult res;
  res.tokens.resize(B);
  res.stats.promptTokens = total_prompt;

  const std::size_t V = static_cast<std::size_t>(cfg_.vocabSize);
  const std::size_t bitset_words = (V + 63) / 64;
  std::vector<std::uint64_t> base_pen_bits(bitset_words, 0);
  auto markBit = [&](std::vector<std::uint64_t>& bits, std::int32_t tok) {
    if (tok >= 0 && static_cast<std::size_t>(tok) < V) {
      bits[static_cast<std::size_t>(tok) >> 6] |= (std::uint64_t{1} << (tok & 63));
    }
  };

  std::size_t prefix_len = eff_prefix.size();
  if (prefix_len > 0) {
    const std::uint64_t h = gpu::hashPrefix32(eff_prefix);
    const PrefixEntry* hit = prefix_cache_capacity_ > 0 ? lookupPrefix(eff_prefix, h) : nullptr;
    if (hit) {
      res.stats.prefixHit = true;
      restorePrefixToSlot(0, *hit);
    } else {
      std::vector<std::int64_t> ppos(prefix_len);
      std::vector<std::size_t> pslot(prefix_len, 0);
      std::vector<std::size_t> pwpos(prefix_len);
      for (std::size_t i = 0; i < prefix_len; ++i) { ppos[i] = static_cast<std::int64_t>(i); pwpos[i] = i; }
      forwardTokens(eff_prefix.data(), ppos.data(), pslot.data(), pwpos.data(), prefix_len,
                    nullptr, nullptr, nullptr, nullptr, 0,
                    req.shortlistIds.data(), req.shortlistIds.size(), rep_penalty, nullptr);
      res.stats.forwardCalls++;
      if (prefix_cache_capacity_ > 0) insertPrefix(capturePrefixFromSlot(0, eff_prefix, h));
    }
    for (std::size_t s = 1; s < B; ++s) {
      copySlotPrefix(s, 0, prefix_len);
    }
    for (std::int32_t tok : eff_prefix) markBit(base_pen_bits, tok);
  }

  // Packed multi-sequence suffix prefill.
  std::vector<std::vector<std::uint64_t>> slot_pen_bits(B, base_pen_bits);
  std::vector<std::int32_t> pack_toks;
  std::vector<std::int64_t> pack_pos;
  std::vector<std::size_t> pack_slot, pack_wpos, pack_lm_idx;
  std::vector<const std::uint64_t*> pack_lm_pens(B);
  std::vector<const std::int32_t*> pack_lm_extras(B);
  std::vector<std::size_t> pack_lm_extra_cnts(B);
  std::vector<std::size_t> past_lens(B, prefix_len);

  for (std::size_t i = 0; i < B; ++i) {
    const auto& suf = eff_suffixes[i];
    for (std::size_t j = 0; j < suf.size(); ++j) {
      pack_toks.push_back(suf[j]);
      pack_pos.push_back(static_cast<std::int64_t>(prefix_len + j));
      pack_slot.push_back(i);
      pack_wpos.push_back(prefix_len + j);
    }
    pack_lm_idx.push_back(pack_toks.size() - 1);
    pack_lm_pens[i] = slot_pen_bits[i].data();
    pack_lm_extras[i] = suf.data();
    pack_lm_extra_cnts[i] = suf.size();
    past_lens[i] += suf.size();
  }

  std::vector<std::int32_t> cur_toks(B, 0);
  forwardTokens(pack_toks.data(), pack_pos.data(), pack_slot.data(), pack_wpos.data(), pack_toks.size(),
                pack_lm_idx.data(), pack_lm_pens.data(), pack_lm_extras.data(), pack_lm_extra_cnts.data(), B,
                req.shortlistIds.data(), req.shortlistIds.size(), rep_penalty, cur_toks.data());
  res.stats.forwardCalls++;
  res.stats.ttftMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
  for (std::size_t i = 0; i < B; ++i) {
    for (std::int32_t tok : eff_suffixes[i]) markBit(slot_pen_bits[i], tok);
  }

  std::unordered_set<std::int32_t> stop_set;
  for (auto s : req.stopTokenIds) stop_set.insert(static_cast<std::int32_t>(s));
  const std::int32_t eos_id = static_cast<std::int32_t>(req.eosTokenId);
  auto is_stop = [&](std::int32_t tok) { return tok == eos_id || stop_set.count(tok) != 0; };

  std::vector<gpu::DraftSubsequenceMatcher> matchers(B);
  for (std::size_t i = 0; i < B; ++i) matchers[i].reset(req.items[i].draftIds);

  std::vector<std::size_t> active_slots;
  active_slots.reserve(B);
  for (std::size_t i = 0; i < B; ++i) {
    if (!is_stop(cur_toks[i]) && req.items[i].maxNewTokens > 0) {
      active_slots.push_back(i);
    }
  }

  std::vector<std::vector<std::int32_t>> slot_drafts(B);
  std::vector<bool> slot_from_bergamot(B, false);
  std::vector<std::int32_t> step_toks, step_next;
  std::vector<std::int64_t> step_pos;
  std::vector<std::size_t> step_slot, step_wpos, step_lm_idx, step_lm_extra_cnt;
  std::vector<const std::uint64_t*> step_lm_pen;
  std::vector<const std::int32_t*> step_lm_extra;
  std::vector<std::size_t> slot_step_offset(B);
  std::vector<std::size_t> slot_step_len(B);

  while (!active_slots.empty()) {
    step_toks.clear();
    step_pos.clear();
    step_slot.clear();
    step_wpos.clear();
    step_lm_idx.clear();
    step_lm_pen.clear();
    step_lm_extra.clear();
    step_lm_extra_cnt.clear();

    std::vector<std::size_t> run_slots;
    run_slots.reserve(active_slots.size());
    for (std::size_t s : active_slots) {
      const std::int32_t prev_tok = res.tokens[s].empty() ? 0 : res.tokens[s].back();
      const bool has_prev = !res.tokens[s].empty();
      res.tokens[s].push_back(cur_toks[s]);
      if (res.tokens[s].size() >= req.items[s].maxNewTokens) continue;
      run_slots.push_back(s);

      const std::size_t rem = req.items[s].maxNewTokens - res.tokens[s].size();
      const std::size_t k_budget = std::min(spec_k_max, rem);
      slot_drafts[s].clear();
      slot_from_bergamot[s] = false;
      if (k_budget > 0 && !matchers[s].empty()) {
        slot_from_bergamot[s] = matchers[s].propose(
            prev_tok, has_prev, cur_toks[s], k_budget, is_stop, slot_drafts[s]);
      }
      if (slot_drafts[s].empty() && k_budget > 0 && req.ngramSpeculative && active_slots.size() <= 4) {
        gpu::findNgramDraft32(eff_suffixes[s], res.tokens[s], k_budget, eos_id, stop_set, slot_drafts[s]);
      }
    }

    if (run_slots.empty()) break;

    for (std::size_t s : run_slots) {
      const std::size_t K = slot_drafts[s].size();
      const std::size_t off = step_toks.size();
      slot_step_offset[s] = off;
      slot_step_len[s] = 1 + K;
      step_toks.push_back(cur_toks[s]);
      step_pos.push_back(static_cast<std::int64_t>(past_lens[s]));
      step_slot.push_back(s);
      step_wpos.push_back(past_lens[s]);
      for (std::size_t i = 0; i < K; ++i) {
        step_toks.push_back(slot_drafts[s][i]);
        step_pos.push_back(static_cast<std::int64_t>(past_lens[s] + 1 + i));
        step_slot.push_back(s);
        step_wpos.push_back(past_lens[s] + 1 + i);
      }
    }

    const std::size_t total_step_tokens = step_toks.size();
    for (std::size_t s : run_slots) {
      const std::size_t off = slot_step_offset[s];
      const std::size_t len = slot_step_len[s];
      for (std::size_t i = 0; i < len; ++i) {
        step_lm_idx.push_back(off + i);
        step_lm_pen.push_back(slot_pen_bits[s].data());
        step_lm_extra.push_back(step_toks.data() + off);
        step_lm_extra_cnt.push_back(i + 1);
      }
    }

    step_next.resize(total_step_tokens);
    forwardTokens(step_toks.data(), step_pos.data(), step_slot.data(), step_wpos.data(), total_step_tokens,
                  step_lm_idx.data(), step_lm_pen.data(), step_lm_extra.data(), step_lm_extra_cnt.data(), total_step_tokens,
                  req.shortlistIds.data(), req.shortlistIds.size(), rep_penalty, step_next.data());
    res.stats.forwardCalls++;

    active_slots.clear();
    for (std::size_t s : run_slots) {
      const std::size_t off = slot_step_offset[s];
      const std::size_t K = slot_drafts[s].size();
      std::size_t accepted = 0;
      std::int32_t bonus_tok = step_next[off];
      for (std::size_t i = 0; i < K; ++i) {
        if (step_next[off + i] == slot_drafts[s][i]) {
          ++accepted;
          bonus_tok = step_next[off + i + 1];
        } else {
          bonus_tok = step_next[off + i];
          break;
        }
      }
      past_lens[s] += 1 + accepted;
      for (std::size_t i = 0; i < 1 + accepted; ++i) markBit(slot_pen_bits[s], step_toks[off + i]);
      for (std::size_t i = 0; i < accepted; ++i) res.tokens[s].push_back(slot_drafts[s][i]);
      res.stats.acceptedDraftTokens += accepted;
      if (slot_from_bergamot[s]) matchers[s].advance(accepted);
      cur_toks[s] = bonus_tok;
      if (!is_stop(bonus_tok) && res.tokens[s].size() < req.items[s].maxNewTokens) {
        active_slots.push_back(s);
      }
    }
  }

  for (std::size_t i = 0; i < B; ++i) res.stats.generatedTokens += res.tokens[i].size();
  res.stats.totalMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
  return res;
}

}  // namespace mtran::hy_mt3
