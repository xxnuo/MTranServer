#include "cpu_llm.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#elif defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace mtran::hy_mt3 {

namespace {

inline void cpuPause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
  _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(_MSC_VER) && !defined(__clang__)
  __yield();
#else
  asm volatile("yield" ::: "memory");
#endif
#else
  std::this_thread::yield();
#endif
}

float readEnvFloat(const char* name, float def_val) noexcept {
  const char* env = std::getenv(name);
  if (!env || !*env) return def_val;
  char* end = nullptr;
  const float v = std::strtof(env, &end);
  if (end == env || !std::isfinite(v)) return def_val;
  return v;
}

int readEnvInt(const char* name, int def_val) noexcept {
  const char* env = std::getenv(name);
  if (!env || !*env) return def_val;
  char* end = nullptr;
  const long v = std::strtol(env, &end, 10);
  if (end == env) return def_val;
  return static_cast<int>(v);
}

struct HybridCpuTopology {
  std::vector<int> pcore_phys_cpus;
  std::vector<int> ecore_phys_cpus;
  std::vector<int> worker_cpus;
};

#if defined(__linux__)
bool readSysfsLine(const char* path, char* buf, std::size_t buf_size) noexcept {
  std::FILE* f = std::fopen(path, "r");
  if (!f) return false;
  const bool ok = std::fgets(buf, static_cast<int>(buf_size), f) != nullptr;
  std::fclose(f);
  return ok;
}

std::vector<int> parseCpuList(const char* text) {
  std::vector<int> cpus;
  const char* p = text;
  while (*p) {
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ',') ++p;
    if (!*p) break;
    char* end = nullptr;
    long a = std::strtol(p, &end, 10);
    if (end == p) break;
    p = end;
    long b = a;
    if (*p == '-') {
      ++p;
      b = std::strtol(p, &end, 10);
      if (end == p) break;
      p = end;
    }
    if (a >= 0 && b >= a && b < CPU_SETSIZE) {
      for (long c = a; c <= b; ++c) cpus.push_back(static_cast<int>(c));
    }
  }
  return cpus;
}

HybridCpuTopology detectHybridCpuTopology() {
  HybridCpuTopology topo;
  cpu_set_t allowed;
  CPU_ZERO(&allowed);
  const bool have_affinity = (sched_getaffinity(0, sizeof(allowed), &allowed) == 0);
  auto is_allowed = [&](int cpu) {
    return cpu >= 0 && cpu < CPU_SETSIZE && (!have_affinity || CPU_ISSET(cpu, &allowed));
  };

  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
  const int scan_limit = std::min<int>(CPU_SETSIZE, std::max<int>(static_cast<int>(hw) * 2, 256));
  std::vector<int> all_allowed;
  for (int c = 0; c < scan_limit; ++c) {
    if (is_allowed(c)) all_allowed.push_back(c);
  }
  if (all_allowed.empty()) return topo;

  char buf[4096];
  std::vector<int> pcore_candidates;
  if (readSysfsLine("/sys/devices/cpu_core/cpus", buf, sizeof(buf))) {
    for (int c : parseCpuList(buf)) {
      if (is_allowed(c)) pcore_candidates.push_back(c);
    }
  }
  if (pcore_candidates.empty()) {
    // Fallback: cpu_capacity (ARM big.LITTLE) or cpufreq/cpuinfo_max_freq.
    std::vector<std::pair<int, long>> scores;
    long max_score = -1;
    bool have_cap_or_freq = false;
    for (int c : all_allowed) {
      char path[128];
      long sc = 1024;
      std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpu_capacity", c);
      if (readSysfsLine(path, buf, sizeof(buf))) {
        sc = std::strtol(buf, nullptr, 10);
        have_cap_or_freq = true;
      } else {
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
        if (readSysfsLine(path, buf, sizeof(buf))) {
          sc = std::strtol(buf, nullptr, 10);
          have_cap_or_freq = true;
        }
      }
      max_score = std::max(max_score, sc);
      scores.push_back({c, sc});
    }
    if (have_cap_or_freq && max_score > 0) {
      for (const auto& [c, sc] : scores) {
        if (sc >= max_score) pcore_candidates.push_back(c);
      }
    } else {
      pcore_candidates = all_allowed;
    }
  }

  std::sort(pcore_candidates.begin(), pcore_candidates.end());
  pcore_candidates.erase(std::unique(pcore_candidates.begin(), pcore_candidates.end()), pcore_candidates.end());

  std::vector<bool> visited(CPU_SETSIZE, false);
  std::vector<int> pcore_ht_siblings;
  for (int c : pcore_candidates) {
    if (visited[c]) continue;
    char sib_path[128];
    std::snprintf(sib_path, sizeof(sib_path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c);
    std::vector<int> group;
    if (readSysfsLine(sib_path, buf, sizeof(buf))) {
      for (int s : parseCpuList(buf)) {
        if (std::binary_search(pcore_candidates.begin(), pcore_candidates.end(), s)) {
          group.push_back(s);
          visited[s] = true;
        }
      }
    }
    if (group.empty()) {
      group.push_back(c);
      visited[c] = true;
    }
    topo.pcore_phys_cpus.push_back(group[0]);
    topo.worker_cpus.push_back(group[0]);
    for (std::size_t i = 1; i < group.size(); ++i) pcore_ht_siblings.push_back(group[i]);
  }

  std::vector<int> ecore_phys;
  for (int c : all_allowed) {
    if (visited[c]) continue;
    char sib_path[128];
    std::snprintf(sib_path, sizeof(sib_path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c);
    std::vector<int> group;
    if (readSysfsLine(sib_path, buf, sizeof(buf))) {
      for (int s : parseCpuList(buf)) {
        if (is_allowed(s) && !std::binary_search(pcore_candidates.begin(), pcore_candidates.end(), s)) {
          group.push_back(s);
          visited[s] = true;
        }
      }
    }
    if (group.empty()) {
      group.push_back(c);
      visited[c] = true;
    }
    ecore_phys.push_back(group[0]);
    topo.ecore_phys_cpus.push_back(group[0]);
    topo.worker_cpus.push_back(group[0]);
  }
  for (int s : pcore_ht_siblings) topo.worker_cpus.push_back(s);
  return topo;
}

const HybridCpuTopology& hostTopology() {
  static const HybridCpuTopology topo = detectHybridCpuTopology();
  return topo;
}

void pinThreadToCpu(int cpu) noexcept {
  if (cpu < 0 || cpu >= CPU_SETSIZE) return;
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}
#endif

int computeAutoCpuThreads() noexcept {
#if defined(__linux__)
  const auto& topo = hostTopology();
  const std::size_t phys_total = topo.pcore_phys_cpus.size() + topo.ecore_phys_cpus.size();
  if (phys_total > 0) {
    return static_cast<int>(phys_total);
  }
#endif
  const unsigned cores = std::thread::hardware_concurrency();
  if (cores == 0) return 4;
  if (cores >= 12) {
    return std::min<int>(8, std::max<int>(1, static_cast<int>(cores) - 6));
  }
  return std::max<int>(1, static_cast<int>(cores) - 1);
}

// Subsequence draft matcher with Wave 2.2 bigram+unigram matching and gated positional skip-1 resync.
class CpuDraftMatcher {
 public:
  CpuDraftMatcher() = default;

  template <typename T>
  void reset(const std::vector<T>& draft_ids) {
    draft_.clear();
    unigram_.clear();
    bigram_.clear();
    visited_.clear();
    cursor_ = 0;
    consec_zero_skip_ = 0;
    last_was_skip1_ = false;
    backoff_one_step_ = false;
    if (draft_ids.empty()) return;
    draft_.reserve(draft_ids.size());
    for (const T& v : draft_ids) draft_.push_back(static_cast<std::int32_t>(v));
    visited_.assign(draft_.size(), 0);
    for (std::size_t i = 0; i < draft_.size(); ++i) {
      unigram_[draft_[i]].push_back(i);
      if (i > 0) {
        const std::uint64_t key =
            (static_cast<std::uint64_t>(static_cast<std::uint32_t>(draft_[i - 1])) << 32) |
            static_cast<std::uint64_t>(static_cast<std::uint32_t>(draft_[i]));
        bigram_[key].push_back(i);
      }
    }
  }

  bool empty() const noexcept { return draft_.empty(); }

  void advance(std::size_t accepted) noexcept {
    if (accepted > 0) {
      cursor_ = std::min(draft_.size(), cursor_ + accepted);
      consec_zero_skip_ = 0;
      last_was_skip1_ = false;
      backoff_one_step_ = false;
    } else if (last_was_skip1_) {
      last_was_skip1_ = false;
      ++consec_zero_skip_;
      if (consec_zero_skip_ >= 2) {
        backoff_one_step_ = true;
      }
    }
  }

  template <typename StopFn, typename OutVec>
  bool propose(
      std::int32_t prev_tok,
      bool has_prev,
      std::int32_t cur_tok,
      std::size_t k_budget,
      StopFn&& is_stop,
      OutVec& out_draft,
      bool allow_skip1 = false) {
    out_draft.clear();
    last_was_skip1_ = false;
    if (k_budget == 0 || draft_.size() < 2) return false;

    auto pickNearest = [&](const std::vector<std::size_t>& positions,
                           std::size_t max_fwd_dist,
                           bool allow_backward,
                           bool check_visited) -> std::size_t {
      auto it = std::lower_bound(positions.begin(), positions.end(), cursor_);
      for (auto fwd = it; fwd != positions.end(); ++fwd) {
        if (*fwd + 1 >= draft_.size()) break;
        if (max_fwd_dist > 0 && (*fwd - cursor_) > max_fwd_dist) break;
        if (check_visited && visited_[*fwd]) continue;
        return *fwd;
      }
      if (!allow_backward) return draft_.size();
      for (auto rev = it; rev != positions.begin();) {
        --rev;
        const std::size_t p = *rev;
        if (p + 1 >= draft_.size()) continue;
        if (check_visited && visited_[p]) continue;
        return p;
      }
      return draft_.size();
    };

    std::size_t match_pos = draft_.size();
    // 1. Prefer local forward 2-gram, then global 2-gram.
    if (has_prev) {
      const std::uint64_t key =
          (static_cast<std::uint64_t>(static_cast<std::uint32_t>(prev_tok)) << 32) |
          static_cast<std::uint64_t>(static_cast<std::uint32_t>(cur_tok));
      auto bit = bigram_.find(key);
      if (bit != bigram_.end()) {
        match_pos = pickNearest(bit->second, 32, false, false);
        if (match_pos >= draft_.size()) {
          match_pos = pickNearest(bit->second, 0, true, true);
        }
      }
    }
    // 2. Local unigram window (24) first, then forward unvisited, then backward unvisited.
    if (match_pos >= draft_.size()) {
      auto uit = unigram_.find(cur_tok);
      if (uit != unigram_.end()) {
        match_pos = pickNearest(uit->second, 24, false, false);
        if (match_pos >= draft_.size()) {
          match_pos = pickNearest(uit->second, 0, false, true);
        }
        if (match_pos >= draft_.size()) {
          match_pos = pickNearest(uit->second, 0, true, true);
        }
      }
    }

    if (match_pos + 1 < draft_.size()) {
      visited_[match_pos] = 1;
      cursor_ = match_pos + 1;
      consec_zero_skip_ = 0;
      backoff_one_step_ = false;
    } else if (allow_skip1) {
      // 3. Optional positional skip-1 resync (gated for permissive judge_margin >= 2.0 on dense).
      if (backoff_one_step_) {
        backoff_one_step_ = false;
        consec_zero_skip_ = 0;
        if (cursor_ < draft_.size()) ++cursor_;
        return false;
      }
      if (cursor_ + 1 >= draft_.size()) return false;
      cursor_ = cursor_ + 1;
      last_was_skip1_ = true;
    } else {
      return false;
    }

    const std::size_t avail = std::min(k_budget, draft_.size() - cursor_);
    for (std::size_t d = 0; d < avail; ++d) {
      const auto dt = draft_[cursor_ + d];
      if (is_stop(dt)) break;
      out_draft.push_back(static_cast<typename OutVec::value_type>(dt));
    }
    if (out_draft.empty()) {
      last_was_skip1_ = false;
      return false;
    }
    return true;
  }

 private:
  std::vector<std::int32_t> draft_;
  std::unordered_map<std::int32_t, std::vector<std::size_t>> unigram_;
  std::unordered_map<std::uint64_t, std::vector<std::size_t>> bigram_;
  std::vector<std::uint8_t> visited_;
  std::size_t cursor_ = 0;
  std::size_t consec_zero_skip_ = 0;
  bool last_was_skip1_ = false;
  bool backoff_one_step_ = false;
};

}  // namespace

class SpinBarrierPool {
 public:
  explicit SpinBarrierPool(int nthreads) : nthreads_(std::max(1, nthreads)), pcore_threads_(nthreads_) {
#if defined(__linux__)
    const auto& topo = hostTopology();
    worker_cpus_ = topo.worker_cpus;
    if (!topo.pcore_phys_cpus.empty()) {
      pcore_threads_ = std::min(nthreads_, static_cast<int>(topo.pcore_phys_cpus.size()));
    }
#endif
    inv_pcore_ = InvokerState{this, pcore_threads_};
    inv_all_ = InvokerState{this, nthreads_};
    workers_.reserve(static_cast<std::size_t>(nthreads_ - 1));
    for (int tid = 1; tid < nthreads_; ++tid) {
      workers_.emplace_back([this, tid] { workerLoop(tid); });
    }
  }

  ~SpinBarrierPool() noexcept {
    stop_.store(true, std::memory_order_seq_cst);
    keep_pcore_spinning_.store(false, std::memory_order_release);
    keep_ecore_spinning_.store(false, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(pcore_mu_);
      pcore_cv_.notify_all();
    }
    {
      std::lock_guard<std::mutex> lk(ecore_mu_);
      ecore_cv_.notify_all();
    }
    for (auto& t : workers_) {
      if (t.joinable()) t.join();
    }
  }

  int numThreads() const noexcept { return nthreads_; }
  int pcoreThreads() const noexcept { return pcore_threads_; }

  int activeWorkersForTokens(std::size_t M) const noexcept {
    return (M >= 12) ? nthreads_ : pcore_threads_;
  }

  class MainPinGuard {
   public:
    explicit MainPinGuard(const SpinBarrierPool* pool) noexcept {
#if defined(__linux__)
      if (pool && !pool->worker_cpus_.empty()) {
        CPU_ZERO(&prev_);
        if (sched_getaffinity(0, sizeof(prev_), &prev_) == 0) {
          saved_ = true;
          pinThreadToCpu(pool->worker_cpus_[0]);
        }
      }
#else
      (void)pool;
#endif
    }
    ~MainPinGuard() noexcept {
#if defined(__linux__)
      if (saved_) {
        (void)sched_setaffinity(0, sizeof(prev_), &prev_);
      }
#endif
    }
   private:
#if defined(__linux__)
    cpu_set_t prev_{};
    bool saved_ = false;
#endif
  };

  void setSpinning(bool spin, bool spin_ecores = false) noexcept {
    keep_pcore_spinning_.store(spin, std::memory_order_release);
    keep_ecore_spinning_.store(spin && spin_ecores, std::memory_order_release);
    if (spin && pcore_parked_.load(std::memory_order_seq_cst) > 0) {
      std::lock_guard<std::mutex> lk(pcore_mu_);
      pcore_cv_.notify_all();
    }
    if (spin && spin_ecores && ecore_parked_.load(std::memory_order_seq_cst) > 0) {
      std::lock_guard<std::mutex> lk(ecore_mu_);
      ecore_cv_.notify_all();
    }
  }

  template <typename Fn>
  void parallelFor(std::size_t total, Fn&& fn, int active_workers = -1) {
    if (total == 0) return;
    const int aw = resolveWorkers(active_workers);
    if (aw <= 1 || total == 1) {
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
    dispatch(thunk, &ctx, aw);
  }

  template <typename Fn>
  void parallelForDynamic(std::size_t total, std::size_t chunk_size, Fn&& fn, int active_workers = -1) {
    if (total == 0) return;
    const std::size_t csz = std::max<std::size_t>(1, chunk_size);
    const int aw = resolveWorkers(active_workers);
    if (aw <= 1 || total <= csz) {
      fn(0, 0, total);
      return;
    }
    using FnType = std::remove_reference_t<Fn>;
    dyn_next_.store(0, std::memory_order_relaxed);
    struct Ctx {
      FnType* f;
      std::size_t total;
      std::size_t chunk;
      std::atomic<std::size_t>* next;
    } ctx{&fn, total, csz, &dyn_next_};

    auto thunk = [](void* raw, int tid, int) {
      auto* c = static_cast<Ctx*>(raw);
      while (true) {
        const std::size_t b = c->next->fetch_add(c->chunk, std::memory_order_relaxed);
        if (b >= c->total) break;
        const std::size_t e = std::min(c->total, b + c->chunk);
        (*c->f)(tid, b, e);
      }
    };
    dispatch(thunk, &ctx, aw);
  }

  template <typename Fn>
  void parallelRange(std::size_t total, std::size_t align_step, Fn&& fn, int active_workers = -1) {
    if (total == 0) return;
    const int aw = resolveWorkers(active_workers);
    if (aw <= 1 || total <= align_step) {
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
    dispatch(thunk, &ctx, aw);
  }

  template <typename Fn>
  void parallelRangeAdaptive(
      std::size_t total,
      std::size_t align_step,
      std::size_t dyn_tile,
      int active_workers,
      Fn&& fn) {
    if (total == 0) return;
    const int aw = resolveWorkers(active_workers);
    if (aw <= pcore_threads_) {
      parallelRange(total, align_step, std::forward<Fn>(fn), aw);
      return;
    }
    const std::size_t tile = std::max<std::size_t>(
        align_step, ((dyn_tile + align_step - 1) / align_step) * align_step);
    const std::size_t ntiles = (total + tile - 1) / tile;
    parallelForDynamic(
        ntiles,
        1,
        [&](int, std::size_t tb, std::size_t te) {
          const std::size_t rb = tb * tile;
          const std::size_t re = std::min(total, te * tile);
          if (rb < re) fn(rb, re);
        },
        aw);
  }

  ops::ParallelInvoker invoker(int active_workers = -1) noexcept {
    auto run = [](void* raw, std::size_t total, void (*fn)(void*, std::size_t), void* usr) {
      auto* st = static_cast<InvokerState*>(raw);
      SpinBarrierPool* self = st->pool;
      const int aw = st->aw;
      if (aw > self->pcore_threads_ && total > static_cast<std::size_t>(aw)) {
        self->parallelForDynamic(
            total,
            1,
            [&](int, std::size_t b, std::size_t e) {
              for (std::size_t idx = b; idx < e; ++idx) fn(usr, idx);
            },
            aw);
      } else {
        self->parallelFor(total, [&](std::size_t idx) { fn(usr, idx); }, aw);
      }
    };
    const int aw = resolveWorkers(active_workers);
    return ops::ParallelInvoker{aw > pcore_threads_ ? &inv_all_ : &inv_pcore_, run};
  }

 private:
  struct InvokerState {
    SpinBarrierPool* pool = nullptr;
    int aw = 1;
  };

  int resolveWorkers(int requested) const noexcept {
    const int w = requested > 0 ? std::min(requested, nthreads_) : nthreads_;
    return (w > pcore_threads_) ? nthreads_ : pcore_threads_;
  }

  void dispatch(void (*fn)(void*, int, int), void* ctx, int aw) {
    const bool wake_e = (aw > pcore_threads_);
    fn_ = fn;
    ctx_ = ctx;
    active_nthreads_ = aw;
    done_count_.store(0, std::memory_order_release);
    const std::uint64_t pgen = pcore_gen_.load(std::memory_order_relaxed) + 1;
    pcore_gen_.store(pgen, std::memory_order_seq_cst);
    if (pcore_parked_.load(std::memory_order_seq_cst) > 0) {
      std::lock_guard<std::mutex> lk(pcore_mu_);
      pcore_cv_.notify_all();
    }
    if (wake_e) {
      const std::uint64_t egen = ecore_gen_.load(std::memory_order_relaxed) + 1;
      ecore_gen_.store(egen, std::memory_order_seq_cst);
      if (ecore_parked_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(ecore_mu_);
        ecore_cv_.notify_all();
      }
    }
    fn(ctx, 0, aw);
    std::uint32_t spins = 0;
    while (done_count_.load(std::memory_order_acquire) < static_cast<std::uint64_t>(aw - 1)) {
      if (++spins >= 4096) {
        std::this_thread::yield();
        spins = 0;
      } else {
        cpuPause();
      }
    }
  }

  void workerLoop(int tid) {
#if defined(__linux__)
    if (!worker_cpus_.empty()) {
      pinThreadToCpu(worker_cpus_[static_cast<std::size_t>(tid) % worker_cpus_.size()]);
    }
#endif
    const bool is_ecore = (tid >= pcore_threads_);
    std::atomic<std::uint64_t>& gen_ref = is_ecore ? ecore_gen_ : pcore_gen_;
    std::atomic<std::uint64_t>& parked_ref = is_ecore ? ecore_parked_ : pcore_parked_;
    std::atomic<bool>& spin_ref = is_ecore ? keep_ecore_spinning_ : keep_pcore_spinning_;
    std::mutex& mu_ref = is_ecore ? ecore_mu_ : pcore_mu_;
    std::condition_variable& cv_ref = is_ecore ? ecore_cv_ : pcore_cv_;

    std::uint64_t next_gen = 1;
    while (true) {
      bool ready = false;
      for (int s = 0; s < 100000; ++s) {
        if (stop_.load(std::memory_order_acquire)) return;
        if (gen_ref.load(std::memory_order_acquire) >= next_gen) {
          ready = true;
          break;
        }
        if (!spin_ref.load(std::memory_order_relaxed)) break;
        if ((s & 4095) == 4095) {
          std::this_thread::yield();
        } else {
          cpuPause();
        }
      }
      if (!ready) {
        parked_ref.fetch_add(1, std::memory_order_seq_cst);
        {
          std::unique_lock<std::mutex> lk(mu_ref);
          cv_ref.wait(lk, [&] {
            return stop_.load(std::memory_order_acquire) ||
                   gen_ref.load(std::memory_order_seq_cst) >= next_gen;
          });
        }
        parked_ref.fetch_sub(1, std::memory_order_relaxed);
        if (stop_.load(std::memory_order_acquire)) return;
      }
      fn_(ctx_, tid, active_nthreads_);
      ++next_gen;
      done_count_.fetch_add(1, std::memory_order_release);
    }
  }

  int nthreads_ = 1;
  int pcore_threads_ = 1;
  InvokerState inv_pcore_;
  InvokerState inv_all_;
  std::vector<int> worker_cpus_;
  std::vector<std::thread> workers_;
  void (*fn_)(void*, int, int) = nullptr;
  void* ctx_ = nullptr;
  int active_nthreads_ = 1;
  alignas(64) std::atomic<std::uint64_t> pcore_gen_{0};
  alignas(64) std::atomic<std::uint64_t> ecore_gen_{0};
  alignas(64) std::atomic<std::uint64_t> done_count_{0};
  alignas(64) std::atomic<std::uint64_t> pcore_parked_{0};
  alignas(64) std::atomic<std::uint64_t> ecore_parked_{0};
  alignas(64) std::atomic<std::size_t> dyn_next_{0};
  std::atomic<bool> keep_pcore_spinning_{false};
  std::atomic<bool> keep_ecore_spinning_{false};
  std::atomic<bool> stop_{false};
  std::mutex pcore_mu_;
  std::condition_variable pcore_cv_;
  std::mutex ecore_mu_;
  std::condition_variable ecore_cv_;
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
  shortlist_lru_.clear();
  prefix_lru_.clear();
  slot_prefixes_.clear();
  slot_prefix_lens_.clear();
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

  const std::size_t L = static_cast<std::size_t>(cfg_.numHiddenLayers);
  layers_.resize(L);
  max_inter_ = cfg_.intermediateSize;
  for (std::size_t i = 0; i < L; ++i) {
    const std::string p = "l" + std::to_string(i) + "_";
    auto& ly = layers_[i];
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
        static_cast<int>(i) >= cfg_.firstMoeLayer &&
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
  const int env_pcap = readEnvInt("MTRAN_LLM_PREFIX_CACHE_CAPACITY", -1);
  prefix_cache_capacity_ = env_pcap >= 0 ? static_cast<std::size_t>(env_pcap) : options.prefixCacheCapacity;
  moe_topk_threshold_ = options.moeTopKThreshold < 1.0f
      ? options.moeTopKThreshold
      : readEnvFloat("MTRAN_LLM_MOE_TOPK_THRESHOLD", 1.0f);
  const int env_min_k = readEnvInt("MTRAN_LLM_MOE_MIN_TOPK", -1);
  moe_min_topk_ = (options.moeMinTopK != 2) ? options.moeMinTopK : (env_min_k > 0 ? env_min_k : options.moeMinTopK);
  spec_judge_margin_ = std::max(0.0f, readEnvFloat("MTRAN_LLM_SPEC_JUDGE_MARGIN", 0.0f));

  active_provider_ = "cpu";
  use_n8k8_ = ops::hasAvxVnni() && (cfg_.hiddenSize % 64 == 0);
  pool_ = std::make_unique<SpinBarrierPool>(intra_op_threads_);

  const std::size_t H = static_cast<std::size_t>(cfg_.hiddenSize);
  const std::size_t q_dim = static_cast<std::size_t>(cfg_.numAttentionHeads) * static_cast<std::size_t>(cfg_.headDim);
  const std::size_t kv_dim = static_cast<std::size_t>(cfg_.numKeyValueHeads) * static_cast<std::size_t>(cfg_.headDim);
  const std::size_t qkv_dim = q_dim + 2 * kv_dim;

  {
    SpinBarrierPool::MainPinGuard pin(pool_.get());
    pool_->parallelFor(L, [&](std::size_t i) {
      auto& ly = layers_[i];
      if (use_n8k8_) {
        ops::packQ4Block64ToN8K8Eo(ly.qkv_q4, ly.qkv_s, false, qkv_dim, H, ly.qkv_n8k8, ly.qkv_s16);
        ops::packQ4Block64ToN8K8Eo(ly.o_q4, ly.o_s, false, H, q_dim, ly.o_n8k8, ly.o_s16);
        ops::packQ4Block64ToN8K8Eo(ly.gu_q4, ly.gu_s, false, 2 * static_cast<std::size_t>(ly.inter), H, ly.gu_n8k8, ly.gu_s16);
        ops::packQ4Block64ToN8K8Eo(ly.d_q4, ly.d_s, false, H, static_cast<std::size_t>(ly.inter), ly.d_n8k8, ly.d_s16);
      }
      if (ly.is_moe && moe_archive_) {
        ops::quantizeRouterQ8N8K8(
            ly.router_w, moe_archive_->header().numExperts, H,
            ly.router_q8, ly.router_s, ly.router_sum128);
      }
    });
  }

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
    slot_prefixes_.resize(num_slots);
    slot_prefix_lens_.resize(num_slots, 0);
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
  attn_.resize(cap * q_dim);
  branch_.resize(cap * H);
  gu_.resize(cap * 2 * static_cast<std::size_t>(max_inter_));
  xq_eo_.resize(cap * max_k);
  xs_eo_.resize(cap * max_nb);
  xsum8_.resize(cap * max_nb);

  if (moe_archive_) {
    const auto& hdr = moe_archive_->header();
    const std::size_t E = hdr.numExperts;
    const std::size_t top_k = static_cast<std::size_t>(cfg_.numExpertsPerTok > 0 ? cfg_.numExpertsPerTok : static_cast<int>(hdr.topK));
    const std::size_t moe_i = hdr.moeInterSize;
    const std::size_t moe_max_k = std::max(H, moe_i);
    moe_xq_.resize(cap * moe_max_k);
    moe_xs_.resize(cap * (moe_max_k / 64));
    moe_xsum_.resize(cap * (moe_max_k / 64));

    router_logits_.resize(cap * E);
    tok_route_exp_.resize(cap * top_k);
    tok_route_w_.resize(cap * top_k);
    tok_route_k_.resize(cap);
    expert_counts_.resize(E);
    expert_offsets_.resize(E + 1);
    moe_entries_.resize(cap * top_k);
    active_experts_.resize(E);
    expert_partial_offsets_.resize(E + 1);
    moe_partials_.resize(cap * top_k * H);
    tok_partial_refs_.resize(cap * top_k);
    tok_partial_offsets_.resize(cap + 1);

    const std::size_t nt = static_cast<std::size_t>(std::max(1, intra_op_threads_));
    moe_thread_scratch_.resize(nt);
    for (auto& ts : moe_thread_scratch_) {
      ts.ex_q.resize(cap * H);
      ts.ex_s.resize(cap * (H / 64));
      ts.ex_sum.resize(cap * (H / 64));
      ts.e_gu.resize(cap * 2 * moe_i);
      ts.e_act.resize(cap * moe_i);
      ts.ea_q.resize(cap * moe_i);
      ts.ea_s.resize(cap * (moe_i / 64));
      ts.ea_sum.resize(cap * (moe_i / 64));
    }
    moe_split_gu_.resize(E * 2 * 2 * moe_i);
    moe_split_aq_.resize(E * 2 * moe_i);
    moe_split_as_.resize(E * 2 * (moe_i / 64));
    moe_split_asum_.resize(E * 2 * (moe_i / 64));
  }
  scratch_m_ = cap;
}

std::shared_ptr<const DirectCpuLlmEngine::PrefixEntry> DirectCpuLlmEngine::lookupPrefix(
    const std::vector<std::int32_t>& prefixIds,
    std::uint64_t hash) {
  for (auto it = prefix_lru_.begin(); it != prefix_lru_.end(); ++it) {
    if ((*it)->hash == hash && (*it)->prefixIds == prefixIds) {
      prefix_lru_.splice(prefix_lru_.begin(), prefix_lru_, it);
      return *prefix_lru_.begin();
    }
  }
  return nullptr;
}

void DirectCpuLlmEngine::insertPrefix(std::shared_ptr<const PrefixEntry> entry) {
  if (prefix_cache_capacity_ == 0 || !entry) return;
  for (auto it = prefix_lru_.begin(); it != prefix_lru_.end(); ++it) {
    if ((*it)->hash == entry->hash && (*it)->prefixIds == entry->prefixIds) {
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

std::shared_ptr<const DirectCpuLlmEngine::PrefixEntry> DirectCpuLlmEngine::capturePrefixFromSlot(
    std::size_t slot,
    const std::vector<std::int32_t>& prefixIds,
    std::uint64_t hash) const {
  auto e = std::make_shared<PrefixEntry>();
  e->hash = hash;
  e->prefixIds = prefixIds;
  const std::size_t L = static_cast<std::size_t>(cfg_.numHiddenLayers);
  const std::size_t kv_heads = static_cast<std::size_t>(cfg_.numKeyValueHeads);
  const std::size_t hd = static_cast<std::size_t>(cfg_.headDim);
  const std::size_t plen = prefixIds.size();
  e->keys.resize(L);
  e->values.resize(L);
  for (std::size_t l = 0; l < L; ++l) {
    e->keys[l].resize(kv_heads * plen * hd);
    e->values[l].resize(kv_heads * plen * hd);
    for (std::size_t h = 0; h < kv_heads; ++h) {
      std::memcpy(
          e->keys[l].data() + h * plen * hd,
          k_caches_[slot][l].data() + h * kv_seq_cap_ * hd,
          plen * hd * sizeof(std::uint16_t));
      std::memcpy(
          e->values[l].data() + h * plen * hd,
          v_caches_[slot][l].data() + h * kv_seq_cap_ * hd,
          plen * hd * sizeof(std::uint16_t));
    }
  }
  return e;
}

std::shared_ptr<const DirectCpuLlmEngine::LmShortlistEntry> DirectCpuLlmEngine::getOrPackShortlist(
    const std::int32_t* shortlist_ids,
    std::size_t N_short,
    std::uint64_t hash) {
  if (!use_n8k8_) return nullptr;
  for (auto it = shortlist_lru_.begin(); it != shortlist_lru_.end(); ++it) {
    const auto& cur = *it;
    if (N_short == 0) {
      if (cur->shortlistIds.empty()) {
        shortlist_lru_.splice(shortlist_lru_.begin(), shortlist_lru_, it);
        return cur;
      }
    } else if (cur->hash == hash && cur->shortlistIds.size() == N_short &&
               std::memcmp(cur->shortlistIds.data(), shortlist_ids, N_short * sizeof(std::int32_t)) == 0) {
      shortlist_lru_.splice(shortlist_lru_.begin(), shortlist_lru_, it);
      return cur;
    }
  }
  auto e = std::make_shared<LmShortlistEntry>();
  e->hash = hash;
  if (N_short > 0) {
    e->shortlistIds.assign(shortlist_ids, shortlist_ids + N_short);
  }
  const std::size_t H = static_cast<std::size_t>(cfg_.hiddenSize);
  const std::size_t V = static_cast<std::size_t>(cfg_.vocabSize);
  const std::size_t count = N_short > 0 ? N_short : V;
  ops::packQ4ShortlistToN8K8Eo(
      lm_q4_, lm_s_, N_short > 0 ? shortlist_ids : nullptr, count, H, e->w_n8k8, e->w_scales_f16);
  if (shortlist_lru_.size() >= 64) {
    shortlist_lru_.pop_back();
  }
  shortlist_lru_.push_front(e);
  return e;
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
    float* out_max_probs) {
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
  const bool has_moe = (moe_archive_ != nullptr);
  const int pcore_w = pool_->pcoreThreads();
  const int active_w = has_moe ? pcore_w : pool_->activeWorkersForTokens(M);
  const bool use_hybrid_dyn = (!has_moe) && (active_w > pcore_w);
  pool_->setSpinning(true, use_hybrid_dyn);
  const auto par = pool_->invoker(active_w);

  local_wpos_.resize(M);
  for (std::size_t t = 0; t < M; ++t) {
    local_wpos_[t] = kv_write_pos[t] - slot_prefix_lens_[slot_ids[t]];
  }

  // Group multi-token same-slot attention once per forwardTokens call (prefill / spec-verify).
  bool use_slot_batch_attn = false;
  std::size_t num_slot_groups = 0;
  if (M >= 2) {
    slot_group_map_.assign(k_caches_.size(), std::numeric_limits<std::size_t>::max());
    for (std::size_t t = 0; t < M; ++t) {
      const std::size_t s = slot_ids[t];
      if (slot_group_map_[s] == std::numeric_limits<std::size_t>::max()) {
        slot_group_map_[s] = num_slot_groups++;
      } else {
        use_slot_batch_attn = true;
      }
    }
    if (use_slot_batch_attn) {
      if (slot_attn_groups_.size() < num_slot_groups) slot_attn_groups_.resize(num_slot_groups);
      for (std::size_t g = 0; g < num_slot_groups; ++g) {
        slot_attn_groups_[g].q_ptrs.clear();
        slot_attn_groups_[g].attn_ptrs.clear();
        slot_attn_groups_[g].valid_suf_lens.clear();
        slot_attn_groups_[g].max_suf_len = 0;
      }
      for (std::size_t t = 0; t < M; ++t) {
        const std::size_t s = slot_ids[t];
        auto& g = slot_attn_groups_[slot_group_map_[s]];
        g.slot = s;
        g.q_ptrs.push_back(q_.data() + t * q_dim);
        g.attn_ptrs.push_back(attn_.data() + t * q_dim);
        const std::size_t vsuf = local_wpos_[t] + 1;
        g.valid_suf_lens.push_back(vsuf);
        g.max_suf_len = std::max(g.max_suf_len, vsuf);
      }
    }
  }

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
  }, active_w);

  k_ptrs_.resize(M);
  v_ptrs_.resize(M);

  // 2. Transformer layers.
  for (std::size_t l = 0; l < L; ++l) {
    const auto& ly = layers_[l];
    const std::size_t inter = static_cast<std::size_t>(ly.inter);
    const std::size_t nb_i = inter / 64;

    // 2a. QKV Q4 MatMul.
    if (use_n8k8_) {
      const std::size_t qkv_align = (M >= 6 && qkv_dim >= 16) ? 16 : 8;
      pool_->parallelRangeAdaptive(qkv_dim, qkv_align, 32, active_w, [&](std::size_t rb, std::size_t re) {
        ops::matmulQ4N8K8Range(
            xq_eo_.data(), xs_eo_.data(), xsum8_.data(), M, H,
            ly.qkv_n8k8.data(), ly.qkv_s16.data(), ly.qkv_bias, rb, re, qkv_.data(), qkv_dim);
      });
    } else {
      pool_->parallelRangeAdaptive(qkv_dim, 4, 32, active_w, [&](std::size_t rb, std::size_t re) {
        ops::matmulQ4Block64Range(
            xq_eo_.data(), xs_eo_.data(), xsum8_.data(), M, H,
            ly.qkv_q4, ly.qkv_s, false, ly.qkv_bias, rb, re, qkv_.data(), qkv_dim);
      });
    }

    // 2b+2c. Fused HunyuanRoPEQKNorm + direct FP16 KV cache write.
    for (std::size_t t = 0; t < M; ++t) {
      const std::size_t s = slot_ids[t];
      k_ptrs_[t] = k_caches_[s][l].data();
      v_ptrs_[t] = v_caches_[s][l].data();
    }
    ops::ropeQkNormWriteKvF16(
        qkv_.data(), pos_ids, cos_, sin_, max_pos_, ly.qn, ly.kn,
        M, nqh, nkvh, hd, eps, q_.data(), k_ptrs_.data(), v_ptrs_.data(),
        kv_seq_cap_, local_wpos_.data(), par, cfg_.qkNormBeforeRope);

    // 2d. Causal GQA on shared prefix + FP16 suffix KV cache.
    if (M == 1) {
      const std::size_t slot = slot_ids[0];
      const std::size_t plen = slot_prefix_lens_[slot];
      const auto* pref = slot_prefixes_[slot].get();
      const std::size_t suf_len = local_wpos_[0] + 1;
      const std::size_t total_len = plen + suf_len;
      if (total_len >= 256 && static_cast<std::size_t>(active_w) > nkvh) {
        const std::size_t num_splits = std::min<std::size_t>(4, (total_len + 63) / 64);
        const std::size_t chunk = (total_len + num_splits - 1) / num_splits;
        splitk_o_.resize(nkvh * num_splits * group_size * hd);
        splitk_m_.resize(nkvh * num_splits * group_size);
        splitk_l_.resize(nkvh * num_splits * group_size);
        pool_->parallelFor(nkvh * num_splits, [&](std::size_t task) {
          const std::size_t kvh = task / num_splits;
          const std::size_t sp = task % num_splits;
          const std::size_t pb = sp * chunk;
          const std::size_t pe = std::min(total_len, pb + chunk);
          const std::uint16_t* pk = pref ? (pref->keys[l].data() + kvh * plen * hd) : nullptr;
          const std::uint16_t* pv = pref ? (pref->values[l].data() + kvh * plen * hd) : nullptr;
          const std::uint16_t* sk = k_caches_[slot][l].data() + kvh * kv_seq_cap_ * hd;
          const std::uint16_t* sv = v_caches_[slot][l].data() + kvh * kv_seq_cap_ * hd;
          ops::gqaAttentionSplitKF16Prefix(
              q_.data(), pk, pv, plen, sk, sv, suf_len, pb, pe,
              group_size, kvh * group_size, hd, attn_scale,
              splitk_o_.data() + task * group_size * hd,
              splitk_m_.data() + task * group_size,
              splitk_l_.data() + task * group_size);
        }, active_w);
        pool_->parallelFor(nkvh, [&](std::size_t kvh) {
          const std::size_t base = kvh * num_splits;
          ops::gqaAttentionMergeSplitsF16(
              splitk_o_.data() + base * group_size * hd,
              splitk_m_.data() + base * group_size,
              splitk_l_.data() + base * group_size,
              num_splits, group_size, kvh * group_size, hd, attn_.data());
        }, active_w);
      } else if (nkvh >= static_cast<std::size_t>(active_w)) {
        pool_->parallelFor(nkvh, [&](std::size_t kvh) {
          const std::uint16_t* pk = pref ? (pref->keys[l].data() + kvh * plen * hd) : nullptr;
          const std::uint16_t* pv = pref ? (pref->values[l].data() + kvh * plen * hd) : nullptr;
          const std::uint16_t* sk = k_caches_[slot][l].data() + kvh * kv_seq_cap_ * hd;
          const std::uint16_t* sv = v_caches_[slot][l].data() + kvh * kv_seq_cap_ * hd;
          ops::gqaAttentionGroupF16Prefix(
              q_.data(), pk, pv, plen, sk, sv, suf_len,
              group_size, kvh * group_size, hd, attn_scale, attn_.data());
        }, active_w);
      } else {
        pool_->parallelFor(nqh, [&](std::size_t qh) {
          const std::size_t kvh = qh / group_size;
          const std::uint16_t* pk = pref ? (pref->keys[l].data() + kvh * plen * hd) : nullptr;
          const std::uint16_t* pv = pref ? (pref->values[l].data() + kvh * plen * hd) : nullptr;
          const std::uint16_t* sk = k_caches_[slot][l].data() + kvh * kv_seq_cap_ * hd;
          const std::uint16_t* sv = v_caches_[slot][l].data() + kvh * kv_seq_cap_ * hd;
          ops::gqaAttentionGroupF16Prefix(
              q_.data(), pk, pv, plen, sk, sv, suf_len,
              1, qh, hd, attn_scale, attn_.data());
        }, active_w);
      }
    } else if (use_slot_batch_attn) {
      const std::size_t total_tasks = num_slot_groups * nkvh;
      pool_->parallelForDynamic(total_tasks, 1, [&](int, std::size_t b, std::size_t e) {
        for (std::size_t task = b; task < e; ++task) {
          const std::size_t sg_idx = task / nkvh;
          const std::size_t kvh = task % nkvh;
          const auto& sg = slot_attn_groups_[sg_idx];
          const std::size_t slot = sg.slot;
          const std::size_t plen = slot_prefix_lens_[slot];
          const auto* pref = slot_prefixes_[slot].get();
          const std::uint16_t* pk = pref ? (pref->keys[l].data() + kvh * plen * hd) : nullptr;
          const std::uint16_t* pv = pref ? (pref->values[l].data() + kvh * plen * hd) : nullptr;
          const std::uint16_t* sk = k_caches_[slot][l].data() + kvh * kv_seq_cap_ * hd;
          const std::uint16_t* sv = v_caches_[slot][l].data() + kvh * kv_seq_cap_ * hd;
          ops::gqaAttentionBatchGroupF16Prefix(
              sg.q_ptrs.data(), sg.valid_suf_lens.data(), sg.q_ptrs.size(),
              pk, pv, plen, sk, sv, sg.max_suf_len,
              group_size, kvh * group_size, hd, attn_scale, sg.attn_ptrs.data());
        }
      }, active_w);
    } else if (M * nkvh >= static_cast<std::size_t>(active_w)) {
      pool_->parallelForDynamic(M * nkvh, 1, [&](int, std::size_t b, std::size_t e) {
        for (std::size_t idx = b; idx < e; ++idx) {
          const std::size_t t = idx / nkvh;
          const std::size_t kvh = idx % nkvh;
          const std::size_t slot = slot_ids[t];
          const std::size_t plen = slot_prefix_lens_[slot];
          const auto* pref = slot_prefixes_[slot].get();
          const std::size_t suf_len = local_wpos_[t] + 1;
          const std::uint16_t* pk = pref ? (pref->keys[l].data() + kvh * plen * hd) : nullptr;
          const std::uint16_t* pv = pref ? (pref->values[l].data() + kvh * plen * hd) : nullptr;
          const std::uint16_t* sk = k_caches_[slot][l].data() + kvh * kv_seq_cap_ * hd;
          const std::uint16_t* sv = v_caches_[slot][l].data() + kvh * kv_seq_cap_ * hd;
          ops::gqaAttentionGroupF16Prefix(
              q_.data() + t * q_dim, pk, pv, plen, sk, sv, suf_len,
              group_size, kvh * group_size, hd, attn_scale, attn_.data() + t * q_dim);
        }
      }, active_w);
    } else {
      pool_->parallelFor(M * nqh, [&](std::size_t idx) {
        const std::size_t t = idx / nqh;
        const std::size_t qh = idx % nqh;
        const std::size_t kvh = qh / group_size;
        const std::size_t slot = slot_ids[t];
        const std::size_t plen = slot_prefix_lens_[slot];
        const auto* pref = slot_prefixes_[slot].get();
        const std::size_t suf_len = local_wpos_[t] + 1;
        const std::uint16_t* pk = pref ? (pref->keys[l].data() + kvh * plen * hd) : nullptr;
        const std::uint16_t* pv = pref ? (pref->values[l].data() + kvh * plen * hd) : nullptr;
        const std::uint16_t* sk = k_caches_[slot][l].data() + kvh * kv_seq_cap_ * hd;
        const std::uint16_t* sv = v_caches_[slot][l].data() + kvh * kv_seq_cap_ * hd;
        ops::gqaAttentionGroupF16Prefix(
            q_.data() + t * q_dim, pk, pv, plen, sk, sv, suf_len,
            1, qh, hd, attn_scale, attn_.data() + t * q_dim);
      }, active_w);
    }

    // 2e. Quantize attn_ & O_proj.
    pool_->parallelFor(M, [&](std::size_t t) {
      ops::quantizeRowBlock64EvenOdd(
          attn_.data() + t * q_dim, q_dim,
          xq_eo_.data() + t * q_dim, xs_eo_.data() + t * nb_q, xsum8_.data() + t * nb_q);
    }, active_w);
    if (use_n8k8_) {
      const std::size_t o_align = (M >= 6 && H >= 16) ? 16 : 8;
      pool_->parallelRangeAdaptive(H, o_align, 32, active_w, [&](std::size_t rb, std::size_t re) {
        ops::matmulQ4N8K8Range(
            xq_eo_.data(), xs_eo_.data(), xsum8_.data(), M, q_dim,
            ly.o_n8k8.data(), ly.o_s16.data(), nullptr, rb, re, branch_.data(), H);
      });
    } else {
      pool_->parallelRangeAdaptive(H, 4, 32, active_w, [&](std::size_t rb, std::size_t re) {
        ops::matmulQ4Block64Range(
            xq_eo_.data(), xs_eo_.data(), xsum8_.data(), M, q_dim,
            ly.o_q4, ly.o_s, false, nullptr, rb, re, branch_.data(), H);
      });
    }

    // 2f. Fused SkipRMSNorm -> ln2 + QuantizeQ8.
    pool_->parallelFor(M, [&](std::size_t t) {
      ops::skipRmsNormQuantizeBlock64EvenOdd(
          hidden_.data() + t * H, branch_.data() + t * H, ly.ln2, H, eps,
          normed_.data() + t * H,
          xq_eo_.data() + t * H, xs_eo_.data() + t * nb_h, xsum8_.data() + t * nb_h);
    }, active_w);

    // 2g. Dense / Shared Expert FFN (with fused SwiGLU+QuantizeQ8).
    if (use_n8k8_) {
      const std::size_t gu_align = (M >= 6 && 2 * inter >= 16) ? 16 : 8;
      pool_->parallelRangeAdaptive(2 * inter, gu_align, 32, active_w, [&](std::size_t rb, std::size_t re) {
        ops::matmulQ4N8K8Range(
            xq_eo_.data(), xs_eo_.data(), xsum8_.data(), M, H,
            ly.gu_n8k8.data(), ly.gu_s16.data(), nullptr, rb, re, gu_.data(), 2 * inter);
      });
    } else {
      pool_->parallelRangeAdaptive(2 * inter, 4, 32, active_w, [&](std::size_t rb, std::size_t re) {
        ops::matmulQ4Block64Range(
            xq_eo_.data(), xs_eo_.data(), xsum8_.data(), M, H,
            ly.gu_q4, ly.gu_s, false, nullptr, rb, re, gu_.data(), 2 * inter);
      });
    }
    pool_->parallelFor(M, [&](std::size_t t) {
      const float* g = gu_.data() + t * 2 * inter;
      ops::swigluQuantizeBlock64EvenOdd(
          g, g + inter, inter,
          xq_eo_.data() + t * inter, xs_eo_.data() + t * nb_i, xsum8_.data() + t * nb_i);
    }, active_w);
    if (use_n8k8_) {
      const std::size_t d_align = (M >= 6 && H >= 16) ? 16 : 8;
      pool_->parallelRangeAdaptive(H, d_align, 32, active_w, [&](std::size_t rb, std::size_t re) {
        ops::matmulQ4N8K8Range(
            xq_eo_.data(), xs_eo_.data(), xsum8_.data(), M, inter,
            ly.d_n8k8.data(), ly.d_s16.data(), nullptr, rb, re, branch_.data(), H);
      });
    } else {
      pool_->parallelRangeAdaptive(H, 4, 32, active_w, [&](std::size_t rb, std::size_t re) {
        ops::matmulQ4Block64Range(
            xq_eo_.data(), xs_eo_.data(), xsum8_.data(), M, inter,
            ly.d_q4, ly.d_s, false, nullptr, rb, re, branch_.data(), H);
      });
    }

    // 2h. Optional MoE layer (Q8 VNNI router -> dynamic Top-K pruning -> LPT dynamic grouped GEMM).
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

      // Re-quantize normed_ BEFORE router (needed for Q4 router & Q4 MoE experts).
      pool_->parallelFor(M, [&](std::size_t t) {
        ops::quantizeRowBlock64EvenOdd(
            normed_.data() + t * H, H,
            xq_eo_.data() + t * H, xs_eo_.data() + t * nb_h, xsum8_.data() + t * nb_h);
        if (!is_q4) {
          ops::quantizeRowBlock64Mod4(
              normed_.data() + t * H, H,
              moe_xq_.data() + t * H, moe_xs_.data() + t * nb_h, moe_xsum_.data() + t * nb_h);
        }
      }, active_w);

      const std::int8_t* xq_src = is_q4 ? xq_eo_.data() : moe_xq_.data();
      const float* xs_src = is_q4 ? xs_eo_.data() : moe_xs_.data();
      const std::int32_t* xsum_src = is_q4 ? xsum8_.data() : moe_xsum_.data();

      // Parallel Q8 N8K8 router GEMM.
      pool_->parallelRangeAdaptive(E, 8, 16, active_w, [&](std::size_t rb, std::size_t re) {
        ops::matmulQ8N8K8RouterRange(
            xq_eo_.data(), xs_eo_.data(), M, H,
            ly.router_q8.data(), ly.router_s.data(), ly.router_sum128.data(),
            nullptr, rb, re, router_logits_.data(), E);
      });

      const std::size_t eff_min_k = std::clamp<std::size_t>(
          static_cast<std::size_t>(moe_min_topk > 0 ? moe_min_topk : 2), 1, top_k);

      // Parallel Sigmoid + Top-K + optional cumulative-mass pruning.
      pool_->parallelFor(M, [&](std::size_t t) {
        float* logits = router_logits_.data() + t * E;
        std::size_t indices[256];
        std::vector<std::size_t> indices_heap;
        std::size_t* idx_ptr = E <= 256 ? indices : (indices_heap.resize(E), indices_heap.data());
        for (std::size_t e = 0; e < E; ++e) {
          logits[e] = 1.0f / (1.0f + std::exp(-logits[e]));
          idx_ptr[e] = e;
        }
        std::partial_sort(
            idx_ptr, idx_ptr + static_cast<std::ptrdiff_t>(top_k), idx_ptr + E,
            [&](std::size_t a, std::size_t b) {
              const float ba = ly.router_bias ? ly.router_bias[a] : 0.0f;
              const float bb = ly.router_bias ? ly.router_bias[b] : 0.0f;
              const float sa = logits[a] + ba;
              const float sb = logits[b] + bb;
              if (sa != sb) return sa > sb;
              return a < b;
            });
        float topk_sum = 0.0f;
        for (std::size_t k = 0; k < top_k; ++k) topk_sum += logits[idx_ptr[k]];
        std::size_t keep_k = top_k;
        float kept_sum = topk_sum;
        if (moe_topk_threshold < 1.0f && topk_sum > 0.0f) {
          const float target = moe_topk_threshold * topk_sum;
          float cum = 0.0f;
          keep_k = 0;
          for (std::size_t k = 0; k < top_k; ++k) {
            cum += logits[idx_ptr[k]];
            ++keep_k;
            if (keep_k >= eff_min_k && cum >= target) break;
          }
          kept_sum = cum;
        }
        const float norm = kept_sum > 0.0f ? (route_scale / kept_sum) : (route_scale / static_cast<float>(keep_k));
        tok_route_k_[t] = keep_k;
        for (std::size_t k = 0; k < keep_k; ++k) {
          const std::size_t e = idx_ptr[k];
          tok_route_exp_[t * top_k + k] = e;
          tok_route_w_[t * top_k + k] = logits[e] * norm;
        }
      }, active_w);

      // Group tokens by expert into pre-allocated flat CSR arrays.
      std::fill(expert_counts_.begin(), expert_counts_.end(), 0);
      std::size_t total_assigns = 0;
      for (std::size_t t = 0; t < M; ++t) {
        const std::size_t kk = tok_route_k_[t];
        total_assigns += kk;
        for (std::size_t k = 0; k < kk; ++k) {
          ++expert_counts_[tok_route_exp_[t * top_k + k]];
        }
      }
      expert_offsets_[0] = 0;
      std::size_t kActive = 0;
      for (std::size_t e = 0; e < E; ++e) {
        expert_offsets_[e + 1] = expert_offsets_[e] + expert_counts_[e];
        if (expert_counts_[e] > 0) active_experts_[kActive++] = e;
      }
      // Sort active experts by Me descending (LPT dynamic load balancing).
      std::sort(active_experts_.begin(), active_experts_.begin() + static_cast<std::ptrdiff_t>(kActive),
                [&](std::size_t a, std::size_t b) {
                  if (expert_counts_[a] != expert_counts_[b]) return expert_counts_[a] > expert_counts_[b];
                  return a < b;
                });

      moe_cursor_.assign(expert_offsets_.begin(), expert_offsets_.end());
      for (std::size_t t = 0; t < M; ++t) {
        const std::size_t kk = tok_route_k_[t];
        for (std::size_t k = 0; k < kk; ++k) {
          const std::size_t e = tok_route_exp_[t * top_k + k];
          moe_entries_[moe_cursor_[e]++] = {t, tok_route_w_[t * top_k + k]};
        }
      }

      expert_partial_offsets_[0] = 0;
      for (std::size_t idx = 0; idx < kActive; ++idx) {
        expert_partial_offsets_[idx + 1] = expert_partial_offsets_[idx] + expert_counts_[active_experts_[idx]];
      }

      // Build per-token inverse map for lock-free parallel branch_ accumulation.
      moe_tok_cur_.resize(M);
      tok_partial_offsets_[0] = 0;
      for (std::size_t t = 0; t < M; ++t) {
        tok_partial_offsets_[t + 1] = tok_partial_offsets_[t] + tok_route_k_[t];
        moe_tok_cur_[t] = tok_partial_offsets_[t];
      }
      for (std::size_t idx = 0; idx < kActive; ++idx) {
        const std::size_t e = active_experts_[idx];
        const std::size_t e_beg = expert_offsets_[e];
        const std::size_t Me = expert_counts_[e];
        const std::size_t p_base = expert_partial_offsets_[idx];
        for (std::size_t j = 0; j < Me; ++j) {
          const std::size_t tok = moe_entries_[e_beg + j].token;
          const float w = moe_entries_[e_beg + j].weight;
          tok_partial_refs_[moe_tok_cur_[tok]++] = {p_base + j, w};
        }
      }

      // When kActive < 2*threads and M <= 2, split within each expert by N-tiles so all active cores stay saturated.
      const std::size_t nt = static_cast<std::size_t>(active_w);
      if (kActive > 0 && kActive < nt * 2 && M <= 2 && (moe_I % 64) == 0) {
        const std::size_t gu_chunk = 256;
        const std::size_t gu_chunks_per_exp = (moe_I + gu_chunk - 1) / gu_chunk;
        pool_->parallelForDynamic(kActive * gu_chunks_per_exp, 1, [&](int, std::size_t b, std::size_t e_end) {
          for (std::size_t task = b; task < e_end; ++task) {
            const std::size_t idx = task / gu_chunks_per_exp;
            const std::size_t ch = task % gu_chunks_per_exp;
            const std::size_t cb = ch * gu_chunk;
            const std::size_t ce = std::min(moe_I, cb + gu_chunk);
            const std::size_t clen = ce - cb;
            const std::size_t e = active_experts_[idx];
            const std::size_t e_beg = expert_offsets_[e];
            const std::size_t Me = expert_counts_[e];
            const std::uint8_t* e_base = layer_base + e * expert_stride;

            alignas(32) std::int8_t ex_q_buf[2 * 4096];
            float ex_s_buf[2 * 128];
            std::int32_t ex_sum_buf[2 * 128];
            const std::int8_t* xq_ptr = xq_src;
            const float* xs_ptr = xs_src;
            const std::int32_t* xsum_ptr = xsum_src;
            if (Me == 1) {
              const std::size_t tok = moe_entries_[e_beg].token;
              xq_ptr = xq_src + tok * H;
              xs_ptr = xs_src + tok * nb_h;
              xsum_ptr = xsum_src + tok * nb_h;
            } else if (H <= 4096) {
              for (std::size_t j = 0; j < Me; ++j) {
                const std::size_t tok = moe_entries_[e_beg + j].token;
                std::memcpy(ex_q_buf + j * H, xq_src + tok * H, H);
                std::memcpy(ex_s_buf + j * nb_h, xs_src + tok * nb_h, nb_h * sizeof(float));
                std::memcpy(ex_sum_buf + j * nb_h, xsum_src + tok * nb_h, nb_h * sizeof(std::int32_t));
              }
              xq_ptr = ex_q_buf;
              xs_ptr = ex_s_buf;
              xsum_ptr = ex_sum_buf;
            }

            float* gu_dst = moe_split_gu_.data() + idx * 2 * 2 * moe_I;
            std::int8_t* aq_dst = moe_split_aq_.data() + idx * 2 * moe_I;
            float* as_dst = moe_split_as_.data() + idx * 2 * nb_mi;
            std::int32_t* asum_dst = moe_split_asum_.data() + idx * 2 * nb_mi;
            if (fused_gu) {
              const std::uint8_t* gu_q = e_base;
              const void* gu_s = gu_q + gate_q_bytes;
              if (is_q4) {
                ops::matmulQ4Block64Range(xq_ptr, xs_ptr, xsum_ptr, Me, H, gu_q, gu_s, fp16_sc, nullptr, cb, ce, gu_dst, 2 * moe_I);
                ops::matmulQ4Block64Range(xq_ptr, xs_ptr, xsum_ptr, Me, H, gu_q, gu_s, fp16_sc, nullptr, moe_I + cb, moe_I + ce, gu_dst, 2 * moe_I);
              } else {
                ops::matmulQ2Block64Range(xq_ptr, xs_ptr, xsum_ptr, Me, H, gu_q, gu_s, fp16_sc, nullptr, cb, ce, gu_dst, 2 * moe_I);
                ops::matmulQ2Block64Range(xq_ptr, xs_ptr, xsum_ptr, Me, H, gu_q, gu_s, fp16_sc, nullptr, moe_I + cb, moe_I + ce, gu_dst, 2 * moe_I);
              }
            } else {
              const std::uint8_t* gate_q = e_base;
              const void* gate_s = gate_q + gate_q_bytes;
              const std::uint8_t* up_q = e_base + gate_bytes;
              const void* up_s = up_q + up_q_bytes;
              if (is_q4) {
                ops::matmulQ4Block64Range(xq_ptr, xs_ptr, xsum_ptr, Me, H, gate_q, gate_s, fp16_sc, nullptr, cb, ce, gu_dst, 2 * moe_I);
                ops::matmulQ4Block64Range(xq_ptr, xs_ptr, xsum_ptr, Me, H, up_q, up_s, fp16_sc, nullptr, cb, ce, gu_dst + moe_I, 2 * moe_I);
              } else {
                ops::matmulQ2Block64Range(xq_ptr, xs_ptr, xsum_ptr, Me, H, gate_q, gate_s, fp16_sc, nullptr, cb, ce, gu_dst, 2 * moe_I);
                ops::matmulQ2Block64Range(xq_ptr, xs_ptr, xsum_ptr, Me, H, up_q, up_s, fp16_sc, nullptr, cb, ce, gu_dst + moe_I, 2 * moe_I);
              }
            }
            for (std::size_t j = 0; j < Me; ++j) {
              const float* gj = gu_dst + j * 2 * moe_I + cb;
              if (is_q4) {
                ops::swigluQuantizeBlock64EvenOdd(
                    gj, gj + moe_I, clen,
                    aq_dst + j * moe_I + cb,
                    as_dst + j * nb_mi + (cb / 64),
                    asum_dst + j * nb_mi + (cb / 64));
              } else {
                ops::swigluQuantizeBlock64Mod4(
                    gj, gj + moe_I, clen,
                    aq_dst + j * moe_I + cb,
                    as_dst + j * nb_mi + (cb / 64),
                    asum_dst + j * nb_mi + (cb / 64));
              }
            }
          }
        }, active_w);

        const std::size_t down_chunk = 512;
        const std::size_t down_chunks_per_exp = (H + down_chunk - 1) / down_chunk;
        pool_->parallelForDynamic(kActive * down_chunks_per_exp, 1, [&](int, std::size_t b, std::size_t e_end) {
          for (std::size_t task = b; task < e_end; ++task) {
            const std::size_t idx = task / down_chunks_per_exp;
            const std::size_t ch = task % down_chunks_per_exp;
            const std::size_t rb = ch * down_chunk;
            const std::size_t re = std::min(H, rb + down_chunk);
            const std::size_t e = active_experts_[idx];
            const std::size_t Me = expert_counts_[e];
            const std::uint8_t* e_base = layer_base + e * expert_stride;
            const std::uint8_t* down_q = e_base + gate_bytes + up_bytes;
            const void* down_s = down_q + down_q_bytes;
            float* out_slice = moe_partials_.data() + expert_partial_offsets_[idx] * H;
            const std::int8_t* aq_dst = moe_split_aq_.data() + idx * 2 * moe_I;
            const float* as_dst = moe_split_as_.data() + idx * 2 * nb_mi;
            const std::int32_t* asum_dst = moe_split_asum_.data() + idx * 2 * nb_mi;
            if (is_q4) {
              ops::matmulQ4Block64Range(aq_dst, as_dst, asum_dst, Me, moe_I, down_q, down_s, fp16_sc, nullptr, rb, re, out_slice, H);
            } else {
              ops::matmulQ2Block64Range(aq_dst, as_dst, asum_dst, Me, moe_I, down_q, down_s, fp16_sc, nullptr, rb, re, out_slice, H);
            }
          }
        }, active_w);
      } else {
        pool_->parallelForDynamic(kActive, 1, [&](int tid, std::size_t b, std::size_t e_end) {
          auto& ts = moe_thread_scratch_[static_cast<std::size_t>(tid)];
          for (std::size_t idx = b; idx < e_end; ++idx) {
            const std::size_t e = active_experts_[idx];
            const std::size_t e_beg = expert_offsets_[e];
            const std::size_t Me = expert_counts_[e];
            const std::uint8_t* e_base = layer_base + e * expert_stride;
            float* out_slice = moe_partials_.data() + expert_partial_offsets_[idx] * H;

            const std::int8_t* xq_ptr = ts.ex_q.data();
            const float* xs_ptr = ts.ex_s.data();
            const std::int32_t* xsum_ptr = ts.ex_sum.data();
            if (Me == 1) {
              const std::size_t tok = moe_entries_[e_beg].token;
              xq_ptr = xq_src + tok * H;
              xs_ptr = xs_src + tok * nb_h;
              xsum_ptr = xsum_src + tok * nb_h;
            } else {
              for (std::size_t j = 0; j < Me; ++j) {
                const std::size_t tok = moe_entries_[e_beg + j].token;
                std::memcpy(ts.ex_q.data() + j * H, xq_src + tok * H, H);
                std::memcpy(ts.ex_s.data() + j * nb_h, xs_src + tok * nb_h, nb_h * sizeof(float));
                std::memcpy(ts.ex_sum.data() + j * nb_h, xsum_src + tok * nb_h, nb_h * sizeof(std::int32_t));
              }
            }

            if (fused_gu) {
              const std::uint8_t* gu_q = e_base;
              const void* gu_s = gu_q + gate_q_bytes;
              if (is_q4) {
                ops::matmulQ4Block64Range(xq_ptr, xs_ptr, xsum_ptr, Me, H, gu_q, gu_s, fp16_sc, nullptr, 0, 2 * moe_I, ts.e_gu.data(), 2 * moe_I);
              } else {
                ops::matmulQ2Block64Range(xq_ptr, xs_ptr, xsum_ptr, Me, H, gu_q, gu_s, fp16_sc, nullptr, 0, 2 * moe_I, ts.e_gu.data(), 2 * moe_I);
              }
            } else {
              const std::uint8_t* gate_q = e_base;
              const void* gate_s = gate_q + gate_q_bytes;
              const std::uint8_t* up_q = e_base + gate_bytes;
              const void* up_s = up_q + up_q_bytes;
              if (is_q4) {
                ops::matmulQ4Block64Range(xq_ptr, xs_ptr, xsum_ptr, Me, H, gate_q, gate_s, fp16_sc, nullptr, 0, moe_I, ts.e_gu.data(), 2 * moe_I);
                ops::matmulQ4Block64Range(xq_ptr, xs_ptr, xsum_ptr, Me, H, up_q, up_s, fp16_sc, nullptr, 0, moe_I, ts.e_gu.data() + moe_I, 2 * moe_I);
              } else {
                ops::matmulQ2Block64Range(xq_ptr, xs_ptr, xsum_ptr, Me, H, gate_q, gate_s, fp16_sc, nullptr, 0, moe_I, ts.e_gu.data(), 2 * moe_I);
                ops::matmulQ2Block64Range(xq_ptr, xs_ptr, xsum_ptr, Me, H, up_q, up_s, fp16_sc, nullptr, 0, moe_I, ts.e_gu.data() + moe_I, 2 * moe_I);
              }
            }

            if (is_q4) {
              for (std::size_t j = 0; j < Me; ++j) {
                const float* gj = ts.e_gu.data() + j * 2 * moe_I;
                ops::swigluQuantizeBlock64EvenOdd(
                    gj, gj + moe_I, moe_I,
                    ts.ea_q.data() + j * moe_I, ts.ea_s.data() + j * nb_mi, ts.ea_sum.data() + j * nb_mi);
              }
            } else {
              for (std::size_t j = 0; j < Me; ++j) {
                const float* gj = ts.e_gu.data() + j * 2 * moe_I;
                ops::swigluQuantizeBlock64Mod4(
                    gj, gj + moe_I, moe_I,
                    ts.ea_q.data() + j * moe_I, ts.ea_s.data() + j * nb_mi, ts.ea_sum.data() + j * nb_mi);
              }
            }

            const std::uint8_t* down_q = e_base + gate_bytes + up_bytes;
            const void* down_s = down_q + down_q_bytes;
            if (is_q4) {
              ops::matmulQ4Block64Range(ts.ea_q.data(), ts.ea_s.data(), ts.ea_sum.data(), Me, moe_I, down_q, down_s, fp16_sc, nullptr, 0, H, out_slice, H);
            } else {
              ops::matmulQ2Block64Range(ts.ea_q.data(), ts.ea_s.data(), ts.ea_sum.data(), Me, moe_I, down_q, down_s, fp16_sc, nullptr, 0, H, out_slice, H);
            }
          }
        }, active_w);
      }

      // Parallel lock-free accumulation into branch_.
      pool_->parallelFor(M, [&](std::size_t t) {
        float* dst = branch_.data() + t * H;
        const std::size_t rb = tok_partial_offsets_[t];
        const std::size_t re = tok_partial_offsets_[t + 1];
        for (std::size_t p = rb; p < re; ++p) {
          const auto& ref = tok_partial_refs_[p];
          ops::vecAccumScaled(dst, moe_partials_.data() + ref.partial_idx * H, ref.weight, H);
        }
      }, active_w);

      moe_archive_->recordLayerAccess(l, mem_limit_mb_);
    }

    // 2i. Fused Post-FFN SkipRMSNorm -> next layer ln1 (or final_ln_) + QuantizeQ8.
    if (l + 1 < L) {
      const float* next_ln = layers_[l + 1].ln1;
      pool_->parallelFor(M, [&](std::size_t t) {
        float* nrm = normed_.data() + t * H;
        ops::skipRmsNormQuantizeBlock64EvenOdd(
            hidden_.data() + t * H, branch_.data() + t * H, next_ln, H, eps, nrm,
            xq_eo_.data() + t * H, xs_eo_.data() + t * nb_h, xsum8_.data() + t * nb_h);
      }, active_w);
    } else if (num_lm > 0) {
      pool_->parallelFor(num_lm, [&](std::size_t i) {
        const std::size_t t = lm_token_indices[i];
        float* nrm = normed_.data() + t * H;
        ops::skipRmsNormQuantizeBlock64EvenOdd(
            hidden_.data() + t * H, branch_.data() + t * H, final_ln_, H, eps, nrm,
            xq_eo_.data() + t * H, xs_eo_.data() + t * nb_h, xsum8_.data() + t * nb_h);
      }, active_w);
    }
  }

  // 3. Contiguous Packed N8K8 Shortlist LM Head (grouped by per-token shortlist if mixed).
  if (num_lm > 0 && out_next_tokens) {
    bool all_same_shortlist = true;
    for (std::size_t i = 1; i < num_lm; ++i) {
      if (lm_shortlist_hashes[i] != lm_shortlist_hashes[0] ||
          lm_shortlist_lens[i] != lm_shortlist_lens[0] ||
          (lm_shortlist_lens[i] > 0 && lm_shortlists[i] != lm_shortlists[0] &&
           std::memcmp(lm_shortlists[i], lm_shortlists[0], lm_shortlist_lens[i] * sizeof(std::int32_t)) != 0)) {
        all_same_shortlist = false;
        break;
      }
    }

    auto run_lm_group = [&](const std::vector<std::size_t>& group_indices,
                            const std::int32_t* sl_ptr,
                            std::size_t sl_len,
                            std::uint64_t sl_hash) {
      const std::size_t gn = group_indices.size();
      std::vector<const float*> row_fp32(gn);
      std::vector<const std::int8_t*> row_q(gn);
      std::vector<const float*> row_s(gn);
      std::vector<const std::int32_t*> row_sum(gn);
      std::vector<const std::uint64_t*> row_pen(gn);
      std::vector<const std::int32_t*> row_extra(gn);
      std::vector<std::size_t> row_extra_cnt(gn);
      std::vector<std::int32_t> row_drafts(gn, -1);
      std::vector<std::int32_t> grp_out(gn);
      std::vector<float> grp_max(out_max_logits ? gn : 0);
      std::vector<float> grp_tgt(out_target_logits ? gn : 0);
      std::vector<float> grp_prob(out_max_probs ? gn : 0);

      for (std::size_t i = 0; i < gn; ++i) {
        const std::size_t src_idx = group_indices[i];
        const std::size_t tidx = lm_token_indices[src_idx];
        row_fp32[i] = normed_.data() + tidx * H;
        row_q[i] = xq_eo_.data() + tidx * H;
        row_s[i] = xs_eo_.data() + tidx * nb_h;
        row_sum[i] = xsum8_.data() + tidx * nb_h;
        row_pen[i] = lm_pen_bits ? lm_pen_bits[src_idx] : nullptr;
        row_extra[i] = lm_extra_pen ? lm_extra_pen[src_idx] : nullptr;
        row_extra_cnt[i] = lm_extra_pen_count ? lm_extra_pen_count[src_idx] : 0;
        if (lm_target_drafts) row_drafts[i] = lm_target_drafts[src_idx];
      }

      auto packed_sl = getOrPackShortlist(sl_ptr, sl_len, sl_hash);
      const auto lm_par = pool_->invoker(has_moe ? pcore_w : pool_->activeWorkersForTokens(gn));
      if (packed_sl) {
        ops::shortlistLmHeadN8K8Quantized(
            row_fp32.data(), row_q.data(), row_s.data(), row_sum.data(),
            row_pen.data(), row_extra.data(), row_extra_cnt.data(), gn,
            lm_q4_, lm_s_, packed_sl->w_n8k8.data(), packed_sl->w_scales_f16.data(),
            H, V, sl_ptr, sl_len, rep_penalty, grp_out.data(), lm_par,
            lm_target_drafts ? row_drafts.data() : nullptr,
            out_max_logits ? grp_max.data() : nullptr,
            out_target_logits ? grp_tgt.data() : nullptr,
            out_max_probs ? grp_prob.data() : nullptr);
      } else {
        ops::shortlistLmHeadQ4Quantized(
            row_fp32.data(), row_q.data(), row_s.data(), row_sum.data(),
            row_pen.data(), row_extra.data(), row_extra_cnt.data(), gn,
            lm_q4_, lm_s_, H, V, sl_ptr, sl_len, rep_penalty, grp_out.data(), lm_par,
            lm_target_drafts ? row_drafts.data() : nullptr,
            out_max_logits ? grp_max.data() : nullptr,
            out_target_logits ? grp_tgt.data() : nullptr,
            out_max_probs ? grp_prob.data() : nullptr);
      }

      for (std::size_t i = 0; i < gn; ++i) {
        const std::size_t src_idx = group_indices[i];
        out_next_tokens[src_idx] = grp_out[i];
        if (out_max_logits) out_max_logits[src_idx] = grp_max[i];
        if (out_target_logits) out_target_logits[src_idx] = grp_tgt[i];
        if (out_max_probs) out_max_probs[src_idx] = grp_prob[i];
      }
    };

    if (all_same_shortlist) {
      std::vector<std::size_t> all_idx(num_lm);
      std::iota(all_idx.begin(), all_idx.end(), 0);
      run_lm_group(all_idx, lm_shortlists[0], lm_shortlist_lens[0], lm_shortlist_hashes[0]);
    } else {
      std::vector<bool> done_lm(num_lm, false);
      for (std::size_t i = 0; i < num_lm; ++i) {
        if (done_lm[i]) continue;
        std::vector<std::size_t> grp;
        grp.push_back(i);
        done_lm[i] = true;
        for (std::size_t j = i + 1; j < num_lm; ++j) {
          if (done_lm[j]) continue;
          if (lm_shortlist_hashes[j] == lm_shortlist_hashes[i] &&
              lm_shortlist_lens[j] == lm_shortlist_lens[i] &&
              (lm_shortlist_lens[j] == 0 ||
               std::memcmp(lm_shortlists[j], lm_shortlists[i], lm_shortlist_lens[j] * sizeof(std::int32_t)) == 0)) {
            grp.push_back(j);
            done_lm[j] = true;
          }
        }
        run_lm_group(grp, lm_shortlists[i], lm_shortlist_lens[i], lm_shortlist_hashes[i]);
      }
    }
  }
}

LlmBatchTranslateResult DirectCpuLlmEngine::translateBatchImpl(
    const LlmBatchTranslateRequest& req,
    const std::vector<std::int32_t>* item0_penalized_ids) {
  if (!initialized_) throw std::runtime_error("LLM session is closed");
  if (req.items.empty()) throw std::invalid_argument("translateBatch requires non-empty items");

  SpinBarrierPool::MainPinGuard pin_guard(pool_.get());
  struct SpinGuard {
    SpinBarrierPool* p;
    explicit SpinGuard(SpinBarrierPool* pool, bool ecores) : p(pool) { if (p) p->setSpinning(true, ecores); }
    ~SpinGuard() { if (p) p->setSpinning(false, false); }
  } spin_guard(pool_.get(), (!moe_archive_) && req.items.size() >= 12);

  const auto t_start = std::chrono::steady_clock::now();
  const std::size_t B = req.items.size();
  const std::size_t spec_k_max = std::clamp<std::size_t>(req.specDraftLen, 0, 64);
  const float rep_penalty = req.repetitionPenalty > 0.0f
      ? req.repetitionPenalty
      : (cfg_.recommendedRepetitionPenalty > 0.0f ? cfg_.recommendedRepetitionPenalty : 1.0f);
  const float eff_judge_margin = req.specJudgeMargin > 0.0f ? req.specJudgeMargin : spec_judge_margin_;
  float eff_strict_margin = req.specJudgeStrictMargin;
  float eff_uncertain_margin = req.specJudgeUncertainMargin;
  bool eff_full_pass = req.specFullPassAccept;
  gpu::resolveSpecAdaptiveEnv(eff_strict_margin, eff_uncertain_margin, eff_full_pass);
  const bool use_adaptive = (eff_strict_margin > 0.0f || eff_uncertain_margin > 0.0f);
  const float strict_m = (eff_strict_margin > 0.0f) ? eff_strict_margin : eff_judge_margin;
  const float uncertain_m = (eff_uncertain_margin > 0.0f) ? eff_uncertain_margin : eff_judge_margin;
  const bool use_judge = (eff_judge_margin > 0.0f) || use_adaptive;
  const float eff_moe_thresh = req.moeTopKThreshold < 1.0f ? req.moeTopKThreshold : moe_topk_threshold_;
  const int eff_moe_min_k = req.moeMinTopK > 0 ? req.moeMinTopK : moe_min_topk_;

  // Resolve per-item prefixes, suffixes, and shortlists.
  std::vector<std::vector<std::int32_t>> eff_prefixes(B);
  std::vector<std::vector<std::int32_t>> eff_suffixes(B);
  std::vector<std::vector<std::int32_t>> eff_shortlists(B);
  std::vector<std::uint64_t> eff_shortlist_hashes(B, 0);

  for (std::size_t i = 0; i < B; ++i) {
    const auto& src_pre = !req.items[i].prefixIds.empty() ? req.items[i].prefixIds : req.sharedPrefixIds;
    eff_prefixes[i].reserve(src_pre.size());
    for (auto v : src_pre) eff_prefixes[i].push_back(static_cast<std::int32_t>(v));

    if (req.items[i].suffixIds.empty() && eff_prefixes[i].empty()) {
      throw std::invalid_argument("translateBatch item has empty suffixIds with empty prefixIds");
    }
    eff_suffixes[i].reserve(req.items[i].suffixIds.size());
    for (auto v : req.items[i].suffixIds) eff_suffixes[i].push_back(static_cast<std::int32_t>(v));

    if (eff_suffixes[i].empty()) {
      eff_suffixes[i].push_back(eff_prefixes[i].back());
      eff_prefixes[i].pop_back();
    }

    const auto& src_sl = !req.items[i].shortlistIds.empty() ? req.items[i].shortlistIds : req.shortlistIds;
    eff_shortlists[i] = src_sl;
    eff_shortlist_hashes[i] = src_sl.empty() ? 0 : gpu::hashPrefix32(src_sl);
  }

  std::size_t max_prefix_len = 0;
  std::size_t max_suffix_decode = 0;
  std::size_t total_prompt = 0;
  for (std::size_t i = 0; i < B; ++i) {
    total_prompt += eff_prefixes[i].size() + eff_suffixes[i].size();
    max_prefix_len = std::max(max_prefix_len, eff_prefixes[i].size());
    max_suffix_decode = std::max(max_suffix_decode,
        eff_suffixes[i].size() + std::max<std::size_t>(1, req.items[i].maxNewTokens) + spec_k_max + 4);
  }
  ensureKvSlotsAndSeq(B, std::max(max_prefix_len, max_suffix_decode));

  LlmBatchTranslateResult res;
  res.tokens.resize(B);
  res.stats.promptTokens = total_prompt;

  const std::size_t V = static_cast<std::size_t>(cfg_.vocabSize);
  const std::size_t bitset_words = (V + 63) / 64;
  std::vector<std::vector<std::uint64_t>> slot_pen_bits(B, std::vector<std::uint64_t>(bitset_words, 0));
  auto markBit = [&](std::vector<std::uint64_t>& bits, std::int32_t tok) {
    if (tok >= 0 && static_cast<std::size_t>(tok) < V) {
      bits[static_cast<std::size_t>(tok) >> 6] |= (std::uint64_t{1} << (tok & 63));
    }
  };
  if (item0_penalized_ids) {
    for (std::int32_t tok : *item0_penalized_ids) markBit(slot_pen_bits[0], tok);
  }

  // Deduplicate and resolve shared read-only prefix KV pages across all items (zero memcpy).
  bool any_prefix = false;
  bool all_prefix_hit = true;
  for (std::size_t i = 0; i < B; ++i) {
    slot_prefixes_[i].reset();
    slot_prefix_lens_[i] = 0;
  }
  for (std::size_t i = 0; i < B; ++i) {
    if (eff_prefixes[i].empty() || slot_prefixes_[i]) continue;
    any_prefix = true;
    const std::uint64_t h = gpu::hashPrefix32(eff_prefixes[i]);
    auto entry = prefix_cache_capacity_ > 0 ? lookupPrefix(eff_prefixes[i], h) : nullptr;
    if (!entry) {
      all_prefix_hit = false;
      const std::size_t plen = eff_prefixes[i].size();
      slot_prefixes_[0].reset();
      slot_prefix_lens_[0] = 0;
      std::vector<std::int64_t> ppos(plen);
      std::vector<std::size_t> pslot(plen, 0);
      std::vector<std::size_t> pwpos(plen);
      for (std::size_t p = 0; p < plen; ++p) {
        ppos[p] = static_cast<std::int64_t>(p);
        pwpos[p] = p;
      }
      forwardTokens(eff_prefixes[i].data(), ppos.data(), pslot.data(), pwpos.data(), plen,
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                    rep_penalty, eff_moe_thresh, eff_moe_min_k, nullptr, nullptr, nullptr);
      res.stats.forwardCalls++;
      entry = capturePrefixFromSlot(0, eff_prefixes[i], h);
      if (prefix_cache_capacity_ > 0) insertPrefix(entry);
    }
    for (std::size_t j = i; j < B; ++j) {
      if (eff_prefixes[j] == eff_prefixes[i]) {
        slot_prefixes_[j] = entry;
        slot_prefix_lens_[j] = eff_prefixes[j].size();
        for (std::int32_t tok : eff_prefixes[j]) markBit(slot_pen_bits[j], tok);
      }
    }
  }
  res.stats.prefixHit = any_prefix && all_prefix_hit;

  std::unordered_set<std::int32_t> stop_set;
  for (auto s : req.stopTokenIds) stop_set.insert(static_cast<std::int32_t>(s));
  const std::int32_t eos_id = static_cast<std::int32_t>(req.eosTokenId);
  auto is_stop = [&](std::int32_t tok) { return tok == eos_id || stop_set.count(tok) != 0; };

  std::vector<CpuDraftMatcher> matchers(B);
  for (std::size_t i = 0; i < B; ++i) matchers[i].reset(req.items[i].draftIds);

  // Packed multi-sequence suffix prefill (+ optional 1-shot Bergamot draft verification on step 0).
  const std::size_t prefill_eff_k = (B >= 6) ? 0 : spec_k_max;
  const bool do_oneshot = req.oneShotDraftPrefill && (B <= 4) && (prefill_eff_k > 0);

  std::vector<std::int32_t> pack_toks;
  std::vector<std::int64_t> pack_pos;
  std::vector<std::size_t> pack_slot, pack_wpos, pack_lm_idx;
  std::vector<const std::uint64_t*> pack_lm_pens;
  std::vector<std::size_t> pack_lm_extra_cnts;
  std::vector<std::size_t> pack_lm_extra_tok_offsets;
  std::vector<const std::int32_t*> pack_lm_sl;
  std::vector<std::size_t> pack_lm_sl_len;
  std::vector<std::uint64_t> pack_lm_sl_hash;
  std::vector<std::int32_t> pack_lm_target_draft;

  std::vector<std::size_t> past_lens(B);
  std::vector<std::size_t> item_k0(B, 0);
  std::vector<std::size_t> item_lm_off(B, 0);
  std::vector<std::vector<std::int32_t>> item_oneshot_drafts(B);

  for (std::size_t i = 0; i < B; ++i) {
    const std::size_t plen = eff_prefixes[i].size();
    const auto& suf = eff_suffixes[i];
    const std::size_t item_pack_start = pack_toks.size();
    for (std::size_t j = 0; j < suf.size(); ++j) {
      pack_toks.push_back(suf[j]);
      pack_pos.push_back(static_cast<std::int64_t>(plen + j));
      pack_slot.push_back(i);
      pack_wpos.push_back(plen + j);
    }

    std::size_t k0 = 0;
    if (do_oneshot && !req.items[i].draftIds.empty() && req.items[i].maxNewTokens > 1) {
      const std::size_t max_k0 = std::min({prefill_eff_k, req.items[i].draftIds.size(), req.items[i].maxNewTokens - 1});
      for (std::size_t d = 0; d < max_k0; ++d) {
        const std::int32_t dt = static_cast<std::int32_t>(req.items[i].draftIds[d]);
        if (is_stop(dt)) break;
        item_oneshot_drafts[i].push_back(dt);
        pack_toks.push_back(dt);
        pack_pos.push_back(static_cast<std::int64_t>(plen + suf.size() + d));
        pack_slot.push_back(i);
        pack_wpos.push_back(plen + suf.size() + d);
      }
      k0 = item_oneshot_drafts[i].size();
    }
    item_k0[i] = k0;
    item_lm_off[i] = pack_lm_idx.size();
    for (std::size_t m = 0; m < 1 + k0; ++m) {
      pack_lm_idx.push_back(item_pack_start + suf.size() - 1 + m);
      pack_lm_pens.push_back(slot_pen_bits[i].data());
      pack_lm_extra_tok_offsets.push_back(item_pack_start);
      pack_lm_extra_cnts.push_back(suf.size() + m);
      pack_lm_sl.push_back(eff_shortlists[i].empty() ? nullptr : eff_shortlists[i].data());
      pack_lm_sl_len.push_back(eff_shortlists[i].size());
      pack_lm_sl_hash.push_back(eff_shortlist_hashes[i]);
      pack_lm_target_draft.push_back(m < k0 ? item_oneshot_drafts[i][m] : -1);
    }
    past_lens[i] = plen + suf.size();
  }

  std::vector<const std::int32_t*> pack_lm_extras(pack_lm_idx.size());
  for (std::size_t i = 0; i < pack_lm_idx.size(); ++i) {
    pack_lm_extras[i] = pack_toks.data() + pack_lm_extra_tok_offsets[i];
  }

  const std::size_t total_prefill_lm = pack_lm_idx.size();
  std::vector<std::int32_t> prefill_next(total_prefill_lm, 0);
  std::vector<float> prefill_max_logits(use_judge ? total_prefill_lm : 0, 0.0f);
  std::vector<float> prefill_tgt_logits(use_judge ? total_prefill_lm : 0, 0.0f);
  std::vector<float> prefill_max_probs(use_adaptive ? total_prefill_lm : 0, 1.0f);

  forwardTokens(
      pack_toks.data(), pack_pos.data(), pack_slot.data(), pack_wpos.data(), pack_toks.size(),
      pack_lm_idx.data(), pack_lm_pens.data(), pack_lm_extras.data(), pack_lm_extra_cnts.data(),
      pack_lm_sl.data(), pack_lm_sl_len.data(), pack_lm_sl_hash.data(),
      use_judge ? pack_lm_target_draft.data() : nullptr,
      total_prefill_lm, rep_penalty, eff_moe_thresh, eff_moe_min_k,
      prefill_next.data(),
      use_judge ? prefill_max_logits.data() : nullptr,
      use_judge ? prefill_tgt_logits.data() : nullptr,
      use_adaptive ? prefill_max_probs.data() : nullptr);
  res.stats.forwardCalls++;
  res.stats.ttftMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();

  std::vector<std::int32_t> cur_toks(B, 0);
  std::vector<std::size_t> active_slots;
  active_slots.reserve(B);

  auto evalMargin = [&](float max_p) noexcept -> float {
    if (!use_adaptive) return eff_judge_margin;
    return (max_p >= 0.85f) ? strict_m : (max_p < 0.65f ? uncertain_m : eff_judge_margin);
  };

  for (std::size_t i = 0; i < B; ++i) {
    for (std::int32_t tok : eff_suffixes[i]) markBit(slot_pen_bits[i], tok);
    const std::size_t lm_off = item_lm_off[i];
    const std::size_t k0 = item_k0[i];
    std::size_t accepted = 0;
    std::int32_t bonus_tok = prefill_next[lm_off];
    for (std::size_t j = 0; j < k0; ++j) {
      const std::int32_t dt = item_oneshot_drafts[i][j];
      const bool exact_ok = (prefill_next[lm_off + j] == dt);
      const float eff_m = use_judge ? evalMargin(use_adaptive ? prefill_max_probs[lm_off + j] : 1.0f) : 0.0f;
      const bool judge_ok = !exact_ok && eff_m > 0.0f &&
                            prefill_tgt_logits[lm_off + j] >= prefill_max_logits[lm_off + j] - eff_m;
      if (exact_ok || judge_ok) {
        ++accepted;
        bonus_tok = prefill_next[lm_off + j + 1];
      } else {
        bonus_tok = prefill_next[lm_off + j];
        break;
      }
    }
    const bool full_pass_done =
        eff_full_pass && k0 > 0 && accepted == k0 && k0 == req.items[i].draftIds.size();
    if (k0 > 0) {
      past_lens[i] += accepted;
      for (std::size_t j = 0; j < accepted; ++j) {
        markBit(slot_pen_bits[i], item_oneshot_drafts[i][j]);
        res.tokens[i].push_back(item_oneshot_drafts[i][j]);
      }
      res.stats.acceptedDraftTokens += accepted;
      matchers[i].advance(accepted);
    }
    if (!full_pass_done) {
      cur_toks[i] = bonus_tok;
      if (!is_stop(bonus_tok) && res.tokens[i].size() < req.items[i].maxNewTokens) {
        active_slots.push_back(i);
      }
    }
  }

  std::vector<std::vector<std::int32_t>> slot_drafts(B);
  std::vector<bool> slot_from_bergamot(B, false);
  std::vector<std::int32_t> step_toks, step_next;
  std::vector<std::int64_t> step_pos;
  std::vector<std::size_t> step_slot, step_wpos, step_lm_idx, step_lm_extra_cnt;
  std::vector<const std::uint64_t*> step_lm_pen;
  std::vector<std::size_t> step_lm_extra_offs;
  std::vector<const std::int32_t*> step_lm_sl;
  std::vector<std::size_t> step_lm_sl_len;
  std::vector<std::uint64_t> step_lm_sl_hash;
  std::vector<std::int32_t> step_lm_target_draft;
  std::vector<std::size_t> slot_step_offset(B);
  std::vector<std::size_t> slot_step_len(B);
  std::vector<float> step_max_logits, step_tgt_logits, step_max_probs;

  while (!active_slots.empty()) {
    step_toks.clear();
    step_pos.clear();
    step_slot.clear();
    step_wpos.clear();
    step_lm_idx.clear();
    step_lm_pen.clear();
    step_lm_extra_offs.clear();
    step_lm_extra_cnt.clear();
    step_lm_sl.clear();
    step_lm_sl_len.clear();
    step_lm_sl_hash.clear();
    step_lm_target_draft.clear();

    // Adaptive K(B): disable speculative drafting when active_slots >= 6 on CPU.
    const std::size_t eff_k_max = (active_slots.size() >= 6) ? 0 : spec_k_max;

    std::vector<std::size_t> run_slots;
    run_slots.reserve(active_slots.size());
    for (std::size_t s : active_slots) {
      const std::int32_t prev_tok = res.tokens[s].empty() ? 0 : res.tokens[s].back();
      const bool has_prev = !res.tokens[s].empty();
      res.tokens[s].push_back(cur_toks[s]);
      if (res.tokens[s].size() >= req.items[s].maxNewTokens) continue;
      run_slots.push_back(s);

      const std::size_t rem = req.items[s].maxNewTokens - res.tokens[s].size();
      const std::size_t k_budget = std::min(eff_k_max, rem);
      slot_drafts[s].clear();
      slot_from_bergamot[s] = false;
      if (k_budget > 0 && !matchers[s].empty()) {
        const bool allow_skip1 = (eff_judge_margin >= 2.0f || uncertain_m >= 2.0f) && !moe_archive_;
        slot_from_bergamot[s] = matchers[s].propose(
            prev_tok, has_prev, cur_toks[s], k_budget, is_stop, slot_drafts[s], allow_skip1);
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
      const std::size_t K = slot_drafts[s].size();
      for (std::size_t i = 0; i < len; ++i) {
        step_lm_idx.push_back(off + i);
        step_lm_pen.push_back(slot_pen_bits[s].data());
        step_lm_extra_offs.push_back(off);
        step_lm_extra_cnt.push_back(i + 1);
        step_lm_sl.push_back(eff_shortlists[s].empty() ? nullptr : eff_shortlists[s].data());
        step_lm_sl_len.push_back(eff_shortlists[s].size());
        step_lm_sl_hash.push_back(eff_shortlist_hashes[s]);
        step_lm_target_draft.push_back(i < K ? slot_drafts[s][i] : -1);
      }
    }

    std::vector<const std::int32_t*> step_lm_extra(total_step_tokens);
    for (std::size_t i = 0; i < total_step_tokens; ++i) {
      step_lm_extra[i] = step_toks.data() + step_lm_extra_offs[i];
    }

    step_next.resize(total_step_tokens);
    if (use_judge) {
      step_max_logits.resize(total_step_tokens);
      step_tgt_logits.resize(total_step_tokens);
      if (use_adaptive) step_max_probs.resize(total_step_tokens);
    }

    forwardTokens(
        step_toks.data(), step_pos.data(), step_slot.data(), step_wpos.data(), total_step_tokens,
        step_lm_idx.data(), step_lm_pen.data(), step_lm_extra.data(), step_lm_extra_cnt.data(),
        step_lm_sl.data(), step_lm_sl_len.data(), step_lm_sl_hash.data(),
        use_judge ? step_lm_target_draft.data() : nullptr,
        total_step_tokens, rep_penalty, eff_moe_thresh, eff_moe_min_k,
        step_next.data(),
        use_judge ? step_max_logits.data() : nullptr,
        use_judge ? step_tgt_logits.data() : nullptr,
        use_adaptive ? step_max_probs.data() : nullptr);
    res.stats.forwardCalls++;

    active_slots.clear();
    for (std::size_t s : run_slots) {
      const std::size_t off = slot_step_offset[s];
      const std::size_t K = slot_drafts[s].size();
      std::size_t accepted = 0;
      std::int32_t bonus_tok = step_next[off];
      for (std::size_t i = 0; i < K; ++i) {
        const bool exact_ok = (step_next[off + i] == slot_drafts[s][i]);
        const float eff_m = use_judge ? evalMargin(use_adaptive ? step_max_probs[off + i] : 1.0f) : 0.0f;
        const bool judge_ok = !exact_ok && eff_m > 0.0f &&
                              step_tgt_logits[off + i] >= step_max_logits[off + i] - eff_m;
        if (exact_ok || judge_ok) {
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

LlmTranslateResult DirectCpuLlmEngine::translate(const LlmTranslateRequest& req) {
  if (!initialized_) throw std::runtime_error("LLM session is closed");
  if (req.prefixIds.empty() && req.suffixIds.empty()) {
    throw std::invalid_argument("DirectCpuLlmEngine::translate requires non-empty prefixIds or suffixIds");
  }

  LlmBatchTranslateRequest breq;
  breq.sharedPrefixIds = req.prefixIds;
  breq.shortlistIds = req.shortlistIds;
  breq.eosTokenId = req.eosTokenId;
  breq.stopTokenIds = req.stopTokenIds;
  breq.repetitionPenalty = req.repetitionPenalty;
  breq.ngramSpeculative = req.ngramSpeculative;
  breq.specDraftLen = req.specDraftLen;
  breq.specJudgeMargin = req.specJudgeMargin;
  breq.oneShotDraftPrefill = req.oneShotDraftPrefill;
  breq.specJudgeStrictMargin = req.specJudgeStrictMargin;
  breq.specJudgeUncertainMargin = req.specJudgeUncertainMargin;
  breq.specFullPassAccept = req.specFullPassAccept;
  LlmBatchTranslateItem item;
  item.suffixIds = req.suffixIds;
  item.draftIds = req.draftIds;
  item.maxNewTokens = req.maxNewTokens;
  breq.items.push_back(std::move(item));

  auto bres = translateBatchImpl(breq, req.penalizedIds.empty() ? nullptr : &req.penalizedIds);
  LlmTranslateResult res;
  res.tokens = std::move(bres.tokens[0]);
  res.stats.prefixHit = bres.stats.prefixHit;
  res.stats.forwardCalls = bres.stats.forwardCalls;
  res.stats.promptTokens = bres.stats.promptTokens;
  res.stats.generatedTokens = bres.stats.generatedTokens;
  res.stats.acceptedDraftTokens = bres.stats.acceptedDraftTokens;
  res.stats.speculativeSteps = bres.stats.forwardCalls > 0 ? bres.stats.forwardCalls - 1 : 0;
  res.stats.ttftMs = bres.stats.ttftMs;
  res.stats.totalMs = bres.stats.totalMs;
  return res;
}

LlmBatchTranslateResult DirectCpuLlmEngine::translateBatch(const LlmBatchTranslateRequest& req) {
  return translateBatchImpl(req, nullptr);
}

}  // namespace mtran::hy_mt3
