#include "llm_ops.h"
#include "llm_ops_internal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(_MSC_VER) && !defined(__clang__)
#include <arm64_neon.h>
#else
#include <arm_neon.h>
#endif
#endif

#ifdef _MSC_VER
#pragma fp_contract(off)
#endif

namespace mtran::hy_mt3::ops {
namespace {

// --- Runtime CPUID feature detection (baseline-safe) ---

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(MTRAN_LLM_HAVE_AVX2) || defined(MTRAN_LLM_HAVE_VNNI))
struct CpuFeatures {
  bool avx2_fma = false;
  bool avx_vnni = false;
};

CpuFeatures detectCpuFeatures() noexcept {
  CpuFeatures f;
#ifdef _MSC_VER
  int regs[4] = {};
  __cpuid(regs, 0);
  if (regs[0] < 7) return f;
  __cpuidex(regs, 1, 0);
  const unsigned ecx1 = static_cast<unsigned>(regs[2]);
  if ((ecx1 & 0x18001000u) != 0x18001000u) return f;  // OSXSAVE | AVX | FMA
  const std::uint64_t xcr0 = _xgetbv(0);
  if ((xcr0 & 0x6u) != 0x6u) return f;  // XMM + YMM state
  __cpuidex(regs, 7, 0);
  const int max_subleaf = regs[0];
  const unsigned ebx7 = static_cast<unsigned>(regs[1]);
  if ((ebx7 & (1u << 5)) == 0) return f;  // AVX2
  f.avx2_fma = true;
  if (max_subleaf >= 1) {
    __cpuidex(regs, 7, 1);
    const unsigned eax71 = static_cast<unsigned>(regs[0]);
    if ((eax71 & (1u << 4)) != 0) f.avx_vnni = true;  // AVX-VNNI
  }
#else
  unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
  if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return f;
  if ((ecx & 0x18001000u) != 0x18001000u) return f;  // OSXSAVE | AVX | FMA
  std::uint32_t xcr_lo = 0, xcr_hi = 0;
  __asm__ volatile("xgetbv" : "=a"(xcr_lo), "=d"(xcr_hi) : "c"(0));
  if ((xcr_lo & 0x6u) != 0x6u) return f;
  if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) return f;
  if ((ebx & (1u << 5)) == 0) return f;  // AVX2
  f.avx2_fma = true;
  if (eax >= 1 && __get_cpuid_count(7, 1, &eax, &ebx, &ecx, &edx)) {
    if ((eax & (1u << 4)) != 0) f.avx_vnni = true;
  }
#endif
  return f;
}

const CpuFeatures& cpuFeatures() noexcept {
  static const CpuFeatures cached = detectCpuFeatures();
  return cached;
}
#endif

bool useAvx2() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
#ifdef MTRAN_LLM_HAVE_AVX2
  return cpuFeatures().avx2_fma;
#else
  return false;
#endif
#else
  return false;
#endif
}

bool useAvxVnni() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
#ifdef MTRAN_LLM_HAVE_VNNI
  return cpuFeatures().avx2_fma && cpuFeatures().avx_vnni;
#else
  return false;
#endif
#else
  return false;
#endif
}

// --- Portable Scalar + ARM64 NEON helpers ---

inline float dotF32Scalar(const float* a, const float* b, std::size_t n) noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  std::size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
  }
  float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
  for (; i < n; ++i) sum += a[i] * b[i];
  return sum;
#else
  float sum = 0.0f;
  for (std::size_t i = 0; i < n; ++i) sum += a[i] * b[i];
  return sum;
#endif
}

inline void ropeNormHeadScalar(
    const float* x,
    const float* cos_row,
    const float* sin_row,
    const float* weight,
    std::size_t head_dim,
    float eps,
    float* out) noexcept {
  const std::size_t half = head_dim / 2;
  std::vector<float> rot_buf;
  float stack_rot[256];
  float* r = head_dim <= 256 ? stack_rot : (rot_buf.resize(head_dim), rot_buf.data());
  float sum_sq = 0.0f;
#if defined(__aarch64__) || defined(_M_ARM64)
  if (head_dim == 128) {
    float32x4_t v_sq = vdupq_n_f32(0.0f);
    for (std::size_t i = 0; i < 64; i += 4) {
      const float32x4_t x0 = vld1q_f32(x + i);
      const float32x4_t x1 = vld1q_f32(x + 64 + i);
      const float32x4_t c = vld1q_f32(cos_row + i);
      const float32x4_t s = vld1q_f32(sin_row + i);
      const float32x4_t r0 = vfmsq_f32(vmulq_f32(x0, c), x1, s);
      const float32x4_t r1 = vfmaq_f32(vmulq_f32(x1, c), x0, s);
      vst1q_f32(r + i, r0);
      vst1q_f32(r + 64 + i, r1);
      v_sq = vfmaq_f32(v_sq, r0, r0);
      v_sq = vfmaq_f32(v_sq, r1, r1);
    }
    const float inv_rms = 1.0f / std::sqrt(vaddvq_f32(v_sq) * (1.0f / 128.0f) + eps);
    const float32x4_t vinv = vdupq_n_f32(inv_rms);
    for (std::size_t i = 0; i < 128; i += 4) {
      vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(r + i), vinv), vld1q_f32(weight + i)));
    }
    return;
  }
#endif
  for (std::size_t i = 0; i < half; ++i) {
    const float x0 = x[i];
    const float x1 = x[half + i];
    const float c = cos_row[i];
    const float s = sin_row[i];
    const float r0 = x0 * c - x1 * s;
    const float r1 = x1 * c + x0 * s;
    r[i] = r0;
    r[half + i] = r1;
    sum_sq += r0 * r0 + r1 * r1;
  }
  const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(head_dim) + eps);
  for (std::size_t d = 0; d < head_dim; ++d) {
    out[d] = r[d] * inv_rms * weight[d];
  }
}

void quantizeRowBlock64EvenOddScalar(
    const float* x,
    std::size_t H,
    std::int8_t* x_q_eo,
    float* x_scales,
    std::int32_t* x_sums8) noexcept {
  const std::size_t nb = H / 64;
  for (std::size_t b = 0; b < nb; ++b) {
    const float* xb = x + b * 64;
    float mx = 0.0f;
    for (std::size_t j = 0; j < 64; ++j) {
      mx = std::max(mx, std::abs(xb[j]));
    }
    const float scale = mx > 0.0f ? mx / 127.0f : 1.0f;
    const float inv_scale = mx > 0.0f ? 127.0f / mx : 0.0f;
    x_scales[b] = scale;
    std::int32_t sum_q = 0;
    for (std::size_t j = 0; j < 32; ++j) {
      const float v0 = std::clamp(std::nearbyint(xb[2 * j] * inv_scale), -127.0f, 127.0f);
      const float v1 = std::clamp(std::nearbyint(xb[2 * j + 1] * inv_scale), -127.0f, 127.0f);
      const auto q0 = static_cast<std::int8_t>(v0);
      const auto q1 = static_cast<std::int8_t>(v1);
      x_q_eo[b * 64 + j] = q0;
      x_q_eo[b * 64 + 32 + j] = q1;
      sum_q += static_cast<std::int32_t>(q0) + static_cast<std::int32_t>(q1);
    }
    x_sums8[b] = 8 * sum_q;
  }
}

void lmHeadQ4ScoreTileScalar(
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
    std::size_t out_stride) noexcept {
  const std::size_t nb = H / 64;
  const std::size_t row_qbytes = nb * 32;
#if defined(__aarch64__) || defined(_M_ARM64)
  const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
#endif
  for (std::size_t idx = begin; idx < end; ++idx) {
    const std::size_t v = shortlist_ids ? static_cast<std::size_t>(shortlist_ids[idx]) : idx;
    const std::uint8_t* wq = lm_q4 + v * row_qbytes;
    const float* ws = lm_scales + v * nb;
    for (std::size_t k = 0; k < K_tile; ++k) {
      const std::int8_t* xq = x_q_eo[k];
      const float* xs = x_scales[k];
      const std::int32_t* xsum = x_sums8[k];
      float acc = 0.0f;
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* qp = wq + b * 32;
        const std::int8_t* xe = xq + b * 64;
        const std::int8_t* xo = xe + 32;
        std::int32_t dot = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
        int32x4_t vacc = vdupq_n_s32(0);
        for (std::size_t j = 0; j < 32; j += 16) {
          const uint8x16_t p = vld1q_u8(qp + j);
          const int8x16_t we = vreinterpretq_s8_u8(vandq_u8(p, mask_lo));
          const int8x16_t wo = vreinterpretq_s8_u8(vshrq_n_u8(p, 4));
          const int8x16_t ve = vld1q_s8(xe + j);
          const int8x16_t vo = vld1q_s8(xo + j);
          int16x8_t m = vmull_s8(vget_low_s8(we), vget_low_s8(ve));
          m = vmlal_s8(m, vget_high_s8(we), vget_high_s8(ve));
          m = vmlal_s8(m, vget_low_s8(wo), vget_low_s8(vo));
          m = vmlal_s8(m, vget_high_s8(wo), vget_high_s8(vo));
          vacc = vpadalq_s16(vacc, m);
        }
        dot = vaddvq_s32(vacc) - xsum[b];
#else
        for (std::size_t j = 0; j < 32; ++j) {
          const std::uint8_t p = qp[j];
          dot += static_cast<std::int32_t>(p & 0x0Fu) * static_cast<std::int32_t>(xe[j]) +
                 static_cast<std::int32_t>(p >> 4) * static_cast<std::int32_t>(xo[j]);
        }
        dot -= xsum[b];
#endif
        acc += static_cast<float>(dot) * (xs[b] * ws[b]);
      }
      out_logits[k * out_stride + (idx - begin)] = acc;
    }
  }
}

float lmHeadExactRowF32(
    const float* x,
    const std::uint8_t* wq,
    const float* ws,
    std::size_t H) noexcept {
  const std::size_t nb = H / 64;
  float total = 0.0f;
  for (std::size_t b = 0; b < nb; ++b) {
    const std::uint8_t* qp = wq + b * 32;
    const float* xb = x + b * 64;
    float block_sum = 0.0f;
    for (std::size_t j = 0; j < 32; ++j) {
      const std::uint8_t p = qp[j];
      const float w0 = static_cast<float>(static_cast<int>(p & 0x0Fu) - 8);
      const float w1 = static_cast<float>(static_cast<int>(p >> 4) - 8);
      block_sum += w0 * xb[2 * j] + w1 * xb[2 * j + 1];
    }
    total += block_sum * ws[b];
  }
  return total;
}

inline float applyRepPenalty(float logit, float rep_penalty) noexcept {
  if (rep_penalty == 1.0f) return logit;
  return logit > 0.0f ? logit / rep_penalty : logit * rep_penalty;
}

void moeExpertMatvecQ4Scalar(
    const float* x,
    const std::uint8_t* qdata,
    const float* scales,
    std::size_t rows,
    std::size_t cols,
    float weight,
    bool accum,
    float* out) noexcept {
  const std::size_t nb = cols / 64;
  for (std::size_t r = 0; r < rows; ++r) {
    const std::uint8_t* rq = qdata + r * nb * 32;
    const float* rs = scales + r * nb;
    float sum = 0.0f;
    for (std::size_t b = 0; b < nb; ++b) {
      const std::uint8_t* qp = rq + b * 32;
      const float* xb = x + b * 64;
      float bsum = 0.0f;
      for (std::size_t j = 0; j < 32; ++j) {
        const std::uint8_t p = qp[j];
        bsum += static_cast<float>(static_cast<int>(p & 0x0Fu) - 8) * xb[2 * j] +
                static_cast<float>(static_cast<int>(p >> 4) - 8) * xb[2 * j + 1];
      }
      sum += bsum * rs[b];
    }
    if (accum) out[r] += weight * sum;
    else out[r] = sum;
  }
}

void moeExpertMatvecQ2Scalar(
    const float* x,
    const std::uint8_t* qdata,
    const float* scales,
    std::size_t rows,
    std::size_t cols,
    float weight,
    bool accum,
    float* out) noexcept {
  const std::size_t nb = cols / 64;
  for (std::size_t r = 0; r < rows; ++r) {
    const std::uint8_t* rq = qdata + r * nb * 16;
    const float* rs = scales + r * nb;
    float sum = 0.0f;
    for (std::size_t b = 0; b < nb; ++b) {
      const std::uint8_t* qp = rq + b * 16;
      const float* xb = x + b * 64;
      float bsum = 0.0f;
      for (std::size_t j = 0; j < 16; ++j) {
        const std::uint8_t p = qp[j];
        bsum += static_cast<float>(static_cast<int>(p & 0x03u) - 2) * xb[4 * j + 0] +
                static_cast<float>(static_cast<int>((p >> 2) & 0x03u) - 2) * xb[4 * j + 1] +
                static_cast<float>(static_cast<int>((p >> 4) & 0x03u) - 2) * xb[4 * j + 2] +
                static_cast<float>(static_cast<int>((p >> 6) & 0x03u) - 2) * xb[4 * j + 3];
      }
      sum += bsum * rs[b];
    }
    if (accum) out[r] += weight * sum;
    else out[r] = sum;
  }
}

inline std::size_t alignUp(std::size_t v, std::size_t a) noexcept {
  return (v + a - 1) & ~(a - 1);
}

inline std::size_t readMemLimitFallback() noexcept {
  const char* env = std::getenv("MTRAN_HY_MT3_MEM_LIMIT");
  if (!env || !*env) return 0;
  char* end = nullptr;
  const unsigned long long val = std::strtoull(env, &end, 10);
  if (end == env) return 0;
  return static_cast<std::size_t>(val);
}

}  // namespace

// --- MmapMoeArchive & MmapMoeManager ---

MmapMoeArchive::~MmapMoeArchive() {
#ifdef _WIN32
  if (data_) {
    UnmapViewOfFile(data_);
    data_ = nullptr;
  }
  if (map_handle_) {
    CloseHandle(static_cast<HANDLE>(map_handle_));
    map_handle_ = nullptr;
  }
  if (file_handle_) {
    CloseHandle(static_cast<HANDLE>(file_handle_));
    file_handle_ = nullptr;
  }
#else
  if (data_ && data_ != MAP_FAILED) {
    munmap(const_cast<std::uint8_t*>(data_), size_);
    data_ = nullptr;
  }
  if (fd_ >= 0) {
    close(fd_);
    fd_ = -1;
  }
#endif
}

std::shared_ptr<MmapMoeArchive> MmapMoeArchive::open(const std::string& path) {
  auto archive = std::make_shared<MmapMoeArchive>();
#ifdef _WIN32
  int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
  if (wlen <= 0) throw std::runtime_error("MmapMoE invalid UTF-8 path: " + path);
  std::wstring wpath(static_cast<std::size_t>(wlen), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen);
  HANDLE fh = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (fh == INVALID_HANDLE_VALUE) {
    throw std::runtime_error("MmapMoE cannot open file: " + path);
  }
  archive->file_handle_ = fh;
  LARGE_INTEGER fsize{};
  if (!GetFileSizeEx(fh, &fsize) || fsize.QuadPart < static_cast<LONGLONG>(sizeof(MoeHeader))) {
    throw std::runtime_error("MmapMoE file too small: " + path);
  }
  archive->size_ = static_cast<std::size_t>(fsize.QuadPart);
  HANDLE mh = CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!mh) throw std::runtime_error("MmapMoE CreateFileMapping failed: " + path);
  archive->map_handle_ = mh;
  void* view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
  if (!view) throw std::runtime_error("MmapMoE MapViewOfFile failed: " + path);
  archive->data_ = static_cast<const std::uint8_t*>(view);
#else
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    throw std::runtime_error("MmapMoE cannot open file: " + path);
  }
  archive->fd_ = fd;
  struct stat st{};
  if (fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(MoeHeader))) {
    throw std::runtime_error("MmapMoE file too small: " + path);
  }
  archive->size_ = static_cast<std::size_t>(st.st_size);
  void* view = mmap(nullptr, archive->size_, PROT_READ, MAP_SHARED, fd, 0);
  if (view == MAP_FAILED) {
    throw std::runtime_error("MmapMoE mmap failed: " + path);
  }
  archive->data_ = static_cast<const std::uint8_t*>(view);
#endif

  std::memcpy(&archive->header_, archive->data_, sizeof(MoeHeader));
  const auto& h = archive->header_;
  if (std::memcmp(h.magic, "MTMOE001", 8) != 0) {
    throw std::runtime_error("MmapMoE invalid magic in " + path);
  }
  if (h.version != 1) {
    throw std::runtime_error("MmapMoE unsupported version in " + path);
  }
  if (h.numLayers == 0 || h.numLayers > 504 || h.numExperts == 0 || h.hiddenSize == 0 ||
      h.moeInterSize == 0 || h.blockSize != 64 || (h.bits != 2 && h.bits != 4) ||
      (h.hiddenSize % 64) != 0 || (h.moeInterSize % 64) != 0) {
    throw std::runtime_error("MmapMoE invalid header geometry in " + path);
  }

  const std::size_t bytes_per_block = h.bits == 4 ? 32 : 16;
  const std::size_t nb_h = h.hiddenSize / 64;
  const std::size_t nb_i = h.moeInterSize / 64;
  archive->gate_q_bytes_ = static_cast<std::size_t>(h.moeInterSize) * nb_h * bytes_per_block;
  archive->gate_bytes_ = archive->gate_q_bytes_ + static_cast<std::size_t>(h.moeInterSize) * nb_h * sizeof(float);
  archive->up_q_bytes_ = archive->gate_q_bytes_;
  archive->up_bytes_ = archive->gate_bytes_;
  archive->down_q_bytes_ = static_cast<std::size_t>(h.hiddenSize) * nb_i * bytes_per_block;
  archive->down_bytes_ = archive->down_q_bytes_ + static_cast<std::size_t>(h.hiddenSize) * nb_i * sizeof(float);
  archive->expert_stride_ = alignUp(archive->gate_bytes_ + archive->up_bytes_ + archive->down_bytes_, 64);
  archive->layer_bytes_ = static_cast<std::size_t>(h.numExperts) * archive->expert_stride_;

  for (std::size_t l = 0; l < h.numLayers; ++l) {
    const std::uint64_t off = h.layerOffsets[l];
    if (off == 0) continue;
    if (off < sizeof(MoeHeader) || off > archive->size_ || archive->layer_bytes_ > archive->size_ - off) {
      throw std::runtime_error("MmapMoE layer offset out of bounds in " + path);
    }
  }
  return archive;
}

void MmapMoeArchive::adviseLayerDontNeed(std::size_t layer_idx) const noexcept {
#ifndef _WIN32
  if (!data_ || layer_idx >= header_.numLayers) return;
  const std::uint64_t off = header_.layerOffsets[layer_idx];
  if (off == 0 || layer_bytes_ == 0) return;
  const long page_sz = sysconf(_SC_PAGESIZE);
  if (page_sz <= 0) return;
  const std::uintptr_t base_addr = reinterpret_cast<std::uintptr_t>(data_ + off);
  const std::uintptr_t end_addr = base_addr + layer_bytes_;
  const std::uintptr_t aligned_start = (base_addr + static_cast<std::uintptr_t>(page_sz) - 1) &
                                       ~(static_cast<std::uintptr_t>(page_sz) - 1);
  const std::uintptr_t aligned_end = end_addr & ~(static_cast<std::uintptr_t>(page_sz) - 1);
  if (aligned_end > aligned_start) {
    posix_madvise(reinterpret_cast<void*>(aligned_start), aligned_end - aligned_start, POSIX_MADV_DONTNEED);
  }
#else
  (void)layer_idx;
#endif
}

void MmapMoeArchive::recordLayerAccess(std::size_t layer_idx, std::size_t mem_limit_mb) const {
  if (mem_limit_mb == 0 || layer_bytes_ == 0) return;
  const std::size_t limit_bytes = mem_limit_mb * 1024ULL * 1024ULL;
  std::lock_guard lock(lru_mutex_);
  auto it = std::find(active_layers_.begin(), active_layers_.end(), layer_idx);
  if (it != active_layers_.end()) {
    active_layers_.erase(it);
  }
  active_layers_.push_back(layer_idx);
  while (active_layers_.size() > 1 && active_layers_.size() * layer_bytes_ > limit_bytes) {
    const std::size_t evict = active_layers_.front();
    active_layers_.erase(active_layers_.begin());
    adviseLayerDontNeed(evict);
  }
}

MmapMoeManager& MmapMoeManager::instance() {
  static MmapMoeManager mgr;
  return mgr;
}

std::shared_ptr<MmapMoeArchive> MmapMoeManager::get(const std::string& path) {
  std::lock_guard lock(mutex_);
  auto it = cache_.find(path);
  if (it != cache_.end()) {
    if (auto sp = it->second.lock()) return sp;
  }
  auto sp = MmapMoeArchive::open(path);
  cache_[path] = sp;
  return sp;
}

// --- Pure Kernel Entrypoints ---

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
    const ParallelInvoker& par) {
  if (head_dim == 0 || (head_dim % 2) != 0) {
    throw std::runtime_error("HunyuanRoPEQKNorm requires positive even head_dim");
  }
  const std::size_t total_tokens = B * S;
  if (total_tokens == 0) return;
  const std::size_t q_dim = num_q_heads * head_dim;
  const std::size_t kv_dim = num_kv_heads * head_dim;
  const std::size_t qkv_stride = q_dim + 2 * kv_dim;
  const std::size_t half_dim = head_dim / 2;
  const bool avx2 = useAvx2() && head_dim == 128;

  for (std::size_t t = 0; t < total_tokens; ++t) {
    const std::int64_t p = pos_ids[t];
    if (p < 0 || static_cast<std::size_t>(p) >= max_pos) {
      throw std::runtime_error("HunyuanRoPEQKNorm pos_id out of cache bounds");
    }
  }

  auto run_token = [&](std::size_t t) {
    const std::size_t pos = static_cast<std::size_t>(pos_ids[t]);
    const float* cos_row = cos_cache + pos * half_dim;
    const float* sin_row = sin_cache + pos * half_dim;
    const float* qkv_t = qkv + t * qkv_stride;
    float* qo = q_out + t * q_dim;
    float* ko = k_out + t * kv_dim;
    float* vo = v_out + t * kv_dim;
    if (avx2) {
#ifdef MTRAN_LLM_HAVE_AVX2
      detail::ropeQkNormToken128Avx2(
          qkv_t, cos_row, sin_row, q_norm_weight, k_norm_weight,
          num_q_heads, num_kv_heads, eps, qo, ko, vo);
      return;
#endif
    }
    for (std::size_t h = 0; h < num_q_heads; ++h) {
      ropeNormHeadScalar(qkv_t + h * head_dim, cos_row, sin_row, q_norm_weight, head_dim, eps, qo + h * head_dim);
    }
    const float* k_in = qkv_t + q_dim;
    for (std::size_t h = 0; h < num_kv_heads; ++h) {
      ropeNormHeadScalar(k_in + h * head_dim, cos_row, sin_row, k_norm_weight, head_dim, eps, ko + h * head_dim);
    }
    std::memcpy(vo, qkv_t + q_dim + kv_dim, kv_dim * sizeof(float));
  };

  if (total_tokens >= 2 && par.run) {
    par.parallelFor(total_tokens, run_token);
  } else {
    for (std::size_t t = 0; t < total_tokens; ++t) run_token(t);
  }
}

void swiglu(
    const float* gate_up,
    std::size_t rows,
    std::size_t inter,
    float* out,
    const ParallelInvoker& par) {
  if (rows == 0 || inter == 0) return;
  const bool avx2 = useAvx2();
  auto run_row = [&](std::size_t r) {
    const float* gate = gate_up + r * 2 * inter;
    const float* up = gate + inter;
    float* dst = out + r * inter;
    if (avx2) {
#ifdef MTRAN_LLM_HAVE_AVX2
      detail::swigluRowAvx2(gate, up, inter, dst);
      return;
#endif
    }
    for (std::size_t i = 0; i < inter; ++i) {
      const float g = gate[i];
      dst[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }
  };
  if (rows >= 2 && rows * inter >= 4096 && par.run) {
    par.parallelFor(rows, run_row);
  } else {
    for (std::size_t r = 0; r < rows; ++r) run_row(r);
  }
}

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
    const ParallelInvoker& par) {
  if (H == 0 || (H % 64) != 0 || V == 0) {
    throw std::runtime_error("ShortlistLmHeadQ4 invalid H or V");
  }
  if (B == 0 || S == 0) return;
  const std::size_t count = N_short > 0 ? N_short : V;
  if (N_short > 0) {
    for (std::size_t i = 0; i < N_short; ++i) {
      if (shortlist_ids[i] < 0 || static_cast<std::size_t>(shortlist_ids[i]) >= V) {
        throw std::runtime_error("ShortlistLmHeadQ4 shortlist_id out of bounds");
      }
    }
  }
  const std::size_t nb = H / 64;
  const std::size_t row_qbytes = nb * 32;
  const bool avx2 = useAvx2();
  const bool vnni = useAvxVnni();

  // Quantize all B*S hidden rows once into even/odd block64 layout.
  const std::size_t total_rows = B * S;
  std::vector<std::int8_t> x_q(total_rows * H);
  std::vector<float> x_scales(total_rows * nb);
  std::vector<std::int32_t> x_sums8(total_rows * nb);

  par.parallelFor(total_rows, [&](std::size_t row) {
    const float* src = final_hidden + row * H;
    std::int8_t* dq = x_q.data() + row * H;
    float* ds = x_scales.data() + row * nb;
    std::int32_t* dsum = x_sums8.data() + row * nb;
    if (avx2) {
#ifdef MTRAN_LLM_HAVE_AVX2
      detail::quantizeRowBlock64EvenOddAvx2(src, H, dq, ds, dsum);
      return;
#endif
    }
    quantizeRowBlock64EvenOddScalar(src, H, dq, ds, dsum);
  });

  const bool do_rep = (repetition_penalty != 1.0f);
  const std::size_t bitset_words = (V + 63) / 64;
  std::vector<std::uint64_t> base_pen_bits;
  if (do_rep) {
    base_pen_bits.assign(bitset_words, 0);
    for (std::size_t i = 0; i < N_pen; ++i) {
      const std::int32_t tok = penalized_ids[i];
      if (tok >= 0 && static_cast<std::size_t>(tok) < V) {
        base_pen_bits[static_cast<std::size_t>(tok) >> 6] |= (std::uint64_t{1} << (tok & 63));
      }
    }
  }

  struct TopCand {
    float score = -std::numeric_limits<float>::infinity();
    std::size_t idx = std::numeric_limits<std::size_t>::max();
  };
  constexpr std::size_t kTopRefine = 16;
  constexpr std::size_t kVocabChunk = 256;
  const std::size_t num_chunks = (count + kVocabChunk - 1) / kVocabChunk;

  std::vector<std::uint64_t> pen_bits;
  for (std::size_t b = 0; b < B; ++b) {
    if (do_rep) {
      pen_bits = base_pen_bits;
    }
    // Process sequence steps in tiles of up to 4 to share weight memory bandwidth.
    for (std::size_t s0 = 0; s0 < S; s0 += 4) {
      const std::size_t K_tile = std::min<std::size_t>(4, S - s0);
      const std::int8_t* ptr_q[4] = {};
      const float* ptr_s[4] = {};
      const std::int32_t* ptr_sum[4] = {};
      std::int64_t tile_inputs[4] = {};
      for (std::size_t k = 0; k < K_tile; ++k) {
        const std::size_t row = b * S + s0 + k;
        ptr_q[k] = x_q.data() + row * H;
        ptr_s[k] = x_scales.data() + row * nb;
        ptr_sum[k] = x_sums8.data() + row * nb;
        tile_inputs[k] = input_ids[row];
      }

      std::vector<TopCand> chunk_top(num_chunks * K_tile * kTopRefine);

      par.parallelFor(num_chunks, [&](std::size_t c) {
        const std::size_t begin = c * kVocabChunk;
        const std::size_t end = std::min(count, begin + kVocabChunk);
        const std::size_t len = end - begin;
        alignas(32) float logits[4 * kVocabChunk];

        if (vnni) {
#ifdef MTRAN_LLM_HAVE_VNNI
          detail::lmHeadQ4ScoreTileVnni(
              ptr_q, ptr_s, ptr_sum, K_tile, H,
              lm_q4, lm_scales, shortlist_ids, begin, end, logits, kVocabChunk);
#endif
        } else if (avx2) {
#ifdef MTRAN_LLM_HAVE_AVX2
          detail::lmHeadQ4ScoreTileAvx2(
              ptr_q, ptr_s, ptr_sum, K_tile, H,
              lm_q4, lm_scales, shortlist_ids, begin, end, logits, kVocabChunk);
#endif
        } else {
          lmHeadQ4ScoreTileScalar(
              ptr_q, ptr_s, ptr_sum, K_tile, H,
              lm_q4, lm_scales, shortlist_ids, begin, end, logits, kVocabChunk);
        }

        for (std::size_t k = 0; k < K_tile; ++k) {
          TopCand* local = chunk_top.data() + (c * K_tile + k) * kTopRefine;
          std::size_t local_n = 0;
          float min_top = -std::numeric_limits<float>::infinity();
          std::size_t min_pos = 0;
          const float* kl = logits + k * kVocabChunk;

          for (std::size_t off = 0; off < len; ++off) {
            const std::size_t idx = begin + off;
            const std::size_t v = shortlist_ids ? static_cast<std::size_t>(shortlist_ids[idx]) : idx;
            float score = kl[off];
            if (do_rep) {
              bool penalized = ((pen_bits[v >> 6] >> (v & 63)) & 1ULL) != 0;
              if (!penalized) {
                for (std::size_t j = 0; j <= k; ++j) {
                  if (tile_inputs[j] == static_cast<std::int64_t>(v)) {
                    penalized = true;
                    break;
                  }
                }
              }
              if (penalized) score = applyRepPenalty(score, repetition_penalty);
            }
            if (local_n < kTopRefine) {
              local[local_n++] = {score, idx};
              if (local_n == kTopRefine) {
                min_pos = 0;
                min_top = local[0].score;
                for (std::size_t t = 1; t < kTopRefine; ++t) {
                  if (local[t].score < min_top) {
                    min_top = local[t].score;
                    min_pos = t;
                  }
                }
              }
            } else if (score > min_top) {
              local[min_pos] = {score, idx};
              min_pos = 0;
              min_top = local[0].score;
              for (std::size_t t = 1; t < kTopRefine; ++t) {
                if (local[t].score < min_top) {
                  min_top = local[t].score;
                  min_pos = t;
                }
              }
            }
          }
        }
      });

      // Merge top-k candidates per k and re-score exact FP32 to eliminate any int8 quantization tie flips.
      for (std::size_t k = 0; k < K_tile; ++k) {
        if (do_rep) {
          const std::int64_t tok = tile_inputs[k];
          if (tok >= 0 && static_cast<std::size_t>(tok) < V) {
            pen_bits[static_cast<std::size_t>(tok) >> 6] |= (std::uint64_t{1} << (tok & 63));
          }
        }
        std::vector<TopCand> merged;
        merged.reserve(num_chunks * kTopRefine);
        for (std::size_t c = 0; c < num_chunks; ++c) {
          const TopCand* local = chunk_top.data() + (c * K_tile + k) * kTopRefine;
          for (std::size_t t = 0; t < kTopRefine; ++t) {
            if (local[t].idx != std::numeric_limits<std::size_t>::max()) {
              merged.push_back(local[t]);
            }
          }
        }
        const std::size_t keep = std::min(kTopRefine, merged.size());
        std::partial_sort(merged.begin(), merged.begin() + static_cast<std::ptrdiff_t>(keep), merged.end(),
                          [](const TopCand& a, const TopCand& b) {
                            if (a.score != b.score) return a.score > b.score;
                            return a.idx < b.idx;
                          });

        const float* x_fp32 = final_hidden + (b * S + s0 + k) * H;
        float best_score = -std::numeric_limits<float>::infinity();
        std::size_t best_idx = 0;
        std::int64_t best_vocab = 0;
        for (std::size_t t = 0; t < keep; ++t) {
          const std::size_t idx = merged[t].idx;
          const std::size_t v = shortlist_ids ? static_cast<std::size_t>(shortlist_ids[idx]) : idx;
          float s_exact = lmHeadExactRowF32(x_fp32, lm_q4 + v * row_qbytes, lm_scales + v * nb, H);
          if (do_rep && ((pen_bits[v >> 6] >> (v & 63)) & 1ULL) != 0) {
            s_exact = applyRepPenalty(s_exact, repetition_penalty);
          }
          if (t == 0 || s_exact > best_score || (s_exact == best_score && idx < best_idx)) {
            best_score = s_exact;
            best_idx = idx;
            best_vocab = static_cast<std::int64_t>(v);
          }
        }
        next_tokens[b * S + s0 + k] = best_vocab;
      }
    }
  }
}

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
    std::size_t mem_limit_mb,
    const ParallelInvoker& par) {
  const auto& hdr = archive.header();
  if (layer_idx >= hdr.numLayers || layer_idx < hdr.firstMoELayer || hdr.layerOffsets[layer_idx] == 0) {
    throw std::runtime_error("MmapMoE invalid MoE layer_idx");
  }
  const std::size_t E = hdr.numExperts;
  const std::size_t H = hdr.hiddenSize;
  const std::size_t I = hdr.moeInterSize;
  if (top_k == 0 || top_k > E) {
    throw std::runtime_error("MmapMoE invalid top_k");
  }
  const std::size_t total_tokens = B * S;
  if (total_tokens == 0) return;

  std::memset(out, 0, total_tokens * H * sizeof(float));

  const bool avx2 = useAvx2();
  const std::uint8_t* layer_base = archive.base() + hdr.layerOffsets[layer_idx];
  const std::size_t expert_stride = archive.expertStride();
  const std::size_t gate_q_bytes = archive.gateQBytes();
  const std::size_t gate_bytes = archive.gateBytes();
  const std::size_t up_q_bytes = archive.upQBytes();
  const std::size_t up_bytes = archive.upBytes();
  const std::size_t down_q_bytes = archive.downQBytes();
  const bool is_q4 = (hdr.bits == 4);

  struct RouteEntry {
    std::size_t token;
    float weight;
  };
  std::vector<std::vector<RouteEntry>> expert_tokens(E);
  std::vector<float> probs(E);
  std::vector<std::size_t> indices(E);

  for (std::size_t t = 0; t < total_tokens; ++t) {
    const float* x = hidden + t * H;
    for (std::size_t e = 0; e < E; ++e) {
      float logit = 0.0f;
      if (avx2) {
#ifdef MTRAN_LLM_HAVE_AVX2
        logit = detail::dotF32Avx2(router_weight + e * H, x, H);
#endif
      } else {
        logit = dotF32Scalar(router_weight + e * H, x, H);
      }
      probs[e] = 1.0f / (1.0f + std::exp(-logit));
      indices[e] = e;
    }

    std::partial_sort(
        indices.begin(),
        indices.begin() + static_cast<std::ptrdiff_t>(top_k),
        indices.end(),
        [&](std::size_t a, std::size_t b) {
          const float sa = probs[a] + expert_bias[a];
          const float sb = probs[b] + expert_bias[b];
          if (sa != sb) return sa > sb;
          return a < b;
        });

    float sum_p = 0.0f;
    for (std::size_t k = 0; k < top_k; ++k) {
      sum_p += probs[indices[k]];
    }
    const float norm = sum_p > 0.0f ? (route_scale / sum_p) : (route_scale / static_cast<float>(top_k));
    for (std::size_t k = 0; k < top_k; ++k) {
      const std::size_t e = indices[k];
      expert_tokens[e].push_back({t, probs[e] * norm});
    }
  }

  std::vector<std::size_t> active_experts;
  active_experts.reserve(E);
  for (std::size_t e = 0; e < E; ++e) {
    if (!expert_tokens[e].empty()) active_experts.push_back(e);
  }

  auto run_expert_for_token = [&](const std::uint8_t* e_base, const float* x, float* gate_buf,
                                  float* up_buf, float* act_buf, float* down_buf) {
    const std::uint8_t* gate_q = e_base;
    const float* gate_s = reinterpret_cast<const float*>(gate_q + gate_q_bytes);
    const std::uint8_t* up_q = e_base + gate_bytes;
    const float* up_s = reinterpret_cast<const float*>(up_q + up_q_bytes);
    const std::uint8_t* down_q = up_q + up_bytes;
    const float* down_s = reinterpret_cast<const float*>(down_q + down_q_bytes);

    if (avx2) {
#ifdef MTRAN_LLM_HAVE_AVX2
      if (is_q4) {
        detail::moeExpertMatvecQ4Avx2(x, gate_q, gate_s, I, H, gate_buf);
        detail::moeExpertMatvecQ4Avx2(x, up_q, up_s, I, H, up_buf);
      } else {
        detail::moeExpertMatvecQ2Avx2(x, gate_q, gate_s, I, H, gate_buf);
        detail::moeExpertMatvecQ2Avx2(x, up_q, up_s, I, H, up_buf);
      }
      detail::swigluRowAvx2(gate_buf, up_buf, I, act_buf);
      if (is_q4) {
        detail::moeExpertMatvecQ4Avx2(act_buf, down_q, down_s, H, I, down_buf);
      } else {
        detail::moeExpertMatvecQ2Avx2(act_buf, down_q, down_s, H, I, down_buf);
      }
      return;
#endif
    }
    if (is_q4) {
      moeExpertMatvecQ4Scalar(x, gate_q, gate_s, I, H, 1.0f, false, gate_buf);
      moeExpertMatvecQ4Scalar(x, up_q, up_s, I, H, 1.0f, false, up_buf);
    } else {
      moeExpertMatvecQ2Scalar(x, gate_q, gate_s, I, H, 1.0f, false, gate_buf);
      moeExpertMatvecQ2Scalar(x, up_q, up_s, I, H, 1.0f, false, up_buf);
    }
    for (std::size_t i = 0; i < I; ++i) {
      const float g = gate_buf[i];
      act_buf[i] = (g / (1.0f + std::exp(-g))) * up_buf[i];
    }
    if (is_q4) {
      moeExpertMatvecQ4Scalar(act_buf, down_q, down_s, H, I, 1.0f, false, down_buf);
    } else {
      moeExpertMatvecQ2Scalar(act_buf, down_q, down_s, H, I, 1.0f, false, down_buf);
    }
  };

  if (active_experts.size() > 1 && par.run) {
    // Parallelize across active experts; each expert handles all tokens routed to it into a disjoint slice.
    const std::size_t kActive = active_experts.size();
    std::vector<std::size_t> expert_out_offsets(kActive + 1, 0);
    for (std::size_t idx = 0; idx < kActive; ++idx) {
      expert_out_offsets[idx + 1] = expert_out_offsets[idx] + expert_tokens[active_experts[idx]].size();
    }
    std::vector<float> partials(expert_out_offsets.back() * H);
    par.parallelFor(kActive, [&](std::size_t idx) {
      const std::size_t e = active_experts[idx];
      const std::uint8_t* e_base = layer_base + e * expert_stride;
      const auto& entries = expert_tokens[e];
      std::vector<float> scratch(3 * I);
      const std::size_t base_off = expert_out_offsets[idx];
      for (std::size_t j = 0; j < entries.size(); ++j) {
        const float* x = hidden + entries[j].token * H;
        run_expert_for_token(
            e_base, x, scratch.data(), scratch.data() + I, scratch.data() + 2 * I,
            partials.data() + (base_off + j) * H);
      }
    });
    for (std::size_t idx = 0; idx < kActive; ++idx) {
      const auto& entries = expert_tokens[active_experts[idx]];
      const std::size_t base_off = expert_out_offsets[idx];
      for (std::size_t j = 0; j < entries.size(); ++j) {
        const float w = entries[j].weight;
        const float* p = partials.data() + (base_off + j) * H;
        float* dst = out + entries[j].token * H;
        for (std::size_t h = 0; h < H; ++h) dst[h] += w * p[h];
      }
    }
  } else {
    // Prefill or small-thread path: group tokens by active expert so each expert's weights are read once.
    std::vector<float> gate_buf(I), up_buf(I), act_buf(I), down_buf(H);
    for (std::size_t e : active_experts) {
      const std::uint8_t* e_base = layer_base + e * expert_stride;
      for (const auto& entry : expert_tokens[e]) {
        const float* x = hidden + entry.token * H;
        run_expert_for_token(e_base, x, gate_buf.data(), up_buf.data(), act_buf.data(), down_buf.data());
        float* dst = out + entry.token * H;
        const float w = entry.weight;
        for (std::size_t h = 0; h < H; ++h) dst[h] += w * down_buf[h];
      }
    }
  }

  archive.recordLayerAccess(layer_idx, mem_limit_mb);
}

// --- ORT CustomOp Wrappers ---

namespace {

void checkOrt(const OrtApi* api, OrtStatus* status) {
  if (!status) return;
  std::unique_ptr<OrtStatus, decltype(api->ReleaseStatus)> owned(status, api->ReleaseStatus);
  throw std::runtime_error(api->GetErrorMessage(status));
}

struct OrtShape {
  ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  std::size_t size = 0;
  std::vector<std::int64_t> dims;
};

OrtShape getShape(const OrtApi* api, const OrtValue* value) {
  OrtTensorTypeAndShapeInfo* raw = nullptr;
  checkOrt(api, api->GetTensorTypeAndShape(value, &raw));
  std::unique_ptr<OrtTensorTypeAndShapeInfo, decltype(api->ReleaseTensorTypeAndShapeInfo)> info(
      raw, api->ReleaseTensorTypeAndShapeInfo);
  OrtShape s;
  std::size_t rank = 0;
  checkOrt(api, api->GetTensorElementType(raw, &s.type));
  checkOrt(api, api->GetDimensionsCount(raw, &rank));
  s.dims.resize(rank);
  if (rank > 0) checkOrt(api, api->GetDimensions(raw, s.dims.data(), rank));
  checkOrt(api, api->GetTensorShapeElementCount(raw, &s.size));
  return s;
}

const void* getConstData(const OrtApi* api, const OrtValue* value, std::size_t size) {
  if (size == 0) return nullptr;
  void* ptr = nullptr;
  checkOrt(api, api->GetTensorMutableData(const_cast<OrtValue*>(value), &ptr));
  return ptr;
}

void* getMutData(const OrtApi* api, OrtValue* value, std::size_t size) {
  if (size == 0) return nullptr;
  void* ptr = nullptr;
  checkOrt(api, api->GetTensorMutableData(value, &ptr));
  return ptr;
}

std::int64_t getAttrInt64(const OrtApi* api, const OrtKernelInfo* info, const char* name) {
  std::int64_t v = 0;
  checkOrt(api, api->KernelInfoGetAttribute_int64(info, name, &v));
  return v;
}

std::int64_t getAttrInt64Opt(const OrtApi* api, const OrtKernelInfo* info, const char* name, std::int64_t def) {
  std::int64_t v = def;
  OrtStatus* st = api->KernelInfoGetAttribute_int64(info, name, &v);
  if (st) {
    api->ReleaseStatus(st);
    return def;
  }
  return v;
}

float getAttrFloatOpt(const OrtApi* api, const OrtKernelInfo* info, const char* name, float def) {
  float v = def;
  OrtStatus* st = api->KernelInfoGetAttribute_float(info, name, &v);
  if (st) {
    api->ReleaseStatus(st);
    return def;
  }
  return v;
}

std::string getAttrString(const OrtApi* api, const OrtKernelInfo* info, const char* name) {
  std::size_t len = 0;
  OrtStatus* st = api->KernelInfoGetAttribute_string(info, name, nullptr, &len);
  if (st) checkOrt(api, st);
  if (len <= 1) return {};
  std::string out(len, '\0');
  checkOrt(api, api->KernelInfoGetAttribute_string(info, name, out.data(), &len));
  while (!out.empty() && out.back() == '\0') out.pop_back();
  return out;
}

std::string getConfigEntryOpt(const OrtApi* api, const OrtKernelInfo* info, const char* key) {
  if (!api->KernelInfo_GetConfigEntries) return {};
  OrtKeyValuePairs* kv = nullptr;
  OrtStatus* st = api->KernelInfo_GetConfigEntries(info, &kv);
  if (st) {
    api->ReleaseStatus(st);
    return {};
  }
  std::unique_ptr<OrtKeyValuePairs, decltype(api->ReleaseKeyValuePairs)> owned(kv, api->ReleaseKeyValuePairs);
  const char* val = api->GetKeyValue(kv, key);
  return val ? std::string(val) : std::string{};
}

struct OrtParallelBridge {
  const OrtApi* api;
  OrtKernelContext* context;
};

void ortParallelRun(void* raw_ctx, std::size_t total, void (*fn)(void*, std::size_t), void* usr) {
  auto* bridge = static_cast<OrtParallelBridge*>(raw_ctx);
  if (bridge && bridge->api && bridge->api->KernelContext_ParallelFor && bridge->context) {
    OrtStatus* st = bridge->api->KernelContext_ParallelFor(bridge->context, fn, total, 0, usr);
    if (!st) return;
    bridge->api->ReleaseStatus(st);
  }
  for (std::size_t i = 0; i < total; ++i) fn(usr, i);
}

ParallelInvoker makeInvoker(const OrtApi* api, OrtKernelContext* context, OrtParallelBridge& bridge) {
  bridge = {api, context};
  return ParallelInvoker{&bridge, ortParallelRun};
}

// 1) HunyuanRoPEQKNorm
struct RopeQkNormKernel {
  const OrtApi* api;
  std::size_t num_q_heads = 0;
  std::size_t num_kv_heads = 0;
  std::size_t head_dim = 128;
  float eps = 1e-5f;

  RopeQkNormKernel(const OrtApi* a, const OrtKernelInfo* info) : api(a) {
    const std::int64_t qh = getAttrInt64(api, info, "num_q_heads");
    const std::int64_t kvh = getAttrInt64(api, info, "num_kv_heads");
    const std::int64_t hd = getAttrInt64Opt(api, info, "head_dim", 128);
    if (qh <= 0 || kvh <= 0 || hd <= 0 || (hd % 2) != 0) {
      throw std::runtime_error("HunyuanRoPEQKNorm invalid head attributes");
    }
    num_q_heads = static_cast<std::size_t>(qh);
    num_kv_heads = static_cast<std::size_t>(kvh);
    head_dim = static_cast<std::size_t>(hd);
    eps = getAttrFloatOpt(api, info, "eps", 1e-5f);
    if (!std::isfinite(eps) || eps <= 0.0f) {
      throw std::runtime_error("HunyuanRoPEQKNorm invalid eps");
    }
  }

  void compute(OrtKernelContext* context) {
    const OrtValue *v_qkv = nullptr, *v_pos = nullptr, *v_cos = nullptr, *v_sin = nullptr, *v_qw = nullptr, *v_kw = nullptr;
    checkOrt(api, api->KernelContext_GetInput(context, 0, &v_qkv));
    checkOrt(api, api->KernelContext_GetInput(context, 1, &v_pos));
    checkOrt(api, api->KernelContext_GetInput(context, 2, &v_cos));
    checkOrt(api, api->KernelContext_GetInput(context, 3, &v_sin));
    checkOrt(api, api->KernelContext_GetInput(context, 4, &v_qw));
    checkOrt(api, api->KernelContext_GetInput(context, 5, &v_kw));

    const auto s_qkv = getShape(api, v_qkv);
    const auto s_pos = getShape(api, v_pos);
    const auto s_cos = getShape(api, v_cos);
    const auto s_sin = getShape(api, v_sin);
    const auto s_qw = getShape(api, v_qw);
    const auto s_kw = getShape(api, v_kw);

    const std::size_t q_dim = num_q_heads * head_dim;
    const std::size_t kv_dim = num_kv_heads * head_dim;
    const std::size_t half_dim = head_dim / 2;

    if (s_qkv.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || s_qkv.dims.size() != 3 ||
        s_qkv.dims[2] != static_cast<std::int64_t>(q_dim + 2 * kv_dim) ||
        s_pos.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 || s_pos.dims.size() != 2 ||
        s_pos.dims[0] != s_qkv.dims[0] || s_pos.dims[1] != s_qkv.dims[1] ||
        s_cos.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || s_cos.dims.size() != 2 ||
        s_cos.dims[1] != static_cast<std::int64_t>(half_dim) ||
        s_sin.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || s_sin.dims != s_cos.dims ||
        s_qw.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || s_qw.size != head_dim ||
        s_kw.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || s_kw.size != head_dim) {
      throw std::runtime_error("HunyuanRoPEQKNorm tensor shape or type mismatch");
    }

    const std::int64_t B = s_qkv.dims[0];
    const std::int64_t S = s_qkv.dims[1];
    const std::int64_t q_out_dims[3] = {B, S, static_cast<std::int64_t>(q_dim)};
    const std::int64_t kv_out_dims[3] = {B, S, static_cast<std::int64_t>(kv_dim)};

    OrtValue *o_q = nullptr, *o_k = nullptr, *o_v = nullptr;
    checkOrt(api, api->KernelContext_GetOutput(context, 0, q_out_dims, 3, &o_q));
    checkOrt(api, api->KernelContext_GetOutput(context, 1, kv_out_dims, 3, &o_k));
    checkOrt(api, api->KernelContext_GetOutput(context, 2, kv_out_dims, 3, &o_v));

    OrtParallelBridge bridge{};
    auto par = makeInvoker(api, context, bridge);
    hunyuanRopeQkNorm(
        static_cast<const float*>(getConstData(api, v_qkv, s_qkv.size)),
        static_cast<const std::int64_t*>(getConstData(api, v_pos, s_pos.size)),
        static_cast<const float*>(getConstData(api, v_cos, s_cos.size)),
        static_cast<const float*>(getConstData(api, v_sin, s_sin.size)),
        static_cast<std::size_t>(s_cos.dims[0]),
        static_cast<const float*>(getConstData(api, v_qw, s_qw.size)),
        static_cast<const float*>(getConstData(api, v_kw, s_kw.size)),
        static_cast<std::size_t>(B),
        static_cast<std::size_t>(S),
        num_q_heads,
        num_kv_heads,
        head_dim,
        eps,
        static_cast<float*>(getMutData(api, o_q, static_cast<std::size_t>(B * S) * q_dim)),
        static_cast<float*>(getMutData(api, o_k, static_cast<std::size_t>(B * S) * kv_dim)),
        static_cast<float*>(getMutData(api, o_v, static_cast<std::size_t>(B * S) * kv_dim)),
        par);
  }
};

// 2) SwiGLU
struct SwiGLUKernel {
  const OrtApi* api;
  explicit SwiGLUKernel(const OrtApi* a) : api(a) {}

  void compute(OrtKernelContext* context) {
    const OrtValue* v_in = nullptr;
    checkOrt(api, api->KernelContext_GetInput(context, 0, &v_in));
    const auto s_in = getShape(api, v_in);
    if (s_in.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || s_in.dims.empty() ||
        s_in.dims.back() <= 0 || (s_in.dims.back() % 2) != 0) {
      throw std::runtime_error("SwiGLU invalid input shape or type");
    }
    const std::size_t inter = static_cast<std::size_t>(s_in.dims.back() / 2);
    const std::size_t rows = inter > 0 ? s_in.size / (2 * inter) : 0;
    auto out_dims = s_in.dims;
    out_dims.back() = static_cast<std::int64_t>(inter);

    OrtValue* v_out = nullptr;
    checkOrt(api, api->KernelContext_GetOutput(context, 0, out_dims.data(), out_dims.size(), &v_out));

    OrtParallelBridge bridge{};
    auto par = makeInvoker(api, context, bridge);
    swiglu(
        static_cast<const float*>(getConstData(api, v_in, s_in.size)),
        rows,
        inter,
        static_cast<float*>(getMutData(api, v_out, rows * inter)),
        par);
  }
};

// 3) ShortlistLmHeadQ4
struct ShortlistLmHeadQ4Kernel {
  const OrtApi* api;
  float rep_penalty = 1.0f;

  ShortlistLmHeadQ4Kernel(const OrtApi* a, const OrtKernelInfo* info) : api(a) {
    float rp = 1.0f;
    OrtStatus* st = api->KernelInfoGetAttribute_float(info, "repetition_penalty", &rp);
    if (st) {
      api->ReleaseStatus(st);
      rp = getAttrFloatOpt(api, info, "rep_penalty", 1.0f);
    }
    if (!std::isfinite(rp) || rp <= 0.0f) {
      throw std::runtime_error("ShortlistLmHeadQ4 invalid repetition_penalty");
    }
    rep_penalty = rp;
  }

  void compute(OrtKernelContext* context) {
    const OrtValue *v_hid = nullptr, *v_q4 = nullptr, *v_sc = nullptr, *v_short = nullptr, *v_pen = nullptr, *v_inp = nullptr;
    checkOrt(api, api->KernelContext_GetInput(context, 0, &v_hid));
    checkOrt(api, api->KernelContext_GetInput(context, 1, &v_q4));
    checkOrt(api, api->KernelContext_GetInput(context, 2, &v_sc));
    checkOrt(api, api->KernelContext_GetInput(context, 3, &v_short));
    checkOrt(api, api->KernelContext_GetInput(context, 4, &v_pen));
    checkOrt(api, api->KernelContext_GetInput(context, 5, &v_inp));

    const auto s_hid = getShape(api, v_hid);
    const auto s_q4 = getShape(api, v_q4);
    const auto s_sc = getShape(api, v_sc);
    const auto s_short = getShape(api, v_short);
    const auto s_pen = getShape(api, v_pen);
    const auto s_inp = getShape(api, v_inp);

    if (s_hid.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || s_hid.dims.size() != 3 ||
        s_hid.dims[2] <= 0 || (s_hid.dims[2] % 64) != 0) {
      throw std::runtime_error("ShortlistLmHeadQ4 invalid final_hidden shape");
    }
    const std::int64_t B = s_hid.dims[0];
    const std::int64_t S = s_hid.dims[1];
    const std::int64_t H = s_hid.dims[2];
    const std::int64_t nb = H / 64;

    if (s_q4.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 ||
        !((s_q4.dims.size() == 2 && s_q4.dims[1] == H / 2) ||
          (s_q4.dims.size() == 3 && s_q4.dims[1] == nb && s_q4.dims[2] == 32))) {
      throw std::runtime_error("ShortlistLmHeadQ4 invalid lm_q4 shape");
    }
    const std::int64_t V = s_q4.dims[0];
    if (V <= 0 ||
        s_sc.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || s_sc.dims.size() != 2 ||
        s_sc.dims[0] != V || s_sc.dims[1] != nb ||
        s_short.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 || s_short.dims.size() != 1 ||
        s_pen.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 || s_pen.dims.size() != 1 ||
        s_inp.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 || s_inp.dims.size() != 2 ||
        s_inp.dims[0] != B || s_inp.dims[1] != S) {
      throw std::runtime_error("ShortlistLmHeadQ4 input shape or type mismatch");
    }

    const std::int64_t out_dims[2] = {B, S};
    OrtValue* v_out = nullptr;
    checkOrt(api, api->KernelContext_GetOutput(context, 0, out_dims, 2, &v_out));

    OrtParallelBridge bridge{};
    auto par = makeInvoker(api, context, bridge);
    shortlistLmHeadQ4(
        static_cast<const float*>(getConstData(api, v_hid, s_hid.size)),
        static_cast<const std::uint8_t*>(getConstData(api, v_q4, s_q4.size)),
        static_cast<const float*>(getConstData(api, v_sc, s_sc.size)),
        static_cast<std::size_t>(B),
        static_cast<std::size_t>(S),
        static_cast<std::size_t>(H),
        static_cast<std::size_t>(V),
        static_cast<const std::int32_t*>(getConstData(api, v_short, s_short.size)),
        s_short.size,
        static_cast<const std::int32_t*>(getConstData(api, v_pen, s_pen.size)),
        s_pen.size,
        static_cast<const std::int64_t*>(getConstData(api, v_inp, s_inp.size)),
        rep_penalty,
        static_cast<std::int64_t*>(getMutData(api, v_out, static_cast<std::size_t>(B * S))),
        par);
  }
};

// 4) MmapMoE
struct MmapMoeKernel {
  const OrtApi* api;
  std::size_t layer_idx = 0;
  std::size_t top_k = 8;
  float route_scale = 2.826f;
  std::size_t mem_limit_mb = 0;
  std::shared_ptr<MmapMoeArchive> archive;

  MmapMoeKernel(const OrtApi* a, const OrtKernelInfo* info) : api(a) {
    const std::int64_t l_idx = getAttrInt64(api, info, "layer_idx");
    const std::int64_t tk = getAttrInt64Opt(api, info, "top_k", 8);
    if (l_idx < 0 || tk <= 0) {
      throw std::runtime_error("MmapMoE invalid layer_idx or top_k");
    }
    layer_idx = static_cast<std::size_t>(l_idx);
    top_k = static_cast<std::size_t>(tk);
    route_scale = getAttrFloatOpt(api, info, "route_scale", 2.826f);

    std::string experts_path = getAttrString(api, info, "experts_path");
    if (experts_path.empty()) experts_path = "experts.mtran.bin";
    const std::string model_dir = getConfigEntryOpt(api, info, "com.mtran.model_dir");
    const bool is_abs = (!experts_path.empty() && (experts_path[0] == '/' || experts_path[0] == '\\')) ||
                        (experts_path.size() >= 2 && experts_path[1] == ':');
    if (!is_abs && !model_dir.empty()) {
      char sep = model_dir.back();
      if (sep == '/' || sep == '\\') experts_path = model_dir + experts_path;
      else experts_path = model_dir + "/" + experts_path;
    }

    const std::string mem_cfg = getConfigEntryOpt(api, info, "com.mtran.mem_limit_mb");
    if (!mem_cfg.empty()) {
      mem_limit_mb = static_cast<std::size_t>(std::strtoull(mem_cfg.c_str(), nullptr, 10));
    } else {
      mem_limit_mb = readMemLimitFallback();
    }

    archive = MmapMoeManager::instance().get(experts_path);
  }

  void compute(OrtKernelContext* context) {
    const OrtValue *v_hid = nullptr, *v_rw = nullptr, *v_eb = nullptr;
    checkOrt(api, api->KernelContext_GetInput(context, 0, &v_hid));
    checkOrt(api, api->KernelContext_GetInput(context, 1, &v_rw));
    checkOrt(api, api->KernelContext_GetInput(context, 2, &v_eb));

    const auto s_hid = getShape(api, v_hid);
    const auto s_rw = getShape(api, v_rw);
    const auto s_eb = getShape(api, v_eb);
    const auto& hdr = archive->header();

    if (s_hid.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || s_hid.dims.size() != 3 ||
        s_hid.dims[2] != static_cast<std::int64_t>(hdr.hiddenSize) ||
        s_rw.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || s_rw.dims.size() != 2 ||
        s_rw.dims[0] != static_cast<std::int64_t>(hdr.numExperts) ||
        s_rw.dims[1] != static_cast<std::int64_t>(hdr.hiddenSize) ||
        s_eb.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || s_eb.dims.size() != 1 ||
        s_eb.dims[0] != static_cast<std::int64_t>(hdr.numExperts)) {
      throw std::runtime_error("MmapMoE input tensor shape or type mismatch");
    }

    OrtValue* v_out = nullptr;
    checkOrt(api, api->KernelContext_GetOutput(context, 0, s_hid.dims.data(), 3, &v_out));

    OrtParallelBridge bridge{};
    auto par = makeInvoker(api, context, bridge);
    mmapMoeForward(
        *archive,
        layer_idx,
        top_k,
        route_scale,
        static_cast<const float*>(getConstData(api, v_hid, s_hid.size)),
        static_cast<std::size_t>(s_hid.dims[0]),
        static_cast<std::size_t>(s_hid.dims[1]),
        static_cast<const float*>(getConstData(api, v_rw, s_rw.size)),
        static_cast<const float*>(getConstData(api, v_eb, s_eb.size)),
        static_cast<float*>(getMutData(api, v_out, s_hid.size)),
        mem_limit_mb,
        par);
  }
};

const OrtCustomOp& ropeQkNormOp() {
  static const OrtCustomOp op = [] {
    OrtCustomOp o{};
    o.version = ORT_API_VERSION;
    o.GetName = [](const OrtCustomOp*) { return "HunyuanRoPEQKNorm"; };
    o.GetExecutionProviderType = [](const OrtCustomOp*) { return "CPUExecutionProvider"; };
    o.GetInputTypeCount = [](const OrtCustomOp*) -> std::size_t { return 6; };
    o.GetInputType = [](const OrtCustomOp*, std::size_t i) {
      return i == 1 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    };
    o.GetOutputTypeCount = [](const OrtCustomOp*) -> std::size_t { return 3; };
    o.GetOutputType = [](const OrtCustomOp*, std::size_t) { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; };
    o.GetInputCharacteristic = [](const OrtCustomOp*, std::size_t) { return INPUT_OUTPUT_REQUIRED; };
    o.GetOutputCharacteristic = [](const OrtCustomOp*, std::size_t) { return INPUT_OUTPUT_REQUIRED; };
    o.GetInputMemoryType = [](const OrtCustomOp*, std::size_t) { return OrtMemTypeDefault; };
    o.GetStartVersion = [](const OrtCustomOp*) { return 1; };
    o.GetEndVersion = [](const OrtCustomOp*) { return 1; };
    o.CreateKernelV2 = [](const OrtCustomOp*, const OrtApi* api, const OrtKernelInfo* info, void** out) -> OrtStatus* {
      try {
        *out = std::make_unique<RopeQkNormKernel>(api, info).release();
        return nullptr;
      } catch (const std::exception& e) {
        return api->CreateStatus(ORT_FAIL, e.what());
      } catch (...) {
        return api->CreateStatus(ORT_FAIL, "HunyuanRoPEQKNorm initialization failed");
      }
    };
    o.KernelComputeV2 = [](void* raw, OrtKernelContext* ctx) -> OrtStatus* {
      auto* k = static_cast<RopeQkNormKernel*>(raw);
      try { k->compute(ctx); return nullptr; }
      catch (const std::exception& e) { return k->api->CreateStatus(ORT_FAIL, e.what()); }
      catch (...) { return k->api->CreateStatus(ORT_FAIL, "HunyuanRoPEQKNorm execution failed"); }
    };
    o.KernelDestroy = [](void* raw) { delete static_cast<RopeQkNormKernel*>(raw); };
    return o;
  }();
  return op;
}

const OrtCustomOp& swigluOp() {
  static const OrtCustomOp op = [] {
    OrtCustomOp o{};
    o.version = ORT_API_VERSION;
    o.GetName = [](const OrtCustomOp*) { return "SwiGLU"; };
    o.GetExecutionProviderType = [](const OrtCustomOp*) { return "CPUExecutionProvider"; };
    o.GetInputTypeCount = [](const OrtCustomOp*) -> std::size_t { return 1; };
    o.GetInputType = [](const OrtCustomOp*, std::size_t) { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; };
    o.GetOutputTypeCount = [](const OrtCustomOp*) -> std::size_t { return 1; };
    o.GetOutputType = [](const OrtCustomOp*, std::size_t) { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; };
    o.GetInputCharacteristic = [](const OrtCustomOp*, std::size_t) { return INPUT_OUTPUT_REQUIRED; };
    o.GetOutputCharacteristic = [](const OrtCustomOp*, std::size_t) { return INPUT_OUTPUT_REQUIRED; };
    o.GetInputMemoryType = [](const OrtCustomOp*, std::size_t) { return OrtMemTypeDefault; };
    o.GetStartVersion = [](const OrtCustomOp*) { return 1; };
    o.GetEndVersion = [](const OrtCustomOp*) { return 1; };
    o.CreateKernelV2 = [](const OrtCustomOp*, const OrtApi* api, const OrtKernelInfo*, void** out) -> OrtStatus* {
      try {
        *out = std::make_unique<SwiGLUKernel>(api).release();
        return nullptr;
      } catch (const std::exception& e) {
        return api->CreateStatus(ORT_FAIL, e.what());
      } catch (...) {
        return api->CreateStatus(ORT_FAIL, "SwiGLU initialization failed");
      }
    };
    o.KernelComputeV2 = [](void* raw, OrtKernelContext* ctx) -> OrtStatus* {
      auto* k = static_cast<SwiGLUKernel*>(raw);
      try { k->compute(ctx); return nullptr; }
      catch (const std::exception& e) { return k->api->CreateStatus(ORT_FAIL, e.what()); }
      catch (...) { return k->api->CreateStatus(ORT_FAIL, "SwiGLU execution failed"); }
    };
    o.KernelDestroy = [](void* raw) { delete static_cast<SwiGLUKernel*>(raw); };
    return o;
  }();
  return op;
}

const OrtCustomOp& shortlistLmHeadQ4Op() {
  static const OrtCustomOp op = [] {
    OrtCustomOp o{};
    o.version = ORT_API_VERSION;
    o.GetName = [](const OrtCustomOp*) { return "ShortlistLmHeadQ4"; };
    o.GetExecutionProviderType = [](const OrtCustomOp*) { return "CPUExecutionProvider"; };
    o.GetInputTypeCount = [](const OrtCustomOp*) -> std::size_t { return 6; };
    o.GetInputType = [](const OrtCustomOp*, std::size_t i) {
      switch (i) {
        case 0: return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        case 1: return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
        case 2: return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        case 3: return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
        case 4: return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
        case 5: return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
        default: return ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
      }
    };
    o.GetOutputTypeCount = [](const OrtCustomOp*) -> std::size_t { return 1; };
    o.GetOutputType = [](const OrtCustomOp*, std::size_t) { return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64; };
    o.GetInputCharacteristic = [](const OrtCustomOp*, std::size_t) { return INPUT_OUTPUT_REQUIRED; };
    o.GetOutputCharacteristic = [](const OrtCustomOp*, std::size_t) { return INPUT_OUTPUT_REQUIRED; };
    o.GetInputMemoryType = [](const OrtCustomOp*, std::size_t) { return OrtMemTypeDefault; };
    o.GetStartVersion = [](const OrtCustomOp*) { return 1; };
    o.GetEndVersion = [](const OrtCustomOp*) { return 1; };
    o.CreateKernelV2 = [](const OrtCustomOp*, const OrtApi* api, const OrtKernelInfo* info, void** out) -> OrtStatus* {
      try {
        *out = std::make_unique<ShortlistLmHeadQ4Kernel>(api, info).release();
        return nullptr;
      } catch (const std::exception& e) {
        return api->CreateStatus(ORT_FAIL, e.what());
      } catch (...) {
        return api->CreateStatus(ORT_FAIL, "ShortlistLmHeadQ4 initialization failed");
      }
    };
    o.KernelComputeV2 = [](void* raw, OrtKernelContext* ctx) -> OrtStatus* {
      auto* k = static_cast<ShortlistLmHeadQ4Kernel*>(raw);
      try { k->compute(ctx); return nullptr; }
      catch (const std::exception& e) { return k->api->CreateStatus(ORT_FAIL, e.what()); }
      catch (...) { return k->api->CreateStatus(ORT_FAIL, "ShortlistLmHeadQ4 execution failed"); }
    };
    o.KernelDestroy = [](void* raw) { delete static_cast<ShortlistLmHeadQ4Kernel*>(raw); };
    return o;
  }();
  return op;
}

const OrtCustomOp& mmapMoeOp() {
  static const OrtCustomOp op = [] {
    OrtCustomOp o{};
    o.version = ORT_API_VERSION;
    o.GetName = [](const OrtCustomOp*) { return "MmapMoE"; };
    o.GetExecutionProviderType = [](const OrtCustomOp*) { return "CPUExecutionProvider"; };
    o.GetInputTypeCount = [](const OrtCustomOp*) -> std::size_t { return 3; };
    o.GetInputType = [](const OrtCustomOp*, std::size_t) { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; };
    o.GetOutputTypeCount = [](const OrtCustomOp*) -> std::size_t { return 1; };
    o.GetOutputType = [](const OrtCustomOp*, std::size_t) { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; };
    o.GetInputCharacteristic = [](const OrtCustomOp*, std::size_t) { return INPUT_OUTPUT_REQUIRED; };
    o.GetOutputCharacteristic = [](const OrtCustomOp*, std::size_t) { return INPUT_OUTPUT_REQUIRED; };
    o.GetInputMemoryType = [](const OrtCustomOp*, std::size_t) { return OrtMemTypeDefault; };
    o.GetStartVersion = [](const OrtCustomOp*) { return 1; };
    o.GetEndVersion = [](const OrtCustomOp*) { return 1; };
    o.CreateKernelV2 = [](const OrtCustomOp*, const OrtApi* api, const OrtKernelInfo* info, void** out) -> OrtStatus* {
      try {
        *out = std::make_unique<MmapMoeKernel>(api, info).release();
        return nullptr;
      } catch (const std::exception& e) {
        return api->CreateStatus(ORT_FAIL, e.what());
      } catch (...) {
        return api->CreateStatus(ORT_FAIL, "MmapMoE initialization failed");
      }
    };
    o.KernelComputeV2 = [](void* raw, OrtKernelContext* ctx) -> OrtStatus* {
      auto* k = static_cast<MmapMoeKernel*>(raw);
      try { k->compute(ctx); return nullptr; }
      catch (const std::exception& e) { return k->api->CreateStatus(ORT_FAIL, e.what()); }
      catch (...) { return k->api->CreateStatus(ORT_FAIL, "MmapMoE execution failed"); }
    };
    o.KernelDestroy = [](void* raw) { delete static_cast<MmapMoeKernel*>(raw); };
    return o;
  }();
  return op;
}

}  // namespace
}  // namespace mtran::hy_mt3::ops

const char* llmBackend() noexcept {
  if (mtran::hy_mt3::ops::useAvxVnni()) return "avxvnni";
  if (mtran::hy_mt3::ops::useAvx2()) return "avx2";
#if defined(__aarch64__) || defined(_M_ARM64)
  return "neon";
#else
  return "scalar";
#endif
}

OrtStatus* addLlmOpsToDomain(const OrtApi* api, OrtCustomOpDomain* domain) {
  OrtStatus* st = api->CustomOpDomain_Add(domain, &mtran::hy_mt3::ops::ropeQkNormOp());
  if (!st) st = api->CustomOpDomain_Add(domain, &mtran::hy_mt3::ops::swigluOp());
  if (!st) st = api->CustomOpDomain_Add(domain, &mtran::hy_mt3::ops::shortlistLmHeadQ4Op());
  if (!st) st = api->CustomOpDomain_Add(domain, &mtran::hy_mt3::ops::mmapMoeOp());
  return st;
}

OrtCustomOpDomain* createLlmDomain(const OrtApi* api) {
  OrtCustomOpDomain* domain = nullptr;
  mtran::hy_mt3::ops::checkOrt(api, api->CreateCustomOpDomain("com.mtran", &domain));
  OrtStatus* st = addLlmOpsToDomain(api, domain);
  if (st) {
    api->ReleaseCustomOpDomain(domain);
    mtran::hy_mt3::ops::checkOrt(api, st);
  }
  return domain;
}
