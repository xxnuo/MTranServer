#pragma once

#include "ssru.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef MTRAN_SSRU_PACKED
#include "packed.h"
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(_MSC_VER) && !defined(__clang__)
#include <arm64_neon.h>
#else
#include <arm_neon.h>
#endif
#endif

namespace mtran::ssru::detail {

#ifdef MTRAN_SSRU_PACKED
inline constexpr std::size_t kPosTableMaxPos = 512;

#if defined(__linux__) && defined(__aarch64__)
inline constexpr bool kUseFusedBias = true;
#else
inline constexpr bool kUseFusedBias = false;
#endif
#endif

inline std::size_t multiply(std::size_t a, std::size_t b) {
  if (b && a > std::numeric_limits<std::size_t>::max() / b)
    throw std::invalid_argument("SSRU tensor size overflow");
  return a * b;
}

inline void validate(const TensorView& tensor, const char* name) {
  std::size_t size = 1;
  for (auto dim : tensor.shape) {
    if (dim <= 0 || static_cast<std::uint64_t>(dim) > std::numeric_limits<std::size_t>::max())
      throw std::invalid_argument(std::string("SSRU invalid shape: ") + name);
    size = multiply(size, static_cast<std::size_t>(dim));
  }
  if (!tensor.data || size != tensor.size)
    throw std::invalid_argument(std::string("SSRU invalid storage: ") + name);
}

inline void validateInt8(const Int8TensorView& tensor, const char* name) {
  std::size_t size = 1;
  for (auto dim : tensor.shape) {
    if (dim <= 0 || static_cast<std::uint64_t>(dim) > std::numeric_limits<std::size_t>::max())
      throw std::invalid_argument(std::string("SSRU invalid shape: ") + name);
    size = multiply(size, static_cast<std::size_t>(dim));
  }
  if (!tensor.data || size != tensor.size)
    throw std::invalid_argument(std::string("SSRU invalid storage: ") + name);
  if (!std::isfinite(tensor.scale) || tensor.scale < 0.0f)
    throw std::invalid_argument(std::string("SSRU invalid scale: ") + name);
}

inline void finite(const float* data, std::size_t size, const char* name) {
  std::size_t i = 0;
#if defined(__x86_64__) || defined(_M_X64)
  const __m128i mask = _mm_set1_epi32(0x7f800000);
  __m128i b0 = _mm_setzero_si128(), b1 = _mm_setzero_si128();
  for (; i + 8 <= size; i += 8) {
    const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + i));
    const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + i + 4));
    b0 = _mm_or_si128(b0, _mm_cmpeq_epi32(_mm_and_si128(v0, mask), mask));
    b1 = _mm_or_si128(b1, _mm_cmpeq_epi32(_mm_and_si128(v1, mask), mask));
  }
  if (_mm_movemask_epi8(_mm_or_si128(b0, b1)) != 0)
    throw std::runtime_error(std::string("SSRU nonfinite value: ") + name);
#elif defined(__aarch64__) || defined(_M_ARM64)
  const uint32x4_t mask = vdupq_n_u32(0x7f800000u);
  uint32x4_t b0 = vdupq_n_u32(0), b1 = vdupq_n_u32(0);
  for (; i + 8 <= size; i += 8) {
    const uint32x4_t v0 = vreinterpretq_u32_f32(vld1q_f32(data + i));
    const uint32x4_t v1 = vreinterpretq_u32_f32(vld1q_f32(data + i + 4));
    b0 = vorrq_u32(b0, vceqq_u32(vandq_u32(v0, mask), mask));
    b1 = vorrq_u32(b1, vceqq_u32(vandq_u32(v1, mask), mask));
  }
  if (vmaxvq_u32(vorrq_u32(b0, b1)) != 0)
    throw std::runtime_error(std::string("SSRU nonfinite value: ") + name);
#endif
  for (; i < size; ++i) {
    std::uint32_t bits;
    std::memcpy(&bits, &data[i], sizeof(bits));
    if ((bits & 0x7f800000u) == 0x7f800000u)
      throw std::runtime_error(std::string("SSRU nonfinite value: ") + name);
  }
}

inline void normalize(float* x, std::size_t dim, const float* scale, const float* bias) {
  float mean = 0;
  for (std::size_t i = 0; i < dim; ++i) mean += x[i];
  mean /= static_cast<float>(dim);
  float variance = 0;
  for (std::size_t i = 0; i < dim; ++i) {
    const float delta = x[i] - mean;
    variance += delta * delta;
  }
  variance /= static_cast<float>(dim);
  if (!std::isfinite(mean) || !std::isfinite(variance))
    throw std::runtime_error("SSRU normalization overflow");
  const float inverse = 1.0f / std::sqrt(variance + 1e-6f);
  for (std::size_t i = 0; i < dim; ++i)
    x[i] = ((x[i] - mean) * inverse) * scale[i] + bias[i];
  finite(x, dim, "normalization");
}

inline void scalarLinearRows(const Matrix& fp, const Int8TensorView& q8, const float* bias,
                             const float* input, std::size_t rows, float* output,
                             const char* label) {
  const std::size_t in_dim = q8.data ? static_cast<std::size_t>(q8.shape[0]) : fp.rows;
  const std::size_t out_dim = q8.data ? static_cast<std::size_t>(q8.shape[1]) : fp.cols;
  for (std::size_t r = 0; r < rows; ++r) {
    const float* x = input + r * in_dim;
    float* y = output + r * out_dim;
    for (std::size_t c = 0; c < out_dim; ++c) {
      float sum = 0.0f;
      if (q8.data) {
        const float ws = q8.scale;
        for (std::size_t k = 0; k < in_dim; ++k)
          sum += x[k] * (static_cast<float>(q8.data[k * out_dim + c]) * ws);
      } else {
        for (std::size_t k = 0; k < in_dim; ++k)
          sum += x[k] * fp.data[k * out_dim + c];
      }
      y[c] = bias ? (sum + bias[c]) : sum;
    }
  }
  finite(output, multiply(rows, out_dim), label);
}

struct WeightRegistry {
  std::unordered_map<std::string, const TensorView*> fp;
  std::unordered_map<std::string, const Int8TensorView*> i8;

  WeightRegistry(const std::vector<NamedTensor>& weights,
                 const std::vector<NamedInt8Tensor>& int8_weights) {
    for (const auto& w : weights) {
      if (!fp.emplace(w.name, &w.tensor).second)
        throw std::invalid_argument("SSRU duplicate weight: " + w.name);
    }
    for (const auto& w : int8_weights) {
      if (fp.count(w.name) || !i8.emplace(w.name, &w.tensor).second)
        throw std::invalid_argument("SSRU duplicate weight: " + w.name);
    }
  }

  const TensorView& getFp(const std::string& name) const {
    const auto it = fp.find(name);
    if (it == fp.end())
      throw std::invalid_argument("SSRU missing weight: " + name);
    validate(*it->second, name.c_str());
    return *it->second;
  }

  const float* vector(const std::string& name, std::size_t width) const {
    const auto& t = getFp(name);
    if (t.shape != std::vector<std::int64_t>{static_cast<std::int64_t>(width)} &&
        t.shape != std::vector<std::int64_t>{1, static_cast<std::int64_t>(width)})
      throw std::invalid_argument("SSRU invalid vector: " + name);
    finite(t.data, t.size, name.c_str());
    return t.data;
  }

  void loadEmbedding(const std::string& primary, const std::string& fallback,
                     std::size_t dim, const char* invalid_msg, const char* finite_name,
                     TensorView& out_fp, Int8TensorView& out_i8,
                     std::size_t& out_vocab) const {
    const std::string emb_name =
        (i8.count(primary) || fp.count(primary)) ? primary : fallback;
    if (const auto i8_it = i8.find(emb_name); i8_it != i8.end()) {
      validateInt8(*i8_it->second, emb_name.c_str());
      out_i8 = *i8_it->second;
      if (out_i8.shape.size() != 2 ||
          out_i8.shape[1] != static_cast<std::int64_t>(dim) ||
          out_i8.shape[0] < 2)
        throw std::invalid_argument(invalid_msg);
      out_vocab = static_cast<std::size_t>(out_i8.shape[0]);
    } else {
      out_fp = getFp(emb_name);
      if (out_fp.shape.size() != 2 ||
          out_fp.shape[1] != static_cast<std::int64_t>(dim) ||
          out_fp.shape[0] < 2)
        throw std::invalid_argument(invalid_msg);
      finite(out_fp.data, out_fp.size, finite_name);
      out_vocab = static_cast<std::size_t>(out_fp.shape[0]);
    }
  }

  void loadPositionConstants(std::size_t dim,
                             std::vector<float>& frequency,
                             std::vector<float>& offset) const {
    frequency.resize(dim);
    offset.resize(dim);
    if (fp.count("position_frequency") || fp.count("position_offset")) {
      const auto* freq = vector("position_frequency", dim);
      const auto* off = vector("position_offset", dim);
      std::copy_n(freq, dim, frequency.data());
      std::copy_n(off, dim, offset.data());
    } else {
      const auto half = dim / 2;
      const double pi = std::acos(-1.0);
      for (std::size_t i = 0; i < dim; ++i) {
        frequency[i] = static_cast<float>(
            std::pow(1e-4, static_cast<double>(i % half) / (half - 1)));
        offset[i] = static_cast<float>((i / half) * pi / 2);
      }
    }
  }
};

template <typename LinearT>
inline LinearT loadLinear(const WeightRegistry& reg, const std::string& name,
                          const std::string& bias, std::size_t input,
                          std::size_t output = 0) {
  if (const auto i8_it = reg.i8.find(name); i8_it != reg.i8.end()) {
    const auto& t = *i8_it->second;
    validateInt8(t, name.c_str());
    if (t.shape.size() != 2 || t.shape[0] != static_cast<std::int64_t>(input) ||
        (output && t.shape[1] != static_cast<std::int64_t>(output)))
      throw std::invalid_argument("SSRU invalid matrix: " + name);
    const auto cols = static_cast<std::size_t>(t.shape[1]);
    return LinearT{Matrix{name, nullptr, input, cols}, t,
                   bias.empty() ? nullptr : reg.vector(bias, cols)};
  }
  const auto& t = reg.getFp(name);
  if (t.shape.size() != 2 || t.shape[0] != static_cast<std::int64_t>(input) ||
      (output && t.shape[1] != static_cast<std::int64_t>(output)))
    throw std::invalid_argument("SSRU invalid matrix: " + name);
  finite(t.data, t.size, name.c_str());
  const auto cols = static_cast<std::size_t>(t.shape[1]);
  return LinearT{Matrix{name, t.data, input, cols}, Int8TensorView{},
                 bias.empty() ? nullptr : reg.vector(bias, cols)};
}

#ifdef MTRAN_SSRU_PACKED
struct PackedMat {
  std::unique_ptr<packed::Weight> weight;
  const float* extra_bias = nullptr;
  std::size_t rows = 0;
  std::size_t cols = 0;
};

template <typename LinearT>
inline PackedMat packLinearMat(const LinearT& l, bool force_separate = false) {
  PackedMat pm;
  pm.rows = l.weight.rows;
  pm.cols = l.weight.cols;
  const bool fuse = kUseFusedBias && !force_separate;
  if (l.int8_weight.data) {
    pm.weight = std::make_unique<packed::Weight>(packed::Weight::packInt8(
        l.int8_weight.data, l.int8_weight.scale, pm.rows, pm.cols,
        fuse ? l.bias : nullptr, fuse ? nullptr : l.bias, true));
    pm.extra_bias = nullptr;
  } else {
    pm.weight = std::make_unique<packed::Weight>(l.weight.data, pm.rows, pm.cols);
    pm.extra_bias = l.bias;
  }
  return pm;
}

inline void addExtraBiasSlice(const float* bias, std::size_t rows, std::size_t stride,
                              std::size_t col_begin, std::size_t col_end, bool relu,
                              float* out) {
  for (std::size_t r = 0; r < rows; ++r) {
    float* row = out + r * stride;
    if (relu) {
      for (std::size_t c = col_begin; c < col_end; ++c)
        row[c] = std::max(0.0f, bias ? (row[c] + bias[c]) : row[c]);
    } else if (bias) {
      for (std::size_t c = col_begin; c < col_end; ++c)
        row[c] += bias[c];
    }
  }
}

inline void runMultiplySlice(const PackedMat& pm,
                             const std::uint8_t* a_q,
                             const float* a_scales,
                             const std::uint8_t* a_zps,
                             std::size_t rows,
                             float* out,
                             std::size_t out_stride,
                             float* out_maxs,
                             bool relu,
                             std::size_t col_begin,
                             std::size_t col_end) {
  if (relu && !pm.extra_bias) {
    pm.weight->multiplyBatchReluMinMax(a_q, a_scales, a_zps, rows, out, out_stride,
                                       out_maxs, col_begin, col_end);
    return;
  }
  if (pm.extra_bias && kUseFusedBias && col_begin == 0 && col_end == pm.cols &&
      reinterpret_cast<std::uintptr_t>(a_q) % 32 == 0) {
    for (std::size_t r = 0; r < rows; ++r) {
      pm.weight->multiply(a_q + r * pm.rows, 1, a_scales[r], a_zps[r],
                          out + r * out_stride, pm.extra_bias, nullptr);
      if (relu) {
        float* row = out + r * out_stride;
        float mx = 0.0f;
        for (std::size_t c = 0; c < pm.cols; ++c) {
          const float v = std::max(0.0f, row[c]);
          row[c] = v;
          if (v > mx) mx = v;
        }
        if (out_maxs) out_maxs[r] = mx;
      }
    }
    return;
  }
  pm.weight->multiplyBatch(a_q, a_scales, a_zps, rows, out, out_stride, col_begin, col_end);
  if (pm.extra_bias || relu) {
    addExtraBiasSlice(pm.extra_bias, rows, out_stride, col_begin, col_end, relu, out);
  }
}
#endif

}  // namespace mtran::ssru::detail
