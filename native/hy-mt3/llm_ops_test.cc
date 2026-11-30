#include "llm_ops.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

namespace {

using namespace mtran::hy_mt3::ops;

void threadPoolRun(void*, std::size_t total, void (*fn)(void*, std::size_t), void* usr) {
  const std::size_t nthreads = std::min<std::size_t>(4, total);
  if (nthreads <= 1) {
    for (std::size_t i = 0; i < total; ++i) fn(usr, i);
    return;
  }
  std::vector<std::thread> threads;
  threads.reserve(nthreads);
  for (std::size_t tid = 0; tid < nthreads; ++tid) {
    threads.emplace_back([&, tid] {
      for (std::size_t i = tid; i < total; i += nthreads) {
        fn(usr, i);
      }
    });
  }
  for (auto& t : threads) t.join();
}

void testRopeQkNorm() {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  constexpr std::size_t B = 2;
  constexpr std::size_t S = 3;
  constexpr std::size_t nqh = 16;
  constexpr std::size_t nkvh = 4;
  constexpr std::size_t hd = 128;
  constexpr std::size_t max_pos = 16;
  constexpr float eps = 1e-5f;
  const std::size_t q_dim = nqh * hd;
  const std::size_t kv_dim = nkvh * hd;
  const std::size_t qkv_dim = q_dim + 2 * kv_dim;

  std::vector<float> qkv(B * S * qkv_dim);
  for (float& v : qkv) v = dist(rng);
  std::vector<std::int64_t> pos_ids = {0, 5, 11, 2, 15, 7};
  std::vector<float> cos_cache(max_pos * (hd / 2)), sin_cache(max_pos * (hd / 2));
  for (std::size_t p = 0; p < max_pos; ++p) {
    for (std::size_t i = 0; i < hd / 2; ++i) {
      const float angle = static_cast<float>(p) * std::pow(10000.0f, -2.0f * static_cast<float>(i) / hd);
      cos_cache[p * (hd / 2) + i] = std::cos(angle);
      sin_cache[p * (hd / 2) + i] = std::sin(angle);
    }
  }
  std::vector<float> qw(hd), kw(hd);
  for (std::size_t i = 0; i < hd; ++i) {
    qw[i] = 0.5f + 0.01f * static_cast<float>(i);
    kw[i] = 1.2f - 0.005f * static_cast<float>(i);
  }

  std::vector<float> q_out(B * S * q_dim), k_out(B * S * kv_dim), v_out(B * S * kv_dim);
  ParallelInvoker par{nullptr, threadPoolRun};
  hunyuanRopeQkNorm(
      qkv.data(), pos_ids.data(), cos_cache.data(), sin_cache.data(), max_pos,
      qw.data(), kw.data(), B, S, nqh, nkvh, hd, eps,
      q_out.data(), k_out.data(), v_out.data(), par);

  // Scalar reference: RoPE FIRST (half-split NeoX), RMSNorm SECOND.
  for (std::size_t t = 0; t < B * S; ++t) {
    const std::size_t p = static_cast<std::size_t>(pos_ids[t]);
    const float* c = cos_cache.data() + p * 64;
    const float* s = sin_cache.data() + p * 64;
    const float* row = qkv.data() + t * qkv_dim;
    for (std::size_t h = 0; h < nqh; ++h) {
      const float* x = row + h * hd;
      float r[128];
      float sq = 0.0f;
      for (std::size_t i = 0; i < 64; ++i) {
        r[i] = x[i] * c[i] - x[i + 64] * s[i];
        r[i + 64] = x[i + 64] * c[i] + x[i] * s[i];
        sq += r[i] * r[i] + r[i + 64] * r[i + 64];
      }
      const float inv = 1.0f / std::sqrt(sq / 128.0f + eps);
      for (std::size_t d = 0; d < 128; ++d) {
        const float ref = r[d] * inv * qw[d];
        const float got = q_out[t * q_dim + h * 128 + d];
        assert(std::abs(got - ref) < 1e-5f);
      }
    }
    for (std::size_t h = 0; h < nkvh; ++h) {
      const float* x = row + q_dim + h * hd;
      float r[128];
      float sq = 0.0f;
      for (std::size_t i = 0; i < 64; ++i) {
        r[i] = x[i] * c[i] - x[i + 64] * s[i];
        r[i + 64] = x[i + 64] * c[i] + x[i] * s[i];
        sq += r[i] * r[i] + r[i + 64] * r[i + 64];
      }
      const float inv = 1.0f / std::sqrt(sq / 128.0f + eps);
      for (std::size_t d = 0; d < 128; ++d) {
        const float ref = r[d] * inv * kw[d];
        const float got = k_out[t * kv_dim + h * 128 + d];
        assert(std::abs(got - ref) < 1e-5f);
      }
    }
    for (std::size_t d = 0; d < kv_dim; ++d) {
      assert(v_out[t * kv_dim + d] == row[q_dim + kv_dim + d]);
    }
  }
  std::cout << "[PASS] testRopeQkNorm\n";
}

void testSwiGLU() {
  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
  constexpr std::size_t rows = 5;
  constexpr std::size_t inter = 1539;  // non-multiple of 8 to check tail
  std::vector<float> gate_up(rows * 2 * inter);
  for (float& v : gate_up) v = dist(rng);
  gate_up[0] = -100.0f;
  gate_up[1] = 100.0f;

  std::vector<float> out(rows * inter);
  ParallelInvoker par{nullptr, threadPoolRun};
  swiglu(gate_up.data(), rows, inter, out.data(), par);

  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t i = 0; i < inter; ++i) {
      const float g = gate_up[r * 2 * inter + i];
      const float u = gate_up[r * 2 * inter + inter + i];
      const float ref = (g / (1.0f + std::exp(-g))) * u;
      assert(std::abs(out[r * inter + i] - ref) < 1e-5f);
    }
  }
  std::cout << "[PASS] testSwiGLU\n";
}

void testShortlistLmHeadQ4() {
  std::mt19937 rng(999);
  std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
  std::uniform_int_distribution<int> byte_dist(0, 255);

  constexpr std::size_t B = 2;
  constexpr std::size_t S = 5;
  constexpr std::size_t H = 256;
  constexpr std::size_t V = 600;
  constexpr float rep = 1.25f;

  std::vector<float> hidden(B * S * H);
  for (float& v : hidden) v = fdist(rng);

  std::vector<std::uint8_t> lm_q4(V * (H / 2));
  for (std::uint8_t& b : lm_q4) b = static_cast<std::uint8_t>(byte_dist(rng));
  std::vector<float> lm_scales(V * (H / 64));
  for (float& s : lm_scales) s = 0.02f + std::abs(fdist(rng)) * 0.1f;

  std::vector<std::int64_t> input_ids = {10, 25, 300, 10, 400, 5, 6, 7, 8, 9};
  std::vector<std::int32_t> penalized_ids = {12, 45, 500};
  std::vector<std::int32_t> shortlist_ids = {5, 10, 12, 25, 45, 100, 250, 300, 400, 500, 599};

  auto scalar_ref = [&](const std::vector<std::int32_t>& shortlist) {
    std::vector<std::int64_t> out(B * S);
    const std::size_t nb = H / 64;
    const std::size_t cnt = shortlist.empty() ? V : shortlist.size();
    for (std::size_t b = 0; b < B; ++b) {
      for (std::size_t s = 0; s < S; ++s) {
        const float* x = hidden.data() + (b * S + s) * H;
        float best_score = -std::numeric_limits<float>::infinity();
        std::int64_t best_tok = 0;
        for (std::size_t k = 0; k < cnt; ++k) {
          const std::size_t v = shortlist.empty() ? k : static_cast<std::size_t>(shortlist[k]);
          float logit = 0.0f;
          for (std::size_t blk = 0; blk < nb; ++blk) {
            float bs = 0.0f;
            const std::uint8_t* qp = lm_q4.data() + v * (H / 2) + blk * 32;
            for (std::size_t j = 0; j < 32; ++j) {
              const float w0 = static_cast<float>(static_cast<int>(qp[j] & 0x0Fu) - 8);
              const float w1 = static_cast<float>(static_cast<int>(qp[j] >> 4) - 8);
              bs += w0 * x[blk * 64 + 2 * j] + w1 * x[blk * 64 + 2 * j + 1];
            }
            logit += bs * lm_scales[v * nb + blk];
          }
          bool pen = std::find(penalized_ids.begin(), penalized_ids.end(), static_cast<std::int32_t>(v)) != penalized_ids.end();
          if (!pen) {
            for (std::size_t j = 0; j <= s; ++j) {
              if (input_ids[b * S + j] == static_cast<std::int64_t>(v)) {
                pen = true;
                break;
              }
            }
          }
          if (pen && rep != 1.0f) {
            logit = logit > 0.0f ? logit / rep : logit * rep;
          }
          if (k == 0 || logit > best_score) {
            best_score = logit;
            best_tok = static_cast<std::int64_t>(v);
          }
        }
        out[b * S + s] = best_tok;
      }
    }
    return out;
  };

  ParallelInvoker par{nullptr, threadPoolRun};
  for (const auto& sl : {std::vector<std::int32_t>{}, shortlist_ids}) {
    std::vector<std::int64_t> got(B * S);
    shortlistLmHeadQ4(
        hidden.data(), lm_q4.data(), lm_scales.data(),
        B, S, H, V,
        sl.empty() ? nullptr : sl.data(), sl.size(),
        penalized_ids.data(), penalized_ids.size(),
        input_ids.data(), rep, got.data(), par);
    const auto ref = scalar_ref(sl);
    assert(got == ref);
  }
  std::cout << "[PASS] testShortlistLmHeadQ4\n";
}

std::size_t align64(std::size_t v) { return (v + 63) & ~std::size_t(63); }

void testMmapMoe(std::uint32_t bits) {
  std::mt19937 rng(bits == 4 ? 777 : 888);
  std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
  std::uniform_int_distribution<int> bdist(0, 255);

  constexpr std::size_t numLayers = 4;
  constexpr std::size_t firstMoELayer = 1;
  constexpr std::size_t layerIdx = 2;
  constexpr std::size_t numExperts = 8;
  constexpr std::size_t topK = 3;
  constexpr std::size_t H = 128;
  constexpr std::size_t I = 64;
  constexpr float routeScale = 2.826f;
  constexpr std::size_t B = 1;
  constexpr std::size_t S = 3;

  const std::size_t bpb = bits == 4 ? 32 : 16;
  const std::size_t nb_h = H / 64;
  const std::size_t nb_i = I / 64;
  const std::size_t gate_q_bytes = I * nb_h * bpb;
  const std::size_t gate_bytes = gate_q_bytes + I * nb_h * sizeof(float);
  const std::size_t up_q_bytes = gate_q_bytes;
  const std::size_t up_bytes = gate_bytes;
  const std::size_t down_q_bytes = H * nb_i * bpb;
  const std::size_t down_bytes = down_q_bytes + H * nb_i * sizeof(float);
  const std::size_t expert_stride = align64(gate_bytes + up_bytes + down_bytes);
  const std::size_t layer_bytes = numExperts * expert_stride;

  MoeHeader hdr{};
  std::memcpy(hdr.magic, "MTMOE001", 8);
  hdr.version = 1;
  hdr.numLayers = numLayers;
  hdr.firstMoELayer = firstMoELayer;
  hdr.numExperts = numExperts;
  hdr.topK = topK;
  hdr.hiddenSize = H;
  hdr.moeInterSize = I;
  hdr.bits = bits;
  hdr.blockSize = 64;
  hdr.routeScale = routeScale;
  hdr.layerOffsets[layerIdx] = sizeof(MoeHeader);

  std::vector<std::uint8_t> layer_buf(layer_bytes, 0);
  for (std::size_t e = 0; e < numExperts; ++e) {
    std::uint8_t* eb = layer_buf.data() + e * expert_stride;
    for (std::size_t i = 0; i < gate_q_bytes; ++i) eb[i] = static_cast<std::uint8_t>(bdist(rng));
    auto* gs = reinterpret_cast<float*>(eb + gate_q_bytes);
    for (std::size_t i = 0; i < I * nb_h; ++i) gs[i] = 0.05f + std::abs(fdist(rng)) * 0.1f;

    std::uint8_t* ub = eb + gate_bytes;
    for (std::size_t i = 0; i < up_q_bytes; ++i) ub[i] = static_cast<std::uint8_t>(bdist(rng));
    auto* us = reinterpret_cast<float*>(ub + up_q_bytes);
    for (std::size_t i = 0; i < I * nb_h; ++i) us[i] = 0.05f + std::abs(fdist(rng)) * 0.1f;

    std::uint8_t* db = ub + up_bytes;
    for (std::size_t i = 0; i < down_q_bytes; ++i) db[i] = static_cast<std::uint8_t>(bdist(rng));
    auto* ds = reinterpret_cast<float*>(db + down_q_bytes);
    for (std::size_t i = 0; i < H * nb_i; ++i) ds[i] = 0.05f + std::abs(fdist(rng)) * 0.1f;
  }

  const char* env_tmp = std::getenv("MTRAN_TMP_DIR");
  std::filesystem::path tmp_dir = (env_tmp && *env_tmp)
      ? std::filesystem::path(env_tmp)
      : (std::filesystem::exists("../../.git") ? std::filesystem::path("../../.tmp") : std::filesystem::path(".tmp"));
  std::filesystem::create_directories(tmp_dir);
  std::filesystem::path bin_path = tmp_dir / ("test_moe_q" + std::to_string(bits) + ".mtran.bin");
  {
    std::ofstream ofs(bin_path, std::ios::binary | std::ios::trunc);
    assert(ofs.is_open());
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(layer_buf.data()), static_cast<std::streamsize>(layer_buf.size()));
    assert(ofs.good());
  }

  std::vector<float> hidden(B * S * H), router_w(numExperts * H), expert_bias(numExperts);
  for (float& v : hidden) v = fdist(rng);
  for (float& v : router_w) v = fdist(rng);
  for (float& v : expert_bias) v = fdist(rng) * 0.2f;

  auto archive = MmapMoeManager::instance().get(bin_path.string());
  assert(archive != nullptr);

  std::vector<float> got(B * S * H);
  ParallelInvoker par{nullptr, threadPoolRun};
  mmapMoeForward(
      *archive, layerIdx, topK, routeScale,
      hidden.data(), B, S, router_w.data(), expert_bias.data(),
      got.data(), 1, par);

  // Scalar reference for MmapMoE.
  std::vector<float> ref(B * S * H, 0.0f);
  auto dequant_matvec = [&](const float* x, const std::uint8_t* qd, const float* sc,
                            std::size_t rows, std::size_t cols, std::vector<float>& y) {
    y.assign(rows, 0.0f);
    const std::size_t nb = cols / 64;
    for (std::size_t r = 0; r < rows; ++r) {
      float sum = 0.0f;
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* qp = qd + (r * nb + b) * bpb;
        const float* xb = x + b * 64;
        float bs = 0.0f;
        if (bits == 4) {
          for (std::size_t j = 0; j < 32; ++j) {
            bs += static_cast<float>(static_cast<int>(qp[j] & 0x0Fu) - 8) * xb[2 * j] +
                  static_cast<float>(static_cast<int>(qp[j] >> 4) - 8) * xb[2 * j + 1];
          }
        } else {
          for (std::size_t j = 0; j < 16; ++j) {
            for (int k = 0; k < 4; ++k) {
              bs += static_cast<float>(static_cast<int>((qp[j] >> (2 * k)) & 0x03u) - 2) * xb[4 * j + k];
            }
          }
        }
        sum += bs * sc[r * nb + b];
      }
      y[r] = sum;
    }
  };

  for (std::size_t t = 0; t < B * S; ++t) {
    const float* x = hidden.data() + t * H;
    std::vector<float> probs(numExperts);
    std::vector<std::size_t> idx(numExperts);
    for (std::size_t e = 0; e < numExperts; ++e) {
      float d = 0.0f;
      for (std::size_t h = 0; h < H; ++h) d += router_w[e * H + h] * x[h];
      probs[e] = 1.0f / (1.0f + std::exp(-d));
      idx[e] = e;
    }
    std::partial_sort(idx.begin(), idx.begin() + topK, idx.end(), [&](std::size_t a, std::size_t b) {
      const float sa = probs[a] + expert_bias[a];
      const float sb = probs[b] + expert_bias[b];
      if (sa != sb) return sa > sb;
      return a < b;
    });
    float sum_p = 0.0f;
    for (std::size_t k = 0; k < topK; ++k) sum_p += probs[idx[k]];
    const float norm = routeScale / sum_p;
    for (std::size_t k = 0; k < topK; ++k) {
      const std::size_t e = idx[k];
      const float w = probs[e] * norm;
      const std::uint8_t* eb = layer_buf.data() + e * expert_stride;
      std::vector<float> g, u, act, d;
      dequant_matvec(x, eb, reinterpret_cast<const float*>(eb + gate_q_bytes), I, H, g);
      dequant_matvec(x, eb + gate_bytes, reinterpret_cast<const float*>(eb + gate_bytes + up_q_bytes), I, H, u);
      act.resize(I);
      for (std::size_t i = 0; i < I; ++i) act[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
      dequant_matvec(act.data(), eb + gate_bytes + up_bytes,
                     reinterpret_cast<const float*>(eb + gate_bytes + up_bytes + down_q_bytes), H, I, d);
      for (std::size_t h = 0; h < H; ++h) ref[t * H + h] += w * d[h];
    }
  }

  for (std::size_t i = 0; i < B * S * H; ++i) {
    assert(std::abs(got[i] - ref[i]) < 1e-5f);
  }

  archive.reset();
  std::error_code ec;
  std::filesystem::remove(bin_path, ec);
  std::cout << "[PASS] testMmapMoe (bits=" << bits << ")\n";
}

}  // namespace

int main() {
  std::cout << "llmBackend = " << llmBackend() << "\n";
  testRopeQkNorm();
  testSwiGLU();
  testShortlistLmHeadQ4();
  testMmapMoe(4);
  testMmapMoe(2);
  std::cout << "ALL LLM OPS TESTS PASSED\n";
  return 0;
}
