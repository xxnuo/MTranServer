#include "llm_ops.h"
#include "llm_ops_internal.h"
#include "gpu_protocol.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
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

  // Test qk_norm_before_rope = true: RMSNorm FIRST, RoPE SECOND (hy_v3 30B-A3B).
  std::fill(q_out.begin(), q_out.end(), 0.0f);
  std::fill(k_out.begin(), k_out.end(), 0.0f);
  std::fill(v_out.begin(), v_out.end(), 0.0f);
  hunyuanRopeQkNorm(
      qkv.data(), pos_ids.data(), cos_cache.data(), sin_cache.data(), max_pos,
      qw.data(), kw.data(), B, S, nqh, nkvh, hd, eps,
      q_out.data(), k_out.data(), v_out.data(), par, /*qk_norm_before_rope=*/true);
  for (std::size_t t = 0; t < B * S; ++t) {
    const std::size_t p = static_cast<std::size_t>(pos_ids[t]);
    const float* c = cos_cache.data() + p * 64;
    const float* s = sin_cache.data() + p * 64;
    const float* row = qkv.data() + t * qkv_dim;
    for (std::size_t h = 0; h < nqh; ++h) {
      const float* x = row + h * hd;
      float sq = 0.0f;
      for (std::size_t d = 0; d < 128; ++d) sq += x[d] * x[d];
      const float inv = 1.0f / std::sqrt(sq / 128.0f + eps);
      float n[128];
      for (std::size_t d = 0; d < 128; ++d) n[d] = x[d] * inv * qw[d];
      for (std::size_t i = 0; i < 64; ++i) {
        const float r0 = n[i] * c[i] - n[i + 64] * s[i];
        const float r1 = n[i + 64] * c[i] + n[i] * s[i];
        assert(std::abs(q_out[t * q_dim + h * 128 + i] - r0) < 1e-5f);
        assert(std::abs(q_out[t * q_dim + h * 128 + i + 64] - r1) < 1e-5f);
      }
    }
    for (std::size_t h = 0; h < nkvh; ++h) {
      const float* x = row + q_dim + h * hd;
      float sq = 0.0f;
      for (std::size_t d = 0; d < 128; ++d) sq += x[d] * x[d];
      const float inv = 1.0f / std::sqrt(sq / 128.0f + eps);
      float n[128];
      for (std::size_t d = 0; d < 128; ++d) n[d] = x[d] * inv * kw[d];
      for (std::size_t i = 0; i < 64; ++i) {
        const float r0 = n[i] * c[i] - n[i + 64] * s[i];
        const float r1 = n[i + 64] * c[i] + n[i] * s[i];
        assert(std::abs(k_out[t * kv_dim + h * 128 + i] - r0) < 1e-5f);
        assert(std::abs(k_out[t * kv_dim + h * 128 + i + 64] - r1) < 1e-5f);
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

void testShortlistLmHeadQ4Case(std::size_t B, std::size_t S) {
  std::mt19937 rng(static_cast<std::uint32_t>(999 + B * 17 + S));
  std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
  std::uniform_int_distribution<int> byte_dist(0, 255);

  constexpr std::size_t H = 256;
  constexpr std::size_t V = 600;
  constexpr float rep = 1.25f;

  std::vector<float> hidden(B * S * H);
  for (float& v : hidden) v = fdist(rng);

  std::vector<std::uint8_t> lm_q4(V * (H / 2));
  for (std::uint8_t& b : lm_q4) b = static_cast<std::uint8_t>(byte_dist(rng));
  std::vector<float> lm_scales(V * (H / 64));
  for (float& s : lm_scales) s = 0.02f + std::abs(fdist(rng)) * 0.1f;

  std::vector<std::int64_t> input_ids(B * S);
  for (std::size_t i = 0; i < B * S; ++i) input_ids[i] = static_cast<std::int64_t>((i * 37 + 5) % V);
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
  std::cout << "[PASS] testShortlistLmHeadQ4Case(" << B << "x" << S << ")\n";
}

void testShortlistLmHeadQ4() {
  testShortlistLmHeadQ4Case(2, 5);
  testShortlistLmHeadQ4Case(7, 5);  // K_tile=32 + 3 tail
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

  const std::size_t bpb = bits == 4 ? 32 : (bits == 3 ? 24 : 16);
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
        } else if (bits == 3) {
          std::uint16_t hi1[4];
          std::memcpy(hi1, qp + 16, sizeof(hi1));
          for (std::size_t j = 0; j < 16; ++j) {
            for (int k = 0; k < 4; ++k) {
              const int q = static_cast<int>((qp[j] >> (2 * k)) & 0x03u) |
                            (static_cast<int>((hi1[k] >> j) & 1u) << 2);
              bs += static_cast<float>(q - 4) * xb[4 * j + k];
            }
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

void testMmapMoeFlags3(std::uint32_t bits) {
  std::mt19937 rng(bits == 4 ? 1777 : 1888);
  std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
  std::uniform_int_distribution<int> bdist(0, 255);

  constexpr std::size_t numLayers = 3;
  constexpr std::size_t firstMoELayer = 1;
  constexpr std::size_t layerIdx = 1;
  constexpr std::size_t numExperts = 6;
  constexpr std::size_t topK = 2;
  constexpr std::size_t H = 128;
  constexpr std::size_t I = 64;
  constexpr float routeScale = 2.826f;
  constexpr std::size_t B = 1;
  constexpr std::size_t S = 3;

  const std::size_t bpb = bits == 4 ? 32 : (bits == 3 ? 24 : 16);
  const std::size_t nb_h = H / 64;
  const std::size_t nb_i = I / 64;
  const std::size_t gu_q_bytes = 2 * I * nb_h * bpb;
  const std::size_t gu_bytes = gu_q_bytes + 2 * I * nb_h * sizeof(std::uint16_t);
  const std::size_t down_q_bytes = H * nb_i * bpb;
  const std::size_t down_bytes = down_q_bytes + H * nb_i * sizeof(std::uint16_t);
  const std::size_t expert_stride = align64(gu_bytes + down_bytes);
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
  hdr.flags = 3;
  hdr.layerOffsets[layerIdx] = sizeof(MoeHeader);

  std::vector<std::uint8_t> layer_buf(layer_bytes, 0);
  for (std::size_t e = 0; e < numExperts; ++e) {
    std::uint8_t* eb = layer_buf.data() + e * expert_stride;
    for (std::size_t i = 0; i < gu_q_bytes; ++i) eb[i] = static_cast<std::uint8_t>(bdist(rng));
    auto* gus = reinterpret_cast<std::uint16_t*>(eb + gu_q_bytes);
    for (std::size_t i = 0; i < 2 * I * nb_h; ++i) {
      gus[i] = mtran::hy_mt3::gpu::fp32ToFp16(0.05f + std::abs(fdist(rng)) * 0.1f);
    }
    std::uint8_t* db = eb + gu_bytes;
    for (std::size_t i = 0; i < down_q_bytes; ++i) db[i] = static_cast<std::uint8_t>(bdist(rng));
    auto* ds = reinterpret_cast<std::uint16_t*>(db + down_q_bytes);
    for (std::size_t i = 0; i < H * nb_i; ++i) {
      ds[i] = mtran::hy_mt3::gpu::fp32ToFp16(0.05f + std::abs(fdist(rng)) * 0.1f);
    }
  }

  const char* env_tmp = std::getenv("MTRAN_TMP_DIR");
  std::filesystem::path tmp_dir = (env_tmp && *env_tmp)
      ? std::filesystem::path(env_tmp)
      : (std::filesystem::exists("../../.git") ? std::filesystem::path("../../.tmp") : std::filesystem::path(".tmp"));
  std::filesystem::create_directories(tmp_dir);
  std::filesystem::path bin_path = tmp_dir / ("test_moe_f3_q" + std::to_string(bits) + ".mtran.bin");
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
  assert(archive->isFp16Scales());
  assert(archive->isFusedGateUp());

  std::vector<float> got(B * S * H);
  ParallelInvoker par{nullptr, threadPoolRun};
  mmapMoeForward(*archive, layerIdx, topK, routeScale, hidden.data(), B, S, router_w.data(), expert_bias.data(), got.data(), 0, par);

  auto dequant_matvec = [&](const float* x, const std::uint8_t* qd, const std::uint16_t* sc,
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
        } else if (bits == 3) {
          std::uint16_t hi1[4];
          std::memcpy(hi1, qp + 16, sizeof(hi1));
          for (std::size_t j = 0; j < 16; ++j) {
            for (int k = 0; k < 4; ++k) {
              const int q = static_cast<int>((qp[j] >> (2 * k)) & 0x03u) |
                            (static_cast<int>((hi1[k] >> j) & 1u) << 2);
              bs += static_cast<float>(q - 4) * xb[4 * j + k];
            }
          }
        } else {
          for (std::size_t j = 0; j < 16; ++j) {
            for (int k = 0; k < 4; ++k) {
              bs += static_cast<float>(static_cast<int>((qp[j] >> (2 * k)) & 0x03u) - 2) * xb[4 * j + k];
            }
          }
        }
        sum += bs * mtran::hy_mt3::gpu::fp16ToFp32(sc[r * nb + b]);
      }
      y[r] = sum;
    }
  };

  std::vector<float> ref(B * S * H, 0.0f);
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
      std::vector<float> gu, act, d;
      dequant_matvec(x, eb, reinterpret_cast<const std::uint16_t*>(eb + gu_q_bytes), 2 * I, H, gu);
      act.resize(I);
      for (std::size_t i = 0; i < I; ++i) act[i] = (gu[i] / (1.0f + std::exp(-gu[i]))) * gu[I + i];
      dequant_matvec(act.data(), eb + gu_bytes, reinterpret_cast<const std::uint16_t*>(eb + gu_bytes + down_q_bytes), H, I, d);
      for (std::size_t h = 0; h < H; ++h) ref[t * H + h] += w * d[h];
    }
  }
  for (std::size_t i = 0; i < B * S * H; ++i) {
    assert(std::abs(got[i] - ref[i]) < 1e-5f);
  }
  archive.reset();
  std::error_code ec;
  std::filesystem::remove(bin_path, ec);
  std::cout << "[PASS] testMmapMoeFlags3 (bits=" << bits << ")\n";
}

void testQuantizedMatmulAndGqaF16() {
  std::mt19937 rng(2026);
  std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
  std::uniform_int_distribution<int> bdist(0, 255);

  constexpr std::size_t K = 256;
  constexpr std::size_t N = 19;  // non-multiple of 4 to test tails
  constexpr std::size_t nb = K / 64;
  for (std::size_t M : {std::size_t(1), std::size_t(4), std::size_t(7), std::size_t(35)}) {
    std::vector<float> x(M * K), bias(N);
    for (float& v : x) v = fdist(rng);
    for (float& v : bias) v = fdist(rng) * 0.2f;

    std::vector<std::int8_t> xq_eo(M * K), xq_m4(M * K);
    std::vector<float> xs_eo(M * nb), xs_m4(M * nb);
    std::vector<std::int32_t> xsum8(M * nb), xsum2(M * nb);
    for (std::size_t m = 0; m < M; ++m) {
      quantizeRowBlock64EvenOdd(x.data() + m * K, K, xq_eo.data() + m * K, xs_eo.data() + m * nb, xsum8.data() + m * nb);
      quantizeRowBlock64Mod4(x.data() + m * K, K, xq_m4.data() + m * K, xs_m4.data() + m * nb, xsum2.data() + m * nb);
    }

    // Q4 fp32 + fp16 scales
    std::vector<std::uint8_t> w_q4(N * nb * 32);
    for (auto& b : w_q4) b = static_cast<std::uint8_t>(bdist(rng));
    std::vector<float> w_s32(N * nb);
    std::vector<std::uint16_t> w_s16(N * nb);
    for (std::size_t i = 0; i < N * nb; ++i) {
      w_s32[i] = 0.05f + std::abs(fdist(rng)) * 0.1f;
      w_s16[i] = mtran::hy_mt3::gpu::fp32ToFp16(w_s32[i]);
    }

    std::vector<float> out_q4(M * N, 0.0f);
    matmulQ4Block64Range(xq_eo.data(), xs_eo.data(), xsum8.data(), M, K, w_q4.data(), w_s16.data(), true, bias.data(), 0, N, out_q4.data(), N);
    for (std::size_t m = 0; m < M; ++m) {
      for (std::size_t r = 0; r < N; ++r) {
        float ref = bias[r];
        for (std::size_t b = 0; b < nb; ++b) {
          std::int32_t dot = 0;
          const std::uint8_t* qp = w_q4.data() + (r * nb + b) * 32;
          const std::int8_t* xe = xq_eo.data() + m * K + b * 64;
          const std::int8_t* xo = xe + 32;
          for (std::size_t j = 0; j < 32; ++j) {
            dot += static_cast<std::int32_t>(qp[j] & 0x0Fu) * xe[j] + static_cast<std::int32_t>(qp[j] >> 4) * xo[j];
          }
          dot -= xsum8[m * nb + b];
          ref += static_cast<float>(dot) * (xs_eo[m * nb + b] * mtran::hy_mt3::gpu::fp16ToFp32(w_s16[r * nb + b]));
        }
        assert(std::abs(out_q4[m * N + r] - ref) < 1e-4f);
      }
    }

    // Q2 fp16 scales + accum
    std::vector<std::uint8_t> w_q2(N * nb * 16);
    for (auto& b : w_q2) b = static_cast<std::uint8_t>(bdist(rng));
    std::vector<float> out_q2(M * N, 1.0f);
    matmulQ2Block64Range(xq_m4.data(), xs_m4.data(), xsum2.data(), M, K, w_q2.data(), w_s16.data(), true, nullptr, 0, N, out_q2.data(), N, 0.5f, true);
    for (std::size_t m = 0; m < M; ++m) {
      for (std::size_t r = 0; r < N; ++r) {
        float acc = 0.0f;
        for (std::size_t b = 0; b < nb; ++b) {
          std::int32_t dot = 0;
          const std::uint8_t* qp = w_q2.data() + (r * nb + b) * 16;
          const std::int8_t* xm = xq_m4.data() + m * K + b * 64;
          for (std::size_t j = 0; j < 16; ++j) {
            dot += static_cast<std::int32_t>(qp[j] & 0x03u) * xm[j] +
                   static_cast<std::int32_t>((qp[j] >> 2) & 0x03u) * xm[16 + j] +
                   static_cast<std::int32_t>((qp[j] >> 4) & 0x03u) * xm[32 + j] +
                   static_cast<std::int32_t>(qp[j] >> 6) * xm[48 + j];
          }
          dot -= xsum2[m * nb + b];
          acc += static_cast<float>(dot) * (xs_m4[m * nb + b] * mtran::hy_mt3::gpu::fp16ToFp32(w_s16[r * nb + b]));
        }
        const float ref = 1.0f + 0.5f * acc;
        assert(std::abs(out_q2[m * N + r] - ref) < 1e-4f);
      }
    }
  }

  // Test GQA FP16
  constexpr std::size_t nqh = 4, hd = 128, vlen = 7;
  std::vector<float> q(nqh * hd), k_f32(vlen * hd), v_f32(vlen * hd), attn_got(nqh * hd);
  for (float& x : q) x = fdist(rng);
  for (float& x : k_f32) x = fdist(rng);
  for (float& x : v_f32) x = fdist(rng);
  std::vector<std::uint16_t> k_f16(vlen * hd), v_f16(vlen * hd);
  f32ToF16Vec(k_f32.data(), k_f16.data(), vlen * hd);
  f32ToF16Vec(v_f32.data(), v_f16.data(), vlen * hd);
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  gqaAttentionGroupF16(q.data(), k_f16.data(), v_f16.data(), vlen, nqh, 0, hd, scale, attn_got.data());
  for (std::size_t qh = 0; qh < nqh; ++qh) {
    std::vector<float> scores(vlen);
    float mx = -1e30f;
    for (std::size_t t = 0; t < vlen; ++t) {
      float s = 0.0f;
      for (std::size_t d = 0; d < hd; ++d) {
        s += q[qh * hd + d] * mtran::hy_mt3::gpu::fp16ToFp32(k_f16[t * hd + d]);
      }
      scores[t] = s * scale;
      mx = std::max(mx, scores[t]);
    }
    float sum_e = 0.0f;
    for (std::size_t t = 0; t < vlen; ++t) { scores[t] = std::exp(scores[t] - mx); sum_e += scores[t]; }
    for (std::size_t d = 0; d < hd; ++d) {
      float ref = 0.0f;
      for (std::size_t t = 0; t < vlen; ++t) {
        ref += (scores[t] / sum_e) * mtran::hy_mt3::gpu::fp16ToFp32(v_f16[t * hd + d]);
      }
      assert(std::abs(attn_got[qh * hd + d] - ref) < 1e-4f);
    }
  }

  // Test DraftSubsequenceMatcher resync anywhere in draft
  mtran::hy_mt3::gpu::DraftSubsequenceMatcher matcher(std::vector<std::int32_t>{10, 11, 12, 99, 98, 97, 96, 95, 94, 93, 92, 91, 90, 50, 51, 52, 53});
  std::vector<std::int32_t> draft;
  auto is_stop = [](std::int32_t t) { return t == 2; };
  assert(matcher.propose(49, false, 50, 8, is_stop, draft));
  assert((draft == std::vector<std::int32_t>{51, 52, 53}));
  std::cout << "[PASS] testQuantizedMatmulAndGqaF16\n";
}

void testN8K8MatmulAndRouter() {
  const std::size_t K = 128;
  const std::size_t N = 19;  // non-multiple of 8 to exercise remainder rows
  const std::size_t nb = K / 64;

  std::vector<std::uint8_t> w_q4(N * (K / 2), 0);
  std::vector<float> w_scales_f32(N * nb, 0.0f);
  std::vector<float> bias(N, 0.0f);
  for (std::size_t n = 0; n < N; ++n) {
    bias[n] = 0.05f * static_cast<float>(static_cast<int>(n) - 7);
    for (std::size_t b = 0; b < nb; ++b) {
      // Exact power-of-2 / small FP16-representable scales for tight parity
      w_scales_f32[n * nb + b] = 0.03125f * static_cast<float>(1 + ((n + b * 3) % 7));
    }
    for (std::size_t i = 0; i < K / 2; ++i) {
      std::uint8_t lo = static_cast<std::uint8_t>((n * 5 + i * 3 + 1) & 15u);
      std::uint8_t hi = static_cast<std::uint8_t>((n * 7 + i * 11 + 4) & 15u);
      w_q4[n * (K / 2) + i] = static_cast<std::uint8_t>(lo | (hi << 4));
    }
  }
  std::vector<std::uint16_t> w_scales_f16(N * nb);
  mtran::hy_mt3::ops::f32ToF16Vec(w_scales_f32.data(), w_scales_f16.data(), N * nb);

  std::vector<std::uint8_t> w_n8k8;
  std::vector<std::uint16_t> w_n8k8_scales;
  mtran::hy_mt3::ops::packQ4Block64ToN8K8Eo(
      w_q4.data(), w_scales_f16.data(), true, N, K, w_n8k8, w_n8k8_scales);

  std::vector<std::uint8_t> w_q2(N * (K / 4), 0);
  for (std::size_t n = 0; n < N; ++n) {
    for (std::size_t i = 0; i < K / 4; ++i) {
      w_q2[n * (K / 4) + i] = static_cast<std::uint8_t>(((n * 13 + i * 7 + 3) & 0xFFu));
    }
  }
  std::vector<std::uint8_t> w_n8k16;
  std::vector<std::uint16_t> w_n8k16_scales;
  mtran::hy_mt3::ops::packQ2Block64ToN8K16(
      w_q2.data(), w_scales_f16.data(), true, N, K, w_n8k16, w_n8k16_scales);

  for (std::size_t M : {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{4},
                       std::size_t{5}, std::size_t{6}, std::size_t{7}, std::size_t{12}, std::size_t{17}}) {
    std::vector<float> x(M * K, 0.0f);
    std::vector<std::int8_t> x_q_eo(M * K, 0);
    std::vector<float> x_scales(M * nb, 0.0f);
    std::vector<std::int32_t> x_sums8(M * (K / 8), 0);
    std::vector<std::int8_t> x_q_m4(M * K, 0);
    std::vector<float> x_scales2(M * nb, 0.0f);
    std::vector<std::int32_t> x_sums2(M * (K / 8), 0);
    for (std::size_t m = 0; m < M; ++m) {
      for (std::size_t k = 0; k < K; ++k) {
        x[m * K + k] = std::sin(0.11f * static_cast<float>(m * 19 + k + 1)) * 1.4f;
      }
      mtran::hy_mt3::ops::quantizeRowBlock64EvenOdd(
          x.data() + m * K, K,
          x_q_eo.data() + m * K,
          x_scales.data() + m * nb,
          x_sums8.data() + m * (K / 8));
      mtran::hy_mt3::ops::quantizeRowBlock64Mod4(
          x.data() + m * K, K,
          x_q_m4.data() + m * K,
          x_scales2.data() + m * nb,
          x_sums2.data() + m * (K / 8));
    }

    // Exact scalar Q4 reference against FP16-representable scales
    std::vector<float> out_exact_q4(M * N, 0.0f);
    for (std::size_t m = 0; m < M; ++m) {
      for (std::size_t n = 0; n < N; ++n) {
        double acc = bias[n];
        for (std::size_t b = 0; b < nb; ++b) {
          std::int32_t dot = 0;
          const std::uint8_t* qp = w_q4.data() + n * (K / 2) + b * 32;
          const std::int8_t* xe = x_q_eo.data() + m * K + b * 64;
          const std::int8_t* xo = xe + 32;
          for (std::size_t j = 0; j < 32; ++j) {
            const std::uint8_t p = qp[j];
            dot += static_cast<std::int32_t>(p & 0x0Fu) * static_cast<std::int32_t>(xe[j]) +
                   static_cast<std::int32_t>(p >> 4) * static_cast<std::int32_t>(xo[j]);
          }
          dot -= x_sums8[m * nb + b];
          acc += static_cast<double>(dot) * static_cast<double>(x_scales[m * nb + b] * w_scales_f32[n * nb + b]);
        }
        out_exact_q4[m * N + n] = static_cast<float>(acc);
      }
    }

    std::vector<float> out_ref(M * N, 0.25f);
    std::vector<float> out_n8k8(M * N, 0.25f);
    mtran::hy_mt3::ops::matmulQ4Block64Range(
        x_q_eo.data(), x_scales.data(), x_sums8.data(),
        M, K, w_q4.data(), w_scales_f16.data(), true,
        bias.data(), 0, N, out_ref.data(), N, 1.0f, false);
    mtran::hy_mt3::ops::matmulQ4N8K8Range(
        x_q_eo.data(), x_scales.data(), x_sums8.data(),
        M, K, w_n8k8.data(), w_n8k8_scales.data(),
        bias.data(), 0, N, out_n8k8.data(), N, 1.0f, false);

    for (std::size_t i = 0; i < M * N; ++i) {
      assert(std::fabs(out_exact_q4[i] - out_ref[i]) < 1e-4f);
      assert(std::fabs(out_ref[i] - out_n8k8[i]) < 1e-4f);
    }

    // Verify accum_weight + accum=true path
    mtran::hy_mt3::ops::matmulQ4Block64Range(
        x_q_eo.data(), x_scales.data(), x_sums8.data(),
        M, K, w_q4.data(), w_scales_f16.data(), true,
        nullptr, 3, N, out_ref.data(), N, 0.5f, true);
    mtran::hy_mt3::ops::matmulQ4N8K8Range(
        x_q_eo.data(), x_scales.data(), x_sums8.data(),
        M, K, w_n8k8.data(), w_n8k8_scales.data(),
        nullptr, 3, N, out_n8k8.data(), N, 0.5f, true);
    for (std::size_t i = 0; i < M * N; ++i) {
      assert(std::fabs(out_ref[i] - out_n8k8[i]) < 1e-4f);
    }

    // Exact scalar Q2 parity check covering 8-row / 4-row / 1-row tiles and M=2/3/4/5/6/12/17
    std::vector<float> out_exact_q2(M * N, 0.0f);
    std::vector<float> out_q2(M * N, 0.0f);
    for (std::size_t m = 0; m < M; ++m) {
      for (std::size_t n = 0; n < N; ++n) {
        double acc = bias[n];
        for (std::size_t b = 0; b < nb; ++b) {
          std::int32_t dot = 0;
          const std::uint8_t* qp = w_q2.data() + n * (K / 4) + b * 16;
          const std::int8_t* xb = x_q_m4.data() + m * K + b * 64;
          for (std::size_t j = 0; j < 16; ++j) {
            const std::uint8_t p = qp[j];
            dot += static_cast<std::int32_t>(p & 0x03u) * static_cast<std::int32_t>(xb[j]) +
                   static_cast<std::int32_t>((p >> 2) & 0x03u) * static_cast<std::int32_t>(xb[16 + j]) +
                   static_cast<std::int32_t>((p >> 4) & 0x03u) * static_cast<std::int32_t>(xb[32 + j]) +
                   static_cast<std::int32_t>((p >> 6) & 0x03u) * static_cast<std::int32_t>(xb[48 + j]);
          }
          dot -= x_sums2[m * nb + b];
          acc += static_cast<double>(dot) * static_cast<double>(x_scales2[m * nb + b] * w_scales_f32[n * nb + b]);
        }
        out_exact_q2[m * N + n] = static_cast<float>(acc);
      }
    }
    std::vector<float> out_q2_n8k16(M * N, 0.0f);
    mtran::hy_mt3::ops::matmulQ2Block64Range(
        x_q_m4.data(), x_scales2.data(), x_sums2.data(),
        M, K, w_q2.data(), w_scales_f16.data(), true,
        bias.data(), 0, N, out_q2.data(), N, 1.0f, false);
    mtran::hy_mt3::ops::matmulQ2N8K16Range(
        x_q_m4.data(), x_scales2.data(), x_sums2.data(),
        M, K, w_n8k16.data(), w_n8k16_scales.data(),
        bias.data(), 0, N, out_q2_n8k16.data(), N, 1.0f, false);
    for (std::size_t i = 0; i < M * N; ++i) {
      assert(std::fabs(out_exact_q2[i] - out_q2[i]) < 1e-4f);
      assert(std::fabs(out_exact_q2[i] - out_q2_n8k16[i]) < 1e-4f);
    }
    mtran::hy_mt3::ops::matmulQ2Block64Range(
        x_q_m4.data(), x_scales2.data(), x_sums2.data(),
        M, K, w_q2.data(), w_scales_f16.data(), true,
        nullptr, 3, N, out_q2.data(), N, 0.5f, true);
    mtran::hy_mt3::ops::matmulQ2N8K16Range(
        x_q_m4.data(), x_scales2.data(), x_sums2.data(),
        M, K, w_n8k16.data(), w_n8k16_scales.data(),
        nullptr, 3, N, out_q2_n8k16.data(), N, 0.5f, true);
    for (std::size_t i = 0; i < M * N; ++i) {
      assert(std::fabs(out_q2[i] - out_q2_n8k16[i]) < 1e-4f);
    }
  }

  // Test Q8 N8K8 router parity vs FP32 dot product
  const std::size_t E = 19;
  std::vector<float> router_w(E * K, 0.0f);
  for (std::size_t e = 0; e < E; ++e) {
    for (std::size_t k = 0; k < K; ++k) {
      router_w[e * K + k] = std::cos(0.07f * static_cast<float>(e * 23 + k + 3)) * 0.6f;
    }
  }
  std::vector<std::int8_t> r_q8;
  std::vector<float> r_scales_t;
  std::vector<std::int32_t> r_sum128_t;
  mtran::hy_mt3::ops::quantizeRouterQ8N8K8(
      router_w.data(), E, K, r_q8, r_scales_t, r_sum128_t);

  const std::size_t M_r = 5;
  std::vector<float> xr(M_r * K, 0.0f);
  std::vector<std::int8_t> xr_q(M_r * K, 0);
  std::vector<float> xr_scales(M_r * nb, 0.0f);
  std::vector<std::int32_t> xr_sums8(M_r * (K / 8), 0);
  for (std::size_t m = 0; m < M_r; ++m) {
    for (std::size_t k = 0; k < K; ++k) {
      xr[m * K + k] = std::sin(0.13f * static_cast<float>(m * 17 + k)) * 1.1f;
    }
    mtran::hy_mt3::ops::quantizeRowBlock64EvenOdd(
        xr.data() + m * K, K,
        xr_q.data() + m * K,
        xr_scales.data() + m * nb,
        xr_sums8.data() + m * (K / 8));
  }
  std::vector<float> router_out(M_r * E, 0.0f);
  mtran::hy_mt3::ops::matmulQ8N8K8RouterRange(
      xr_q.data(), xr_scales.data(), M_r, K,
      r_q8.data(), r_scales_t.data(), r_sum128_t.data(),
      bias.data(), 0, E, router_out.data(), E);
  for (std::size_t m = 0; m < M_r; ++m) {
    for (std::size_t e = 0; e < E; ++e) {
      double ref = bias[e];
      for (std::size_t k = 0; k < K; ++k) {
        ref += static_cast<double>(xr[m * K + k]) * router_w[e * K + k];
      }
      assert(std::fabs(router_out[m * E + e] - static_cast<float>(ref)) < 0.05f);
    }
  }
  std::cout << "[PASS] testN8K8MatmulAndRouter\n";
}

void testN8K8ShortlistLmHead() {
  const std::size_t H = 128;
  const std::size_t V = 64;
  const std::size_t nb = H / 64;

  std::vector<std::uint8_t> lm_q4(V * (H / 2), 0);
  std::vector<float> lm_scales(V * nb, 0.0f);
  for (std::size_t v = 0; v < V; ++v) {
    for (std::size_t b = 0; b < nb; ++b) {
      lm_scales[v * nb + b] = 0.03125f * static_cast<float>(1 + ((v * 3 + b) % 5));
    }
    for (std::size_t i = 0; i < H / 2; ++i) {
      std::uint8_t lo = static_cast<std::uint8_t>((v * 7 + i * 5 + 2) & 15u);
      std::uint8_t hi = static_cast<std::uint8_t>((v * 11 + i * 3 + 9) & 15u);
      lm_q4[v * (H / 2) + i] = static_cast<std::uint8_t>(lo | (hi << 4));
    }
  }

  const std::size_t num_rows = 3;
  std::vector<std::vector<float>> rows_fp32(num_rows, std::vector<float>(H));
  std::vector<std::vector<std::int8_t>> rows_q(num_rows, std::vector<std::int8_t>(H));
  std::vector<std::vector<float>> rows_scales(num_rows, std::vector<float>(nb));
  std::vector<std::vector<std::int32_t>> rows_sums8(num_rows, std::vector<std::int32_t>(H / 8));
  std::vector<std::vector<std::uint64_t>> rows_pen(num_rows, std::vector<std::uint64_t>((V + 63) / 64, 0));

  for (std::size_t r = 0; r < num_rows; ++r) {
    for (std::size_t h = 0; h < H; ++h) {
      rows_fp32[r][h] = std::cos(0.09f * static_cast<float>((r + 1) * 31 + h)) * 1.2f;
    }
    mtran::hy_mt3::ops::quantizeRowBlock64EvenOdd(
        rows_fp32[r].data(), H,
        rows_q[r].data(), rows_scales[r].data(), rows_sums8[r].data());
    // Set repetition penalty bit on a few tokens
    rows_pen[r][0] = (std::uint64_t{1} << (r * 7 + 5)) | (std::uint64_t{1} << 29);
  }

  std::vector<const float*> row_fp32_ptrs(num_rows);
  std::vector<const std::int8_t*> row_q_ptrs(num_rows);
  std::vector<const float*> row_scale_ptrs(num_rows);
  std::vector<const std::int32_t*> row_sum_ptrs(num_rows);
  std::vector<const std::uint64_t*> row_pen_ptrs(num_rows);
  std::vector<const std::int32_t*> row_extra_ptrs(num_rows, nullptr);
  std::vector<std::size_t> row_extra_cnt(num_rows, 0);
  for (std::size_t r = 0; r < num_rows; ++r) {
    row_fp32_ptrs[r] = rows_fp32[r].data();
    row_q_ptrs[r] = rows_q[r].data();
    row_scale_ptrs[r] = rows_scales[r].data();
    row_sum_ptrs[r] = rows_sums8[r].data();
    row_pen_ptrs[r] = rows_pen[r].data();
  }

  std::vector<std::int32_t> shortlist{1, 5, 11, 13, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61};
  std::vector<std::uint8_t> packed_q4;
  std::vector<std::uint16_t> packed_scales;
  mtran::hy_mt3::ops::packQ4ShortlistToN8K8Eo(
      lm_q4.data(), lm_scales.data(), shortlist.data(), shortlist.size(), H,
      packed_q4, packed_scales);

  std::vector<std::int32_t> draft_ids{13, 29, 43};
  std::vector<std::int32_t> tok_ref(num_rows, -1), tok_n8(num_rows, -1);
  std::vector<float> max_ref(num_rows, 0.0f), max_n8(num_rows, 0.0f);
  std::vector<float> tgt_ref(num_rows, 0.0f), tgt_n8(num_rows, 0.0f);
  std::vector<float> prob_ref(num_rows, 0.0f), prob_n8(num_rows, 0.0f);

  mtran::hy_mt3::ops::shortlistLmHeadQ4Quantized(
      row_fp32_ptrs.data(), row_q_ptrs.data(), row_scale_ptrs.data(), row_sum_ptrs.data(),
      row_pen_ptrs.data(), row_extra_ptrs.data(), row_extra_cnt.data(), num_rows,
      lm_q4.data(), lm_scales.data(), H, V,
      shortlist.data(), shortlist.size(), 1.15f, tok_ref.data(), {},
      draft_ids.data(), max_ref.data(), tgt_ref.data(), prob_ref.data());

  mtran::hy_mt3::ops::shortlistLmHeadN8K8Quantized(
      row_fp32_ptrs.data(), row_q_ptrs.data(), row_scale_ptrs.data(), row_sum_ptrs.data(),
      row_pen_ptrs.data(), row_extra_ptrs.data(), row_extra_cnt.data(), num_rows,
      lm_q4.data(), lm_scales.data(), packed_q4.data(), packed_scales.data(), H, V,
      shortlist.data(), shortlist.size(), 1.15f, tok_n8.data(), {},
      draft_ids.data(), max_n8.data(), tgt_n8.data(), prob_n8.data());

  const std::size_t row_qbytes = nb * 32;
  for (std::size_t r = 0; r < num_rows; ++r) {
    assert(tok_ref[r] == tok_n8[r]);
    assert(std::fabs(max_ref[r] - max_n8[r]) < 1e-4f);
    assert(std::fabs(tgt_ref[r] - tgt_n8[r]) < 1e-4f);
    std::vector<double> scores(shortlist.size());
    double mx = -1e30;
    for (std::size_t idx = 0; idx < shortlist.size(); ++idx) {
      const std::size_t v = static_cast<std::size_t>(shortlist[idx]);
      double sc = 0.0;
      for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* qp = lm_q4.data() + v * row_qbytes + b * 32;
        const std::int8_t* xe = rows_q[r].data() + b * 64;
        const std::int8_t* xo = xe + 32;
        std::int32_t dot = 0;
        for (std::size_t j = 0; j < 32; ++j) {
          dot += static_cast<std::int32_t>(qp[j] & 0x0Fu) * static_cast<std::int32_t>(xe[j]) +
                 static_cast<std::int32_t>(qp[j] >> 4) * static_cast<std::int32_t>(xo[j]);
        }
        dot -= rows_sums8[r][b];
        sc += static_cast<double>(dot) * static_cast<double>(rows_scales[r][b] * lm_scales[v * nb + b]);
      }
      if (((rows_pen[r][v >> 6] >> (v & 63)) & 1ULL) != 0) {
        sc = sc > 0.0 ? sc / 1.15 : sc * 1.15;
      }
      scores[idx] = sc;
      if (sc > mx) mx = sc;
    }
    double sum_exp = 0.0;
    for (double sc : scores) sum_exp += std::exp(sc - mx);
    const float expected_prob = static_cast<float>(1.0 / sum_exp);
    assert(prob_ref[r] > 0.0f && prob_ref[r] <= 1.0f);
    assert(std::fabs(prob_ref[r] - expected_prob) < 1e-3f);
    assert(std::fabs(prob_n8[r] - expected_prob) < 1e-3f);
  }
  std::cout << "[PASS] testN8K8ShortlistLmHead\n";
}

void testGqaPrefixAndFusedOps() {
  const std::size_t hd = 128;
  const std::size_t num_q = 4;
  const std::size_t prefix_len = 9;
  const std::size_t suffix_len = 7;
  const std::size_t total_len = prefix_len + suffix_len;
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

  std::vector<float> pk_f32(prefix_len * hd), pv_f32(prefix_len * hd);
  std::vector<float> sk_f32(suffix_len * hd), sv_f32(suffix_len * hd);
  std::vector<float> cat_k_f32(total_len * hd), cat_v_f32(total_len * hd);
  for (std::size_t t = 0; t < prefix_len; ++t) {
    for (std::size_t d = 0; d < hd; ++d) {
      pk_f32[t * hd + d] = std::sin(0.05f * static_cast<float>(t * 17 + d));
      pv_f32[t * hd + d] = std::cos(0.04f * static_cast<float>(t * 13 + d));
      cat_k_f32[t * hd + d] = pk_f32[t * hd + d];
      cat_v_f32[t * hd + d] = pv_f32[t * hd + d];
    }
  }
  for (std::size_t t = 0; t < suffix_len; ++t) {
    for (std::size_t d = 0; d < hd; ++d) {
      sk_f32[t * hd + d] = std::cos(0.06f * static_cast<float>(t * 19 + d));
      sv_f32[t * hd + d] = std::sin(0.03f * static_cast<float>(t * 29 + d));
      cat_k_f32[(prefix_len + t) * hd + d] = sk_f32[t * hd + d];
      cat_v_f32[(prefix_len + t) * hd + d] = sv_f32[t * hd + d];
    }
  }
  std::vector<std::uint16_t> pk(prefix_len * hd), pv(prefix_len * hd);
  std::vector<std::uint16_t> sk(suffix_len * hd), sv(suffix_len * hd);
  std::vector<std::uint16_t> ck(total_len * hd), cv(total_len * hd);
  mtran::hy_mt3::ops::f32ToF16Vec(pk_f32.data(), pk.data(), pk.size());
  mtran::hy_mt3::ops::f32ToF16Vec(pv_f32.data(), pv.data(), pv.size());
  mtran::hy_mt3::ops::f32ToF16Vec(sk_f32.data(), sk.data(), sk.size());
  mtran::hy_mt3::ops::f32ToF16Vec(sv_f32.data(), sv.data(), sv.size());
  mtran::hy_mt3::ops::f32ToF16Vec(cat_k_f32.data(), ck.data(), ck.size());
  mtran::hy_mt3::ops::f32ToF16Vec(cat_v_f32.data(), cv.data(), cv.size());

  const std::size_t M = 3;
  std::vector<std::vector<float>> qs(M, std::vector<float>(num_q * hd));
  std::vector<std::vector<float>> out_ref(M, std::vector<float>(num_q * hd, 0.0f));
  std::vector<std::vector<float>> out_pref(M, std::vector<float>(num_q * hd, 0.0f));
  std::vector<std::vector<float>> out_batch(M, std::vector<float>(num_q * hd, 0.0f));
  std::vector<const float*> q_ptrs(M);
  std::vector<float*> out_ptrs(M);
  std::vector<std::size_t> valid_sl(M, suffix_len);
  for (std::size_t m = 0; m < M; ++m) {
    for (std::size_t i = 0; i < num_q * hd; ++i) {
      qs[m][i] = std::sin(0.08f * static_cast<float>(m * 43 + i));
    }
    q_ptrs[m] = qs[m].data();
    out_ptrs[m] = out_batch[m].data();
    mtran::hy_mt3::ops::gqaAttentionGroupF16(
        qs[m].data(), ck.data(), cv.data(), total_len,
        num_q, 0, hd, scale, out_ref[m].data());
    mtran::hy_mt3::ops::gqaAttentionGroupF16Prefix(
        qs[m].data(), pk.data(), pv.data(), prefix_len,
        sk.data(), sv.data(), suffix_len,
        num_q, 0, hd, scale, out_pref[m].data());
  }
  mtran::hy_mt3::ops::gqaAttentionBatchGroupF16Prefix(
      q_ptrs.data(), valid_sl.data(), M,
      pk.data(), pv.data(), prefix_len,
      sk.data(), sv.data(), suffix_len,
      num_q, 0, hd, scale, out_ptrs.data());

  for (std::size_t m = 0; m < M; ++m) {
    for (std::size_t i = 0; i < num_q * hd; ++i) {
      assert(std::fabs(out_ref[m][i] - out_pref[m][i]) < 1e-4f);
      assert(std::fabs(out_ref[m][i] - out_batch[m][i]) < 1e-4f);
    }
  }

  // Verify split-K + merge equivalence on token 0
  const std::size_t num_splits = 2;
  std::vector<float> partial_o(num_splits * num_q * hd, 0.0f);
  std::vector<float> partial_m(num_splits * num_q, -1e30f);
  std::vector<float> partial_l(num_splits * num_q, 0.0f);
  mtran::hy_mt3::ops::gqaAttentionSplitKF16Prefix(
      qs[0].data(), pk.data(), pv.data(), prefix_len, sk.data(), sv.data(), suffix_len,
      0, 8, num_q, 0, hd, scale,
      partial_o.data(), partial_m.data(), partial_l.data());
  mtran::hy_mt3::ops::gqaAttentionSplitKF16Prefix(
      qs[0].data(), pk.data(), pv.data(), prefix_len, sk.data(), sv.data(), suffix_len,
      8, total_len, num_q, 0, hd, scale,
      partial_o.data() + num_q * hd, partial_m.data() + num_q, partial_l.data() + num_q);
  std::vector<float> out_split(num_q * hd, 0.0f);
  mtran::hy_mt3::ops::gqaAttentionMergeSplitsF16(
      partial_o.data(), partial_m.data(), partial_l.data(),
      num_splits, num_q, 0, hd, out_split.data());
  for (std::size_t i = 0; i < num_q * hd; ++i) {
    assert(std::fabs(out_ref[0][i] - out_split[i]) < 1e-4f);
  }

  // Verify fused SkipRMSNorm+Q8 and SwiGLU+Q8 vs unfused calls
  const std::size_t H = 128;
  std::vector<float> res_ref(H), res_fused(H), branch(H), norm_w(H);
  for (std::size_t i = 0; i < H; ++i) {
    res_ref[i] = res_fused[i] = std::sin(0.1f * static_cast<float>(i));
    branch[i] = std::cos(0.07f * static_cast<float>(i)) * 0.3f;
    norm_w[i] = 0.8f + 0.01f * static_cast<float>(i % 13);
  }
  std::vector<float> norm_ref(H), norm_fused(H);
  std::vector<std::int8_t> q_ref(H), q_fused(H);
  std::vector<float> s_ref(H / 64), s_fused(H / 64);
  std::vector<std::int32_t> sum_ref(H / 8), sum_fused(H / 8);
  mtran::hy_mt3::ops::skipRmsNormRow(res_ref.data(), branch.data(), norm_w.data(), H, 1e-6f, norm_ref.data());
  mtran::hy_mt3::ops::quantizeRowBlock64EvenOdd(norm_ref.data(), H, q_ref.data(), s_ref.data(), sum_ref.data());
  mtran::hy_mt3::ops::skipRmsNormQuantizeBlock64EvenOdd(
      res_fused.data(), branch.data(), norm_w.data(), H, 1e-6f,
      norm_fused.data(), q_fused.data(), s_fused.data(), sum_fused.data());
  for (std::size_t i = 0; i < H; ++i) {
    assert(std::fabs(res_ref[i] - res_fused[i]) < 1e-5f);
    assert(std::fabs(norm_ref[i] - norm_fused[i]) < 1e-5f);
    assert(std::abs(static_cast<int>(q_ref[i]) - static_cast<int>(q_fused[i])) <= 1);
  }
  for (std::size_t b = 0; b < H / 64; ++b) {
    assert(std::fabs(s_ref[b] - s_fused[b]) < 1e-5f);
  }

  // SwiGLU+Q8 parity vs scalar silu(gate)*up + quantizeRowBlock64EvenOdd
  std::vector<float> gate(H), up(H), swiglu_ref(H);
  for (std::size_t i = 0; i < H; ++i) {
    gate[i] = std::sin(0.15f * static_cast<float>(i + 1)) * 2.0f;
    up[i] = std::cos(0.11f * static_cast<float>(i + 2)) * 1.5f;
    float g = gate[i];
    float silu = g / (1.0f + std::exp(-g));
    swiglu_ref[i] = silu * up[i];
  }
  mtran::hy_mt3::ops::quantizeRowBlock64EvenOdd(swiglu_ref.data(), H, q_ref.data(), s_ref.data(), sum_ref.data());
  mtran::hy_mt3::ops::swigluQuantizeBlock64EvenOdd(
      gate.data(), up.data(), H, q_fused.data(), s_fused.data(), sum_fused.data());
  for (std::size_t i = 0; i < H; ++i) {
    assert(std::abs(static_cast<int>(q_ref[i]) - static_cast<int>(q_fused[i])) <= 2);
  }
  for (std::size_t b = 0; b < H / 64; ++b) {
    assert(std::fabs(s_ref[b] - s_fused[b]) < 1e-4f);
  }

  // SwiGLU+Mod4 parity vs scalar silu(gate)*up + quantizeRowBlock64Mod4
  std::vector<std::int8_t> qm4_ref(H), qm4_fused(H);
  std::vector<float> sm4_ref(H / 64), sm4_fused(H / 64);
  std::vector<std::int32_t> summ4_ref(H / 64), summ4_fused(H / 64);
  mtran::hy_mt3::ops::quantizeRowBlock64Mod4(swiglu_ref.data(), H, qm4_ref.data(), sm4_ref.data(), summ4_ref.data());
  mtran::hy_mt3::ops::swigluQuantizeBlock64Mod4(
      gate.data(), up.data(), H, qm4_fused.data(), sm4_fused.data(), summ4_fused.data());
  for (std::size_t i = 0; i < H; ++i) {
    assert(std::abs(static_cast<int>(qm4_ref[i]) - static_cast<int>(qm4_fused[i])) <= 2);
  }
  for (std::size_t b = 0; b < H / 64; ++b) {
    assert(std::fabs(sm4_ref[b] - sm4_fused[b]) < 1e-4f);
  }
  std::cout << "[PASS] testGqaPrefixAndFusedOps\n";
}

void testQ3AndN16Kernels() {
  std::mt19937 rng(20261203);
  std::uniform_real_distribution<float> fdist(-1.2f, 1.2f);
  std::uniform_int_distribution<int> bdist(0, 255);

  auto test_matmul_suite = [&](std::size_t N, std::size_t K, bool fp16_sc) {
    const std::size_t nb = K / 64;
    const std::size_t stride = N + 5;

    std::vector<std::uint8_t> w_q3(N * nb * 24);
    std::vector<std::uint8_t> w_q4(N * nb * 32);
    std::vector<std::uint8_t> w_q2(N * nb * 16);
    std::vector<float> w_sc_f32(N * nb);
    std::vector<std::uint16_t> w_sc_f16(N * nb);
    std::vector<float> bias(N);
    for (auto& b : w_q3) b = static_cast<std::uint8_t>(bdist(rng));
    for (auto& b : w_q4) b = static_cast<std::uint8_t>(bdist(rng));
    for (auto& b : w_q2) b = static_cast<std::uint8_t>(bdist(rng));
    for (std::size_t i = 0; i < N * nb; ++i) {
      const float sc = 0.01f + std::abs(fdist(rng)) * 0.05f;
      w_sc_f16[i] = mtran::hy_mt3::gpu::fp32ToFp16(sc);
      w_sc_f32[i] = fp16_sc ? mtran::hy_mt3::gpu::fp16ToFp32(w_sc_f16[i]) : sc;
    }
    for (std::size_t r = 0; r < N; ++r) bias[r] = fdist(rng) * 0.25f;
    const void* sc_ptr = fp16_sc ? static_cast<const void*>(w_sc_f16.data())
                                 : static_cast<const void*>(w_sc_f32.data());

    std::vector<std::uint8_t> q3_n8, q3_n16, q4_n16, q2_n16;
    std::vector<std::uint16_t> q3_s8, q3_s16, q4_s16, q2_s16;
    packQ3Block64ToN8K16(w_q3.data(), sc_ptr, fp16_sc, N, K, q3_n8, q3_s8);
    packQ3Block64ToN16K16(w_q3.data(), sc_ptr, fp16_sc, N, K, q3_n16, q3_s16);
    packQ4Block64ToN16K8Eo(w_q4.data(), sc_ptr, fp16_sc, N, K, q4_n16, q4_s16);
    packQ2Block64ToN16K16(w_q2.data(), sc_ptr, fp16_sc, N, K, q2_n16, q2_s16);

    const std::size_t M_cases[] = {1, 2, 5, 7, 13, 35, 65};
    for (std::size_t M : M_cases) {
      if (K > 512 && (M == 2 || M == 5 || M == 13)) continue;
      std::vector<float> x(M * K);
      for (float& v : x) v = fdist(rng);

      std::vector<std::int8_t> x_q_eo(M * K), x_q_m4(M * K);
      std::vector<float> x_sc_eo(M * nb), x_sc_m4(M * nb);
      std::vector<std::int32_t> x_sums8(M * (K / 8)), x_sums2(M * nb);
      for (std::size_t m = 0; m < M; ++m) {
        quantizeRowBlock64EvenOdd(x.data() + m * K, K, x_q_eo.data() + m * K, x_sc_eo.data() + m * nb, x_sums8.data() + m * (K / 8));
        quantizeRowBlock64Mod4(x.data() + m * K, K, x_q_m4.data() + m * K, x_sc_m4.data() + m * nb, x_sums2.data() + m * nb);
      }

      // Exact Q3 reference over quantized inputs.
      auto compute_q3_ref = [&](const float* bptr, std::size_t r_beg, std::size_t r_end,
                                float* dst, float accum_w, bool acc) {
        for (std::size_t m = 0; m < M; ++m) {
          for (std::size_t r = r_beg; r < r_end; ++r) {
            float sum = bptr ? bptr[r] : 0.0f;
            for (std::size_t b = 0; b < nb; ++b) {
              const std::uint8_t* qp = w_q3.data() + (r * nb + b) * 24;
              std::uint16_t hi1[4];
              std::memcpy(hi1, qp + 16, sizeof(hi1));
              const std::int8_t* xq = x_q_m4.data() + m * K + b * 64;
              std::int32_t dot = 0;
              for (std::size_t j = 0; j < 16; ++j) {
                const std::uint8_t p = qp[j];
                for (int l = 0; l < 4; ++l) {
                  const int q = static_cast<int>((p >> (2 * l)) & 0x03u) |
                                (static_cast<int>((hi1[l] >> j) & 1u) << 2);
                  dot += q * static_cast<int>(xq[l * 16 + j]);
                }
              }
              dot -= 2 * x_sums2[m * nb + b];
              sum += static_cast<float>(dot) * (x_sc_m4[m * nb + b] * w_sc_f32[r * nb + b]);
            }
            if (acc) dst[m * stride + r] += accum_w * sum;
            else dst[m * stride + r] = sum * accum_w;
          }
        }
      };

      for (bool use_accum : {false, true}) {
        const float acc_w = use_accum ? 0.65f : 1.0f;
        const float* bptr = use_accum ? nullptr : bias.data();
        std::vector<float> init_buf(M * stride, 0.0f);
        for (std::size_t i = 0; i < init_buf.size(); ++i) init_buf[i] = 0.2f * std::sin(0.03f * static_cast<float>(i));

        std::vector<float> out_ref = init_buf;
        std::vector<float> out_q3b = init_buf;
        std::vector<float> out_q3n8 = init_buf;
        std::vector<float> out_q3n16 = init_buf;
        compute_q3_ref(bptr, 0, N, out_ref.data(), acc_w, use_accum);
        matmulQ3Block64Range(
            x_q_m4.data(), x_sc_m4.data(), x_sums2.data(), M, K,
            w_q3.data(), sc_ptr, fp16_sc, bptr, 0, N, out_q3b.data(), stride, acc_w, use_accum);
        matmulQ3N8K16Range(
            x_q_m4.data(), x_sc_m4.data(), x_sums2.data(), M, K,
            q3_n8.data(), q3_s8.data(), bptr, 0, N, out_q3n8.data(), stride, acc_w, use_accum);
        matmulQ3N16K16Range(
            x_q_m4.data(), x_sc_m4.data(), x_sums2.data(), M, K,
            q3_n16.data(), q3_s16.data(), bptr, 0, N, out_q3n16.data(), stride, acc_w, use_accum);

        const float tol = fp16_sc ? 5e-2f : 5e-3f;
        for (std::size_t m = 0; m < M; ++m) {
          for (std::size_t r = 0; r < N; ++r) {
            assert(std::fabs(out_q3b[m * stride + r] - out_ref[m * stride + r]) < 5e-3f);
            assert(std::fabs(out_q3n8[m * stride + r] - out_ref[m * stride + r]) < tol);
            assert(std::fabs(out_q3n16[m * stride + r] - out_ref[m * stride + r]) < tol);
          }
        }
      }

      // Partial row_begin = 16 .. N (aligned to N16 & N8) for N16 kernels.
      std::vector<float> out_q3_part_ref(M * stride, 0.0f), out_q3_part_n16(M * stride, 0.0f);
      compute_q3_ref(bias.data(), 16, N, out_q3_part_ref.data(), 1.0f, false);
      matmulQ3N16K16Range(
          x_q_m4.data(), x_sc_m4.data(), x_sums2.data(), M, K,
          q3_n16.data(), q3_s16.data(), bias.data(), 16, N, out_q3_part_n16.data(), stride, 1.0f, false);
      for (std::size_t m = 0; m < M; ++m) {
        for (std::size_t r = 16; r < N; ++r) {
          assert(std::fabs(out_q3_part_n16[m * stride + r] - out_q3_part_ref[m * stride + r]) < (fp16_sc ? 5e-2f : 5e-3f));
        }
      }

      // Q4 N16K8 vs Q4 Block64 and Q2 N16K16 vs Q2 Block64.
      if (M == 1 || M == 7 || M == 35 || M == 65) {
        std::vector<float> out_q4b(M * stride, 0.0f), out_q4n16(M * stride, 0.0f);
        std::vector<float> out_q2b(M * stride, 0.0f), out_q2n16(M * stride, 0.0f);
        matmulQ4Block64Range(
            x_q_eo.data(), x_sc_eo.data(), x_sums8.data(), M, K,
            w_q4.data(), sc_ptr, fp16_sc, bias.data(), 0, N, out_q4b.data(), stride, 1.0f, false);
        matmulQ4N16K8Range(
            x_q_eo.data(), x_sc_eo.data(), x_sums8.data(), M, K,
            q4_n16.data(), q4_s16.data(), bias.data(), 0, N, out_q4n16.data(), stride, 1.0f, false);
        matmulQ2Block64Range(
            x_q_m4.data(), x_sc_m4.data(), x_sums2.data(), M, K,
            w_q2.data(), sc_ptr, fp16_sc, bias.data(), 0, N, out_q2b.data(), stride, 1.0f, false);
        matmulQ2N16K16Range(
            x_q_m4.data(), x_sc_m4.data(), x_sums2.data(), M, K,
            q2_n16.data(), q2_s16.data(), bias.data(), 0, N, out_q2n16.data(), stride, 1.0f, false);
        const float tol42 = fp16_sc ? 8e-2f : 5e-2f;
        for (std::size_t m = 0; m < M; ++m) {
          for (std::size_t r = 0; r < N; ++r) {
            assert(std::fabs(out_q4n16[m * stride + r] - out_q4b[m * stride + r]) < tol42);
            assert(std::fabs(out_q2n16[m * stride + r] - out_q2b[m * stride + r]) < tol42);
          }
        }
      }
    }
  };

  test_matmul_suite(37, 256, false);
  test_matmul_suite(37, 256, true);
  test_matmul_suite(37, 1536, true);  // Hits nb=24 > 16 K-blocking + N16/N8 tails.

  // Shortlist N16K8 LM head vs N8K8 LM head.
  {
    const std::size_t H = 256;
    const std::size_t V = 640;
    const std::size_t nb = H / 64;
    std::vector<std::uint8_t> lm_q4(V * (H / 2));
    std::vector<float> lm_scales(V * nb);
    for (auto& b : lm_q4) b = static_cast<std::uint8_t>(bdist(rng));
    for (float& s : lm_scales) {
      s = mtran::hy_mt3::gpu::fp16ToFp32(mtran::hy_mt3::gpu::fp32ToFp16(0.02f + std::abs(fdist(rng)) * 0.03f));
    }

    const std::size_t num_rows = 18;  // > 16 -> exercises flattened (rt, c) multi-row tile dispatch.
    std::vector<std::vector<float>> rows_fp32(num_rows, std::vector<float>(H));
    std::vector<std::vector<std::int8_t>> rows_q(num_rows, std::vector<std::int8_t>(H));
    std::vector<std::vector<float>> rows_sc(num_rows, std::vector<float>(nb));
    std::vector<std::vector<std::int32_t>> rows_s8(num_rows, std::vector<std::int32_t>(H / 8));
    std::vector<std::vector<std::uint64_t>> rows_pen(num_rows, std::vector<std::uint64_t>((V + 63) / 64, 0));
    std::vector<const float*> rp32(num_rows);
    std::vector<const std::int8_t*> rpq(num_rows);
    std::vector<const float*> rps(num_rows);
    std::vector<const std::int32_t*> rpsum(num_rows);
    std::vector<const std::uint64_t*> rppen(num_rows);
    std::vector<const std::int32_t*> rpex(num_rows, nullptr);
    std::vector<std::size_t> rexcnt(num_rows, 0);
    for (std::size_t r = 0; r < num_rows; ++r) {
      for (std::size_t h = 0; h < H; ++h) rows_fp32[r][h] = fdist(rng);
      quantizeRowBlock64EvenOdd(rows_fp32[r].data(), H, rows_q[r].data(), rows_sc[r].data(), rows_s8[r].data());
      rows_pen[r][0] = (std::uint64_t{1} << ((r * 9 + 3) & 63u));
      rp32[r] = rows_fp32[r].data();
      rpq[r] = rows_q[r].data();
      rps[r] = rows_sc[r].data();
      rpsum[r] = rows_s8[r].data();
      rppen[r] = rows_pen[r].data();
    }

    std::vector<std::int32_t> shortlist;
    for (std::int32_t id = 1; id < 600; id += 2) shortlist.push_back(id);  // 300 entries -> > 256 adaptive chunk + N16 tail
    std::vector<std::uint8_t> pq8, pq16;
    std::vector<std::uint16_t> ps8, ps16;
    packQ4ShortlistToN8K8Eo(lm_q4.data(), lm_scales.data(), shortlist.data(), shortlist.size(), H, pq8, ps8);
    packQ4ShortlistToN16K8Eo(lm_q4.data(), lm_scales.data(), shortlist.data(), shortlist.size(), H, pq16, ps16);

    std::vector<std::int32_t> draft_ids(num_rows);
    for (std::size_t r = 0; r < num_rows; ++r) draft_ids[r] = shortlist[(r * 3) % shortlist.size()];
    std::vector<std::int32_t> tok8(num_rows), tok16(num_rows);
    std::vector<float> max8(num_rows), max16(num_rows), tgt8(num_rows), tgt16(num_rows), p8(num_rows), p16(num_rows);
    ParallelInvoker par{nullptr, threadPoolRun};
    shortlistLmHeadN8K8Quantized(
        rp32.data(), rpq.data(), rps.data(), rpsum.data(), rppen.data(), rpex.data(), rexcnt.data(), num_rows,
        lm_q4.data(), lm_scales.data(), pq8.data(), ps8.data(), H, V, shortlist.data(), shortlist.size(),
        1.12f, tok8.data(), par, draft_ids.data(), max8.data(), tgt8.data(), p8.data());
    shortlistLmHeadN16K8Quantized(
        rp32.data(), rpq.data(), rps.data(), rpsum.data(), rppen.data(), rpex.data(), rexcnt.data(), num_rows,
        lm_q4.data(), lm_scales.data(), pq16.data(), ps16.data(), H, V, shortlist.data(), shortlist.size(),
        1.12f, tok16.data(), par, draft_ids.data(), max16.data(), tgt16.data(), p16.data());
    for (std::size_t r = 0; r < num_rows; ++r) {
      assert(tok8[r] == tok16[r]);
      assert(std::fabs(max8[r] - max16[r]) < 1e-4f);
      assert(std::fabs(tgt8[r] - tgt16[r]) < 1e-4f);
      assert(std::fabs(p8[r] - p16[r]) < 1e-4f);
    }
  }
  std::cout << "[PASS] testQ3AndN16Kernels\n";
}

void testSkipRmsMod4AndInt8Kv() {
  // 1. skipRmsNormQuantizeBlock64Mod4 vs skipRmsNormRow + quantizeRowBlock64Mod4
  for (std::size_t H : {std::size_t{256}, std::size_t{1536}}) {
    std::vector<float> res_ref(H), res_fused(H), branch(H), w(H);
    for (std::size_t i = 0; i < H; ++i) {
      res_ref[i] = res_fused[i] = std::sin(0.13f * static_cast<float>(i));
      branch[i] = std::cos(0.09f * static_cast<float>(i)) * 0.4f;
      w[i] = 0.7f + 0.02f * static_cast<float>(i % 17);
    }
    std::vector<float> norm_ref(H), norm_fused(H);
    std::vector<std::int8_t> q_ref(H), q_fused(H);
    std::vector<float> sc_ref(H / 64), sc_fused(H / 64);
    std::vector<std::int32_t> sum_ref(H / 64), sum_fused(H / 64);
    skipRmsNormRow(res_ref.data(), branch.data(), w.data(), H, 1e-6f, norm_ref.data());
    quantizeRowBlock64Mod4(norm_ref.data(), H, q_ref.data(), sc_ref.data(), sum_ref.data());
    skipRmsNormQuantizeBlock64Mod4(
        res_fused.data(), branch.data(), w.data(), H, 1e-6f,
        norm_fused.data(), q_fused.data(), sc_fused.data(), sum_fused.data());
    for (std::size_t i = 0; i < H; ++i) {
      assert(std::fabs(res_ref[i] - res_fused[i]) < 1e-5f);
      assert(std::fabs(norm_ref[i] - norm_fused[i]) < 1e-5f);
      assert(std::abs(static_cast<int>(q_ref[i]) - static_cast<int>(q_fused[i])) <= 1);
    }
    for (std::size_t b = 0; b < H / 64; ++b) {
      assert(std::fabs(sc_ref[b] - sc_fused[b]) < 1e-5f);
      assert(std::abs(sum_ref[b] - sum_fused[b]) <= 64);
    }
  }

  // 2. ropeQkNormWriteKvI8 vs ropeQkNormWriteKvF16
  {
    constexpr std::size_t M = 3;
    constexpr std::size_t nqh = 8;
    constexpr std::size_t nkvh = 2;
    constexpr std::size_t hd = 128;
    constexpr std::size_t max_pos = 16;
    constexpr std::size_t kv_stride = 12;
    const std::size_t qkv_dim = (nqh + 2 * nkvh) * hd;

    std::vector<float> qkv(M * qkv_dim), cos_c(max_pos * (hd / 2)), sin_c(max_pos * (hd / 2));
    std::vector<float> qw(hd), kw(hd);
    for (std::size_t i = 0; i < qkv.size(); ++i) qkv[i] = std::sin(0.07f * static_cast<float>(i)) * 1.5f;
    for (std::size_t p = 0; p < max_pos; ++p) {
      for (std::size_t d = 0; d < hd / 2; ++d) {
        const float th = static_cast<float>(p + 1) * 0.03f * static_cast<float>(d);
        cos_c[p * (hd / 2) + d] = std::cos(th);
        sin_c[p * (hd / 2) + d] = std::sin(th);
      }
    }
    for (std::size_t d = 0; d < hd; ++d) {
      qw[d] = 0.9f + 0.01f * static_cast<float>(d % 9);
      kw[d] = 1.1f - 0.01f * static_cast<float>(d % 11);
    }
    std::vector<std::int64_t> pos_ids{2, 5, 9};
    std::vector<std::size_t> write_pos{2, 5, 9};

    std::vector<float> q_f16(M * nqh * hd), q_i8(M * nqh * hd);
    std::vector<std::uint16_t> kf16(nkvh * kv_stride * hd, 0), vf16(nkvh * kv_stride * hd, 0);
    std::vector<std::int8_t> ki8(nkvh * kv_stride * hd, 0), vi8(nkvh * kv_stride * hd, 0);
    std::vector<std::uint16_t> ksc(nkvh * kv_stride, 0), vsc(nkvh * kv_stride, 0);
    std::vector<std::uint16_t*> kf16_p(M, kf16.data()), vf16_p(M, vf16.data());
    std::vector<std::uint16_t*> ksc_p(M, ksc.data()), vsc_p(M, vsc.data());
    std::vector<std::int8_t*> ki8_p(M, ki8.data()), vi8_p(M, vi8.data());

    ropeQkNormWriteKvF16(
        qkv.data(), pos_ids.data(), cos_c.data(), sin_c.data(), max_pos,
        qw.data(), kw.data(), M, nqh, nkvh, hd, 1e-6f,
        q_f16.data(), kf16_p.data(), vf16_p.data(), kv_stride, write_pos.data());
    ropeQkNormWriteKvI8(
        qkv.data(), pos_ids.data(), cos_c.data(), sin_c.data(), max_pos,
        qw.data(), kw.data(), M, nqh, nkvh, hd, 1e-6f,
        q_i8.data(), ki8_p.data(), ksc_p.data(), vi8_p.data(), vsc_p.data(), kv_stride, write_pos.data());
    for (std::size_t i = 0; i < q_f16.size(); ++i) {
      assert(std::fabs(q_f16[i] - q_i8[i]) < 1e-4f);
    }
    for (std::size_t h = 0; h < nkvh; ++h) {
      for (std::size_t wp : write_pos) {
        const float ks = mtran::hy_mt3::gpu::fp16ToFp32(ksc[h * kv_stride + wp]);
        const float vs = mtran::hy_mt3::gpu::fp16ToFp32(vsc[h * kv_stride + wp]);
        for (std::size_t d = 0; d < hd; ++d) {
          const std::size_t off = (h * kv_stride + wp) * hd + d;
          const float kd = static_cast<float>(ki8[off]) * ks;
          const float vd = static_cast<float>(vi8[off]) * vs;
          assert(std::fabs(kd - mtran::hy_mt3::gpu::fp16ToFp32(kf16[off])) < 0.04f);
          assert(std::fabs(vd - mtran::hy_mt3::gpu::fp16ToFp32(vf16[off])) < 0.04f);
        }
      }
    }
  }

  // 3. INT8 GQA single / batch / splitK vs exact reference
  {
    const std::size_t hd = 128;
    const std::size_t num_q = 4;
    const std::size_t prefix_len = 11;
    const std::size_t max_suf = 7;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    std::vector<std::int8_t> pk(prefix_len * hd), pv(prefix_len * hd), sk(max_suf * hd), sv(max_suf * hd);
    std::vector<std::uint16_t> pks(prefix_len), pvs(prefix_len), sks(max_suf), svs(max_suf);
    for (std::size_t t = 0; t < prefix_len; ++t) {
      pks[t] = mtran::hy_mt3::gpu::fp32ToFp16(0.02f + 0.005f * static_cast<float>(t % 5));
      pvs[t] = mtran::hy_mt3::gpu::fp32ToFp16(0.015f + 0.004f * static_cast<float>(t % 7));
      for (std::size_t d = 0; d < hd; ++d) {
        pk[t * hd + d] = static_cast<std::int8_t>(static_cast<int>((t * 17 + d * 13) % 201) - 100);
        pv[t * hd + d] = static_cast<std::int8_t>(static_cast<int>((t * 23 + d * 7) % 201) - 100);
      }
    }
    for (std::size_t t = 0; t < max_suf; ++t) {
      sks[t] = mtran::hy_mt3::gpu::fp32ToFp16(0.025f + 0.003f * static_cast<float>(t % 4));
      svs[t] = mtran::hy_mt3::gpu::fp32ToFp16(0.018f + 0.005f * static_cast<float>(t % 6));
      for (std::size_t d = 0; d < hd; ++d) {
        sk[t * hd + d] = static_cast<std::int8_t>(static_cast<int>((t * 31 + d * 11) % 201) - 100);
        sv[t * hd + d] = static_cast<std::int8_t>(static_cast<int>((t * 19 + d * 29) % 201) - 100);
      }
    }

    auto ref_gqa_i8 = [&](const float* q_tok, std::size_t suf_len, std::vector<float>& out) {
      out.assign(num_q * hd, 0.0f);
      const std::size_t tot = prefix_len + suf_len;
      for (std::size_t g = 0; g < num_q; ++g) {
        std::vector<double> scores(tot, 0.0);
        double mx = -1e30;
        for (std::size_t pos = 0; pos < tot; ++pos) {
          const bool pre = pos < prefix_len;
          const std::size_t t = pre ? pos : (pos - prefix_len);
          const std::int8_t* kt = (pre ? pk.data() : sk.data()) + t * hd;
          const float ks = mtran::hy_mt3::gpu::fp16ToFp32((pre ? pks.data() : sks.data())[t]);
          double dot = 0.0;
          for (std::size_t d = 0; d < hd; ++d) dot += static_cast<double>(q_tok[g * hd + d]) * static_cast<double>(kt[d]) * ks;
          scores[pos] = dot * scale;
          mx = std::max(mx, scores[pos]);
        }
        double denom = 0.0;
        std::vector<double> acc(hd, 0.0);
        for (std::size_t pos = 0; pos < tot; ++pos) {
          const bool pre = pos < prefix_len;
          const std::size_t t = pre ? pos : (pos - prefix_len);
          const std::int8_t* vt = (pre ? pv.data() : sv.data()) + t * hd;
          const float vs = mtran::hy_mt3::gpu::fp16ToFp32((pre ? pvs.data() : svs.data())[t]);
          const double w = std::exp(scores[pos] - mx);
          denom += w;
          for (std::size_t d = 0; d < hd; ++d) acc[d] += w * static_cast<double>(vt[d]) * vs;
        }
        for (std::size_t d = 0; d < hd; ++d) out[g * hd + d] = static_cast<float>(acc[d] / denom);
      }
    };

    const std::size_t M = 5;
    std::vector<std::vector<float>> qs(M, std::vector<float>(num_q * hd));
    std::vector<std::vector<float>> out_single(M, std::vector<float>(num_q * hd, 0.0f));
    std::vector<std::vector<float>> out_batch(M, std::vector<float>(num_q * hd, 0.0f));
    std::vector<const float*> q_ptrs(M);
    std::vector<float*> ob_ptrs(M);
    std::vector<std::size_t> valid_sl{2, 4, 5, 6, 7};
    for (std::size_t m = 0; m < M; ++m) {
      for (std::size_t i = 0; i < num_q * hd; ++i) qs[m][i] = std::sin(0.06f * static_cast<float>(m * 53 + i));
      q_ptrs[m] = qs[m].data();
      ob_ptrs[m] = out_batch[m].data();
      gqaAttentionGroupI8Prefix(
          qs[m].data(), pk.data(), pks.data(), pv.data(), pvs.data(), prefix_len,
          sk.data(), sks.data(), sv.data(), svs.data(), valid_sl[m],
          num_q, 0, hd, scale, out_single[m].data());
    }
    gqaAttentionBatchGroupI8Prefix(
        q_ptrs.data(), valid_sl.data(), M,
        pk.data(), pks.data(), pv.data(), pvs.data(), prefix_len,
        sk.data(), sks.data(), sv.data(), svs.data(), max_suf,
        num_q, 0, hd, scale, ob_ptrs.data());

    for (std::size_t m = 0; m < M; ++m) {
      std::vector<float> ref;
      ref_gqa_i8(qs[m].data(), valid_sl[m], ref);
      for (std::size_t i = 0; i < num_q * hd; ++i) {
        assert(std::fabs(out_single[m][i] - ref[i]) < 5e-4f);
        assert(std::fabs(out_batch[m][i] - ref[i]) < 5e-4f);
      }
    }

    // SplitK + merge on token 4
    const std::size_t tot4 = prefix_len + valid_sl[4];
    std::vector<float> po(2 * num_q * hd, 0.0f), pm(2 * num_q, -1e30f), pl(2 * num_q, 0.0f);
    gqaAttentionSplitKI8Prefix(
        qs[4].data(), pk.data(), pks.data(), pv.data(), pvs.data(), prefix_len,
        sk.data(), sks.data(), sv.data(), svs.data(), valid_sl[4],
        0, 9, num_q, 0, hd, scale, po.data(), pm.data(), pl.data());
    gqaAttentionSplitKI8Prefix(
        qs[4].data(), pk.data(), pks.data(), pv.data(), pvs.data(), prefix_len,
        sk.data(), sks.data(), sv.data(), svs.data(), valid_sl[4],
        9, tot4, num_q, 0, hd, scale, po.data() + num_q * hd, pm.data() + num_q, pl.data() + num_q);
    std::vector<float> out_split(num_q * hd, 0.0f);
    gqaAttentionMergeSplitsF16(po.data(), pm.data(), pl.data(), 2, num_q, 0, hd, out_split.data());
    for (std::size_t i = 0; i < num_q * hd; ++i) {
      assert(std::fabs(out_split[i] - out_single[4][i]) < 1e-4f);
    }
  }
  std::cout << "[PASS] testSkipRmsMod4AndInt8Kv\n";
}

void maybeRunMicrobench() {
  const char* env_bench = std::getenv("MTRAN_BENCH");
  if (!env_bench || std::strcmp(env_bench, "1") != 0) return;

  auto time_us = [](int iters, auto&& fn) -> double {
    fn();  // warmup
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(iters);
  };

  constexpr std::size_t K = 2560;
  constexpr std::size_t N = 2560;
  constexpr std::size_t nb = K / 64;
  constexpr std::size_t maxM = 64;
  std::vector<float> x(maxM * K, 0.1f), x_sc(maxM * nb, 0.01f), out(maxM * N, 0.0f), bias(N, 0.0f);
  std::vector<std::int8_t> x_q_eo(maxM * K, 3), x_q_m4(maxM * K, 3);
  std::vector<std::int32_t> x_s8(maxM * (K / 8), 24), x_s2(maxM * nb, 192);
  std::vector<std::uint8_t> w_q4(N * nb * 32, 0x5Au), w_q3(N * nb * 24, 0x33u), w_q2(N * nb * 16, 0x55u);
  std::vector<std::uint16_t> w_sc16(N * nb, mtran::hy_mt3::gpu::fp32ToFp16(0.02f));
  std::vector<std::uint8_t> q4_n8, q4_n16, q3_n8, q3_n16, q2_n8, q2_n16;
  std::vector<std::uint16_t> s4_n8, s4_n16, s3_n8, s3_n16, s2_n8, s2_n16;
  packQ4Block64ToN8K8Eo(w_q4.data(), w_sc16.data(), true, N, K, q4_n8, s4_n8);
  packQ4Block64ToN16K8Eo(w_q4.data(), w_sc16.data(), true, N, K, q4_n16, s4_n16);
  packQ3Block64ToN8K16(w_q3.data(), w_sc16.data(), true, N, K, q3_n8, s3_n8);
  packQ3Block64ToN16K16(w_q3.data(), w_sc16.data(), true, N, K, q3_n16, s3_n16);
  packQ2Block64ToN8K16(w_q2.data(), w_sc16.data(), true, N, K, q2_n8, s2_n8);
  packQ2Block64ToN16K16(w_q2.data(), w_sc16.data(), true, N, K, q2_n16, s2_n16);

  std::cout << "\n[BENCH] backend=" << llmBackend() << " N=" << N << " K=" << K << "\n";
  for (std::size_t M : {std::size_t{1}, std::size_t{4}, std::size_t{16}, std::size_t{64}}) {
    const int iters = M == 1 ? 80 : (M == 4 ? 40 : (M == 16 ? 25 : 10));
    const double us_q4_n8 = time_us(iters, [&] {
      matmulQ4N8K8Range(x_q_eo.data(), x_sc.data(), x_s8.data(), M, K, q4_n8.data(), s4_n8.data(), bias.data(), 0, N, out.data(), N);
    });
    const double us_q4_n16 = time_us(iters, [&] {
      matmulQ4N16K8Range(x_q_eo.data(), x_sc.data(), x_s8.data(), M, K, q4_n16.data(), s4_n16.data(), bias.data(), 0, N, out.data(), N);
    });
    const double us_q3_n8 = time_us(iters, [&] {
      matmulQ3N8K16Range(x_q_m4.data(), x_sc.data(), x_s2.data(), M, K, q3_n8.data(), s3_n8.data(), bias.data(), 0, N, out.data(), N);
    });
    const double us_q3_n16 = time_us(iters, [&] {
      matmulQ3N16K16Range(x_q_m4.data(), x_sc.data(), x_s2.data(), M, K, q3_n16.data(), s3_n16.data(), bias.data(), 0, N, out.data(), N);
    });
    const double us_q2_n8 = time_us(iters, [&] {
      matmulQ2N8K16Range(x_q_m4.data(), x_sc.data(), x_s2.data(), M, K, q2_n8.data(), s2_n8.data(), bias.data(), 0, N, out.data(), N);
    });
    const double us_q2_n16 = time_us(iters, [&] {
      matmulQ2N16K16Range(x_q_m4.data(), x_sc.data(), x_s2.data(), M, K, q2_n16.data(), s2_n16.data(), bias.data(), 0, N, out.data(), N);
    });
    std::cout << "  M=" << M
              << " Q4_N8K8=" << us_q4_n8 << "us Q4_N16K8=" << us_q4_n16 << "us"
              << " Q3_N8K16=" << us_q3_n8 << "us Q3_N16K16=" << us_q3_n16 << "us"
              << " Q2_N8K16=" << us_q2_n8 << "us Q2_N16K16=" << us_q2_n16 << "us\n";
  }

  // GQA F16 vs I8 bench (ctx=512, hd=128, nq=4)
  constexpr std::size_t ctx = 512, hd = 128, nq = 4;
  std::vector<float> q(maxM * nq * hd, 0.2f), att(maxM * nq * hd, 0.0f);
  std::vector<std::uint16_t> kf16(ctx * hd, 0x3800u), vf16(ctx * hd, 0x3800u);
  std::vector<std::int8_t> ki8(ctx * hd, 42), vi8(ctx * hd, 42);
  std::vector<std::uint16_t> ksc(ctx, 0x3000u), vsc(ctx, 0x3000u);
  const double us_gqa_f16 = time_us(200, [&] {
    gqaAttentionGroupF16Prefix(q.data(), kf16.data(), vf16.data(), ctx, nullptr, nullptr, 0, nq, 0, hd, 0.088f, att.data());
  });
  const double us_gqa_i8 = time_us(200, [&] {
    gqaAttentionGroupI8Prefix(q.data(), ki8.data(), ksc.data(), vi8.data(), vsc.data(), ctx, nullptr, nullptr, nullptr, nullptr, 0, nq, 0, hd, 0.088f, att.data());
  });
  std::vector<const float*> qps(16);
  std::vector<float*> aps(16);
  std::vector<std::size_t> sls(16, 16);
  for (std::size_t i = 0; i < 16; ++i) {
    qps[i] = q.data() + i * nq * hd;
    aps[i] = att.data() + i * nq * hd;
  }
  const double us_bgqa_f16 = time_us(50, [&] {
    gqaAttentionBatchGroupF16Prefix(qps.data(), sls.data(), 16, kf16.data(), vf16.data(), ctx - 16, kf16.data(), vf16.data(), 16, nq, 0, hd, 0.088f, aps.data());
  });
  const double us_bgqa_i8 = time_us(50, [&] {
    gqaAttentionBatchGroupI8Prefix(qps.data(), sls.data(), 16, ki8.data(), ksc.data(), vi8.data(), vsc.data(), ctx - 16, ki8.data(), ksc.data(), vi8.data(), vsc.data(), 16, nq, 0, hd, 0.088f, aps.data());
  });
  std::cout << "  GQA(ctx=512,nq=4): M1_F16=" << us_gqa_f16 << "us M1_I8=" << us_gqa_i8
            << "us M16_F16=" << us_bgqa_f16 << "us M16_I8=" << us_bgqa_i8 << "us\n";

  // Fused norm/swiglu bench (H=2560, inter=6912)
  std::vector<float> res(6912, 0.5f), br(6912, 0.2f), nw(6912, 1.0f), nout(6912);
  const double us_srms = time_us(500, [&] {
    skipRmsNormQuantizeBlock64Mod4(res.data(), br.data(), nw.data(), K, 1e-6f, nout.data(), x_q_m4.data(), x_sc.data(), x_s2.data());
  });
  const double us_swig = time_us(200, [&] {
    swigluQuantizeBlock64Mod4(res.data(), br.data(), 6912, x_q_m4.data(), x_sc.data(), x_s2.data());
  });
  std::cout << "  Fused: SkipRmsMod4(2560)=" << us_srms << "us SwiGLUMod4(6912)=" << us_swig << "us\n";

  // Multi-row LM head shortlist bench (M=16, V_short=4096, K=2560)
  {
    constexpr std::size_t Vlm = 4096;
    constexpr std::size_t Mlm = 16;
    std::vector<std::uint8_t> lm_q4(Vlm * (K / 2), 0x5Au);
    std::vector<float> lm_sc(Vlm * nb, 0.02f);
    std::vector<std::int32_t> sl(Vlm);
    for (std::size_t i = 0; i < Vlm; ++i) sl[i] = static_cast<std::int32_t>(i);
    std::vector<std::uint8_t> lm_n8, lm_n16;
    std::vector<std::uint16_t> lms_n8, lms_n16;
    packQ4ShortlistToN8K8Eo(lm_q4.data(), lm_sc.data(), sl.data(), Vlm, K, lm_n8, lms_n8);
    packQ4ShortlistToN16K8Eo(lm_q4.data(), lm_sc.data(), sl.data(), Vlm, K, lm_n16, lms_n16);
    std::vector<const float*> rp32(Mlm), rps(Mlm);
    std::vector<const std::int8_t*> rpq(Mlm);
    std::vector<const std::int32_t*> rpsum(Mlm), rpex(Mlm, nullptr);
    std::vector<const std::uint64_t*> rppen(Mlm, nullptr);
    std::vector<std::size_t> rexcnt(Mlm, 0);
    std::vector<std::int32_t> toks(Mlm);
    for (std::size_t i = 0; i < Mlm; ++i) {
      rp32[i] = x.data() + i * K;
      rpq[i] = x_q_eo.data() + i * K;
      rps[i] = x_sc.data() + i * nb;
      rpsum[i] = x_s8.data() + i * nb;
    }
    const double us_lm_n8 = time_us(10, [&] {
      shortlistLmHeadN8K8Quantized(
          rp32.data(), rpq.data(), rps.data(), rpsum.data(), rppen.data(), rpex.data(), rexcnt.data(), Mlm,
          lm_q4.data(), lm_sc.data(), lm_n8.data(), lms_n8.data(), K, Vlm, sl.data(), Vlm, 1.0f, toks.data());
    });
    const double us_lm_n16 = time_us(10, [&] {
      shortlistLmHeadN16K8Quantized(
          rp32.data(), rpq.data(), rps.data(), rpsum.data(), rppen.data(), rpex.data(), rexcnt.data(), Mlm,
          lm_q4.data(), lm_sc.data(), lm_n16.data(), lms_n16.data(), K, Vlm, sl.data(), Vlm, 1.0f, toks.data());
    });
    ParallelInvoker par{nullptr, threadPoolRun};
    const double us_lm_n8_mt = time_us(10, [&] {
      shortlistLmHeadN8K8Quantized(
          rp32.data(), rpq.data(), rps.data(), rpsum.data(), rppen.data(), rpex.data(), rexcnt.data(), Mlm,
          lm_q4.data(), lm_sc.data(), lm_n8.data(), lms_n8.data(), K, Vlm, sl.data(), Vlm, 1.0f, toks.data(), par);
    });
    const double us_lm_n16_mt = time_us(10, [&] {
      shortlistLmHeadN16K8Quantized(
          rp32.data(), rpq.data(), rps.data(), rpsum.data(), rppen.data(), rpex.data(), rexcnt.data(), Mlm,
          lm_q4.data(), lm_sc.data(), lm_n16.data(), lms_n16.data(), K, Vlm, sl.data(), Vlm, 1.0f, toks.data(), par);
    });
    std::vector<std::uint8_t> q4_n8_m4, q4_n16_m4;
    std::vector<std::uint16_t> s4_n8_m4, s4_n16_m4;
    packQ4Block64ToN8K8Eo(w_q4.data(), w_sc16.data(), true, 768, 2048, q4_n8_m4, s4_n8_m4);
    packQ4Block64ToN16K8Eo(w_q4.data(), w_sc16.data(), true, 768, 2048, q4_n16_m4, s4_n16_m4);
    const double us_q4_b64_m4 = time_us(40, [&] {
      matmulQ4Block64Range(x_q_eo.data(), x_sc.data(), x_s8.data(), 4, 2048, w_q4.data(), w_sc16.data(), true, bias.data(), 0, 768, out.data(), 768);
    });
    const double us_q4_n8_m4 = time_us(40, [&] {
      matmulQ4N8K8Range(x_q_eo.data(), x_sc.data(), x_s8.data(), 4, 2048, q4_n8_m4.data(), s4_n8_m4.data(), bias.data(), 0, 768, out.data(), 768);
    });
    const double us_q4_n16_m4 = time_us(40, [&] {
      matmulQ4N16K8Range(x_q_eo.data(), x_sc.data(), x_s8.data(), 4, 2048, q4_n16_m4.data(), s4_n16_m4.data(), bias.data(), 0, 768, out.data(), 768);
    });
    std::cout << "  M4_768x2048: Q4_Block64=" << us_q4_b64_m4 << "us Q4_N8K8=" << us_q4_n8_m4
              << "us Q4_N16K8=" << us_q4_n16_m4 << "us\n";
    std::cout << "  LMHead(M=16,N=4096,K=2560): 1T N8K8=" << us_lm_n8 << "us N16K8=" << us_lm_n16
              << "us | 4T N8K8=" << us_lm_n8_mt << "us N16K8=" << us_lm_n16_mt << "us\n";
  }
}

void testHwHelpersAndQ3AndInt8Kv() {
  assert(detectPcoreCount() >= 1);
  applyPcoreQos();
  (void)hasAvxVnni();
  (void)hasAvx512Vnni();
  (void)hasAvx512Vbmi();
  (void)hasFastInt8Matmul();
  (void)hasFastN16Matmul();
#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(MTRAN_LLM_HAVE_ARM64)
  assert(hasFastInt8Matmul());
#endif

  std::mt19937 rng(3030);
  std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
  std::uniform_int_distribution<int> q3dist(0, 7);

  constexpr std::size_t K = 256;
  constexpr std::size_t N = 19;
  constexpr std::size_t nb = K / 64;

  std::vector<std::uint8_t> w_q3(N * nb * 24, 0);
  std::vector<int> w_q3_vals(N * K, 0);
  std::vector<float> w_s32(N * nb);
  std::vector<std::uint16_t> w_s16(N * nb);
  std::vector<float> bias(N);
  for (std::size_t n = 0; n < N; ++n) {
    bias[n] = 0.05f * static_cast<float>(static_cast<int>(n) - 9);
    for (std::size_t b = 0; b < nb; ++b) {
      w_s32[n * nb + b] = 0.03125f * static_cast<float>(1 + ((n + b * 5) % 7));
      w_s16[n * nb + b] = mtran::hy_mt3::gpu::fp32ToFp16(w_s32[n * nb + b]);
      std::uint8_t* blk = w_q3.data() + (n * nb + b) * 24;
      std::uint16_t hi[4] = {};
      for (std::size_t j = 0; j < 16; ++j) {
        std::uint8_t lo_byte = 0;
        for (std::size_t lane = 0; lane < 4; ++lane) {
          const int q = q3dist(rng);
          w_q3_vals[n * K + b * 64 + 4 * j + lane] = q;
          lo_byte |= static_cast<std::uint8_t>((q & 3) << (2 * lane));
          if (q & 4) hi[lane] |= static_cast<std::uint16_t>(1u << j);
        }
        blk[j] = lo_byte;
      }
      std::memcpy(blk + 16, hi, sizeof(hi));
    }
  }

  std::vector<std::uint8_t> w_q3_n8k16;
  std::vector<std::uint16_t> w_q3_n8k16_scales;
  packQ3Block64ToN8K16(w_q3.data(), w_s16.data(), true, N, K, w_q3_n8k16, w_q3_n8k16_scales);

  for (std::size_t M : {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{4}, std::size_t{5}, std::size_t{17}}) {
    std::vector<float> x(M * K);
    for (float& v : x) v = fdist(rng);
    std::vector<std::int8_t> x_q_m4(M * K);
    std::vector<float> x_s(M * nb);
    std::vector<std::int32_t> x_sum2(M * nb);
    for (std::size_t m = 0; m < M; ++m) {
      quantizeRowBlock64Mod4(x.data() + m * K, K, x_q_m4.data() + m * K, x_s.data() + m * nb, x_sum2.data() + m * nb);
    }

    std::vector<float> out_ref(M * N, 0.0f);
    for (std::size_t m = 0; m < M; ++m) {
      for (std::size_t n = 0; n < N; ++n) {
        double acc = bias[n];
        for (std::size_t b = 0; b < nb; ++b) {
          std::int32_t dot = 0;
          for (std::size_t j = 0; j < 16; ++j) {
            for (std::size_t lane = 0; lane < 4; ++lane) {
              const int q = w_q3_vals[n * K + b * 64 + 4 * j + lane];
              const std::int8_t xq = x_q_m4[m * K + b * 64 + lane * 16 + j];
              dot += (q - 4) * static_cast<std::int32_t>(xq);
            }
          }
          acc += static_cast<double>(dot) * static_cast<double>(x_s[m * nb + b] * w_s32[n * nb + b]);
        }
        out_ref[m * N + n] = static_cast<float>(acc);
      }
    }

    std::vector<float> out_b64(M * N, 0.0f), out_n8(M * N, 0.0f);
    matmulQ3Block64Range(x_q_m4.data(), x_s.data(), x_sum2.data(), M, K, w_q3.data(), w_s16.data(), true, bias.data(), 0, N, out_b64.data(), N, 1.0f, false);
    matmulQ3N8K16Range(x_q_m4.data(), x_s.data(), x_sum2.data(), M, K, w_q3_n8k16.data(), w_q3_n8k16_scales.data(), bias.data(), 0, N, out_n8.data(), N, 1.0f, false);
    for (std::size_t i = 0; i < M * N; ++i) {
      assert(std::fabs(out_ref[i] - out_b64[i]) < 1e-4f);
      assert(std::fabs(out_ref[i] - out_n8[i]) < 1e-4f);
    }

    matmulQ3Block64Range(x_q_m4.data(), x_s.data(), x_sum2.data(), M, K, w_q3.data(), w_s32.data(), false, nullptr, 3, N, out_b64.data(), N, 0.5f, true);
    matmulQ3N8K16Range(x_q_m4.data(), x_s.data(), x_sum2.data(), M, K, w_q3_n8k16.data(), w_q3_n8k16_scales.data(), nullptr, 3, N, out_n8.data(), N, 0.5f, true);
    for (std::size_t i = 0; i < M * N; ++i) {
      assert(std::fabs(out_b64[i] - out_n8[i]) < 1e-4f);
    }
  }

  // Test INT8 KV write + GQA Attention (Group, BatchGroup, SplitK + Merge)
  constexpr std::size_t B = 2, S = 3, nqh = 8, nkvh = 2, hd = 128, max_pos = 16, kv_stride = 8;
  const std::size_t q_dim = nqh * hd, kv_dim = nkvh * hd, qkv_dim = q_dim + 2 * kv_dim;
  std::vector<float> qkv(B * S * qkv_dim);
  for (float& v : qkv) v = fdist(rng);
  std::vector<std::int64_t> pos_ids = {0, 2, 5, 1, 4, 7};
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
    qw[i] = 0.6f + 0.005f * static_cast<float>(i);
    kw[i] = 1.1f - 0.004f * static_cast<float>(i);
  }
  std::vector<float> q_ref(B * S * q_dim), k_ref(B * S * kv_dim), v_ref(B * S * kv_dim);
  hunyuanRopeQkNorm(qkv.data(), pos_ids.data(), cos_cache.data(), sin_cache.data(), max_pos,
                    qw.data(), kw.data(), B, S, nqh, nkvh, hd, 1e-5f,
                    q_ref.data(), k_ref.data(), v_ref.data(), {}, true);

  std::vector<float> q_i8_out(B * S * q_dim, 0.0f);
  std::vector<std::vector<std::int8_t>> k_cache(B, std::vector<std::int8_t>(nkvh * kv_stride * hd, 0));
  std::vector<std::vector<std::uint16_t>> k_sc(B, std::vector<std::uint16_t>(nkvh * kv_stride, 0));
  std::vector<std::vector<std::int8_t>> v_cache(B, std::vector<std::int8_t>(nkvh * kv_stride * hd, 0));
  std::vector<std::vector<std::uint16_t>> v_sc(B, std::vector<std::uint16_t>(nkvh * kv_stride, 0));
  std::vector<std::int8_t*> kc_ptrs(B * S), vc_ptrs(B * S);
  std::vector<std::uint16_t*> ks_ptrs(B * S), vs_ptrs(B * S);
  std::vector<std::size_t> wpos(B * S);
  for (std::size_t b = 0; b < B; ++b) {
    for (std::size_t s = 0; s < S; ++s) {
      const std::size_t t = b * S + s;
      kc_ptrs[t] = k_cache[b].data();
      ks_ptrs[t] = k_sc[b].data();
      vc_ptrs[t] = v_cache[b].data();
      vs_ptrs[t] = v_sc[b].data();
      wpos[t] = s;
    }
  }
  ropeQkNormWriteKvI8(
      qkv.data(), pos_ids.data(), cos_cache.data(), sin_cache.data(), max_pos,
      qw.data(), kw.data(), B * S, nqh, nkvh, hd, 1e-5f, q_i8_out.data(),
      kc_ptrs.data(), ks_ptrs.data(), vc_ptrs.data(), vs_ptrs.data(),
      kv_stride, wpos.data(), {}, true);
  for (std::size_t i = 0; i < B * S * q_dim; ++i) {
    assert(std::fabs(q_ref[i] - q_i8_out[i]) < 1e-5f);
  }
  for (std::size_t b = 0; b < B; ++b) {
    for (std::size_t s = 0; s < S; ++s) {
      for (std::size_t h = 0; h < nkvh; ++h) {
        const std::size_t sc_off = h * kv_stride + s;
        const float ks = mtran::hy_mt3::gpu::fp16ToFp32(k_sc[b][sc_off]);
        const float vs = mtran::hy_mt3::gpu::fp16ToFp32(v_sc[b][sc_off]);
        for (std::size_t d = 0; d < hd; ++d) {
          const float kd = static_cast<float>(k_cache[b][sc_off * hd + d]) * ks;
          const float vd = static_cast<float>(v_cache[b][sc_off * hd + d]) * vs;
          assert(std::fabs(kd - k_ref[(b * S + s) * kv_dim + h * hd + d]) <= ks * 0.55f);
          assert(std::fabs(vd - v_ref[(b * S + s) * kv_dim + h * hd + d]) <= vs * 0.55f);
        }
      }
    }
  }

  constexpr std::size_t prefix_len = 11, suffix_len = 7, num_q = 4;
  const float gqa_scale = 1.0f / std::sqrt(static_cast<float>(hd));
  std::vector<std::int8_t> pk(prefix_len * hd), pv(prefix_len * hd), sk(suffix_len * hd), sv(suffix_len * hd);
  std::vector<std::uint16_t> pks(prefix_len), pvs(prefix_len), sks(suffix_len), svs(suffix_len);
  std::uniform_int_distribution<int> i8dist(-127, 127);
  for (std::size_t t = 0; t < prefix_len; ++t) {
    pks[t] = mtran::hy_mt3::gpu::fp32ToFp16(0.01f * (1 + (t % 5)));
    pvs[t] = mtran::hy_mt3::gpu::fp32ToFp16(0.015f * (1 + (t % 4)));
    for (std::size_t d = 0; d < hd; ++d) {
      pk[t * hd + d] = static_cast<std::int8_t>(i8dist(rng));
      pv[t * hd + d] = static_cast<std::int8_t>(i8dist(rng));
    }
  }
  for (std::size_t t = 0; t < suffix_len; ++t) {
    sks[t] = mtran::hy_mt3::gpu::fp32ToFp16(0.012f * (1 + (t % 3)));
    svs[t] = mtran::hy_mt3::gpu::fp32ToFp16(0.011f * (1 + (t % 6)));
    for (std::size_t d = 0; d < hd; ++d) {
      sk[t * hd + d] = static_cast<std::int8_t>(i8dist(rng));
      sv[t * hd + d] = static_cast<std::int8_t>(i8dist(rng));
    }
  }
  std::vector<std::vector<float>> q_tok(3, std::vector<float>(num_q * hd));
  std::vector<std::vector<float>> o_got(3, std::vector<float>(num_q * hd, 0.0f));
  std::vector<std::vector<float>> o_batch(3, std::vector<float>(num_q * hd, 0.0f));
  std::vector<const float*> q_ptrs(3);
  std::vector<float*> o_ptrs(3);
  std::vector<std::size_t> suf_lens = {3, 5, suffix_len};
  for (std::size_t m = 0; m < 3; ++m) {
    for (float& v : q_tok[m]) v = fdist(rng);
    q_ptrs[m] = q_tok[m].data();
    o_ptrs[m] = o_batch[m].data();
    gqaAttentionGroupI8Prefix(
        q_tok[m].data(), pk.data(), pks.data(), pv.data(), pvs.data(), prefix_len,
        sk.data(), sks.data(), sv.data(), svs.data(), suf_lens[m],
        num_q, 0, hd, gqa_scale, o_got[m].data());
  }
  gqaAttentionBatchGroupI8Prefix(
      q_ptrs.data(), suf_lens.data(), 3,
      pk.data(), pks.data(), pv.data(), pvs.data(), prefix_len,
      sk.data(), sks.data(), sv.data(), svs.data(), suffix_len,
      num_q, 0, hd, gqa_scale, o_ptrs.data());

  for (std::size_t m = 0; m < 3; ++m) {
    const std::size_t tlen = prefix_len + suf_lens[m];
    for (std::size_t g = 0; g < num_q; ++g) {
      std::vector<float> scores(tlen);
      float mx = -1e30f;
      for (std::size_t t = 0; t < tlen; ++t) {
        const bool is_pre = t < prefix_len;
        const std::size_t idx = is_pre ? t : (t - prefix_len);
        const std::int8_t* kt = (is_pre ? pk.data() : sk.data()) + idx * hd;
        const float ksc = mtran::hy_mt3::gpu::fp16ToFp32((is_pre ? pks.data() : sks.data())[idx]);
        float s = 0.0f;
        for (std::size_t d = 0; d < hd; ++d) s += q_tok[m][g * hd + d] * (static_cast<float>(kt[d]) * ksc);
        scores[t] = s * gqa_scale;
        mx = std::max(mx, scores[t]);
      }
      float sum_e = 0.0f;
      for (std::size_t t = 0; t < tlen; ++t) { scores[t] = std::exp(scores[t] - mx); sum_e += scores[t]; }
      for (std::size_t d = 0; d < hd; ++d) {
        float ref = 0.0f;
        for (std::size_t t = 0; t < tlen; ++t) {
          const bool is_pre = t < prefix_len;
          const std::size_t idx = is_pre ? t : (t - prefix_len);
          const std::int8_t* vt = (is_pre ? pv.data() : sv.data()) + idx * hd;
          const float vsc = mtran::hy_mt3::gpu::fp16ToFp32((is_pre ? pvs.data() : svs.data())[idx]);
          ref += (scores[t] / sum_e) * (static_cast<float>(vt[d]) * vsc);
        }
        assert(std::fabs(o_got[m][g * hd + d] - ref) < 1e-4f);
        assert(std::fabs(o_batch[m][g * hd + d] - ref) < 1e-4f);
      }
    }
  }

  std::vector<float> po(2 * num_q * hd, 0.0f), pm(2 * num_q, -1e30f), pl(2 * num_q, 0.0f), o_split(num_q * hd, 0.0f);
  gqaAttentionSplitKI8Prefix(
      q_tok[2].data(), pk.data(), pks.data(), pv.data(), pvs.data(), prefix_len,
      sk.data(), sks.data(), sv.data(), svs.data(), suffix_len,
      0, 9, num_q, 0, hd, gqa_scale, po.data(), pm.data(), pl.data());
  gqaAttentionSplitKI8Prefix(
      q_tok[2].data(), pk.data(), pks.data(), pv.data(), pvs.data(), prefix_len,
      sk.data(), sks.data(), sv.data(), svs.data(), suffix_len,
      9, prefix_len + suffix_len, num_q, 0, hd, gqa_scale,
      po.data() + num_q * hd, pm.data() + num_q, pl.data() + num_q);
  gqaAttentionMergeSplitsF16(po.data(), pm.data(), pl.data(), 2, num_q, 0, hd, o_split.data());
  for (std::size_t i = 0; i < num_q * hd; ++i) {
    assert(std::fabs(o_got[2][i] - o_split[i]) < 1e-4f);
  }

#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(MTRAN_LLM_HAVE_ARM64)
  // Explicitly verify baseline ARMv8.0 NEON tier parity even when DotProd/I8MM are active.
  std::vector<float> x_b(4 * K);
  for (float& v : x_b) v = fdist(rng);
  std::vector<std::int8_t> x_q_eo(4 * K), x_q_m4(4 * K);
  std::vector<float> x_s_eo(4 * nb), x_s_m4(4 * nb);
  std::vector<std::int32_t> x_sum8(4 * nb), x_sum2(4 * nb);
  for (std::size_t m = 0; m < 4; ++m) {
    quantizeRowBlock64EvenOdd(x_b.data() + m * K, K, x_q_eo.data() + m * K, x_s_eo.data() + m * nb, x_sum8.data() + m * nb);
    quantizeRowBlock64Mod4(x_b.data() + m * K, K, x_q_m4.data() + m * K, x_s_m4.data() + m * nb, x_sum2.data() + m * nb);
  }
  std::vector<float> out_q3_ref(4 * N, 0.0f), out_q3_neon(4 * N, 0.0f);
  matmulQ3N8K16Range(x_q_m4.data(), x_s_m4.data(), x_sum2.data(), 4, K, w_q3_n8k16.data(), w_q3_n8k16_scales.data(), bias.data(), 0, N, out_q3_ref.data(), N);
  mtran::hy_mt3::ops::detail::matmulQ3N8K16RangeArm64(x_q_m4.data(), x_s_m4.data(), x_sum2.data(), 4, K, w_q3_n8k16.data(), w_q3_n8k16_scales.data(), bias.data(), 0, N, out_q3_neon.data(), N, 1.0f, false);
  for (std::size_t i = 0; i < 4 * N; ++i) assert(std::fabs(out_q3_ref[i] - out_q3_neon[i]) < 1e-4f);

  std::vector<float> gqa_neon(num_q * hd, 0.0f);
  mtran::hy_mt3::ops::detail::gqaAttentionGroupI8PrefixArm64(
      q_tok[2].data(), pk.data(), pks.data(), pv.data(), pvs.data(), prefix_len,
      sk.data(), sks.data(), sv.data(), svs.data(), suffix_len,
      num_q, 0, hd, gqa_scale, gqa_neon.data());
  for (std::size_t i = 0; i < num_q * hd; ++i) assert(std::fabs(o_got[2][i] - gqa_neon[i]) < 1e-4f);
#endif
  {
    // Verify multi-K_blk (nb=33 > 32) and multi-MChunk (M=67 = 64 + 2 + 1) + partial N=21 + accum/bias + LmHead K_tile=16+3.
    constexpr std::size_t MK = 2112, MN = 21, MM = 67, mnb = MK / 64;
    std::vector<std::uint8_t> mw4(MN * mnb * 32), mw3(MN * mnb * 24), mw2(MN * mnb * 16);
    for (auto& v : mw4) v = static_cast<std::uint8_t>(rng() & 0xFF);
    for (auto& v : mw3) v = static_cast<std::uint8_t>(rng() & 0xFF);
    for (auto& v : mw2) v = static_cast<std::uint8_t>(rng() & 0xFF);
    std::vector<std::uint16_t> ms16(MN * mnb);
    std::vector<float> ms32(MN * mnb);
    for (std::size_t i = 0; i < ms16.size(); ++i) {
      ms16[i] = mtran::hy_mt3::gpu::fp32ToFp16(0.02f + 0.001f * static_cast<float>(i % 7));
      ms32[i] = mtran::hy_mt3::gpu::fp16ToFp32(ms16[i]);
    }
    std::vector<std::uint8_t> m4n8, m3n8, m2n8;
    std::vector<std::uint16_t> s4n8, s3n8, s2n8;
    packQ4Block64ToN8K8Eo(mw4.data(), ms16.data(), true, MN, MK, m4n8, s4n8);
    packQ3Block64ToN8K16(mw3.data(), ms16.data(), true, MN, MK, m3n8, s3n8);
    packQ2Block64ToN8K16(mw2.data(), ms16.data(), true, MN, MK, m2n8, s2n8);
    std::vector<float> mbias(MN), mx(MM * MK);
    for (float& v : mbias) v = fdist(rng);
    for (float& v : mx) v = fdist(rng);
    std::vector<std::int8_t> mxeo(MM * MK), mxm4(MM * MK);
    std::vector<float> mxs(MM * mnb), mxs2(MM * mnb);
    std::vector<std::int32_t> mxsum8(MM * mnb), mxsum2(MM * mnb);
    for (std::size_t m = 0; m < MM; ++m) {
      quantizeRowBlock64EvenOdd(mx.data() + m * MK, MK, mxeo.data() + m * MK, mxs.data() + m * mnb, mxsum8.data() + m * mnb);
      quantizeRowBlock64Mod4(mx.data() + m * MK, MK, mxm4.data() + m * MK, mxs2.data() + m * mnb, mxsum2.data() + m * mnb);
    }
    std::vector<float> o4_ref(MM * MN, 0.25f), o4_got(MM * MN, 0.25f);
    std::vector<float> o3_ref(MM * MN, 0.25f), o3_got(MM * MN, 0.25f);
    std::vector<float> o2_ref(MM * MN, 0.25f), o2_got(MM * MN, 0.25f);
    matmulQ4Block64Range(mxeo.data(), mxs.data(), mxsum8.data(), MM, MK, mw4.data(), ms16.data(), true, mbias.data(), 0, MN, o4_ref.data(), MN, 0.5f, true);
    matmulQ4N8K8Range(mxeo.data(), mxs.data(), mxsum8.data(), MM, MK, m4n8.data(), s4n8.data(), mbias.data(), 0, MN, o4_got.data(), MN, 0.5f, true);
    matmulQ3Block64Range(mxm4.data(), mxs2.data(), mxsum2.data(), MM, MK, mw3.data(), ms16.data(), true, mbias.data(), 0, MN, o3_ref.data(), MN, 0.5f, true);
    matmulQ3N8K16Range(mxm4.data(), mxs2.data(), mxsum2.data(), MM, MK, m3n8.data(), s3n8.data(), mbias.data(), 0, MN, o3_got.data(), MN, 0.5f, true);
    matmulQ2Block64Range(mxm4.data(), mxs2.data(), mxsum2.data(), MM, MK, mw2.data(), ms16.data(), true, mbias.data(), 0, MN, o2_ref.data(), MN, 0.5f, true);
    matmulQ2N8K16Range(mxm4.data(), mxs2.data(), mxsum2.data(), MM, MK, m2n8.data(), s2n8.data(), mbias.data(), 0, MN, o2_got.data(), MN, 0.5f, true);
    for (std::size_t i = 0; i < MM * MN; ++i) {
      assert(std::fabs(o4_ref[i] - o4_got[i]) < 1e-2f);
      assert(std::fabs(o3_ref[i] - o3_got[i]) < 1e-2f);
      assert(std::fabs(o2_ref[i] - o2_got[i]) < 1e-2f);
    }

    constexpr std::size_t LM_ROWS = 19;
    std::vector<const float*> rfp(LM_ROWS);
    std::vector<const std::int8_t*> rq(LM_ROWS);
    std::vector<const float*> rs(LM_ROWS);
    std::vector<const std::int32_t*> rsum(LM_ROWS);
    std::vector<const std::uint64_t*> rpen(LM_ROWS, nullptr);
    std::vector<const std::int32_t*> rextra(LM_ROWS, nullptr);
    std::vector<std::size_t> rextra_cnt(LM_ROWS, 0);
    for (std::size_t m = 0; m < LM_ROWS; ++m) {
      rfp[m] = mx.data() + m * MK;
      rq[m] = mxeo.data() + m * MK;
      rs[m] = mxs.data() + m * mnb;
      rsum[m] = mxsum8.data() + m * mnb;
    }
    std::vector<std::int32_t> tok_ref(LM_ROWS), tok_n8(LM_ROWS);
    shortlistLmHeadQ4Quantized(rfp.data(), rq.data(), rs.data(), rsum.data(), rpen.data(), rextra.data(), rextra_cnt.data(), LM_ROWS, mw4.data(), ms32.data(), MK, MN, nullptr, 0, 1.0f, tok_ref.data());
    shortlistLmHeadN8K8Quantized(rfp.data(), rq.data(), rs.data(), rsum.data(), rpen.data(), rextra.data(), rextra_cnt.data(), LM_ROWS, mw4.data(), ms32.data(), m4n8.data(), s4n8.data(), MK, MN, nullptr, 0, 1.0f, tok_n8.data());
    for (std::size_t m = 0; m < LM_ROWS; ++m) assert(tok_ref[m] == tok_n8[m]);
  }
  std::cout << "[PASS] testHwHelpersAndQ3AndInt8Kv\n";
}

void testQ2G16Kernels() {
  std::mt19937 rng(4242);
  std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
  std::uniform_int_distribution<int> q2dist(0, 3);
  std::uniform_int_distribution<int> subdist(-63, 63);

  auto compute_ref = [](
      const std::int8_t* xq, const float* xs, std::size_t M, std::size_t K,
      const std::uint8_t* w_q2_g16, const float* ws_f32, const float* bias,
      std::size_t row_begin, std::size_t row_end, float* out, float accum_weight, bool accum) {
    const std::size_t nb = K / 64;
    for (std::size_t m = 0; m < M; ++m) {
      for (std::size_t r = row_begin; r < row_end; ++r) {
        double acc = bias ? static_cast<double>(bias[r]) : 0.0;
        for (std::size_t b = 0; b < nb; ++b) {
          const std::uint8_t* blk = w_q2_g16 + (r * nb + b) * 20;
          std::int8_t sub[4];
          std::memcpy(sub, blk + 16, 4);
          std::int32_t bsum = 0;
          for (std::size_t g = 0; g < 4; ++g) {
            std::int32_t gsum = 0;
            for (std::size_t t = 0; t < 4; ++t) {
              const std::size_t j = g * 4 + t;
              const std::uint8_t byte = blk[j];
              for (std::size_t lane = 0; lane < 4; ++lane) {
                const int q = static_cast<int>((byte >> (2 * lane)) & 0x03u) - 2;
                const std::int32_t xv = static_cast<std::int32_t>(xq[m * K + b * 64 + lane * 16 + j]);
                gsum += q * xv;
              }
            }
            bsum += gsum * static_cast<std::int32_t>(sub[g]);
          }
          acc += static_cast<double>(bsum) * static_cast<double>(xs[m * nb + b] * ws_f32[r * nb + b]);
        }
        if (accum) out[m * row_end + r] += accum_weight * static_cast<float>(acc);
        else out[m * row_end + r] = static_cast<float>(acc);
      }
    }
  };

  // Case 1: odd N=37, K=320 (nb=5), M in {1,2,3,4,5,16,17,65}, F16 & F32 scales, nullptr & explicit x_sums16
  for (std::size_t K : {std::size_t{320}, std::size_t{2112}}) {
    const std::size_t N = (K == 320) ? 37 : 29;
    const std::size_t nb = K / 64;
    std::vector<std::uint8_t> w_q2_g16(N * nb * 20, 0);
    std::vector<float> ws32(N * nb), bias(N);
    std::vector<std::uint16_t> ws16(N * nb);
    for (std::size_t n = 0; n < N; ++n) {
      bias[n] = 0.05f * static_cast<float>(static_cast<int>(n) - 15);
      for (std::size_t b = 0; b < nb; ++b) {
        ws32[n * nb + b] = 0.015625f * static_cast<float>(1 + ((n * 3 + b) % 7));
        ws16[n * nb + b] = mtran::hy_mt3::gpu::fp32ToFp16(ws32[n * nb + b]);
        std::uint8_t* blk = w_q2_g16.data() + (n * nb + b) * 20;
        for (std::size_t j = 0; j < 16; ++j) {
          std::uint8_t byte = 0;
          for (std::size_t lane = 0; lane < 4; ++lane) {
            byte |= static_cast<std::uint8_t>(q2dist(rng) << (2 * lane));
          }
          blk[j] = byte;
        }
        std::int8_t sub[4];
        for (std::size_t g = 0; g < 4; ++g) sub[g] = static_cast<std::int8_t>(subdist(rng));
        std::memcpy(blk + 16, sub, 4);
      }
    }

    std::vector<std::uint8_t> w_n8, w_n16;
    std::vector<std::uint16_t> ws_n8, ws_n16;
    packQ2G16ToN8K16(w_q2_g16.data(), ws16.data(), true, N, K, w_n8, ws_n8);
    packQ2G16ToN16K16(w_q2_g16.data(), ws16.data(), true, N, K, w_n16, ws_n16);
    assert(w_n8.size() == ((N + 7) / 8) * nb * 160);
    assert(w_n16.size() == ((N + 15) / 16) * nb * 320);

    std::vector<std::size_t> m_list = (K == 320)
        ? std::vector<std::size_t>{1, 2, 3, 4, 5, 16, 17, 65}
        : std::vector<std::size_t>{1, 4, 17, 67};
    for (std::size_t M : m_list) {
      std::vector<float> x(M * K);
      for (float& v : x) v = fdist(rng);
      std::vector<std::int8_t> xq(M * K);
      std::vector<float> xs(M * nb);
      std::vector<std::int32_t> xsum2(M * nb), xsum16(M * nb * 4, 0);
      for (std::size_t m = 0; m < M; ++m) {
        quantizeRowBlock64Mod4(x.data() + m * K, K, xq.data() + m * K, xs.data() + m * nb, xsum2.data() + m * nb);
        for (std::size_t b = 0; b < nb; ++b) {
          for (std::size_t g = 0; g < 4; ++g) {
            std::int32_t s = 0;
            for (std::size_t t = 0; t < 4; ++t) {
              const std::size_t j = g * 4 + t;
              for (std::size_t lane = 0; lane < 4; ++lane) {
                s += static_cast<std::int32_t>(xq[m * K + b * 64 + lane * 16 + j]);
              }
            }
            xsum16[(m * nb + b) * 4 + g] = s * 2;
          }
        }
      }
      std::vector<std::int32_t> xsum16_api(M * nb * 4, -1);
      computeRowSums16Mod4(xq.data(), M, K, xsum16_api.data());
      assert(xsum16_api == xsum16);

      std::vector<float> ref(M * N, 0.0f), out_raw16(M * N, 0.0f), out_raw32(M * N, 0.0f);
      std::vector<float> out_null(M * N, 0.0f), out_n8(M * N, 0.0f), out_n16(M * N, 0.0f);
      compute_ref(xq.data(), xs.data(), M, K, w_q2_g16.data(), ws32.data(), bias.data(), 0, N, ref.data(), 1.0f, false);
      const std::vector<float> ref_base = ref;

      matmulQ2G16Range(xq.data(), xs.data(), xsum16.data(), M, K, w_q2_g16.data(), ws16.data(), true, bias.data(), 0, N, out_raw16.data(), N, 1.0f, false);
      matmulQ2G16Range(xq.data(), xs.data(), xsum16.data(), M, K, w_q2_g16.data(), ws32.data(), false, bias.data(), 0, N, out_raw32.data(), N, 1.0f, false);
      matmulQ2G16Range(xq.data(), xs.data(), nullptr, M, K, w_q2_g16.data(), ws16.data(), true, bias.data(), 0, N, out_null.data(), N, 1.0f, false);
      matmulQ2G16N8K16Range(xq.data(), xs.data(), nullptr, M, K, w_n8.data(), ws_n8.data(), bias.data(), 0, N, out_n8.data(), N, 1.0f, false);
      matmulQ2G16N16K16Range(xq.data(), xs.data(), xsum16.data(), M, K, w_n16.data(), ws_n16.data(), bias.data(), 0, N, out_n16.data(), N, 1.0f, false);

      const float tol = (K == 320) ? 1e-3f : 5e-3f;
      for (std::size_t i = 0; i < M * N; ++i) {
        assert(std::fabs(ref[i] - out_raw16[i]) < tol);
        assert(std::fabs(ref[i] - out_raw32[i]) < tol);
        assert(std::fabs(ref[i] - out_null[i]) < tol);
        assert(std::fabs(ref[i] - out_n8[i]) < tol);
        assert(std::fabs(ref[i] - out_n16[i]) < tol);
      }

      // Accum=true parity check
      compute_ref(xq.data(), xs.data(), M, K, w_q2_g16.data(), ws32.data(), nullptr, 0, N, ref.data(), 0.5f, true);
      matmulQ2G16Range(xq.data(), xs.data(), xsum16.data(), M, K, w_q2_g16.data(), ws16.data(), true, nullptr, 0, N, out_raw16.data(), N, 0.5f, true);
      matmulQ2G16N8K16Range(xq.data(), xs.data(), xsum16.data(), M, K, w_n8.data(), ws_n8.data(), nullptr, 0, N, out_n8.data(), N, 0.5f, true);
      matmulQ2G16N16K16Range(xq.data(), xs.data(), nullptr, M, K, w_n16.data(), ws_n16.data(), nullptr, 0, N, out_n16.data(), N, 0.5f, true);
      for (std::size_t i = 0; i < M * N; ++i) {
        assert(std::fabs(ref[i] - out_raw16[i]) < tol);
        assert(std::fabs(ref[i] - out_n8[i]) < tol);
        assert(std::fabs(ref[i] - out_n16[i]) < tol);
      }

      // Unaligned row_begin=3 + accum=true + accum_weight=0.5f parity.
      std::vector<float> out_ua_b64(M * N, 0.25f), out_ua_n8(M * N, 0.25f), out_ua_n16(M * N, 0.25f);
      matmulQ2G16Range(xq.data(), xs.data(), nullptr, M, K, w_q2_g16.data(), ws16.data(), true, bias.data(), 3, N, out_ua_b64.data(), N, 0.5f, true);
      matmulQ2G16N8K16Range(xq.data(), xs.data(), nullptr, M, K, w_n8.data(), ws_n8.data(), bias.data(), 3, N, out_ua_n8.data(), N, 0.5f, true);
      matmulQ2G16N16K16Range(xq.data(), xs.data(), nullptr, M, K, w_n16.data(), ws_n16.data(), bias.data(), 3, N, out_ua_n16.data(), N, 0.5f, true);
      for (std::size_t m = 0; m < M; ++m) {
        for (std::size_t n = 0; n < N; ++n) {
          const float expected = (n < 3) ? 0.25f : (0.25f + 0.5f * ref_base[m * N + n]);
          assert(std::fabs(out_ua_b64[m * N + n] - expected) < tol);
          assert(std::fabs(out_ua_n8[m * N + n] - expected) < tol);
          assert(std::fabs(out_ua_n16[m * N + n] - expected) < tol);
        }
      }
#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(MTRAN_LLM_HAVE_ARM64)
      if (M == 4) {
        std::vector<float> out_arm_b64(M * N, 0.0f), out_arm_n8(M * N, 0.0f);
        mtran::hy_mt3::ops::detail::matmulQ2G16RangeArm64(
            xq.data(), xs.data(), xsum16.data(), M, K, w_q2_g16.data(), ws16.data(), true, bias.data(), 0, N, out_arm_b64.data(), N, 1.0f, false);
        mtran::hy_mt3::ops::detail::matmulQ2G16N8K16RangeArm64(
            xq.data(), xs.data(), xsum16.data(), M, K, w_n8.data(), ws_n8.data(), bias.data(), 0, N, out_arm_n8.data(), N, 1.0f, false);
        for (std::size_t i = 0; i < M * N; ++i) {
          assert(std::fabs(out_arm_b64[i] - ref_base[i]) < tol);
          assert(std::fabs(out_arm_n8[i] - ref_base[i]) < tol);
        }
      }
#endif
    }
  }

  // Case 2: MmapMoeArchive flags=7 (fp16_scales + fused_gate_up + group16_scales, bits=2, 20B/blk)
  {
    auto align64 = [](std::size_t v) -> std::size_t { return (v + 63u) & ~std::size_t{63}; };
    constexpr std::size_t numLayers = 3, firstMoELayer = 1, layerIdx = 1, numExperts = 4, topK = 2;
    constexpr std::size_t H = 128, I = 64, B = 1, S = 3;
    constexpr float routeScale = 2.826f;
    constexpr std::size_t bpb = 20, nb_h = H / 64, nb_i = I / 64;
    const std::size_t gu_q_bytes = 2 * I * nb_h * bpb;
    const std::size_t gu_bytes = gu_q_bytes + 2 * I * nb_h * sizeof(std::uint16_t);
    const std::size_t down_q_bytes = H * nb_i * bpb;
    const std::size_t down_bytes = down_q_bytes + H * nb_i * sizeof(std::uint16_t);
    const std::size_t expert_stride = align64(gu_bytes + down_bytes);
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
    hdr.bits = 2;
    hdr.blockSize = 64;
    hdr.routeScale = routeScale;
    hdr.flags = 7;  // bit0=fp16_scales, bit1=fused_gate_up, bit2=group16_scales
    hdr.layerOffsets[layerIdx] = sizeof(MoeHeader);

    std::vector<std::uint8_t> layer_buf(layer_bytes, 0);
    auto fill_q2g16 = [&](std::uint8_t* dst, std::size_t blocks) {
      for (std::size_t b = 0; b < blocks; ++b) {
        std::uint8_t* blk = dst + b * 20;
        for (std::size_t j = 0; j < 16; ++j) {
          std::uint8_t byte = 0;
          for (std::size_t l = 0; l < 4; ++l) byte |= static_cast<std::uint8_t>(q2dist(rng) << (2 * l));
          blk[j] = byte;
        }
        std::int8_t sub[4];
        for (std::size_t g = 0; g < 4; ++g) sub[g] = static_cast<std::int8_t>(subdist(rng));
        std::memcpy(blk + 16, sub, 4);
      }
    };
    for (std::size_t e = 0; e < numExperts; ++e) {
      std::uint8_t* eb = layer_buf.data() + e * expert_stride;
      fill_q2g16(eb, 2 * I * nb_h);
      auto* gus = reinterpret_cast<std::uint16_t*>(eb + gu_q_bytes);
      for (std::size_t i = 0; i < 2 * I * nb_h; ++i) gus[i] = mtran::hy_mt3::gpu::fp32ToFp16(0.01f + std::abs(fdist(rng)) * 0.02f);
      std::uint8_t* db = eb + gu_bytes;
      fill_q2g16(db, H * nb_i);
      auto* ds = reinterpret_cast<std::uint16_t*>(db + down_q_bytes);
      for (std::size_t i = 0; i < H * nb_i; ++i) ds[i] = mtran::hy_mt3::gpu::fp32ToFp16(0.01f + std::abs(fdist(rng)) * 0.02f);
    }

    const char* env_tmp = std::getenv("MTRAN_TMP_DIR");
    std::filesystem::path tmp_dir = (env_tmp && *env_tmp)
        ? std::filesystem::path(env_tmp)
        : (std::filesystem::exists("../../.git") ? std::filesystem::path("../../.tmp") : std::filesystem::path(".tmp"));
    std::filesystem::create_directories(tmp_dir);
    std::filesystem::path bin_path = tmp_dir / "test_moe_f7_q2_g16.mtran.bin";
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
    assert(archive->isFp16Scales());
    assert(archive->isFusedGateUp());
    assert(archive->isGroup16Scales());
    assert(archive->header().bits == 2);

    std::vector<float> got(B * S * H), ref(B * S * H, 0.0f);
    ParallelInvoker par{nullptr, threadPoolRun};
    mmapMoeForward(*archive, layerIdx, topK, routeScale, hidden.data(), B, S, router_w.data(), expert_bias.data(), got.data(), 0, par);

    auto dequant_q2g16 = [&](const float* x, const std::uint8_t* qd, const std::uint16_t* sc,
                             std::size_t rows, std::size_t cols, std::vector<float>& y) {
      y.assign(rows, 0.0f);
      const std::size_t nb = cols / 64;
      for (std::size_t r = 0; r < rows; ++r) {
        float sum = 0.0f;
        for (std::size_t b = 0; b < nb; ++b) {
          const std::uint8_t* blk = qd + (r * nb + b) * 20;
          std::int8_t sub[4];
          std::memcpy(sub, blk + 16, 4);
          const float* xb = x + b * 64;
          float bs = 0.0f;
          for (std::size_t g = 0; g < 4; ++g) {
            float gdot = 0.0f;
            for (std::size_t t = 0; t < 4; ++t) {
              const std::size_t j = g * 4 + t;
              for (int l = 0; l < 4; ++l) {
                gdot += static_cast<float>(static_cast<int>((blk[j] >> (2 * l)) & 0x03u) - 2) * xb[4 * j + l];
              }
            }
            bs += gdot * static_cast<float>(sub[g]);
          }
          sum += bs * mtran::hy_mt3::gpu::fp16ToFp32(sc[r * nb + b]);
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
        std::vector<float> gu, act, d;
        dequant_q2g16(x, eb, reinterpret_cast<const std::uint16_t*>(eb + gu_q_bytes), 2 * I, H, gu);
        act.resize(I);
        for (std::size_t i = 0; i < I; ++i) act[i] = (gu[i] / (1.0f + std::exp(-gu[i]))) * gu[I + i];
        dequant_q2g16(act.data(), eb + gu_bytes, reinterpret_cast<const std::uint16_t*>(eb + gu_bytes + down_q_bytes), H, I, d);
        for (std::size_t h = 0; h < H; ++h) ref[t * H + h] += w * d[h];
      }
    }
    for (std::size_t i = 0; i < B * S * H; ++i) {
      assert(std::abs(got[i] - ref[i]) <= 1e-3f * std::max(1.0f, std::abs(ref[i])));
    }
    archive.reset();
    std::error_code ec;
    std::filesystem::remove(bin_path, ec);
  }
  std::cout << "[PASS] testQ2G16Kernels\n";
}

void maybeRunQ2G16Bench() {
  const char* env = std::getenv("MTRAN_BENCH");
  if (!env || std::string(env) != "1") return;
  constexpr std::size_t N = 2048, K = 2048, nb = K / 64;
  std::mt19937 rng(9191);
  std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
  std::uniform_int_distribution<int> bdist(0, 255);
  std::vector<std::uint8_t> w_q2g(N * nb * 20);
  for (auto& b : w_q2g) b = static_cast<std::uint8_t>(bdist(rng));
  for (std::size_t n = 0; n < N; ++n) {
    for (std::size_t b = 0; b < nb; ++b) {
      std::uint8_t* blk = w_q2g.data() + (n * nb + b) * 20;
      for (int g = 0; g < 4; ++g) blk[16 + g] = static_cast<std::uint8_t>(static_cast<std::int8_t>(10 + ((n + b + g) % 40)));
    }
  }
  std::vector<std::uint16_t> w_s16(N * nb, mtran::hy_mt3::gpu::fp32ToFp16(0.02f));
  std::vector<std::uint8_t> w_n8, w_n16;
  std::vector<std::uint16_t> ws_n8, ws_n16;
  packQ2G16ToN8K16(w_q2g.data(), w_s16.data(), true, N, K, w_n8, ws_n8);
  packQ2G16ToN16K16(w_q2g.data(), w_s16.data(), true, N, K, w_n16, ws_n16);
  auto bench = [](const char* label, int iters, auto&& fn) {
    fn();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    auto t1 = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
    std::cout << std::left << std::setw(28) << label << std::fixed << std::setprecision(1) << us << " us\n";
  };
  for (std::size_t M : {std::size_t{1}, std::size_t{4}, std::size_t{16}, std::size_t{64}}) {
    std::vector<float> x(M * K), out(M * N, 0.0f);
    for (float& v : x) v = fdist(rng);
    std::vector<std::int8_t> xm4(M * K);
    std::vector<float> xs(M * nb);
    std::vector<std::int32_t> xsum2(M * nb), xsum16(M * nb * 4, 0);
    for (std::size_t m = 0; m < M; ++m) quantizeRowBlock64Mod4(x.data() + m * K, K, xm4.data() + m * K, xs.data() + m * nb, xsum2.data() + m * nb);
    const int iters = (M <= 4) ? 50 : 20;
    std::cout << "\n--- Q2_G16 2048x2048 M=" << M << " (" << llmBackend() << ") ---\n";
    bench("Q2_G16_Block64", iters, [&] { matmulQ2G16Range(xm4.data(), xs.data(), xsum16.data(), M, K, w_q2g.data(), w_s16.data(), true, nullptr, 0, N, out.data(), N); });
    bench("Q2_G16_N8K16", iters, [&] { matmulQ2G16N8K16Range(xm4.data(), xs.data(), xsum16.data(), M, K, w_n8.data(), ws_n8.data(), nullptr, 0, N, out.data(), N); });
    if (hasFastN16Matmul()) {
      bench("Q2_G16_N16K16", iters, [&] { matmulQ2G16N16K16Range(xm4.data(), xs.data(), xsum16.data(), M, K, w_n16.data(), ws_n16.data(), nullptr, 0, N, out.data(), N); });
    }
  }
}

void runArm64Benchmarks() {
#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(MTRAN_LLM_HAVE_ARM64)
  constexpr std::size_t K = 2048;
  constexpr std::size_t N = 2048;
  constexpr std::size_t nb = K / 64;
  std::mt19937 rng(77);
  std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
  std::uniform_int_distribution<int> bdist(0, 255);

  std::vector<std::uint8_t> w_q4(N * nb * 32), w_q3(N * nb * 24), w_q2(N * nb * 16);
  for (auto& b : w_q4) b = static_cast<std::uint8_t>(bdist(rng));
  for (auto& b : w_q3) b = static_cast<std::uint8_t>(bdist(rng));
  for (auto& b : w_q2) b = static_cast<std::uint8_t>(bdist(rng));
  std::vector<std::uint16_t> w_s16(N * nb);
  for (auto& s : w_s16) s = mtran::hy_mt3::gpu::fp32ToFp16(0.05f);

  std::vector<std::uint8_t> w_q4_n8, w_q3_n8, w_q2_n8, w_q2g16_n8;
  std::vector<std::uint16_t> ws_q4_n8, ws_q3_n8, ws_q2_n8, ws_q2g16_n8;
  std::vector<std::uint8_t> w_q2g16(N * nb * 20);
  for (std::size_t i = 0; i < N * nb; ++i) {
    for (std::size_t j = 0; j < 16; ++j) w_q2g16[i * 20 + j] = w_q2[i * 16 + j];
    for (std::size_t l = 0; l < 4; ++l) w_q2g16[i * 20 + 16 + l] = static_cast<std::uint8_t>(static_cast<std::int8_t>((l & 1) ? 7 : -7));
  }
  packQ4Block64ToN8K8Eo(w_q4.data(), w_s16.data(), true, N, K, w_q4_n8, ws_q4_n8);
  packQ3Block64ToN8K16(w_q3.data(), w_s16.data(), true, N, K, w_q3_n8, ws_q3_n8);
  packQ2Block64ToN8K16(w_q2.data(), w_s16.data(), true, N, K, w_q2_n8, ws_q2_n8);
  packQ2G16ToN8K16(w_q2g16.data(), w_s16.data(), true, N, K, w_q2g16_n8, ws_q2g16_n8);

  auto bench = [](const char* label, int iters, auto&& fn) {
    fn();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    auto t1 = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
    std::cout << std::left << std::setw(38) << label << std::fixed << std::setprecision(1) << us << " us\n";
  };

  for (std::size_t M : {std::size_t{1}, std::size_t{4}, std::size_t{16}}) {
    std::vector<float> x(M * K), out(M * N, 0.0f);
    for (float& v : x) v = fdist(rng);
    std::vector<std::int8_t> x_eo(M * K), x_m4(M * K);
    std::vector<float> xs(M * nb);
    std::vector<std::int32_t> xsum8(M * nb), xsum2(M * nb);
    for (std::size_t m = 0; m < M; ++m) {
      quantizeRowBlock64EvenOdd(x.data() + m * K, K, x_eo.data() + m * K, xs.data() + m * nb, xsum8.data() + m * nb);
      quantizeRowBlock64Mod4(x.data() + m * K, K, x_m4.data() + m * K, xs.data() + m * nb, xsum2.data() + m * nb);
    }
    const int iters = (M == 1) ? 40 : 15;
    std::cout << "\n--- Benchmark 2048x2048 M=" << M << " (pcores=" << detectPcoreCount() << ") ---\n";
    bench("Q4 N8K8 ARMv8.0 NEON", iters, [&] {
      mtran::hy_mt3::ops::detail::matmulQ4N8K8RangeArm64(x_eo.data(), xs.data(), xsum8.data(), M, K, w_q4_n8.data(), ws_q4_n8.data(), nullptr, 0, N, out.data(), N, 1.0f, false);
    });
    bench("Q4 N8K8 Dispatch (DotProd/I8MM)", iters, [&] {
      matmulQ4N8K8Range(x_eo.data(), xs.data(), xsum8.data(), M, K, w_q4_n8.data(), ws_q4_n8.data(), nullptr, 0, N, out.data(), N);
    });
    bench("Q3 N8K16 ARMv8.0 NEON", iters, [&] {
      mtran::hy_mt3::ops::detail::matmulQ3N8K16RangeArm64(x_m4.data(), xs.data(), xsum2.data(), M, K, w_q3_n8.data(), ws_q3_n8.data(), nullptr, 0, N, out.data(), N, 1.0f, false);
    });
    bench("Q3 N8K16 Dispatch (DotProd/I8MM)", iters, [&] {
      matmulQ3N8K16Range(x_m4.data(), xs.data(), xsum2.data(), M, K, w_q3_n8.data(), ws_q3_n8.data(), nullptr, 0, N, out.data(), N);
    });
    bench("Q2 N8K16 ARMv8.0 NEON", iters, [&] {
      mtran::hy_mt3::ops::detail::matmulQ2N8K16RangeArm64(x_m4.data(), xs.data(), xsum2.data(), M, K, w_q2_n8.data(), ws_q2_n8.data(), nullptr, 0, N, out.data(), N, 1.0f, false);
    });
    bench("Q2 N8K16 Dispatch (DotProd/I8MM)", iters, [&] {
      matmulQ2N8K16Range(x_m4.data(), xs.data(), xsum2.data(), M, K, w_q2_n8.data(), ws_q2_n8.data(), nullptr, 0, N, out.data(), N);
    });
    bench("Q2_G16 N8K16 ARMv8.0 NEON", iters, [&] {
      mtran::hy_mt3::ops::detail::matmulQ2G16N8K16RangeArm64(x_m4.data(), xs.data(), nullptr, M, K, w_q2g16_n8.data(), ws_q2g16_n8.data(), nullptr, 0, N, out.data(), N, 1.0f, false);
    });
    bench("Q2_G16 N8K16 Dispatch (DotProd/I8MM)", iters, [&] {
      matmulQ2G16N8K16Range(x_m4.data(), xs.data(), nullptr, M, K, w_q2g16_n8.data(), ws_q2g16_n8.data(), nullptr, 0, N, out.data(), N);
    });
  }

  constexpr std::size_t kv_len = 512, num_q = 4, hd = 128;
  std::vector<float> q(num_q * hd, 0.2f), attn(num_q * hd, 0.0f);
  std::vector<std::uint16_t> kf16(kv_len * hd, 0x3C00), vf16(kv_len * hd, 0x3C00);
  std::vector<std::int8_t> ki8(kv_len * hd, 32), vi8(kv_len * hd, 32);
  std::vector<std::uint16_t> ksc(kv_len, 0x3C00), vsc(kv_len, 0x3C00);
  std::cout << "\n--- Benchmark GQA kv_len=512 num_q=4 hd=128 ---\n";
  bench("GQA F16 ARMv8.0 NEON", 200, [&] {
    mtran::hy_mt3::ops::detail::gqaAttentionGroupF16PrefixArm64(q.data(), kf16.data(), vf16.data(), kv_len, nullptr, nullptr, 0, num_q, 0, hd, 0.088f, attn.data());
  });
  bench("GQA F16 Dispatch (FP16)", 200, [&] {
    gqaAttentionGroupF16Prefix(q.data(), kf16.data(), vf16.data(), kv_len, nullptr, nullptr, 0, num_q, 0, hd, 0.088f, attn.data());
  });
  bench("GQA I8 Dispatch", 200, [&] {
    gqaAttentionGroupI8Prefix(q.data(), ki8.data(), ksc.data(), vi8.data(), vsc.data(), kv_len, nullptr, nullptr, nullptr, nullptr, 0, num_q, 0, hd, 0.088f, attn.data());
  });

  constexpr std::size_t LM_V = 4096, LM_ROWS = 16;
  std::vector<std::uint8_t> lm_q4(LM_V * nb * 32);
  for (auto& b : lm_q4) b = static_cast<std::uint8_t>(bdist(rng));
  std::vector<std::uint16_t> lm_s16(LM_V * nb, mtran::hy_mt3::gpu::fp32ToFp16(0.05f));
  std::vector<float> lm_s32(LM_V * nb, 0.05f);
  std::vector<std::uint8_t> lm_n8;
  std::vector<std::uint16_t> lms_n8;
  packQ4Block64ToN8K8Eo(lm_q4.data(), lm_s16.data(), true, LM_V, K, lm_n8, lms_n8);
  std::vector<float> lm_x(LM_ROWS * K);
  for (float& v : lm_x) v = fdist(rng);
  std::vector<std::int8_t> lm_eo(LM_ROWS * K);
  std::vector<float> lm_xs(LM_ROWS * nb);
  std::vector<std::int32_t> lm_xsum8(LM_ROWS * nb);
  std::vector<const float*> lm_rfp(LM_ROWS);
  std::vector<const std::int8_t*> lm_rq(LM_ROWS);
  std::vector<const float*> lm_rs(LM_ROWS);
  std::vector<const std::int32_t*> lm_rsum(LM_ROWS);
  std::vector<const std::uint64_t*> lm_pen(LM_ROWS, nullptr);
  std::vector<const std::int32_t*> lm_extra(LM_ROWS, nullptr);
  std::vector<std::size_t> lm_extra_cnt(LM_ROWS, 0);
  for (std::size_t m = 0; m < LM_ROWS; ++m) {
    quantizeRowBlock64EvenOdd(lm_x.data() + m * K, K, lm_eo.data() + m * K, lm_xs.data() + m * nb, lm_xsum8.data() + m * nb);
    lm_rfp[m] = lm_x.data() + m * K;
    lm_rq[m] = lm_eo.data() + m * K;
    lm_rs[m] = lm_xs.data() + m * nb;
    lm_rsum[m] = lm_xsum8.data() + m * nb;
  }
  std::vector<std::int32_t> lm_tok(LM_ROWS);
  std::cout << "\n--- Benchmark ShortlistLmHead N8K8 V=4096 K=2048 M=16 ---\n";
  bench("LmHead N8K8 Dispatch (16 rows)", 10, [&] {
    shortlistLmHeadN8K8Quantized(lm_rfp.data(), lm_rq.data(), lm_rs.data(), lm_rsum.data(), lm_pen.data(), lm_extra.data(), lm_extra_cnt.data(), LM_ROWS, lm_q4.data(), lm_s32.data(), lm_n8.data(), lms_n8.data(), K, LM_V, nullptr, 0, 1.0f, lm_tok.data());
  });
#endif
}

}  // namespace

int main(int argc, char** argv) {
  std::cout << "llmBackend = " << llmBackend() << "\n";
  testRopeQkNorm();
  testSwiGLU();
  testShortlistLmHeadQ4();
  testMmapMoe(4);
  testMmapMoe(3);
  testMmapMoe(2);
  testMmapMoeFlags3(4);
  testMmapMoeFlags3(3);
  testMmapMoeFlags3(2);
  testQuantizedMatmulAndGqaF16();
  testN8K8MatmulAndRouter();
  testN8K8ShortlistLmHead();
  testGqaPrefixAndFusedOps();
  testQ3AndN16Kernels();
  testSkipRmsMod4AndInt8Kv();
  testHwHelpersAndQ3AndInt8Kv();
  testQ2G16Kernels();
  std::cout << "ALL LLM OPS TESTS PASSED\n";
  maybeRunMicrobench();
  maybeRunQ2G16Bench();
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) runArm64Benchmarks();
  }
  return 0;
}
