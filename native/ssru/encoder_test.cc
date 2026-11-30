#include "encoder.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct ModelData {
  std::vector<std::vector<float>> storage;
  std::vector<std::vector<std::int8_t>> i8_storage;
  std::vector<mtran::ssru::NamedTensor> weights;
  std::vector<mtran::ssru::NamedInt8Tensor> i8_weights;

  void addFp(const std::string& name, std::vector<std::int64_t> shape,
             float value = 0.0f, float diag = 0.0f) {
    std::size_t n = 1;
    for (auto d : shape) n *= static_cast<std::size_t>(d);
    storage.emplace_back(n, value);
    if (diag != 0.0f && shape.size() == 2 && shape[0] == shape[1]) {
      const auto cols = static_cast<std::size_t>(shape[1]);
      for (std::size_t i = 0; i < cols; ++i) storage.back()[i * cols + i] = diag;
    }
    weights.push_back({name, {storage.back().data(), n, std::move(shape)}});
  }

  void addInt8(const std::string& name, std::vector<std::int64_t> shape,
               float scale, std::int8_t fill = 0) {
    std::size_t n = 1;
    for (auto d : shape) n *= static_cast<std::size_t>(d);
    i8_storage.emplace_back(n, fill);
    i8_weights.push_back({name, {i8_storage.back().data(), n, std::move(shape), scale}});
  }

  void addNorm(const std::string& prefix, std::size_t dim) {
    addFp(prefix + "_scale", {1, static_cast<std::int64_t>(dim)}, 1.0f);
    addFp(prefix + "_bias", {1, static_cast<std::int64_t>(dim)}, 0.0f);
  }
};

ModelData makeFixture(std::size_t dim, std::size_t heads, std::size_t enc_depth,
                      std::size_t dec_depth, std::size_t ffn_depth, bool use_int8) {
  ModelData m;
  const auto d = static_cast<std::int64_t>(dim);
  const auto w_ffn = static_cast<std::int64_t>(dim * 2);
  const std::int64_t vocab = 16;

  if (use_int8) {
    m.addInt8("encoder_Wemb", {vocab, d}, 0.01f, 3);
    m.addInt8("decoder_Wemb", {vocab, d}, 0.01f, 3);
    m.i8_storage[0][2 * dim] = 50;
    m.i8_storage[1][2 * dim] = 50;
  } else {
    m.addFp("Wemb", {vocab, d}, 0.02f);
    m.storage[0][2 * dim] = 0.5f;
  }

  m.addFp("decoder_ff_logit_out_b", {1, vocab}, -10.0f);
  m.storage.back()[2] = 0.0f;
  m.storage.back()[3] = 0.0f;

  auto add_mat = [&](const std::string& name, std::int64_t r, std::int64_t c, float diag = 0.0f) {
    if (use_int8) {
      m.addInt8(name, {r, c}, 0.005f, 1);
      if (diag != 0.0f && r == c) {
        const auto cols = static_cast<std::size_t>(c);
        for (std::size_t i = 0; i < cols; ++i) m.i8_storage.back()[i * cols + i] = 40;
      }
    } else {
      m.addFp(name, {r, c}, 0.0f, diag);
    }
  };

  for (std::size_t l = 1; l <= enc_depth; ++l) {
    const std::string p = "encoder_l" + std::to_string(l);
    for (const char* suffix : {"q", "k", "v", "o"}) {
      add_mat(p + "_self_W" + suffix, d, d, 0.25f);
      m.addFp(p + "_self_b" + suffix, {1, d}, 0.0f);
    }
    m.addNorm(p + "_self_Wo_ln", dim);
    for (std::size_t j = 1; j <= ffn_depth; ++j) {
      const auto in_d = j == 1 ? d : w_ffn;
      const auto out_d = j == ffn_depth ? d : w_ffn;
      add_mat(p + "_ffn_W" + std::to_string(j), in_d, out_d, in_d == out_d ? 0.1f : 0.0f);
      m.addFp(p + "_ffn_b" + std::to_string(j), {1, out_d}, 0.0f);
    }
    m.addNorm(p + "_ffn_ffn_ln", dim);
  }

  for (std::size_t l = 1; l <= dec_depth; ++l) {
    const std::string p = "decoder_l" + std::to_string(l);
    add_mat(p + "_rnn_Wf", d, d, 0.2f);
    m.addFp(p + "_rnn_bf", {1, d}, 0.0f);
    add_mat(p + "_rnn_W", d, d, 0.2f);
    m.addNorm(p + "_rnn_ffn_ln", dim);

    for (const char* suffix : {"q", "k", "v", "o"}) {
      add_mat(p + "_context_W" + suffix, d, d, 0.25f);
      m.addFp(p + "_context_b" + suffix, {1, d}, 0.0f);
    }
    m.addNorm(p + "_context_Wo_ln", dim);

    for (std::size_t j = 1; j <= ffn_depth; ++j) {
      const auto in_d = j == 1 ? d : w_ffn;
      const auto out_d = j == ffn_depth ? d : w_ffn;
      add_mat(p + "_ffn_W" + std::to_string(j), in_d, out_d, 0.0f);
      m.addFp(p + "_ffn_b" + std::to_string(j), {1, out_d}, 0.0f);
    }
    m.addNorm(p + "_ffn_ffn_ln", dim);
  }

  (void)heads;
  return m;
}

template <class Fn>
void expectInvalid(Fn&& fn) {
  bool threw = false;
  try {
    fn();
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  assert(threw);
}

void testEncodeAndDecode(std::size_t dim, bool use_int8) {
  const mtran::ssru::EncoderConfig ecfg{dim, 2, 1, 2, 2};
  const mtran::ssru::Config dcfg{dim, 2, 2, 2};
  auto m = makeFixture(dim, 2, 1, 2, 2, use_int8);
  mtran::ssru::Encoder encoder(ecfg, m.weights, m.i8_weights);
  mtran::ssru::Decoder decoder(dcfg, m.weights, m.i8_weights);

  if (dim >= 32 && dim % 32 == 0) {
#ifdef MTRAN_SSRU_PACKED
    assert(encoder.has_native_fast());
    assert(decoder.has_native_fast());
#endif
  } else {
    assert(!encoder.has_native_fast());
  }

  mtran::ssru::EncodedBatch batch;
  encoder.encodeBatch(nullptr, nullptr, 0, batch, 2);
  assert(batch.batch_size() == 0);

  const std::vector<std::int64_t> s0{1, 2};
  const std::vector<std::int64_t> s1{3, 4, 2};
  const std::int64_t* inputs[2] = {s0.data(), s1.data()};
  const std::size_t lens[2] = {s0.size(), s1.size()};
  encoder.encodeBatch(inputs, lens, 2, batch, 2);

  assert(batch.batch_size() == 2);
  assert(batch.dec_depth() == 2);
  assert(batch.heads() == 2);
  assert(batch.head_dim() == dim / 2);
  assert(batch.lengths()[0] == 2 && batch.lengths()[1] == 3);

  for (std::size_t l = 0; l < 2; ++l) {
    const auto kv0 = batch.key_view(0, l);
    const auto vv1 = batch.value_view(1, l);
    assert(kv0.size == 2 * dim);
    assert(vv1.size == 3 * dim);
    for (std::size_t i = 0; i < kv0.size; ++i) assert(std::isfinite(kv0.data[i]));
    for (std::size_t i = 0; i < vv1.size; ++i) assert(std::isfinite(vv1.data[i]));
  }

  std::vector<mtran::ssru::Request> reqs;
  batch.populate_requests(reqs);
  assert(reqs.size() == 2);
  const std::vector<std::int64_t> cands{1, 2, 3};
  for (auto& r : reqs) {
    r.eos_id = 2;
    r.candidate_ids = cands.data();
    r.candidate_count = cands.size();
  }
  mtran::ssru::BatchWorkspace ws;
  decoder.decodeBatch(reqs.data(), reqs.size(), ws, 2, 4);
  assert(ws.results().size() == 2);
  assert(!ws.results()[0].tokens.empty());
  assert(!ws.results()[1].tokens.empty());

  // Error recovery: invalid token resets EncodedBatch cleanly without poisoning reuse.
  const std::vector<std::int64_t> bad{99};
  const std::int64_t* bad_inputs[1] = {bad.data()};
  const std::size_t bad_lens[1] = {bad.size()};
  expectInvalid([&] { encoder.encodeBatch(bad_inputs, bad_lens, 1, batch, 1); });
  assert(batch.batch_size() == 0);
  encoder.encodeBatch(inputs, lens, 2, batch, 1);
  assert(batch.batch_size() == 2);
}

}  // namespace

int main() {
  testEncodeAndDecode(4, false);
  testEncodeAndDecode(4, true);
  testEncodeAndDecode(32, false);
  testEncodeAndDecode(32, true);
  std::cout << "PASS: encoder_test (scalar & packed, FP32 & INT8, ragged batch, error recovery)\n";
  return 0;
}
