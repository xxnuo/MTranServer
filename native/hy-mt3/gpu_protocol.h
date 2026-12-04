#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <list>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace mtran::hy_mt3::gpu {

struct ArchConfig {
  std::string arch = "hunyuan-dense";
  std::string modelType = "hunyuan_v1_dense";
  int vocabSize = 0;
  int hiddenSize = 0;
  int intermediateSize = 0;
  int numHiddenLayers = 0;
  int numAttentionHeads = 0;
  int numKeyValueHeads = 0;
  int headDim = 128;
  float rmsNormEps = 1e-5f;
  float ropeTheta = 10000.0f;
  int maxPositionEmbeddings = 2048;
  bool tieWordEmbeddings = true;
  int bosTokenId = 0;
  int eosTokenId = 2;
  int numExperts = 0;
  int numExpertsPerTok = 0;
  int moeIntermediateSize = 0;
  int sharedExpertIntermediateSize = 0;
  int firstMoeLayer = 0;
  float routerScalingFactor = 1.0f;
  int numSharedExperts = 0;
  float recommendedRepetitionPenalty = 1.0f;
  bool qkNormBeforeRope = false;
};

inline float fp16ToFp32(std::uint16_t h) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1Fu;
  const std::uint32_t mant = h & 0x03FFu;
  std::uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      std::uint32_t m = mant;
      std::uint32_t e = 127 - 15 + 1;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      bits = sign | (e << 23) | (m << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

inline std::uint16_t fp32ToFp16(float f) noexcept {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  const std::uint32_t sign = (bits >> 16) & 0x8000u;
  const std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
  const std::uint32_t mant = bits & 0x007FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<std::uint16_t>(sign);
    const std::uint32_t m = (mant | 0x00800000u) >> static_cast<std::uint32_t>(1 - exp);
    return static_cast<std::uint16_t>(sign | ((m + 0x00001000u) >> 13));
  }
  if (exp >= 31) {
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<std::uint16_t>(sign | 0x7E00u);
    return static_cast<std::uint16_t>(sign | 0x7C00u);
  }
  const std::uint32_t rounded = ((static_cast<std::uint32_t>(exp) << 23) | mant) + 0x00001000u;
  const std::uint32_t r_exp = (rounded >> 23) & 0xFFu;
  if (r_exp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00u);
  return static_cast<std::uint16_t>(sign | (r_exp << 10) | ((rounded >> 13) & 0x03FFu));
}

inline bool isMoeArch(const std::string& arch) noexcept {
  return arch == "hunyuan-moe" || arch == "hy_v3";
}

struct TensorSlice {
  std::uint64_t offset = 0;
  std::uint64_t length = 0;
  std::vector<int64_t> dims;
  std::string dtype;
  int bits = 0;
  std::string qformat;
};

struct Manifest {
  int schema = 1;
  std::string variant;
  std::string arch = "hunyuan-dense";
  ArchConfig config;
  std::unordered_map<std::string, TensorSlice> tensors;
};

namespace json_detail {

struct Parser {
  const std::string& s;
  std::size_t pos = 0;

  void skipWs() {
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
  }

  char peek() {
    skipWs();
    if (pos >= s.size()) throw std::runtime_error("Unexpected end of JSON");
    return s[pos];
  }

  void expect(char c) {
    if (peek() != c) throw std::runtime_error(std::string("Expected '") + c + "' in manifest.json");
    ++pos;
  }

  std::string parseString() {
    expect('"');
    std::string out;
    while (pos < s.size()) {
      char c = s[pos++];
      if (c == '"') return out;
      if (c == '\\') {
        if (pos >= s.size()) throw std::runtime_error("Invalid JSON escape");
        char e = s[pos++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            if (pos + 4 > s.size()) throw std::runtime_error("Invalid unicode escape");
            unsigned cp = std::stoul(s.substr(pos, 4), nullptr, 16);
            pos += 4;
            if (cp < 0x80) out.push_back(static_cast<char>(cp));
            else if (cp < 0x800) {
              out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
              out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else {
              out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
              out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
              out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
            break;
          }
          default: out.push_back(e); break;
        }
      } else {
        out.push_back(c);
      }
    }
    throw std::runtime_error("Unterminated JSON string");
  }

  double parseNumber() {
    skipWs();
    std::size_t start = pos;
    if (pos < s.size() && s[pos] == '-') ++pos;
    while (pos < s.size() && (std::isdigit(static_cast<unsigned char>(s[pos])) ||
           s[pos] == '.' || s[pos] == 'e' || s[pos] == 'E' || s[pos] == '+' || s[pos] == '-')) {
      ++pos;
    }
    if (pos == start) throw std::runtime_error("Expected JSON number");
    return std::stod(s.substr(start, pos - start));
  }

  bool parseBool() {
    skipWs();
    if (s.compare(pos, 4, "true") == 0) { pos += 4; return true; }
    if (s.compare(pos, 5, "false") == 0) { pos += 5; return false; }
    throw std::runtime_error("Expected JSON boolean");
  }

  void skipValue() {
    char c = peek();
    if (c == '"') { (void)parseString(); return; }
    if (c == '{') {
      ++pos;
      if (peek() == '}') { ++pos; return; }
      while (true) {
        (void)parseString();
        expect(':');
        skipValue();
        if (peek() == ',') { ++pos; continue; }
        expect('}');
        return;
      }
    }
    if (c == '[') {
      ++pos;
      if (peek() == ']') { ++pos; return; }
      while (true) {
        skipValue();
        if (peek() == ',') { ++pos; continue; }
        expect(']');
        return;
      }
    }
    if (c == 't' || c == 'f') { (void)parseBool(); return; }
    if (c == 'n') {
      if (s.compare(pos, 4, "null") == 0) { pos += 4; return; }
      throw std::runtime_error("Invalid JSON literal");
    }
    (void)parseNumber();
  }

  std::vector<int64_t> parseIntArray() {
    std::vector<int64_t> out;
    expect('[');
    if (peek() == ']') { ++pos; return out; }
    while (true) {
      out.push_back(static_cast<int64_t>(parseNumber()));
      if (peek() == ',') { ++pos; continue; }
      expect(']');
      return out;
    }
  }

  TensorSlice parseTensorSlice() {
    TensorSlice ts;
    expect('{');
    if (peek() == '}') { ++pos; return ts; }
    while (true) {
      std::string k = parseString();
      expect(':');
      if (k == "offset") ts.offset = static_cast<std::uint64_t>(parseNumber());
      else if (k == "length") ts.length = static_cast<std::uint64_t>(parseNumber());
      else if (k == "dims") ts.dims = parseIntArray();
      else if (k == "dtype") ts.dtype = parseString();
      else if (k == "bits") ts.bits = static_cast<int>(parseNumber());
      else if (k == "qformat") ts.qformat = parseString();
      else skipValue();
      if (peek() == ',') { ++pos; continue; }
      expect('}');
      return ts;
    }
  }

  void parseConfig(ArchConfig& cfg, bool& saw_qk_norm_before_rope) {
    expect('{');
    if (peek() == '}') { ++pos; return; }
    while (true) {
      std::string k = parseString();
      expect(':');
      if (k == "arch") cfg.arch = parseString();
      else if (k == "modelType") cfg.modelType = parseString();
      else if (k == "vocabSize") cfg.vocabSize = static_cast<int>(parseNumber());
      else if (k == "hiddenSize") cfg.hiddenSize = static_cast<int>(parseNumber());
      else if (k == "intermediateSize") cfg.intermediateSize = static_cast<int>(parseNumber());
      else if (k == "numHiddenLayers") cfg.numHiddenLayers = static_cast<int>(parseNumber());
      else if (k == "numAttentionHeads") cfg.numAttentionHeads = static_cast<int>(parseNumber());
      else if (k == "numKeyValueHeads") cfg.numKeyValueHeads = static_cast<int>(parseNumber());
      else if (k == "headDim") cfg.headDim = static_cast<int>(parseNumber());
      else if (k == "rmsNormEps") cfg.rmsNormEps = static_cast<float>(parseNumber());
      else if (k == "ropeTheta") cfg.ropeTheta = static_cast<float>(parseNumber());
      else if (k == "maxPositionEmbeddings") cfg.maxPositionEmbeddings = static_cast<int>(parseNumber());
      else if (k == "tieWordEmbeddings") cfg.tieWordEmbeddings = parseBool();
      else if (k == "bosTokenId") cfg.bosTokenId = static_cast<int>(parseNumber());
      else if (k == "eosTokenId") cfg.eosTokenId = static_cast<int>(parseNumber());
      else if (k == "numExperts") cfg.numExperts = static_cast<int>(parseNumber());
      else if (k == "numExpertsPerTok") cfg.numExpertsPerTok = static_cast<int>(parseNumber());
      else if (k == "moeIntermediateSize") cfg.moeIntermediateSize = static_cast<int>(parseNumber());
      else if (k == "sharedExpertIntermediateSize") cfg.sharedExpertIntermediateSize = static_cast<int>(parseNumber());
      else if (k == "firstMoeLayer") cfg.firstMoeLayer = static_cast<int>(parseNumber());
      else if (k == "routerScalingFactor") cfg.routerScalingFactor = static_cast<float>(parseNumber());
      else if (k == "numSharedExperts") cfg.numSharedExperts = static_cast<int>(parseNumber());
      else if (k == "recommendedRepetitionPenalty") cfg.recommendedRepetitionPenalty = static_cast<float>(parseNumber());
      else if (k == "qkNormBeforeRope") { cfg.qkNormBeforeRope = parseBool(); saw_qk_norm_before_rope = true; }
      else skipValue();
      if (peek() == ',') { ++pos; continue; }
      expect('}');
      return;
    }
  }

  void parseTensors(std::unordered_map<std::string, TensorSlice>& tensors) {
    expect('{');
    if (peek() == '}') { ++pos; return; }
    while (true) {
      std::string name = parseString();
      expect(':');
      tensors[name] = parseTensorSlice();
      if (peek() == ',') { ++pos; continue; }
      expect('}');
      return;
    }
  }

  Manifest parseManifest() {
    Manifest m;
    bool saw_qk_norm_before_rope = false;
    expect('{');
    if (peek() == '}') { ++pos; return m; }
    while (true) {
      std::string k = parseString();
      expect(':');
      if (k == "schema") m.schema = static_cast<int>(parseNumber());
      else if (k == "variant") m.variant = parseString();
      else if (k == "arch") m.arch = parseString();
      else if (k == "config") parseConfig(m.config, saw_qk_norm_before_rope);
      else if (k == "tensors") parseTensors(m.tensors);
      else skipValue();
      if (peek() == ',') { ++pos; continue; }
      expect('}');
      if (!saw_qk_norm_before_rope && (isMoeArch(m.config.arch) || isMoeArch(m.arch))) {
        m.config.qkNormBeforeRope = true;
      }
      return m;
    }
  }
};

}  // namespace json_detail

inline std::string resolveModelDir(const std::string& modelPath) {
  if (modelPath.empty()) return ".";
  std::string norm = modelPath;
  while (norm.size() > 1 && (norm.back() == '/' || norm.back() == '\\')) norm.pop_back();
  auto endsWith = [&](const std::string& suf) {
    return norm.size() >= suf.size() &&
           norm.compare(norm.size() - suf.size(), suf.size(), suf) == 0;
  };
  if (endsWith(".onnx") || endsWith("manifest.json")) {
    const std::size_t slash = norm.find_last_of("/\\");
    if (slash == std::string::npos) return ".";
    if (slash == 0) return "/";
    return norm.substr(0, slash);
  }
  return norm;
}

inline Manifest loadManifest(const std::string& dir) {
  const std::string resolved = resolveModelDir(dir);
  const std::string path = resolved + "/manifest.json";
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) throw std::runtime_error("Cannot open manifest.json in " + resolved);
  std::ostringstream ss;
  ss << ifs.rdbuf();
  const std::string text = ss.str();
  json_detail::Parser p{text, 0};
  return p.parseManifest();
}

class MappedDataFile {
 public:
  MappedDataFile() = default;
  ~MappedDataFile() { close(); }
  MappedDataFile(const MappedDataFile&) = delete;
  MappedDataFile& operator=(const MappedDataFile&) = delete;

  void open(const std::string& path) {
    close();
#ifdef _WIN32
    HANDLE fh = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fh == INVALID_HANDLE_VALUE) throw std::runtime_error("Cannot open " + path);
    fh_ = fh;
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(fh, &sz) || sz.QuadPart <= 0) throw std::runtime_error("Invalid size for " + path);
    size_ = static_cast<std::size_t>(sz.QuadPart);
    HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mh) throw std::runtime_error("CreateFileMapping failed for " + path);
    mh_ = mh;
    void* view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (!view) throw std::runtime_error("MapViewOfFile failed for " + path);
    data_ = static_cast<const std::uint8_t*>(view);
#else
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("Cannot open " + path);
    struct stat st{};
    if (fstat(fd_, &st) != 0 || st.st_size <= 0) throw std::runtime_error("Invalid size for " + path);
    size_ = static_cast<std::size_t>(st.st_size);
    void* view = mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
    if (view == MAP_FAILED) throw std::runtime_error("mmap failed for " + path);
#ifdef MADV_HUGEPAGE
    (void)madvise(view, size_, MADV_HUGEPAGE);
#endif
    data_ = static_cast<const std::uint8_t*>(view);
#endif
  }

  void close() noexcept {
#ifdef _WIN32
    if (data_) { UnmapViewOfFile(data_); data_ = nullptr; }
    if (mh_) { CloseHandle(static_cast<HANDLE>(mh_)); mh_ = nullptr; }
    if (fh_) { CloseHandle(static_cast<HANDLE>(fh_)); fh_ = nullptr; }
#else
    if (data_ && data_ != MAP_FAILED) { munmap(const_cast<std::uint8_t*>(data_), size_); data_ = nullptr; }
    if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
    size_ = 0;
  }

  const std::uint8_t* data() const noexcept { return data_; }
  std::size_t size() const noexcept { return size_; }

  const std::uint8_t* slicePtr(const TensorSlice& ts, const std::string& name) const {
    if (ts.offset > size_ || ts.length > size_ - ts.offset) {
      throw std::runtime_error("Tensor slice out of bounds in model.onnx.data: " + name);
    }
    return data_ + ts.offset;
  }

 private:
  const std::uint8_t* data_ = nullptr;
  std::size_t size_ = 0;
#ifdef _WIN32
  void* fh_ = nullptr;
  void* mh_ = nullptr;
#else
  int fd_ = -1;
#endif
};

// --- Binary Framing Protocol (matches GpuWorkerClient in src/hy-mt3/engine.ts) ---

inline bool readExactFd(int fd, void* dst, std::size_t n) {
  auto* p = static_cast<std::uint8_t*>(dst);
  std::size_t got = 0;
  while (got < n) {
#ifdef _WIN32
    int r = _read(fd, p + got, static_cast<unsigned>(n - got));
#else
    ssize_t r = ::read(fd, p + got, n - got);
#endif
    if (r <= 0) return false;
    got += static_cast<std::size_t>(r);
  }
  return true;
}

inline void writeExactFd(int fd, const void* src, std::size_t n) {
  const auto* p = static_cast<const std::uint8_t*>(src);
  std::size_t sent = 0;
  while (sent < n) {
#ifdef _WIN32
    int w = _write(fd, p + sent, static_cast<unsigned>(n - sent));
#else
    ssize_t w = ::write(fd, p + sent, n - sent);
#endif
    if (w <= 0) throw std::runtime_error("Broken stdout pipe");
    sent += static_cast<std::size_t>(w);
  }
}

inline void initBinaryStdio() {
#ifdef _WIN32
  _setmode(_fileno(stdin), _O_BINARY);
  _setmode(_fileno(stdout), _O_BINARY);
#endif
}

inline void sendStartupStatus(std::uint32_t status, const std::string& msg) {
  std::uint32_t hdr[2] = {status, static_cast<std::uint32_t>(msg.size())};
  writeExactFd(1, hdr, sizeof(hdr));
  if (!msg.empty()) writeExactFd(1, msg.data(), msg.size());
}

struct FrameRequest {
  std::uint32_t cmd = 0;
  std::vector<std::int32_t> prefixIds;
  std::vector<std::int32_t> suffixIds;
  std::vector<std::int32_t> shortlistIds;
  std::vector<std::int32_t> draftIds;
  std::vector<std::int32_t> stopIds;
  std::int32_t eosTokenId = 2;
  std::uint32_t maxNewTokens = 1024;
  float repetitionPenalty = 1.0f;
  bool ngramSpeculative = true;
  std::uint32_t specDraftLen = 8;
  float specJudgeMargin = 0.0f;
  float moeTopKThreshold = 1.0f;
  std::uint32_t moeMinTopK = 2;
  bool oneShotDraftPrefill = true;
  float specJudgeStrictMargin = 0.0f;
  float specJudgeUncertainMargin = 0.0f;
  bool specFullPassAccept = false;
  bool returnProbStats = false;
};

struct BatchFrameItem {
  std::vector<std::int32_t> prefixIds;
  std::vector<std::int32_t> suffixIds;
  std::vector<std::int32_t> shortlistIds;
  std::vector<std::int32_t> draftIds;
  std::uint32_t maxNewTokens = 1024;
};

struct BatchFrameRequest {
  std::vector<std::int32_t> sharedPrefixIds;
  std::vector<std::int32_t> shortlistIds;
  std::vector<std::int32_t> stopIds;
  std::int32_t eosTokenId = 2;
  float repetitionPenalty = 1.0f;
  bool ngramSpeculative = true;
  std::uint32_t specDraftLen = 8;
  float specJudgeMargin = 0.0f;
  float moeTopKThreshold = 1.0f;
  std::uint32_t moeMinTopK = 2;
  bool oneShotDraftPrefill = true;
  float specJudgeStrictMargin = 0.0f;
  float specJudgeUncertainMargin = 0.0f;
  bool specFullPassAccept = false;
  bool returnProbStats = false;
  std::vector<BatchFrameItem> items;
};

inline void readFrameIntVec(std::vector<std::int32_t>& out) {
  std::uint32_t len = 0;
  if (!readExactFd(0, &len, sizeof(len))) throw std::runtime_error("Unexpected EOF reading vector len");
  if (len > 1000000u) throw std::runtime_error("Vector length exceeds limit");
  out.resize(len);
  if (len > 0 && !readExactFd(0, out.data(), static_cast<std::size_t>(len) * sizeof(std::int32_t))) {
    throw std::runtime_error("Unexpected EOF reading vector payload");
  }
}

inline void readExtendedScalarTrailer(
    float& specJudgeMargin,
    float& moeTopKThreshold,
    std::uint32_t& moeMinTopK,
    bool& oneShotDraftPrefill) {
  std::uint32_t extFlags = 0;
  if (!readExactFd(0, &specJudgeMargin, sizeof(specJudgeMargin)) ||
      !readExactFd(0, &moeTopKThreshold, sizeof(moeTopKThreshold)) ||
      !readExactFd(0, &moeMinTopK, sizeof(moeMinTopK)) ||
      !readExactFd(0, &extFlags, sizeof(extFlags))) {
    throw std::runtime_error("Unexpected EOF reading extended request trailer");
  }
  oneShotDraftPrefill = (extFlags & 1u) != 0;
}

inline void readExtendedSpecTrailer(
    float& strictMargin,
    float& uncertainMargin,
    bool& fullPassAccept) {
  std::uint32_t extFlags2 = 0;
  if (!readExactFd(0, &strictMargin, sizeof(strictMargin)) ||
      !readExactFd(0, &uncertainMargin, sizeof(uncertainMargin)) ||
      !readExactFd(0, &extFlags2, sizeof(extFlags2))) {
    throw std::runtime_error("Unexpected EOF reading extended spec trailer");
  }
  fullPassAccept = (extFlags2 & 1u) != 0;
}

inline void resolveSpecAdaptiveEnv(
    float& strictMargin,
    float& uncertainMargin,
    bool& fullPassAccept) noexcept {
  auto readEnvF = [](const char* name, float cur) noexcept -> float {
    if (cur > 0.0f) return cur;
    const char* raw = std::getenv(name);
    if (!raw || !raw[0]) return cur;
    char* end = nullptr;
    const float v = std::strtof(raw, &end);
    return (end != raw && std::isfinite(v) && v >= 0.0f) ? v : cur;
  };
  strictMargin = readEnvF("MTRAN_LLM_SPEC_STRICT_MARGIN", strictMargin);
  uncertainMargin = readEnvF("MTRAN_LLM_SPEC_UNCERTAIN_MARGIN", uncertainMargin);
  if (!fullPassAccept) {
    const char* raw = std::getenv("MTRAN_LLM_SPEC_FULL_PASS");
    if (raw && (raw[0] == '1' || raw[0] == 't' || raw[0] == 'T' || raw[0] == 'y' || raw[0] == 'Y')) {
      fullPassAccept = true;
    }
  }
}

inline void readSingleFrameBody(FrameRequest& req) {
  readFrameIntVec(req.prefixIds);
  readFrameIntVec(req.suffixIds);
  readFrameIntVec(req.shortlistIds);
  readFrameIntVec(req.draftIds);
  readFrameIntVec(req.stopIds);

  std::uint32_t flags = 0;
  if (!readExactFd(0, &req.eosTokenId, sizeof(req.eosTokenId)) ||
      !readExactFd(0, &req.maxNewTokens, sizeof(req.maxNewTokens)) ||
      !readExactFd(0, &req.repetitionPenalty, sizeof(req.repetitionPenalty)) ||
      !readExactFd(0, &flags, sizeof(flags))) {
    throw std::runtime_error("Unexpected EOF reading request scalars");
  }
  req.ngramSpeculative = (flags & 1u) != 0;
  const std::uint32_t k = (flags >> 8) & 0xFFu;
  req.specDraftLen = (flags & 4u) != 0
      ? std::min<std::uint32_t>(k, 64u)
      : (k > 0 ? std::min<std::uint32_t>(k, 64u) : 8u);
  req.specJudgeMargin = 0.0f;
  req.moeTopKThreshold = 1.0f;
  req.moeMinTopK = 2;
  req.oneShotDraftPrefill = true;
  req.specJudgeStrictMargin = 0.0f;
  req.specJudgeUncertainMargin = 0.0f;
  req.specFullPassAccept = false;
  req.returnProbStats = (flags & 32u) != 0;
  if ((flags & 2u) != 0) {
    readExtendedScalarTrailer(req.specJudgeMargin, req.moeTopKThreshold, req.moeMinTopK, req.oneShotDraftPrefill);
  }
  if ((flags & 16u) != 0) {
    readExtendedSpecTrailer(req.specJudgeStrictMargin, req.specJudgeUncertainMargin, req.specFullPassAccept);
  }
}

inline void readBatchFrameBody(BatchFrameRequest& req) {
  std::uint32_t batchSize = 0;
  if (!readExactFd(0, &batchSize, sizeof(batchSize))) {
    throw std::runtime_error("Unexpected EOF reading batchSize");
  }
  if (batchSize == 0 || batchSize > 256u) {
    throw std::runtime_error("Batch size out of range (1..256)");
  }
  readFrameIntVec(req.sharedPrefixIds);
  readFrameIntVec(req.shortlistIds);
  readFrameIntVec(req.stopIds);

  std::uint32_t flags = 0;
  if (!readExactFd(0, &req.eosTokenId, sizeof(req.eosTokenId)) ||
      !readExactFd(0, &req.repetitionPenalty, sizeof(req.repetitionPenalty)) ||
      !readExactFd(0, &flags, sizeof(flags))) {
    throw std::runtime_error("Unexpected EOF reading batch request scalars");
  }
  req.ngramSpeculative = (flags & 1u) != 0;
  const std::uint32_t k = (flags >> 8) & 0xFFu;
  req.specDraftLen = (flags & 4u) != 0
      ? std::min<std::uint32_t>(k, 64u)
      : (k > 0 ? std::min<std::uint32_t>(k, 64u) : 8u);
  req.specJudgeMargin = 0.0f;
  req.moeTopKThreshold = 1.0f;
  req.moeMinTopK = 2;
  req.oneShotDraftPrefill = true;
  req.specJudgeStrictMargin = 0.0f;
  req.specJudgeUncertainMargin = 0.0f;
  req.specFullPassAccept = false;
  req.returnProbStats = (flags & 32u) != 0;

  req.items.resize(batchSize);
  const bool hasPerItemMeta = (flags & 8u) != 0;
  for (std::uint32_t i = 0; i < batchSize; ++i) {
    readFrameIntVec(req.items[i].suffixIds);
    readFrameIntVec(req.items[i].draftIds);
    if (!readExactFd(0, &req.items[i].maxNewTokens, sizeof(req.items[i].maxNewTokens))) {
      throw std::runtime_error("Unexpected EOF reading batch item maxNewTokens");
    }
    if (hasPerItemMeta) {
      readFrameIntVec(req.items[i].prefixIds);
      readFrameIntVec(req.items[i].shortlistIds);
    } else {
      req.items[i].prefixIds.clear();
      req.items[i].shortlistIds.clear();
    }
  }
  if ((flags & 2u) != 0) {
    readExtendedScalarTrailer(req.specJudgeMargin, req.moeTopKThreshold, req.moeMinTopK, req.oneShotDraftPrefill);
  }
  if ((flags & 16u) != 0) {
    readExtendedSpecTrailer(req.specJudgeStrictMargin, req.specJudgeUncertainMargin, req.specFullPassAccept);
  }
}

inline bool readFrameRequest(FrameRequest& req) {
  if (!readExactFd(0, &req.cmd, sizeof(req.cmd))) return false;
  if (req.cmd == 2) return true;  // shutdown
  if (req.cmd != 1) throw std::runtime_error("Unknown command id");
  readSingleFrameBody(req);
  return true;
}

inline bool readAnyFrameRequest(std::uint32_t& cmd, FrameRequest& single, BatchFrameRequest& batch) {
  if (!readExactFd(0, &cmd, sizeof(cmd))) return false;
  if (cmd == 2) return true;  // shutdown
  if (cmd == 1) {
    single.cmd = 1;
    readSingleFrameBody(single);
    return true;
  }
  if (cmd == 3) {
    readBatchFrameBody(batch);
    return true;
  }
  throw std::runtime_error("Unknown command id");
}

inline void sendFrameOk(
    const std::vector<std::int32_t>& tokens,
    bool prefixHit,
    std::uint32_t forwardCalls,
    std::uint32_t acceptedDraftTokens,
    float prefillMs,
    float decodeMs,
    bool sendProbStats = false,
    float minMaxProb = 1.0f,
    float meanMaxProb = 0.0f) {
  std::uint32_t status = 0;
  std::uint32_t outLen = static_cast<std::uint32_t>(tokens.size());
  writeExactFd(1, &status, sizeof(status));
  writeExactFd(1, &outLen, sizeof(outLen));
  if (!tokens.empty()) writeExactFd(1, tokens.data(), tokens.size() * sizeof(std::int32_t));
  std::uint32_t ph = prefixHit ? 1u : 0u;
  writeExactFd(1, &ph, sizeof(ph));
  writeExactFd(1, &forwardCalls, sizeof(forwardCalls));
  writeExactFd(1, &acceptedDraftTokens, sizeof(acceptedDraftTokens));
  writeExactFd(1, &prefillMs, sizeof(prefillMs));
  writeExactFd(1, &decodeMs, sizeof(decodeMs));
  if (sendProbStats) {
    writeExactFd(1, &minMaxProb, sizeof(minMaxProb));
    writeExactFd(1, &meanMaxProb, sizeof(meanMaxProb));
  }
}

inline void sendBatchFrameOk(
    const std::vector<std::vector<std::int32_t>>& batchTokens,
    bool prefixHit,
    std::uint32_t forwardCalls,
    std::uint32_t acceptedDraftTokens,
    float prefillMs,
    float decodeMs,
    bool sendProbStats = false,
    const float* itemMinMaxProbs = nullptr,
    const float* itemMeanMaxProbs = nullptr) {
  std::uint32_t status = 0;
  std::uint32_t batchSize = static_cast<std::uint32_t>(batchTokens.size());
  writeExactFd(1, &status, sizeof(status));
  writeExactFd(1, &batchSize, sizeof(batchSize));
  for (const auto& tokens : batchTokens) {
    std::uint32_t outLen = static_cast<std::uint32_t>(tokens.size());
    writeExactFd(1, &outLen, sizeof(outLen));
    if (!tokens.empty()) writeExactFd(1, tokens.data(), tokens.size() * sizeof(std::int32_t));
  }
  std::uint32_t ph = prefixHit ? 1u : 0u;
  writeExactFd(1, &ph, sizeof(ph));
  writeExactFd(1, &forwardCalls, sizeof(forwardCalls));
  writeExactFd(1, &acceptedDraftTokens, sizeof(acceptedDraftTokens));
  writeExactFd(1, &prefillMs, sizeof(prefillMs));
  writeExactFd(1, &decodeMs, sizeof(decodeMs));
  if (sendProbStats) {
    for (std::size_t i = 0; i < batchTokens.size(); ++i) {
      const float mn = itemMinMaxProbs ? itemMinMaxProbs[i] : 1.0f;
      const float av = itemMeanMaxProbs ? itemMeanMaxProbs[i] : 0.0f;
      writeExactFd(1, &mn, sizeof(mn));
      writeExactFd(1, &av, sizeof(av));
    }
  }
}

inline void sendFrameErr(const std::string& msg) {
  std::uint32_t hdr[2] = {1u, static_cast<std::uint32_t>(msg.size())};
  writeExactFd(1, hdr, sizeof(hdr));
  if (!msg.empty()) writeExactFd(1, msg.data(), msg.size());
}

inline std::uint64_t hashPrefix32(const std::int32_t* ids, std::size_t count) noexcept {
  std::uint64_t h = 14695981039346656037ULL;
  for (std::size_t i = 0; i < count; ++i) {
    std::uint64_t x = static_cast<std::uint64_t>(static_cast<std::uint32_t>(ids[i]));
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    h ^= x;
    h *= 1099511628211ULL;
  }
  return h;
}

inline std::uint64_t hashPrefix32(const std::vector<std::int32_t>& ids) noexcept {
  return hashPrefix32(ids.data(), ids.size());
}

inline void findNgramDraft32(
    const std::vector<std::int32_t>& prompt,
    const std::vector<std::int32_t>& generated,
    std::size_t max_k,
    std::int32_t eos_id,
    const std::unordered_set<std::int32_t>& stop_set,
    std::vector<std::int32_t>& out_draft) {
  out_draft.clear();
  if (max_k == 0 || prompt.size() < 3) return;
  auto is_stop = [&](std::int32_t t) { return t == eos_id || stop_set.count(t) != 0; };
  const std::size_t total_len = prompt.size() + generated.size();
  auto at = [&](std::size_t idx) -> std::int32_t {
    return idx < prompt.size() ? prompt[idx] : generated[idx - prompt.size()];
  };
  for (std::size_t n = 3; n >= 2; --n) {
    if (total_len < n || prompt.size() <= n) continue;
    std::int32_t key[3] = {};
    for (std::size_t j = 0; j < n; ++j) key[j] = at(total_len - n + j);
    for (std::size_t i = prompt.size() - n; i-- > 0;) {
      bool match = true;
      for (std::size_t j = 0; j < n; ++j) {
        if (prompt[i + j] != key[j]) { match = false; break; }
      }
      if (match) {
        const std::size_t avail = std::min(max_k, prompt.size() - (i + n));
        for (std::size_t j = 0; j < avail; ++j) {
          const std::int32_t cand = prompt[i + n + j];
          if (is_stop(cand)) break;
          out_draft.push_back(cand);
        }
        if (!out_draft.empty()) return;
      }
    }
  }
}

class DraftSubsequenceMatcher {
 public:
  DraftSubsequenceMatcher() = default;

  explicit DraftSubsequenceMatcher(const std::vector<std::int32_t>& draft_ids) {
    reset(draft_ids);
  }

  template <typename T>
  void reset(const std::vector<T>& draft_ids) {
    draft_.clear();
    unigram_.clear();
    bigram_.clear();
    visited_.clear();
    cursor_ = 0;
    consec_zero_skip_ = 0;
    last_was_skip1_ = false;
    last_was_hold_ = false;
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
  std::size_t remaining() const noexcept { return cursor_ < draft_.size() ? (draft_.size() - cursor_) : 0; }

  template <typename StopFn>
  bool atEnd(StopFn&& is_stop) const noexcept {
    return cursor_ >= draft_.size() || is_stop(draft_[cursor_]);
  }

  void advance(std::size_t accepted) noexcept {
    if (accepted > 0) {
      for (std::size_t k = 0; k < accepted && (cursor_ + k) < visited_.size(); ++k) {
        visited_[cursor_ + k] = 1;
      }
      cursor_ = std::min(draft_.size(), cursor_ + accepted);
      consec_zero_skip_ = 0;
      last_was_skip1_ = false;
      last_was_hold_ = false;
      backoff_one_step_ = false;
    } else if (last_was_skip1_ || last_was_hold_) {
      last_was_skip1_ = false;
      last_was_hold_ = false;
      ++consec_zero_skip_;
      if (consec_zero_skip_ >= 3) {
        backoff_one_step_ = true;
      }
    }
  }

  void observeNoDraft(std::int32_t prev_tok, bool has_prev, std::int32_t cur_tok) noexcept {
    if (draft_.size() < 2 || cursor_ >= draft_.size()) return;
    const std::size_t i = cursor_;
    const std::size_t win_end = std::min(draft_.size(), i + 6);
    std::size_t match_pos = draft_.size();
    if (has_prev) {
      for (std::size_t p = i; p < win_end; ++p) {
        if (p > 0 && draft_[p - 1] == prev_tok && draft_[p] == cur_tok && p + 1 < draft_.size()) {
          match_pos = p;
          break;
        }
      }
    }
    if (match_pos >= draft_.size()) {
      for (std::size_t p = i; p < win_end; ++p) {
        if (draft_[p] == cur_tok && p + 1 < draft_.size()) {
          match_pos = p;
          break;
        }
      }
    }
    if (match_pos < draft_.size()) {
      visited_[match_pos] = 1;
      cursor_ = match_pos + 1;
    } else {
      cursor_ = std::min(draft_.size(), i + 1);
    }
    consec_zero_skip_ = 0;
    last_was_skip1_ = false;
    last_was_hold_ = false;
    backoff_one_step_ = false;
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
    last_was_hold_ = false;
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
    if (has_prev) {
      const std::uint64_t key =
          (static_cast<std::uint64_t>(static_cast<std::uint32_t>(prev_tok)) << 32) |
          static_cast<std::uint64_t>(static_cast<std::uint32_t>(cur_tok));
      auto bit = bigram_.find(key);
      if (bit != bigram_.end()) {
        match_pos = pickNearest(bit->second, allow_skip1 ? 16 : 32, false, false);
        if (match_pos >= draft_.size() && !allow_skip1) {
          match_pos = pickNearest(bit->second, 0, true, true);
        }
      }
    }
    if (match_pos >= draft_.size()) {
      auto uit = unigram_.find(cur_tok);
      if (uit != unigram_.end()) {
        match_pos = pickNearest(uit->second, allow_skip1 ? 4 : 24, false, allow_skip1);
        if (match_pos >= draft_.size() && !allow_skip1) {
          match_pos = pickNearest(uit->second, 0, false, true);
          if (match_pos >= draft_.size()) {
            match_pos = pickNearest(uit->second, 0, true, true);
          }
        }
      }
    }

    if (match_pos + 1 < draft_.size()) {
      visited_[match_pos] = 1;
      cursor_ = match_pos + 1;
      consec_zero_skip_ = 0;
      backoff_one_step_ = false;
    } else if (allow_skip1) {
      if (backoff_one_step_) {
        backoff_one_step_ = false;
        consec_zero_skip_ = 0;
        if (cursor_ < draft_.size()) ++cursor_;
        return false;
      }
      if (consec_zero_skip_ == 1) {
        // 1-to-2 BPE split test: hold cursor_ after previous skip-1 so draft_[cursor_..] aligns.
        if (cursor_ >= draft_.size()) return false;
        last_was_hold_ = true;
      } else {
        // skip-1 (consec_zero_skip_==0) or skip-2 (consec_zero_skip_==2).
        if (cursor_ + 1 >= draft_.size()) return false;
        cursor_ = cursor_ + 1;
        last_was_skip1_ = true;
      }
    } else {
      return false;
    }

    const std::size_t eff_budget = (last_was_skip1_ || last_was_hold_) ? std::min<std::size_t>(k_budget, 8) : k_budget;
    const std::size_t avail = std::min(eff_budget, draft_.size() - cursor_);
    for (std::size_t d = 0; d < avail; ++d) {
      const auto dt = draft_[cursor_ + d];
      if (is_stop(dt)) break;
      out_draft.push_back(static_cast<typename OutVec::value_type>(dt));
    }
    if (out_draft.empty()) {
      last_was_skip1_ = false;
      last_was_hold_ = false;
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
  bool last_was_hold_ = false;
  bool backoff_one_step_ = false;
};

class SpecJudgeVerifier {
 public:
  void init(
      std::size_t batch_size,
      float spec_judge_margin,
      float spec_judge_strict_margin,
      float spec_judge_uncertain_margin,
      bool spec_full_pass_accept) {
    auto readEnvF = [](const char* name, float def_v) noexcept -> float {
      const char* raw = std::getenv(name);
      if (!raw || !raw[0]) return def_v;
      char* end = nullptr;
      const float v = std::strtof(raw, &end);
      return (end != raw && std::isfinite(v)) ? v : def_v;
    };
    base_margin_ = std::max(0.0f, spec_judge_margin);
    if (base_margin_ == 0.0f) {
      base_margin_ = std::max(0.0f, readEnvF("MTRAN_LLM_SPEC_JUDGE_MARGIN", 0.0f));
    }
    strict_margin_ = std::max(0.0f, spec_judge_strict_margin);
    uncertain_margin_ = std::max(0.0f, spec_judge_uncertain_margin);
    full_pass_ = spec_full_pass_accept;
    resolveSpecAdaptiveEnv(strict_margin_, uncertain_margin_, full_pass_);
    min_tgt_prob_ = std::max(0.0f, readEnvF("MTRAN_LLM_SPEC_MIN_PROB", 0.020f));
    max_mean_gap_ = std::max(0.0f, readEnvF("MTRAN_LLM_SPEC_MAX_MEAN_GAP", 1.65f));
    use_adaptive_ = (strict_margin_ > 0.0f) || (uncertain_margin_ > 0.0f);
    use_judge_ = (base_margin_ > 0.0f) || use_adaptive_;
    cum_gap_.assign(batch_size, 0.0);
    spec_accepted_.assign(batch_size, 0);
    consec_nonexact_.assign(batch_size, 0);
  }

  bool enabled() const noexcept { return use_judge_; }
  bool needsProbs() const noexcept { return use_adaptive_; }
  bool fullPassAccept() const noexcept { return full_pass_; }

  bool verify(
      std::size_t slot,
      bool from_external_draft,
      std::int32_t best_tok,
      std::int32_t draft_tok,
      float best_logit,
      float draft_logit,
      float max_prob) noexcept {
    const bool exact_ok = (best_tok == draft_tok);
    if (!from_external_draft) {
      return exact_ok;
    }
    if (exact_ok) {
      ++spec_accepted_[slot];
      consec_nonexact_[slot] = 0;
      return true;
    }
    if (!use_judge_) return false;
    const float eff_m = use_adaptive_
        ? ((max_prob >= 0.85f) ? strict_margin_ : (max_prob < 0.65f ? uncertain_margin_ : base_margin_))
        : base_margin_;
    const float raw_diff = best_logit - draft_logit;
    const bool margin_ok = (eff_m > 0.0f) && std::isfinite(draft_logit) && (raw_diff <= eff_m);
    if (!use_adaptive_) return margin_ok;
    if (!margin_ok || consec_nonexact_[slot] >= 3) {
      consec_nonexact_[slot] = 0;
      return false;
    }
    const float gap = std::max(0.0f, raw_diff);
    const float implied_prob = max_prob * std::exp(-gap);
    const double next_mean_gap =
        (cum_gap_[slot] + static_cast<double>(gap)) / static_cast<double>(spec_accepted_[slot] + 2);
    if (implied_prob < min_tgt_prob_ || next_mean_gap > static_cast<double>(max_mean_gap_)) {
      consec_nonexact_[slot] = 0;
      return false;
    }
    ++consec_nonexact_[slot];
    ++spec_accepted_[slot];
    cum_gap_[slot] += static_cast<double>(gap);
    return true;
  }

 private:
  float base_margin_ = 0.0f;
  float strict_margin_ = 0.0f;
  float uncertain_margin_ = 0.0f;
  float min_tgt_prob_ = 0.020f;
  float max_mean_gap_ = 1.65f;
  bool use_adaptive_ = false;
  bool use_judge_ = false;
  bool full_pass_ = false;
  std::vector<double> cum_gap_;
  std::vector<std::size_t> spec_accepted_;
  std::vector<std::size_t> consec_nonexact_;
};

}  // namespace mtran::hy_mt3::gpu
