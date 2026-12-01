#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mtran::hy_mt3::ane {

struct AneDeviceInfo {
  bool available = false;
  int neuralEngineCount = 0;
  std::string summary;
};

AneDeviceInfo probeAneDevice();

class AneFfnRunner {
 public:
  AneFfnRunner();
  ~AneFfnRunner();
  AneFfnRunner(const AneFfnRunner&) = delete;
  AneFfnRunner& operator=(const AneFfnRunner&) = delete;

  // Loads a compiled .mlmodelc or compiles a .mlpackage/.mlmodel for MLComputeUnitsCPUAndNeuralEngine.
  bool loadModel(const std::string& modelPath, std::string& errOut);
  bool isLoaded() const noexcept;
  int supportedSeqLen() const noexcept;
  int hiddenSize() const noexcept;

  // Runs FP16 [M, H] -> [M, H] inference on ANE (pads/slices if M <= supportedSeqLen).
  bool runFp16(const std::uint16_t* inFp16, std::uint16_t* outFp16, int M, int H);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

struct AneLayerQ4Ref {
  const std::uint8_t* gu_q4 = nullptr;
  const float* gu_scales = nullptr;
  const std::uint8_t* d_q4 = nullptr;
  const float* d_scales = nullptr;
};

struct AneSurfaceView {
  void* inPtr = nullptr;
  void* outPtr = nullptr;
  std::size_t allocBytes = 0;
  int bucketM = 0;
};

// Multi-layer ANE FFN runner with pure-C++ MLPackage/MLModelc generation and zero-copy IOSurface I/O.
class AneFfnBank {
 public:
  AneFfnBank();
  ~AneFfnBank();
  AneFfnBank(const AneFfnBank&) = delete;
  AneFfnBank& operator=(const AneFfnBank&) = delete;

  bool init(
      const std::string& cacheDir,
      int numLayers,
      int hiddenSize,
      int interSize,
      const std::vector<AneLayerQ4Ref>& layers,
      std::string& errOut);

  bool isReady() const noexcept;
  int numLayers() const noexcept;
  int hiddenSize() const noexcept;
  int interSize() const noexcept;

  // Bucket 0 = M=64 (for 48 <= M <= 64), Bucket 1 = M=128 (for M >= 65, chunked by 128).
  int selectBucket(int M) const noexcept;
  int bucketSeqLen(int bucket) const noexcept;
  AneSurfaceView surfaceView(int bucket) const noexcept;

  // Runs layerIdx FFN on ANE reading from bucket's zero-copy inSurface and writing directly to outSurface.
  bool runZeroCopy(int layerIdx, int bucket) noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mtran::hy_mt3::ane
