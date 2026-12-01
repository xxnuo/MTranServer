#pragma once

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

}  // namespace mtran::hy_mt3::ane
