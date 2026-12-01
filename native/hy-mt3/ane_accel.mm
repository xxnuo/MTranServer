#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include "ane_accel.h"

#include <algorithm>
#include <cstring>

namespace mtran::hy_mt3::ane {

AneDeviceInfo probeAneDevice() {
  AneDeviceInfo info;
  @autoreleasepool {
    if (@available(macOS 13.0, *)) {
      NSArray<id<MLComputeDeviceProtocol>>* devs = MLAllComputeDevices();
      std::string desc;
      for (id<MLComputeDeviceProtocol> dev in devs) {
        if ([dev isKindOfClass:[MLNeuralEngineComputeDevice class]]) {
          info.available = true;
          info.neuralEngineCount += 1;
          MLNeuralEngineComputeDevice* ane = (MLNeuralEngineComputeDevice*)dev;
          if (!desc.empty()) desc += "; ";
          desc += "ANE(cores=" + std::to_string(static_cast<long>(ane.totalCoreCount)) + ")";
        }
      }
      info.summary = desc.empty() ? "No ANE compute device" : desc;
    } else {
      info.summary = "macOS < 13.0 (MLAllComputeDevices unavailable)";
    }
  }
  return info;
}

struct AneFfnRunner::Impl {
  MLModel* model = nil;
  NSString* inputName = nil;
  NSString* outputName = nil;
  int seqLen = 0;
  int hidden = 0;
};

AneFfnRunner::AneFfnRunner() : impl_(std::make_unique<Impl>()) {}
AneFfnRunner::~AneFfnRunner() = default;

bool AneFfnRunner::loadModel(const std::string& modelPath, std::string& errOut) {
  @autoreleasepool {
    impl_->model = nil;
    impl_->inputName = nil;
    impl_->outputName = nil;
    impl_->seqLen = 0;
    impl_->hidden = 0;

    NSString* nsPath = [NSString stringWithUTF8String:modelPath.c_str()];
    NSURL* srcUrl = [NSURL fileURLWithPath:nsPath];
    if (!srcUrl) {
      errOut = "Invalid ANE model path";
      return false;
    }

    NSError* err = nil;
    NSURL* compiledUrl = srcUrl;
    BOOL isDir = NO;
    BOOL exists = [[NSFileManager defaultManager] fileExistsAtPath:nsPath isDirectory:&isDir];
    if (!exists) {
      errOut = "ANE model path does not exist: " + modelPath;
      return false;
    }
    if (![nsPath hasSuffix:@".mlmodelc"]) {
      compiledUrl = [MLModel compileModelAtURL:srcUrl error:&err];
      if (!compiledUrl) {
        errOut = err ? [[err localizedDescription] UTF8String] : "MLModel compile failed";
        return false;
      }
    }

    MLModelConfiguration* cfg = [MLModelConfiguration new];
    cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    MLModel* loaded = [MLModel modelWithContentsOfURL:compiledUrl configuration:cfg error:&err];
    if (!loaded) {
      errOut = err ? [[err localizedDescription] UTF8String] : "MLModel load failed";
      return false;
    }

    NSDictionary<NSString*, MLFeatureDescription*>* inputs = loaded.modelDescription.inputDescriptionsByName;
    NSDictionary<NSString*, MLFeatureDescription*>* outputs = loaded.modelDescription.outputDescriptionsByName;
    if ([inputs count] == 0 || [outputs count] == 0) {
      errOut = "ANE model missing input/output descriptions";
      return false;
    }

    NSString* inKey = [[inputs allKeys] firstObject];
    NSString* outKey = [[outputs allKeys] firstObject];
    MLMultiArrayConstraint* inConstraint = inputs[inKey].multiArrayConstraint;
    if (!inConstraint || [inConstraint.shape count] != 2) {
      errOut = "ANE model input must be rank-2 [M, H]";
      return false;
    }

    impl_->model = loaded;
    impl_->inputName = inKey;
    impl_->outputName = outKey;
    impl_->seqLen = [inConstraint.shape[0] intValue];
    impl_->hidden = [inConstraint.shape[1] intValue];
    return true;
  }
}

bool AneFfnRunner::isLoaded() const noexcept {
  return impl_ && impl_->model != nil;
}

int AneFfnRunner::supportedSeqLen() const noexcept {
  return impl_ ? impl_->seqLen : 0;
}

int AneFfnRunner::hiddenSize() const noexcept {
  return impl_ ? impl_->hidden : 0;
}

bool AneFfnRunner::runFp16(const std::uint16_t* inFp16, std::uint16_t* outFp16, int M, int H) {
  if (!isLoaded() || M <= 0 || M > impl_->seqLen || H != impl_->hidden) return false;
  @autoreleasepool {
    NSError* err = nil;
    NSArray<NSNumber*>* shape = @[@(impl_->seqLen), @(impl_->hidden)];
    MLMultiArrayDataType dt = MLMultiArrayDataTypeFloat16;
    MLMultiArray* arr = [[MLMultiArray alloc] initWithShape:shape dataType:dt error:&err];
    if (!arr) return false;

    std::uint16_t* dst = static_cast<std::uint16_t*>(arr.dataPointer);
    const std::size_t copyElems = static_cast<std::size_t>(M) * static_cast<std::size_t>(H);
    std::memcpy(dst, inFp16, copyElems * sizeof(std::uint16_t));
    if (M < impl_->seqLen) {
      const std::size_t padElems = static_cast<std::size_t>(impl_->seqLen - M) * static_cast<std::size_t>(H);
      std::memset(dst + copyElems, 0, padElems * sizeof(std::uint16_t));
    }

    MLDictionaryFeatureProvider* feat = [[MLDictionaryFeatureProvider alloc]
        initWithDictionary:@{impl_->inputName: [MLFeatureValue featureValueWithMultiArray:arr]}
                     error:&err];
    if (!feat) return false;

    id<MLFeatureProvider> res = [impl_->model predictionFromFeatures:feat error:&err];
    if (!res) return false;

    MLMultiArray* outArr = [res featureValueForName:impl_->outputName].multiArrayValue;
    if (!outArr) return false;

    if (outArr.dataType == MLMultiArrayDataTypeFloat16) {
      const auto* src = static_cast<const std::uint16_t*>(outArr.dataPointer);
      std::memcpy(outFp16, src, copyElems * sizeof(std::uint16_t));
    } else if (outArr.dataType == MLMultiArrayDataTypeFloat32) {
      const auto* src = static_cast<const float*>(outArr.dataPointer);
      for (std::size_t i = 0; i < copyElems; ++i) {
        const __fp16 h = static_cast<__fp16>(src[i]);
        std::memcpy(outFp16 + i, &h, sizeof(std::uint16_t));
      }
    } else {
      return false;
    }
    return true;
  }
}

}  // namespace mtran::hy_mt3::ane
