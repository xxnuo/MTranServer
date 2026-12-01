#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>

#include "ane_accel.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dispatch/dispatch.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace mtran::hy_mt3::ane {

namespace {

// Minimal protobuf wire encoder for CoreML MLPackage generation.
struct PbBuf {
  std::vector<std::uint8_t> data;

  void varint(std::uint64_t v) {
    while (v >= 0x80u) {
      data.push_back(static_cast<std::uint8_t>((v & 0x7Fu) | 0x80u));
      v >>= 7;
    }
    data.push_back(static_cast<std::uint8_t>(v));
  }

  void tag(std::uint32_t field, std::uint32_t wire) {
    varint((static_cast<std::uint64_t>(field) << 3) | wire);
  }

  void u64(std::uint32_t field, std::uint64_t v) {
    tag(field, 0);
    varint(v);
  }

  void i64(std::uint32_t field, std::int64_t v) {
    u64(field, static_cast<std::uint64_t>(v));
  }

  void str(std::uint32_t field, const std::string& s) {
    tag(field, 2);
    varint(s.size());
    data.insert(data.end(), s.begin(), s.end());
  }

  void bytes(std::uint32_t field, const std::vector<std::uint8_t>& b) {
    tag(field, 2);
    varint(b.size());
    data.insert(data.end(), b.begin(), b.end());
  }

  template <typename Fn>
  void msg(std::uint32_t field, Fn&& fn) {
    PbBuf sub;
    fn(sub);
    bytes(field, sub.data);
  }
};

constexpr std::uint32_t kMilTypeString = 2;
constexpr std::uint32_t kMilTypeFloat16 = 10;
constexpr std::uint32_t kMilTypeInt8 = 21;
constexpr std::uint32_t kArrayTypeFloat16 = 65552;

void writeTensorType(PbBuf& vt, std::uint32_t dtype, const std::vector<std::int64_t>& dims) {
  // ValueType.tensorType = field 1
  vt.msg(1, [&](PbBuf& tt) {
    tt.u64(1, dtype);
    tt.i64(2, static_cast<std::int64_t>(dims.size()));
    for (std::int64_t d : dims) {
      tt.msg(3, [&](PbBuf& dim) {
        if (d < 0) {
          dim.msg(2, [](PbBuf&) {});  // unknown
        } else {
          dim.msg(1, [&](PbBuf& cd) { cd.u64(1, static_cast<std::uint64_t>(d)); });
        }
      });
    }
  });
}

void writeNamedValueType(PbBuf& out, std::uint32_t field, const std::string& name, std::uint32_t dtype,
                         const std::vector<std::int64_t>& dims) {
  out.msg(field, [&](PbBuf& nvt) {
    nvt.str(1, name);
    nvt.msg(2, [&](PbBuf& vt) { writeTensorType(vt, dtype, dims); });
  });
}

void writeBlobValue(PbBuf& val, std::uint32_t dtype, const std::vector<std::int64_t>& dims,
                    std::uint64_t offset) {
  val.msg(2, [&](PbBuf& vt) { writeTensorType(vt, dtype, dims); });
  val.msg(5, [&](PbBuf& bv) {
    bv.str(1, "@model_path/weights/weight.bin");
    bv.u64(2, offset);
  });
}

void writeStringAttr(PbBuf& op, const std::string& key, const std::string& s) {
  op.msg(5, [&](PbBuf& entry) {
    entry.str(1, key);
    entry.msg(2, [&](PbBuf& val) {
      val.msg(2, [&](PbBuf& vt) { writeTensorType(vt, kMilTypeString, {}); });
      val.msg(3, [&](PbBuf& imm) {
        imm.msg(1, [&](PbBuf& tv) {
          tv.msg(4, [&](PbBuf& rs) { rs.str(1, s); });
        });
      });
    });
  });
}

void writeInputName(PbBuf& op, const std::string& key, const std::string& argName) {
  op.msg(2, [&](PbBuf& entry) {
    entry.str(1, key);
    entry.msg(2, [&](PbBuf& arg) {
      arg.msg(1, [&](PbBuf& bind) { bind.str(1, argName); });
    });
  });
}

void writeInputBlob(PbBuf& op, const std::string& key, std::uint32_t dtype,
                    const std::vector<std::int64_t>& dims, std::uint64_t offset) {
  op.msg(2, [&](PbBuf& entry) {
    entry.str(1, key);
    entry.msg(2, [&](PbBuf& arg) {
      arg.msg(1, [&](PbBuf& bind) {
        bind.msg(2, [&](PbBuf& val) { writeBlobValue(val, dtype, dims, offset); });
      });
    });
  });
}

struct FfnBlobOffsets {
  std::uint64_t wg_data = 0;
  std::uint64_t wg_scale = 0;
  std::uint64_t g_bias = 0;
  std::uint64_t wu_data = 0;
  std::uint64_t wu_scale = 0;
  std::uint64_t wd_data = 0;
  std::uint64_t wd_scale = 0;
  std::uint64_t d_bias = 0;
};

std::vector<std::uint8_t> buildFfnModelProto(int H, int inter, const std::vector<int>& mBuckets,
                                             const FfnBlobOffsets& off) {
  PbBuf m;
  m.i64(1, 9);  // specificationVersion = 9
  // ModelDescription
  m.msg(2, [&](PbBuf& desc) {
    // input "x"
    desc.msg(1, [&](PbBuf& fd) {
      fd.str(1, "x");
      fd.msg(3, [&](PbBuf& ft) {
        ft.msg(5, [&](PbBuf& arr) {
          arr.i64(1, mBuckets[0]);
          arr.i64(1, H);
          arr.u64(2, kArrayTypeFloat16);
          arr.msg(21, [&](PbBuf& es) {
            for (int mb : mBuckets) {
              es.msg(1, [&](PbBuf& sh) {
                sh.i64(1, mb);
                sh.i64(1, H);
              });
            }
          });
        });
      });
    });
    // output "d"
    desc.msg(10, [&](PbBuf& fd) {
      fd.str(1, "d");
      fd.msg(3, [&](PbBuf& ft) {
        ft.msg(5, [&](PbBuf& arr) { arr.u64(2, kArrayTypeFloat16); });
      });
    });
  });

  // mlProgram
  m.msg(502, [&](PbBuf& prog) {
    prog.i64(1, 1);  // version = 1
    prog.msg(2, [&](PbBuf& fnEntry) {
      fnEntry.str(1, "main");
      fnEntry.msg(2, [&](PbBuf& fn) {
        writeNamedValueType(fn, 1, "x", kMilTypeFloat16, {-1, H});
        fn.str(2, "CoreML8");
        fn.msg(3, [&](PbBuf& blkEntry) {
          blkEntry.str(1, "CoreML8");
          blkEntry.msg(2, [&](PbBuf& blk) {
            blk.str(2, "d");  // block outputs

            auto addShiftScale = [&](const std::string& outName, int rows, int cols,
                                     std::uint64_t dataOff, std::uint64_t scOff) {
              blk.msg(3, [&](PbBuf& op) {
                op.str(1, "constexpr_blockwise_shift_scale");
                writeInputBlob(op, "scale", kMilTypeFloat16, {rows, 1}, scOff);
                writeInputBlob(op, "data", kMilTypeInt8, {rows, cols}, dataOff);
                writeNamedValueType(op, 3, outName, kMilTypeFloat16, {rows, cols});
                writeStringAttr(op, "name", outName);
              });
            };
            auto addConstBias = [&](const std::string& outName, int rows, std::uint64_t biasOff) {
              blk.msg(3, [&](PbBuf& op) {
                op.str(1, "const");
                writeNamedValueType(op, 3, outName, kMilTypeFloat16, {rows});
                op.msg(5, [&](PbBuf& attrEntry) {
                  attrEntry.str(1, "val");
                  attrEntry.msg(2, [&](PbBuf& val) {
                    writeBlobValue(val, kMilTypeFloat16, {rows}, biasOff);
                  });
                });
                writeStringAttr(op, "name", outName);
              });
            };
            auto addLinear = [&](const std::string& outName, const std::string& xName,
                                 const std::string& wName, const std::string& bName, int outCols) {
              blk.msg(3, [&](PbBuf& op) {
                op.str(1, "linear");
                writeInputName(op, "x", xName);
                writeInputName(op, "bias", bName);
                writeInputName(op, "weight", wName);
                writeNamedValueType(op, 3, outName, kMilTypeFloat16, {-1, outCols});
                writeStringAttr(op, "name", outName);
              });
            };

            addShiftScale("wg_quantized", inter, H, off.wg_data, off.wg_scale);
            addConstBias("g_bias_0", inter, off.g_bias);
            addLinear("g", "x", "wg_quantized", "g_bias_0", inter);

            addShiftScale("wu_quantized", inter, H, off.wu_data, off.wu_scale);
            addLinear("u", "x", "wu_quantized", "g_bias_0", inter);

            blk.msg(3, [&](PbBuf& op) {
              op.str(1, "silu");
              writeInputName(op, "x", "g");
              writeNamedValueType(op, 3, "silu_0", kMilTypeFloat16, {-1, inter});
              writeStringAttr(op, "name", "silu_0");
            });
            blk.msg(3, [&](PbBuf& op) {
              op.str(1, "mul");
              writeInputName(op, "x", "silu_0");
              writeInputName(op, "y", "u");
              writeNamedValueType(op, 3, "mul_0", kMilTypeFloat16, {-1, inter});
              writeStringAttr(op, "name", "mul_0");
            });

            addShiftScale("wd_quantized", H, inter, off.wd_data, off.wd_scale);
            addConstBias("d_bias_0", H, off.d_bias);
            addLinear("d", "mul_0", "wd_quantized", "d_bias_0", H);
          });
        });
      });
    });
  });
  return std::move(m.data);
}

inline std::uint16_t f32ToF16Bits(float v) noexcept {
  const __fp16 hv = static_cast<__fp16>(v);
  std::uint16_t bits = 0;
  std::memcpy(&bits, &hv, sizeof(bits));
  return bits;
}

void quantizeQ4RowsToInt8(
    const std::uint8_t* q4,
    const float* scales,
    int rows,
    int cols,
    std::vector<std::int8_t>& outInt8,
    std::vector<std::uint16_t>& outScaleF16) {
  outInt8.resize(static_cast<std::size_t>(rows) * cols);
  outScaleF16.resize(rows);
  const int nb = cols >> 6;
  const int rowBytes = cols >> 1;
  std::vector<float> rowBuf(cols);
  for (int r = 0; r < rows; ++r) {
    const std::uint8_t* qr = q4 + static_cast<std::size_t>(r) * rowBytes;
    const float* sr = scales + static_cast<std::size_t>(r) * nb;
    float amax = 0.0f;
    for (int blk = 0; blk < nb; ++blk) {
      const float sc = sr[blk];
      const std::uint8_t* qb = qr + (blk << 5);
      float* dst = rowBuf.data() + (blk << 6);
      for (int j = 0; j < 32; ++j) {
        const std::uint8_t byte = qb[j];
        const float v0 = static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8) * sc;
        const float v1 = static_cast<float>(static_cast<int>(byte >> 4) - 8) * sc;
        dst[2 * j] = v0;
        dst[2 * j + 1] = v1;
        amax = std::max(amax, std::max(std::fabs(v0), std::fabs(v1)));
      }
    }
    const float qsc = amax > 0.0f ? (amax / 127.0f) : 1.0f;
    const __fp16 qscH = static_cast<__fp16>(qsc);
    const float invQsc = static_cast<float>(qscH) > 0.0f ? (1.0f / static_cast<float>(qscH)) : 0.0f;
    outScaleF16[r] = f32ToF16Bits(static_cast<float>(qscH));
    std::int8_t* qdst = outInt8.data() + static_cast<std::size_t>(r) * cols;
    for (int c = 0; c < cols; ++c) {
      const long qv = std::lround(rowBuf[c] * invQsc);
      qdst[c] = static_cast<std::int8_t>(std::clamp<long>(qv, -127, 127));
    }
  }
}

struct BlobHeader {
  std::uint32_t sentinel;
  std::uint32_t dtype;
  std::uint64_t sizeInBytes;
  std::uint64_t offset;
  std::uint8_t reserved[40];
};
static_assert(sizeof(BlobHeader) == 64, "BlobHeader must be 64 bytes");

bool writeFfnPackage(
    const std::string& pkgDir,
    int H,
    int inter,
    const std::vector<int>& mBuckets,
    const AneLayerQ4Ref& layerRef,
    std::string& errOut) {
  namespace fs = std::filesystem;
  std::error_code ec;
  fs::remove_all(pkgDir, ec);
  fs::create_directories(pkgDir + "/Data/com.apple.CoreML/weights", ec);
  if (ec) {
    errOut = "Failed creating mlpackage dir: " + ec.message();
    return false;
  }

  // Manifest.json
  {
    const std::string manifestJson =
        "{\n"
        "    \"fileFormatVersion\": \"1.0.0\",\n"
        "    \"itemInfoEntries\": {\n"
        "        \"26374ED4-E158-428F-A3D7-4285047EE745\": {\n"
        "            \"author\": \"com.apple.CoreML\",\n"
        "            \"description\": \"CoreML Model Specification\",\n"
        "            \"name\": \"model.mlmodel\",\n"
        "            \"path\": \"com.apple.CoreML/model.mlmodel\"\n"
        "        },\n"
        "        \"2B4C91B9-8C59-44ED-9E97-245A9D5D03B3\": {\n"
        "            \"author\": \"com.apple.CoreML\",\n"
        "            \"description\": \"CoreML Model Weights\",\n"
        "            \"name\": \"weights\",\n"
        "            \"path\": \"com.apple.CoreML/weights\"\n"
        "        }\n"
        "    },\n"
        "    \"rootModelIdentifier\": \"26374ED4-E158-428F-A3D7-4285047EE745\"\n"
        "}\n";
    std::ofstream mf(pkgDir + "/Manifest.json", std::ios::binary);
    mf.write(manifestJson.data(), static_cast<std::streamsize>(manifestJson.size()));
    if (!mf) {
      errOut = "Failed writing Manifest.json";
      return false;
    }
  }

  const int nbH = H >> 6;
  const std::size_t guRowQBytes = static_cast<std::size_t>(inter) * (H >> 1);
  const std::size_t guRowSCount = static_cast<std::size_t>(inter) * nbH;

  std::vector<std::int8_t> wg_q, wu_q, wd_q;
  std::vector<std::uint16_t> wg_s, wu_s, wd_s;
  quantizeQ4RowsToInt8(layerRef.gu_q4, layerRef.gu_scales, inter, H, wg_q, wg_s);
  quantizeQ4RowsToInt8(layerRef.gu_q4 + guRowQBytes, layerRef.gu_scales + guRowSCount, inter, H, wu_q, wu_s);
  quantizeQ4RowsToInt8(layerRef.d_q4, layerRef.d_scales, H, inter, wd_q, wd_s);
  std::vector<std::uint16_t> g_bias(inter, 0);
  std::vector<std::uint16_t> d_bias(H, 0);

  FfnBlobOffsets offs{};
  std::uint64_t cur = 64;
  auto align64 = [](std::uint64_t v) -> std::uint64_t { return (v + 63ull) & ~63ull; };
  auto nextBlob = [&](std::uint64_t bytes) -> std::uint64_t {
    const std::uint64_t hdrOff = cur;
    cur = align64(hdrOff + 64ull + bytes);
    return hdrOff;
  };
  offs.wg_data = nextBlob(wg_q.size());
  offs.wg_scale = nextBlob(wg_s.size() * sizeof(std::uint16_t));
  offs.g_bias = nextBlob(g_bias.size() * sizeof(std::uint16_t));
  offs.wu_data = nextBlob(wu_q.size());
  offs.wu_scale = nextBlob(wu_s.size() * sizeof(std::uint16_t));
  offs.wd_data = nextBlob(wd_q.size());
  offs.wd_scale = nextBlob(wd_s.size() * sizeof(std::uint16_t));
  offs.d_bias = nextBlob(d_bias.size() * sizeof(std::uint16_t));

  // Write weights/weight.bin
  {
    std::vector<std::uint8_t> wbin(cur, 0);
    std::uint32_t hdr0[2] = {8u, 2u};
    std::memcpy(wbin.data(), hdr0, sizeof(hdr0));
    auto putBlob = [&](std::uint64_t hdrOff, std::uint32_t dtype, const void* ptr, std::uint64_t nbytes) {
      BlobHeader bh{};
      bh.sentinel = 0xDEADBEEFu;
      bh.dtype = dtype;
      bh.sizeInBytes = nbytes;
      bh.offset = hdrOff + 64ull;
      std::memcpy(wbin.data() + hdrOff, &bh, sizeof(bh));
      std::memcpy(wbin.data() + hdrOff + 64ull, ptr, nbytes);
    };
    putBlob(offs.wg_data, 4u, wg_q.data(), wg_q.size());
    putBlob(offs.wg_scale, 1u, wg_s.data(), wg_s.size() * sizeof(std::uint16_t));
    putBlob(offs.g_bias, 1u, g_bias.data(), g_bias.size() * sizeof(std::uint16_t));
    putBlob(offs.wu_data, 4u, wu_q.data(), wu_q.size());
    putBlob(offs.wu_scale, 1u, wu_s.data(), wu_s.size() * sizeof(std::uint16_t));
    putBlob(offs.wd_data, 4u, wd_q.data(), wd_q.size());
    putBlob(offs.wd_scale, 1u, wd_s.data(), wd_s.size() * sizeof(std::uint16_t));
    putBlob(offs.d_bias, 1u, d_bias.data(), d_bias.size() * sizeof(std::uint16_t));

    std::ofstream wf(pkgDir + "/Data/com.apple.CoreML/weights/weight.bin", std::ios::binary);
    wf.write(reinterpret_cast<const char*>(wbin.data()), static_cast<std::streamsize>(wbin.size()));
    if (!wf) {
      errOut = "Failed writing weight.bin";
      return false;
    }
  }

  // Write model.mlmodel
  {
    const auto protoBytes = buildFfnModelProto(H, inter, mBuckets, offs);
    std::ofstream pf(pkgDir + "/Data/com.apple.CoreML/model.mlmodel", std::ios::binary);
    pf.write(reinterpret_cast<const char*>(protoBytes.data()), static_cast<std::streamsize>(protoBytes.size()));
    if (!pf) {
      errOut = "Failed writing model.mlmodel";
      return false;
    }
  }
  return true;
}

IOSurfaceRef createFp16Surface(int rows, int cols, std::size_t& outAlloc) {
  const std::size_t bpr = static_cast<std::size_t>(cols) * 2u;
  const std::size_t bytes = static_cast<std::size_t>(rows) * bpr;
  const std::size_t pg = 4096u;
  outAlloc = (bytes + pg - 1u) & ~(pg - 1u);
  NSDictionary* props = @{
    (id)kIOSurfaceWidth : @(cols),
    (id)kIOSurfaceHeight : @(rows),
    (id)kIOSurfaceBytesPerElement : @2,
    (id)kIOSurfaceBytesPerRow : @(bpr),
    (id)kIOSurfaceAllocSize : @(outAlloc),
    (id)kIOSurfacePixelFormat : @(kCVPixelFormatType_OneComponent16Half),
  };
  return IOSurfaceCreate((__bridge CFDictionaryRef)props);
}

struct ZeroCopyBucket {
  int M = 0;
  std::size_t allocBytes = 0;
  IOSurfaceRef inSurf = nullptr;
  IOSurfaceRef outSurf = nullptr;
  CVPixelBufferRef inPb = nullptr;
  CVPixelBufferRef outPb = nullptr;
  void* inPtr = nullptr;
  void* outPtr = nullptr;
  MLMultiArray* inArr = nullptr;
  MLMultiArray* outArr = nullptr;
  MLDictionaryFeatureProvider* feat = nil;
  MLPredictionOptions* opts = nil;

  void destroy() noexcept {
    feat = nil;
    opts = nil;
    inArr = nil;
    outArr = nil;
    if (inPb) { CFRelease(inPb); inPb = nullptr; }
    if (outPb) { CFRelease(outPb); outPb = nullptr; }
    if (inSurf) { CFRelease(inSurf); inSurf = nullptr; }
    if (outSurf) { CFRelease(outSurf); outSurf = nullptr; }
    inPtr = nullptr;
    outPtr = nullptr;
    allocBytes = 0;
    M = 0;
  }

  bool create(int mRows, int H, NSString* inKey, NSString* outKey) {
    destroy();
    std::size_t inAlloc = 0, outAlloc = 0;
    inSurf = createFp16Surface(mRows, H, inAlloc);
    outSurf = createFp16Surface(mRows, H, outAlloc);
    if (!inSurf || !outSurf || inAlloc != outAlloc) {
      destroy();
      return false;
    }
    if (CVPixelBufferCreateWithIOSurface(kCFAllocatorDefault, inSurf, nullptr, &inPb) != kCVReturnSuccess ||
        CVPixelBufferCreateWithIOSurface(kCFAllocatorDefault, outSurf, nullptr, &outPb) != kCVReturnSuccess) {
      destroy();
      return false;
    }
    inPtr = IOSurfaceGetBaseAddress(inSurf);
    outPtr = IOSurfaceGetBaseAddress(outSurf);
    if (!inPtr || !outPtr) {
      destroy();
      return false;
    }
    inArr = [[MLMultiArray alloc] initWithPixelBuffer:inPb shape:@[@(mRows), @(H)]];
    outArr = [[MLMultiArray alloc] initWithPixelBuffer:outPb shape:@[@(mRows), @(H)]];
    if (!inArr || !outArr) {
      destroy();
      return false;
    }
    NSError* err = nil;
    feat = [[MLDictionaryFeatureProvider alloc]
        initWithDictionary:@{inKey : [MLFeatureValue featureValueWithMultiArray:inArr]}
                     error:&err];
    if (!feat) {
      destroy();
      return false;
    }
    opts = [MLPredictionOptions new];
    opts.outputBackings = @{outKey : outArr};
    M = mRows;
    allocBytes = inAlloc;
    return true;
  }
};

}  // namespace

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
        initWithDictionary:@{impl_->inputName : [MLFeatureValue featureValueWithMultiArray:arr]}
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

struct AneFfnBank::Impl {
  std::vector<MLModel*> models;
  int numLayers = 0;
  int H = 0;
  int inter = 0;
  ZeroCopyBucket buckets[2];
  bool ready = false;

  ~Impl() {
    buckets[0].destroy();
    buckets[1].destroy();
    models.clear();
  }
};

AneFfnBank::AneFfnBank() : impl_(std::make_unique<Impl>()) {}
AneFfnBank::~AneFfnBank() = default;

bool AneFfnBank::init(
    const std::string& cacheDir,
    int numLayers,
    int hiddenSize,
    int interSize,
    const std::vector<AneLayerQ4Ref>& layers,
    std::string& errOut) {
  if (numLayers <= 0 || static_cast<int>(layers.size()) != numLayers ||
      (hiddenSize & 63) != 0 || (interSize & 63) != 0) {
    errOut = "Invalid AneFfnBank geometry";
    return false;
  }
  const auto devInfo = probeAneDevice();
  if (!devInfo.available) {
    errOut = "No Apple Neural Engine device available";
    return false;
  }

  namespace fs = std::filesystem;
  std::error_code ec;
  fs::create_directories(cacheDir, ec);
  if (ec) {
    errOut = "Cannot create ANE cache dir: " + ec.message();
    return false;
  }

  @autoreleasepool {
    impl_->models.assign(numLayers, nil);
    impl_->numLayers = numLayers;
    impl_->H = hiddenSize;
    impl_->inter = interSize;
    impl_->ready = false;

    const std::vector<int> mBuckets = {64, 128};
    std::atomic<bool> failed{false};
    std::string firstErr;
    dispatch_queue_t errQueue = dispatch_queue_create("mtran.ane.err", DISPATCH_QUEUE_SERIAL);
    auto* failedPtr = &failed;
    auto* errPtr = &firstErr;
    auto* modelsPtr = &impl_->models;
    const auto* layersPtr = &layers;
    const std::string cacheDirCopy = cacheDir;

    dispatch_apply(static_cast<std::size_t>(numLayers), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t lIdx) {
      if (failedPtr->load(std::memory_order_relaxed)) return;
      @autoreleasepool {
        std::error_code lec;
        const int l = static_cast<int>(lIdx);
        const std::string cPath = cacheDirCopy + "/l" + std::to_string(l) + ".mlmodelc";
        if (!fs::exists(cPath + "/coremldata.bin")) {
          const std::string pkgPath = cacheDirCopy + "/l" + std::to_string(l) + ".mlpackage";
          std::string perr;
          if (!writeFfnPackage(pkgPath, hiddenSize, interSize, mBuckets, (*layersPtr)[l], perr)) {
            dispatch_sync(errQueue, ^{
              if (!failedPtr->exchange(true)) *errPtr = perr;
            });
            return;
          }
          NSError* cerr = nil;
          NSURL* pkgUrl = [NSURL fileURLWithPath:[NSString stringWithUTF8String:pkgPath.c_str()]];
          NSURL* tmpCompiled = [MLModel compileModelAtURL:pkgUrl error:&cerr];
          if (!tmpCompiled) {
            std::string msg = cerr ? [[cerr localizedDescription] UTF8String] : "MLModel compile failed";
            fs::remove_all(pkgPath, lec);
            dispatch_sync(errQueue, ^{
              if (!failedPtr->exchange(true)) *errPtr = msg;
            });
            return;
          }
          std::error_code rec;
          fs::remove_all(cPath, rec);
          fs::rename([[tmpCompiled path] UTF8String], cPath, rec);
          if (rec) {
            fs::copy([[tmpCompiled path] UTF8String], cPath,
                     fs::copy_options::recursive | fs::copy_options::overwrite_existing, rec);
            fs::remove_all([[tmpCompiled path] UTF8String], rec);
          }
          fs::remove_all(pkgPath, rec);
          if (rec) {
            dispatch_sync(errQueue, ^{
              if (!failedPtr->exchange(true)) *errPtr = "Failed moving compiled mlmodelc: " + rec.message();
            });
            return;
          }
        }

        MLModelConfiguration* cfg = [MLModelConfiguration new];
        cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        NSError* lerr = nil;
        NSURL* cUrl = [NSURL fileURLWithPath:[NSString stringWithUTF8String:cPath.c_str()]];
        MLModel* model = [MLModel modelWithContentsOfURL:cUrl configuration:cfg error:&lerr];
        if (!model) {
          std::string msg = lerr ? [[lerr localizedDescription] UTF8String] : "MLModel load failed";
          dispatch_sync(errQueue, ^{
            if (!failedPtr->exchange(true)) *errPtr = msg;
          });
          return;
        }
        (*modelsPtr)[l] = model;
      }
    });

    if (failed.load()) {
      errOut = firstErr.empty() ? "ANE bank initialization failed" : firstErr;
      impl_->models.clear();
      return false;
    }

    if (!impl_->buckets[0].create(64, hiddenSize, @"x", @"d") ||
        !impl_->buckets[1].create(128, hiddenSize, @"x", @"d")) {
      errOut = "Failed creating zero-copy IOSurface buckets for ANE";
      impl_->buckets[0].destroy();
      impl_->buckets[1].destroy();
      impl_->models.clear();
      return false;
    }

    impl_->ready = true;
    // Pre-warm Espresso/ANE plans for both buckets so the first M>=48 request runs at peak speed.
    for (int b = 0; b < 2; ++b) {
      for (int l = 0; l < numLayers; ++l) {
        (void)runZeroCopy(l, b);
      }
    }
    return true;
  }
}

bool AneFfnBank::isReady() const noexcept {
  return impl_ && impl_->ready;
}

int AneFfnBank::numLayers() const noexcept {
  return impl_ ? impl_->numLayers : 0;
}

int AneFfnBank::hiddenSize() const noexcept {
  return impl_ ? impl_->H : 0;
}

int AneFfnBank::interSize() const noexcept {
  return impl_ ? impl_->inter : 0;
}

int AneFfnBank::selectBucket(int M) const noexcept {
  return (M <= 64) ? 0 : 1;
}

int AneFfnBank::bucketSeqLen(int bucket) const noexcept {
  return (bucket == 0) ? 64 : 128;
}

AneSurfaceView AneFfnBank::surfaceView(int bucket) const noexcept {
  if (!isReady() || bucket < 0 || bucket > 1) return {};
  const auto& b = impl_->buckets[bucket];
  return AneSurfaceView{b.inPtr, b.outPtr, b.allocBytes, b.M};
}

bool AneFfnBank::runZeroCopy(int layerIdx, int bucket) noexcept {
  if (!isReady() || layerIdx < 0 || layerIdx >= impl_->numLayers || bucket < 0 || bucket > 1) {
    return false;
  }
  @autoreleasepool {
    NSError* err = nil;
    const auto& b = impl_->buckets[bucket];
    id<MLFeatureProvider> res = [impl_->models[layerIdx] predictionFromFeatures:b.feat options:b.opts error:&err];
    return res != nil;
  }
}

}  // namespace mtran::hy_mt3::ane
