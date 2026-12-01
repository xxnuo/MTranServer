import { open, type FileHandle } from 'node:fs/promises';
import {
  GgmlType,
  GgufValueType,
  type GgufMetadata,
  type GgufTensorInfo,
  type HyMt3ArchitectureConfig,
} from './types.js';

const GGUF_MAGIC = 0x46554747; // "GGUF" in LE
const TEXT_DECODER = new TextDecoder('utf-8');

interface GgmlTypeLayout {
  blockSize: number;
  typeSize: number;
}

const GGML_TYPE_LAYOUT: Record<number, GgmlTypeLayout> = {
  [GgmlType.F32]: { blockSize: 1, typeSize: 4 },
  [GgmlType.F16]: { blockSize: 1, typeSize: 2 },
  [GgmlType.Q4_0]: { blockSize: 32, typeSize: 18 },
  [GgmlType.Q4_1]: { blockSize: 32, typeSize: 20 },
  [GgmlType.Q5_0]: { blockSize: 32, typeSize: 22 },
  [GgmlType.Q8_0]: { blockSize: 32, typeSize: 34 },
  [GgmlType.Q2_K]: { blockSize: 256, typeSize: 84 },
  [GgmlType.Q3_K]: { blockSize: 256, typeSize: 110 },
  [GgmlType.Q4_K]: { blockSize: 256, typeSize: 144 },
  [GgmlType.Q5_K]: { blockSize: 256, typeSize: 176 },
  [GgmlType.Q6_K]: { blockSize: 256, typeSize: 210 },
  [GgmlType.IQ2_XXS]: { blockSize: 256, typeSize: 66 },
  [GgmlType.IQ2_XS]: { blockSize: 256, typeSize: 74 },
  [GgmlType.IQ4_NL]: { blockSize: 32, typeSize: 18 },
  [GgmlType.IQ3_S]: { blockSize: 256, typeSize: 110 },
  [GgmlType.IQ2_S]: { blockSize: 256, typeSize: 82 },
  [GgmlType.IQ4_XS]: { blockSize: 256, typeSize: 136 },
  [GgmlType.I8]: { blockSize: 1, typeSize: 1 },
  [GgmlType.I16]: { blockSize: 1, typeSize: 2 },
  [GgmlType.I32]: { blockSize: 1, typeSize: 4 },
  [GgmlType.I64]: { blockSize: 1, typeSize: 8 },
  [GgmlType.F64]: { blockSize: 1, typeSize: 8 },
  [GgmlType.BF16]: { blockSize: 1, typeSize: 2 },
};

export function getGgmlTypeLayout(type: GgmlType): GgmlTypeLayout {
  const layout = GGML_TYPE_LAYOUT[type];
  if (!layout) {
    throw new Error(`Unsupported GGML tensor type: ${type}`);
  }
  return layout;
}

export function ggmlRowByteSize(type: GgmlType, ne0: number): number {
  const { blockSize, typeSize } = getGgmlTypeLayout(type);
  if (ne0 % blockSize !== 0) {
    throw new Error(`Tensor row width ${ne0} is not divisible by blockSize ${blockSize} for type ${type}`);
  }
  return (ne0 / blockSize) * typeSize;
}

export function fp16ToFloat32(h: number): number {
  const s = (h & 0x8000) << 16;
  const e = (h & 0x7c00) >> 10;
  const m = h & 0x03ff;
  let bits: number;
  if (e === 0) {
    if (m === 0) {
      bits = s;
    } else {
      let mant = m;
      let exp = 127 - 15 + 1;
      while ((mant & 0x0400) === 0) {
        mant <<= 1;
        exp -= 1;
      }
      mant &= 0x03ff;
      bits = s | (exp << 23) | (mant << 13);
    }
  } else if (e === 0x1f) {
    bits = s | 0x7f800000 | (m << 13);
  } else {
    bits = s | ((e + (127 - 15)) << 23) | (m << 13);
  }
  const u32 = new Uint32Array(1);
  const f32 = new Float32Array(u32.buffer);
  u32[0] = bits;
  return f32[0];
}

// Fast lookup table for FP16 -> F32
const FP16_LUT = new Float32Array(65536);
for (let i = 0; i < 65536; i++) {
  FP16_LUT[i] = fp16ToFloat32(i);
}

const BF16_U32 = new Uint32Array(1);
const BF16_F32 = new Float32Array(BF16_U32.buffer);
export function bf16ToFloat32(b: number): number {
  BF16_U32[0] = b << 16;
  return BF16_F32[0];
}

const F16_CONV_F32 = new Float32Array(1);
const F16_CONV_U32 = new Uint32Array(F16_CONV_F32.buffer);
/** Convert float32 to IEEE-754 float16 bit pattern (uint16). */
export function float32ToFp16Bits(val: number): number {
  F16_CONV_F32[0] = val;
  const x = F16_CONV_U32[0];
  const sign = (x >>> 16) & 0x8000;
  const exp = ((x >>> 23) & 0xff) - 127 + 15;
  const mant = (x >>> 13) & 0x03ff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    return sign | (((x & 0x007fffff) | 0x00800000) >>> (14 - exp));
  }
  if (exp >= 0x1f) {
    return (x & 0x7fffffff) > 0x7f800000 ? sign | 0x7e00 : sign | 0x7c00;
  }
  return sign | (exp << 10) | mant;
}

const KVALUES_IQ4NL = new Int8Array([
  -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
]);

const KSIGNS_IQ2XS = new Uint8Array([
  0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15,
  144, 17, 18, 147, 20, 149, 150, 23, 24, 153, 154, 27, 156, 29, 30, 159,
  160, 33, 34, 163, 36, 165, 166, 39, 40, 169, 170, 43, 172, 45, 46, 175,
  48, 177, 178, 51, 180, 53, 54, 183, 184, 57, 58, 187, 60, 189, 190, 63,
  192, 65, 66, 195, 68, 197, 198, 71, 72, 201, 202, 75, 204, 77, 78, 207,
  80, 209, 210, 83, 212, 85, 86, 215, 216, 89, 90, 219, 92, 221, 222, 95,
  96, 225, 226, 99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
  240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
]);

// Exact little-endian grid byte tables from llama.cpp/ggml/src/ggml-common.h
const IQ2XXS_GRID = new Uint8Array(
  Buffer.from(
    'CAgICAgICAgrCAgICAgICBkZCAgICAgICCsICAgICAgrKwgICAgICBkIGQgICAgICBkZCAgICAgICCsICAgICCsIKwgICAgICCsrCAgICAgrKysICAgICBkICBkICAgICBkIGQgICAgICBkZCAgICAgrGRkICAgIGQgrGQgICAgIGSsZCAgICAgICCsICAgIKwgIKwgICAgrKwgrCAgICCsIKysICAgIGQgICBkICAgIGQgIGQgICAgIGQgZCAgIGRkZCBkICAgICAgZGQgICAgZCCsZCAgICCsZKxkICAgICAgIKwgICCsICAgrCAgIKwgrCCsICAgrCAgrKwgICBkICAgIGQgICBkICAgZCAgICBkICBkICBkIKwgIGQgICBkrCAgZCAgICAgZCBkICCsICBkIGQgICCsIGQgZCAgICCsZCBkICBkICCsIGQgICBkIKwgZCAgICBkrCBkICAgZKysIGQgICAgICBkZCAgrCAgIGRkICAgrCAgZGQgICAgrCBkZCAgrGQgZGRkICBkrKxkZGQgICAgIKxkZCAgZCBkrGRkICBkrCAgrGQgICAgZCCsZCAgICAgZKxkICAgZCCsrGQgICBkrKysZCAgICAgICCsICBkZCAgIKwgICCsICAgrCAgIGRkICCsICAgrKwgIKwgIGQgIGQgrCAgIGQgZCCsICAgIGRkIKwgIKwgZGQgrCAgIKwgrCCsICAgZCAgZKwgICAgIGRkrCAgrCAgIKysICAgZGQgrKwgIGQgICAgIGQgIGQgICAgZCAgIGQgICBkIGQgrCAgIGQgICAgZCAgZCAgIKxkICBkICBkIKwgIGQgICBkrCAgZCBkZGSsICBkICAgICBkIGQgIKwgIGQgZCAgIKwgZCBkICAgZGRkIGQgrKxkZGQgZCAgICCsZCBkICBkrCCsIGQgZGQgZKwgZCAgICAgIGRkICCsICAgZGQgICCsICBkZCBkZKwgIGRkIGSsIGQgZGQgICAgrCBkZCAgrGQgZGRkIKwgrGRkZGQgICAgIKxkZCCsZGQgrGRkIGQgICAgrGQgIGQgICCsZCAgIGQgIKxkICAgIGQgrGQgZCAgrCCsZCAgICAgZKxkIGRkICBkrGQgICCsrGSsZCBkIGRkrKxkICAgICAgIKwgrCAgICAgrCCsrCAgICCsICBkIGQgIKwgZCCsZCAgrCAgICCsICCsIKwgIKwgIKwgZKysIGQgrCAgrCBkZCCsICAgICCsIKwgrCAgIKwgrCBkICAgIGSsICBkICAgZKwgICBkICBkrCAgICBkIGSsIKxkZGQgZKwgICAgIGRkrCBkICBkZGSsICBkrGRkZKwgICBkrKxkrCAgrCAgIKysICAgrCAgrKwgIGRkrCCsrCAgZCBkrKysIGQgICAgICBkIGQgICAgIGQgIGQgICAgZCCsZCAgICBkZCCsICAgIGQgZKwgICAgZCAgIGQgICBkIKwgZCAgIGSsZGRkICAgZCAgrGQgICBkZCAgrCAgIGQgZCCsICAgZCAgZKwgICBkICAgIGQgIGQgIKwgZCAgZGQgrGRkICBkICAgrGQgIGRkZCCsZCAgZGQgICCsICBkICBkIKwgIGQgrCBkrCAgZKxkZGSsICBkIKysZKwgIGQgICAgIGQgZCCsICAgZCBkICCsICBkIGQgICCsIGQgZGSsZKwgZCBkrCBkIGRkIGQgZKwgZGQgZCAgICCsZCBkZCAgICCsIGQgZCAgIKwgZCAgZCAgrCBkICAgZCCsIGRkZCBkIKwgZCAgICBkrCBkIKxkZGSsIGRkIKxkZKwgZKwgIKxkrCBkZGQgZKysIGQgIGSsrKwgZCAgICAgIGRkIKwgICAgZGRkIGQgICBkZGSsZCAgIGRkICCsICAgZGQgICCsICBkZCCsIKwgIGRkIGQgIGQgZGSsICBkZCBkZCBkrKxkIGRkZCBkrKwgZGQgIGSsIGRkZKwgZKwgZGRkrKwgIGRkZGRkICAgrGRkZCBkZGSsZGRkICAgICCsZGRkIGQgIKxkZGSsZCAgrGRkIGSsZCCsZGQgICBkZKxkZCCsICCsrGRkIGQgICAgrGQgIGQgICCsZCAgIGQgIKxkIKysZCAgrGQgICAgZCCsZGRkZGRkIKxkIKxkIKwgrGQgIKxkrCCsZCAgICAgZKxkZGQgICBkrGQgIGQgZGSsZKwgZCBkZKxkIGQgrGRkrGSsICBkIKysZCAgICAgICCsrCAgICAgIKysrCAgICAgrGQgIGQgICCsrCAgrCAgIKwgZCAgZCAgrCCsZCBkICCsICAgZGQgIKxkIGQgrCAgrGQgICAgZCCsIGQgICBkIKwgIGQgIGQgrGRkZCAgZCCsICAgZCBkIKwgIKxkIGQgrCAgICBkZCCsrGQgZGRkIKwgZGSsZGQgrGSsICCsZCCsICAgZKxkIKwgIKxkrGQgrKwgICAgrCCsIGQgIGSsIKxkIGQgrKwgrCBkICAgIGSsICBkICAgZKwgZKwgICBkrCAgIGQgIGSsZCCsrCAgZKysZGQgZCBkrCAgIKxkIGSsZGQgZKwgZKwgICAgIGRkrKwgrCAgZGSsIGQgZCBkZKxkIGRkZGRkrGQgIKwgrGSsICCsIGSsZKysICAgICCsrCAgZGQgIKysZGQgrCAgrKxkrCAgZCCsrCAgICCsIKysIKxkICBkrKwgIGRkIKysrCBkICBkrKys=',
    'base64'
  )
);

const IQ2XS_GRID = new Uint8Array(
  Buffer.from(
    'CAgICAgICAgrCAgICAgICBkZCAgICAgICCsICAgICAgrKwgICAgICBkIGQgICAgICBkZCAgICAgrGRkICAgICBkrGQgICAgICAgrCAgICAgrCCsICAgICBkZKwgICAgICCsrCAgICAgZCAgZCAgICAgZCBkICAgIKxkIGQgICAgZKwgZCAgICAgIGRkICAgIKwgZGQgICAgZGRkZCAgICAgrGRkICAgIGQgrGQgICAgIGSsZCAgICAgICCsICAgIKwgIKwgICAgZGQgrCAgICAgrCCsICAgIGQgZKwgICAgIGRkrCAgICBkrGSsICAgICAgrKwgICAgZCAgIGQgICAgZCAgZCAgIKxkICBkICAgZKwgIGQgICAgIGQgZCAgIKwgZCBkICAgZGRkIGQgICAgrGQgZCAgIKysZCBkICAgZCCsIGQgICAgZKwgZCAgICAgIGRkICAgrCAgZGQgICBkZCBkZCAgICCsIGRkICAgZCBkZGQgICAgZGRkZCAgICAgrGRkICAgIKysZGQgICBkICCsZCAgICBkIKxkICAgICBkrGQgICAgICAgrCAgIKwgICCsICAgZGQgIKwgICAgrCAgrCAgIGQgZCCsICAgIGRkIKwgICAgIKwgrCAgIGQgIGSsICAgIGQgZKwgICAgIGRkrCAgIGRkZGSsICAgICAgrKwgICCsrCCsrCAgIGQgICAgZCAgIGQgICBkICCsZCAgIGQgIGSsICAgZCAgICBkICBkICCsIGQgIGQgIGRkZCAgZCAgIKxkICBkICBkIKwgIGQgICBkrCAgZCAgICAgZCBkICCsICBkIGQgIGRkIGQgZCAgIKwgZCBkICBkIGRkIGQgICBkZGQgZCAgrGRkZCBkICAgIKxkIGQgIGQgIKwgZCAgIGQgrCBkICAgIGSsIGQgICAgICBkZCAgrCAgIGRkICBkZCAgZGQgICCsICBkZCAgZCBkIGRkICAgZGQgZGQgICAgrCBkZCAgZCAgZGRkICAgZCBkZGQgICAgZGRkZCAgZCCsZGRkICAgICCsZGQgIGQgICCsZCAgIGQgIKxkICAgIGQgrGQgIKxkrCCsZCAgICAgZKxkICCsICBkrGQgICBkIKysZCAgICAgICCsICCsICAgIKwgIGRkICAgrCAgIKwgICCsICCsrCAgIKwgIGQgZCAgrCAgIGRkICCsICAgIKwgIKwgIGRkrCAgrCAgZCAgZCCsICAgZCBkIKwgICAgZGQgrCAgIKxkZCCsICAgICCsIKwgICAgrKwgrCAgrKysrCCsICBkICAgZKwgICBkICBkrCAgICBkIGSsICAgICBkZKwgIGQgIKxkrCAgZKwgrGSsICAgICAgrKwgICAgrCCsrCAgIKysIKysICCsZGSsrKwgICAgrKysrCAgZCAgICAgZCAgZCAgICBkIKxkICAgIGQgZKwgICAgZCAgIGQgICBkIKwgZCAgIGQgZGRkICAgZCAgrGQgICBkIGQgrCAgIGQgIGSsICAgZCAgICBkICBkIKwgIGQgIGQgZGQgZCAgZCAgrCBkICBkIGQgZGQgIGQgIGRkZCAgZCAgIKxkICBkIKysrGQgIGQgZCAgrCAgZCAgZCCsICBkICAgZKwgIGQgICAgIGQgZCCsICAgZCBkIGRkICBkIGQgIKwgIGQgZCBkIGQgZCBkICBkZCBkIGQgICCsIGQgZCBkICBkZCBkICBkIGRkIGQgICBkZGQgZCAgICCsZCBkICBkZKxkIGQgrGRkrGQgZCBkICAgrCBkICBkICCsIGQgrGQgIKwgZCAgIGQgrCBkICAgIGSsIGQgICCsZKwgZCAgICAgIGRkIKwgICAgZGQgZGQgICBkZCAgrCAgIGRkIGQgZCAgZGQgIGRkICBkZCAgIKwgIGRkIGQgIGQgZGQgIGQgZCBkZCBkrCBkIGRkICAgZGQgZGQgIGSsZCBkZCAgICCsIGRkIGQgICBkZGQgIGQgIGRkZCAgIGQgZGRkICAgIGRkZGQgICAgIKxkZCAgZGQgrGRkIGSsIGSsZGQgZCAgICCsZCAgZCAgIKxkICAgZCAgrGQgrCBkICCsZCAgICBkIKxkICBkZGQgrGQgrGQgrCCsZCAgICAgZKxkIGRkICBkrGQgrGSsZGSsZCBkIGRkrKxkIGSsrKysrGQgICAgICAgrCCsICAgICCsIGRkICAgIKwgIKwgICAgrCCsrCAgICCsIGQgZCAgIKwgIGRkICAgrCAgIKwgICCsIGQgIGQgIKwgIGQgZCAgrCAgIGRkICCsICAgIKwgIKwgICCsrCAgrCBkICAgZCCsICBkICBkIKwgICBkIGQgrCAgICBkZCCsICCsIGRkIKwgZGSsZGQgrCAgICAgrCCsIKwgrCCsIKwgICAgrKwgrCAgrKysrCCsIGQgICAgZKwgIGQgICBkrCAgIGQgIGSsIGSsrCAgZKwgICAgZCBkrCAgICAgZGSsIGQgIGRkZKwgrCBkZGRkrCBkrGSsZGSsIGQgICCsZKwgrKxkIKxkrCCsZKysrGSsICAgICAgrKwgIKwgICCsrCCsrCAgIKysICAgrCAgrKwgZGRkZCCsrCAgrCCsIKysIKwgrKwgrKwgIKysZGSsrCAgIGSsZKysICCsICCsrKwgICCsIKysrCCsICCsrKysICCsIKysrKwgrKwgrKysrCBkICAgICAgZCBkICAgICBkrGQgICAgIGRkrCAgICAgZCAgZCAgICBkrCBkICAgIGRkZGQgICAgZCCsZCAgICBkZCCsICAgIGQgZKwgICAgZCAgIGQgICBkrCAgZCAgIGRkZCBkICAgZCCsIGQgICBkrKwgZCAgIGRkIGRkICAgZCBkZGQgICBkICCsZCAgIGRkZKxkICAgZGQgIKwgICBkIGQgrCAgIGQgIGSsICAgZCAgICBkICBkrCAgIGQgIGRkZCAgZCAgZCCsICBkICBkZCBkIGQgIGQgZGQgZCAgZCAgrCBkICBkZCAgZGQgIGQgZCBkZCAgZCAgZGRkICBkICAgrGQgIGRkZCCsZCAgZKwgrKxkICBkZCAgIKwgIGQgZCAgrCAgZCAgZCCsICBkrCBkIKwgIGRkrKwgrCAgZCAgIGSsICBkICAgICBkIGSsICAgIGQgZGRkICAgZCBkIKwgICBkIGRkIGQgIGQgZCBkZCAgZCBkZKxkICBkIGQgIKwgIGQgZGQgIGQgZCBkIGQgZCBkIGQgIGRkIGQgZCAgIKwgZCBkIGRkrCBkIGRkICAgZGQgZCBkICBkZCBkICBkIGRkIGQgZKwgZGQgZCAgIGRkZCBkrKxkrGRkIGQgICAgrGQgZKysICCsZCBkIGQgZKxkIGQgIGRkrGQgZGQgICAgrCBkIGQgICCsIGQgIGQgIKwgZCAgIGQgrCBkZGQgZCCsIGQgZGRkIKwgZKwgrGQgrCBkICAgIGSsIGRkIGQgZKwgZCBkIGRkrCBkICBkZGSsIGRkrKxkZKwgZCBkICCsrCBkICAgICAgZGSsICAgICBkZGRkICAgIGRkIKwgICAgZGRkIGQgICBkZCBkZCAgIGRkICCsICAgZGQgrKwgICBkZGQgIGQgIGRkIGQgZCAgZGQgIGRkICBkZCAgIKwgIGRkZCAgIGQgZGQgZCAgZCBkZCAgZCBkIGRkZGRkIGQgZGQgICBkZCBkZKwgIGRkIGRkICAgIKwgZGQgZCBkrCBkZKysrKysIGRkZCAgICBkZGQgZCAgIGRkZCAgZCAgZGRkZCCsICBkZGQgICBkIGRkZCAgrGQgZGRkZCAgrCBkZGRkIKysIGRkZCAgICBkZGRkIKwgIGRkZGQgICCsZGRkZCCsIKxkZGRkZCCsIKxkZGQgrKxkrGRkZGQgrKysZGRkICAgICCsZGQgZGQgIKxkZGQgIGQgrGRkICBkZCCsZGRkrGSsIKxkZKysZCBkrGRkICAgZGSsZGSsICBkZKxkZGRkIKysrGRkZCAgICAgrGQgZCAgICCsZCAgZCAgIKxkICAgZCAgrGQgZGRkICCsZKwgrGQgIKxkrGQgrCAgrGRkrKysICCsZCAgICBkIKxkIGSsIKwgrGSsrCAgrCCsZKwgZKysIKxkICAgICBkrGSsZGQgIGSsZCAgZCBkZKxkICAgZGRkrGRkZCBkZGSsZCBkrKxkZKxkZCAgICCsrGSsrKxkIKysZGRkrCBkrKxkrGQgIKysrGQgZGRkrKysZKwgrGSsrKxkICAgICAgIKysICAgICAgrGRkICAgICCsIKwgICAgIKxkIGQgICAgrCBkZCAgICCsICCsICAgIKysrKwgICAgrGQgIGQgICCsIGQgZCAgIKwgIGRkICAgrCAgIKwgICCsrCAgrCAgIKwgrKysICAgrKysrKwgICCsZCAgIGQgIKwgZCAgZCAgrKxkICBkICCsICBkIGQgIKwgICBkZCAgrGQgZGRkICCsZKxkZGQgIKwgICAgrCAgrCAgrCCsICCsICAgrKwgIKysICCsrCAgrCAgrKysICCsIKysrKwgIKxkICAgIGQgrCBkICAgZCCsICBkICBkIKysIGQgIGQgrGRkZCAgZCCsICAgZCBkIKwgIKxkIGQgrGSsIKwgZCCsICAgIGRkIKwgZCBkZGQgrGRkrKxkZCCsIKxkIKxkIKysrKxkrGQgrCAgICAgrCCsIKwgICCsIKxkZKwgIKwgrKysZGQgrCCsICAgrCCsIKysICCsIKwgrCCsrKwgrCCsrGQgIGSsIKysIKwgrKwgrCAgIKysrCCsIKwgrKysIKysZGSsrKwgrCCsrKysrCCsZCAgICAgZKwgZCAgICBkrCAgZCAgIGSsICAgZCAgZKysZGRkICBkrCBkIKwgIGSsICAgIGQgZKysIKwgZCBkrCBkrGRkIGSsrGRkZKwgZKxkrCCsrCBkrCAgICAgZGSsZGQgICBkZKwgZCBkIGRkrCAgZGQgZGSsIKxkZCBkZKxkrKwgZGRkrCAgZKxkZGSsrCBkrGRkZKxkICBkrGRkrGQgZGQgrGSsrGSsrCCsZKxkrCBkZKxkrGRkZCCsrGSsICCsZKysZKwgICAgICCsrKwgICAgIKysIKwgICAgrKysrCAgICCsrCAgrCAgIKysrKysICAgrKwgIKysICCsrGQgZGRkIKysZKxkZGQgrKysZKysZCCsrCAgICCsIKysrCAgIKwgrKwgrCAgrCCsrKysrCCsIKysICAgrKwgrKwgIKysrCCsrCAgIGQgZKysZGRkrCBkrKxkZKxkrGSsrCCsZKysZKysrKwgICCsrKwgIKwgIKysrKwgrCAgrKysIKysICCsrKwgIKysIKysrCCsrKwgrKysIGQgIGSsrKwgZCCsZKysrKxkIKxkrKysIKysIKysrKysrKwgrKysrGQgZKysrKysrKysrKysrKw==',
    'base64'
  )
);

const IQ2S_GRID = new Uint8Array(
  Buffer.from(
    'CAgICAgICAgrCAgICAgICBkZCAgICAgICCsICAgICAgrKwgICAgICBkIGQgICAgICBkZCAgICAgrGRkICAgICBkrGQgICAgICAgrCAgICAgrCCsICAgICBkZKwgICAgICCsrCAgICAgZCAgZCAgICAgZCBkICAgIKxkIGQgICAgZKwgZCAgICAgIGRkICAgIKwgZGQgICAgZGRkZCAgICAgrGRkICAgIGQgrGQgICAgIGSsZCAgICCsZKxkICAgIGSsrGQgICAgICAgrCAgICCsICCsICAgIGRkIKwgICAgIKwgrCAgICBkIGSsICAgICBkZKwgICAgICCsrCAgICBkZKysICAgIKysrKwgICAgZCAgIGQgICAgZCAgZCAgIKxkICBkICAgZKwgIGQgICAgIGQgZCAgIKwgZCBkICAgZGRkIGQgICAgrGQgZCAgIGQgrCBkICAgIGSsIGQgICAgICBkZCAgIKwgIGRkICAgZGQgZGQgICAgrCBkZCAgIGQgZGRkICAgIGRkZGQgICCsZGRkZCAgIGSsZGRkICAgICCsZGQgICBkZKxkZCAgICCsrGRkICAgZCAgrGQgICAgZCCsZCAgICAgZKxkICAgrCBkrGQgICBkZGSsZCAgIGQgrKxkICAgIGSsrGQgICAgICAgrCAgIKwgICCsICAgZGQgIKwgICAgrCAgrCAgIGQgZCCsICAgIGRkIKwgICAgIKwgrCAgIKysrCCsICAgZCAgZKwgICAgZCBkrCAgIKxkIGSsICAgZKwgZKwgICAgIGRkrCAgIGRkZGSsICAgICAgrKwgICBkZCCsrCAgIKysIKysICAgIGRkrKwgICCsIKysrCAgIGQgICAgZCAgIGQgICBkICCsZCAgIGQgIGSsICAgZCAgICBkICBkICCsIGQgIGQgIGRkZCAgZCAgIKxkICBkICBkIKwgIGQgICBkrCAgZCAgrGSsICBkICBkrKwgIGQgICAgIGQgZCAgrCAgZCBkICBkZCBkIGQgICCsIGQgZCAgrKwgZCBkICBkIGRkIGQgICBkZGQgZCAgrGRkZCBkICBkrGRkIGQgICAgrGQgZCAgrCCsZCBkICBkZKxkIGQgIGQgIKwgZCAgIGQgrCBkICCsZCCsIGQgIGSsIKwgZCAgICBkrCBkICBkZGSsIGQgICCsZKwgZCAgZCCsrCBkICAgZKysIGQgICAgICBkZCAgrCAgIGRkICBkZCAgZGQgICCsICBkZCAgrKwgIGRkICBkIGQgZGQgICBkZCBkZCAgrGRkIGRkICBkrGQgZGQgICAgrCBkZCAgZGSsIGRkICAgrKwgZGQgIGQgIGRkZCAgIGQgZGRkICCsZCBkZGQgIGSsIGRkZCAgICBkZGRkICCsIGRkZGQgIGRkZGRkZCAgIKxkZGRkICBkIKxkZGQgICBkrGRkZCAgICAgrGRkICCsICCsZGQgIGRkIKxkZCAgIKwgrGRkICBkIGSsZGQgICBkZKxkZCAgICCsrGRkICBkICAgrGQgICBkICCsZCAgrGQgIKxkICBkrCAgrGQgICAgZCCsZCAgZGRkIKxkICAgICBkrGQgIGRkIGSsZCAgIKwgZKxkICBkIGRkrGQgICBkZGSsZCAgICCsZKxkICBkICCsrGQgICBkIKysZCAgICBkrKxkICAgICAgIKwgIKwgICAgrCAgZGQgICCsICAgrCAgIKwgIGQgZCAgrCAgIGRkICCsICCsZGQgIKwgIGSsZCAgrCAgICCsICCsICBkZKwgIKwgIKysrCAgrCAgZCAgZCCsICAgZCBkIKwgIKxkIGQgrCAgZKwgZCCsICAgIGRkIKwgIKwgZGQgrCAgZGRkZCCsICAgrGRkIKwgIGQgrGQgrCAgIGSsZCCsICAgICCsIKwgIGRkIKwgrCAgIGRkrCCsICCsrKysIKwgIGQgICBkrCAgIGQgIGSsICAgIGQgZKwgIKwgZCBkrCAgZGRkIGSsICAgrGQgZKwgIGQgrCBkrCAgICAgZGSsICBkZCBkZKwgICCsIGRkrCAgZCBkZGSsICAgZGRkZKwgICAgrGRkrCAgZCAgrGSsICAgIGSsZKwgICAgICCsrCAgZCBkIKysICAgZGQgrKwgIKwgrCCsrCAgIKysIKysICCsrKwgrKwgICAgZGSsrCAgZKxkrKysICBkICAgICBkICBkICAgIGQgrGQgICAgZCBkrCAgICBkICAgZCAgIGQgrCBkICAgZCBkZGQgICBkICCsZCAgIGQgZCCsICAgZCAgZKwgICBkIKxkrCAgIGQgICAgZCAgZCCsICBkICBkIGRkIGQgIGQgIKwgZCAgZCBkIGRkICBkICBkZGQgIGQgrGRkZCAgZCBkrGRkICBkICAgrGQgIGQgrCCsZCAgZCBkZKxkICBkICCsrGQgIGQgZCAgrCAgZCAgZCCsICBkIKxkIKwgIGQgICBkrCAgZCBkZGSsICBkICCsZKwgIGQgZCCsrCAgZCAgZKysICBkICAgICBkIGQgrCAgIGQgZCBkZCAgZCBkICCsICBkIGQgrKwgIGQgZCBkIGQgZCBkICBkZCBkIGQgrGRkIGQgZCBkrGQgZCBkICAgrCBkIGQgrCCsIGQgZCBkZKwgZCBkICCsrCBkIGQgZCAgZGQgZCAgZCBkZCBkIKxkIGRkIGQgZKwgZGQgZCAgIGRkZCBkIKwgZGRkIGQgZGRkZGQgZCAgrGRkZCBkIGQgrGRkIGQgIGSsZGQgZCAgICCsZCBkIKwgIKxkIGQgZGQgrGQgZCAgrCCsZCBkIGQgZKxkIGQgIGRkrGQgZCBkICAgrCBkICBkICCsIGQgZKwgIKwgZCAgIGQgrCBkIGRkZCCsIGQgZCCsIKwgZCAgZKwgrCBkICAgIGSsIGQgZGQgZKwgZCBkIGRkrCBkICBkZGSsIGQgZCAgrKwgZCAgZCCsrCBkICAgZKysIGQgICAgICBkZCCsICAgIGRkIGRkICAgZGQgIKwgICBkZCBkIGQgIGRkICBkZCAgZGQgrGRkICBkZCBkrGQgIGRkICAgrCAgZGQgZGSsICBkZCAgrKwgIGRkIGQgIGQgZGQgIGQgZCBkZCCsZCBkIGRkIGSsIGQgZGQgICBkZCBkZCCsIGRkIGRkIGRkZGQgZGQgIKxkZCBkZCBkIKxkIGRkICBkrGQgZGQgICAgrCBkZCCsICCsIGRkIGRkIKwgZGQgIKwgrCBkZCBkIGSsIGRkICBkZKwgZGQgICCsrCBkZCBkICAgZGRkICBkICBkZGQgrGQgIGRkZCBkrCAgZGRkICAgZCBkZGQgrCBkIGRkZCBkZGQgZGRkICCsZCBkZGQgZCCsIGRkZCAgZKwgZGRkICAgIGRkZGQgrCAgZGRkZCBkZCBkZGRkICCsIGRkZGQgZCBkZGRkZCAgZGRkZGRkICAgrGRkZGQgZCAgrGRkZCAgZCCsZGRkICAgZKxkZGQgICAgIKxkZCBkZCAgrGRkICCsICCsZGQgZCBkIKxkZCAgZGQgrGRkICAgrCCsZGQgZCAgZKxkZCAgZCBkrGRkICAgZGSsZGQgICAgrKxkZCCsrKysrGRkIGQgICAgrGQgIGQgICCsZCCsZCAgIKxkIGSsICAgrGQgICBkICCsZCBkZGQgIKxkICCsZCAgrGQgZCCsICCsZCAgICBkIKxkIKwgIGQgrGQgZGQgZCCsZCAgrCBkIKxkIGQgZGQgrGQgIGRkZCCsZCAgIKxkIKxkIGQgIKwgrGQgIGQgrCCsZCAgICAgZKxkIKwgICBkrGQgZGQgIGSsZCAgrCAgZKxkIGQgZCBkrGQgIGRkIGSsZCAgIKwgZKxkIGQgIGRkrGQgIGQgZGSsZCAgIGRkZKxkIGSsrGRkrGQgrCCsrGSsZCAgZCAgrKxkICAgZCCsrGQgICAgZKysZCCsZGRkrKxkICAgICAgIKwgrCAgICAgrCBkZCAgICCsICCsICAgIKwgZCBkICAgrCAgZGQgICCsIKxkZCAgIKwgZKxkICAgrCAgIKwgICCsIGRkrCAgIKwgrKysICAgrCBkICBkICCsICBkIGQgIKwgICBkZCAgrCCsIGRkICCsIGRkZGQgIKwgIGSsZCAgrCAgICCsICCsIKysIKwgIKwgIGRkrCAgrCCsrKysICCsIGQgICBkIKwgIGQgIGQgrCAgIGQgZCCsIKwgZCBkIKwgZGRkIGQgrCBkIKwgZCCsICAgIGRkIKwgrCAgZGQgrCBkZCBkZCCsIGQgZGRkIKwgIGRkZGQgrCAgIKxkZCCsIGQgIKxkIKwgIGQgrGQgrCAgIGSsZCCsICAgICCsIKwgrKwgIKwgrCCsIKwgrCCsICCsrCCsIKwgrKysIKwgrCAgZCBkrCCsICAgZGSsIKwgIKwgrKwgrCCsrCCsrCCsICCsrKysIKwgZCAgICBkrCAgZCAgIGSsIKxkICAgZKwgZKwgICBkrCAgIGQgIGSsIGRkZCAgZKwgIKxkICBkrCBkIKwgIGSsICBkrCAgZKwgICAgZCBkrCCsICBkIGSsIGRkIGQgZKwgIKwgZCBkrCBkIGRkIGSsICBkZGQgZKwgICCsZCBkrCBkICCsIGSsICBkIKwgZKwgICBkrCBkrCAgICAgZGSsIGRkICBkZKwgIKwgIGRkrCBkIGQgZGSsICBkZCBkZKwgICCsIGRkrCBkICBkZGSsICBkIGRkZKwgICBkZGRkrCCsZKxkZGSsICAgIKxkZKwgZCAgIKxkrCAgZCAgrGSsICAgZCCsZKwgICAgZKxkrCBkrGRkrGSsICAgICAgrKwgZGQgICCsrCBkIGQgIKysICBkZCAgrKwgZCAgZCCsrCAgZCBkIKysICAgZGQgrKwgrKwgrCCsrCCsrKysIKysIGQgICBkrKwgIGQgIGSsrCAgIGQgZKysIGRkZKxkrKwgrKwgIKysrCCsIKwgrKysICBkrGSsrKwgIKwgrKysrCCsrCCsrKysIGQgICAgICBkIGQgICAgIGSsZCAgICAgZGSsICAgICBkICBkICAgIGSsIGQgICAgZGRkZCAgICBkIKxkICAgIGSsrGQgICAgZGQgrCAgICBkIGSsICAgIGSsZKwgICAgZCAgIGQgICBkrCAgZCAgIGRkZCBkICAgZCCsIGQgICBkrKwgZCAgIGRkIGRkICAgZCBkZGQgICBkrGRkZCAgIGRkrGRkICAgZCAgrGQgICBkrCCsZCAgIGRkZKxkICAgZGQgIKwgICBkIGQgrCAgIGQgIGSsICAgZGRkZKwgICBkIKxkrCAgIGRkIKysICAgZCBkrKwgICBkICAgIGQgIGSsICAgZCAgZGRkICBkICBkIKwgIGQgIGRkIGQgZCAgZCBkZCBkICBkrGRkIGQgIGRkrGQgZCAgZCAgrCBkICBkrCCsIGQgIGRkZKwgZCAgZGQgIGRkICBkIGQgZGQgIGSsZCBkZCAgZGSsIGRkICBkICBkZGQgIGSsIGRkZCAgZGRkZGRkICBkIKxkZGQgIGRkIKxkZCAgZCBkrGRkICBkICAgrGQgIGSsICCsZCAgZGRkIKxkICBkIKwgrGQgIGRkIGSsZCAgZCBkZKxkICBkICCsrGQgIGRkICAgrCAgZCBkICCsICBkICBkIKwgIGSsIGQgrCAgZGRkZCCsICBkIKxkIKwgIGQgZKwgrCAgZCAgIGSsICBkZGQgZKwgIGQgrCBkrCAgZGQgZGSsICBkIGRkZKwgIGQgIKxkrCAgZGQgIKysICBkIGQgrKwgIGQgICAgIGQgZKwgICAgZCBkZGQgICBkIGQgrCAgIGQgZKysICAgZCBkZCBkICBkIGQgZGQgIGQgZKxkZCAgZCBkZKxkICBkIGQgIKwgIGQgZKwgrCAgZCBkZGSsICBkIGQgrKwgIGQgZGQgIGQgZCBkIGQgZCBkIGSsZCBkIGQgZGSsIGQgZCBkICBkZCBkIGSsIGRkIGQgZGRkZGQgZCBkIKxkZCBkIGRkIKxkIGQgZCBkrGQgZCBkICAgrCBkIGSsICCsIGQgZGRkIKwgZCBkIKwgrCBkIGRkIGSsIGQgZCBkZKwgZCBkICCsrCBkIGRkICAgZGQgZCBkICBkZCBkrGQgIGRkIGRkrCAgZGQgZCAgZCBkZCBkrCBkIGRkIGRkZGQgZGQgZCCsZCBkZCBkZCCsIGRkIGQgZKwgZGQgZCAgIGRkZCBkrCAgZGRkIGRkZCBkZGQgZCCsIGRkZCBkZCBkZGRkIGQgZGRkZGQgZCAgrGRkZCBkrKysZGRkIGRkICCsZGQgZCBkIKxkZCBkICBkrGRkIGQgICAgrGQgZKwgICCsZCBkZGQgIKxkIGQgrCAgrGQgZGQgZCCsZCBkIGRkIKxkIGQgIKwgrGQgZGQgIGSsZCBkIGQgZKxkIGQgIGRkrGQgZCAgIKysZCBkZGSsrKxkIGRkICAgIKwgZCBkICAgrCBkZKwgICCsIGQgIGQgIKwgZKwgZCAgrCBkZGRkICCsIGQgrGQgIKwgZGQgrCAgrCBkIGSsICCsIGQgICBkIKwgZKwgIGQgrCBkZGQgZCCsIGQgrCBkIKwgZGQgZGQgrCBkIGRkZCCsIGQgIKxkIKwgZCBkIKwgrCBkICBkrCCsIGQgICAgZKwgZKwgICBkrCBkZGQgIGSsIGQgrCAgZKwgZGQgZCBkrCBkIGRkIGSsIGQgIKwgZKwgZGQgIGRkrCBkIGQgZGSsIGQgIGRkZKwgZCAgIKxkrCBkrGRkrGSsIGRkICAgrKwgZCBkICCsrCBkICBkIKysIGQgICBkrKwgZCAgICAgIGRkrCAgICAgZGRkZCAgICBkZCCsICAgIGRkZCBkICAgZGQgZGQgICBkZKxkZCAgIGRkZKxkICAgZGQgIKwgICBkZKwgrCAgIGRkZGSsICAgZGQgrKwgICBkZGQgIGQgIGRkIGQgZCAgZGSsZCBkICBkZGSsIGQgIGRkICBkZCAgZGSsIGRkICBkZGRkZGQgIGRkIKxkZCAgZGRkIKxkICBkZCBkrGQgIGRkICAgrCAgZGSsICCsICBkZGRkIKwgIGRkIKwgrCAgZGRkIGSsICBkZCBkZKwgIGRkZCAgIGQgZGQgZCAgZCBkZKxkICBkIGRkZKwgIGQgZGQgIGQgZCBkZKwgZCBkIGRkZGRkIGQgZGQgrGQgZCBkZGQgrCBkIGRkIGSsIGQgZGQgICBkZCBkZKwgIGRkIGRkZGQgZGQgZGQgrCBkZCBkZGQgZGRkIGRkIGRkZGQgZGQgIKxkZCBkZGQgIKxkIGRkIGQgrGQgZGQgIGSsZCBkZCAgICCsIGRkZGQgIKwgZGQgrCAgrCBkZGQgZCCsIGRkIGRkIKwgZGQgIKwgrCBkZGQgIGSsIGRkIGQgZKwgZGQgIGRkrCBkZGSsrGSsIGRkICAgrKwgZGRkICAgIGRkZCBkICAgZGRkrGQgICBkZGRkrCAgIGRkZCAgZCAgZGRkrCBkICBkZGRkZGQgIGRkZCCsZCAgZGRkZCCsICBkZGQgZKwgIGRkZCAgIGQgZGRkrCAgZCBkZGRkZCBkIGRkZCCsIGQgZGRkZCBkZCBkZGQgZGRkIGRkZCAgrGQgZGRkZCAgrCBkZGQgZCCsIGRkZCAgZKwgZGRkICAgIGRkZGSsICAgZGRkZGRkICBkZGRkIKwgIGRkZGRkIGQgZGRkZCBkZCBkZGRkICCsIGRkZGRkICBkZGRkZCBkIGRkZGRkICBkZGRkZGQgICCsZGRkZGQgICCsZGRkIGQgIKxkZGQgIGQgrGRkZKxkrCCsZGRkICAgZKxkZGQgICAgIKxkZKwgICAgrGRkZGQgICCsZGQgrCAgIKxkZGQgZCAgrGRkIGRkICCsZGQgIKwgIKxkZGQgIGQgrGRkIGQgZCCsZGQgIGRkIKxkZKysZGQgrGRkICAgrCCsZGRkICAgZKxkZCBkICBkrGRkICBkIGSsZGQgICBkZKxkZCAgICCsrGRkZKxkIKysZGRkZCCsrKxkZCCsrKysrGRkZCAgICAgrGQgZCAgICCsZKxkICAgIKxkICBkICAgrGSsIGQgICCsZGRkZCAgIKxkIKxkICAgrGRkIKwgICCsZCBkrCAgIKxkICAgZCAgrGRkZCBkICCsZCCsIGQgIKxkZCBkZCAgrGQgZGRkICCsZCAgrGQgIKxkIGQgrCAgrGQgIGSsICCsZCAgICBkIKxkrCAgIGQgrGRkZCAgZCCsZCCsICBkIKxkZCBkIGQgrGQgZGQgZCCsZCAgrCBkIKxkZCAgZGQgrGQgZCBkZCCsZCAgZGRkIKxkICAgrGQgrGRkrGSsZCCsZCBkICCsIKxkICBkIKwgrGQgICBkrCCsZKxkZGSsIKxkZCCsrKwgrGQgICAgIGSsZGRkICAgZKxkIKwgICBkrGRkIGQgIGSsZCBkZCAgZKxkICCsICBkrGRkICBkIGSsZCBkIGQgZKxkICBkZCBkrGQgICCsIGSsZGQgICBkZKxkIGQgIGRkrGQgIGQgZGSsZCAgIGRkZKxkrKwgZGRkrGQgrKxkZGSsZKwgZKxkZKxkICAgIKxkrGQgZGSsrGSsZGQgICAgrKxkIGQgICCsrGQgIGQgIKysZGRkrGQgrKxkIKxkrCCsrGQgICAgZKysZKysrCBkrKxkrCAgZKysrGRkIKysrKysZCAgICAgICCsrCAgICAgIKxkZCAgICAgrCCsICAgICCsZCBkICAgIKwgZGQgICAgrGSsZCAgICCsICCsICAgIKxkZKwgICAgrGQgIGQgICCsIGQgZCAgIKwgIGRkICAgrKwgZGQgICCsZGRkZCAgIKwgrGRkICAgrGQgrGQgICCsICAgrCAgIKxkZCCsICAgrGQgZKwgICCsIGRkrCAgIKxkICAgZCAgrCBkICBkICCsZKwgIGQgIKwgIGQgZCAgrKwgZCBkICCsZGRkIGQgIKwgrGQgZCAgrGQgrCBkICCsIGSsIGQgIKwgICBkZCAgrKwgIGRkICCsZGQgZGQgIKwgrCBkZCAgrGQgZGRkICCsIGRkZGQgIKxkICCsZCAgrCBkIKxkICCsICBkrGQgIKxkrKysZCAgrCAgICCsICCsZGQgIKwgIKysrCAgrCAgrGQgZCCsICCsIGRkIKwgIKxkICBkrCAgrCBkIGSsICCsICBkZKwgIKxkICAgIGQgrCBkICAgZCCsrGQgICBkIKxkrCAgIGQgrCAgZCAgZCCsrCBkICBkIKxkZGQgIGQgrCCsZCAgZCCsZCCsICBkIKwgICBkIGQgrKwgIGQgZCCsZGQgZCBkIKwgrCBkIGQgrGQgZGQgZCCsIGRkZCBkIKwgIKxkIGQgrGQgIKwgZCCsIGQgrCBkIKwgIGSsIGQgrCAgICBkZCCsrCAgIGRkIKxkZCAgZGQgrCCsICBkZCCsZCBkIGRkIKwgZGQgZGQgrCAgrCBkZCCsZCAgZGRkIKwgZCBkZGQgrCAgZGRkZCCsICAgrGRkIKysrCCsZGQgrGQgICCsZCCsIGQgIKxkIKwgIGQgrGQgrGSsrCCsZCCsICAgZKxkIKwgICAgIKwgrGRkICAgrCCsZCBkICCsIKwgZGQgIKwgrGQgIGQgrCCsIGQgZCCsIKwgIGRkIKwgrKwgrKwgrCCsZCAgIGSsIKwgZCAgZKwgrCAgIGRkrCCsZGSsZGSsIKysIKwgrKwgrCCsZGSsrCCsrKxkZKysIKysICCsrKwgrKwgrKysrCCsZCAgICAgZKwgZCAgICBkrGSsICAgIGSsICBkICAgZKysIGQgICBkrGRkZCAgIGSsIKxkICAgZKwgZKwgICBkrCAgIGQgIGSsrCAgZCAgZKxkZCBkICBkrCCsIGQgIGSsZCBkZCAgZKwgZGRkICBkrCAgrGQgIGSsZCAgrCAgZKwgZCCsICBkrCAgZKwgIGSsICAgIGQgZKxkZCAgZCBkrGQgZCBkIGSsIGRkIGQgZKxkICBkZCBkrCBkIGRkIGSsICBkZGQgZKysrGRkZCBkrGQgICCsIGSsIGQgIKwgZKwgIGQgrCBkrCAgIGSsIGSsrGSsrKwgZKwgICAgIGRkrKwgICAgZGSsZGQgICBkZKwgrCAgIGRkrGQgZCAgZGSsIGRkICBkZKwgIKwgIGRkrGQgIGQgZGSsIGQgZCBkZKwgIGRkIGRkrCAgIKwgZGSsrGRkrCBkZKxkICAgZGRkrCBkICBkZGSsICBkIGRkZKwgICBkZGRkrCCsZKxkZGSsZCCsrGRkZKwgICAgrGRkrKxkIGSsZGSsIGSsZKxkZKxkICAgIKxkrCBkICAgrGSsICBkICCsZKysZKwgIKxkrCAgIGQgrGSsZKysrCCsZKwgICAgZKxkrGSsIGRkrGSsrCBkZGSsZKwgIGSsrKxkrCAgICAgIKysZGQgICAgrKysrCAgICCsrCBkZCAgIKysrCCsICAgrKysrKwgICCsrGQgIGQgIKysIGQgZCAgrKwgIGRkICCsrKwgrKwgIKysrKysrCAgrKwgICBkZCCsrGRkrGRkIKysrCAgIKwgrKysrCAgrCCsrKwgrCCsIKysIKysIKwgrKysrKwgrCCsrKwgIKysIKysIKwgrKwgrKysrCCsrCCsrCCsrKysIKysZCAgICBkrKwgZCAgIGSsrCAgZCAgZKysICAgZCBkrKxkrCCsIGSsrCBkrKwgZKysICAgIGRkrKxkrGQgZGSsrGQgZGSsZKysrKwgICCsrKwgrKwgIKysrKwgrKwgrKysIGRkZGSsrKysZCCsZKysrCCsICCsrKysrKwgIKysrKwgIKwgrKysrKwgrCCsrKysIKysIKysrKwgrCCsrKysrKysrKysrKys=',
    'base64'
  )
);

const IQ3S_GRID = new Uint8Array(
  Buffer.from(
    'AQEBAQMBAQEFAQEBCwEBAQ8BAQEBAwEBAwMBAQUDAQEJAwEBDQMBAQEFAQEDBQEBCwUBAQcHAQEBCQEBBQkBAQsJAQEPCQEBAwsBAQcLAQEBDQEBBQ0BAQMPAQEJDwEBDw8BAQEBAwEDAQMBBQEDAQkBAwEBAwMBAwMDAQsDAwEBBQMBBwUDAQ8FAwEDBwMBCwcDAQkJAwEDDQMBCw0DAQUPAwEBAQUBAwEFAQsBBQEPAQUBAQMFAQcDBQENAwUBAwUFAQsFBQEBBwUBCQcFAQUJBQELCQUBDwkFAQMLBQEHCwUBAQ8FAQcPBQEHAQcBAwMHAQsDBwEBBQcBBQUHAQMHBwEHBwcBDQcHAQkJBwEBCwcBBQsHAQ8NBwEDDwcBCw8HAQEBCQEHAwkBDwMJAQMFCQEJBQkBBQcJAQEJCQEHCQkBAwsJAQEPCQEFAQsBCQELAQEFCwEFBQsBDQULAQcHCwEDCQsBCwkLAQ8JCwENDQsBBw8LAQ0BDQEDAw0BBwMNAQMHDQEFCw0BAw8NAQEBDwEFAQ8BCQEPAQEFDwEFBQ8BDQUPAQcHDwEBCw8BCQsPAQEBAQMDAQEDBQEBAwkBAQMBAwEDAwMBAwcDAQMLAwEDDwMBAwEFAQMFBQEDAwcBAwkHAQMNBwEDCQsBAw0LAQMDDQEDBQ8BAwEBAwMDAQMDBwEDAw0BAwMBAwMDCQMDAwMFAwMBBwMDBwcDAwMJAwMBCwMDBQsDAwEPAwMNDwMDAQEFAwUDBQMLAwUDDwMFAwEFBQMJBQUDBQcFAwEJBQMHCQUDCwsFAwENBQMFDwUDAwEHAwkBBwMPAQcDAQMHAwcDBwMDBQcDDwUHAwEHBwMJBwcDAwkHAwUNBwMBDwcDBwEJAwsBCQMFAwkDCQMJAwMHCQMHBwkDBQkJAw0JCQMBCwkDCQsJAwMBCwMBAwsDBwMLAwMFCwMBBwsDBQcLAwMLCwMBBQ0DCQUNAw8FDQMJCQ0DDQkNAwMBDwMHAQ8DAQMPAwUDDwMDBQ8DCwcPAwMJDwMFDQ8DAQ8PAwEBAQUDAQEFBwEBBQsBAQUPAQEFAQMBBQUDAQUJAwEFDQMBBQMFAQUHBQEFDwUBBQEHAQUFBwEFAwkBBQcJAQULCQEFAQsBBQULAQUPDQEFAQ8BBQcPAQULDwEFAQEDBQUBAwUBAwMFBwMDBQ8DAwUFBQMFCwUDBQMHAwUJBwMFBQkDBQMLAwUDAQUFCQEFBQ8BBQUDBQUFBwUFBQEHBQUPBwUFAwkFBQcLBQUPCwUFAw8FBQkPBQUBAQcFBQEHBQsBBwUDAwcFBQUHBQkFBwUDBwcFBwcHBQUJBwUBCwcFDQ0HBQMBCQUPAQkFAQUJBQcFCQUFBwkFCwcJBQMJCQUFDwkFCw8JBQkBCwUDAwsFBQULBQ8HCwUBCQsFBwsLBQEPCwUBAQ0FBQENBQ8BDQUDBQ0FCwsNBQMNDQULAQ8FAwMPBQ0FDwUBBw8FBwkPBQELDwUFAQEHAwMBBwcDAQcLAwEHDwMBBwUFAQcDBwEHBwcBBwsHAQcFCQEHCQkBBw8JAQcDCwEHBw0BBwMPAQcDAQMHBwEDBwsBAwcJAwMHAwUDBwcFAwcBCQMHAQ0DBwUPAwcNDwMHAQEFBwUDBQcBBQUHBQcFBwkHBQcBCwUHAwEHBwEDBwcJAwcHAwUHBwcFBwcPBQcHAQcHBwMJBwcHCQcHDwkHBwsLBwcHDwcHBwEJBwMDCQcNAwkHBQUJBwMHCQcFCwkHAQ0JBwkNCQcDAQsHAQMLBwUDCwcLBQsHBQcLBwkJCwcNCwsHBw8LBw0DDQcDCQ0HAwEPBwcBDwcBBQ8HBQUPBwsHDwcBAQEJCQEBCQUDAQkBBQEJCQUBCQ8FAQkFBwEJAwkBCQELAQkBDwEJBQEDCQ8BAwkDAwMJBwMDCQUFAwkBBwMJCwcDCQcJAwkDCwMJCwsDCQMBBQkHAQUJAQMFCQsDBQkDBQUJBwcFCQEJBQkPCwUJBQ0FCQEPBQkJAQcJAwMHCQcDBwkBBQcJBQUHCQMHBwkLBwcJAQEJCQUBCQkJBQkJDwcJCQEJCQkDDwkJCwELCQ8BCwkDBQsJBQ0LCQcDDQkJBw0JAQ0NCQEDDwkLAw8JAQcPCQcJDwkDCw8JBQEBCwEDAQsJAwELBQUBCwEJAQsJCQELDwkBCwULAQsNDQELCQ8BCwMBAwsHAQMLCwEDCwUDAwsDBQMLBQcDCwUPAwsBAQULAwMFCwcFBQsBBwULDQcFCwcLBQsFAQcLDwEHCwEDBwsPBQcLCQkHCwMLBwsLDQcLBw8HCwMBCQsJAQkLAQUJCwUHCQsNCQkLBQMLCw0FCwsDCwsLBwsLCwUJDQsFAQ8LCQEPCwUFDwsDAwENBwMBDQsDAQ0DBwENBwcBDQENAQ0BAQMNAQUDDQ8FAw0JDQMNBQMFDQkHBQ0FCQUNCwsFDQUNBQ0BDwUNAQEHDQkDBw0DBQcNAQkHDQsFCQ0HCQkNBQ0JDQEBCw0HAQsNCQcLDQENCw0LAQ0NAQkNDQMDDw0HAw8NAQEBDwkBAQ8PAQEPAQUBDwUFAQ8NBwEPAQkBDwkLAQ8FDQEPBQEDDwMDAw8JBQMPBwkDDwsJAw8DAQUPCQEFDwEDBQ8NAwUPAwUFDwEHBQ8DCwUPBQEHDwUHBw8LBwcPBwsHDwMBCQ8LAQkPBwMJDwEFCQ8BCwkPBQULDwUJCw8FAQ0PAwcNDwEBDw8=',
    'base64'
  )
);

/** Dequantize a single GGML row of `ne0` elements into `dst`. */
export function dequantizeRow(type: GgmlType, src: Uint8Array, srcOffset: number, ne0: number, dst: Float32Array): void {
  switch (type) {
    case GgmlType.F32: {
      const dv = new DataView(src.buffer, src.byteOffset + srcOffset, ne0 * 4);
      for (let i = 0; i < ne0; i++) dst[i] = dv.getFloat32(i * 4, true);
      return;
    }
    case GgmlType.F16: {
      for (let i = 0; i < ne0; i++) {
        const p = srcOffset + i * 2;
        dst[i] = FP16_LUT[src[p] | (src[p + 1] << 8)];
      }
      return;
    }
    case GgmlType.BF16: {
      for (let i = 0; i < ne0; i++) {
        const p = srcOffset + i * 2;
        dst[i] = bf16ToFloat32(src[p] | (src[p + 1] << 8));
      }
      return;
    }
    case GgmlType.Q4_0: {
      const nb = ne0 / 32;
      for (let i = 0; i < nb; i++) {
        const bp = srcOffset + i * 18;
        const d = FP16_LUT[src[bp] | (src[bp + 1] << 8)];
        const outBase = i * 32;
        for (let j = 0; j < 16; j++) {
          const q = src[bp + 2 + j];
          dst[outBase + j] = ((q & 0x0f) - 8) * d;
          dst[outBase + 16 + j] = ((q >> 4) - 8) * d;
        }
      }
      return;
    }
    case GgmlType.Q4_1: {
      const nb = ne0 / 32;
      for (let i = 0; i < nb; i++) {
        const bp = srcOffset + i * 20;
        const d = FP16_LUT[src[bp] | (src[bp + 1] << 8)];
        const m = FP16_LUT[src[bp + 2] | (src[bp + 3] << 8)];
        const outBase = i * 32;
        for (let j = 0; j < 16; j++) {
          const q = src[bp + 4 + j];
          dst[outBase + j] = (q & 0x0f) * d + m;
          dst[outBase + 16 + j] = (q >> 4) * d + m;
        }
      }
      return;
    }
    case GgmlType.Q5_0: {
      const nb = ne0 / 32;
      for (let i = 0; i < nb; i++) {
        const bp = srcOffset + i * 22;
        const d = FP16_LUT[src[bp] | (src[bp + 1] << 8)];
        const qh =
          src[bp + 2] |
          (src[bp + 3] << 8) |
          (src[bp + 4] << 16) |
          (src[bp + 5] << 24);
        const outBase = i * 32;
        for (let j = 0; j < 16; j++) {
          const q = src[bp + 6 + j];
          const xh0 = ((qh >>> j) << 4) & 0x10;
          const xh1 = (qh >>> (j + 12)) & 0x10;
          dst[outBase + j] = (((q & 0x0f) | xh0) - 16) * d;
          dst[outBase + 16 + j] = (((q >> 4) | xh1) - 16) * d;
        }
      }
      return;
    }
    case GgmlType.Q8_0: {
      const nb = ne0 / 32;
      for (let i = 0; i < nb; i++) {
        const bp = srcOffset + i * 34;
        const d = FP16_LUT[src[bp] | (src[bp + 1] << 8)];
        const outBase = i * 32;
        for (let j = 0; j < 32; j++) {
          const q = src[bp + 2 + j];
          dst[outBase + j] = (q >= 128 ? q - 256 : q) * d;
        }
      }
      return;
    }
    case GgmlType.Q2_K: {
      const nb = ne0 / 256;
      for (let i = 0; i < nb; i++) {
        const bp = srcOffset + i * 84;
        const d = FP16_LUT[src[bp + 80] | (src[bp + 81] << 8)];
        const min = FP16_LUT[src[bp + 82] | (src[bp + 83] << 8)];
        let yIdx = i * 256;
        let qOff = bp + 16;
        let is = 0;
        for (let n = 0; n < 256; n += 128) {
          let shift = 0;
          for (let j = 0; j < 4; j++) {
            const sc1 = src[bp + is++];
            const dl1 = d * (sc1 & 0x0f);
            const ml1 = min * (sc1 >> 4);
            for (let l = 0; l < 16; l++) {
              dst[yIdx++] = dl1 * ((src[qOff + l] >> shift) & 3) - ml1;
            }
            const sc2 = src[bp + is++];
            const dl2 = d * (sc2 & 0x0f);
            const ml2 = min * (sc2 >> 4);
            for (let l = 0; l < 16; l++) {
              dst[yIdx++] = dl2 * ((src[qOff + 16 + l] >> shift) & 3) - ml2;
            }
            shift += 2;
          }
          qOff += 32;
        }
      }
      return;
    }
    case GgmlType.Q3_K: {
      const nb = ne0 / 256;
      const scales = new Int8Array(16);
      for (let i = 0; i < nb; i++) {
        const bp = srcOffset + i * 110;
        const hmBase = bp;
        const qBase = bp + 32;
        const scBase = bp + 96;
        const dAll = FP16_LUT[src[bp + 108] | (src[bp + 109] << 8)];

        const a0 = src[scBase] | (src[scBase + 1] << 8) | (src[scBase + 2] << 16) | (src[scBase + 3] << 24);
        const a1 = src[scBase + 4] | (src[scBase + 5] << 8) | (src[scBase + 6] << 16) | (src[scBase + 7] << 24);
        const tmp = src[scBase + 8] | (src[scBase + 9] << 8) | (src[scBase + 10] << 16) | (src[scBase + 11] << 24);
        const aux0 = (a0 & 0x0f0f0f0f) | (((tmp >>> 0) & 0x03030303) << 4);
        const aux1 = (a1 & 0x0f0f0f0f) | (((tmp >>> 2) & 0x03030303) << 4);
        const aux2 = ((a0 >>> 4) & 0x0f0f0f0f) | (((tmp >>> 4) & 0x03030303) << 4);
        const aux3 = ((a1 >>> 4) & 0x0f0f0f0f) | (((tmp >>> 6) & 0x03030303) << 4);
        const auxArr = [aux0, aux1, aux2, aux3];
        for (let k = 0; k < 4; k++) {
          const w = auxArr[k];
          scales[k * 4 + 0] = (w & 0xff) << 24 >> 24;
          scales[k * 4 + 1] = ((w >>> 8) & 0xff) << 24 >> 24;
          scales[k * 4 + 2] = ((w >>> 16) & 0xff) << 24 >> 24;
          scales[k * 4 + 3] = ((w >>> 24) & 0xff) << 24 >> 24;
        }

        let yIdx = i * 256;
        let qOff = qBase;
        let m = 1;
        let is = 0;
        for (let n = 0; n < 256; n += 128) {
          let shift = 0;
          for (let j = 0; j < 4; j++) {
            const dl1 = dAll * (scales[is++] - 32);
            for (let l = 0; l < 16; l++) {
              const qv = (src[qOff + l] >> shift) & 3;
              dst[yIdx++] = dl1 * (qv - ((src[hmBase + l] & m) ? 0 : 4));
            }
            const dl2 = dAll * (scales[is++] - 32);
            for (let l = 0; l < 16; l++) {
              const qv = (src[qOff + 16 + l] >> shift) & 3;
              dst[yIdx++] = dl2 * (qv - ((src[hmBase + 16 + l] & m) ? 0 : 4));
            }
            shift += 2;
            m <<= 1;
          }
          qOff += 32;
        }
      }
      return;
    }
    case GgmlType.Q4_K: {
      const nb = ne0 / 256;
      for (let i = 0; i < nb; i++) {
        const bp = srcOffset + i * 144;
        const d = FP16_LUT[src[bp] | (src[bp + 1] << 8)];
        const min = FP16_LUT[src[bp + 2] | (src[bp + 3] << 8)];
        const scBase = bp + 4;
        let qOff = bp + 16;
        let yIdx = i * 256;
        let is = 0;
        for (let j = 0; j < 256; j += 64) {
          let sc1: number;
          let m1: number;
          let sc2: number;
          let m2: number;
          if (is < 4) {
            sc1 = src[scBase + is] & 63;
            m1 = src[scBase + is + 4] & 63;
            sc2 = src[scBase + is + 1] & 63;
            m2 = src[scBase + is + 5] & 63;
          } else {
            sc1 = (src[scBase + is + 4] & 0x0f) | ((src[scBase + is - 4] >> 6) << 4);
            m1 = (src[scBase + is + 4] >> 4) | ((src[scBase + is] >> 6) << 4);
            const is2 = is + 1;
            sc2 = (src[scBase + is2 + 4] & 0x0f) | ((src[scBase + is2 - 4] >> 6) << 4);
            m2 = (src[scBase + is2 + 4] >> 4) | ((src[scBase + is2] >> 6) << 4);
          }
          const d1 = d * sc1;
          const min1 = min * m1;
          const d2 = d * sc2;
          const min2 = min * m2;
          for (let l = 0; l < 32; l++) {
            dst[yIdx++] = d1 * (src[qOff + l] & 0x0f) - min1;
          }
          for (let l = 0; l < 32; l++) {
            dst[yIdx++] = d2 * (src[qOff + l] >> 4) - min2;
          }
          qOff += 32;
          is += 2;
        }
      }
      return;
    }
    case GgmlType.Q5_K: {
      const nb = ne0 / 256;
      for (let i = 0; i < nb; i++) {
        const bp = srcOffset + i * 176;
        const d = FP16_LUT[src[bp] | (src[bp + 1] << 8)];
        const min = FP16_LUT[src[bp + 2] | (src[bp + 3] << 8)];
        const scBase = bp + 4;
        const qhBase = bp + 16;
        let qlOff = bp + 48;
        let yIdx = i * 256;
        let is = 0;
        let u1 = 1;
        let u2 = 2;
        for (let j = 0; j < 256; j += 64) {
          let sc1: number;
          let m1: number;
          let sc2: number;
          let m2: number;
          if (is < 4) {
            sc1 = src[scBase + is] & 63;
            m1 = src[scBase + is + 4] & 63;
            sc2 = src[scBase + is + 1] & 63;
            m2 = src[scBase + is + 5] & 63;
          } else {
            sc1 = (src[scBase + is + 4] & 0x0f) | ((src[scBase + is - 4] >> 6) << 4);
            m1 = (src[scBase + is + 4] >> 4) | ((src[scBase + is] >> 6) << 4);
            const is2 = is + 1;
            sc2 = (src[scBase + is2 + 4] & 0x0f) | ((src[scBase + is2 - 4] >> 6) << 4);
            m2 = (src[scBase + is2 + 4] >> 4) | ((src[scBase + is2] >> 6) << 4);
          }
          const d1 = d * sc1;
          const min1 = min * m1;
          const d2 = d * sc2;
          const min2 = min * m2;
          for (let l = 0; l < 32; l++) {
            dst[yIdx++] = d1 * ((src[qlOff + l] & 0x0f) + (src[qhBase + l] & u1 ? 16 : 0)) - min1;
          }
          for (let l = 0; l < 32; l++) {
            dst[yIdx++] = d2 * ((src[qlOff + l] >> 4) + (src[qhBase + l] & u2 ? 16 : 0)) - min2;
          }
          qlOff += 32;
          is += 2;
          u1 <<= 2;
          u2 <<= 2;
        }
      }
      return;
    }
    case GgmlType.Q6_K: {
      const nb = ne0 / 256;
      for (let i = 0; i < nb; i++) {
        const bp = srcOffset + i * 210;
        let qlOff = bp;
        let qhOff = bp + 128;
        let scOff = bp + 192;
        const d = FP16_LUT[src[bp + 208] | (src[bp + 209] << 8)];
        let yBase = i * 256;
        for (let n = 0; n < 256; n += 128) {
          for (let l = 0; l < 32; l++) {
            const is = l >> 4;
            const ql0 = src[qlOff + l];
            const ql32 = src[qlOff + l + 32];
            const qh = src[qhOff + l];
            const q1 = ((ql0 & 0x0f) | (((qh >> 0) & 3) << 4)) - 32;
            const q2 = ((ql32 & 0x0f) | (((qh >> 2) & 3) << 4)) - 32;
            const q3 = ((ql0 >> 4) | (((qh >> 4) & 3) << 4)) - 32;
            const q4 = ((ql32 >> 4) | (((qh >> 6) & 3) << 4)) - 32;
            const sc0 = src[scOff + is + 0];
            const sc2 = src[scOff + is + 2];
            const sc4 = src[scOff + is + 4];
            const sc6 = src[scOff + is + 6];
            dst[yBase + l + 0] = d * (sc0 >= 128 ? sc0 - 256 : sc0) * q1;
            dst[yBase + l + 32] = d * (sc2 >= 128 ? sc2 - 256 : sc2) * q2;
            dst[yBase + l + 64] = d * (sc4 >= 128 ? sc4 - 256 : sc4) * q3;
            dst[yBase + l + 96] = d * (sc6 >= 128 ? sc6 - 256 : sc6) * q4;
          }
          yBase += 128;
          qlOff += 64;
          qhOff += 32;
          scOff += 8;
        }
      }
      return;
    }
    case GgmlType.IQ2_XXS: {
      const nb = ne0 / 256;
      for (let i = 0; i < nb; i++) {
        const bp = srcOffset + i * 66;
        const d = FP16_LUT[src[bp] | (src[bp + 1] << 8)];
        let yIdx = i * 256;
        for (let ib32 = 0; ib32 < 8; ib32++) {
          const qp = bp + 2 + ib32 * 8;
          const aux1 =
            (src[qp + 4] | (src[qp + 5] << 8) | (src[qp + 6] << 16) | (src[qp + 7] << 24)) >>> 0;
          const db = d * (0.5 + (aux1 >>> 28)) * 0.25;
          for (let l = 0; l < 4; l++) {
            const gridIdx = src[qp + l] * 8;
            const signs = KSIGNS_IQ2XS[(aux1 >>> (7 * l)) & 127];
            for (let j = 0; j < 8; j++) {
              const g = IQ2XXS_GRID[gridIdx + j];
              dst[yIdx++] = db * g * ((signs & (1 << j)) !== 0 ? -1 : 1);
            }
          }
        }
      }
      return;
    }
    case GgmlType.IQ2_XS: {
      const nb = ne0 / 256;
      for (let i = 0; i < nb; i++) {
        const bp = srcOffset + i * 74;
        const d = FP16_LUT[src[bp] | (src[bp + 1] << 8)];
        const scBase = bp + 66;
        let yIdx = i * 256;
        for (let ib32 = 0; ib32 < 8; ib32++) {
          const sc = src[scBase + ib32];
          const db0 = d * (0.5 + (sc & 0x0f)) * 0.25;
          const db1 = d * (0.5 + (sc >> 4)) * 0.25;
          for (let l = 0; l < 4; l++) {
            const qp = bp + 2 + (4 * ib32 + l) * 2;
            const qsVal = src[qp] | (src[qp + 1] << 8);
            const gridIdx = (qsVal & 511) * 8;
            const signs = KSIGNS_IQ2XS[qsVal >> 9];
            const dl = l < 2 ? db0 : db1;
            for (let j = 0; j < 8; j++) {
              const g = IQ2XS_GRID[gridIdx + j];
              dst[yIdx++] = dl * g * ((signs & (1 << j)) !== 0 ? -1 : 1);
            }
          }
        }
      }
      return;
    }
    case GgmlType.IQ2_S: {
      const nb = ne0 / 256;
      for (let i = 0; i < nb; i++) {
        const bp = srcOffset + i * 82;
        const d = FP16_LUT[src[bp] | (src[bp + 1] << 8)];
        const qsBase = bp + 2;
        const signsBase = qsBase + 32;
        const qhBase = bp + 66;
        const scBase = bp + 74;
        let yIdx = i * 256;
        for (let ib32 = 0; ib32 < 8; ib32++) {
          const sc = src[scBase + ib32];
          const db0 = d * (0.5 + (sc & 0x0f)) * 0.25;
          const db1 = d * (0.5 + (sc >> 4)) * 0.25;
          const qh = src[qhBase + ib32];
          const qOff = qsBase + ib32 * 4;
          const sOff = signsBase + ib32 * 4;
          for (let l = 0; l < 4; l++) {
            const dl = l < 2 ? db0 : db1;
            const gridIdx = (src[qOff + l] | ((qh << (8 - 2 * l)) & 0x300)) * 8;
            const signs = src[sOff + l];
            for (let j = 0; j < 8; j++) {
              dst[yIdx++] = dl * IQ2S_GRID[gridIdx + j] * ((signs & (1 << j)) !== 0 ? -1 : 1);
            }
          }
        }
      }
      return;
    }
    case GgmlType.IQ3_S: {
      const nb = ne0 / 256;
      for (let i = 0; i < nb; i++) {
        const bp = srcOffset + i * 110;
        const d = FP16_LUT[src[bp] | (src[bp + 1] << 8)];
        const qsBase = bp + 2;
        const qhBase = bp + 66;
        const signsBase = bp + 74;
        const scBase = bp + 106;
        let yIdx = i * 256;
        for (let pair = 0; pair < 4; pair++) {
          const sc = src[scBase + pair];
          const db1 = d * (1 + 2 * (sc & 0x0f));
          const db2 = d * (1 + 2 * (sc >> 4));
          const qh0 = src[qhBase + pair * 2];
          const qOff0 = qsBase + pair * 16;
          const sOff0 = signsBase + pair * 8;
          for (let l = 0; l < 4; l++) {
            const q0 = src[qOff0 + 2 * l];
            const q1 = src[qOff0 + 2 * l + 1];
            const grid1 = (q0 | ((qh0 << (8 - 2 * l)) & 256)) * 4;
            const grid2 = (q1 | ((qh0 << (7 - 2 * l)) & 256)) * 4;
            const signs = src[sOff0 + l];
            for (let j = 0; j < 4; j++) {
              dst[yIdx + j] = db1 * IQ3S_GRID[grid1 + j] * ((signs & (1 << j)) !== 0 ? -1 : 1);
              dst[yIdx + 4 + j] = db1 * IQ3S_GRID[grid2 + j] * ((signs & (1 << (j + 4))) !== 0 ? -1 : 1);
            }
            yIdx += 8;
          }
          const qh1 = src[qhBase + pair * 2 + 1];
          const qOff1 = qOff0 + 8;
          const sOff1 = sOff0 + 4;
          for (let l = 0; l < 4; l++) {
            const q0 = src[qOff1 + 2 * l];
            const q1 = src[qOff1 + 2 * l + 1];
            const grid1 = (q0 | ((qh1 << (8 - 2 * l)) & 256)) * 4;
            const grid2 = (q1 | ((qh1 << (7 - 2 * l)) & 256)) * 4;
            const signs = src[sOff1 + l];
            for (let j = 0; j < 4; j++) {
              dst[yIdx + j] = db2 * IQ3S_GRID[grid1 + j] * ((signs & (1 << j)) !== 0 ? -1 : 1);
              dst[yIdx + 4 + j] = db2 * IQ3S_GRID[grid2 + j] * ((signs & (1 << (j + 4))) !== 0 ? -1 : 1);
            }
            yIdx += 8;
          }
        }
      }
      return;
    }
    case GgmlType.IQ4_NL: {
      const nb = ne0 / 32;
      for (let i = 0; i < nb; i++) {
        const bp = srcOffset + i * 18;
        const d = FP16_LUT[src[bp] | (src[bp + 1] << 8)];
        const outBase = i * 32;
        for (let j = 0; j < 16; j++) {
          const q = src[bp + 2 + j];
          dst[outBase + j] = d * KVALUES_IQ4NL[q & 0x0f];
          dst[outBase + 16 + j] = d * KVALUES_IQ4NL[q >> 4];
        }
      }
      return;
    }
    case GgmlType.IQ4_XS: {
      const nb = ne0 / 256;
      for (let i = 0; i < nb; i++) {
        const bp = srcOffset + i * 136;
        const d = FP16_LUT[src[bp] | (src[bp + 1] << 8)];
        const scalesH = src[bp + 2] | (src[bp + 3] << 8);
        let yIdx = i * 256;
        for (let ib = 0; ib < 8; ib++) {
          const ls =
            ((src[bp + 4 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0f) |
            (((scalesH >> (2 * ib)) & 3) << 4);
          const dl = d * (ls - 32);
          const qp = bp + 8 + ib * 16;
          for (let j = 0; j < 16; j++) {
            const q = src[qp + j];
            dst[yIdx + j] = dl * KVALUES_IQ4NL[q & 0x0f];
            dst[yIdx + 16 + j] = dl * KVALUES_IQ4NL[q >> 4];
          }
          yIdx += 32;
        }
      }
      return;
    }
    default:
      throw new Error(`Unsupported GGML dequantization type: ${type}`);
  }
}

/**
 * Quantize a single float32 row into ORT symmetric 4-bit block64 (zp = 8).
 * Low nibble stores element 2*j, high nibble stores element 2*j+1.
 */
export function quantizeRowBlock64Q4(
  row: Float32Array,
  cols: number,
  qOut: Uint8Array,
  qOutOffset: number,
  sOut: Float32Array | Uint16Array,
  sOutOffset: number
): void {
  const nb = (cols + 63) >> 6;
  const isFp16 = sOut instanceof Uint16Array;
  for (let b = 0; b < nb; b++) {
    const start = b << 6;
    const end = cols < start + 64 ? cols : start + 64;
    let lo = 0;
    let hi = 0;
    for (let j = start; j < end; j++) {
      const v = row[j];
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    const rawScale = -lo / 8 > hi / 7 ? -lo / 8 : hi / 7;
    let scale: number;
    if (isFp16) {
      const sBits = float32ToFp16Bits(rawScale);
      sOut[sOutOffset + b] = sBits;
      scale = FP16_LUT[sBits];
    } else {
      scale = Math.fround(rawScale);
      sOut[sOutOffset + b] = scale;
    }
    const qBase = qOutOffset + (b << 5);
    if (scale === 0) {
      qOut.fill(0x88, qBase, qBase + 32);
      continue;
    }
    const inv = 1 / scale;
    if (end - start === 64) {
      for (let j = 0; j < 32; j++) {
        const p = start + (j << 1);
        let q0 = Math.round(row[p] * inv) + 8;
        let q1 = Math.round(row[p + 1] * inv) + 8;
        if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
        if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
        qOut[qBase + j] = q0 | (q1 << 4);
      }
    } else {
      for (let j = 0; j < 32; j++) {
        const idx0 = start + (j << 1);
        const idx1 = idx0 + 1;
        const v0 = idx0 < end ? row[idx0] : 0;
        const v1 = idx1 < end ? row[idx1] : 0;
        let q0 = Math.round(v0 * inv) + 8;
        let q1 = Math.round(v1 * inv) + 8;
        if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
        if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
        qOut[qBase + j] = q0 | (q1 << 4);
      }
    }
  }
}

/**
 * Quantize a single float32 row into symmetric 2-bit block64 (zp = 2, LSB-first 4 elems/byte).
 */
export function quantizeRowBlock64Q2(
  row: Float32Array,
  cols: number,
  qOut: Uint8Array,
  qOutOffset: number,
  sOut: Float32Array | Uint16Array,
  sOutOffset: number
): void {
  const nb = (cols + 63) >> 6;
  const isFp16 = sOut instanceof Uint16Array;
  for (let b = 0; b < nb; b++) {
    const start = b << 6;
    const end = cols < start + 64 ? cols : start + 64;
    let lo = 0;
    let hi = 0;
    for (let j = start; j < end; j++) {
      const v = row[j];
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    const rawScale = -lo / 2 > hi ? -lo / 2 : hi;
    let scale: number;
    if (isFp16) {
      const sBits = float32ToFp16Bits(rawScale);
      sOut[sOutOffset + b] = sBits;
      scale = FP16_LUT[sBits];
    } else {
      scale = Math.fround(rawScale);
      sOut[sOutOffset + b] = scale;
    }
    const qBase = qOutOffset + (b << 4);
    if (scale === 0) {
      qOut.fill(0xaa, qBase, qBase + 16);
      continue;
    }
    const inv = 1 / scale;
    if (end - start === 64) {
      for (let j = 0; j < 16; j++) {
        const p = start + (j << 2);
        let q0 = Math.round(row[p] * inv) + 2;
        let q1 = Math.round(row[p + 1] * inv) + 2;
        let q2 = Math.round(row[p + 2] * inv) + 2;
        let q3 = Math.round(row[p + 3] * inv) + 2;
        if (q0 < 0) q0 = 0; else if (q0 > 3) q0 = 3;
        if (q1 < 0) q1 = 0; else if (q1 > 3) q1 = 3;
        if (q2 < 0) q2 = 0; else if (q2 > 3) q2 = 3;
        if (q3 < 0) q3 = 0; else if (q3 > 3) q3 = 3;
        qOut[qBase + j] = q0 | (q1 << 2) | (q2 << 4) | (q3 << 6);
      }
    } else {
      for (let j = 0; j < 16; j++) {
        const base = start + (j << 2);
        let packed = 0;
        for (let k = 0; k < 4; k++) {
          const idx = base + k;
          const v = idx < end ? row[idx] : 0;
          let q = Math.round(v * inv) + 2;
          if (q < 0) q = 0; else if (q > 3) q = 3;
          packed |= q << (k << 1);
        }
        qOut[qBase + j] = packed;
      }
    }
  }
}

class ChunkedFileReader {
  private buf = Buffer.allocUnsafe(65536);
  private bufLen = 0;
  private bufPos = 0;
  private filePos = 0n;

  constructor(private readonly fh: FileHandle, private readonly fileSize: bigint) {}

  get offset(): bigint {
    return this.filePos - BigInt(this.bufLen - this.bufPos);
  }

  private async ensure(needed: number): Promise<void> {
    const avail = this.bufLen - this.bufPos;
    if (avail >= needed) return;
    if (needed > this.buf.length) {
      const nextSize = Math.max(needed, this.buf.length * 2);
      const next = Buffer.allocUnsafe(nextSize);
      if (avail > 0) this.buf.copy(next, 0, this.bufPos, this.bufLen);
      this.buf = next;
    } else if (this.bufPos > 0) {
      if (avail > 0) this.buf.copy(this.buf, 0, this.bufPos, this.bufLen);
    }
    this.bufLen = avail;
    this.bufPos = 0;

    while (this.bufLen < needed) {
      const toRead = Math.min(this.buf.length - this.bufLen, 1024 * 1024);
      const { bytesRead } = await this.fh.read(this.buf, this.bufLen, toRead, Number(this.filePos));
      if (bytesRead === 0) {
        throw new Error(`Unexpected EOF reading GGUF at offset ${this.filePos} (fileSize=${this.fileSize})`);
      }
      this.filePos += BigInt(bytesRead);
      this.bufLen += bytesRead;
    }
  }

  async readU8(): Promise<number> {
    await this.ensure(1);
    return this.buf[this.bufPos++];
  }

  async readI8(): Promise<number> {
    await this.ensure(1);
    return this.buf.readInt8(this.bufPos++);
  }

  async readU16(): Promise<number> {
    await this.ensure(2);
    const v = this.buf.readUInt16LE(this.bufPos);
    this.bufPos += 2;
    return v;
  }

  async readI16(): Promise<number> {
    await this.ensure(2);
    const v = this.buf.readInt16LE(this.bufPos);
    this.bufPos += 2;
    return v;
  }

  async readU32(): Promise<number> {
    await this.ensure(4);
    const v = this.buf.readUInt32LE(this.bufPos);
    this.bufPos += 4;
    return v;
  }

  async readI32(): Promise<number> {
    await this.ensure(4);
    const v = this.buf.readInt32LE(this.bufPos);
    this.bufPos += 4;
    return v;
  }

  async readU64(): Promise<bigint> {
    await this.ensure(8);
    const v = this.buf.readBigUInt64LE(this.bufPos);
    this.bufPos += 8;
    return v;
  }

  async readI64(): Promise<bigint> {
    await this.ensure(8);
    const v = this.buf.readBigInt64LE(this.bufPos);
    this.bufPos += 8;
    return v;
  }

  async readF32(): Promise<number> {
    await this.ensure(4);
    const v = this.buf.readFloatLE(this.bufPos);
    this.bufPos += 4;
    return v;
  }

  async readF64(): Promise<number> {
    await this.ensure(8);
    const v = this.buf.readDoubleLE(this.bufPos);
    this.bufPos += 8;
    return v;
  }

  async readString(): Promise<string> {
    const lenBig = await this.readU64();
    if (lenBig > 64n * 1024n * 1024n) {
      throw new Error(`GGUF string too large: ${lenBig}`);
    }
    const len = Number(lenBig);
    if (len === 0) return '';
    if (len <= 1024 * 1024) {
      await this.ensure(len);
      const s = TEXT_DECODER.decode(this.buf.subarray(this.bufPos, this.bufPos + len));
      this.bufPos += len;
      return s;
    }
    const out = Buffer.allocUnsafe(len);
    let filled = 0;
    const avail = this.bufLen - this.bufPos;
    if (avail > 0) {
      const take = Math.min(avail, len);
      this.buf.copy(out, 0, this.bufPos, this.bufPos + take);
      this.bufPos += take;
      filled += take;
    }
    while (filled < len) {
      const { bytesRead } = await this.fh.read(out, filled, len - filled, Number(this.filePos));
      if (bytesRead === 0) throw new Error('Unexpected EOF reading large GGUF string');
      this.filePos += BigInt(bytesRead);
      filled += bytesRead;
    }
    return TEXT_DECODER.decode(out);
  }
}

async function readGgufValue(reader: ChunkedFileReader, vtype: GgufValueType): Promise<unknown> {
  switch (vtype) {
    case GgufValueType.UINT8:
      return reader.readU8();
    case GgufValueType.INT8:
      return reader.readI8();
    case GgufValueType.UINT16:
      return reader.readU16();
    case GgufValueType.INT16:
      return reader.readI16();
    case GgufValueType.UINT32:
      return reader.readU32();
    case GgufValueType.INT32:
      return reader.readI32();
    case GgufValueType.FLOAT32:
      return reader.readF32();
    case GgufValueType.BOOL:
      return (await reader.readU8()) !== 0;
    case GgufValueType.STRING:
      return reader.readString();
    case GgufValueType.UINT64: {
      const v = await reader.readU64();
      return v <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(v) : v;
    }
    case GgufValueType.INT64: {
      const v = await reader.readI64();
      return v >= BigInt(Number.MIN_SAFE_INTEGER) && v <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(v) : v;
    }
    case GgufValueType.FLOAT64:
      return reader.readF64();
    case GgufValueType.ARRAY: {
      const elemType = (await reader.readU32()) as GgufValueType;
      const countBig = await reader.readU64();
      if (countBig > 16_000_000n) {
        throw new Error(`GGUF array too large: ${countBig}`);
      }
      const count = Number(countBig);
      const arr = new Array<unknown>(count);
      for (let i = 0; i < count; i++) {
        arr[i] = await readGgufValue(reader, elemType);
      }
      return arr;
    }
    default:
      throw new Error(`Unknown GGUF metadata value type: ${vtype}`);
  }
}

function alignUpBigInt(val: bigint, alignment: bigint): bigint {
  const rem = val % alignment;
  return rem === 0n ? val : val + (alignment - rem);
}

export class GgufReader {
  private constructor(
    private readonly fh: FileHandle,
    public readonly metadata: GgufMetadata,
    public readonly tensors: Map<string, GgufTensorInfo>
  ) {}

  static async open(filePath: string): Promise<GgufReader> {
    const fh = await open(filePath, 'r');
    try {
      const st = await fh.stat();
      const fileSize = BigInt(st.size);
      const reader = new ChunkedFileReader(fh, fileSize);

      const magic = await reader.readU32();
      if (magic !== GGUF_MAGIC) {
        throw new Error(`Invalid GGUF magic: 0x${magic.toString(16)}`);
      }
      const version = await reader.readU32();
      if (version < 2 || version > 3) {
        throw new Error(`Unsupported GGUF version: ${version}`);
      }
      const tensorCount = Number(await reader.readU64());
      const kvCount = Number(await reader.readU64());

      const kv: Record<string, unknown> = {};
      for (let i = 0; i < kvCount; i++) {
        const key = await reader.readString();
        const vtype = (await reader.readU32()) as GgufValueType;
        kv[key] = await readGgufValue(reader, vtype);
      }

      const rawTensors: Array<{ name: string; nDims: number; dims: number[]; type: GgmlType; offset: bigint }> = [];
      for (let i = 0; i < tensorCount; i++) {
        const name = await reader.readString();
        const nDims = await reader.readU32();
        const dims: number[] = [];
        for (let d = 0; d < nDims; d++) {
          dims.push(Number(await reader.readU64()));
        }
        const type = (await reader.readU32()) as GgmlType;
        const offset = await reader.readU64();
        rawTensors.push({ name, nDims, dims, type, offset });
      }

      const alignment = Math.max(1, Number(kv['general.alignment'] ?? 32));
      const dataOffset = alignUpBigInt(reader.offset, BigInt(alignment));

      const tensors = new Map<string, GgufTensorInfo>();
      for (const t of rawTensors) {
        const { blockSize, typeSize } = getGgmlTypeLayout(t.type);
        const ne0 = t.dims[0] ?? 1;
        const nRows = t.dims.slice(1).reduce((acc, d) => acc * d, 1);
        if (ne0 % blockSize !== 0) {
          throw new Error(`Tensor ${t.name} ne0=${ne0} not divisible by blockSize=${blockSize}`);
        }
        const rowBytes = BigInt((ne0 / blockSize) * typeSize);
        const byteLength = rowBytes * BigInt(nRows);
        tensors.set(t.name, {
          name: t.name,
          nDims: t.nDims,
          dims: t.dims,
          type: t.type,
          offset: t.offset,
          fileOffset: dataOffset + t.offset,
          byteLength,
        });
      }

      return new GgufReader(fh, { version, tensorCount, kvCount, alignment, dataOffset, kv }, tensors);
    } catch (error) {
      await fh.close().catch(() => {});
      throw error;
    }
  }

  async close(): Promise<void> {
    await this.fh.close();
  }

  getArchitectureConfig(): HyMt3ArchitectureConfig {
    const kv = this.metadata.kv;
    const rawArch = String(kv['general.architecture'] ?? 'hunyuan-dense');
    const arch = rawArch === 'hy_v3' || rawArch === 'hunyuan-moe' ? 'hunyuan-moe' : 'hunyuan-dense';
    const prefix = rawArch;
    const num = (key: string, fallback: number): number => {
      const v = kv[key];
      return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
    };
    const optNum = (key: string): number | undefined => {
      const v = kv[key];
      return typeof v === 'number' && Number.isFinite(v) ? v : undefined;
    };

    const hiddenSize = num(`${prefix}.embedding_length`, 2048);
    const numHiddenLayers = num(`${prefix}.block_count`, arch === 'hunyuan-moe' ? 48 : 32);
    const numAttentionHeads = num(`${prefix}.attention.head_count`, hiddenSize / 128);
    const numKeyValueHeads = num(`${prefix}.attention.head_count_kv`, 4);
    const headDim = num(`${prefix}.attention.key_length`, Math.floor(hiddenSize / numAttentionHeads));
    const intermediateSize = num(`${prefix}.feed_forward_length`, 6144);
    const rmsNormEps = num(`${prefix}.attention.layer_norm_rms_epsilon`, 1e-5);
    const maxPositionEmbeddings = num(`${prefix}.context_length`, 262144);

    const tokens = kv['tokenizer.ggml.tokens'];
    const vocabSize = Array.isArray(tokens)
      ? tokens.length
      : num(`${prefix}.vocab_size`, this.tensors.get('token_embd.weight')?.dims[1] ?? 120818);

    const tieWordEmbeddings = !this.tensors.has('output.weight');

    // Dynamic NTK RoPE base scaling: 10000 * alpha^(dim/(dim-2)) = ~11158840.0 for alpha=1000, dim=128
    const rawRopeBase = optNum(`${prefix}.rope.freq_base`);
    const ropeScalingType = typeof kv[`${prefix}.rope.scaling.type`] === 'string'
      ? String(kv[`${prefix}.rope.scaling.type`])
      : undefined;
    const ropeAlpha = optNum(`${prefix}.rope.scaling.alpha`) ?? optNum(`${prefix}.rope.scaling.factor`);
    let ropeTheta: number;
    if (rawRopeBase === undefined) {
      const alpha = ropeAlpha ?? 1000;
      ropeTheta = 10000.0 * Math.pow(alpha, headDim / (headDim - 2));
    } else if (rawRopeBase <= 10000.0 && (ropeAlpha !== undefined || ropeScalingType === 'dynamic')) {
      const alpha = ropeAlpha && ropeAlpha > 1 ? ropeAlpha : 1000;
      ropeTheta = rawRopeBase * Math.pow(alpha, headDim / (headDim - 2));
    } else {
      ropeTheta = rawRopeBase;
    }

    const bosTokenId = num('tokenizer.ggml.bos_token_id', 120000);
    const eosTokenId = num('tokenizer.ggml.eos_token_id', arch === 'hunyuan-moe' ? 120025 : 120020);
    const padTokenId = optNum('tokenizer.ggml.padding_token_id');

    const stopSet = new Set<number>([eosTokenId]);
    if (Array.isArray(tokens)) {
      const stopNames = [
        '<｜hy_place▁holder▁no▁2｜>',
        '<｜hy_end▁of▁sentence｜>',
        '<|eos|>',
        '<eos:6124c78e>',
        '<｜hy_User｜>',
      ];
      for (const name of stopNames) {
        const idx = tokens.indexOf(name);
        if (idx >= 0) stopSet.add(idx);
      }
      for (let i = 0; i < tokens.length; i++) {
        const tok = String(tokens[i]);
        if (/^<eos:[0-9a-f]+>$/.test(tok)) stopSet.add(i);
      }
    }

    const numExperts = arch === 'hunyuan-moe' ? num(`${prefix}.expert_count`, 128) : 0;
    const numExpertsPerTok = arch === 'hunyuan-moe' ? num(`${prefix}.expert_used_count`, 8) : 0;
    const moeIntermediateSize = arch === 'hunyuan-moe' ? num(`${prefix}.expert_feed_forward_length`, 768) : 0;
    let firstMoeLayer = numHiddenLayers;
    if (arch === 'hunyuan-moe') {
      const kvFirst = optNum(`${prefix}.first_k_dense_replace`);
      if (kvFirst !== undefined) {
        firstMoeLayer = kvFirst;
      } else {
        for (let l = 0; l < numHiddenLayers; l++) {
          if (this.tensors.has(`blk.${l}.ffn_gate_exps.weight`)) {
            firstMoeLayer = l;
            break;
          }
        }
        if (firstMoeLayer === numHiddenLayers) {
          firstMoeLayer = 1;
        }
      }
    }
    const sharedExpertIntermediateSize = arch === 'hunyuan-moe'
      ? num(
          `${prefix}.expert_shared_feed_forward_length`,
          this.tensors.get(`blk.${firstMoeLayer}.ffn_gate_shexp.weight`)?.dims[1] ?? intermediateSize
        )
      : 0;
    const numSharedExperts = arch === 'hunyuan-moe' ? num(`${prefix}.expert_shared_count`, 1) : 0;
    const routerScalingFactor = arch === 'hunyuan-moe'
      ? (optNum(`${prefix}.expert_weights_scale`) ?? optNum(`${prefix}.router_scaling_factor`) ?? 2.826)
      : 1.0;

    return {
      arch,
      modelType: arch === 'hunyuan-moe' ? 'hy_v3' : 'hunyuan_v1_dense',
      modelName: typeof kv['general.name'] === 'string' ? kv['general.name'] : undefined,
      vocabSize,
      hiddenSize,
      intermediateSize,
      numHiddenLayers,
      numAttentionHeads,
      numKeyValueHeads,
      headDim,
      rmsNormEps,
      ropeTheta,
      ropeScalingAlpha: ropeAlpha,
      maxPositionEmbeddings,
      tieWordEmbeddings,
      bosTokenId,
      eosTokenId,
      padTokenId,
      stopTokenIds: [...stopSet],
      numExperts,
      numExpertsPerTok,
      moeIntermediateSize,
      sharedExpertIntermediateSize,
      firstMoeLayer,
      routerScalingFactor,
      numSharedExperts,
      qkNormBeforeRope: rawArch === 'hy_v3',
      chatTemplate: typeof kv['tokenizer.chat_template'] === 'string' ? kv['tokenizer.chat_template'] : undefined,
    };
  }

  /** Read an entire small 1D/2D tensor into Float32Array (e.g. norm weights, router weights, biases). */
  async readTensorFloat32(name: string): Promise<Float32Array> {
    const info = this.tensors.get(name);
    if (!info) {
      throw new Error(`Missing GGUF tensor: ${name}`);
    }
    const ne0 = info.dims[0] ?? 1;
    const nRows = info.dims.slice(1).reduce((a, b) => a * b, 1);
    const out = new Float32Array(ne0 * nRows);
    const rowBytes = ggmlRowByteSize(info.type, ne0);
    const rowBuf = Buffer.allocUnsafe(rowBytes);
    const rowF32 = new Float32Array(ne0);

    for (let r = 0; r < nRows; r++) {
      const pos = info.fileOffset + BigInt(r) * BigInt(rowBytes);
      let readTotal = 0;
      while (readTotal < rowBytes) {
        const { bytesRead } = await this.fh.read(rowBuf, readTotal, rowBytes - readTotal, Number(pos) + readTotal);
        if (bytesRead === 0) throw new Error(`Unexpected EOF reading tensor ${name} row ${r}`);
        readTotal += bytesRead;
      }
      dequantizeRow(info.type, rowBuf, 0, ne0, rowF32);
      out.set(rowF32, r * ne0);
    }
    return out;
  }

  /**
   * Stream rows `[startRow, startRow + rowCount)` of a tensor (or a slice of a 3D expert tensor at `outerIndex`)
   * in bounded chunks, invoking `onRow(rowIndex, rowFloat32)` per row.
   */
  async streamTensorRows(
    name: string,
    onRow: (rowIndex: number, row: Float32Array) => void | Promise<void>,
    options: { startRow?: number; rowCount?: number; chunkRows?: number } = {}
  ): Promise<void> {
    const info = this.tensors.get(name);
    if (!info) {
      throw new Error(`Missing GGUF tensor: ${name}`);
    }
    const ne0 = info.dims[0] ?? 1;
    const totalRows = info.dims.slice(1).reduce((a, b) => a * b, 1);
    const startRow = options.startRow ?? 0;
    const rowCount = options.rowCount ?? (totalRows - startRow);
    const endRow = startRow + rowCount;
    if (startRow < 0 || endRow > totalRows) {
      throw new Error(`Row range [${startRow}, ${endRow}) out of bounds for ${name} (totalRows=${totalRows})`);
    }
    const rowBytes = ggmlRowByteSize(info.type, ne0);
    const chunkRows = Math.max(1, options.chunkRows ?? Math.max(1, Math.min(256, Math.floor((4 * 1024 * 1024) / rowBytes))));
    const chunkBuf = Buffer.allocUnsafe(chunkRows * rowBytes);
    const rowF32 = new Float32Array(ne0);

    for (let r = startRow; r < endRow; r += chunkRows) {
      const count = Math.min(chunkRows, endRow - r);
      const bytesNeeded = count * rowBytes;
      const pos = info.fileOffset + BigInt(r) * BigInt(rowBytes);
      let readTotal = 0;
      while (readTotal < bytesNeeded) {
        const { bytesRead } = await this.fh.read(chunkBuf, readTotal, bytesNeeded - readTotal, Number(pos) + readTotal);
        if (bytesRead === 0) throw new Error(`Unexpected EOF streaming tensor ${name} at row ${r}`);
        readTotal += bytesRead;
      }
      for (let i = 0; i < count; i++) {
        dequantizeRow(info.type, chunkBuf, i * rowBytes, ne0, rowF32);
        const maybePromise = onRow(r + i, rowF32);
        if (maybePromise !== undefined) await maybePromise;
      }
    }
  }
}
