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

const KGRID_2BIT_256 = new Uint16Array([
  0, 2, 5, 8, 10, 17, 20, 32, 34, 40, 42, 65, 68, 80, 88, 97,
  100, 128, 130, 138, 162, 257, 260, 272, 277, 320, 388, 408, 512, 514, 546, 642,
  1025, 1028, 1040, 1057, 1060, 1088, 1090, 1096, 1120, 1153, 1156, 1168, 1188, 1280, 1282, 1288,
  1312, 1350, 1385, 1408, 1425, 1545, 1552, 1600, 1668, 1700, 2048, 2053, 2056, 2068, 2088, 2113,
  2116, 2128, 2130, 2184, 2308, 2368, 2562, 2580, 4097, 4100, 4112, 4129, 4160, 4192, 4228, 4240,
  4245, 4352, 4360, 4384, 4432, 4442, 4480, 4644, 4677, 5120, 5128, 5152, 5157, 5193, 5248, 5400,
  5474, 5632, 5654, 6145, 6148, 6160, 6208, 6273, 6400, 6405, 6560, 6737, 8192, 8194, 8202, 8260,
  8289, 8320, 8322, 8489, 8520, 8704, 8706, 9217, 9220, 9232, 9280, 9302, 9472, 9537, 9572, 9872,
  10248, 10272, 10388, 10820, 16385, 16388, 16400, 16408, 16417, 16420, 16448, 16456, 16470, 16480, 16513, 16516,
  16528, 16640, 16672, 16737, 16768, 16773, 16897, 16912, 16968, 16982, 17000, 17408, 17416, 17440, 17536, 17561,
  17682, 17700, 17920, 18433, 18436, 18448, 18496, 18501, 18688, 18776, 18785, 18818, 19013, 19088, 20480, 20488,
  20497, 20505, 20512, 20608, 20616, 20740, 20802, 20900, 21137, 21648, 21650, 21770, 22017, 22100, 22528, 22545,
  22553, 22628, 22848, 23048, 24580, 24592, 24640, 24680, 24832, 24917, 25112, 25184, 25600, 25605, 25872, 25874,
  25988, 26690, 32768, 32770, 32778, 32833, 32898, 33028, 33048, 33088, 33297, 33793, 33796, 33808, 33813, 33856,
  33888, 34048, 34118, 34196, 34313, 34368, 34400, 34818, 35076, 35345, 36868, 36880, 36900, 36928, 37025, 37142,
  37248, 37445, 37888, 37922, 37956, 38225, 39041, 39200, 40962, 41040, 41093, 41225, 41472, 42008, 43088, 43268,
]);

const KGRID_2BIT_512 = new Uint16Array([
  0, 2, 5, 8, 10, 17, 20, 22, 25, 32, 34, 37, 40, 65, 68, 70,
  73, 80, 82, 85, 88, 97, 100, 128, 130, 133, 136, 145, 148, 153, 160, 257,
  260, 262, 265, 272, 274, 277, 280, 282, 289, 292, 320, 322, 325, 328, 337, 340,
  352, 360, 385, 388, 400, 512, 514, 517, 520, 529, 532, 544, 577, 580, 592, 597,
  640, 650, 1025, 1028, 1030, 1033, 1040, 1042, 1045, 1048, 1057, 1060, 1088, 1090, 1093, 1096,
  1105, 1108, 1110, 1120, 1153, 1156, 1168, 1280, 1282, 1285, 1288, 1297, 1300, 1312, 1345, 1348,
  1360, 1377, 1408, 1537, 1540, 1552, 1574, 1600, 1602, 1668, 2048, 2050, 2053, 2056, 2058, 2065,
  2068, 2080, 2085, 2113, 2116, 2128, 2136, 2176, 2208, 2218, 2305, 2308, 2320, 2368, 2433, 2441,
  2560, 2592, 2600, 2710, 2720, 4097, 4100, 4102, 4105, 4112, 4114, 4117, 4120, 4129, 4132, 4160,
  4162, 4165, 4168, 4177, 4180, 4192, 4202, 4225, 4228, 4240, 4352, 4354, 4357, 4360, 4369, 4372,
  4384, 4417, 4420, 4432, 4480, 4500, 4502, 4609, 4612, 4614, 4624, 4672, 4704, 5120, 5122, 5125,
  5128, 5137, 5140, 5152, 5185, 5188, 5193, 5200, 5220, 5248, 5377, 5380, 5392, 5440, 5632, 5652,
  5705, 6145, 6148, 6160, 6162, 6208, 6228, 6278, 6400, 6405, 6502, 6737, 6825, 8192, 8194, 8197,
  8200, 8202, 8209, 8212, 8224, 8257, 8260, 8272, 8320, 8352, 8449, 8452, 8464, 8512, 8520, 8549,
  8704, 8738, 8832, 8872, 9217, 9220, 9232, 9257, 9280, 9472, 9537, 9554, 9625, 9729, 9754, 9894,
  10240, 10248, 10250, 10272, 10325, 10376, 10402, 10600, 10640, 10760, 10784, 10882, 10888, 10890, 16385, 16388,
  16390, 16393, 16400, 16402, 16405, 16408, 16417, 16420, 16448, 16450, 16453, 16456, 16458, 16465, 16468, 16480,
  16485, 16513, 16516, 16528, 16640, 16642, 16645, 16648, 16657, 16660, 16672, 16705, 16708, 16720, 16768, 16773,
  16802, 16897, 16900, 16912, 16914, 16937, 16960, 17408, 17410, 17413, 17416, 17425, 17428, 17433, 17440, 17473,
  17476, 17488, 17536, 17556, 17665, 17668, 17680, 17700, 17728, 17818, 17920, 17930, 17988, 18000, 18433, 18436,
  18448, 18496, 18501, 18516, 18530, 18688, 18705, 18756, 18768, 18793, 18948, 20480, 20482, 20485, 20488, 20497,
  20500, 20512, 20520, 20545, 20548, 20560, 20608, 20737, 20740, 20752, 20757, 20800, 20802, 20992, 21060, 21162,
  21505, 21508, 21520, 21537, 21568, 21600, 21633, 21665, 21760, 21768, 21888, 21896, 22049, 22120, 22177, 22528,
  22548, 22593, 22608, 22681, 22810, 22848, 22850, 23173, 24577, 24580, 24592, 24640, 24660, 24674, 24710, 24745,
  24832, 25124, 25162, 25234, 25600, 25622, 25872, 25920, 25925, 26020, 26625, 26730, 26917, 27142, 27220, 27234,
  32768, 32770, 32773, 32776, 32785, 32788, 32800, 32810, 32833, 32836, 32848, 32896, 32898, 32936, 32938, 33025,
  33028, 33030, 33040, 33088, 33105, 33113, 33280, 33312, 33408, 33410, 33440, 33448, 33793, 33796, 33808, 33810,
  33813, 33856, 33888, 33929, 34048, 34116, 34213, 34328, 34410, 34816, 34824, 34853, 34906, 34944, 34946, 34984,
  35078, 35362, 35456, 35464, 35478, 35496, 36865, 36868, 36880, 36928, 36950, 36996, 37120, 37154, 37220, 37462,
  37513, 37888, 37893, 37956, 37968, 37976, 38185, 38288, 38290, 38465, 38993, 39078, 39241, 39445, 39520, 40960,
  40962, 40968, 40970, 40992, 41002, 41120, 41297, 41305, 41382, 41472, 41474, 41480, 41514, 41600, 41632, 42048,
  42133, 42597, 42648, 43018, 43040, 43042, 43048, 43168, 43176, 43268, 43396, 43398, 43560, 43562, 43665, 43690,
]);

function expandIq2Grid(kgrid: Uint16Array): Uint8Array {
  const out = new Uint8Array(kgrid.length * 8);
  for (let k = 0; k < kgrid.length; k++) {
    const v = kgrid[k];
    const base = k * 8;
    for (let i = 0; i < 8; i++) {
      out[base + i] = 2 * ((v >> (2 * i)) & 0x3) + 1;
    }
  }
  return out;
}

const IQ2XXS_GRID = expandIq2Grid(KGRID_2BIT_256);
const IQ2XS_GRID = expandIq2Grid(KGRID_2BIT_512);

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
  sOut: Float32Array,
  sOutOffset: number
): void {
  const nb = Math.ceil(cols / 64);
  for (let b = 0; b < nb; b++) {
    const start = b * 64;
    const end = Math.min(cols, start + 64);
    let lo = 0;
    let hi = 0;
    for (let j = start; j < end; j++) {
      const v = row[j];
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    const scale = Math.fround(Math.max(-lo / 8, hi / 7));
    sOut[sOutOffset + b] = scale;
    const inv = scale === 0 ? 0 : 1 / scale;
    const qBase = qOutOffset + b * 32;
    for (let j = 0; j < 32; j++) {
      const idx0 = start + j * 2;
      const idx1 = idx0 + 1;
      const v0 = idx0 < end ? row[idx0] : 0;
      const v1 = idx1 < end ? row[idx1] : 0;
      const q0 = scale === 0 ? 8 : Math.max(0, Math.min(15, Math.round(v0 * inv) + 8));
      const q1 = scale === 0 ? 8 : Math.max(0, Math.min(15, Math.round(v1 * inv) + 8));
      qOut[qBase + j] = (q0 & 0x0f) | ((q1 & 0x0f) << 4);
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
  sOut: Float32Array,
  sOutOffset: number
): void {
  const nb = Math.ceil(cols / 64);
  for (let b = 0; b < nb; b++) {
    const start = b * 64;
    const end = Math.min(cols, start + 64);
    let lo = 0;
    let hi = 0;
    for (let j = start; j < end; j++) {
      const v = row[j];
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    const scale = Math.fround(Math.max(-lo / 2, hi));
    sOut[sOutOffset + b] = scale;
    const inv = scale === 0 ? 0 : 1 / scale;
    const qBase = qOutOffset + b * 16;
    for (let j = 0; j < 16; j++) {
      const base = start + j * 4;
      let packed = 0;
      for (let k = 0; k < 4; k++) {
        const idx = base + k;
        const v = idx < end ? row[idx] : 0;
        const q = scale === 0 ? 2 : Math.max(0, Math.min(3, Math.round(v * inv) + 2));
        packed |= (q & 0x03) << (k * 2);
      }
      qOut[qBase + j] = packed;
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
    const arch = rawArch === 'hunyuan-moe' ? 'hunyuan-moe' : 'hunyuan-dense';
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
      const stopNames = ['<｜hy_place▁holder▁no▁2｜>', '<|eos|>', '<eos:6124c78e>', '<｜hy_User｜>'];
      for (const name of stopNames) {
        const idx = tokens.indexOf(name);
        if (idx >= 0) stopSet.add(idx);
      }
    }

    const numExperts = arch === 'hunyuan-moe' ? num(`${prefix}.expert_count`, 128) : 0;
    const numExpertsPerTok = arch === 'hunyuan-moe' ? num(`${prefix}.expert_used_count`, 8) : 0;
    const moeIntermediateSize = arch === 'hunyuan-moe' ? num(`${prefix}.expert_feed_forward_length`, 768) : 0;
    const sharedExpertIntermediateSize = arch === 'hunyuan-moe'
      ? num(`${prefix}.expert_shared_feed_forward_length`, intermediateSize)
      : 0;
    const numSharedExperts = arch === 'hunyuan-moe' ? num(`${prefix}.expert_shared_count`, 1) : 0;
    const firstMoeLayer = arch === 'hunyuan-moe' ? num(`${prefix}.first_k_dense_replace`, 1) : numHiddenLayers;
    const routerScalingFactor = arch === 'hunyuan-moe' ? num(`${prefix}.router_scaling_factor`, 2.826) : 1.0;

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
        await onRow(r + i, rowF32);
      }
    }
  }
}
