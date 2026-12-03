import { open, type FileHandle } from 'node:fs/promises';
import path from 'node:path';
import protobuf from 'protobufjs';
import schema from '../converter/schema.json';
import { GgufReader, float32ToFp16Bits, fp16ToFloat32, quantizeRowBlock64Q2, quantizeRowBlock64Q4 } from './gguf.js';
import type {
  HyMt3ArchitectureConfig,
  HyMt3QuantFormat,
  HyMt3QuantMode,
  HyMt3TensorManifestEntry,
} from './types.js';

const modelType = protobuf.Root.fromJSON(schema).lookupType('onnx.ModelProto');

const ONNX_FLOAT = 1;
const ONNX_UINT8 = 2;
const ONNX_INT32 = 6;
const ONNX_INT64 = 7;
const ONNX_FLOAT16 = 10;
const DATA_LOCATION_EXTERNAL = 1;

interface OnnxAttribute {
  name: string;
  type: number;
  i?: number;
  f?: number;
  s?: Uint8Array;
  ints?: number[];
}

interface OnnxTensorProto {
  name: string;
  dims: number[];
  dataType: number;
  rawData?: Uint8Array;
  int64Data?: number[];
  dataLocation?: number;
  externalData?: Array<{ key: string; value: string }>;
}

interface OnnxNodeProto {
  name: string;
  opType: string;
  domain?: string;
  input: string[];
  output: string[];
  attribute: OnnxAttribute[];
}

interface OnnxValueInfoProto {
  name: string;
  type: object;
}

const ia = (name: string, i: number): OnnxAttribute => ({ name, type: 2, i });
const fa = (name: string, f: number): OnnxAttribute => ({ name, type: 1, f: Math.fround(f) });
const sa = (name: string, s: string): OnnxAttribute => ({ name, type: 3, s: Buffer.from(s, 'utf8') });

function valueInfo(name: string, elemType: number, dims: Array<number | string>): OnnxValueInfoProto {
  return {
    name,
    type: {
      tensorType: {
        elemType,
        shape: {
          dim: dims.map(d => (typeof d === 'string' ? { dimParam: d } : { dimValue: d })),
        },
      },
    },
  };
}

function alignUp64(val: number): number {
  const rem = val & 63;
  return rem === 0 ? val : val + (64 - rem);
}

const ZERO_PAD_64 = Buffer.alloc(64);

class ExternalDataWriter {
  private offset = 0;

  private constructor(
    private readonly fh: FileHandle,
    private readonly externalFilename: string
  ) {}

  static async create(filePath: string, externalFilename: string): Promise<ExternalDataWriter> {
    const fh = await open(filePath, 'w');
    return new ExternalDataWriter(fh, externalFilename);
  }

  async align64(): Promise<number> {
    const rem = this.offset & 63;
    if (rem !== 0) {
      const pad = 64 - rem;
      await this.writeAll(ZERO_PAD_64.subarray(0, pad));
      this.offset += pad;
    }
    return this.offset;
  }

  private async writeAll(buf: Uint8Array): Promise<void> {
    let written = 0;
    while (written < buf.length) {
      const res = await this.fh.write(buf, written, buf.length - written);
      written += res.bytesWritten;
    }
  }

  async writeBlob(data: Uint8Array): Promise<{ offset: number; length: number }> {
    const start = await this.align64();
    await this.writeAll(data);
    this.offset += data.byteLength;
    return { offset: start, length: data.byteLength };
  }

  async writeStreamed(
    writeFn: (append: (chunk: Uint8Array) => Promise<void>) => Promise<void>
  ): Promise<{ offset: number; length: number }> {
    const start = await this.align64();
    let length = 0;
    await writeFn(async chunk => {
      await this.writeAll(chunk);
      length += chunk.byteLength;
      this.offset += chunk.byteLength;
    });
    return { offset: start, length };
  }

  makeExternalTensor(
    name: string,
    dims: number[],
    dataType: number,
    ref: { offset: number; length: number }
  ): OnnxTensorProto {
    return {
      name,
      dims,
      dataType,
      dataLocation: DATA_LOCATION_EXTERNAL,
      externalData: [
        { key: 'location', value: this.externalFilename },
        { key: 'offset', value: String(ref.offset) },
        { key: 'length', value: String(ref.length) },
      ],
    };
  }

  async close(): Promise<number> {
    await this.fh.close();
    return this.offset;
  }
}

function quantizeRowSymmetric(
  bits: 2 | 3 | 4,
  row: Float32Array,
  cols: number,
  qOut: Uint8Array,
  qOutOffset: number,
  sOut: Float32Array | Uint16Array,
  sOutOffset: number,
  group16 = false
): void {
  if (bits === 4) {
    if (sOut instanceof Uint16Array) {
      const nb = Math.ceil(cols / 64);
      const tmpS = new Float32Array(nb);
      quantizeRowBlock64Q4(row, cols, qOut, qOutOffset, tmpS, 0);
      for (let b = 0; b < nb; b++) sOut[sOutOffset + b] = float32ToFp16Bits(tmpS[b]);
    } else {
      quantizeRowBlock64Q4(row, cols, qOut, qOutOffset, sOut, sOutOffset);
    }
    return;
  }
  if (bits === 3) {
    if (sOut instanceof Uint16Array) {
      quantizeRowBlock64Q3(row, cols, qOut, qOutOffset, sOut, sOutOffset);
    } else {
      const nb = Math.ceil(cols / 64);
      const tmpS = new Uint16Array(nb);
      quantizeRowBlock64Q3(row, cols, qOut, qOutOffset, tmpS, 0);
      for (let b = 0; b < nb; b++) sOut[sOutOffset + b] = fp16ToFloat32(tmpS[b]);
    }
    return;
  }
  if (group16) {
    if (sOut instanceof Uint16Array) {
      quantizeRowBlock64Q2G16(row, cols, qOut, qOutOffset, sOut, sOutOffset);
    } else {
      const nb = Math.ceil(cols / 64);
      const tmpS = new Uint16Array(nb);
      quantizeRowBlock64Q2G16(row, cols, qOut, qOutOffset, tmpS, 0);
      for (let b = 0; b < nb; b++) sOut[sOutOffset + b] = fp16ToFloat32(tmpS[b]);
    }
    return;
  }
  if (sOut instanceof Uint16Array) {
    quantizeRowBlock64Q2Mse(row, cols, qOut, qOutOffset, sOut, sOutOffset);
  } else {
    const nb = Math.ceil(cols / 64);
    const tmpS = new Uint16Array(nb);
    quantizeRowBlock64Q2Mse(row, cols, qOut, qOutOffset, tmpS, 0);
    for (let b = 0; b < nb; b++) sOut[sOutOffset + b] = fp16ToFloat32(tmpS[b]);
  }
}

async function streamQuantizedMatrixToExternal(
  writer: ExternalDataWriter,
  gguf: GgufReader,
  tensorNames: string[],
  cols: number,
  bits: 2 | 3 | 4 = 4,
  fp16Scales = false,
  transformRow?: (name: string, localRow: number, row: Float32Array) => void,
  group16 = false
): Promise<{
  totalRows: number;
  qRef: { offset: number; length: number };
  sRef: { offset: number; length: number };
}> {
  const nb = Math.ceil(cols / 64);
  const bpb = bits === 4 ? 32 : bits === 3 ? 24 : group16 ? 20 : 16;
  const qRowBytes = nb * bpb;

  let totalRows = 0;
  for (const name of tensorNames) {
    const info = gguf.tensors.get(name);
    if (!info) throw new Error(`Missing GGUF tensor: ${name}`);
    if (info.dims[0] !== cols) {
      throw new Error(`Tensor ${name} cols=${info.dims[0]} != expected ${cols}`);
    }
    totalRows += info.dims.slice(1).reduce((a, b) => a * b, 1);
  }

  const allScales = fp16Scales ? new Uint16Array(totalRows * nb) : new Float32Array(totalRows * nb);
  const chunkCap = Math.max(1, Math.min(256, Math.floor((2 * 1024 * 1024) / Math.max(1, qRowBytes))));
  const qChunkBuf = new Uint8Array(chunkCap * qRowBytes);
  let qChunkRows = 0;
  let rowCursor = 0;

  const qRef = await writer.writeStreamed(async append => {
    for (const name of tensorNames) {
      await gguf.streamTensorRows(name, (r, rowF32) => {
        if (transformRow) transformRow(name, r, rowF32);
        quantizeRowSymmetric(bits, rowF32, cols, qChunkBuf, qChunkRows * qRowBytes, allScales, rowCursor * nb, group16);
        qChunkRows++;
        rowCursor++;
        if (qChunkRows === chunkCap) {
          qChunkRows = 0;
          return append(qChunkBuf);
        }
      });
    }
    if (qChunkRows > 0) {
      await append(qChunkBuf.subarray(0, qChunkRows * qRowBytes));
    }
  });

  const scalesBytes = new Uint8Array(allScales.buffer, allScales.byteOffset, allScales.byteLength);
  const sRef = await writer.writeBlob(scalesBytes);

  return { totalRows, qRef, sRef };
}

async function streamQ4MatrixToExternal(
  writer: ExternalDataWriter,
  gguf: GgufReader,
  tensorNames: string[],
  cols: number
): Promise<{
  totalRows: number;
  qRef: { offset: number; length: number };
  sRef: { offset: number; length: number };
}> {
  return streamQuantizedMatrixToExternal(writer, gguf, tensorNames, cols, 4, false);
}

function buildCosSinCache(ropeTheta: number, headDim: number, maxPos: number): {
  cos: Float32Array;
  sin: Float32Array;
} {
  const halfDim = headDim / 2;
  const cos = new Float32Array(maxPos * halfDim);
  const sin = new Float32Array(maxPos * halfDim);
  const invFreq = new Float64Array(halfDim);
  for (let i = 0; i < halfDim; i++) {
    invFreq[i] = 1.0 / Math.pow(ropeTheta, (2 * i) / headDim);
  }
  for (let pos = 0; pos < maxPos; pos++) {
    const base = pos * halfDim;
    for (let i = 0; i < halfDim; i++) {
      const angle = pos * invFreq[i];
      cos[base + i] = Math.cos(angle);
      sin[base + i] = Math.sin(angle);
    }
  }
  return { cos, sin };
}

function packBlock64Bits3(qOut: Uint8Array, qBase: number, vals: Uint8Array): void {
  // Pack 64 3-bit values (8 elements -> 3 bytes, LSB-first) into 24 bytes.
  for (let g = 0; g < 8; g++) {
    const p = g << 3;
    const b0 =
      (vals[p] & 7) |
      ((vals[p + 1] & 7) << 3) |
      ((vals[p + 2] & 3) << 6);
    const b1 =
      ((vals[p + 2] >> 2) & 1) |
      ((vals[p + 3] & 7) << 1) |
      ((vals[p + 4] & 7) << 4) |
      ((vals[p + 5] & 1) << 7);
    const b2 =
      ((vals[p + 5] >> 1) & 3) |
      ((vals[p + 6] & 7) << 2) |
      ((vals[p + 7] & 7) << 5);
    const o = qBase + g * 3;
    qOut[o] = b0;
    qOut[o + 1] = b1;
    qOut[o + 2] = b2;
  }
}

function packBlock64Q3Planar(qOut: Uint8Array, qBase: number, vals: Uint8Array): void {
  // Canonical Q3_Block64 (24B/64 weights):
  //   bytes[0..15]: Mod4 lo2 (vals[4*j + 0..3] & 3 packed at bits 0,2,4,6)
  //   bytes[16..23]: 4x uint16_t LE lane-planar hi1 ((vals[4*j + lane] >> 2) & 1 at bit j)
  let hi0 = 0;
  let hi1 = 0;
  let hi2 = 0;
  let hi3 = 0;
  for (let j = 0; j < 16; j++) {
    const p = j << 2;
    const v0 = vals[p];
    const v1 = vals[p + 1];
    const v2 = vals[p + 2];
    const v3 = vals[p + 3];
    qOut[qBase + j] = (v0 & 3) | ((v1 & 3) << 2) | ((v2 & 3) << 4) | ((v3 & 3) << 6);
    if ((v0 & 4) !== 0) hi0 |= 1 << j;
    if ((v1 & 4) !== 0) hi1 |= 1 << j;
    if ((v2 & 4) !== 0) hi2 |= 1 << j;
    if ((v3 & 4) !== 0) hi3 |= 1 << j;
  }
  qOut[qBase + 16] = hi0 & 0xff;
  qOut[qBase + 17] = (hi0 >>> 8) & 0xff;
  qOut[qBase + 18] = hi1 & 0xff;
  qOut[qBase + 19] = (hi1 >>> 8) & 0xff;
  qOut[qBase + 20] = hi2 & 0xff;
  qOut[qBase + 21] = (hi2 >>> 8) & 0xff;
  qOut[qBase + 22] = hi3 & 0xff;
  qOut[qBase + 23] = (hi3 >>> 8) & 0xff;
}

const Q3_BLOCK64_BUF = new Uint8Array(64);

/** Quantize a float32 row into canonical symmetric 3-bit block64 (zp = 4, 24B/block, FP16 MSE-optimal scales). */
export function quantizeRowBlock64Q3(
  row: Float32Array,
  cols: number,
  qOut: Uint8Array,
  qOutOffset: number,
  sOut: Uint16Array,
  sOutOffset: number
): void {
  const nb = (cols + 63) >> 6;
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
    let s = -lo / 4 > hi / 3 ? -lo / 4 : hi / 3;
    if (s > 0) {
      for (let it = 0; it < 4 && s > 0; it++) {
        let num = 0;
        let den = 0;
        const inv = 1 / s;
        for (let j = start; j < end; j++) {
          const v = row[j];
          let q = Math.round(v * inv) + 4;
          if (q < 0) q = 0;
          else if (q > 7) q = 7;
          const c = q - 4;
          num += v * c;
          den += c * c;
        }
        if (den > 0 && num > 0) s = num / den;
      }
    }
    const sBits = float32ToFp16Bits(s);
    sOut[sOutOffset + b] = sBits;
    const scale = fp16ToFloat32(sBits);
    const qBase = qOutOffset + b * 24;
    if (scale === 0) {
      qOut.fill(0, qBase, qBase + 16);
      qOut.fill(0xff, qBase + 16, qBase + 24);
      continue;
    }
    const inv = 1 / scale;
    for (let j = 0; j < 64; j++) {
      const idx = start + j;
      const v = idx < end ? row[idx] : 0;
      let q = Math.round(v * inv) + 4;
      if (q < 0) q = 0;
      else if (q > 7) q = 7;
      Q3_BLOCK64_BUF[j] = q;
    }
    packBlock64Q3Planar(qOut, qBase, Q3_BLOCK64_BUF);
  }
}

/** Quantize a float32 row into symmetric 2-bit block64 (zp = 2, 16B/block, MSE-optimal signed FP16 scales). */
export function quantizeRowBlock64Q2Mse(
  row: Float32Array,
  cols: number,
  qOut: Uint8Array,
  qOutOffset: number,
  sOut: Uint16Array,
  sOutOffset: number
): void {
  const nb = (cols + 63) >> 6;
  for (let b = 0; b < nb; b++) {
    const start = b << 6;
    const end = cols < start + 64 ? cols : start + 64;
    let sumSq = 0;
    for (let j = start; j < end; j++) {
      const v = row[j];
      sumSq += v * v;
    }
    const qBase = qOutOffset + (b << 4);
    if (sumSq === 0) {
      sOut[sOutOffset + b] = 0;
      qOut.fill(0xaa, qBase, qBase + 16);
      continue;
    }
    const rms = Math.sqrt(sumSq / 64);
    const solveLloyd = (sInit: number): { s16Bits: number; scale: number; err: number } => {
      let s = sInit;
      for (let it = 0; it < 4 && s !== 0; it++) {
        let num = 0;
        let den = 0;
        const inv = 1 / s;
        for (let j = start; j < end; j++) {
          const v = row[j];
          let q = Math.round(v * inv) + 2;
          if (q < 0) q = 0;
          else if (q > 3) q = 3;
          const c = q - 2;
          num += v * c;
          den += c * c;
        }
        if (den > 0) s = num / den;
      }
      const s16Bits = float32ToFp16Bits(s);
      const scale = fp16ToFloat32(s16Bits);
      let err = 0;
      if (scale === 0) {
        err = sumSq;
      } else {
        const inv = 1 / scale;
        for (let j = start; j < end; j++) {
          const v = row[j];
          let q = Math.round(v * inv) + 2;
          if (q < 0) q = 0;
          else if (q > 3) q = 3;
          const d = (q - 2) * scale - v;
          err += d * d;
        }
      }
      return { s16Bits, scale, err };
    };

    let best = solveLloyd(rms * 0.7);
    for (const mult of [-0.7, 0.45, -0.45, 0.95, -0.95, 1.25, -1.25]) {
      const cand = solveLloyd(rms * mult);
      if (cand.err + 1e-12 < best.err) best = cand;
    }
    sOut[sOutOffset + b] = best.s16Bits;
    if (best.scale === 0) {
      qOut.fill(0xaa, qBase, qBase + 16);
      continue;
    }
    const inv = 1 / best.scale;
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

const Q2_G16_MULTS = new Float64Array([0.7, -0.7]);
const Q2_G16_SUB_RAW = new Float64Array(4);

/** Quantize a float32 row into Q2_G16 (20B/64: 16B Mod4 lo2 w/ zp=2 + 4B int8_t sub[4] in [-63..+63] + FP16 super-scale). */
export function quantizeRowBlock64Q2G16(
  row: Float32Array,
  cols: number,
  qOut: Uint8Array,
  qOutOffset: number,
  sOut: Uint16Array,
  sOutOffset: number
): void {
  const nb = (cols + 63) >> 6;
  for (let b = 0; b < nb; b++) {
    const start = b << 6;
    const end = cols < start + 64 ? cols : start + 64;
    const qBase = qOutOffset + b * 20;
    let maxSubAbs = 0;

    for (let g = 0; g < 4; g++) {
      const gs = start + (g << 4);
      const ge = end < gs + 16 ? end : gs + 16;
      if (gs >= ge) {
        Q2_G16_SUB_RAW[g] = 0;
        continue;
      }
      let gSumSq = 0;
      for (let j = gs; j < ge; j++) {
        const v = row[j];
        gSumSq += v * v;
      }
      if (gSumSq === 0) {
        Q2_G16_SUB_RAW[g] = 0;
        continue;
      }
      const gRms = Math.sqrt(gSumSq * 0.0625);
      let bestScale = 0;
      let bestErr = Infinity;
      for (let m = 0; m < 2; m++) {
        let s = gRms * Q2_G16_MULTS[m];
        for (let it = 0; it < 3 && s !== 0; it++) {
          let num = 0;
          let den = 0;
          const inv = 1 / s;
          for (let j = gs; j < ge; j++) {
            const v = row[j];
            let q = Math.round(v * inv) + 2;
            if (q < 0) q = 0;
            else if (q > 3) q = 3;
            const c = q - 2;
            num += v * c;
            den += c * c;
          }
          if (den > 0) s = num / den;
        }
        if (s !== 0) {
          let err = 0;
          const inv = 1 / s;
          for (let j = gs; j < ge; j++) {
            const v = row[j];
            let q = Math.round(v * inv) + 2;
            if (q < 0) q = 0;
            else if (q > 3) q = 3;
            const d = (q - 2) * s - v;
            err += d * d;
          }
          if (err < bestErr) {
            bestErr = err;
            bestScale = s;
          }
        }
      }
      Q2_G16_SUB_RAW[g] = bestScale;
      const absS = bestScale < 0 ? -bestScale : bestScale;
      if (absS > maxSubAbs) maxSubAbs = absS;
    }

    if (maxSubAbs === 0) {
      sOut[sOutOffset + b] = 0;
      qOut.fill(0xaa, qBase, qBase + 16);
      qOut.fill(0, qBase + 16, qBase + 20);
      continue;
    }

    const s16Bits = float32ToFp16Bits(maxSubAbs / 63);
    const superScale = fp16ToFloat32(s16Bits);
    if (superScale === 0) {
      sOut[sOutOffset + b] = 0;
      qOut.fill(0xaa, qBase, qBase + 16);
      qOut.fill(0, qBase + 16, qBase + 20);
      continue;
    }
    sOut[sOutOffset + b] = s16Bits;

    const invSuper = 1 / superScale;
    for (let g = 0; g < 4; g++) {
      let subI = Math.round(Q2_G16_SUB_RAW[g] * invSuper);
      if (subI > 63) subI = 63;
      else if (subI < -63) subI = -63;
      qOut[qBase + 16 + g] = subI & 0xff;
      const effScale = superScale * subI;
      const gByteBase = qBase + (g << 2);
      if (effScale === 0) {
        qOut.fill(0xaa, gByteBase, gByteBase + 4);
        continue;
      }
      const inv = 1 / effScale;
      const gs = start + (g << 4);
      if (gs + 16 <= end) {
        for (let j = 0; j < 4; j++) {
          const p = gs + (j << 2);
          let q0 = Math.round(row[p] * inv) + 2;
          let q1 = Math.round(row[p + 1] * inv) + 2;
          let q2 = Math.round(row[p + 2] * inv) + 2;
          let q3 = Math.round(row[p + 3] * inv) + 2;
          if (q0 < 0) q0 = 0; else if (q0 > 3) q0 = 3;
          if (q1 < 0) q1 = 0; else if (q1 > 3) q1 = 3;
          if (q2 < 0) q2 = 0; else if (q2 > 3) q2 = 3;
          if (q3 < 0) q3 = 0; else if (q3 > 3) q3 = 3;
          qOut[gByteBase + j] = q0 | (q1 << 2) | (q2 << 4) | (q3 << 6);
        }
      } else {
        for (let j = 0; j < 4; j++) {
          const p = gs + (j << 2);
          let packed = 0;
          for (let k = 0; k < 4; k++) {
            const idx = p + k;
            const v = idx < end ? row[idx] : 0;
            let q = Math.round(v * inv) + 2;
            if (q < 0) q = 0;
            else if (q > 3) q = 3;
            packed |= q << (k << 1);
          }
          qOut[gByteBase + j] = packed;
        }
      }
    }
  }
}

/** Quantize a float32 row into asymmetric per-block-64 (bits=2|3|4) with FP16 scale and FP16 zero/min. */
export function quantizeRowBlock64Asym(
  bits: 2 | 3 | 4,
  row: Float32Array,
  cols: number,
  qOut: Uint8Array,
  qOutOffset: number,
  sOut: Uint16Array,
  sOutOffset: number,
  zOut: Uint16Array,
  zOutOffset: number
): void {
  const nb = (cols + 63) >> 6;
  const qMax = (1 << bits) - 1;
  const bpb = bits === 4 ? 32 : bits === 3 ? 24 : 16;
  for (let b = 0; b < nb; b++) {
    const start = b << 6;
    const end = cols < start + 64 ? cols : start + 64;
    const count = end - start;
    let minVal = Infinity;
    let maxVal = -Infinity;
    for (let j = start; j < end; j++) {
      const v = row[j];
      if (v < minVal) minVal = v;
      if (v > maxVal) maxVal = v;
    }
    if (!Number.isFinite(minVal)) {
      minVal = 0;
      maxVal = 0;
    }
    let za = minVal;
    let sa = maxVal > minVal ? (maxVal - minVal) / qMax : 0;
    if (bits === 2 && sa > 0 && count > 0) {
      for (let it = 0; it < 4 && sa > 0; it++) {
        let sumV = 0;
        let sumQ = 0;
        let sumQ2 = 0;
        let sumQV = 0;
        const inv = 1 / sa;
        for (let j = start; j < end; j++) {
          const v = row[j];
          let q = Math.round((v - za) * inv);
          if (q < 0) q = 0;
          else if (q > 3) q = 3;
          sumV += v;
          sumQ += q;
          sumQ2 += q * q;
          sumQV += q * v;
        }
        const det = count * sumQ2 - sumQ * sumQ;
        if (det > 0) {
          const nextS = (count * sumQV - sumQ * sumV) / det;
          if (nextS > 0) {
            sa = nextS;
            za = (sumV - sa * sumQ) / count;
          }
        }
      }
    }
    const zBits = float32ToFp16Bits(za);
    const zero = fp16ToFloat32(zBits);
    const sBits = float32ToFp16Bits(Math.max(0, sa));
    const scale = fp16ToFloat32(sBits);
    sOut[sOutOffset + b] = sBits;
    zOut[zOutOffset + b] = zBits;

    const qBase = qOutOffset + b * bpb;
    if (scale === 0) {
      qOut.fill(0, qBase, qBase + bpb);
      continue;
    }
    const inv = 1 / scale;
    if (bits === 4) {
      for (let j = 0; j < 32; j++) {
        const i0 = start + (j << 1);
        const i1 = i0 + 1;
        let q0 = Math.round(((i0 < end ? row[i0] : zero) - zero) * inv);
        let q1 = Math.round(((i1 < end ? row[i1] : zero) - zero) * inv);
        if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
        if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
        qOut[qBase + j] = q0 | (q1 << 4);
      }
    } else if (bits === 2) {
      for (let j = 0; j < 16; j++) {
        const base = start + (j << 2);
        let packed = 0;
        for (let k = 0; k < 4; k++) {
          const idx = base + k;
          let q = Math.round(((idx < end ? row[idx] : zero) - zero) * inv);
          if (q < 0) q = 0; else if (q > 3) q = 3;
          packed |= q << (k << 1);
        }
        qOut[qBase + j] = packed;
      }
    } else {
      for (let j = 0; j < 64; j++) {
        const idx = start + j;
        let q = Math.round(((idx < end ? row[idx] : zero) - zero) * inv);
        if (q < 0) q = 0; else if (q > 7) q = 7;
        Q3_BLOCK64_BUF[j] = q;
      }
      packBlock64Bits3(qOut, qBase, Q3_BLOCK64_BUF);
    }
  }
}

async function writeMoeExpertsBinary(
  expertsPath: string,
  gguf: GgufReader,
  config: HyMt3ArchitectureConfig,
  bits: 2 | 3 | 4,
  asymmetric = false,
  group16 = false
): Promise<void> {
  const fh = await open(expertsPath, 'w');
  try {
    const useG16 = bits === 2 && group16;
    const useAsym = !useG16 && asymmetric;
    // flags = 3: bit 0 = uint16 fp16 scales, bit 1 = concatenated gate_up
    // flags |= 4: when bits==2 && group16 => Q2_G16 (20B/blk); otherwise asymmetric zeros
    const flags = useG16 ? 7 : useAsym ? 7 : 3;
    const header = Buffer.alloc(4096);
    header.write('MTMOE001', 0, 'ascii');
    header.writeUInt32LE(1, 8);
    header.writeUInt32LE(config.numHiddenLayers, 12);
    header.writeUInt32LE(config.firstMoeLayer, 16);
    header.writeUInt32LE(config.numExperts, 20);
    header.writeUInt32LE(config.numExpertsPerTok, 24);
    header.writeUInt32LE(config.hiddenSize, 28);
    header.writeUInt32LE(config.moeIntermediateSize, 32);
    header.writeUInt32LE(bits, 36);
    header.writeUInt32LE(64, 40);
    header.writeFloatLE(Math.fround(config.routerScalingFactor), 44);
    header.writeUInt32LE(flags, 48);

    let cursor = 4096;
    await fh.write(header, 0, 4096, 0);

    const H = config.hiddenSize;
    const E_inter = config.moeIntermediateSize;
    const E = config.numExperts;
    const nbH = Math.ceil(H / 64);
    const nbE = Math.ceil(E_inter / 64);
    const qBytesPerBlock = bits === 4 ? 32 : bits === 3 ? 24 : useG16 ? 20 : 16;

    const guQRowBytes = nbH * qBytesPerBlock;
    const downQRowBytes = nbE * qBytesPerBlock;
    const guQBytes = 2 * E_inter * guQRowBytes;
    const guSBytes = 2 * E_inter * nbH * 2;
    const guZBytes = useAsym ? guSBytes : 0;
    const downQBytes = H * downQRowBytes;
    const downSBytes = H * nbE * 2;
    const downZBytes = useAsym ? downSBytes : 0;
    const rawExpertBytes = guQBytes + guSBytes + guZBytes + downQBytes + downSBytes + downZBytes;
    const expertStride = alignUp64(rawExpertBytes);

    const guQOff = 0;
    const guSOff = guQOff + guQBytes;
    const guZOff = guSOff + guSBytes;
    const downQOff = guZOff + guZBytes;
    const downSOff = downQOff + downQBytes;
    const downZOff = downSOff + downSBytes;
    const guSHalfOff = guSOff >>> 1;
    const guZHalfOff = guZOff >>> 1;
    const downSHalfOff = downSOff >>> 1;
    const downZHalfOff = downZOff >>> 1;
    const expertStrideHalves = expertStride >>> 1;

    const quantizeRowSym =
      bits === 4
        ? quantizeRowBlock64Q4
        : bits === 3
          ? quantizeRowBlock64Q3
          : useG16
            ? quantizeRowBlock64Q2G16
            : quantizeRowBlock64Q2Mse;

    const maxLayerChunkBytes = 384 * 1024 * 1024;
    const expertsPerChunk = Math.max(1, Math.min(E, Math.floor(maxLayerChunkBytes / expertStride)));
    const layerAb = new ArrayBuffer(expertsPerChunk * expertStride);
    const layerBuf = Buffer.from(layerAb);
    const layerScales = new Uint16Array(layerAb);

    const writeSeq = async (byteLen: number) => {
      const writeChunk = 16 * 1024 * 1024;
      let written = 0;
      while (written < byteLen) {
        const len = Math.min(writeChunk, byteLen - written);
        const res = await fh.write(layerBuf, written, len, cursor + written);
        written += res.bytesWritten;
      }
      cursor += byteLen;
    };

    for (let l = 0; l < config.numHiddenLayers; l++) {
      const gateName = `blk.${l}.ffn_gate_exps.weight`;
      const upName = `blk.${l}.ffn_up_exps.weight`;
      const downName = `blk.${l}.ffn_down_exps.weight`;
      if (l < config.firstMoeLayer || !gguf.tensors.has(gateName)) {
        header.writeBigUInt64LE(0n, 64 + l * 8);
        continue;
      }

      cursor = alignUp64(cursor);
      header.writeBigUInt64LE(BigInt(cursor), 64 + l * 8);

      for (let eStart = 0; eStart < E; eStart += expertsPerChunk) {
        const chunkE = Math.min(expertsPerChunk, E - eStart);
        if (expertStride > rawExpertBytes) {
          for (let le = 0; le < chunkE; le++) {
            layerBuf.fill(0, le * expertStride + rawExpertBytes, (le + 1) * expertStride);
          }
        }

        const gateStartRow = eStart * E_inter;
        await gguf.streamTensorRows(
          gateName,
          (rowIdx, rowF32) => {
            const rel = rowIdx - gateStartRow;
            const le = Math.floor(rel / E_inter);
            const localRow = rel - le * E_inter;
            if (useAsym) {
              quantizeRowBlock64Asym(
                bits,
                rowF32,
                H,
                layerBuf,
                le * expertStride + guQOff + localRow * guQRowBytes,
                layerScales,
                le * expertStrideHalves + guSHalfOff + localRow * nbH,
                layerScales,
                le * expertStrideHalves + guZHalfOff + localRow * nbH
              );
            } else {
              quantizeRowSym(
                rowF32,
                H,
                layerBuf,
                le * expertStride + guQOff + localRow * guQRowBytes,
                layerScales,
                le * expertStrideHalves + guSHalfOff + localRow * nbH
              );
            }
          },
          { startRow: gateStartRow, rowCount: chunkE * E_inter }
        );

        await gguf.streamTensorRows(
          upName,
          (rowIdx, rowF32) => {
            const rel = rowIdx - gateStartRow;
            const le = Math.floor(rel / E_inter);
            const guRow = E_inter + (rel - le * E_inter);
            if (useAsym) {
              quantizeRowBlock64Asym(
                bits,
                rowF32,
                H,
                layerBuf,
                le * expertStride + guQOff + guRow * guQRowBytes,
                layerScales,
                le * expertStrideHalves + guSHalfOff + guRow * nbH,
                layerScales,
                le * expertStrideHalves + guZHalfOff + guRow * nbH
              );
            } else {
              quantizeRowSym(
                rowF32,
                H,
                layerBuf,
                le * expertStride + guQOff + guRow * guQRowBytes,
                layerScales,
                le * expertStrideHalves + guSHalfOff + guRow * nbH
              );
            }
          },
          { startRow: gateStartRow, rowCount: chunkE * E_inter }
        );

        const downStartRow = eStart * H;
        await gguf.streamTensorRows(
          downName,
          (rowIdx, rowF32) => {
            const rel = rowIdx - downStartRow;
            const le = Math.floor(rel / H);
            const localRow = rel - le * H;
            if (useAsym) {
              quantizeRowBlock64Asym(
                bits,
                rowF32,
                E_inter,
                layerBuf,
                le * expertStride + downQOff + localRow * downQRowBytes,
                layerScales,
                le * expertStrideHalves + downSHalfOff + localRow * nbE,
                layerScales,
                le * expertStrideHalves + downZHalfOff + localRow * nbE
              );
            } else {
              quantizeRowSym(
                rowF32,
                E_inter,
                layerBuf,
                le * expertStride + downQOff + localRow * downQRowBytes,
                layerScales,
                le * expertStrideHalves + downSHalfOff + localRow * nbE
              );
            }
          },
          { startRow: downStartRow, rowCount: chunkE * H }
        );

        await writeSeq(chunkE * expertStride);
      }
    }

    await fh.write(header, 0, 4096, 0);
  } finally {
    await fh.close();
  }
}

export interface ConvertGgufToOnnxOptions {
  onnxPath: string;
  externalDataPath: string;
  externalDataFilename?: string;
  expertsPath?: string;
  customOps?: boolean;
  emitGpuOnnx?: boolean;
  maxRopePositions?: number;
  repetitionPenalty?: number;
  expertBits?: 2 | 3 | 4;
  asymmetricMoe?: boolean;
  qkNormBeforeRope?: boolean;
  quantMode?: HyMt3QuantMode;
  fp16Scales?: boolean;
  noEqualization?: boolean;
  layerQuantPlan?: LayerQuantBits[];
  q2Group16?: boolean;
}

export interface ConvertGgufResult {
  config: HyMt3ArchitectureConfig;
  onnxBytes: Uint8Array;
  gpuOnnxBytes?: Uint8Array;
  externalDataBytes: number;
  hasExperts: boolean;
  tensors: Record<string, HyMt3TensorManifestEntry>;
}

function encodeModelProto(
  name: string,
  nodes: OnnxNodeProto[],
  initializers: OnnxTensorProto[],
  inputs: OnnxValueInfoProto[],
  outputs: OnnxValueInfoProto[],
  customOps: boolean
): Uint8Array {
  const opsetImport = [
    { domain: '', version: 23 },
    { domain: 'com.microsoft', version: 1 },
    ...(customOps ? [{ domain: 'com.mtran', version: 1 }] : []),
  ];
  const model = {
    irVersion: 10,
    producerName: 'mtranserver-hy-mt3',
    opsetImport,
    graph: {
      name,
      node: nodes,
      initializer: initializers,
      input: inputs,
      output: outputs,
    },
  };
  const verifyErr = modelType.verify(model);
  if (verifyErr) {
    throw new Error(`Invalid Hy-MT3 ONNX protobuf: ${verifyErr}`);
  }
  return modelType.encode(modelType.create(model)).finish();
}

export interface LayerQuantBits {
  qkv: 2 | 3 | 4;
  o: 2 | 3 | 4;
  gu: 2 | 3 | 4;
  d: 2 | 3 | 4;
}

interface LayerEqualizationScales {
  ln1Scale: Float32Array;
  ln2Scale?: Float32Array;
  vScale: Float32Array;
  oInvScale: Float32Array;
  upScale: Float32Array;
  downInvScale: Float32Array;
}

function quantFormatForBits(bits: 2 | 3 | 4): 'q2_b64' | 'q3_b64' | 'q4_b64' {
  return bits === 4 ? 'q4_b64' : bits === 3 ? 'q3_b64' : 'q2_b64';
}

function bytesPerBlockForBits(bits: 2 | 3 | 4): number {
  return bits === 4 ? 32 : bits === 3 ? 24 : 16;
}

export async function measureSampledQ2Sensitivity(gguf: GgufReader, tensorName: string): Promise<number> {
  const info = gguf.tensors.get(tensorName);
  if (!info) return 1.0;
  const cols = info.dims[0];
  const rows = info.dims.slice(1).reduce((a, b) => a * b, 1);
  if (cols === 0 || rows === 0) return 1.0;
  const step = Math.max(1, Math.floor(rows / 48));
  const nb = (cols + 63) >> 6;
  const qBuf = new Uint8Array(nb * 16);
  const sBuf = new Uint16Array(nb);
  let errSum = 0;
  let normSum = 0;
  let maxAbs = 0;
  let count = 0;
  for (let r = 0; r < rows; r += step) {
    await gguf.streamTensorRows(
      tensorName,
      (_idx, row) => {
        quantizeRowBlock64Q2Mse(row, cols, qBuf, 0, sBuf, 0);
        for (let b = 0; b < nb; b++) {
          const scale = fp16ToFloat32(sBuf[b]);
          const qBase = b * 16;
          for (let j = 0; j < 16; j++) {
            const p = qBuf[qBase + j];
            const cBase = b * 64 + j * 4;
            for (let k = 0; k < 4; k++) {
              const col = cBase + k;
              if (col >= cols) break;
              const orig = row[col];
              const abs = Math.abs(orig);
              if (abs > maxAbs) maxAbs = abs;
              const dq = (((p >>> (k * 2)) & 3) - 2) * scale;
              const d = dq - orig;
              errSum += d * d;
              normSum += orig * orig;
              count++;
            }
          }
        }
      },
      { startRow: r, rowCount: 1, chunkRows: 1 }
    );
  }
  const relRmse = Math.sqrt(errSum / Math.max(1e-12, normSum));
  const rms = Math.sqrt(normSum / Math.max(1, count));
  const outlierFactor = 1.0 + 0.05 * Math.min(10.0, maxAbs / Math.max(1e-6, rms));
  return relRmse * outlierFactor;
}

async function buildLayerQuantPlan(
  gguf: GgufReader,
  config: HyMt3ArchitectureConfig,
  quantMode: HyMt3QuantMode
): Promise<LayerQuantBits[]> {
  const L = config.numHiddenLayers;
  if (quantMode === 'q4' || L <= 2) {
    return Array.from({ length: L }, () => ({ qkv: 4, o: 4, gu: 4, d: 4 }));
  }
  if (quantMode === 'q3') {
    // Keep attention Q4 across all layers (small footprint, sensitive to Q3), compress middle FFN to Q3.
    return Array.from({ length: L }, (_v, l) => {
      const isEdge = l === 0 || l === L - 1;
      return { qkv: 4, o: 4, gu: isEdge ? 4 : 3, d: isEdge ? 4 : 3 };
    });
  }

  const middle: Array<{ l: number; ffnScore: number; gateScore: number; downScore: number; attnScore: number }> = [];
  for (let l = 1; l < L - 1; l++) {
    const lp = `blk.${l}`;
    const useShared = !gguf.tensors.has(`${lp}.ffn_gate.weight`) && gguf.tensors.has(`${lp}.ffn_gate_shexp.weight`);
    const downName = useShared ? `${lp}.ffn_down_shexp.weight` : `${lp}.ffn_down.weight`;
    const gateName = useShared ? `${lp}.ffn_gate_shexp.weight` : `${lp}.ffn_gate.weight`;
    const oName = `${lp}.attn_output.weight`;
    const edgeBonus = (l === 1 || l === L - 2) ? 1.25 : 1.0;
    const downScore = edgeBonus * (await measureSampledQ2Sensitivity(gguf, downName));
    const gateScore = edgeBonus * (await measureSampledQ2Sensitivity(gguf, gateName));
    const ffnScore = 0.65 * downScore + 0.35 * gateScore;
    const attnScore = edgeBonus * (await measureSampledQ2Sensitivity(gguf, oName));
    middle.push({ l, ffnScore, gateScore, downScore, attnScore });
  }

  const byFfn = [...middle].sort((a, b) => b.ffnScore - a.ffnScore);
  const byAttn = [...middle].sort((a, b) => b.attnScore - a.attnScore);

  if (quantMode === 'g16') {
    // Sensitivity-ranked Q2_G16 + Q4: protect attn, down, & edge layers at Q4; bottom ~22% inner gate_up use Q2_G16.
    const inner = middle.filter(x => x.l > 1 && x.l < L - 2);
    const byGate = [...inner].sort((a, b) => b.gateScore - a.gateScore);
    const guQ2Count = Math.max(1, Math.min(inner.length, Math.round(inner.length * 0.22)));
    const guQ2Set = new Set(byGate.slice(-guQ2Count).map(x => x.l));
    return Array.from({ length: L }, (_v, l) => ({
      qkv: 4,
      o: 4,
      gu: guQ2Set.has(l) ? 2 : 4,
      d: 4,
    }));
  }

  if (quantMode === 'mixed') {
    // Mixed: all attention stays Q4; top 40% most-sensitive middle FFN stay Q4, remaining middle FFN use Q3.
    const ffnQ4Count = Math.max(1, Math.round(middle.length * 0.4));
    const ffnQ4Set = new Set(byFfn.slice(0, ffnQ4Count).map(x => x.l));
    const plan: LayerQuantBits[] = new Array(L);
    for (let l = 0; l < L; l++) {
      if (l === 0 || l === L - 1) {
        plan[l] = { qkv: 4, o: 4, gu: 4, d: 4 };
      } else {
        const ffnB: 3 | 4 = ffnQ4Set.has(l) ? 4 : 3;
        plan[l] = { qkv: 4, o: 4, gu: ffnB, d: ffnB };
      }
    }
    return plan;
  }

  if (config.arch === 'hunyuan-dense') {
    // Dense compact: Q4+Q2 (avoids Q3 bitplane unpack bottleneck on AVX-VNNI while protecting attn & down at Q4).
    const innerMiddle = byFfn.filter(x => x.l > 1 && x.l < L - 2);
    const guQ2Count = Math.max(1, Math.min(innerMiddle.length, Math.floor(middle.length * 0.2)));
    const guQ2Set = new Set(innerMiddle.slice(-guQ2Count).map(x => x.l));
    const plan: LayerQuantBits[] = new Array(L);
    for (let l = 0; l < L; l++) {
      plan[l] = { qkv: 4, o: 4, gu: guQ2Set.has(l) ? 2 : 4, d: 4 };
    }
    return plan;
  }

  // MoE compact: top 50% middle attention stays Q4 (rest Q3); FFN uses Q3 except bottom 20% gate_up at Q2.
  const attnQ4Count = Math.max(2, Math.round(middle.length * 0.5));
  const guQ2Count = Math.max(1, Math.floor(middle.length * 0.2));
  const attnQ4Set = new Set(byAttn.slice(0, attnQ4Count).map(x => x.l));
  const guQ2Set = new Set(byFfn.slice(-guQ2Count).map(x => x.l));

  const plan: LayerQuantBits[] = new Array(L);
  for (let l = 0; l < L; l++) {
    if (l === 0 || l === L - 1) {
      plan[l] = { qkv: 4, o: 4, gu: 4, d: 4 };
    } else if (l === 1 || l === L - 2) {
      plan[l] = { qkv: 4, o: 4, gu: 3, d: 3 };
    } else {
      const attnB: 3 | 4 = attnQ4Set.has(l) ? 4 : 3;
      const guB: 2 | 3 = guQ2Set.has(l) ? 2 : 3;
      plan[l] = { qkv: attnB, o: attnB, gu: guB, d: 3 };
    }
  }
  return plan;
}

async function computeColMax(gguf: GgufReader, tensorNames: string[], cols: number): Promise<Float32Array> {
  const colMax = new Float32Array(cols);
  for (const name of tensorNames) {
    await gguf.streamTensorRows(name, (_r, row) => {
      for (let c = 0; c < cols; c++) {
        const a = Math.abs(row[c]);
        if (a > colMax[c]) colMax[c] = a;
      }
    });
  }
  return colMax;
}

async function computeRowMax(gguf: GgufReader, tensorName: string): Promise<Float32Array> {
  const info = gguf.tensors.get(tensorName);
  if (!info) throw new Error(`Missing GGUF tensor: ${tensorName}`);
  const rows = info.dims.slice(1).reduce((a, b) => a * b, 1);
  const rowMax = new Float32Array(rows);
  await gguf.streamTensorRows(tensorName, (r, row) => {
    let mx = 0;
    for (let c = 0; c < row.length; c++) {
      const a = Math.abs(row[c]);
      if (a > mx) mx = a;
    }
    rowMax[r] = mx;
  });
  return rowMax;
}

async function computeLayerEqualization(
  gguf: GgufReader,
  l: number,
  config: HyMt3ArchitectureConfig,
  isMoeLayer: boolean,
  gateTensor: string,
  upTensor: string,
  downTensor: string
): Promise<LayerEqualizationScales> {
  const lp = `blk.${l}`;
  const H = config.hiddenSize;
  const qHeads = config.numAttentionHeads;
  const kvHeads = config.numKeyValueHeads;
  const headDim = config.headDim;
  const qDim = qHeads * headDim;
  const kvDim = kvHeads * headDim;
  const groupSize = Math.max(1, Math.floor(qHeads / kvHeads));

  // 1. ln1 <-> qkv equalization (exact: ln1 * s, qkv / s)
  const ln1W = await gguf.readTensorFloat32(`${lp}.attn_norm.weight`);
  const qkvColMax = await computeColMax(gguf, [`${lp}.attn_q.weight`, `${lp}.attn_k.weight`, `${lp}.attn_v.weight`], H);
  const ln1Scale = new Float32Array(H);
  for (let c = 0; c < H; c++) {
    const s = Math.sqrt(Math.max(1e-6, qkvColMax[c]) / Math.max(1e-6, Math.abs(ln1W[c])));
    ln1Scale[c] = Math.min(2.0, Math.max(0.5, s));
  }

  // 2. v <-> o equalization (exact: v_row * s, o_col / s across GQA group)
  const vRowMax = await computeRowMax(gguf, `${lp}.attn_v.weight`);
  const oColMax = await computeColMax(gguf, [`${lp}.attn_output.weight`], qDim);
  const vScale = new Float32Array(kvDim);
  const oInvScale = new Float32Array(qDim);
  for (let kvh = 0; kvh < kvHeads; kvh++) {
    for (let d = 0; d < headDim; d++) {
      let oGrpMax = 0;
      for (let g = 0; g < groupSize; g++) {
        const qIdx = (kvh * groupSize + g) * headDim + d;
        if (oColMax[qIdx] > oGrpMax) oGrpMax = oColMax[qIdx];
      }
      const vIdx = kvh * headDim + d;
      const s = Math.min(3.0, Math.max(0.35, Math.sqrt(Math.max(1e-6, oGrpMax) / Math.max(1e-6, vRowMax[vIdx]))));
      vScale[vIdx] = s;
      const invS = 1 / s;
      for (let g = 0; g < groupSize; g++) {
        oInvScale[(kvh * groupSize + g) * headDim + d] = invS;
      }
    }
  }

  // 3. ln2 <-> gu equalization (only for non-MoE layers so MmapMoE stays unmodified)
  let ln2Scale: Float32Array | undefined;
  if (!isMoeLayer) {
    const ln2W = await gguf.readTensorFloat32(`${lp}.ffn_norm.weight`);
    const guColMax = await computeColMax(gguf, [gateTensor, upTensor], H);
    ln2Scale = new Float32Array(H);
    for (let c = 0; c < H; c++) {
      const s = Math.sqrt(Math.max(1e-6, guColMax[c]) / Math.max(1e-6, Math.abs(ln2W[c])));
      ln2Scale[c] = Math.min(2.0, Math.max(0.5, s));
    }
  }

  // 4. up <-> down equalization (exact: up_row * s, down_col / s)
  const upRowMax = await computeRowMax(gguf, upTensor);
  const inter = upRowMax.length;
  const downColMax = await computeColMax(gguf, [downTensor], inter);
  const upScale = new Float32Array(inter);
  const downInvScale = new Float32Array(inter);
  for (let i = 0; i < inter; i++) {
    const s = Math.min(3.5, Math.max(0.3, Math.sqrt(Math.max(1e-6, downColMax[i]) / Math.max(1e-6, upRowMax[i]))));
    upScale[i] = s;
    downInvScale[i] = 1 / s;
  }

  return { ln1Scale, ln2Scale, vScale, oInvScale, upScale, downInvScale };
}

export async function convertGgufToOnnx(
  gguf: GgufReader,
  options: ConvertGgufToOnnxOptions
): Promise<ConvertGgufResult> {
  const config = gguf.getArchitectureConfig();
  const customOps = options.customOps ?? true;
  const quantMode: HyMt3QuantMode = options.quantMode ?? 'q4';
  const fp16Scales = options.fp16Scales ?? quantMode !== 'q4';
  const eqEnv = (process.env.MTRAN_EXPORT_EQ ?? '').trim() === '1';
  const useMixedQuant = quantMode !== 'q4';
  const useEqualization = useMixedQuant && !options.noEqualization && eqEnv;
  const emitGpuOnnx =
    (options.emitGpuOnnx ?? (customOps && config.arch === 'hunyuan-dense')) && !useMixedQuant && !fp16Scales;
  const maxRopePos = Math.min(config.maxPositionEmbeddings, options.maxRopePositions ?? 8192);
  const repPenalty = options.repetitionPenalty ?? (config.arch === 'hunyuan-moe' ? 1.0 : 1.05);
  config.recommendedRepetitionPenalty = repPenalty;
  if (options.qkNormBeforeRope !== undefined) {
    config.qkNormBeforeRope = options.qkNormBeforeRope;
  }

  if (!customOps && config.arch === 'hunyuan-moe') {
    throw new Error('MoE model (30B-A3B / hy_v3) requires customOps=true for com.mtran::MmapMoE');
  }
  if (emitGpuOnnx && config.arch === 'hunyuan-moe') {
    throw new Error('Standard GPU ONNX graph is only supported for dense models');
  }

  const externalFilename = options.externalDataFilename ?? path.basename(options.externalDataPath);
  const writer = await ExternalDataWriter.create(options.externalDataPath, externalFilename);
  let hasExperts = false;
  const tensorManifest: Record<string, HyMt3TensorManifestEntry> = {};

  try {
    const H = config.hiddenSize;
    const V = config.vocabSize;
    const L = config.numHiddenLayers;
    const qHeads = config.numAttentionHeads;
    const kvHeads = config.numKeyValueHeads;
    const headDim = config.headDim;
    const qDim = qHeads * headDim;
    const kvDim = kvHeads * headDim;
    const eps = config.rmsNormEps;

    const sharedInitializers: OnnxTensorProto[] = [];
    const cpuOnlyInitializers: OnnxTensorProto[] = [];
    const gpuOnlyInitializers: OnnxTensorProto[] = [];

    const cpuNodes: OnnxNodeProto[] = [];
    const gpuNodes: OnnxNodeProto[] = [];
    let cpuSerial = 0;
    let gpuSerial = 0;
    const nextCpuName = (prefix: string) => `${prefix}_${++cpuSerial}`;
    const nextGpuName = (prefix: string) => `${prefix}_${++gpuSerial}`;

    const recordManifest = (
      manifestKey: string,
      dims: number[],
      dtype: 'uint8' | 'float32' | 'float16',
      ref: { offset: number; length: number },
      bits?: 2 | 3 | 4,
      qformat?: HyMt3QuantFormat
    ) => {
      tensorManifest[manifestKey] = {
        offset: ref.offset,
        length: ref.length,
        dims,
        dtype,
        ...(bits !== undefined ? { bits } : {}),
        ...(qformat !== undefined ? { qformat } : {}),
      };
    };

    const addFloatExternal = async (name: string, manifestKey: string, dims: number[], data: Float32Array) => {
      const ref = await writer.writeBlob(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
      sharedInitializers.push(writer.makeExternalTensor(name, dims, ONNX_FLOAT, ref));
      recordManifest(manifestKey, dims, 'float32', ref);
      return name;
    };

    const addGpuInt64Const = (name: string, dims: number[], vals: number[]) => {
      gpuOnlyInitializers.push({ name, dims, dataType: ONNX_INT64, int64Data: vals });
      return name;
    };

    const addCpuNode = (
      opType: string,
      domain: string,
      input: string[],
      output: string[],
      ...attribute: OnnxAttribute[]
    ) => {
      cpuNodes.push({
        name: nextCpuName(opType),
        opType,
        ...(domain ? { domain } : {}),
        input,
        output,
        attribute,
      });
    };

    const addGpuNode = (
      opType: string,
      domain: string,
      input: string[],
      output: string[],
      ...attribute: OnnxAttribute[]
    ) => {
      gpuNodes.push({
        name: nextGpuName(opType),
        opType,
        ...(domain ? { domain } : {}),
        input,
        output,
        attribute,
      });
    };

    // 1. Token embedding (and tied LM head)
    const embPacked = await streamQ4MatrixToExternal(writer, gguf, ['token_embd.weight'], H);
    const nbH = Math.ceil(H / 64);
    const tokEmbQ4Name = 'tok_embd_q4';
    const tokEmbScalesName = 'tok_embd_scales';
    sharedInitializers.push(
      writer.makeExternalTensor(tokEmbQ4Name, [V, H / 2], ONNX_UINT8, embPacked.qRef),
      writer.makeExternalTensor(tokEmbScalesName, [V, nbH], ONNX_FLOAT, embPacked.sRef)
    );
    recordManifest('emb_q4', [V, H / 2], 'uint8', embPacked.qRef);
    recordManifest('emb_scales', [V, nbH], 'float32', embPacked.sRef);

    let cpuLmHeadQ4Name = tokEmbQ4Name;
    let cpuLmHeadScalesName = tokEmbScalesName;
    let gpuLmHeadQ4Name = 'lm_head_q4_3d';
    let gpuLmHeadScalesName = tokEmbScalesName;

    if (!config.tieWordEmbeddings) {
      const lmPacked = await streamQ4MatrixToExternal(writer, gguf, ['output.weight'], H);
      cpuLmHeadQ4Name = 'lm_head_q4';
      cpuLmHeadScalesName = 'lm_head_scales';
      if (customOps) {
        cpuOnlyInitializers.push(writer.makeExternalTensor(cpuLmHeadQ4Name, [V, H / 2], ONNX_UINT8, lmPacked.qRef));
      } else {
        cpuOnlyInitializers.push(writer.makeExternalTensor(cpuLmHeadQ4Name, [V, nbH, 32], ONNX_UINT8, lmPacked.qRef));
      }
      sharedInitializers.push(writer.makeExternalTensor(cpuLmHeadScalesName, [V, nbH], ONNX_FLOAT, lmPacked.sRef));
      if (emitGpuOnnx) {
        gpuOnlyInitializers.push(writer.makeExternalTensor(gpuLmHeadQ4Name, [V, nbH, 32], ONNX_UINT8, lmPacked.qRef));
        gpuLmHeadScalesName = cpuLmHeadScalesName;
      }
      recordManifest('lm_head_q4', [V, H / 2], 'uint8', lmPacked.qRef);
      recordManifest('lm_head_scales', [V, nbH], 'float32', lmPacked.sRef);
    } else {
      if (!customOps) {
        cpuLmHeadQ4Name = 'lm_head_q4_3d';
        cpuOnlyInitializers.push(writer.makeExternalTensor(cpuLmHeadQ4Name, [V, nbH, 32], ONNX_UINT8, embPacked.qRef));
      }
      if (emitGpuOnnx) {
        gpuOnlyInitializers.push(writer.makeExternalTensor(gpuLmHeadQ4Name, [V, nbH, 32], ONNX_UINT8, embPacked.qRef));
      }
      recordManifest('lm_head_q4', [V, H / 2], 'uint8', embPacked.qRef);
      recordManifest('lm_head_scales', [V, nbH], 'float32', embPacked.sRef);
    }

    // 2. Cos/Sin RoPE cache
    const { cos, sin } = buildCosSinCache(config.ropeTheta, headDim, maxRopePos);
    const cosName = await addFloatExternal('cos_cache', 'cos_cache', [maxRopePos, headDim / 2], cos);
    const sinName = await addFloatExternal('sin_cache', 'sin_cache', [maxRopePos, headDim / 2], sin);

    // 3. Embedding GatherBlockQuantized
    const cpuEmbOut = nextCpuName('emb_out');
    addCpuNode(
      'GatherBlockQuantized',
      'com.microsoft',
      [tokEmbQ4Name, 'input_ids', tokEmbScalesName],
      [cpuEmbOut],
      ia('bits', 4),
      ia('block_size', 64),
      ia('gather_axis', 0),
      ia('quantize_axis', 1)
    );

    let gpuEmbOut = '';
    if (emitGpuOnnx) {
      gpuEmbOut = nextGpuName('emb_out');
      addGpuNode(
        'GatherBlockQuantized',
        'com.microsoft',
        [tokEmbQ4Name, 'input_ids', tokEmbScalesName],
        [gpuEmbOut],
        ia('bits', 4),
        ia('block_size', 64),
        ia('gather_axis', 0),
        ia('quantize_axis', 1)
      );
    }

    // 4. Layer 0 input norm + mixed-quant plan
    const quantPlan =
      options.layerQuantPlan && options.layerQuantPlan.length === config.numHiddenLayers
        ? options.layerQuantPlan
        : await buildLayerQuantPlan(gguf, config, quantMode);
    const resolveLayerFfnTensors = (layerIdx: number) => {
      const lp = `blk.${layerIdx}`;
      const isMoeLayer =
        config.arch === 'hunyuan-moe' &&
        layerIdx >= config.firstMoeLayer &&
        gguf.tensors.has(`${lp}.ffn_gate_exps.weight`);
      const useSharedNames = !gguf.tensors.has(`${lp}.ffn_gate.weight`) && gguf.tensors.has(`${lp}.ffn_gate_shexp.weight`);
      return {
        isMoeLayer,
        gateTensor: useSharedNames ? `${lp}.ffn_gate_shexp.weight` : `${lp}.ffn_gate.weight`,
        upTensor: useSharedNames ? `${lp}.ffn_up_shexp.weight` : `${lp}.ffn_up.weight`,
        downTensor: useSharedNames ? `${lp}.ffn_down_shexp.weight` : `${lp}.ffn_down.weight`,
      };
    };
    const useQ2G16 = options.q2Group16 ?? quantMode === 'g16';
    const qFormatOf = (bits: 2 | 3 | 4): HyMt3QuantFormat =>
      bits === 4 ? 'q4_b64' : bits === 3 ? 'q3_b64' : useQ2G16 ? 'q2_g16' : 'q2_b64';
    const qBytesOf = (bits: 2 | 3 | 4): number =>
      bits === 4 ? 32 : bits === 3 ? 24 : useQ2G16 ? 20 : 16;
    const scaleOnnxType = fp16Scales ? ONNX_FLOAT16 : ONNX_FLOAT;
    const scaleDtype = fp16Scales ? 'float16' : 'float32';

    const l0Meta = resolveLayerFfnTensors(0);
    let currentEq = useEqualization
      ? await computeLayerEqualization(gguf, 0, config, l0Meta.isMoeLayer, l0Meta.gateTensor, l0Meta.upTensor, l0Meta.downTensor)
      : undefined;
    const l0AttnNormData = await gguf.readTensorFloat32('blk.0.attn_norm.weight');
    if (currentEq) {
      for (let c = 0; c < H; c++) l0AttnNormData[c] *= currentEq.ln1Scale[c];
    }
    const l0AttnNormW = await addFloatExternal('blk_0_attn_norm', 'l0_ln1', [H], l0AttnNormData);
    let cpuNormed = nextCpuName('l0_attn_in');
    let cpuResidual = cpuEmbOut;
    addCpuNode('RMSNormalization', '', [cpuEmbOut, l0AttnNormW], [cpuNormed], ia('axis', -1), fa('epsilon', eps));

    let gpuNormed = '';
    let gpuResidual = gpuEmbOut;
    if (emitGpuOnnx) {
      gpuNormed = nextGpuName('l0_attn_in');
      addGpuNode('RMSNormalization', '', [gpuEmbOut, l0AttnNormW], [gpuNormed], ia('axis', -1), fa('epsilon', eps));
    }

    // Preload output_norm for final layer's fused SkipSimplifiedLayerNormalization
    const outputNormW = await addFloatExternal(
      'output_norm_w',
      'final_ln',
      [H],
      await gguf.readTensorFloat32('output_norm.weight')
    );

    let nextAttnNormW = l0AttnNormW;

    const emitStandardAttentionAndMlpLayer = (
      addNode: typeof addCpuNode,
      nextName: typeof nextCpuName,
      addConst: typeof addGpuInt64Const,
      l: number,
      normedIn: string,
      residualIn: string,
      qkvQ4: string,
      qkvScales: string,
      qkvBiasName: string | undefined,
      qNormW: string,
      kNormW: string,
      woQ4: string,
      woScales: string,
      ffnNormW: string,
      gateUpQ4: string,
      gateUpScales: string,
      inter: number,
      downQ4: string,
      downScales: string,
      nextNormW: string
    ) => {
      let qkvOut = nextName(`l${l}_qkv`);
      addNode(
        'MatMulNBits',
        'com.microsoft',
        [normedIn, qkvQ4, qkvScales],
        [qkvOut],
        ia('K', H),
        ia('N', qDim + 2 * kvDim),
        ia('bits', 4),
        ia('block_size', 64),
        ia('accuracy_level', 4)
      );
      if (qkvBiasName) {
        const biased = nextName(`l${l}_qkv_b`);
        addNode('Add', '', [qkvOut, qkvBiasName], [biased]);
        qkvOut = biased;
      }

      const qRaw = nextName(`l${l}_q_raw`);
      const kRaw = nextName(`l${l}_k_raw`);
      const vRaw = nextName(`l${l}_v_raw`);
      const axisNeg1 = addConst(nextName('axis'), [1], [-1]);
      addNode('Slice', '', [qkvOut, addConst(nextName('s0'), [1], [0]), addConst(nextName('e0'), [1], [qDim]), axisNeg1], [qRaw]);
      addNode('Slice', '', [qkvOut, addConst(nextName('s1'), [1], [qDim]), addConst(nextName('e1'), [1], [qDim + kvDim]), axisNeg1], [kRaw]);
      addNode('Slice', '', [qkvOut, addConst(nextName('s2'), [1], [qDim + kvDim]), addConst(nextName('e2'), [1], [qDim + 2 * kvDim]), axisNeg1], [vRaw]);

      let qReady: string;
      let kReady: string;
      if (config.qkNormBeforeRope) {
        const q4d = nextName(`l${l}_q_4d`);
        const qNorm4d = nextName(`l${l}_q_norm4d`);
        const qNormed = nextName(`l${l}_q_norm`);
        qReady = nextName(`l${l}_q_rot`);
        addNode('Reshape', '', [qRaw, addConst(nextName('sh_q4'), [4], [0, 0, qHeads, headDim])], [q4d]);
        addNode('RMSNormalization', '', [q4d, qNormW], [qNorm4d], ia('axis', -1), fa('epsilon', eps));
        addNode('Reshape', '', [qNorm4d, addConst(nextName('sh_q3'), [3], [0, 0, qDim])], [qNormed]);
        addNode('RotaryEmbedding', 'com.microsoft', [qNormed, 'pos_ids', cosName, sinName], [qReady], ia('interleaved', 0), ia('num_heads', qHeads));

        const k4d = nextName(`l${l}_k_4d`);
        const kNorm4d = nextName(`l${l}_k_norm4d`);
        const kNormed = nextName(`l${l}_k_norm`);
        kReady = nextName(`l${l}_k_rot`);
        addNode('Reshape', '', [kRaw, addConst(nextName('sh_k4'), [4], [0, 0, kvHeads, headDim])], [k4d]);
        addNode('RMSNormalization', '', [k4d, kNormW], [kNorm4d], ia('axis', -1), fa('epsilon', eps));
        addNode('Reshape', '', [kNorm4d, addConst(nextName('sh_k3'), [3], [0, 0, kvDim])], [kNormed]);
        addNode('RotaryEmbedding', 'com.microsoft', [kNormed, 'pos_ids', cosName, sinName], [kReady], ia('interleaved', 0), ia('num_heads', kvHeads));
      } else {
        const qRot = nextName(`l${l}_q_rot`);
        const kRot = nextName(`l${l}_k_rot`);
        addNode('RotaryEmbedding', 'com.microsoft', [qRaw, 'pos_ids', cosName, sinName], [qRot], ia('interleaved', 0), ia('num_heads', qHeads));
        addNode('RotaryEmbedding', 'com.microsoft', [kRaw, 'pos_ids', cosName, sinName], [kRot], ia('interleaved', 0), ia('num_heads', kvHeads));

        const q4d = nextName(`l${l}_q_4d`);
        const qNorm4d = nextName(`l${l}_q_norm4d`);
        qReady = nextName(`l${l}_q_norm`);
        addNode('Reshape', '', [qRot, addConst(nextName('sh_q4'), [4], [0, 0, qHeads, headDim])], [q4d]);
        addNode('RMSNormalization', '', [q4d, qNormW], [qNorm4d], ia('axis', -1), fa('epsilon', eps));
        addNode('Reshape', '', [qNorm4d, addConst(nextName('sh_q3'), [3], [0, 0, qDim])], [qReady]);

        const k4d = nextName(`l${l}_k_4d`);
        const kNorm4d = nextName(`l${l}_k_norm4d`);
        kReady = nextName(`l${l}_k_norm`);
        addNode('Reshape', '', [kRot, addConst(nextName('sh_k4'), [4], [0, 0, kvHeads, headDim])], [k4d]);
        addNode('RMSNormalization', '', [k4d, kNormW], [kNorm4d], ia('axis', -1), fa('epsilon', eps));
        addNode('Reshape', '', [kNorm4d, addConst(nextName('sh_k3'), [3], [0, 0, kvDim])], [kReady]);
      }

      const attnCtx = nextName(`l${l}_attn_ctx`);
      addNode(
        'GroupQueryAttention',
        'com.microsoft',
        [qReady, kReady, vRaw, `past_key_${l}`, `past_value_${l}`, 'seqlens_k', 'total_seqlen'],
        [attnCtx, `present_key_${l}`, `present_value_${l}`],
        ia('do_rotary', 0),
        ia('num_heads', qHeads),
        ia('kv_num_heads', kvHeads)
      );

      const attnOut = nextName(`l${l}_attn_out`);
      addNode(
        'MatMulNBits',
        'com.microsoft',
        [attnCtx, woQ4, woScales],
        [attnOut],
        ia('K', qDim),
        ia('N', H),
        ia('bits', 4),
        ia('block_size', 64),
        ia('accuracy_level', 4)
      );

      const ffnIn = nextName(`l${l}_ffn_in`);
      const ffnResidual = nextName(`l${l}_ffn_res`);
      addNode('SkipSimplifiedLayerNormalization', 'com.microsoft', [residualIn, attnOut, ffnNormW], [ffnIn, '', '', ffnResidual], fa('epsilon', eps));

      const gateUpOut = nextName(`l${l}_gate_up`);
      addNode(
        'MatMulNBits',
        'com.microsoft',
        [ffnIn, gateUpQ4, gateUpScales],
        [gateUpOut],
        ia('K', H),
        ia('N', 2 * inter),
        ia('bits', 4),
        ia('block_size', 64),
        ia('accuracy_level', 4)
      );

      const mlpAxisNeg1 = addConst(nextName('axis'), [1], [-1]);
      const gatePart = nextName(`l${l}_gate`);
      const upPart = nextName(`l${l}_up`);
      const sigGate = nextName(`l${l}_sig`);
      const siluGate = nextName(`l${l}_silu`);
      const swigluOut = nextName(`l${l}_swiglu`);
      addNode('Slice', '', [gateUpOut, addConst(nextName('gs'), [1], [0]), addConst(nextName('ge'), [1], [inter]), mlpAxisNeg1], [gatePart]);
      addNode('Slice', '', [gateUpOut, addConst(nextName('us'), [1], [inter]), addConst(nextName('ue'), [1], [2 * inter]), mlpAxisNeg1], [upPart]);
      addNode('Sigmoid', '', [gatePart], [sigGate]);
      addNode('Mul', '', [gatePart, sigGate], [siluGate]);
      addNode('Mul', '', [siluGate, upPart], [swigluOut]);

      const denseOut = nextName(`l${l}_dense_out`);
      addNode(
        'MatMulNBits',
        'com.microsoft',
        [swigluOut, downQ4, downScales],
        [denseOut],
        ia('K', inter),
        ia('N', H),
        ia('bits', 4),
        ia('block_size', 64),
        ia('accuracy_level', 4)
      );

      const outNormed = nextName(`l${l}_out_normed`);
      const outResidual = nextName(`l${l}_out_res`);
      addNode('SkipSimplifiedLayerNormalization', 'com.microsoft', [ffnResidual, denseOut, nextNormW], [outNormed, '', '', outResidual], fa('epsilon', eps));
      return { outNormed, outResidual };
    };

    // 5. Transformer layers
    for (let l = 0; l < L; l++) {
      const lp = `blk.${l}`;
      const layerBits = quantPlan[l];
      const layerMeta = resolveLayerFfnTensors(l);
      const eq = currentEq;

      const qkvBits = layerBits.qkv;
      const qkvQBytes = qBytesOf(qkvBits);
      const qkvPacked = await streamQuantizedMatrixToExternal(
        writer,
        gguf,
        [`${lp}.attn_q.weight`, `${lp}.attn_k.weight`, `${lp}.attn_v.weight`],
        H,
        qkvBits,
        fp16Scales,
        eq
          ? (name, r, rowF32) => {
              if (name === `${lp}.attn_v.weight`) {
                const vs = eq.vScale[r];
                for (let c = 0; c < H; c++) rowF32[c] = (rowF32[c] * vs) / eq.ln1Scale[c];
              } else {
                for (let c = 0; c < H; c++) rowF32[c] /= eq.ln1Scale[c];
              }
            }
          : undefined,
        useQ2G16
      );
      const qkvQ4 = `l${l}_qkv_q4`;
      const qkvScales = `l${l}_qkv_scales`;
      sharedInitializers.push(
        writer.makeExternalTensor(qkvQ4, [qDim + 2 * kvDim, nbH, qkvQBytes], ONNX_UINT8, qkvPacked.qRef),
        writer.makeExternalTensor(qkvScales, [qDim + 2 * kvDim, nbH], scaleOnnxType, qkvPacked.sRef)
      );
      recordManifest(
        qkvQ4,
        [qDim + 2 * kvDim, nbH, qkvQBytes],
        'uint8',
        qkvPacked.qRef,
        useMixedQuant || qkvBits !== 4 ? qkvBits : undefined,
        useMixedQuant || qkvBits !== 4 ? qFormatOf(qkvBits) : undefined
      );
      recordManifest(qkvScales, [qDim + 2 * kvDim, nbH], scaleDtype, qkvPacked.sRef);

      let qkvBiasName: string | undefined;
      if (
        gguf.tensors.has(`${lp}.attn_q.bias`) &&
        gguf.tensors.has(`${lp}.attn_k.bias`) &&
        gguf.tensors.has(`${lp}.attn_v.bias`)
      ) {
        const bq = await gguf.readTensorFloat32(`${lp}.attn_q.bias`);
        const bk = await gguf.readTensorFloat32(`${lp}.attn_k.bias`);
        const bv = await gguf.readTensorFloat32(`${lp}.attn_v.bias`);
        if (eq) {
          for (let r = 0; r < kvDim; r++) bv[r] *= eq.vScale[r];
        }
        const bAll = new Float32Array(qDim + 2 * kvDim);
        bAll.set(bq, 0);
        bAll.set(bk, qDim);
        bAll.set(bv, qDim + kvDim);
        qkvBiasName = await addFloatExternal(`l${l}_qkv_bias`, `l${l}_qkv_bias`, [qDim + 2 * kvDim], bAll);
      }

      const qNormData = gguf.tensors.has(`${lp}.attn_q_norm.weight`)
        ? await gguf.readTensorFloat32(`${lp}.attn_q_norm.weight`)
        : new Float32Array(headDim).fill(1);
      const kNormData = gguf.tensors.has(`${lp}.attn_k_norm.weight`)
        ? await gguf.readTensorFloat32(`${lp}.attn_k_norm.weight`)
        : new Float32Array(headDim).fill(1);
      const qNormW = await addFloatExternal(`l${l}_q_norm_w`, `l${l}_qn`, [headDim], qNormData);
      const kNormW = await addFloatExternal(`l${l}_k_norm_w`, `l${l}_kn`, [headDim], kNormData);

      const woBits = layerBits.o;
      const woQBytes = qBytesOf(woBits);
      const woPacked = await streamQuantizedMatrixToExternal(
        writer,
        gguf,
        [`${lp}.attn_output.weight`],
        qDim,
        woBits,
        fp16Scales,
        eq
          ? (_name, _r, rowF32) => {
              for (let c = 0; c < qDim; c++) rowF32[c] *= eq.oInvScale[c];
            }
          : undefined,
        useQ2G16
      );
      const nbQ = Math.ceil(qDim / 64);
      const woQ4 = `l${l}_wo_q4`;
      const woScales = `l${l}_wo_scales`;
      sharedInitializers.push(
        writer.makeExternalTensor(woQ4, [H, nbQ, woQBytes], ONNX_UINT8, woPacked.qRef),
        writer.makeExternalTensor(woScales, [H, nbQ], scaleOnnxType, woPacked.sRef)
      );
      recordManifest(
        `l${l}_o_q4`,
        [H, nbQ, woQBytes],
        'uint8',
        woPacked.qRef,
        useMixedQuant || woBits !== 4 ? woBits : undefined,
        useMixedQuant || woBits !== 4 ? qFormatOf(woBits) : undefined
      );
      recordManifest(`l${l}_o_scales`, [H, nbQ], scaleDtype, woPacked.sRef);

      const ffnNormData = await gguf.readTensorFloat32(`${lp}.ffn_norm.weight`);
      if (eq?.ln2Scale) {
        for (let c = 0; c < H; c++) ffnNormData[c] *= eq.ln2Scale[c];
      }
      const ffnNormW = await addFloatExternal(`l${l}_ffn_norm_w`, `l${l}_ln2`, [H], ffnNormData);

      const { isMoeLayer, gateTensor, upTensor, downTensor } = layerMeta;

      const gateInfo = gguf.tensors.get(gateTensor);
      if (!gateInfo) throw new Error(`Missing FFN gate tensor for layer ${l}`);
      const inter = gateInfo.dims[1];
      const nbInter = Math.ceil(inter / 64);

      const guBits = layerBits.gu;
      const guQBytes = qBytesOf(guBits);
      const gateUpPacked = await streamQuantizedMatrixToExternal(
        writer,
        gguf,
        [gateTensor, upTensor],
        H,
        guBits,
        fp16Scales,
        eq
          ? (name, r, rowF32) => {
              const ln2 = eq.ln2Scale;
              if (name === upTensor) {
                const us = eq.upScale[r];
                if (ln2) {
                  for (let c = 0; c < H; c++) rowF32[c] = (rowF32[c] * us) / ln2[c];
                } else {
                  for (let c = 0; c < H; c++) rowF32[c] *= us;
                }
              } else if (ln2) {
                for (let c = 0; c < H; c++) rowF32[c] /= ln2[c];
              }
            }
          : undefined,
        useQ2G16
      );
      const gateUpQ4 = `l${l}_gate_up_q4`;
      const gateUpScales = `l${l}_gate_up_scales`;
      sharedInitializers.push(
        writer.makeExternalTensor(gateUpQ4, [2 * inter, nbH, guQBytes], ONNX_UINT8, gateUpPacked.qRef),
        writer.makeExternalTensor(gateUpScales, [2 * inter, nbH], scaleOnnxType, gateUpPacked.sRef)
      );
      recordManifest(
        `l${l}_gu_q4`,
        [2 * inter, nbH, guQBytes],
        'uint8',
        gateUpPacked.qRef,
        useMixedQuant || guBits !== 4 ? guBits : undefined,
        useMixedQuant || guBits !== 4 ? qFormatOf(guBits) : undefined
      );
      recordManifest(`l${l}_gu_scales`, [2 * inter, nbH], scaleDtype, gateUpPacked.sRef);

      const downBits = layerBits.d;
      const downQBytes = qBytesOf(downBits);
      const downPacked = await streamQuantizedMatrixToExternal(
        writer,
        gguf,
        [downTensor],
        inter,
        downBits,
        fp16Scales,
        eq
          ? (_name, _r, rowF32) => {
              for (let c = 0; c < inter; c++) rowF32[c] *= eq.downInvScale[c];
            }
          : undefined,
        useQ2G16
      );
      const downQ4 = `l${l}_down_q4`;
      const downScales = `l${l}_down_scales`;
      sharedInitializers.push(
        writer.makeExternalTensor(downQ4, [H, nbInter, downQBytes], ONNX_UINT8, downPacked.qRef),
        writer.makeExternalTensor(downScales, [H, nbInter], scaleOnnxType, downPacked.sRef)
      );
      recordManifest(
        `l${l}_d_q4`,
        [H, nbInter, downQBytes],
        'uint8',
        downPacked.qRef,
        useMixedQuant || downBits !== 4 ? downBits : undefined,
        useMixedQuant || downBits !== 4 ? qFormatOf(downBits) : undefined
      );
      recordManifest(`l${l}_d_scales`, [H, nbInter], scaleDtype, downPacked.sRef);

      if (l < L - 1) {
        const nextMeta = resolveLayerFfnTensors(l + 1);
        currentEq = useEqualization
          ? await computeLayerEqualization(
              gguf,
              l + 1,
              config,
              nextMeta.isMoeLayer,
              nextMeta.gateTensor,
              nextMeta.upTensor,
              nextMeta.downTensor
            )
          : undefined;
        const nextLn1Data = await gguf.readTensorFloat32(`blk.${l + 1}.attn_norm.weight`);
        if (currentEq) {
          for (let c = 0; c < H; c++) nextLn1Data[c] *= currentEq.ln1Scale[c];
        }
        nextAttnNormW = await addFloatExternal(`blk_${l + 1}_attn_norm`, `l${l + 1}_ln1`, [H], nextLn1Data);
      } else {
        currentEq = undefined;
      }
      const nextNormW = l < L - 1 ? nextAttnNormW : outputNormW;

      if (customOps) {
        let qkvOut = nextCpuName(`l${l}_qkv`);
        addCpuNode(
          'MatMulNBits',
          'com.microsoft',
          [cpuNormed, qkvQ4, qkvScales],
          [qkvOut],
          ia('K', H),
          ia('N', qDim + 2 * kvDim),
          ia('bits', qkvBits),
          ia('block_size', 64),
          ia('accuracy_level', 4)
        );
        if (qkvBiasName) {
          const biased = nextCpuName(`l${l}_qkv_b`);
          addCpuNode('Add', '', [qkvOut, qkvBiasName], [biased]);
          qkvOut = biased;
        }
        const qReady = nextCpuName(`l${l}_q_rope_norm`);
        const kReady = nextCpuName(`l${l}_k_rope_norm`);
        const vReady = nextCpuName(`l${l}_v`);
        addCpuNode(
          'HunyuanRoPEQKNorm',
          'com.mtran',
          [qkvOut, 'pos_ids', cosName, sinName, qNormW, kNormW],
          [qReady, kReady, vReady],
          ia('num_q_heads', qHeads),
          ia('num_kv_heads', kvHeads),
          ia('head_dim', headDim),
          fa('eps', eps),
          ia('qk_norm_before_rope', config.qkNormBeforeRope ? 1 : 0)
        );
        const attnCtx = nextCpuName(`l${l}_attn_ctx`);
        addCpuNode(
          'GroupQueryAttention',
          'com.microsoft',
          [qReady, kReady, vReady, `past_key_${l}`, `past_value_${l}`, 'seqlens_k', 'total_seqlen'],
          [attnCtx, `present_key_${l}`, `present_value_${l}`],
          ia('do_rotary', 0),
          ia('num_heads', qHeads),
          ia('kv_num_heads', kvHeads)
        );
        const attnOut = nextCpuName(`l${l}_attn_out`);
        addCpuNode(
          'MatMulNBits',
          'com.microsoft',
          [attnCtx, woQ4, woScales],
          [attnOut],
          ia('K', qDim),
          ia('N', H),
          ia('bits', woBits),
          ia('block_size', 64),
          ia('accuracy_level', 4)
        );
        const ffnIn = nextCpuName(`l${l}_ffn_in`);
        const ffnResidual = nextCpuName(`l${l}_ffn_res`);
        addCpuNode(
          'SkipSimplifiedLayerNormalization',
          'com.microsoft',
          [cpuResidual, attnOut, ffnNormW],
          [ffnIn, '', '', ffnResidual],
          fa('epsilon', eps)
        );
        const gateUpOut = nextCpuName(`l${l}_gate_up`);
        addCpuNode(
          'MatMulNBits',
          'com.microsoft',
          [ffnIn, gateUpQ4, gateUpScales],
          [gateUpOut],
          ia('K', H),
          ia('N', 2 * inter),
          ia('bits', guBits),
          ia('block_size', 64),
          ia('accuracy_level', 4)
        );
        const swigluOut = nextCpuName(`l${l}_swiglu`);
        addCpuNode('SwiGLU', 'com.mtran', [gateUpOut], [swigluOut]);
        const denseOut = nextCpuName(`l${l}_dense_out`);
        addCpuNode(
          'MatMulNBits',
          'com.microsoft',
          [swigluOut, downQ4, downScales],
          [denseOut],
          ia('K', inter),
          ia('N', H),
          ia('bits', downBits),
          ia('block_size', 64),
          ia('accuracy_level', 4)
        );

        let mlpOut = denseOut;
        if (isMoeLayer) {
          hasExperts = true;
          const routerW = await addFloatExternal(
            `l${l}_router_w`,
            `l${l}_router_w`,
            [config.numExperts, H],
            await gguf.readTensorFloat32(`${lp}.ffn_gate_inp.weight`)
          );
          const biasName = [`${lp}.exp_probs_b`, `${lp}.exp_probs_b.bias`, `${lp}.ffn_gate_inp.bias`].find(n =>
            gguf.tensors.has(n)
          );
          const biasData = biasName
            ? await gguf.readTensorFloat32(biasName)
            : new Float32Array(config.numExperts);
          const routerBias = await addFloatExternal(`l${l}_router_bias`, `l${l}_router_bias`, [config.numExperts], biasData);
          const moeOut = nextCpuName(`l${l}_moe_out`);
          const expertsFilename = options.expertsPath
            ? path.basename(options.expertsPath).replace(/\.staging$/, '')
            : 'experts.mtran.bin';
          addCpuNode(
            'MmapMoE',
            'com.mtran',
            [ffnIn, routerW, routerBias],
            [moeOut],
            ia('layer_idx', l),
            ia('top_k', config.numExpertsPerTok),
            fa('route_scale', config.routerScalingFactor),
            sa('experts_path', expertsFilename)
          );
          mlpOut = nextCpuName(`l${l}_mlp_sum`);
          addCpuNode('Add', '', [denseOut, moeOut], [mlpOut]);
        }
        cpuNormed = nextCpuName(`l${l}_out_normed`);
        cpuResidual = nextCpuName(`l${l}_out_res`);
        addCpuNode(
          'SkipSimplifiedLayerNormalization',
          'com.microsoft',
          [ffnResidual, mlpOut, nextNormW],
          [cpuNormed, '', '', cpuResidual],
          fa('epsilon', eps)
        );
      } else {
        const res = emitStandardAttentionAndMlpLayer(
          addCpuNode,
          nextCpuName,
          (name, dims, vals) => {
            cpuOnlyInitializers.push({ name, dims, dataType: ONNX_INT64, int64Data: vals });
            return name;
          },
          l,
          cpuNormed,
          cpuResidual,
          qkvQ4,
          qkvScales,
          qkvBiasName,
          qNormW,
          kNormW,
          woQ4,
          woScales,
          ffnNormW,
          gateUpQ4,
          gateUpScales,
          inter,
          downQ4,
          downScales,
          nextNormW
        );
        cpuNormed = res.outNormed;
        cpuResidual = res.outResidual;
      }

      if (emitGpuOnnx) {
        const res = emitStandardAttentionAndMlpLayer(
          addGpuNode,
          nextGpuName,
          addGpuInt64Const,
          l,
          gpuNormed,
          gpuResidual,
          qkvQ4,
          qkvScales,
          qkvBiasName,
          qNormW,
          kNormW,
          woQ4,
          woScales,
          ffnNormW,
          gateUpQ4,
          gateUpScales,
          inter,
          downQ4,
          downScales,
          nextNormW
        );
        gpuNormed = res.outNormed;
        gpuResidual = res.outResidual;
      }
    }

    // 6. Final LM Head + ArgMax
    if (customOps) {
      addCpuNode(
        'ShortlistLmHeadQ4',
        'com.mtran',
        [cpuNormed, cpuLmHeadQ4Name, cpuLmHeadScalesName, 'shortlist_ids', 'penalized_ids', 'input_ids'],
        ['next_tokens'],
        fa('repetition_penalty', repPenalty)
      );
    } else {
      const logits = nextCpuName('logits');
      addCpuNode(
        'MatMulNBits',
        'com.microsoft',
        [cpuNormed, cpuLmHeadQ4Name, cpuLmHeadScalesName],
        [logits],
        ia('K', H),
        ia('N', V),
        ia('bits', 4),
        ia('block_size', 64),
        ia('accuracy_level', 4)
      );
      addCpuNode('ArgMax', '', [logits], ['next_tokens'], ia('axis', -1), ia('keepdims', 0));
    }

    if (emitGpuOnnx) {
      const gpuLogits = nextGpuName('logits');
      addGpuNode(
        'MatMulNBits',
        'com.microsoft',
        [gpuNormed, gpuLmHeadQ4Name, gpuLmHeadScalesName],
        [gpuLogits],
        ia('K', H),
        ia('N', V),
        ia('bits', 4),
        ia('block_size', 64),
        ia('accuracy_level', 4)
      );
      addGpuNode('ArgMax', '', [gpuLogits], ['next_tokens'], ia('axis', -1), ia('keepdims', 0));
    }

    if (hasExperts) {
      if (!options.expertsPath) {
        throw new Error('expertsPath is required for MoE GGUF conversion');
      }
      const expertBits = options.expertBits ?? 4;
      const asymEnv = process.env.MTRAN_EXPORT_MOE_ASYM?.trim().toLowerCase();
      const asymmetric = options.asymmetricMoe ?? (asymEnv === '1' || asymEnv === 'true' || asymEnv === 'yes');
      await writeMoeExpertsBinary(options.expertsPath, gguf, config, expertBits, asymmetric, useQ2G16);
    }

    const baseInputs: OnnxValueInfoProto[] = [
      valueInfo('input_ids', ONNX_INT64, ['B', 'S']),
      valueInfo('pos_ids', ONNX_INT64, ['B', 'S']),
      valueInfo('seqlens_k', ONNX_INT32, ['B']),
      valueInfo('total_seqlen', ONNX_INT32, [1]),
    ];
    const cpuInputs: OnnxValueInfoProto[] = [
      ...baseInputs,
      valueInfo('shortlist_ids', ONNX_INT32, ['N_short']),
      valueInfo('penalized_ids', ONNX_INT32, ['N_pen']),
    ];
    const gpuInputs: OnnxValueInfoProto[] = [...baseInputs];
    const outputs: OnnxValueInfoProto[] = [valueInfo('next_tokens', ONNX_INT64, ['B', 'S'])];

    for (let l = 0; l < L; l++) {
      const pk = valueInfo(`past_key_${l}`, ONNX_FLOAT, ['B', kvHeads, 'max_seq', headDim]);
      const pv = valueInfo(`past_value_${l}`, ONNX_FLOAT, ['B', kvHeads, 'max_seq', headDim]);
      cpuInputs.push(pk, pv);
      gpuInputs.push(pk, pv);
      outputs.push(
        valueInfo(`present_key_${l}`, ONNX_FLOAT, ['B', kvHeads, 'max_seq', headDim]),
        valueInfo(`present_value_${l}`, ONNX_FLOAT, ['B', kvHeads, 'max_seq', headDim])
      );
    }

    const onnxBytes = encodeModelProto(
      `hy_mt3_${config.modelType}`,
      cpuNodes,
      [...sharedInitializers, ...cpuOnlyInitializers],
      cpuInputs,
      outputs,
      customOps
    );

    const gpuOnnxBytes = emitGpuOnnx
      ? encodeModelProto(
          `hy_mt3_${config.modelType}_gpu`,
          gpuNodes,
          [...sharedInitializers, ...gpuOnlyInitializers],
          gpuInputs,
          outputs,
          false
        )
      : undefined;

    const externalDataBytes = await writer.close();

    return { config, onnxBytes, gpuOnnxBytes, externalDataBytes, hasExperts, tensors: tensorManifest };
  } catch (error) {
    await writer.close().catch(() => {});
    throw error;
  }
}
