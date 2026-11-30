import { open, type FileHandle } from 'node:fs/promises';
import path from 'node:path';
import protobuf from 'protobufjs';
import schema from '../converter/schema.json';
import { GgufReader, quantizeRowBlock64Q2, quantizeRowBlock64Q4 } from './gguf.js';
import type { HyMt3ArchitectureConfig } from './types.js';

const modelType = protobuf.Root.fromJSON(schema).lookupType('onnx.ModelProto');

const ONNX_FLOAT = 1;
const ONNX_UINT8 = 2;
const ONNX_INT32 = 6;
const ONNX_INT64 = 7;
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
  const nb = Math.ceil(cols / 64);
  const qRowBytes = nb * 32;

  let totalRows = 0;
  for (const name of tensorNames) {
    const info = gguf.tensors.get(name);
    if (!info) throw new Error(`Missing GGUF tensor: ${name}`);
    if (info.dims[0] !== cols) {
      throw new Error(`Tensor ${name} cols=${info.dims[0]} != expected ${cols}`);
    }
    totalRows += info.dims.slice(1).reduce((a, b) => a * b, 1);
  }

  const allScales = new Float32Array(totalRows * nb);
  const qRowBuf = new Uint8Array(qRowBytes);
  const sRowBuf = new Float32Array(nb);
  let rowCursor = 0;

  const qRef = await writer.writeStreamed(async append => {
    for (const name of tensorNames) {
      await gguf.streamTensorRows(name, async (_r, rowF32) => {
        quantizeRowBlock64Q4(rowF32, cols, qRowBuf, 0, sRowBuf, 0);
        allScales.set(sRowBuf, rowCursor * nb);
        rowCursor++;
        await append(qRowBuf);
      });
    }
  });

  const scalesBytes = new Uint8Array(allScales.buffer, allScales.byteOffset, allScales.byteLength);
  const sRef = await writer.writeBlob(scalesBytes);

  return { totalRows, qRef, sRef };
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

async function writeMoeExpertsBinary(
  expertsPath: string,
  gguf: GgufReader,
  config: HyMt3ArchitectureConfig,
  bits: 2 | 4
): Promise<void> {
  const fh = await open(expertsPath, 'w');
  try {
    const header = Buffer.alloc(4096);
    header.write('MTMOE001', 0, 'ascii');
    header.writeUInt32LE(1, 8); // version
    header.writeUInt32LE(config.numHiddenLayers, 12);
    header.writeUInt32LE(config.firstMoeLayer, 16);
    header.writeUInt32LE(config.numExperts, 20);
    header.writeUInt32LE(config.numExpertsPerTok, 24);
    header.writeUInt32LE(config.hiddenSize, 28);
    header.writeUInt32LE(config.moeIntermediateSize, 32);
    header.writeUInt32LE(bits, 36);
    header.writeUInt32LE(64, 40); // blockSize
    header.writeFloatLE(Math.fround(config.routerScalingFactor), 44);
    header.writeUInt32LE(0, 48); // flags

    let cursor = 4096;
    await fh.write(header, 0, 4096, 0);

    const H = config.hiddenSize;
    const E_inter = config.moeIntermediateSize;
    const E = config.numExperts;
    const nbH = Math.ceil(H / 64);
    const nbE = Math.ceil(E_inter / 64);
    const qBytesPerBlock = bits === 4 ? 32 : 16;
    const quantizeRow = bits === 4 ? quantizeRowBlock64Q4 : quantizeRowBlock64Q2;

    const gateQBytes = E_inter * nbH * qBytesPerBlock;
    const gateSBytes = E_inter * nbH * 4;
    const upQBytes = gateQBytes;
    const upSBytes = gateSBytes;
    const downQBytes = H * nbE * qBytesPerBlock;
    const downSBytes = H * nbE * 4;
    const rawExpertBytes = gateQBytes + gateSBytes + upQBytes + upSBytes + downQBytes + downSBytes;
    const expertStride = alignUp64(rawExpertBytes);
    const expertBuf = Buffer.alloc(expertStride);

    const writeMatrixInto = async (
      tensorName: string,
      expertIdx: number,
      rows: number,
      cols: number,
      nb: number,
      qOffset: number,
      sOffset: number
    ) => {
      const qRowBytes = nb * qBytesPerBlock;
      const scales = new Float32Array(rows * nb);
      await gguf.streamTensorRows(
        tensorName,
        (rowIdx, rowF32) => {
          const localRow = rowIdx - expertIdx * rows;
          quantizeRow(rowF32, cols, expertBuf, qOffset + localRow * qRowBytes, scales, localRow * nb);
        },
        { startRow: expertIdx * rows, rowCount: rows }
      );
      Buffer.from(scales.buffer, scales.byteOffset, scales.byteLength).copy(expertBuf, sOffset);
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

      const gQOff = 0;
      const gSOff = gQOff + gateQBytes;
      const uQOff = gSOff + gateSBytes;
      const uSOff = uQOff + upQBytes;
      const dQOff = uSOff + upSBytes;
      const dSOff = dQOff + downQBytes;

      for (let e = 0; e < E; e++) {
        expertBuf.fill(0, rawExpertBytes);
        await writeMatrixInto(gateName, e, E_inter, H, nbH, gQOff, gSOff);
        await writeMatrixInto(upName, e, E_inter, H, nbH, uQOff, uSOff);
        await writeMatrixInto(downName, e, H, E_inter, nbE, dQOff, dSOff);

        let written = 0;
        while (written < expertStride) {
          const res = await fh.write(expertBuf, written, expertStride - written, cursor + written);
          written += res.bytesWritten;
        }
        cursor += expertStride;
      }
    }

    // Flush updated header with layerOffsets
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
  maxRopePositions?: number;
  repetitionPenalty?: number;
  expertBits?: 2 | 4;
}

export interface ConvertGgufResult {
  config: HyMt3ArchitectureConfig;
  onnxBytes: Uint8Array;
  externalDataBytes: number;
  hasExperts: boolean;
}

export async function convertGgufToOnnx(
  gguf: GgufReader,
  options: ConvertGgufToOnnxOptions
): Promise<ConvertGgufResult> {
  const config = gguf.getArchitectureConfig();
  const customOps = options.customOps ?? true;
  const maxRopePos = Math.min(config.maxPositionEmbeddings, options.maxRopePositions ?? 8192);
  const repPenalty = options.repetitionPenalty ?? (config.arch === 'hunyuan-moe' ? 1.0 : 1.05);

  if (!customOps && config.arch === 'hunyuan-moe') {
    throw new Error('MoE model (30B-A3B / hy_v3) requires customOps=true for com.mtran::MmapMoE');
  }

  const externalFilename = options.externalDataFilename ?? path.basename(options.externalDataPath);
  const writer = await ExternalDataWriter.create(options.externalDataPath, externalFilename);
  let hasExperts = false;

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

    const initializers: OnnxTensorProto[] = [];
    const nodes: OnnxNodeProto[] = [];
    let serial = 0;
    const nextName = (prefix: string) => `${prefix}_${++serial}`;

    const addFloatExternal = async (name: string, dims: number[], data: Float32Array) => {
      const ref = await writer.writeBlob(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
      initializers.push(writer.makeExternalTensor(name, dims, ONNX_FLOAT, ref));
      return name;
    };

    const addInt64Const = (name: string, dims: number[], vals: number[]) => {
      initializers.push({ name, dims, dataType: ONNX_INT64, int64Data: vals });
      return name;
    };

    const addNode = (
      opType: string,
      domain: string,
      input: string[],
      output: string[],
      ...attribute: OnnxAttribute[]
    ) => {
      nodes.push({
        name: nextName(opType),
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
    initializers.push(
      writer.makeExternalTensor(tokEmbQ4Name, [V, H / 2], ONNX_UINT8, embPacked.qRef),
      writer.makeExternalTensor(tokEmbScalesName, [V, nbH], ONNX_FLOAT, embPacked.sRef)
    );

    let lmHeadQ4Name = tokEmbQ4Name;
    let lmHeadScalesName = tokEmbScalesName;
    if (!config.tieWordEmbeddings) {
      const lmPacked = await streamQ4MatrixToExternal(writer, gguf, ['output.weight'], H);
      lmHeadQ4Name = 'lm_head_q4';
      lmHeadScalesName = 'lm_head_scales';
      initializers.push(
        writer.makeExternalTensor(
          lmHeadQ4Name,
          customOps ? [V, H / 2] : [V, nbH, 32],
          ONNX_UINT8,
          lmPacked.qRef
        ),
        writer.makeExternalTensor(lmHeadScalesName, [V, nbH], ONNX_FLOAT, lmPacked.sRef)
      );
    } else if (!customOps) {
      // Standard MatMulNBits expects [V, nbH, 32] pointing to the exact same external bytes
      lmHeadQ4Name = 'lm_head_q4_3d';
      initializers.push(writer.makeExternalTensor(lmHeadQ4Name, [V, nbH, 32], ONNX_UINT8, embPacked.qRef));
    }

    // 2. Cos/Sin RoPE cache
    const { cos, sin } = buildCosSinCache(config.ropeTheta, headDim, maxRopePos);
    const cosName = await addFloatExternal('cos_cache', [maxRopePos, headDim / 2], cos);
    const sinName = await addFloatExternal('sin_cache', [maxRopePos, headDim / 2], sin);

    // 3. Embedding GatherBlockQuantized
    const embOut = nextName('emb_out');
    addNode(
      'GatherBlockQuantized',
      'com.microsoft',
      [tokEmbQ4Name, 'input_ids', tokEmbScalesName],
      [embOut],
      ia('bits', 4),
      ia('block_size', 64),
      ia('gather_axis', 0),
      ia('quantize_axis', 1)
    );

    // 4. Layer 0 input norm
    const l0AttnNormW = await addFloatExternal(
      'blk_0_attn_norm',
      [H],
      await gguf.readTensorFloat32('blk.0.attn_norm.weight')
    );
    let currentNormed = nextName('l0_attn_in');
    let currentResidual = embOut;
    addNode(
      'RMSNormalization',
      '',
      [embOut, l0AttnNormW],
      [currentNormed],
      ia('axis', -1),
      fa('epsilon', eps)
    );

    // Preload output_norm for last layer's fused SkipSimplifiedLayerNormalization
    const outputNormW = await addFloatExternal(
      'output_norm_w',
      [H],
      await gguf.readTensorFloat32('output_norm.weight')
    );

    let nextAttnNormW = l0AttnNormW;

    // 5. Transformer layers
    for (let l = 0; l < L; l++) {
      const lp = `blk.${l}`;
      const qkvPacked = await streamQ4MatrixToExternal(
        writer,
        gguf,
        [`${lp}.attn_q.weight`, `${lp}.attn_k.weight`, `${lp}.attn_v.weight`],
        H
      );
      const qkvQ4 = `l${l}_qkv_q4`;
      const qkvScales = `l${l}_qkv_scales`;
      initializers.push(
        writer.makeExternalTensor(qkvQ4, [qDim + 2 * kvDim, nbH, 32], ONNX_UINT8, qkvPacked.qRef),
        writer.makeExternalTensor(qkvScales, [qDim + 2 * kvDim, nbH], ONNX_FLOAT, qkvPacked.sRef)
      );

      let qkvOut = nextName(`l${l}_qkv`);
      addNode(
        'MatMulNBits',
        'com.microsoft',
        [currentNormed, qkvQ4, qkvScales],
        [qkvOut],
        ia('K', H),
        ia('N', qDim + 2 * kvDim),
        ia('bits', 4),
        ia('block_size', 64),
        ia('accuracy_level', 4)
      );

      // Optional attention biases if present
      if (
        gguf.tensors.has(`${lp}.attn_q.bias`) &&
        gguf.tensors.has(`${lp}.attn_k.bias`) &&
        gguf.tensors.has(`${lp}.attn_v.bias`)
      ) {
        const bq = await gguf.readTensorFloat32(`${lp}.attn_q.bias`);
        const bk = await gguf.readTensorFloat32(`${lp}.attn_k.bias`);
        const bv = await gguf.readTensorFloat32(`${lp}.attn_v.bias`);
        const bAll = new Float32Array(qDim + 2 * kvDim);
        bAll.set(bq, 0);
        bAll.set(bk, qDim);
        bAll.set(bv, qDim + kvDim);
        const bName = await addFloatExternal(`l${l}_qkv_bias`, [qDim + 2 * kvDim], bAll);
        const biased = nextName(`l${l}_qkv_b`);
        addNode('Add', '', [qkvOut, bName], [biased]);
        qkvOut = biased;
      }

      const qNormData = gguf.tensors.has(`${lp}.attn_q_norm.weight`)
        ? await gguf.readTensorFloat32(`${lp}.attn_q_norm.weight`)
        : new Float32Array(headDim).fill(1);
      const kNormData = gguf.tensors.has(`${lp}.attn_k_norm.weight`)
        ? await gguf.readTensorFloat32(`${lp}.attn_k_norm.weight`)
        : new Float32Array(headDim).fill(1);
      const qNormW = await addFloatExternal(`l${l}_q_norm_w`, [headDim], qNormData);
      const kNormW = await addFloatExternal(`l${l}_k_norm_w`, [headDim], kNormData);

      let qReady: string;
      let kReady: string;
      let vReady: string;

      if (customOps) {
        qReady = nextName(`l${l}_q_rope_norm`);
        kReady = nextName(`l${l}_k_rope_norm`);
        vReady = nextName(`l${l}_v`);
        addNode(
          'HunyuanRoPEQKNorm',
          'com.mtran',
          [qkvOut, 'pos_ids', cosName, sinName, qNormW, kNormW],
          [qReady, kReady, vReady],
          ia('num_q_heads', qHeads),
          ia('num_kv_heads', kvHeads),
          ia('head_dim', headDim),
          fa('eps', eps)
        );
      } else {
        // Pure ORT fallback: Slice Q/K/V -> RotaryEmbedding (NeoX interleaved=0) -> Reshape+RMSNormalization
        const qRaw = nextName(`l${l}_q_raw`);
        const kRaw = nextName(`l${l}_k_raw`);
        const vRaw = nextName(`l${l}_v_raw`);
        const axisNeg1 = addInt64Const(nextName('axis'), [1], [-1]);
        addNode('Slice', '', [qkvOut, addInt64Const(nextName('s0'), [1], [0]), addInt64Const(nextName('e0'), [1], [qDim]), axisNeg1], [qRaw]);
        addNode('Slice', '', [qkvOut, addInt64Const(nextName('s1'), [1], [qDim]), addInt64Const(nextName('e1'), [1], [qDim + kvDim]), axisNeg1], [kRaw]);
        addNode('Slice', '', [qkvOut, addInt64Const(nextName('s2'), [1], [qDim + kvDim]), addInt64Const(nextName('e2'), [1], [qDim + 2 * kvDim]), axisNeg1], [vRaw]);

        const qRot = nextName(`l${l}_q_rot`);
        const kRot = nextName(`l${l}_k_rot`);
        addNode(
          'RotaryEmbedding',
          'com.microsoft',
          [qRaw, 'pos_ids', cosName, sinName],
          [qRot],
          ia('interleaved', 0),
          ia('num_heads', qHeads)
        );
        addNode(
          'RotaryEmbedding',
          'com.microsoft',
          [kRaw, 'pos_ids', cosName, sinName],
          [kRot],
          ia('interleaved', 0),
          ia('num_heads', kvHeads)
        );

        const q4d = nextName(`l${l}_q_4d`);
        const qNorm4d = nextName(`l${l}_q_norm4d`);
        qReady = nextName(`l${l}_q_norm`);
        addNode('Reshape', '', [qRot, addInt64Const(nextName('sh_q4'), [4], [0, 0, qHeads, headDim])], [q4d]);
        addNode('RMSNormalization', '', [q4d, qNormW], [qNorm4d], ia('axis', -1), fa('epsilon', eps));
        addNode('Reshape', '', [qNorm4d, addInt64Const(nextName('sh_q3'), [3], [0, 0, qDim])], [qReady]);

        const k4d = nextName(`l${l}_k_4d`);
        const kNorm4d = nextName(`l${l}_k_norm4d`);
        kReady = nextName(`l${l}_k_norm`);
        addNode('Reshape', '', [kRot, addInt64Const(nextName('sh_k4'), [4], [0, 0, kvHeads, headDim])], [k4d]);
        addNode('RMSNormalization', '', [k4d, kNormW], [kNorm4d], ia('axis', -1), fa('epsilon', eps));
        addNode('Reshape', '', [kNorm4d, addInt64Const(nextName('sh_k3'), [3], [0, 0, kvDim])], [kReady]);
        vReady = vRaw;
      }

      const attnCtx = nextName(`l${l}_attn_ctx`);
      addNode(
        'GroupQueryAttention',
        'com.microsoft',
        [qReady, kReady, vReady, `past_key_${l}`, `past_value_${l}`, 'seqlens_k', 'total_seqlen'],
        [attnCtx, `present_key_${l}`, `present_value_${l}`],
        ia('do_rotary', 0),
        ia('num_heads', qHeads),
        ia('kv_num_heads', kvHeads)
      );

      const woPacked = await streamQ4MatrixToExternal(writer, gguf, [`${lp}.attn_output.weight`], qDim);
      const nbQ = Math.ceil(qDim / 64);
      const woQ4 = `l${l}_wo_q4`;
      const woScales = `l${l}_wo_scales`;
      initializers.push(
        writer.makeExternalTensor(woQ4, [H, nbQ, 32], ONNX_UINT8, woPacked.qRef),
        writer.makeExternalTensor(woScales, [H, nbQ], ONNX_FLOAT, woPacked.sRef)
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

      const ffnNormW = await addFloatExternal(
        `l${l}_ffn_norm_w`,
        [H],
        await gguf.readTensorFloat32(`${lp}.ffn_norm.weight`)
      );
      const ffnIn = nextName(`l${l}_ffn_in`);
      const ffnResidual = nextName(`l${l}_ffn_res`);
      addNode(
        'SkipSimplifiedLayerNormalization',
        'com.microsoft',
        [currentResidual, attnOut, ffnNormW],
        [ffnIn, '', '', ffnResidual],
        fa('epsilon', eps)
      );

      // MLP (dense or shared expert + routed MoE)
      const isMoeLayer =
        config.arch === 'hunyuan-moe' &&
        l >= config.firstMoeLayer &&
        gguf.tensors.has(`${lp}.ffn_gate_exps.weight`);

      const useSharedNames = !gguf.tensors.has(`${lp}.ffn_gate.weight`) && gguf.tensors.has(`${lp}.ffn_gate_shexp.weight`);
      const gateTensor = useSharedNames ? `${lp}.ffn_gate_shexp.weight` : `${lp}.ffn_gate.weight`;
      const upTensor = useSharedNames ? `${lp}.ffn_up_shexp.weight` : `${lp}.ffn_up.weight`;
      const downTensor = useSharedNames ? `${lp}.ffn_down_shexp.weight` : `${lp}.ffn_down.weight`;

      const gateInfo = gguf.tensors.get(gateTensor);
      if (!gateInfo) throw new Error(`Missing FFN gate tensor for layer ${l}`);
      const inter = gateInfo.dims[1];
      const nbInter = Math.ceil(inter / 64);

      const gateUpPacked = await streamQ4MatrixToExternal(writer, gguf, [gateTensor, upTensor], H);
      const gateUpQ4 = `l${l}_gate_up_q4`;
      const gateUpScales = `l${l}_gate_up_scales`;
      initializers.push(
        writer.makeExternalTensor(gateUpQ4, [2 * inter, nbH, 32], ONNX_UINT8, gateUpPacked.qRef),
        writer.makeExternalTensor(gateUpScales, [2 * inter, nbH], ONNX_FLOAT, gateUpPacked.sRef)
      );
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

      let swigluOut: string;
      if (customOps) {
        swigluOut = nextName(`l${l}_swiglu`);
        addNode('SwiGLU', 'com.mtran', [gateUpOut], [swigluOut]);
      } else {
        const axisNeg1 = addInt64Const(nextName('axis'), [1], [-1]);
        const gatePart = nextName(`l${l}_gate`);
        const upPart = nextName(`l${l}_up`);
        const sigGate = nextName(`l${l}_sig`);
        const siluGate = nextName(`l${l}_silu`);
        swigluOut = nextName(`l${l}_swiglu`);
        addNode('Slice', '', [gateUpOut, addInt64Const(nextName('gs'), [1], [0]), addInt64Const(nextName('ge'), [1], [inter]), axisNeg1], [gatePart]);
        addNode('Slice', '', [gateUpOut, addInt64Const(nextName('us'), [1], [inter]), addInt64Const(nextName('ue'), [1], [2 * inter]), axisNeg1], [upPart]);
        addNode('Sigmoid', '', [gatePart], [sigGate]);
        addNode('Mul', '', [gatePart, sigGate], [siluGate]);
        addNode('Mul', '', [siluGate, upPart], [swigluOut]);
      }

      const downPacked = await streamQ4MatrixToExternal(writer, gguf, [downTensor], inter);
      const downQ4 = `l${l}_down_q4`;
      const downScales = `l${l}_down_scales`;
      initializers.push(
        writer.makeExternalTensor(downQ4, [H, nbInter, 32], ONNX_UINT8, downPacked.qRef),
        writer.makeExternalTensor(downScales, [H, nbInter], ONNX_FLOAT, downPacked.sRef)
      );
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

      let mlpOut = denseOut;
      if (isMoeLayer) {
        hasExperts = true;
        const routerW = await addFloatExternal(
          `l${l}_router_w`,
          [config.numExperts, H],
          await gguf.readTensorFloat32(`${lp}.ffn_gate_inp.weight`)
        );
        const biasName = gguf.tensors.has(`${lp}.ffn_gate_inp.bias`)
          ? `${lp}.ffn_gate_inp.bias`
          : gguf.tensors.has(`${lp}.exp_probs_b.bias`)
            ? `${lp}.exp_probs_b.bias`
            : undefined;
        const biasData = biasName
          ? await gguf.readTensorFloat32(biasName)
          : new Float32Array(config.numExperts);
        const routerBias = await addFloatExternal(`l${l}_router_bias`, [config.numExperts], biasData);
        const moeOut = nextName(`l${l}_moe_out`);
        addNode(
          'MmapMoE',
          'com.mtran',
          [ffnIn, routerW, routerBias],
          [moeOut],
          ia('layer_idx', l),
          ia('top_k', config.numExpertsPerTok),
          fa('route_scale', config.routerScalingFactor),
          sa('experts_path', options.expertsPath ? path.basename(options.expertsPath) : 'experts.mtran.bin')
        );
        mlpOut = nextName(`l${l}_mlp_sum`);
        addNode('Add', '', [denseOut, moeOut], [mlpOut]);
      }

      if (l < L - 1) {
        nextAttnNormW = await addFloatExternal(
          `blk_${l + 1}_attn_norm`,
          [H],
          await gguf.readTensorFloat32(`blk.${l + 1}.attn_norm.weight`)
        );
      }
      const nextNormW = l < L - 1 ? nextAttnNormW : outputNormW;
      currentNormed = nextName(`l${l}_out_normed`);
      currentResidual = nextName(`l${l}_out_res`);
      addNode(
        'SkipSimplifiedLayerNormalization',
        'com.microsoft',
        [ffnResidual, mlpOut, nextNormW],
        [currentNormed, '', '', currentResidual],
        fa('epsilon', eps)
      );
    }

    // 6. Final LM Head + ArgMax
    if (customOps) {
      addNode(
        'ShortlistLmHeadQ4',
        'com.mtran',
        [currentNormed, lmHeadQ4Name, lmHeadScalesName, 'shortlist_ids', 'penalized_ids', 'input_ids'],
        ['next_tokens'],
        fa('repetition_penalty', repPenalty)
      );
    } else {
      const logits = nextName('logits');
      addNode(
        'MatMulNBits',
        'com.microsoft',
        [currentNormed, lmHeadQ4Name, lmHeadScalesName],
        [logits],
        ia('K', H),
        ia('N', V),
        ia('bits', 4),
        ia('block_size', 64),
        ia('accuracy_level', 4)
      );
      addNode('ArgMax', '', [logits], ['next_tokens'], ia('axis', -1), ia('keepdims', 0));
    }

    if (hasExperts) {
      if (!options.expertsPath) {
        throw new Error('expertsPath is required for MoE GGUF conversion');
      }
      const expertBits = options.expertBits ?? 4;
      await writeMoeExpertsBinary(options.expertsPath, gguf, config, expertBits);
    }

    const inputs: OnnxValueInfoProto[] = [
      valueInfo('input_ids', ONNX_INT64, ['B', 'S']),
      valueInfo('pos_ids', ONNX_INT64, ['B', 'S']),
      valueInfo('seqlens_k', ONNX_INT32, ['B']),
      valueInfo('total_seqlen', ONNX_INT32, [1]),
      valueInfo('shortlist_ids', ONNX_INT32, ['N_short']),
      valueInfo('penalized_ids', ONNX_INT32, ['N_pen']),
    ];
    const outputs: OnnxValueInfoProto[] = [valueInfo('next_tokens', ONNX_INT64, ['B', 'S'])];

    for (let l = 0; l < L; l++) {
      inputs.push(
        valueInfo(`past_key_${l}`, ONNX_FLOAT, ['B', kvHeads, 'max_seq', headDim]),
        valueInfo(`past_value_${l}`, ONNX_FLOAT, ['B', kvHeads, 'max_seq', headDim])
      );
      outputs.push(
        valueInfo(`present_key_${l}`, ONNX_FLOAT, ['B', kvHeads, 'max_seq', headDim]),
        valueInfo(`present_value_${l}`, ONNX_FLOAT, ['B', kvHeads, 'max_seq', headDim])
      );
    }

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
        name: `hy_mt3_${config.modelType}`,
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
    const onnxBytes = modelType.encode(modelType.create(model)).finish();
    const externalDataBytes = await writer.close();

    return { config, onnxBytes, externalDataBytes, hasExperts };
  } catch (error) {
    await writer.close().catch(() => {});
    throw error;
  }
}
