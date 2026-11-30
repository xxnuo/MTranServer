import { afterAll, describe, expect, test } from 'bun:test';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import protobuf from 'protobufjs';
import schema from '../src/converter/schema.json';
import { exportHyMt3Model } from '../src/hy-mt3/exporter.js';
import { GgufReader, dequantizeRow, quantizeRowBlock64Q2, quantizeRowBlock64Q4 } from '../src/hy-mt3/gguf.js';
import { convertGgufToOnnx } from '../src/hy-mt3/graph-builder.js';
import {
  HY_MT3_LANGUAGES,
  GpuWorkerClient,
  HyMt3Tokenizer,
  buildHyMt3PromptParts,
  bytesToGpt2String,
  cleanupSharedHyMt3Engine,
  createHyMt3Engine,
  getHyMt3LanguagePairs,
  getHyMt3SupportedLanguages,
  getSharedHyMt3Engine,
  getSharedHyMt3RuntimeInfo,
  hasNativeLlmAddon,
  isHyMt3LanguageSupported,
  prepareHyMt3Model,
  resolveHyMt3Variant,
  shouldUseChinesePrompt,
} from '../src/hy-mt3/index.js';
import { GgmlType, GgufValueType } from '../src/hy-mt3/types.js';

const ModelProto = protobuf.Root.fromJSON(schema).lookupType('onnx.ModelProto');

const REPO_ROOT = fileURLToPath(new URL('..', import.meta.url));
const TEST_TMP_ROOT = path.resolve(
  process.env.MTRAN_TMP_DIR || path.join(REPO_ROOT, '.tmp'),
  `hy-mt3-converter-test-${process.pid}-${Date.now()}`
);

function float32ToFp16Bits(val: number): number {
  const f32 = new Float32Array(1);
  const u32 = new Uint32Array(f32.buffer);
  f32[0] = val;
  const x = u32[0];
  const sign = (x >>> 16) & 0x8000;
  let exp = ((x >>> 23) & 0xff) - 127 + 15;
  let mant = (x >> 13) & 0x03ff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x0400) >> (1 - exp);
    return sign | mant;
  }
  if (exp >= 0x1f) return sign | 0x7c00;
  return sign | (exp << 10) | mant;
}

function encodeQ8_0Row(row: Float32Array): Uint8Array {
  const nb = row.length / 32;
  const out = Buffer.alloc(nb * 34);
  for (let b = 0; b < nb; b++) {
    let amax = 0;
    for (let j = 0; j < 32; j++) amax = Math.max(amax, Math.abs(row[b * 32 + j]));
    const d = amax / 127;
    const dBits = float32ToFp16Bits(d);
    out.writeUInt16LE(dBits, b * 34);
    const inv = d === 0 ? 0 : 1 / d;
    for (let j = 0; j < 32; j++) {
      const q = d === 0 ? 0 : Math.max(-127, Math.min(127, Math.round(row[b * 32 + j] * inv)));
      out.writeInt8(q, b * 34 + 2 + j);
    }
  }
  return out;
}

function encodeQ4_KRow(row: Float32Array): Uint8Array {
  const nb = row.length / 256;
  const out = Buffer.alloc(nb * 144);
  for (let b = 0; b < nb; b++) {
    const bp = b * 144;
    let min = Infinity;
    let max = -Infinity;
    for (let j = 0; j < 256; j++) {
      const v = row[b * 256 + j];
      if (v < min) min = v;
      if (v > max) max = v;
    }
    const range = Math.max(1e-6, max - min);
    const d = range / 15;
    const dmin = Math.max(0, -min);
    out.writeUInt16LE(float32ToFp16Bits(d), bp);
    out.writeUInt16LE(float32ToFp16Bits(dmin), bp + 2);
    for (let i = 0; i < 8; i++) out[bp + 4 + i] = 1;
    for (let i = 8; i < 12; i++) out[bp + 4 + i] = 0x11;
    for (let j = 0; j < 256; j += 64) {
      const qBase = bp + 16 + (j / 64) * 32;
      for (let l = 0; l < 32; l++) {
        const q0 = Math.max(0, Math.min(15, Math.round((row[b * 256 + j + l] + dmin) / d)));
        const q1 = Math.max(0, Math.min(15, Math.round((row[b * 256 + j + l + 32] + dmin) / d)));
        out[qBase + l] = (q0 & 0xf) | ((q1 & 0xf) << 4);
      }
    }
  }
  return out;
}

function encodeF16Row(row: Float32Array): Uint8Array {
  const out = Buffer.alloc(row.length * 2);
  for (let i = 0; i < row.length; i++) out.writeUInt16LE(float32ToFp16Bits(row[i]), i * 2);
  return out;
}

function encodeF32Row(row: Float32Array): Uint8Array {
  const out = Buffer.alloc(row.length * 4);
  for (let i = 0; i < row.length; i++) out.writeFloatLE(row[i], i * 4);
  return out;
}

interface SyntheticKv {
  key: string;
  type: GgufValueType;
  value: unknown;
}

interface SyntheticTensor {
  name: string;
  dims: number[];
  type: GgmlType;
  data: Uint8Array;
}

function writeGgufString(chunks: Buffer[], s: string): void {
  const bytes = Buffer.from(s, 'utf8');
  const len = Buffer.alloc(8);
  len.writeBigUInt64LE(BigInt(bytes.length));
  chunks.push(len, bytes);
}

function writeGgufValue(chunks: Buffer[], type: GgufValueType, value: unknown): void {
  switch (type) {
    case GgufValueType.UINT32: {
      const b = Buffer.alloc(4);
      b.writeUInt32LE(Number(value));
      chunks.push(b);
      return;
    }
    case GgufValueType.INT32: {
      const b = Buffer.alloc(4);
      b.writeInt32LE(Number(value));
      chunks.push(b);
      return;
    }
    case GgufValueType.FLOAT32: {
      const b = Buffer.alloc(4);
      b.writeFloatLE(Number(value));
      chunks.push(b);
      return;
    }
    case GgufValueType.STRING:
      writeGgufString(chunks, String(value));
      return;
    case GgufValueType.ARRAY: {
      const arr = value as { elemType: GgufValueType; items: unknown[] };
      const hdr = Buffer.alloc(12);
      hdr.writeUInt32LE(arr.elemType, 0);
      hdr.writeBigUInt64LE(BigInt(arr.items.length), 4);
      chunks.push(hdr);
      for (const item of arr.items) writeGgufValue(chunks, arr.elemType, item);
      return;
    }
    default:
      throw new Error(`Unsupported test GGUF value type ${type}`);
  }
}

function buildSyntheticGgufBuffer(kvs: SyntheticKv[], tensors: SyntheticTensor[], alignment = 32): Buffer {
  const chunks: Buffer[] = [];
  const hdr = Buffer.alloc(24);
  hdr.writeUInt32LE(0x46554747, 0);
  hdr.writeUInt32LE(3, 4);
  hdr.writeBigUInt64LE(BigInt(tensors.length), 8);
  hdr.writeBigUInt64LE(BigInt(kvs.length), 16);
  chunks.push(hdr);

  for (const kv of kvs) {
    writeGgufString(chunks, kv.key);
    const t = Buffer.alloc(4);
    t.writeUInt32LE(kv.type);
    chunks.push(t);
    writeGgufValue(chunks, kv.type, kv.value);
  }

  let dataCursor = 0n;
  const alignedTensorOffsets: bigint[] = [];
  for (const tensor of tensors) {
    const rem = dataCursor % BigInt(alignment);
    if (rem !== 0n) dataCursor += BigInt(alignment) - rem;
    alignedTensorOffsets.push(dataCursor);
    dataCursor += BigInt(tensor.data.byteLength);

    writeGgufString(chunks, tensor.name);
    const dimHdr = Buffer.alloc(4 + tensor.dims.length * 8 + 4 + 8);
    dimHdr.writeUInt32LE(tensor.dims.length, 0);
    for (let i = 0; i < tensor.dims.length; i++) {
      dimHdr.writeBigUInt64LE(BigInt(tensor.dims[i]), 4 + i * 8);
    }
    const afterDims = 4 + tensor.dims.length * 8;
    dimHdr.writeUInt32LE(tensor.type, afterDims);
    dimHdr.writeBigUInt64LE(alignedTensorOffsets[alignedTensorOffsets.length - 1], afterDims + 4);
    chunks.push(dimHdr);
  }

  const headerBuf = Buffer.concat(chunks);
  const rem = headerBuf.length % alignment;
  const headerPad = rem === 0 ? 0 : alignment - rem;
  const outChunks = [headerBuf];
  if (headerPad > 0) outChunks.push(Buffer.alloc(headerPad));

  let cur = 0n;
  for (let i = 0; i < tensors.length; i++) {
    const pad = Number(alignedTensorOffsets[i] - cur);
    if (pad > 0) outChunks.push(Buffer.alloc(pad));
    outChunks.push(Buffer.from(tensors[i].data));
    cur = alignedTensorOffsets[i] + BigInt(tensors[i].data.byteLength);
  }

  return Buffer.concat(outChunks);
}

function buildMiniBpeVocab() {
  const tokens: string[] = [];
  const tokenTypes: number[] = [];
  for (let b = 0; b < 256; b++) {
    tokens.push(bytesToGpt2String(Uint8Array.of(b)));
    tokenTypes.push(1);
  }
  const merges: string[] = [];
  const addMerged = (a: string, b: string) => {
    merges.push(`${a} ${b}`);
    tokens.push(a + b);
    tokenTypes.push(1);
    return tokens.length - 1;
  };
  const bStr = (s: string) => bytesToGpt2String(new TextEncoder().encode(s));
  addMerged(bStr('H'), bStr('e'));
  addMerged(bStr('l'), bStr('l'));
  addMerged(bStr('He'), bStr('ll'));
  addMerged(bStr('Hell'), bStr('o'));
  addMerged(bStr(' '), bStr('w'));
  addMerged(bStr('o'), bStr('r'));
  addMerged(bStr('l'), bStr('d'));
  addMerged(bStr(' or'), bStr('ld'));
  addMerged(bStr(' w'), bStr('or'));
  addMerged(bStr(' wor'), bStr('ld'));

  const ni = bStr('你');
  const hao = bStr('好');
  for (const s of [ni, hao]) {
    const chars = Array.from(s);
    if (chars.length === 3) {
      addMerged(chars[0], chars[1]);
      addMerged(chars[0] + chars[1], chars[2]);
    }
  }
  addMerged(ni, hao);

  const bosId = tokens.length;
  tokens.push('<｜hy_begin▁of▁sentence｜>');
  tokenTypes.push(3);
  const userId = tokens.length;
  tokens.push('<｜hy_User｜>');
  tokenTypes.push(3);
  const assistantId = tokens.length;
  tokens.push('<｜hy_Assistant｜>');
  tokenTypes.push(3);
  const eosId = tokens.length;
  tokens.push('<｜hy_place▁holder▁no▁2｜>');
  tokenTypes.push(3);
  const reasoningId = tokens.length;
  tokens.push('<｜reasoning_mode｜>');
  tokenTypes.push(3);
  tokens.push('<think>');
  tokenTypes.push(3);
  tokens.push('</think>');
  tokenTypes.push(3);
  tokens.push('<|startoftext|>');
  tokenTypes.push(3);
  tokens.push('<|extra_0|>');
  tokenTypes.push(3);
  tokens.push('<|eos|>');
  tokenTypes.push(3);

  return { tokens, tokenTypes, merges, bosId, eosId, userId, assistantId, reasoningId };
}

function makeMatrixRows(
  rows: number,
  cols: number,
  encodeFn: (r: Float32Array) => Uint8Array,
  fillVal: (r: number, c: number) => number
): Buffer {
  const chunks: Buffer[] = [];
  const row = new Float32Array(cols);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) row[c] = fillVal(r, c);
    chunks.push(Buffer.from(encodeFn(row)));
  }
  return Buffer.concat(chunks);
}

afterAll(async () => {
  await cleanupSharedHyMt3Engine().catch(() => {});
  await fs.rm(TEST_TMP_ROOT, { recursive: true, force: true }).catch(() => {});
});

describe('Hy-MT3 102-language registry & shortlist', () => {
  test('contains all 102 official languages (33 + 5 + 64) and pairs', () => {
    expect(HY_MT3_LANGUAGES).toHaveLength(102);
    expect(HY_MT3_LANGUAGES.filter(l => l.tier === 'core33')).toHaveLength(33);
    expect(HY_MT3_LANGUAGES.filter(l => l.tier === 'minority5')).toHaveLength(5);
    expect(HY_MT3_LANGUAGES.filter(l => l.tier === 'extended64')).toHaveLength(64);

    const codes = getHyMt3SupportedLanguages();
    expect(new Set(codes).size).toBe(102);
    for (const expected of ['zh-Hans', 'zh-Hant', 'yue', 'bo', 'ug', 'mn', 'kk', 'kk-Cyrl', 'mn-Cyrl', 'nb', 'nn', 'tl', 'ceb', 'war']) {
      expect(isHyMt3LanguageSupported(expected)).toBe(true);
    }
    expect(isHyMt3LanguageSupported('no')).toBe(true);
    expect(isHyMt3LanguageSupported('zh-TR')).toBe(true);
    expect(isHyMt3LanguageSupported('fil')).toBe(true);
    expect(isHyMt3LanguageSupported('xx-unknown')).toBe(false);

    expect(getHyMt3LanguagePairs()).toHaveLength(102 * 101);
  });

  test('official Chinese vs English prompts follow minority/dialect rule', () => {
    for (const code of ['zh-Hans', 'zh-Hant', 'yue', 'bo', 'ug', 'mn', 'kk']) {
      expect(shouldUseChinesePrompt('en', code)).toBe(true);
      expect(shouldUseChinesePrompt(code, 'fr')).toBe(true);
    }
    expect(shouldUseChinesePrompt('en', 'ja')).toBe(false);
    expect(shouldUseChinesePrompt('fr', 'de')).toBe(false);

    const zhPrompt = buildHyMt3PromptParts('en', 'zh-Hans');
    expect(zhPrompt.instruction).toBe('将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\n');

    const enPrompt = buildHyMt3PromptParts('fr', 'de');
    expect(enPrompt.instruction).toBe(
      'Translate the following text into German. Note that you should only output the translated result without any additional explanation:\n\n'
    );
  });

  test('buildTargetShortlist includes script, base ASCII/control, sourceIds and falls back to null >60%', () => {
    const vocab = buildMiniBpeVocab();
    const tokens = [...vocab.tokens];
    const tokenTypes = [...vocab.tokenTypes];
    for (let i = 0; i < 300; i++) {
      tokens.push(bytesToGpt2String(new TextEncoder().encode(`слово${i}`)));
      tokenTypes.push(1);
    }
    for (let i = 0; i < 100; i++) {
      tokens.push(bytesToGpt2String(new TextEncoder().encode(`كلمة${i}`)));
      tokenTypes.push(1);
    }

    const tok = new HyMt3Tokenizer({
      version: 1,
      preTokenizer: 'hunyuan-dense',
      tokens,
      tokenTypes,
      merges: vocab.merges,
      bosTokenId: vocab.bosId,
      eosTokenId: vocab.eosId,
      stopTokenIds: [vocab.eosId],
      arch: 'hunyuan-dense',
    });

    const cyrlTokenId = tokens.indexOf(bytesToGpt2String(new TextEncoder().encode('слово0')));
    const frShortlist = tok.buildShortlist('fr', [cyrlTokenId]);
    expect(frShortlist).not.toBeNull();
    expect(Array.from(frShortlist!)).toContain(vocab.eosId);
    expect(Array.from(frShortlist!)).toContain(cyrlTokenId);

    const ruShortlist = tok.buildShortlist('ru');
    expect(ruShortlist).toBeNull();
    expect(tok.buildShortlist('xx')).toBeNull();
  });
});

describe('Hy-MT3 BPE tokenizer & 3 chat templates', () => {
  test('BPE roundtrips ASCII, CJK, special tokens, and encodePlain ignores specials', () => {
    const vocab = buildMiniBpeVocab();
    const tok = new HyMt3Tokenizer({
      version: 1,
      preTokenizer: 'hunyuan-dense',
      tokens: vocab.tokens,
      tokenTypes: vocab.tokenTypes,
      merges: vocab.merges,
      bosTokenId: vocab.bosId,
      eosTokenId: vocab.eosId,
      stopTokenIds: [vocab.eosId],
      arch: 'hunyuan-dense',
    });

    for (const sample of ['Hello world', 'Hello world! 123', '你好', 'Hello 你好 world']) {
      const ids = tok.encodePlain(sample);
      expect(tok.decode(ids)).toBe(sample);
    }

    const specialText = '<｜hy_User｜>Hello';
    const withSpecial = tok.encode(specialText, { parseSpecial: true });
    expect(withSpecial[0]).toBe(vocab.userId);
    const plain = tok.encodePlain(specialText);
    expect(plain[0]).not.toBe(vocab.userId);
    expect(tok.decode(plain)).toBe(specialText);
  });

  test('supports all 3 chat templates (1.8B, 7B, 30B-A3B) split right before sourceText', () => {
    const vocab = buildMiniBpeVocab();

    const tok18 = new HyMt3Tokenizer({
      version: 1,
      preTokenizer: 'hunyuan-dense',
      tokens: vocab.tokens,
      tokenTypes: vocab.tokenTypes,
      merges: vocab.merges,
      bosTokenId: vocab.bosId,
      eosTokenId: vocab.eosId,
      stopTokenIds: [vocab.eosId],
      arch: 'hunyuan-dense',
    });
    const p18 = tok18.encodeTranslationPrompt('en', 'fr', 'Hello world');
    expect(p18.templateKind).toBe('1.8b');
    expect(tok18.decode(p18.prefixIds, { skipSpecialTokens: false })).toStartWith(
      '<｜hy_begin▁of▁sentence｜><｜hy_User｜>Translate the following text into French.'
    );
    expect(tok18.decode(p18.suffixIds, { skipSpecialTokens: false })).toBe('Hello world<｜hy_Assistant｜>');

    const tok7 = new HyMt3Tokenizer({
      version: 1,
      preTokenizer: 'hunyuan-dense',
      tokens: vocab.tokens,
      tokenTypes: vocab.tokenTypes,
      merges: vocab.merges,
      bosTokenId: vocab.bosId,
      eosTokenId: vocab.eosId,
      stopTokenIds: [vocab.eosId],
      chatTemplate: "<|startoftext|>{{ messages[0]['content'] }}<|extra_0|>",
      arch: 'hunyuan-dense',
    });
    const p7 = tok7.encodeTranslationPrompt('en', 'zh-Hans', 'Hello');
    expect(p7.templateKind).toBe('7b');
    expect(tok7.decode(p7.prefixIds, { skipSpecialTokens: false })).toStartWith('<|startoftext|>将以下文本翻译为中文');
    expect(tok7.decode(p7.suffixIds, { skipSpecialTokens: false })).toBe('Hello<|extra_0|>');

    const tok30 = new HyMt3Tokenizer({
      version: 1,
      preTokenizer: 'hunyuan',
      tokens: vocab.tokens,
      tokenTypes: vocab.tokenTypes,
      merges: vocab.merges,
      bosTokenId: vocab.bosId,
      eosTokenId: vocab.eosId,
      stopTokenIds: [vocab.eosId],
      chatTemplate: "{%- set reasoning_effort = 'no_think' %}<｜reasoning_mode｜>",
      arch: 'hunyuan-moe',
    });
    const p30 = tok30.encodeTranslationPrompt('en', 'fr', 'Hello');
    expect(p30.templateKind).toBe('30b-a3b');
    expect(tok30.decode(p30.prefixIds, { skipSpecialTokens: false })).toStartWith(
      '<｜hy_begin▁of▁sentence｜><｜reasoning_mode｜>reasoning_effort:no_think<｜hy_User｜>Translate'
    );
    expect(tok30.decode(p30.suffixIds, { skipSpecialTokens: false })).toBe('Hello<｜hy_Assistant｜><think></think>');
  });
});

describe('Hy-MT3 Phase 2 offline export, pre-exported package manager & dual CPU/GPU ONNX parity', () => {
  test('resolves package variants and rejects raw .gguf files at runtime', async () => {
    expect(resolveHyMt3Variant('1.8b')).toMatchObject({
      variant: '1.8b',
      packageDirName: 'hy-mt3-1.8b',
    });
    expect(resolveHyMt3Variant('7b').packageDirName).toBe('hy-mt3-7b');
    expect(resolveHyMt3Variant('30b').packageDirName).toBe('hy-mt3-30b-a3b');
    expect(resolveHyMt3Variant('30b-a3b').packageDirName).toBe('hy-mt3-30b-a3b');

    expect(() => resolveHyMt3Variant('/some/dir/model.gguf')).toThrow(/offline/i);
    await expect(
      prepareHyMt3Model({ spec: '/some/dir/model.gguf', modelDir: TEST_TMP_ROOT, offline: true })
    ).rejects.toThrow(/offline/i);
  });

  test('exports dual model.onnx + model.gpu.onnx + manifest.json, verifies parity & HTTP hosted download', async () => {
    await fs.mkdir(TEST_TMP_ROOT, { recursive: true });
    const ggufPath = path.join(TEST_TMP_ROOT, 'mini-hy-mt3.gguf');
    const exportedDir = path.join(TEST_TMP_ROOT, 'exported-pkg');
    const hostedModelDir = path.join(TEST_TMP_ROOT, 'hosted-models');

    const vocab = buildMiniBpeVocab();
    const V = vocab.tokens.length;
    const H = 256;
    const qHeads = 2;
    const kvHeads = 2;
    const headDim = 128;
    const inter = 256;
    const L = 2;

    const kvs: SyntheticKv[] = [
      { key: 'general.architecture', type: GgufValueType.STRING, value: 'hunyuan-dense' },
      { key: 'general.name', type: GgufValueType.STRING, value: 'mini-hy-mt3' },
      { key: 'hunyuan-dense.embedding_length', type: GgufValueType.UINT32, value: H },
      { key: 'hunyuan-dense.block_count', type: GgufValueType.UINT32, value: L },
      { key: 'hunyuan-dense.attention.head_count', type: GgufValueType.UINT32, value: qHeads },
      { key: 'hunyuan-dense.attention.head_count_kv', type: GgufValueType.UINT32, value: kvHeads },
      { key: 'hunyuan-dense.attention.key_length', type: GgufValueType.UINT32, value: headDim },
      { key: 'hunyuan-dense.feed_forward_length', type: GgufValueType.UINT32, value: inter },
      { key: 'hunyuan-dense.attention.layer_norm_rms_epsilon', type: GgufValueType.FLOAT32, value: 1e-5 },
      { key: 'hunyuan-dense.rope.freq_base', type: GgufValueType.FLOAT32, value: 10000.0 },
      { key: 'hunyuan-dense.rope.scaling.type', type: GgufValueType.STRING, value: 'dynamic' },
      { key: 'hunyuan-dense.rope.scaling.alpha', type: GgufValueType.FLOAT32, value: 1000.0 },
      { key: 'tokenizer.ggml.model', type: GgufValueType.STRING, value: 'gpt2' },
      { key: 'tokenizer.ggml.pre', type: GgufValueType.STRING, value: 'hunyuan-dense' },
      { key: 'tokenizer.ggml.tokens', type: GgufValueType.ARRAY, value: { elemType: GgufValueType.STRING, items: vocab.tokens } },
      { key: 'tokenizer.ggml.token_type', type: GgufValueType.ARRAY, value: { elemType: GgufValueType.INT32, items: vocab.tokenTypes } },
      { key: 'tokenizer.ggml.merges', type: GgufValueType.ARRAY, value: { elemType: GgufValueType.STRING, items: vocab.merges } },
      { key: 'tokenizer.ggml.bos_token_id', type: GgufValueType.UINT32, value: vocab.bosId },
      { key: 'tokenizer.ggml.eos_token_id', type: GgufValueType.UINT32, value: vocab.eosId },
    ];

    const tensors: SyntheticTensor[] = [
      {
        name: 'token_embd.weight',
        dims: [H, V],
        type: GgmlType.Q8_0,
        data: makeMatrixRows(V, H, encodeQ8_0Row, (r, c) => (r === vocab.eosId && c === 0 ? 5.0 : ((r + c) % 7) * 0.01)),
      },
      {
        name: 'output_norm.weight',
        dims: [H],
        type: GgmlType.F32,
        data: makeMatrixRows(1, H, encodeF32Row, (_r, c) => (c === 0 ? 1.0 : 0.1)),
      },
    ];

    for (let l = 0; l < L; l++) {
      tensors.push(
        {
          name: `blk.${l}.attn_norm.weight`,
          dims: [H],
          type: GgmlType.F32,
          data: makeMatrixRows(1, H, encodeF32Row, () => 1.0),
        },
        {
          name: `blk.${l}.attn_q.weight`,
          dims: [H, H],
          type: l === 0 ? GgmlType.Q4_K : GgmlType.Q8_0,
          data: makeMatrixRows(H, H, l === 0 ? encodeQ4_KRow : encodeQ8_0Row, (r, c) => (r === c ? 0.2 : 0.01)),
        },
        {
          name: `blk.${l}.attn_k.weight`,
          dims: [H, H],
          type: GgmlType.Q4_K,
          data: makeMatrixRows(H, H, encodeQ4_KRow, (r, c) => (r === c ? 0.2 : 0.01)),
        },
        {
          name: `blk.${l}.attn_v.weight`,
          dims: [H, H],
          type: GgmlType.F16,
          data: makeMatrixRows(H, H, encodeF16Row, (r, c) => (r === c ? 0.2 : 0.0)),
        },
        {
          name: `blk.${l}.attn_q_norm.weight`,
          dims: [headDim],
          type: GgmlType.F32,
          data: makeMatrixRows(1, headDim, encodeF32Row, () => 1.0),
        },
        {
          name: `blk.${l}.attn_k_norm.weight`,
          dims: [headDim],
          type: GgmlType.F32,
          data: makeMatrixRows(1, headDim, encodeF32Row, () => 1.0),
        },
        {
          name: `blk.${l}.attn_output.weight`,
          dims: [H, H],
          type: GgmlType.Q8_0,
          data: makeMatrixRows(H, H, encodeQ8_0Row, (r, c) => (r === 0 && c === 0 ? 0.5 : 0.0)),
        },
        {
          name: `blk.${l}.ffn_norm.weight`,
          dims: [H],
          type: GgmlType.F32,
          data: makeMatrixRows(1, H, encodeF32Row, () => 1.0),
        },
        {
          name: `blk.${l}.ffn_gate.weight`,
          dims: [H, inter],
          type: GgmlType.Q4_K,
          data: makeMatrixRows(inter, H, encodeQ4_KRow, (r, c) => (r === c ? 0.1 : 0.0)),
        },
        {
          name: `blk.${l}.ffn_up.weight`,
          dims: [H, inter],
          type: GgmlType.F16,
          data: makeMatrixRows(inter, H, encodeF16Row, (r, c) => (r === c ? 0.1 : 0.0)),
        },
        {
          name: `blk.${l}.ffn_down.weight`,
          dims: [inter, H],
          type: GgmlType.Q8_0,
          data: makeMatrixRows(H, inter, encodeQ8_0Row, (r, c) => (r === 0 && c === 0 ? 0.2 : 0.0)),
        }
      );
    }

    await fs.writeFile(ggufPath, buildSyntheticGgufBuffer(kvs, tensors));

    // 1. Run offline exporter
    const manifest = await exportHyMt3Model({
      input: ggufPath,
      variant: '1.8b',
      outputDir: exportedDir,
    });
    expect(manifest.schema).toBe(1);
    expect(manifest.customOps).toBe(true);
    expect(manifest.hasGpuOnnx).toBe(true);
    expect(manifest.config.ropeTheta).toBeCloseTo(11158839.925, 1);
    expect(manifest.files.map(f => f.name).sort()).toEqual([
      'model.gpu.onnx',
      'model.onnx',
      'model.onnx.data',
      'tokenizer.json',
    ]);

    // Verify canonical tensor names and 64B alignment + tied emb/lm_head sharing
    for (const key of [
      'emb_q4',
      'emb_scales',
      'cos_cache',
      'sin_cache',
      'final_ln',
      'lm_head_q4',
      'lm_head_scales',
      'l0_ln1',
      'l0_ln2',
      'l0_qn',
      'l0_kn',
      'l0_qkv_q4',
      'l0_qkv_scales',
      'l0_o_q4',
      'l0_o_scales',
      'l0_gu_q4',
      'l0_gu_scales',
      'l0_d_q4',
      'l0_d_scales',
      'l1_ln1',
      'l1_qkv_q4',
    ]) {
      const entry = manifest.tensors[key];
      expect(entry).toBeDefined();
      expect(entry.offset % 64).toBe(0);
    }
    expect(manifest.tensors.emb_q4.offset).toBe(manifest.tensors.lm_head_q4.offset);
    expect(manifest.tensors.emb_scales.offset).toBe(manifest.tensors.lm_head_scales.offset);

    // Verify model.onnx uses com.mtran and model.gpu.onnx uses pure ORT + com.microsoft without shortlist_ids/penalized_ids
    const cpuProto = ModelProto.decode(await fs.readFile(path.join(exportedDir, 'model.onnx'))) as any;
    const gpuProto = ModelProto.decode(await fs.readFile(path.join(exportedDir, 'model.gpu.onnx'))) as any;
    expect(cpuProto.graph.node.some((n: any) => n.domain === 'com.mtran' && n.opType === 'HunyuanRoPEQKNorm')).toBe(true);
    expect(gpuProto.graph.node.some((n: any) => n.domain === 'com.mtran')).toBe(false);
    expect(gpuProto.graph.node.some((n: any) => n.opType === 'RotaryEmbedding' && n.domain === 'com.microsoft')).toBe(true);
    expect(gpuProto.graph.input.map((i: any) => i.name)).not.toContain('shortlist_ids');
    expect(gpuProto.graph.input.map((i: any) => i.name)).not.toContain('penalized_ids');

    // 2. Test mock HTTP server download of pre-exported package via prepareHyMt3Model
    const server = Bun.serve({
      port: 0,
      async fetch(req) {
        const reqPath = new URL(req.url).pathname;
        const prefix = '/hy-mt3-1.8b/';
        if (!reqPath.startsWith(prefix)) return new Response('Not Found', { status: 404 });
        const rel = reqPath.slice(prefix.length);
        const full = path.join(exportedDir, rel);
        try {
          const data = await fs.readFile(full);
          return new Response(data);
        } catch {
          return new Response('Not Found', { status: 404 });
        }
      },
    });
    try {
      const downloaded = await prepareHyMt3Model({
        spec: '1.8b',
        modelDir: hostedModelDir,
        url: `http://127.0.0.1:${server.port}`,
      });
      expect(downloaded.identity).toBe(manifest.identity);
      expect(downloaded.gpuOnnxPath).toBe(path.join(hostedModelDir, 'hy-mt3-1.8b', 'model.gpu.onnx'));
    } finally {
      server.stop(true);
    }

    // 3. Test ORT execution of model.gpu.onnx (via customOps=false -> ort-cpu) and parity with native-llm if available
    const ortEngine = await createHyMt3Engine({
      spec: exportedDir,
      modelDir: hostedModelDir,
      offline: true,
      device: 'cpu',
      customOps: false,
      intraOpThreads: 1,
    });
    expect(ortEngine.backend.runtime).toBe('ort-cpu');
    const ortOut = await ortEngine.translateAsync('en', 'zh-Hans', 'Hello world');
    expect(typeof ortOut).toBe('string');

    const batchOut = await ortEngine.translateBatchAsync('en', 'fr', ['Hello', 'world']);
    expect(batchOut).toHaveLength(2);

    const htmlOut = await ortEngine.translateAsync('en', 'zh-Hans', '<p title="Hi">Hello<script>keep()</script></p>', {
      html: true,
    });
    expect(htmlOut).toContain('<p title="Hi">');
    expect(htmlOut).toContain('<script>keep()</script>');
    await ortEngine.destroy();

    if (hasNativeLlmAddon()) {
      const nativeEngine = await createHyMt3Engine({
        spec: exportedDir,
        modelDir: hostedModelDir,
        offline: true,
        device: 'cpu',
        customOps: true,
        intraOpThreads: 1,
      });
      expect(nativeEngine.backend.runtime).toBe('native-llm');
      const nativeOut = await nativeEngine.translateAsync('en', 'zh-Hans', 'Hello world');
      expect(nativeOut).toBe(ortOut);
      await nativeEngine.destroy();
    }

    // 4. Shared engine singleton + draftProvider + runtimeInfo + cleanup
    let draftCalled = false;
    const shared = await getSharedHyMt3Engine({
      spec: exportedDir,
      modelDir: hostedModelDir,
      offline: true,
      device: 'cpu',
      customOps: false,
      intraOpThreads: 1,
      draftProvider: async () => {
        draftCalled = true;
        return '你好';
      },
    });
    expect(getSharedHyMt3RuntimeInfo()?.runtime).toBe('ort-cpu');
    await shared.translateAsync('en', 'zh-Hans', 'Hello');
    expect(draftCalled).toBe(true);
    await cleanupSharedHyMt3Engine();
    expect(getSharedHyMt3RuntimeInfo()).toBeNull();

    // 5. GpuWorkerClient binary framing protocol test via executable mock script
    const mockWorkerPath = path.join(TEST_TMP_ROOT, 'mock-gpu-worker.mjs');
    await fs.writeFile(
      mockWorkerPath,
      `#!/usr/bin/env node
      const u32 = v => { const b = Buffer.alloc(4); b.writeUInt32LE(v >>> 0, 0); return b; };
      const dev = Buffer.from('Mock CUDA GPU', 'utf8');
      process.stdout.write(Buffer.concat([u32(0), u32(dev.length), dev]));
      let acc = Buffer.alloc(0);
      process.stdin.on('data', chunk => {
        acc = Buffer.concat([acc, chunk]);
        while (acc.length >= 4) {
          const cmd = acc.readUInt32LE(0);
          if (cmd === 2) { process.exit(0); }
          if (cmd !== 1) process.exit(2);
          let off = 4;
          const need = n => acc.length >= off + n;
          if (!need(4)) return;
          const pLen = acc.readUInt32LE(off); off += 4;
          if (!need(pLen * 4 + 4)) return;
          off += pLen * 4;
          const sLen = acc.readUInt32LE(off); off += 4;
          if (!need(sLen * 4 + 4)) return;
          off += sLen * 4;
          const shLen = acc.readUInt32LE(off); off += 4;
          if (!need(shLen * 4 + 4)) return;
          off += shLen * 4;
          const dLen = acc.readUInt32LE(off); off += 4;
          if (!need(dLen * 4 + 4)) return;
          off += dLen * 4;
          const stLen = acc.readUInt32LE(off); off += 4;
          if (!need(stLen * 4 + 16)) return;
          off += stLen * 4 + 16;
          acc = acc.subarray(off);
          const out = Buffer.alloc(8);
          out.writeInt32LE(72, 0);
          out.writeInt32LE(101, 4);
          const stats = Buffer.alloc(20);
          stats.writeUInt32LE(1, 0);
          stats.writeUInt32LE(2, 4);
          stats.writeUInt32LE(1, 8);
          stats.writeFloatLE(1.5, 12);
          stats.writeFloatLE(2.5, 16);
          process.stdout.write(Buffer.concat([u32(0), u32(2), out, stats]));
        }
      });
      `,
      { mode: 0o755 }
    );
    const gpuClient = await GpuWorkerClient.spawn(mockWorkerPath, 'cuda', exportedDir, 0);
    expect(gpuClient.deviceName).toBe('Mock CUDA GPU');
    expect(gpuClient.runtime).toBe('native-cuda');
    const gpuTokens = await gpuClient.translate({
      prefixIds: Int32Array.of(1, 2),
      suffixIds: Int32Array.of(3, 4),
      shortlistIds: Int32Array.of(72, 101),
      eosTokenId: 2,
      stopTokenIds: [2],
      maxNewTokens: 16,
      repetitionPenalty: 1.05,
      draftIds: null,
      ngramSpeculative: true,
      specDraftLen: 4,
    });
    expect(Array.from(gpuTokens)).toEqual([72, 101]);
    await gpuClient.close();
  });

  test('converts synthetic MoE GGUF into MTMOE001 experts.mtran.bin and MmapMoE graph', async () => {
    await fs.mkdir(TEST_TMP_ROOT, { recursive: true });
    const ggufPath = path.join(TEST_TMP_ROOT, 'mini-moe.gguf');
    const vocab = buildMiniBpeVocab();
    const V = vocab.tokens.length;
    const H = 64;
    const inter = 64;
    const moeInter = 64;
    const E = 4;

    const kvs: SyntheticKv[] = [
      { key: 'general.architecture', type: GgufValueType.STRING, value: 'hunyuan-moe' },
      { key: 'hunyuan-moe.embedding_length', type: GgufValueType.UINT32, value: H },
      { key: 'hunyuan-moe.block_count', type: GgufValueType.UINT32, value: 2 },
      { key: 'hunyuan-moe.attention.head_count', type: GgufValueType.UINT32, value: 1 },
      { key: 'hunyuan-moe.attention.head_count_kv', type: GgufValueType.UINT32, value: 1 },
      { key: 'hunyuan-moe.attention.key_length', type: GgufValueType.UINT32, value: 64 },
      { key: 'hunyuan-moe.feed_forward_length', type: GgufValueType.UINT32, value: inter },
      { key: 'hunyuan-moe.expert_count', type: GgufValueType.UINT32, value: E },
      { key: 'hunyuan-moe.expert_used_count', type: GgufValueType.UINT32, value: 2 },
      { key: 'hunyuan-moe.expert_feed_forward_length', type: GgufValueType.UINT32, value: moeInter },
      { key: 'hunyuan-moe.expert_shared_feed_forward_length', type: GgufValueType.UINT32, value: inter },
      { key: 'hunyuan-moe.first_k_dense_replace', type: GgufValueType.UINT32, value: 1 },
      { key: 'hunyuan-moe.router_scaling_factor', type: GgufValueType.FLOAT32, value: 2.826 },
      { key: 'tokenizer.ggml.tokens', type: GgufValueType.ARRAY, value: { elemType: GgufValueType.STRING, items: vocab.tokens } },
      { key: 'tokenizer.ggml.token_type', type: GgufValueType.ARRAY, value: { elemType: GgufValueType.INT32, items: vocab.tokenTypes } },
      { key: 'tokenizer.ggml.merges', type: GgufValueType.ARRAY, value: { elemType: GgufValueType.STRING, items: vocab.merges } },
    ];

    const tensors: SyntheticTensor[] = [
      { name: 'token_embd.weight', dims: [H, V], type: GgmlType.F16, data: makeMatrixRows(V, H, encodeF16Row, () => 0.01) },
      { name: 'output.weight', dims: [H, V], type: GgmlType.F16, data: makeMatrixRows(V, H, encodeF16Row, () => 0.02) },
      { name: 'output_norm.weight', dims: [H], type: GgmlType.F32, data: makeMatrixRows(1, H, encodeF32Row, () => 1) },
    ];
    for (let l = 0; l < 2; l++) {
      tensors.push(
        { name: `blk.${l}.attn_norm.weight`, dims: [H], type: GgmlType.F32, data: makeMatrixRows(1, H, encodeF32Row, () => 1) },
        { name: `blk.${l}.attn_q.weight`, dims: [H, 64], type: GgmlType.F16, data: makeMatrixRows(64, H, encodeF16Row, () => 0.01) },
        { name: `blk.${l}.attn_k.weight`, dims: [H, 64], type: GgmlType.F16, data: makeMatrixRows(64, H, encodeF16Row, () => 0.01) },
        { name: `blk.${l}.attn_v.weight`, dims: [H, 64], type: GgmlType.F16, data: makeMatrixRows(64, H, encodeF16Row, () => 0.01) },
        { name: `blk.${l}.attn_output.weight`, dims: [64, H], type: GgmlType.F16, data: makeMatrixRows(H, 64, encodeF16Row, () => 0.01) },
        { name: `blk.${l}.ffn_norm.weight`, dims: [H], type: GgmlType.F32, data: makeMatrixRows(1, H, encodeF32Row, () => 1) },
        { name: `blk.${l}.ffn_gate_shexp.weight`, dims: [H, inter], type: GgmlType.F16, data: makeMatrixRows(inter, H, encodeF16Row, () => 0.01) },
        { name: `blk.${l}.ffn_up_shexp.weight`, dims: [H, inter], type: GgmlType.F16, data: makeMatrixRows(inter, H, encodeF16Row, () => 0.01) },
        { name: `blk.${l}.ffn_down_shexp.weight`, dims: [inter, H], type: GgmlType.F16, data: makeMatrixRows(H, inter, encodeF16Row, () => 0.01) }
      );
      if (l === 1) {
        tensors.push(
          { name: `blk.${l}.ffn_gate_inp.weight`, dims: [H, E], type: GgmlType.F32, data: makeMatrixRows(E, H, encodeF32Row, () => 0.05) },
          { name: `blk.${l}.ffn_gate_inp.bias`, dims: [E], type: GgmlType.F32, data: makeMatrixRows(1, E, encodeF32Row, () => 0.0) },
          { name: `blk.${l}.ffn_gate_exps.weight`, dims: [H, moeInter, E], type: GgmlType.Q8_0, data: makeMatrixRows(E * moeInter, H, encodeQ8_0Row, () => 0.1) },
          { name: `blk.${l}.ffn_up_exps.weight`, dims: [H, moeInter, E], type: GgmlType.Q8_0, data: makeMatrixRows(E * moeInter, H, encodeQ8_0Row, () => 0.1) },
          { name: `blk.${l}.ffn_down_exps.weight`, dims: [moeInter, H, E], type: GgmlType.Q8_0, data: makeMatrixRows(E * H, moeInter, encodeQ8_0Row, () => 0.1) }
        );
      }
    }

    await fs.writeFile(ggufPath, buildSyntheticGgufBuffer(kvs, tensors));
    const reader = await GgufReader.open(ggufPath);
    const moeOnnx = path.join(TEST_TMP_ROOT, 'moe.onnx');
    const moeData = path.join(TEST_TMP_ROOT, 'moe.onnx.data');
    const expertsBin = path.join(TEST_TMP_ROOT, 'experts.mtran.bin');
    const res = await convertGgufToOnnx(reader, {
      onnxPath: moeOnnx,
      externalDataPath: moeData,
      expertsPath: expertsBin,
      customOps: true,
      expertBits: 2,
    });
    await reader.close();

    expect(res.hasExperts).toBe(true);
    const bin = await fs.readFile(expertsBin);
    expect(bin.subarray(0, 8).toString('ascii')).toBe('MTMOE001');
    expect(bin.readUInt32LE(8)).toBe(1);
    expect(bin.readUInt32LE(12)).toBe(2);
    expect(bin.readUInt32LE(16)).toBe(1);
    expect(bin.readUInt32LE(20)).toBe(E);
    expect(bin.readUInt32LE(24)).toBe(2);
    expect(bin.readUInt32LE(36)).toBe(2);
    expect(bin.readUInt32LE(40)).toBe(64);
    expect(bin.readFloatLE(44)).toBeCloseTo(2.826, 3);
    expect(bin.readBigUInt64LE(64)).toBe(0n);
    expect(bin.readBigUInt64LE(72)).toBe(4096n);
  });

  test('Q4, Q2, and dequantizeRow helpers match reference math', () => {
    const row = new Float32Array(64);
    for (let i = 0; i < 64; i++) row[i] = (i - 32) * 0.05;

    const q4 = new Uint8Array(32);
    const s4 = new Float32Array(1);
    quantizeRowBlock64Q4(row, 64, q4, 0, s4, 0);
    for (let i = 0; i < 64; i++) {
      const byte = q4[i >> 1];
      const nib = (i & 1) === 0 ? byte & 0xf : byte >> 4;
      const dq = (nib - 8) * s4[0];
      expect(Math.abs(dq - row[i])).toBeLessThanOrEqual(s4[0] * 0.55);
    }

    const q2 = new Uint8Array(16);
    const s2 = new Float32Array(1);
    quantizeRowBlock64Q2(row, 64, q2, 0, s2, 0);
    for (let i = 0; i < 64; i++) {
      const byte = q2[i >> 2];
      const q = (byte >> (2 * (i & 3))) & 0x3;
      const dq = (q - 2) * s2[0];
      expect(Math.abs(dq - row[i])).toBeLessThanOrEqual(s2[0] * 1.1);
    }

    const q8Row = encodeQ8_0Row(new Float32Array(32).map((_, i) => i * 0.1));
    const dq8 = new Float32Array(32);
    dequantizeRow(GgmlType.Q8_0, q8Row, 0, 32, dq8);
    expect(dq8[10]).toBeCloseTo(1.0, 1);

    const bf16 = Buffer.alloc(4);
    bf16.writeUInt16LE(0x3f80, 0);
    bf16.writeUInt16LE(0xc000, 2);
    const dbf = new Float32Array(2);
    dequantizeRow(GgmlType.BF16, bf16, 0, 2, dbf);
    expect(dbf[0]).toBeCloseTo(1.0, 4);
    expect(dbf[1]).toBeCloseTo(-2.0, 4);

    const q40 = Buffer.alloc(18);
    q40.writeUInt16LE(float32ToFp16Bits(0.5), 0);
    q40[2] = 0x69;
    const dq40 = new Float32Array(32);
    dequantizeRow(GgmlType.Q4_0, q40, 0, 32, dq40);
    expect(dq40[0]).toBeCloseTo(0.5, 3);
    expect(dq40[16]).toBeCloseTo(-1.0, 3);

    const q6k = Buffer.alloc(210);
    q6k.writeUInt16LE(float32ToFp16Bits(1.0), 208);
    q6k.writeInt8(2, 192);
    q6k[0] = 0x01;
    q6k[128] = 0x02 << 0;
    const dq6k = new Float32Array(256);
    dequantizeRow(GgmlType.Q6_K, q6k, 0, 256, dq6k);
    expect(dq6k[0]).toBeCloseTo(2.0, 3);

    const iq2xxs = Buffer.alloc(66);
    iq2xxs.writeUInt16LE(float32ToFp16Bits(0.25), 0);
    const diq2xxs = new Float32Array(256);
    dequantizeRow(GgmlType.IQ2_XXS, iq2xxs, 0, 256, diq2xxs);
    expect(Number.isFinite(diq2xxs[0])).toBe(true);

    const iq2xs = Buffer.alloc(74);
    iq2xs.writeUInt16LE(float32ToFp16Bits(0.25), 0);
    const diq2xs = new Float32Array(256);
    dequantizeRow(GgmlType.IQ2_XS, iq2xs, 0, 256, diq2xs);
    expect(Number.isFinite(diq2xs[0])).toBe(true);
  });
});
