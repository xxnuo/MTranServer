import { afterAll, describe, expect, test } from 'bun:test';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import protobuf from 'protobufjs';
import schema from '../src/converter/schema.json';
import { downloadStreaming, exportHyMt3Model, resolveExportSource } from '../src/hy-mt3/exporter.js';
import {
  GgufReader,
  dequantizeRow,
  fp16ToFloat32,
  quantizeRowBlock64Q2,
  quantizeRowBlock64Q4,
} from '../src/hy-mt3/gguf.js';
import {
  convertGgufToOnnx,
  quantizeRowBlock64Asym,
  quantizeRowBlock64Q2G16,
  quantizeRowBlock64Q3,
} from '../src/hy-mt3/graph-builder.js';
import {
  HY_MT3_LANGUAGES,
  GpuWorkerClient,
  HyMt3EngineImpl,
  HyMt3Tokenizer,
  buildDownloadBaseCandidates,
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
import {
  defaultIntraOpThreads,
  discoverCascadeDraftSpec,
  normalizeBergamotCjkDraft,
  resolveEngineLlmTuning,
  shouldUseBergamotFastPath,
} from '../src/hy-mt3/engine.js';
import { buildTargetShortlist, unionSourceTokensIntoShortlist } from '../src/hy-mt3/languages.js';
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

  test('CJK/ru/ar shortlists exclude multi-char ASCII Latin words and unionSourceTokensIntoShortlist preserves source ASCII', () => {
    const vocab = buildMiniBpeVocab();
    const tokens = [...vocab.tokens];
    const tokenTypes = [...vocab.tokenTypes];
    const enc = new TextEncoder();

    const latinWordIds: number[] = [];
    for (let i = 0; i < 300; i++) {
      latinWordIds.push(tokens.length);
      tokens.push(bytesToGpt2String(enc.encode(`word${i}`)));
      tokenTypes.push(1);
    }
    const hanIds: number[] = [];
    for (let i = 0; i < 400; i++) {
      hanIds.push(tokens.length);
      tokens.push(bytesToGpt2String(enc.encode(`词${i}`)));
      tokenTypes.push(1);
    }
    const kanaIds: number[] = [];
    for (let i = 0; i < 20; i++) {
      kanaIds.push(tokens.length);
      tokens.push(bytesToGpt2String(enc.encode(`あ${i}`)));
      tokenTypes.push(1);
    }
    const hangulIds: number[] = [];
    for (let i = 0; i < 20; i++) {
      hangulIds.push(tokens.length);
      tokens.push(bytesToGpt2String(enc.encode(`한${i}`)));
      tokenTypes.push(1);
    }
    const cyrlIds: number[] = [];
    for (let i = 0; i < 400; i++) {
      cyrlIds.push(tokens.length);
      tokens.push(bytesToGpt2String(enc.encode(`слово${i}`)));
      tokenTypes.push(1);
    }
    const arabIds: number[] = [];
    for (let i = 0; i < 400; i++) {
      arabIds.push(tokens.length);
      tokens.push(bytesToGpt2String(enc.encode(`كلمة${i}`)));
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

    const zhShortlist = tok.buildShortlist('zh-Hans');
    const jaShortlist = tok.buildShortlist('ja');
    const koShortlist = tok.buildShortlist('ko');
    const yueShortlist = tok.buildShortlist('yue');
    const ruShortlist = tok.buildShortlist('ru');
    const arShortlist = tok.buildShortlist('ar');
    const frShortlist = tok.buildShortlist('fr');

    expect(zhShortlist).not.toBeNull();
    expect(jaShortlist).not.toBeNull();
    expect(koShortlist).not.toBeNull();
    expect(yueShortlist).not.toBeNull();
    expect(ruShortlist).not.toBeNull();
    expect(arShortlist).not.toBeNull();
    expect(frShortlist).not.toBeNull();

    expect(zhShortlist!.length).toBeLessThan(tokens.length * 0.4);
    expect(ruShortlist!.length).toBeLessThan(tokens.length * 0.4);
    expect(arShortlist!.length).toBeLessThan(tokens.length * 0.4);
    expect(frShortlist!.length).toBeLessThan(tokens.length * 0.4);
    expect(frShortlist!.length).toBeGreaterThan(latinWordIds.length);

    expect(Array.from(zhShortlist!)).toContain(hanIds[0]);
    expect(Array.from(zhShortlist!)).not.toContain(latinWordIds[0]);
    expect(Array.from(jaShortlist!)).toContain(kanaIds[0]);
    expect(Array.from(jaShortlist!)).not.toContain(latinWordIds[0]);
    expect(Array.from(koShortlist!)).toContain(hangulIds[0]);
    expect(Array.from(koShortlist!)).not.toContain(latinWordIds[0]);
    expect(Array.from(ruShortlist!)).toContain(cyrlIds[0]);
    expect(Array.from(ruShortlist!)).not.toContain(latinWordIds[0]);
    expect(Array.from(arShortlist!)).toContain(arabIds[0]);
    expect(Array.from(arShortlist!)).not.toContain(latinWordIds[0]);

    // Source token + space/case variant preservation via unionSourceTokensIntoShortlist
    const srcWord0 = latinWordIds[0];
    const srcSpaceWord0 = tokens.length;
    tokens.push(bytesToGpt2String(enc.encode(' word0')));
    tokenTypes.push(1);
    const srcUpperWord0 = tokens.length;
    tokens.push(bytesToGpt2String(enc.encode('WORD0')));
    tokenTypes.push(1);

    const tok2 = new HyMt3Tokenizer({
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
    const baseZh = tok2.buildShortlist('zh-Hans')!;
    // When all source tokens are already inside the base shortlist, exact base Int32Array reference is reused
    const reusedFromBuild = tok2.buildShortlist('zh-Hans', [hanIds[0]]);
    expect(reusedFromBuild).toBe(baseZh);
    const reusedFromUnion = unionSourceTokensIntoShortlist(tok2.shortlistIndex!, baseZh, [hanIds[0]]);
    expect(reusedFromUnion).toBe(baseZh);

    const mergedZh = unionSourceTokensIntoShortlist(tok2.shortlistIndex!, baseZh, [srcWord0]);
    expect(mergedZh).not.toBeNull();
    expect(Array.from(mergedZh!)).toContain(srcWord0);
    expect(Array.from(mergedZh!)).toContain(srcSpaceWord0);
    expect(Array.from(mergedZh!)).toContain(srcUpperWord0);
    // Base shortlist stays unpolluted
    expect(Array.from(tok2.buildShortlist('zh-Hans')!)).not.toContain(srcWord0);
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

  test('supports both chat templates (1.8B, 30B-A3B) split right before sourceText', () => {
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
  test('resolves package variants and rejects 7B or raw .gguf files at runtime', async () => {
    expect(resolveHyMt3Variant('1.8b')).toMatchObject({
      variant: '1.8b',
      packageDirName: 'hy-mt3-1.8b',
    });
    expect(resolveHyMt3Variant('hy-mt-1.8b').packageDirName).toBe('hy-mt3-1.8b');
    expect(() => resolveHyMt3Variant('7b')).toThrow(/Unsupported Hy-MT3 variant/i);
    expect(resolveHyMt3Variant('30b').packageDirName).toBe('hy-mt3-30b-a3b');
    expect(resolveHyMt3Variant('30b-a3b').packageDirName).toBe('hy-mt3-30b-a3b');
    expect(resolveHyMt3Variant('hy-mt-30b-a3b').packageDirName).toBe('hy-mt3-30b-a3b');
    expect(resolveHyMt3Variant('30b').defaultExpertBits).toBe(4);
    expect(resolveHyMt3Variant('30b-a3b').defaultExpertBits).toBe(4);
    expect(resolveExportSource(undefined, '30b').defaultExpertBits).toBe(4);
    expect(resolveExportSource(undefined, '30b-a3b').defaultExpertBits).toBe(4);
    expect(resolveExportSource('/some/Hy-MT3-30B-A3B-IQ2.gguf').defaultExpertBits).toBe(4);

    expect(() => resolveHyMt3Variant('/some/dir/model.gguf')).toThrow(/offline/i);
    await expect(
      prepareHyMt3Model({ spec: '/some/dir/model.gguf', modelDir: TEST_TMP_ROOT, offline: true })
    ).rejects.toThrow(/offline/i);
  });

  test('orders mirrors as ModelScope -> hf-mirror -> HuggingFace and fails over on HTTP 503', async () => {
    const prevEnv = {
      HF_ENDPOINT: process.env.HF_ENDPOINT,
      MT_MODELSCOPE_ENDPOINT: process.env.MT_MODELSCOPE_ENDPOINT,
      MT_HY_MT3_URL: process.env.MT_HY_MT3_URL,
    };
    delete process.env.HF_ENDPOINT;
    delete process.env.MT_MODELSCOPE_ENDPOINT;
    delete process.env.MT_HY_MT3_URL;

    const origFetch = globalThis.fetch;
    try {
      expect(buildDownloadBaseCandidates()).toEqual([
        'https://modelscope.cn/models/Area4343/mtran-hy-mt3/resolve/master',
        'https://hf-mirror.com/xxnuo/mtran-hy-mt3/resolve/main',
        'https://huggingface.co/xxnuo/mtran-hy-mt3/resolve/main',
      ]);

      process.env.MT_MODELSCOPE_ENDPOINT = 'https://ms-proxy.example.com/';
      process.env.HF_ENDPOINT = 'https://custom-hf.example.com/';
      expect(buildDownloadBaseCandidates()).toEqual([
        'https://ms-proxy.example.com/models/Area4343/mtran-hy-mt3/resolve/master',
        'https://modelscope.cn/models/Area4343/mtran-hy-mt3/resolve/master',
        'https://custom-hf.example.com/xxnuo/mtran-hy-mt3/resolve/main',
        'https://hf-mirror.com/xxnuo/mtran-hy-mt3/resolve/main',
        'https://huggingface.co/xxnuo/mtran-hy-mt3/resolve/main',
      ]);
      delete process.env.MT_MODELSCOPE_ENDPOINT;
      delete process.env.HF_ENDPOINT;

      expect(buildDownloadBaseCandidates('https://huggingface.co/org/repo/resolve/main/')).toEqual([
        'https://huggingface.co/org/repo/resolve/main',
        'https://hf-mirror.com/org/repo/resolve/main',
      ]);

      // Verify runtime automatic failover: ModelScope (503) -> hf-mirror (503) -> HuggingFace (200)
      const { createHash } = await import('node:crypto');
      const fakeOnnx = Buffer.from('fake-onnx');
      const fakeData = Buffer.from('fake-data');
      const fakeTok = Buffer.from('{"tokens":[]}');
      const sha = (buf: Buffer) => createHash('sha256').update(buf).digest('hex');
      const manifestBody = JSON.stringify({
        schema: 1,
        identity: 'failover-test-id',
        variant: '1.8b',
        arch: 'hunyuan-dense',
        customOps: true,
        config: {
          arch: 'hunyuan-dense',
          modelType: 'hunyuan_v1_dense',
          modelName: 'Hy-MT3 1.8B',
          vocabSize: 1,
          hiddenSize: 64,
          intermediateSize: 128,
          numHiddenLayers: 1,
          numAttentionHeads: 2,
          numKeyValueHeads: 2,
          headDim: 32,
          rmsNormEps: 1e-6,
          ropeTheta: 10000,
          ropeScalingAlpha: 1,
          maxPositionEmbeddings: 256,
          tieWordEmbeddings: true,
          bosTokenId: 0,
          eosTokenId: 0,
          stopTokenIds: [0],
          recommendedRepetitionPenalty: 1.05,
        },
        files: [
          { name: 'model.onnx', size: fakeOnnx.length, sha256: sha(fakeOnnx) },
          { name: 'model.onnx.data', size: fakeData.length, sha256: sha(fakeData) },
          { name: 'tokenizer.json', size: fakeTok.length, sha256: sha(fakeTok) },
        ],
        tensors: [],
      });

      const requestedUrls: string[] = [];
      globalThis.fetch = (async (input: string | URL | Request) => {
        const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
        requestedUrls.push(url);
        if (url.startsWith('https://modelscope.cn/') || url.startsWith('https://hf-mirror.com/')) {
          return new Response('Service Unavailable', { status: 503, statusText: 'Service Unavailable' });
        }
        if (url === 'https://huggingface.co/xxnuo/mtran-hy-mt3/resolve/main/hy-mt3-1.8b/manifest.json') {
          return new Response(manifestBody, { status: 200, headers: { 'content-type': 'application/json' } });
        }
        if (url === 'https://huggingface.co/xxnuo/mtran-hy-mt3/resolve/main/hy-mt3-1.8b/model.onnx') {
          return new Response(fakeOnnx, { status: 200 });
        }
        if (url === 'https://huggingface.co/xxnuo/mtran-hy-mt3/resolve/main/hy-mt3-1.8b/model.onnx.data') {
          return new Response(fakeData, { status: 200 });
        }
        if (url === 'https://huggingface.co/xxnuo/mtran-hy-mt3/resolve/main/hy-mt3-1.8b/tokenizer.json') {
          return new Response(fakeTok, { status: 200 });
        }
        return new Response('Not Found', { status: 404 });
      }) as typeof fetch;

      const failoverDir = path.join(TEST_TMP_ROOT, 'failover-models');
      const res = await prepareHyMt3Model({ spec: '1.8b', modelDir: failoverDir });
      expect(res.identity).toBe('failover-test-id');
      expect(requestedUrls.slice(0, 3)).toEqual([
        'https://modelscope.cn/models/Area4343/mtran-hy-mt3/resolve/master/hy-mt3-1.8b/manifest.json',
        'https://hf-mirror.com/xxnuo/mtran-hy-mt3/resolve/main/hy-mt3-1.8b/manifest.json',
        'https://huggingface.co/xxnuo/mtran-hy-mt3/resolve/main/hy-mt3-1.8b/manifest.json',
      ]);
    } finally {
      globalThis.fetch = origFetch;
      if (prevEnv.HF_ENDPOINT === undefined) delete process.env.HF_ENDPOINT;
      else process.env.HF_ENDPOINT = prevEnv.HF_ENDPOINT;
      if (prevEnv.MT_MODELSCOPE_ENDPOINT === undefined) delete process.env.MT_MODELSCOPE_ENDPOINT;
      else process.env.MT_MODELSCOPE_ENDPOINT = prevEnv.MT_MODELSCOPE_ENDPOINT;
      if (prevEnv.MT_HY_MT3_URL === undefined) delete process.env.MT_HY_MT3_URL;
      else process.env.MT_HY_MT3_URL = prevEnv.MT_HY_MT3_URL;
    }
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
    expect(manifest.config.qkNormBeforeRope).toBe(false);
    const cpuProto = ModelProto.decode(await fs.readFile(path.join(exportedDir, 'model.onnx'))) as any;
    const gpuProto = ModelProto.decode(await fs.readFile(path.join(exportedDir, 'model.gpu.onnx'))) as any;
    const cpuRopeNodes = cpuProto.graph.node.filter((n: any) => n.domain === 'com.mtran' && n.opType === 'HunyuanRoPEQKNorm');
    expect(cpuRopeNodes.length).toBe(L);
    expect(cpuRopeNodes[0].attribute.find((a: any) => a.name === 'qk_norm_before_rope')?.i?.toString()).toBe('0');
    expect(gpuProto.graph.node.some((n: any) => n.domain === 'com.mtran')).toBe(false);
    expect(gpuProto.graph.node.some((n: any) => n.opType === 'RotaryEmbedding' && n.domain === 'com.microsoft')).toBe(true);
    // For hunyuan-dense (qkNormBeforeRope=false), RotaryEmbedding feeds Reshape -> RMSNormalization
    const gpuQRot = gpuProto.graph.node.find((n: any) => n.opType === 'RotaryEmbedding' && n.output[0].includes('l0_q_rot'));
    expect(gpuQRot).toBeDefined();
    expect(gpuQRot.input[0]).toContain('l0_q_raw');
    expect(gpuProto.graph.input.map((i: any) => i.name)).not.toContain('shortlist_ids');
    expect(gpuProto.graph.input.map((i: any) => i.name)).not.toContain('penalized_ids');

    // Verify qkNormBeforeRope=true standard-op ordering emits Reshape -> RMSNormalization -> Reshape -> RotaryEmbedding
    const denseReader = await GgufReader.open(ggufPath);
    const qkFirstRes = await convertGgufToOnnx(denseReader, {
      onnxPath: path.join(TEST_TMP_ROOT, 'qk-first.onnx'),
      externalDataPath: path.join(TEST_TMP_ROOT, 'qk-first.onnx.data'),
      customOps: false,
      emitGpuOnnx: false,
      qkNormBeforeRope: true,
    });
    await denseReader.close();
    expect(qkFirstRes.config.qkNormBeforeRope).toBe(true);
    const qkFirstProto = ModelProto.decode(qkFirstRes.onnxBytes) as any;
    const qkFirstRot = qkFirstProto.graph.node.find((n: any) => n.opType === 'RotaryEmbedding' && n.output[0].includes('l0_q_rot'));
    expect(qkFirstRot).toBeDefined();
    expect(qkFirstRot.input[0]).toContain('l0_q_norm');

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
    expect(bin.readUInt32LE(48)).toBe(3);
  });

  test('dequantizes IQ2_S (22) and IQ3_S (21) matching exact llama.cpp formulas', () => {
    // IQ2_S: block_iq2_s = 82 bytes (2B f16 d + 32B qs + 32B signs + 8B qh + 8B scales)
    const iq2s = Buffer.alloc(82);
    iq2s.writeUInt16LE(float32ToFp16Bits(2.0), 0);
    // ib32=0: scale low nibble = 1 -> db0 = 2.0 * (0.5 + 1) * 0.25 = 0.75; high nibble = 3 -> db1 = 2.0 * 3.5 * 0.25 = 1.75
    iq2s[74] = (3 << 4) | 1;
    // qh[0]: bits 0..1 = 0, bits 2..3 = 1 -> for l=0 gridIdx=1 (0x080808080808082b -> byte0=0x2b=43, others=8),
    // for l=1 gridIdx = (0 | (1 << 6 & 0x300)) = 256 -> iq2s_grid[256] = 0x1919080808080808? Let's verify exact entry:
    iq2s[66] = 0x04; // bits 2..3 = 1 -> l=1 uses grid index 256 + qs[1]
    iq2s[2 + 0] = 1; // l=0: iq2s_grid[1] = 0x080808080808082b -> bytes [43, 8, 8, 8, 8, 8, 8, 8]
    iq2s[2 + 32 + 0] = 0x05; // sign bits 0 and 2 negative
    iq2s[2 + 1] = 0; // l=1: gridIdx = 256 -> iq2s_grid[256] = 0x0808190819080819? Check positive & finite
    iq2s[2 + 2] = 0; // l=2: uses db1=1.75, iq2s_grid[0] = all 8s -> 1.75 * 8 = 14.0
    iq2s[2 + 32 + 2] = 0x01; // bit 0 negative -> -14.0, bit 1..7 positive -> +14.0

    const diq2s = new Float32Array(256);
    dequantizeRow(GgmlType.IQ2_S, iq2s, 0, 256, diq2s);
    expect(diq2s[0]).toBeCloseTo(-0.75 * 43, 3);
    expect(diq2s[1]).toBeCloseTo(0.75 * 8, 3);
    expect(diq2s[2]).toBeCloseTo(-0.75 * 8, 3);
    expect(diq2s[16]).toBeCloseTo(-1.75 * 8, 3);
    expect(diq2s[17]).toBeCloseTo(1.75 * 8, 3);
    expect(Number.isFinite(diq2s[8])).toBe(true);

    // IQ3_S: block_iq3_s = 110 bytes (2B f16 d + 64B qs + 8B qh + 32B signs + 4B scales)
    const iq3s = Buffer.alloc(110);
    iq3s.writeUInt16LE(float32ToFp16Bits(0.5), 0);
    // pair=0: scales[0] = (2 << 4) | 1 -> db1 = 0.5 * (1 + 2*1) = 1.5, db2 = 0.5 * (1 + 2*2) = 2.5
    iq3s[106] = (2 << 4) | 1;
    // qh[0] = 0x02 -> l=0: grid1 = qs[0] | ((0x02 << 8) & 256) = 0; grid2 = qs[1] | ((0x02 << 7) & 256) = 256 | qs[1]
    iq3s[66] = 0x02;
    iq3s[2 + 0] = 1; // iq3s_grid[1] = 0x01010103 -> bytes [3, 1, 1, 1]
    iq3s[2 + 1] = 0; // iq3s_grid[256] = 0x05090507 -> bytes [7, 5, 9, 5] (verified from ggml-common.h)
    iq3s[74 + 0] = 0x12; // bit 1 (elem 1) negative, bit 4 (elem 4) negative
    // second group of 32 (elems 32..63) uses db2 = 2.5, qs[8]=0 (iq3s_grid[0]=0x01010101 -> all 1s)
    iq3s[74 + 4] = 0x01; // elem 32 negative

    const diq3s = new Float32Array(256);
    dequantizeRow(GgmlType.IQ3_S, iq3s, 0, 256, diq3s);
    expect(diq3s[0]).toBeCloseTo(1.5 * 3, 3);
    expect(diq3s[1]).toBeCloseTo(-1.5 * 1, 3);
    expect(diq3s[4]).toBeCloseTo(-1.5 * 7, 3);
    expect(diq3s[5]).toBeCloseTo(1.5 * 5, 3);
    expect(diq3s[32]).toBeCloseTo(-2.5 * 1, 3);
    expect(diq3s[33]).toBeCloseTo(2.5 * 1, 3);
  });

  test('converts hy_v3 30B-A3B GGUF (auto firstMoeLayer, exp_probs_b, IQ2_S/IQ3_S, flags=3 MTMOE001)', async () => {
    await fs.mkdir(TEST_TMP_ROOT, { recursive: true });
    const ggufPath = path.join(TEST_TMP_ROOT, 'mini-hy-v3.gguf');
    const vocab = buildMiniBpeVocab();
    const V = vocab.tokens.length;
    const H = 256;
    const denseInter = 128;
    const shexpInter = 64;
    const moeInter = 256;
    const E = 4;

    const kvs: SyntheticKv[] = [
      { key: 'general.architecture', type: GgufValueType.STRING, value: 'hy_v3' },
      { key: 'hy_v3.embedding_length', type: GgufValueType.UINT32, value: H },
      { key: 'hy_v3.block_count', type: GgufValueType.UINT32, value: 2 },
      { key: 'hy_v3.attention.head_count', type: GgufValueType.UINT32, value: 2 },
      { key: 'hy_v3.attention.head_count_kv', type: GgufValueType.UINT32, value: 1 },
      { key: 'hy_v3.attention.key_length', type: GgufValueType.UINT32, value: 128 },
      { key: 'hy_v3.feed_forward_length', type: GgufValueType.UINT32, value: denseInter },
      { key: 'hy_v3.expert_count', type: GgufValueType.UINT32, value: E },
      { key: 'hy_v3.expert_used_count', type: GgufValueType.UINT32, value: 2 },
      { key: 'hy_v3.expert_feed_forward_length', type: GgufValueType.UINT32, value: moeInter },
      { key: 'hy_v3.expert_shared_feed_forward_length', type: GgufValueType.UINT32, value: shexpInter },
      // Omit hy_v3.first_k_dense_replace to verify auto-detection from blk.0 vs blk.1
      { key: 'hy_v3.expert_weights_scale', type: GgufValueType.FLOAT32, value: 2.826 },
      { key: 'hy_v3.rope.freq_base', type: GgufValueType.FLOAT32, value: 11158840.0 },
      { key: 'tokenizer.ggml.tokens', type: GgufValueType.ARRAY, value: { elemType: GgufValueType.STRING, items: vocab.tokens } },
      { key: 'tokenizer.ggml.token_type', type: GgufValueType.ARRAY, value: { elemType: GgufValueType.INT32, items: vocab.tokenTypes } },
      { key: 'tokenizer.ggml.merges', type: GgufValueType.ARRAY, value: { elemType: GgufValueType.STRING, items: vocab.merges } },
      { key: 'tokenizer.chat_template', type: GgufValueType.STRING, value: "{%- set HYTK = '' %}{%- set reasoning_effort = 'no_think' %}" },
    ];

    const iq2sRow = Buffer.alloc(82);
    iq2sRow.writeUInt16LE(float32ToFp16Bits(0.25), 0);
    const iq3sRow = Buffer.alloc(110);
    iq3sRow.writeUInt16LE(float32ToFp16Bits(0.25), 0);

    const tensors: SyntheticTensor[] = [
      { name: 'token_embd.weight', dims: [H, V], type: GgmlType.F16, data: makeMatrixRows(V, H, encodeF16Row, () => 0.01) },
      { name: 'output.weight', dims: [H, V], type: GgmlType.F16, data: makeMatrixRows(V, H, encodeF16Row, () => 0.02) },
      { name: 'output_norm.weight', dims: [H], type: GgmlType.F32, data: makeMatrixRows(1, H, encodeF32Row, () => 1) },
      // Layer 0: dense (inter = 128)
      { name: 'blk.0.attn_norm.weight', dims: [H], type: GgmlType.F32, data: makeMatrixRows(1, H, encodeF32Row, () => 1) },
      { name: 'blk.0.attn_q.weight', dims: [H, 256], type: GgmlType.F16, data: makeMatrixRows(256, H, encodeF16Row, () => 0.01) },
      { name: 'blk.0.attn_k.weight', dims: [H, 128], type: GgmlType.F16, data: makeMatrixRows(128, H, encodeF16Row, () => 0.01) },
      { name: 'blk.0.attn_v.weight', dims: [H, 128], type: GgmlType.F16, data: makeMatrixRows(128, H, encodeF16Row, () => 0.01) },
      { name: 'blk.0.attn_output.weight', dims: [256, H], type: GgmlType.F16, data: makeMatrixRows(H, 256, encodeF16Row, () => 0.01) },
      { name: 'blk.0.ffn_norm.weight', dims: [H], type: GgmlType.F32, data: makeMatrixRows(1, H, encodeF32Row, () => 1) },
      { name: 'blk.0.ffn_gate.weight', dims: [H, denseInter], type: GgmlType.F16, data: makeMatrixRows(denseInter, H, encodeF16Row, () => 0.01) },
      { name: 'blk.0.ffn_up.weight', dims: [H, denseInter], type: GgmlType.F16, data: makeMatrixRows(denseInter, H, encodeF16Row, () => 0.01) },
      { name: 'blk.0.ffn_down.weight', dims: [denseInter, H], type: GgmlType.F16, data: makeMatrixRows(H, denseInter, encodeF16Row, () => 0.01) },
      // Layer 1: MoE (shexp inter = 64, routed inter = 256, IQ2_S/IQ3_S, exp_probs_b without .bias)
      { name: 'blk.1.attn_norm.weight', dims: [H], type: GgmlType.F32, data: makeMatrixRows(1, H, encodeF32Row, () => 1) },
      { name: 'blk.1.attn_q.weight', dims: [H, 256], type: GgmlType.F16, data: makeMatrixRows(256, H, encodeF16Row, () => 0.01) },
      { name: 'blk.1.attn_k.weight', dims: [H, 128], type: GgmlType.F16, data: makeMatrixRows(128, H, encodeF16Row, () => 0.01) },
      { name: 'blk.1.attn_v.weight', dims: [H, 128], type: GgmlType.F16, data: makeMatrixRows(128, H, encodeF16Row, () => 0.01) },
      { name: 'blk.1.attn_output.weight', dims: [256, H], type: GgmlType.F16, data: makeMatrixRows(H, 256, encodeF16Row, () => 0.01) },
      { name: 'blk.1.ffn_norm.weight', dims: [H], type: GgmlType.F32, data: makeMatrixRows(1, H, encodeF32Row, () => 1) },
      { name: 'blk.1.ffn_gate_shexp.weight', dims: [H, shexpInter], type: GgmlType.F16, data: makeMatrixRows(shexpInter, H, encodeF16Row, () => 0.01) },
      { name: 'blk.1.ffn_up_shexp.weight', dims: [H, shexpInter], type: GgmlType.F16, data: makeMatrixRows(shexpInter, H, encodeF16Row, () => 0.01) },
      { name: 'blk.1.ffn_down_shexp.weight', dims: [shexpInter, H], type: GgmlType.F16, data: makeMatrixRows(H, shexpInter, encodeF16Row, () => 0.01) },
      { name: 'blk.1.ffn_gate_inp.weight', dims: [H, E], type: GgmlType.F32, data: makeMatrixRows(E, H, encodeF32Row, () => 0.05) },
      { name: 'blk.1.exp_probs_b', dims: [E], type: GgmlType.F32, data: makeMatrixRows(1, E, encodeF32Row, (_r, c) => (c + 1) * 0.25) },
      { name: 'blk.1.ffn_gate_exps.weight', dims: [H, moeInter, E], type: GgmlType.IQ2_S, data: Buffer.concat(Array.from({ length: E * moeInter }, () => iq2sRow)) },
      { name: 'blk.1.ffn_up_exps.weight', dims: [H, moeInter, E], type: GgmlType.IQ2_S, data: Buffer.concat(Array.from({ length: E * moeInter }, () => iq2sRow)) },
      { name: 'blk.1.ffn_down_exps.weight', dims: [moeInter, H, E], type: GgmlType.IQ3_S, data: Buffer.concat(Array.from({ length: E * H }, () => iq3sRow)) },
    ];

    await fs.writeFile(ggufPath, buildSyntheticGgufBuffer(kvs, tensors));
    const reader = await GgufReader.open(ggufPath);
    const cfg = reader.getArchitectureConfig();
    expect(cfg.arch).toBe('hunyuan-moe');
    expect(cfg.modelType).toBe('hy_v3');
    expect(cfg.qkNormBeforeRope).toBe(true);
    expect(cfg.firstMoeLayer).toBe(1);
    expect(cfg.routerScalingFactor).toBeCloseTo(2.826, 3);
    expect(cfg.ropeTheta).toBeCloseTo(11158840.0, 0);

    const hyV3Onnx = path.join(TEST_TMP_ROOT, 'hy-v3.onnx');
    const hyV3Data = path.join(TEST_TMP_ROOT, 'hy-v3.onnx.data');
    const hyV3Experts = path.join(TEST_TMP_ROOT, 'hy-v3-experts.mtran.bin');
    const res = await convertGgufToOnnx(reader, {
      onnxPath: hyV3Onnx,
      externalDataPath: hyV3Data,
      expertsPath: `${hyV3Experts}.staging`,
      customOps: true,
      expertBits: 2,
    });
    await reader.close();
    await fs.rename(`${hyV3Experts}.staging`, hyV3Experts);

    const hyV3Proto = ModelProto.decode(res.onnxBytes) as any;
    const ropeNode = hyV3Proto.graph.node.find((n: any) => n.opType === 'HunyuanRoPEQKNorm');
    expect(ropeNode?.attribute?.find((a: any) => a.name === 'qk_norm_before_rope')?.i?.toString()).toBe('1');
    const moeNode = hyV3Proto.graph.node.find((n: any) => n.opType === 'MmapMoE');
    const expPathAttr = moeNode?.attribute?.find((a: any) => a.name === 'experts_path')?.s;
    expect(Buffer.from(expPathAttr).toString('utf8')).toBe('hy-v3-experts.mtran.bin');

    expect(res.hasExperts).toBe(true);
    expect(res.tensors.l0_gu_q4.dims[0]).toBe(2 * denseInter);
    expect(res.tensors.l1_gu_q4.dims[0]).toBe(2 * shexpInter);
    expect(res.tensors.l0_router_w).toBeUndefined();
    expect(res.tensors.l1_router_w.dims).toEqual([E, H]);
    expect(res.tensors.l1_router_bias.dims).toEqual([E]);

    // Verify blk.1.exp_probs_b data was written to l1_router_bias in model.onnx.data
    const dataBuf = await fs.readFile(hyV3Data);
    const rbSlice = dataBuf.subarray(
      res.tensors.l1_router_bias.offset,
      res.tensors.l1_router_bias.offset + res.tensors.l1_router_bias.length
    );
    expect(rbSlice.readFloatLE(0)).toBeCloseTo(0.25, 4);
    expect(rbSlice.readFloatLE(12)).toBeCloseTo(1.0, 4);

    // Verify flags = 3 MTMOE001 layout (uint16 fp16 scales + concatenated gate_up then down)
    const bin = await fs.readFile(hyV3Experts);
    expect(bin.subarray(0, 8).toString('ascii')).toBe('MTMOE001');
    expect(bin.readUInt32LE(48)).toBe(3);
    expect(bin.readBigUInt64LE(64)).toBe(0n);
    expect(bin.readBigUInt64LE(72)).toBe(4096n);

    const nbH = H / 64;
    const nbE = moeInter / 64;
    const guQBytes = 2 * moeInter * nbH * 16;
    const guSBytes = 2 * moeInter * nbH * 2;
    const downQBytes = H * nbE * 16;
    const downSBytes = H * nbE * 2;
    const rawExpert = guQBytes + guSBytes + downQBytes + downSBytes;
    const expertStride = (rawExpert + 63) & ~63;
    expect(bin.length).toBe(4096 + E * expertStride);

    // Check first gate_up scale (uint16 fp16) and quantized value in expert 0
    const s0Bits = bin.readUInt16LE(4096 + guQBytes);
    const s0 = fp16ToFloat32(s0Bits);
    const q0 = bin[4096] & 0x03;
    // iq2sRow all zero payload -> grid[0]=8, db0=0.25*0.5*0.25=0.03125 -> 0.03125 * 8 = 0.25 -> (q0 - 2)*s0 ~= 0.25
    expect((q0 - 2) * s0).toBeCloseTo(0.25, 2);

    // Also verify Q2_G16 MoE export (flags=7, 20 bytes/block: 16B lo2 + 4B int8 sub-scales)
    const g16Onnx = path.join(TEST_TMP_ROOT, 'hy-v3-g16.onnx');
    const g16Data = path.join(TEST_TMP_ROOT, 'hy-v3-g16.onnx.data');
    const g16Experts = path.join(TEST_TMP_ROOT, 'hy-v3-g16-experts.mtran.bin');
    const g16Reader = await GgufReader.open(ggufPath);
    const g16Res = await convertGgufToOnnx(g16Reader, {
      onnxPath: g16Onnx,
      externalDataPath: g16Data,
      expertsPath: `${g16Experts}.staging`,
      customOps: true,
      expertBits: 2,
      q2Group16: true,
    });
    await g16Reader.close();
    await fs.rename(`${g16Experts}.staging`, g16Experts);
    expect(g16Res.hasExperts).toBe(true);

    const g16Bin = await fs.readFile(g16Experts);
    expect(g16Bin.subarray(0, 8).toString('ascii')).toBe('MTMOE001');
    expect(g16Bin.readUInt32LE(48)).toBe(7); // flags: fp16_scales(1) | fused_gu(2) | group16(4)
    const g16GuQBytes = 2 * moeInter * nbH * 20;
    const g16DownQBytes = H * nbE * 20;
    const g16RawExpert = g16GuQBytes + guSBytes + g16DownQBytes + downSBytes;
    const g16Stride = (g16RawExpert + 63) & ~63;
    expect(g16Bin.length).toBe(4096 + E * g16Stride);

    // Check super-scale and int8 sub-scale reconstruct ~0.25 on constant block (superScale already encodes /63)
    const g16Super = fp16ToFloat32(g16Bin.readUInt16LE(4096 + g16GuQBytes));
    const g16Sub0 = g16Bin.readInt8(4096 + 16);
    const g16Q0 = (g16Bin[4096] & 0x03) - 2;
    expect(g16Super * g16Sub0 * g16Q0).toBeCloseTo(0.25, 1);
  });

  test('downloadStreaming uses parallel HTTP Range requests and falls back cleanly without Range', async () => {
    await fs.mkdir(TEST_TMP_ROOT, { recursive: true });
    const payload = Buffer.alloc(1024 * 1024);
    for (let i = 0; i < payload.length; i++) payload[i] = (i * 31) & 0xff;

    let rangeRequests = 0;
    const rangeServer = Bun.serve({
      port: 0,
      fetch(req) {
        const range = req.headers.get('range');
        if (req.method === 'HEAD') {
          return new Response(null, {
            status: 200,
            headers: {
              'Content-Length': String(payload.length),
              'Accept-Ranges': 'bytes',
            },
          });
        }
        if (range) {
          rangeRequests++;
          const m = range.match(/bytes=(\d+)-(\d+)/);
          if (m) {
            const start = Number(m[1]);
            const end = Math.min(payload.length - 1, Number(m[2]));
            return new Response(payload.subarray(start, end + 1), {
              status: 206,
              headers: {
                'Content-Range': `bytes ${start}-${end}/${payload.length}`,
                'Content-Length': String(end - start + 1),
              },
            });
          }
        }
        return new Response(payload, { status: 200 });
      },
    });

    try {
      const rangeDest = path.join(TEST_TMP_ROOT, 'range.bin');
      await downloadStreaming(`http://127.0.0.1:${rangeServer.port}/file.gguf`, rangeDest, {
        concurrency: 4,
        minRangeBytes: 256 * 1024,
      });
      expect(rangeRequests).toBeGreaterThanOrEqual(4);
      const got = await fs.readFile(rangeDest);
      expect(Buffer.compare(got, payload)).toBe(0);
    } finally {
      rangeServer.stop(true);
    }

    // Fallback when server does not advertise Accept-Ranges
    const smallPayload = Buffer.from('single-stream-fallback-payload');
    const plainServer = Bun.serve({
      port: 0,
      fetch(req) {
        if (req.method === 'HEAD') {
          return new Response(null, {
            status: 200,
            headers: { 'Content-Length': String(smallPayload.length) },
          });
        }
        return new Response(smallPayload, { status: 200 });
      },
    });
    try {
      const plainDest = path.join(TEST_TMP_ROOT, 'plain.bin');
      await downloadStreaming(`http://127.0.0.1:${plainServer.port}/small.gguf`, plainDest);
      expect(await fs.readFile(plainDest, 'utf8')).toBe('single-stream-fallback-payload');
    } finally {
      plainServer.stop(true);
    }
  });

  test('GpuWorkerClient cmd=3 translateBatch framing, HyMt3EngineImpl coalescing, draftBatchProvider & no_think decode', async () => {
    await fs.mkdir(TEST_TMP_ROOT, { recursive: true });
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
      chatTemplate: "{%- set HYTK = '' %}{%- set reasoning_effort = 'no_think' %}",
      arch: 'hunyuan-moe',
    });

    // Verify no_think decode strips empty <think>...</think> and <think:...></think:...>
    const thinkTok = new HyMt3Tokenizer({
      version: 1,
      preTokenizer: 'hunyuan-dense',
      tokens: [
        ...vocab.tokens,
        '<think:abcd>',
        '</think:abcd>',
      ],
      tokenTypes: [...vocab.tokenTypes, 1, 1],
      merges: vocab.merges,
      bosTokenId: vocab.bosId,
      eosTokenId: vocab.eosId,
      stopTokenIds: [vocab.eosId],
      arch: 'hunyuan-moe',
    });
    const plainThinkIds = thinkTok.encodePlain('<think:abcd>\n</think:abcd>Hello');
    expect(thinkTok.decode(plainThinkIds, { skipSpecialTokens: true })).toBe('Hello');
    expect(thinkTok.decode(plainThinkIds, { skipSpecialTokens: false })).toBe('<think:abcd>\n</think:abcd>Hello');

    // Mock GPU worker handling both cmd=1 and cmd=3
    const mockBatchLogPath = path.join(TEST_TMP_ROOT, 'mock-batch-frames.jsonl');
    const mockBatchWorkerPath = path.join(TEST_TMP_ROOT, 'mock-batch-worker.mjs');
    const helloTokId = tok.encodePlain('Hello')[0];
    const worldTokId = tok.encodePlain('world')[0];
    await fs.writeFile(
      mockBatchWorkerPath,
      `#!/usr/bin/env node
      import fs from 'node:fs';
      const u32 = v => { const b = Buffer.alloc(4); b.writeUInt32LE(v >>> 0, 0); return b; };
      const dev = Buffer.from('Mock Batch GPU', 'utf8');
      const logPath = ${JSON.stringify(mockBatchLogPath)};
      process.stdout.write(Buffer.concat([u32(0), u32(dev.length), dev]));
      let acc = Buffer.alloc(0);
      process.stdin.on('data', chunk => {
        acc = Buffer.concat([acc, chunk]);
        while (acc.length >= 4) {
          const cmd = acc.readUInt32LE(0);
          if (cmd === 2) { process.exit(0); }
          let off = 4;
          const need = n => acc.length >= off + n;
          if (cmd === 1) {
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
            const flags = acc.readUInt32LE(off - 4);
            if ((flags & 2) !== 0) {
              if (!need(16)) return;
              off += 16;
            }
            if ((flags & 16) !== 0) {
              if (!need(12)) return;
              off += 12;
            }
            acc = acc.subarray(off);
            const out = Buffer.alloc(4);
            out.writeInt32LE(${helloTokId}, 0);
            setTimeout(() => {
              process.stdout.write(Buffer.concat([u32(0), u32(1), out, Buffer.alloc(20)]));
            }, 6);
            continue;
          }
          if (cmd === 3) {
            if (!need(8)) return;
            const batchSize = acc.readUInt32LE(off); off += 4;
            const pLen = acc.readUInt32LE(off); off += 4;
            if (!need(pLen * 4 + 4)) return;
            off += pLen * 4;
            const shLen = acc.readUInt32LE(off); off += 4;
            if (!need(shLen * 4 + 4)) return;
            off += shLen * 4;
            const stLen = acc.readUInt32LE(off); off += 4;
            if (!need(stLen * 4 + 12)) return;
            off += stLen * 4;
            off += 12; // eos + repPenalty + flags
            const flags = acc.readUInt32LE(off - 4);
            const hasTrailer = (flags & 2) !== 0;
            const hasPerItemMeta = (flags & 8) !== 0;
            const hasSpecTrailer = (flags & 16) !== 0;
            const drafts = [];
            const itemPrefixes = [];
            const itemShortlists = [];
            for (let b = 0; b < batchSize; b++) {
              if (!need(4)) return;
              const sLen = acc.readUInt32LE(off); off += 4;
              if (!need(sLen * 4 + 4)) return;
              off += sLen * 4;
              const dLen = acc.readUInt32LE(off); off += 4;
              if (!need(dLen * 4 + 4)) return;
              const dArr = [];
              for (let k = 0; k < dLen; k++) dArr.push(acc.readInt32LE(off + k * 4));
              drafts.push(dArr);
              off += dLen * 4 + 4; // draft + maxNewTokens
              if (hasPerItemMeta) {
                if (!need(4)) return;
                const ipLen = acc.readUInt32LE(off); off += 4;
                if (!need(ipLen * 4 + 4)) return;
                const ipArr = [];
                for (let k = 0; k < ipLen; k++) ipArr.push(acc.readInt32LE(off + k * 4));
                itemPrefixes.push(ipArr);
                off += ipLen * 4;
                const isLen = acc.readUInt32LE(off); off += 4;
                if (!need(isLen * 4)) return;
                const isArr = [];
                for (let k = 0; k < isLen; k++) isArr.push(acc.readInt32LE(off + k * 4));
                itemShortlists.push(isArr);
                off += isLen * 4;
              }
            }
            let specJudgeMargin = 0;
            let moeTopKThreshold = 1.0;
            let moeMinTopK = 2;
            let oneShotDraftPrefill = true;
            if (hasTrailer) {
              if (!need(16)) return;
              specJudgeMargin = acc.readFloatLE(off);
              moeTopKThreshold = acc.readFloatLE(off + 4);
              moeMinTopK = acc.readUInt32LE(off + 8);
              oneShotDraftPrefill = (acc.readUInt32LE(off + 12) & 1) !== 0;
              off += 16;
            }
            let specJudgeStrictMargin = 0;
            let specJudgeUncertainMargin = 0;
            let specFullPassAccept = false;
            if (hasSpecTrailer) {
              if (!need(12)) return;
              specJudgeStrictMargin = acc.readFloatLE(off);
              specJudgeUncertainMargin = acc.readFloatLE(off + 4);
              specFullPassAccept = (acc.readUInt32LE(off + 8) & 1) !== 0;
              off += 12;
            }
            fs.appendFileSync(logPath, JSON.stringify({
              cmd: 3,
              batchSize,
              flags,
              specDraftLen: (flags >> 8) & 0xff,
              ngramSpeculative: (flags & 1) !== 0,
              hasTrailer,
              hasSpecTrailer,
              explicitZeroSpec: (flags & 4) !== 0,
              hasPerItemMeta,
              specJudgeMargin,
              moeTopKThreshold,
              moeMinTopK,
              oneShotDraftPrefill,
              specJudgeStrictMargin,
              specJudgeUncertainMargin,
              specFullPassAccept,
              sharedPrefixLen: pLen,
              sharedShortlistLen: shLen,
              itemPrefixes,
              itemShortlists,
            }) + '\\n');
            acc = acc.subarray(off);
            const parts = [u32(0), u32(batchSize)];
            for (let b = 0; b < batchSize; b++) {
              const toks = drafts[b].length > 0 ? drafts[b] : [${worldTokId}];
              parts.push(u32(toks.length));
              const ob = Buffer.alloc(toks.length * 4);
              for (let k = 0; k < toks.length; k++) ob.writeInt32LE(toks[k], k * 4);
              parts.push(ob);
            }
            parts.push(Buffer.alloc(20));
            process.stdout.write(Buffer.concat(parts));
            continue;
          }
          process.exit(2);
        }
      });
      `,
      { mode: 0o755 }
    );

    const client = await GpuWorkerClient.spawn(mockBatchWorkerPath, 'cuda', TEST_TMP_ROOT, 0);
    // Spy on translateBatch vs translate
    let batchCalls = 0;
    let lastBatchSize = 0;
    const origBatch = client.translateBatch.bind(client);
    client.translateBatch = async req => {
      batchCalls++;
      lastBatchSize = req.items.length;
      return origBatch(req);
    };

    const directBatch = await client.translateBatch({
      sharedPrefixIds: Int32Array.of(1, 2),
      items: [
        { suffixIds: Int32Array.of(3), draftIds: Int32Array.of(helloTokId), maxNewTokens: 32 },
        { suffixIds: Int32Array.of(4), draftIds: Int32Array.of(worldTokId), maxNewTokens: 32 },
      ],
      shortlistIds: null,
      eosTokenId: vocab.eosId,
      stopTokenIds: [vocab.eosId],
      repetitionPenalty: 1.0,
      ngramSpeculative: true,
      specDraftLen: 8,
    });
    expect(directBatch.map(a => Array.from(a))).toEqual([[helloTokId], [worldTokId]]);

    batchCalls = 0;
    let draftBatchCalls = 0;
    const engine = new HyMt3EngineImpl(
      {
        directory: TEST_TMP_ROOT,
        identity: 'test-batch',
        variant: '1.8b',
        modelPath: path.join(TEST_TMP_ROOT, 'model.onnx'),
        onnxPath: path.join(TEST_TMP_ROOT, 'model.onnx'),
        externalDataPath: path.join(TEST_TMP_ROOT, 'model.onnx.data'),
        tokenizerPath: path.join(TEST_TMP_ROOT, 'tokenizer.json'),
        manifestPath: path.join(TEST_TMP_ROOT, 'manifest.json'),
        customOps: true,
        config: {
          arch: 'hunyuan-dense',
          modelType: 'hy_v3',
          vocabSize: vocab.tokens.length,
          hiddenSize: 256,
          intermediateSize: 256,
          numHiddenLayers: 2,
          numAttentionHeads: 2,
          numKeyValueHeads: 1,
          headDim: 128,
          rmsNormEps: 1e-5,
          ropeTheta: 11158840,
          maxPositionEmbeddings: 2048,
          tieWordEmbeddings: false,
          bosTokenId: vocab.bosId,
          eosTokenId: vocab.eosId,
          stopTokenIds: [vocab.eosId],
          numExperts: 4,
          numExpertsPerTok: 2,
          moeIntermediateSize: 64,
          sharedExpertIntermediateSize: 64,
          firstMoeLayer: 1,
          routerScalingFactor: 2.826,
          numSharedExperts: 1,
          recommendedRepetitionPenalty: 1.0,
        },
        manifest: {
          schema: 1,
          identity: 'test-batch',
          variant: '1.8b',
          arch: 'hunyuan-dense',
          config: {} as any,
          customOps: true,
          hasGpuOnnx: false,
          files: [],
          tensors: {},
        },
      },
      tok,
      client,
      {
        provider: 'cuda',
        runtime: 'native-cuda',
        cpuThreads: 1,
        variant: '30b-a3b',
        modelType: 'hy_v3',
        modelPath: path.join(TEST_TMP_ROOT, 'model.onnx'),
        memLimitMb: 0,
        customOps: true,
        numLayers: 2,
        vocabSize: vocab.tokens.length,
      },
      undefined,
      async (_from, _to, items) => {
        draftBatchCalls++;
        return items.map(t => (t === 'Hello' ? 'Hello' : 'world'));
      }
    );

    // 1. translateBatchAsync dispatches ONE translateBatch + ONE draftBatchProvider call
    const bOut = await engine.translateBatchAsync('en', 'fr', ['Hello', 'world']);
    expect(bOut).toEqual(['Hello', 'world']);
    expect(batchCalls).toBe(1);
    expect(lastBatchSize).toBe(2);
    expect(draftBatchCalls).toBe(1);

    // 2. Concurrent Promise.all translateAsync coalesces into ONE translateBatch call
    batchCalls = 0;
    const cOut = await Promise.all([
      engine.translateAsync('en', 'fr', 'Hello'),
      engine.translateAsync('en', 'fr', 'world'),
      engine.translateAsync('en', 'fr', 'Hello'),
    ]);
    expect(cOut).toEqual(['Hello', 'world', 'Hello']);
    expect(batchCalls).toBe(1);
    expect(lastBatchSize).toBe(3);

    // 3. Active-queue completion-driven coalescing: launch 1 active cmd=1 call (6ms), then 2 concurrent calls
    batchCalls = 0;
    const activeCall = engine.translateAsync('en', 'fr', 'Hello');
    await new Promise(r => setTimeout(r, 2));
    const q1 = engine.translateAsync('en', 'fr', 'Hello');
    const q2 = engine.translateAsync('en', 'fr', 'world');
    await Promise.all([activeCall, q1, q2]);
    expect(batchCalls).toBe(1);
    expect(lastBatchSize).toBe(2);

    // 4. Cross-language co-batching: en->fr, en->de, fr->en coalesce into ONE translateBatch with flags & 8 per-item metadata
    batchCalls = 0;
    const crossLang = await Promise.all([
      engine.translateAsync('en', 'fr', 'Hello'),
      engine.translateAsync('en', 'de', 'world'),
      engine.translateAsync('fr', 'en', 'Hello'),
    ]);
    expect(crossLang).toEqual(['Hello', 'world', 'Hello']);
    expect(batchCalls).toBe(1);
    expect(lastBatchSize).toBe(3);

    // 5. All-batch B=1..64 adaptive K(B): both B=16 and B=17 enable 1-shot Bergamot with adaptive specDraftLen (32 -> 24)
    batchCalls = 0;
    const beforeB16Drafts = draftBatchCalls;
    const gpuB16Out = await Promise.all(
      Array.from({ length: 16 }, (_, i) => engine.translateAsync('en', 'fr', i % 2 === 0 ? 'Hello' : 'world'))
    );
    expect(gpuB16Out).toEqual(Array.from({ length: 16 }, (_, i) => (i % 2 === 0 ? 'Hello' : 'world')));
    expect(batchCalls).toBe(1);
    expect(lastBatchSize).toBe(16);
    expect(draftBatchCalls).toBe(beforeB16Drafts + 1);

    batchCalls = 0;
    const beforeSkipDrafts = draftBatchCalls;
    const gpuB17Out = await Promise.all(
      Array.from({ length: 17 }, (_, i) => engine.translateAsync('en', 'fr', i % 2 === 0 ? 'Hello' : 'world'))
    );
    expect(gpuB17Out).toEqual(Array.from({ length: 17 }, (_, i) => (i % 2 === 0 ? 'Hello' : 'world')));
    expect(batchCalls).toBe(1);
    expect(lastBatchSize).toBe(17);
    expect(draftBatchCalls).toBe(beforeSkipDrafts + 1);

    // 6. Extended scalar trailer roundtrip (flags & 2u) + Phase 5 spec trailer (flags & 16u) over GpuWorkerClient.translateBatch
    await client.translateBatch({
      sharedPrefixIds: Int32Array.of(1),
      items: [{ suffixIds: Int32Array.of(3), draftIds: Int32Array.of(helloTokId), maxNewTokens: 16 }],
      shortlistIds: null,
      eosTokenId: vocab.eosId,
      stopTokenIds: [vocab.eosId],
      repetitionPenalty: 1.0,
      ngramSpeculative: false,
      specDraftLen: 16,
      specJudgeMargin: 0.25,
      moeTopKThreshold: 0.85,
      moeMinTopK: 3,
      oneShotDraftPrefill: false,
      specJudgeStrictMargin: 0.5,
      specJudgeUncertainMargin: 2.25,
      specFullPassAccept: true,
    });

    const frames = (await fs.readFile(mockBatchLogPath, 'utf8'))
      .trim()
      .split('\n')
      .map(line => JSON.parse(line));
    // Frame 0: directBatch (specDraftLen=8, default trailers omitted)
    expect(frames[0].specDraftLen).toBe(8);
    expect(frames[0].hasTrailer).toBe(false);
    expect(frames[0].hasSpecTrailer).toBe(false);
    expect(frames[0].hasPerItemMeta).toBe(false);
    // Frame 1: bOut (B=2 w/ Bergamot draft -> adaptive specDraftLen=32, oneShotDraftPrefill=true, calibrated confidence tiers)
    expect(frames[1].batchSize).toBe(2);
    expect(frames[1].specDraftLen).toBe(32);
    expect(frames[1].oneShotDraftPrefill).toBe(true);
    expect(frames[1].hasTrailer).toBe(true);
    expect(frames[1].hasSpecTrailer).toBe(true);
    expect(frames[1].specJudgeMargin).toBeCloseTo(0.7, 4);
    expect(frames[1].specJudgeStrictMargin).toBeCloseTo(0.45, 4);
    expect(frames[1].specJudgeUncertainMargin).toBeCloseTo(0.7, 4);
    expect(frames[1].specFullPassAccept).toBe(false);
    expect(frames[1].moeTopKThreshold).toBeCloseTo(0.9, 4);
    // Frame 4: cross-language co-batch -> flags & 8u per-item prefixIds & shortlistIds
    const crossFrame = frames.find(f => f.batchSize === 3 && f.hasPerItemMeta);
    expect(crossFrame).toBeDefined();
    expect(crossFrame.sharedPrefixLen).toBe(0);
    expect(crossFrame.itemPrefixes).toHaveLength(3);
    expect(crossFrame.itemPrefixes.every((p: number[]) => p.length > 0)).toBe(true);
    expect(crossFrame.itemPrefixes[0]).not.toEqual(crossFrame.itemPrefixes[1]);
    // GPU B=16 -> 1-shot Bergamot enabled (specDraftLen = 32, oneShotDraftPrefill = true)
    const gpuB16Frame = frames.find(f => f.batchSize === 16);
    expect(gpuB16Frame).toBeDefined();
    expect(gpuB16Frame.specDraftLen).toBe(32);
    expect(gpuB16Frame.oneShotDraftPrefill).toBe(true);
    expect(gpuB16Frame.ngramSpeculative).toBe(true);
    // GPU B=17 -> still enables 1-shot Bergamot across B=1..64 with adaptive specDraftLen=24
    const gpuB17Frame = frames.find(f => f.batchSize === 17);
    expect(gpuB17Frame).toBeDefined();
    expect(gpuB17Frame.specDraftLen).toBe(24);
    expect(gpuB17Frame.explicitZeroSpec).toBe(false);
    expect(gpuB17Frame.ngramSpeculative).toBe(true);
    // Last frame: flags & 2u + flags & 16u extended trailer values
    const trailerFrame = frames.at(-1);
    expect(trailerFrame.hasTrailer).toBe(true);
    expect(trailerFrame.hasSpecTrailer).toBe(true);
    expect(trailerFrame.specDraftLen).toBe(16);
    expect(trailerFrame.specJudgeMargin).toBeCloseTo(0.25, 4);
    expect(trailerFrame.moeTopKThreshold).toBeCloseTo(0.85, 4);
    expect(trailerFrame.moeMinTopK).toBe(3);
    expect(trailerFrame.oneShotDraftPrefill).toBe(false);
    expect(trailerFrame.specJudgeStrictMargin).toBeCloseTo(0.5, 4);
    expect(trailerFrame.specJudgeUncertainMargin).toBeCloseTo(2.25, 4);
    expect(trailerFrame.specFullPassAccept).toBe(true);

    await engine.destroy();
  });

  test('completion-driven scheduler coalesces 64 concurrent requests, fuses translateBatchAsync/html, sorts by length, and overlaps prep', async () => {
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

    const roleSuffixLen = tok.encodeTranslationPrompt('en', 'fr', '').suffixIds.length;
    const makeEchoEngine = (runtime: 'native-cuda' | 'native-llm', hwDelayMs = 4) => {
      const batchSizes: number[] = [];
      const sortedLengthsPerBatch: number[][] = [];
      let singleCalls = 0;
      const events: string[] = [];

      const session = {
        provider: runtime === 'native-cuda' ? ('cuda' as const) : ('cpu' as const),
        runtime,
        async translate(req: { suffixIds: Int32Array }) {
          singleCalls++;
          events.push(`hw_start:1`);
          await new Promise(r => setTimeout(r, hwDelayMs));
          events.push(`hw_end:1`);
          return req.suffixIds.slice(0, req.suffixIds.length - roleSuffixLen);
        },
        async translateBatch(req: { items: Array<{ suffixIds: Int32Array }> }) {
          batchSizes.push(req.items.length);
          sortedLengthsPerBatch.push(req.items.map(it => it.suffixIds.length));
          events.push(`hw_start:${req.items.length}`);
          await new Promise(r => setTimeout(r, hwDelayMs));
          events.push(`hw_end:${req.items.length}`);
          return req.items.map(it => it.suffixIds.slice(0, it.suffixIds.length - roleSuffixLen));
        },
        async close() {},
      };

      const draftStarts: number[] = [];
      const engine = new HyMt3EngineImpl(
        {
          directory: TEST_TMP_ROOT,
          identity: `sched-${runtime}`,
          variant: '1.8b',
          modelPath: path.join(TEST_TMP_ROOT, 'model.onnx'),
          onnxPath: path.join(TEST_TMP_ROOT, 'model.onnx'),
          externalDataPath: path.join(TEST_TMP_ROOT, 'model.onnx.data'),
          tokenizerPath: path.join(TEST_TMP_ROOT, 'tokenizer.json'),
          manifestPath: path.join(TEST_TMP_ROOT, 'manifest.json'),
          customOps: true,
          config: {
            arch: 'hunyuan-dense',
            modelType: 'hunyuan_v1_dense',
            vocabSize: vocab.tokens.length,
            hiddenSize: 256,
            intermediateSize: 256,
            numHiddenLayers: 2,
            numAttentionHeads: 2,
            numKeyValueHeads: 2,
            headDim: 128,
            rmsNormEps: 1e-5,
            ropeTheta: 11158840,
            maxPositionEmbeddings: 2048,
            tieWordEmbeddings: true,
            bosTokenId: vocab.bosId,
            eosTokenId: vocab.eosId,
            stopTokenIds: [vocab.eosId],
            numExperts: 0,
            numExpertsPerTok: 0,
            moeIntermediateSize: 0,
            sharedExpertIntermediateSize: 0,
            firstMoeLayer: 2,
            routerScalingFactor: 1.0,
            numSharedExperts: 0,
          },
          manifest: {
            schema: 1,
            identity: `sched-${runtime}`,
            variant: '1.8b',
            arch: 'hunyuan-dense',
            config: {} as any,
            customOps: true,
            hasGpuOnnx: false,
            files: [],
            tensors: {},
          },
        },
        tok,
        session,
        {
          provider: session.provider,
          runtime,
          cpuThreads: 1,
          variant: '1.8b',
          modelType: 'hunyuan_v1_dense',
          modelPath: path.join(TEST_TMP_ROOT, 'model.onnx'),
          memLimitMb: 0,
          customOps: true,
          numLayers: 2,
          vocabSize: vocab.tokens.length,
        },
        undefined,
        async (_from, _to, texts) => {
          draftStarts.push(texts.length);
          events.push(`prep:${texts.length}`);
          await new Promise(r => setTimeout(r, 1));
          return texts;
        }
      );

      return {
        engine,
        getStats: () => ({ batchSizes, sortedLengthsPerBatch, singleCalls, events, draftStarts }),
      };
    };

    // 1. 64 concurrent translateAsync calls on native-cuda coalesce into ONE B=64 wave (not B=1 first!)
    const gpu = makeEchoEngine('native-cuda', 5);
    const inputs64 = Array.from({ length: 64 }, (_, i) => (i % 2 === 0 ? 'Hello' : 'world'));
    const out64 = await Promise.all(inputs64.map(t => gpu.engine.translateAsync('en', 'fr', t)));
    expect(out64).toEqual(inputs64);
    expect(gpu.getStats().singleCalls).toBe(0);
    expect(gpu.getStats().batchSizes).toEqual([64]);
    await gpu.engine.destroy();

    // 2. 64 concurrent translateAsync calls on native-llm coalesce into ONE B=64 wave with Bergamot draft enabled across B=1..64
    const cpu = makeEchoEngine('native-llm', 8);
    const variedInputs = Array.from({ length: 64 }, (_, i) =>
      i % 3 === 0 ? 'A' : i % 3 === 1 ? 'Hello world' : 'Hello world Hello world Hello'
    );
    const cpuOut64 = await Promise.all(variedInputs.map(t => cpu.engine.translateAsync('en', 'fr', t)));
    expect(cpuOut64).toEqual(variedInputs);
    const cpuStats = cpu.getStats();
    expect(cpuStats.singleCalls).toBe(0);
    expect(cpuStats.batchSizes).toEqual([64]);
    // All-batch B=1..64 Bergamot 1-shot drafting invokes draftBatchProvider even at B=64
    expect(cpuStats.draftStarts).toEqual([64]);
    // Verify 2-stage pipeline overlap when two small draft-enabled waves (B=4 <= 4) run back-to-back
    const overlap = makeEchoEngine('native-llm', 10);
    const w1 = Promise.all([
      overlap.engine.translateAsync('en', 'fr', 'Hello'),
      overlap.engine.translateAsync('en', 'fr', 'world'),
      overlap.engine.translateAsync('en', 'fr', 'Hello'),
      overlap.engine.translateAsync('en', 'fr', 'world'),
    ]);
    await new Promise(r => setTimeout(r, 2));
    const w2 = Promise.all([
      overlap.engine.translateAsync('en', 'fr', 'Hello'),
      overlap.engine.translateAsync('en', 'fr', 'world'),
      overlap.engine.translateAsync('en', 'fr', 'Hello'),
      overlap.engine.translateAsync('en', 'fr', 'world'),
    ]);
    await Promise.all([w1, w2]);
    const ovStats = overlap.getStats();
    expect(ovStats.batchSizes).toEqual([4, 4]);
    expect(ovStats.draftStarts).toEqual([4, 4]);
    const hwStart1 = ovStats.events.indexOf('hw_start:4');
    const hwEnd1 = ovStats.events.indexOf('hw_end:4');
    const secondPrep = ovStats.events.indexOf('prep:4', hwStart1);
    expect(secondPrep).toBeGreaterThan(hwStart1);
    expect(secondPrep).toBeLessThan(hwEnd1);
    await overlap.engine.destroy();
    // Verify length-sorted wave bucketing: shortest items first, sorted within each wave
    for (const lens of cpuStats.sortedLengthsPerBatch) {
      for (let i = 1; i < lens.length; i++) {
        expect(lens[i]).toBeGreaterThanOrEqual(lens[i - 1]);
      }
    }
    await cpu.engine.destroy();

    // 3. Concurrent translateBatchAsync + translateAsync + html=true fuse into ONE wave and preserve exact caller order
    const fused = makeEchoEngine('native-cuda', 3);
    const [pSingleLong, pBatchMixed, pHtml, pSingleShort] = await Promise.all([
      fused.engine.translateAsync('en', 'fr', 'Hello world Hello world Hello'),
      fused.engine.translateBatchAsync('en', 'fr', ['Hello world Hello', 'A', 'world']),
      fused.engine.translateAsync('en', 'fr', '<p>Hello world Hello</p><p>B</p>', { html: true }),
      fused.engine.translateAsync('en', 'fr', 'C'),
    ]);
    expect(pSingleLong).toBe('Hello world Hello world Hello');
    expect(pBatchMixed).toEqual(['Hello world Hello', 'A', 'world']);
    expect(pHtml).toBe('<p>Hello world Hello</p><p>B</p>');
    expect(pSingleShort).toBe('C');
    // Note: html=true parses DOM synchronously and calls translateBatchAsync in the same tick -> all 7 segments fuse into 1 wave!
    expect(fused.getStats().singleCalls).toBe(0);
    expect(fused.getStats().batchSizes).toEqual([7]);
    const fusedLens = fused.getStats().sortedLengthsPerBatch[0];
    for (let i = 1; i < fusedLens.length; i++) {
      expect(fusedLens[i]).toBeGreaterThanOrEqual(fusedLens[i - 1]);
    }
    await fused.engine.destroy();

    // 4. Cross-language co-batching merges different language pairs into maxBatch=64 waves (40 en->fr + 4 en->de => 44) + clean rejection on destroy()
    const rr = makeEchoEngine('native-llm', 10);
    const frWave = Array.from({ length: 40 }, () => rr.engine.translateAsync('en', 'fr', 'Hello'));
    const deWave = Array.from({ length: 4 }, () => rr.engine.translateAsync('en', 'de', 'world'));
    const [frRes, deRes] = await Promise.all([Promise.all(frWave), Promise.all(deWave)]);
    expect(frRes).toHaveLength(40);
    expect(deRes).toHaveLength(4);
    expect(rr.getStats().batchSizes).toEqual([44]);

    // destroy() rejects queued items cleanly
    const pendingDestroy = rr.engine.translateAsync('en', 'fr', 'Hello');
    const destroyPromise = rr.engine.destroy();
    await expect(pendingDestroy).rejects.toThrow(/closing/i);
    await destroyPromise;
  });

  test('Wave 2.3: defaultIntraOpThreads() === 0, grouped per-toLang shortlists, and calibrated defaults w/ env overrides', async () => {
    expect(defaultIntraOpThreads()).toBe(0);

    // Calibrated defaults vs strict lossless env overrides
    const savedThreshold = process.env.MTRAN_LLM_MOE_TOPK_THRESHOLD;
    const savedMargin = process.env.MTRAN_LLM_SPEC_JUDGE_MARGIN;
    try {
      delete process.env.MTRAN_LLM_MOE_TOPK_THRESHOLD;
      delete process.env.MTRAN_LLM_SPEC_JUDGE_MARGIN;

      const withDraft = resolveEngineLlmTuning(undefined, true);
      expect(withDraft.moeTopKThreshold).toBeCloseTo(0.9, 6);
      expect(withDraft.specJudgeMargin).toBeCloseTo(0.7, 6);
      expect(withDraft.specJudgeStrictMargin).toBeCloseTo(0.45, 6);
      expect(withDraft.specJudgeUncertainMargin).toBeCloseTo(0.7, 6);
      expect(withDraft.specFullPassAccept).toBe(false);

      const withoutDraft = resolveEngineLlmTuning(undefined, false);
      expect(withoutDraft.moeTopKThreshold).toBeCloseTo(0.9, 6);
      expect(withoutDraft.specJudgeMargin).toBe(0);
      expect(withoutDraft.specFullPassAccept).toBe(false);

      process.env.MTRAN_LLM_MOE_TOPK_THRESHOLD = '1.0';
      process.env.MTRAN_LLM_SPEC_JUDGE_MARGIN = '0';
      const forcedLossless = resolveEngineLlmTuning(undefined, true);
      expect(forcedLossless.moeTopKThreshold).toBe(1.0);
      expect(forcedLossless.specJudgeMargin).toBe(0);
      expect(forcedLossless.specJudgeStrictMargin).toBe(0);
      expect(forcedLossless.specFullPassAccept).toBe(false);
    } finally {
      if (savedThreshold === undefined) delete process.env.MTRAN_LLM_MOE_TOPK_THRESHOLD;
      else process.env.MTRAN_LLM_MOE_TOPK_THRESHOLD = savedThreshold;
      if (savedMargin === undefined) delete process.env.MTRAN_LLM_SPEC_JUDGE_MARGIN;
      else process.env.MTRAN_LLM_SPEC_JUDGE_MARGIN = savedMargin;
    }

    // Grouped per-toLang shortlists across 4 target languages (8 items -> <= 4 unique Int32Array shortlist objects)
    const vocab = buildMiniBpeVocab();
    const enc = new TextEncoder();
    const tokens = [...vocab.tokens];
    const tokenTypes = [...vocab.tokenTypes];
    const extraSrcWords: string[] = [];
    for (let i = 0; i < 60; i++) {
      const w = `word${i}`;
      extraSrcWords.push(w);
      tokens.push(bytesToGpt2String(enc.encode(w)));
      tokenTypes.push(1);
    }
    for (let i = 0; i < 60; i++) {
      tokens.push(bytesToGpt2String(enc.encode(`词${i}`)));
      tokenTypes.push(1);
      tokens.push(bytesToGpt2String(enc.encode(`あ${i}`)));
      tokenTypes.push(1);
      tokens.push(bytesToGpt2String(enc.encode(`слово${i}`)));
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

    const roleSuffixLen = tok.encodeTranslationPrompt('en', 'fr', '').suffixIds.length;
    const capturedBatchReqs: Array<{
      items: Array<{ shortlistIds?: Int32Array | null; suffixIds: Int32Array }>;
      shortlistIds?: Int32Array | null;
      specJudgeMargin?: number;
      moeTopKThreshold?: number;
    }> = [];
    const session: any = {
      provider: 'cpu',
      runtime: 'native-llm',
      async translate(req: { suffixIds: Int32Array }) {
        return req.suffixIds.slice(0, req.suffixIds.length - roleSuffixLen);
      },
      async translateBatch(req: any) {
        capturedBatchReqs.push(req);
        return req.items.map((it: { suffixIds: Int32Array }) => it.suffixIds.slice(0, it.suffixIds.length - roleSuffixLen));
      },
      async close() {},
    };

    const eng = new HyMt3EngineImpl(
      {
        directory: TEST_TMP_ROOT,
        identity: 'wave23-grouped-shortlist',
        variant: '1.8b',
        modelPath: path.join(TEST_TMP_ROOT, 'model.onnx'),
        onnxPath: path.join(TEST_TMP_ROOT, 'model.onnx'),
        externalDataPath: path.join(TEST_TMP_ROOT, 'model.onnx.data'),
        tokenizerPath: path.join(TEST_TMP_ROOT, 'tokenizer.json'),
        manifestPath: path.join(TEST_TMP_ROOT, 'manifest.json'),
        customOps: true,
        config: {
          arch: 'hunyuan-dense',
          modelType: 'hunyuan_v1_dense',
          vocabSize: tokens.length,
          hiddenSize: 256,
          intermediateSize: 256,
          numHiddenLayers: 2,
          numAttentionHeads: 2,
          numKeyValueHeads: 2,
          headDim: 128,
          rmsNormEps: 1e-5,
          ropeTheta: 11158840,
          maxPositionEmbeddings: 2048,
          tieWordEmbeddings: true,
          bosTokenId: vocab.bosId,
          eosTokenId: vocab.eosId,
          stopTokenIds: [vocab.eosId],
          numExperts: 0,
          numExpertsPerTok: 0,
          moeIntermediateSize: 0,
          sharedExpertIntermediateSize: 0,
          firstMoeLayer: 2,
          routerScalingFactor: 1.0,
          numSharedExperts: 0,
        },
        manifest: {
          schema: 1,
          identity: 'wave23-grouped-shortlist',
          variant: '1.8b',
          arch: 'hunyuan-dense',
          config: {} as any,
          customOps: true,
          hasGpuOnnx: false,
          files: [],
          tensors: {},
        },
      },
      tok,
      session,
      {
        provider: 'cpu',
        runtime: 'native-llm',
        cpuThreads: 0,
        variant: '1.8b',
        modelType: 'hunyuan_v1_dense',
        modelPath: path.join(TEST_TMP_ROOT, 'model.onnx'),
        memLimitMb: 0,
        customOps: true,
        numLayers: 2,
        vocabSize: tokens.length,
      }
    );

    try {
      // Batch 1: 8 items across 4 target languages (zh-Hans, ja, ru, fr) -> <= 4 unique shortlists, matching groups share exact Int32Array reference
      await Promise.all([
        eng.translateAsync('en', 'zh-Hans', '词0'),
        eng.translateAsync('en', 'zh-Hans', '词1'),
        eng.translateAsync('en', 'ja', 'あ0'),
        eng.translateAsync('en', 'ja', 'あ1'),
        eng.translateAsync('en', 'ru', 'слово0'),
        eng.translateAsync('en', 'ru', 'слово1'),
        eng.translateAsync('en', 'fr', 'Hello'),
        eng.translateAsync('en', 'fr', 'world'),
      ]);
      expect(capturedBatchReqs).toHaveLength(1);
      const b1Items = capturedBatchReqs[0].items;
      expect(b1Items).toHaveLength(8);
      const uniqueShortlistsB1 = new Set(b1Items.map(it => it.shortlistIds));
      expect(uniqueShortlistsB1.size).toBeLessThanOrEqual(4);
      // Items whose source tokens are already in base shortlist reuse exact cached base Int32Array reference across batches
      await Promise.all([
        eng.translateAsync('en', 'zh-Hans', '词2'),
        eng.translateAsync('en', 'ru', 'слово2'),
      ]);
      expect(capturedBatchReqs).toHaveLength(2);
      const baseZhRef = tok.buildShortlist('zh-Hans');
      const baseRuRef = tok.buildShortlist('ru');
      expect(b1Items.some(it => it.shortlistIds === baseZhRef)).toBe(true);
      expect(b1Items.some(it => it.shortlistIds === baseRuRef)).toBe(true);
      expect(capturedBatchReqs[1].items.some(it => it.shortlistIds === baseZhRef)).toBe(true);
      expect(capturedBatchReqs[1].items.some(it => it.shortlistIds === baseRuRef)).toBe(true);
    } finally {
      await eng.destroy();
    }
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

  test('Phase 5: Q3 symmetric (flags=3) and Asymmetric FP16 Scale/Zero (flags=7) quantization + MTRAN_EXPORT_MOE_BITS', async () => {
    const row = new Float32Array(64);
    for (let i = 0; i < 64; i++) row[i] = 1.5 + (i - 32) * 0.04; // asymmetric positive-shifted distribution

    // Q3 symmetric canonical planar layout: 24 bytes/block, zp = 4, range [0..7]
    // bytes[0..15]: Mod4 lo2, bytes[16..23]: 4x uint16 LE lane-planar hi1
    const q3 = new Uint8Array(24);
    const s3 = new Uint16Array(1);
    quantizeRowBlock64Q3(row, 64, q3, 0, s3, 0);
    const scale3 = fp16ToFloat32(s3[0]);
    let sqErr3 = 0;
    for (let i = 0; i < 64; i++) {
      const lo2 = (q3[i >> 2] >> (2 * (i & 3))) & 0x3;
      const lane = i & 3;
      const word = q3[16 + lane * 2] | (q3[16 + lane * 2 + 1] << 8);
      const hi1 = (word >> (i >> 2)) & 1;
      const val = lo2 | (hi1 << 2);
      const dq = (val - 4) * scale3;
      const diff = dq - row[i];
      sqErr3 += diff * diff;
      expect(Math.abs(diff)).toBeLessThanOrEqual(scale3 * 1.1);
    }
    expect(Math.sqrt(sqErr3 / 64)).toBeLessThan(scale3 * 0.45);

    // Asymmetric FP16 scale/zero for bits = 2, 3, 4
    for (const bits of [2, 3, 4] as const) {
      const bpb = bits === 4 ? 32 : bits === 3 ? 24 : 16;
      const q = new Uint8Array(bpb);
      const s = new Uint16Array(1);
      const z = new Uint16Array(1);
      quantizeRowBlock64Asym(bits, row, 64, q, 0, s, 0, z, 0);
      const scale = fp16ToFloat32(s[0]);
      const zero = fp16ToFloat32(z[0]);
      for (let i = 0; i < 64; i++) {
        let qv = 0;
        if (bits === 4) {
          qv = (i & 1) === 0 ? q[i >> 1] & 0xf : q[i >> 1] >> 4;
        } else if (bits === 2) {
          qv = (q[i >> 2] >> (2 * (i & 3))) & 0x3;
        } else {
          const bitPos = i * 3;
          const bIdx = bitPos >> 3;
          const bOff = bitPos & 7;
          qv = ((q[bIdx] >> bOff) | (bOff > 5 ? (q[bIdx + 1] << (8 - bOff)) : 0)) & 0x7;
        }
        const dq = qv * scale + zero;
        expect(Math.abs(dq - row[i])).toBeLessThanOrEqual(scale * 0.65 + 1e-2);
      }
    }

    // Export synthetic MoE GGUF with MTRAN_EXPORT_MOE_BITS=3 (flags=3) and asymmetricMoe (flags=7)
    await fs.mkdir(TEST_TMP_ROOT, { recursive: true });
    const ggufPath = path.join(TEST_TMP_ROOT, 'mini-moe-q3.gguf');
    const vocab = buildMiniBpeVocab();
    const V = vocab.tokens.length;
    const H = 64;
    const inter = 64;
    const moeInter = 64;
    const E = 2;
    const kvs: SyntheticKv[] = [
      { key: 'general.architecture', type: GgufValueType.STRING, value: 'hunyuan-moe' },
      { key: 'hunyuan-moe.embedding_length', type: GgufValueType.UINT32, value: H },
      { key: 'hunyuan-moe.block_count', type: GgufValueType.UINT32, value: 1 },
      { key: 'hunyuan-moe.attention.head_count', type: GgufValueType.UINT32, value: 1 },
      { key: 'hunyuan-moe.attention.head_count_kv', type: GgufValueType.UINT32, value: 1 },
      { key: 'hunyuan-moe.attention.key_length', type: GgufValueType.UINT32, value: 64 },
      { key: 'hunyuan-moe.feed_forward_length', type: GgufValueType.UINT32, value: inter },
      { key: 'hunyuan-moe.expert_count', type: GgufValueType.UINT32, value: E },
      { key: 'hunyuan-moe.expert_used_count', type: GgufValueType.UINT32, value: 1 },
      { key: 'hunyuan-moe.expert_feed_forward_length', type: GgufValueType.UINT32, value: moeInter },
      { key: 'hunyuan-moe.expert_shared_feed_forward_length', type: GgufValueType.UINT32, value: inter },
      { key: 'hunyuan-moe.first_k_dense_replace', type: GgufValueType.UINT32, value: 0 },
      { key: 'tokenizer.ggml.tokens', type: GgufValueType.ARRAY, value: { elemType: GgufValueType.STRING, items: vocab.tokens } },
      { key: 'tokenizer.ggml.token_type', type: GgufValueType.ARRAY, value: { elemType: GgufValueType.INT32, items: vocab.tokenTypes } },
      { key: 'tokenizer.ggml.merges', type: GgufValueType.ARRAY, value: { elemType: GgufValueType.STRING, items: vocab.merges } },
    ];
    const tensors: SyntheticTensor[] = [
      { name: 'token_embd.weight', dims: [H, V], type: GgmlType.F16, data: makeMatrixRows(V, H, encodeF16Row, () => 0.01) },
      { name: 'output.weight', dims: [H, V], type: GgmlType.F16, data: makeMatrixRows(V, H, encodeF16Row, () => 0.02) },
      { name: 'output_norm.weight', dims: [H], type: GgmlType.F32, data: makeMatrixRows(1, H, encodeF32Row, () => 1) },
      { name: 'blk.0.attn_norm.weight', dims: [H], type: GgmlType.F32, data: makeMatrixRows(1, H, encodeF32Row, () => 1) },
      { name: 'blk.0.attn_q.weight', dims: [H, 64], type: GgmlType.F16, data: makeMatrixRows(64, H, encodeF16Row, () => 0.01) },
      { name: 'blk.0.attn_k.weight', dims: [H, 64], type: GgmlType.F16, data: makeMatrixRows(64, H, encodeF16Row, () => 0.01) },
      { name: 'blk.0.attn_v.weight', dims: [H, 64], type: GgmlType.F16, data: makeMatrixRows(64, H, encodeF16Row, () => 0.01) },
      { name: 'blk.0.attn_output.weight', dims: [64, H], type: GgmlType.F16, data: makeMatrixRows(H, 64, encodeF16Row, () => 0.01) },
      { name: 'blk.0.ffn_norm.weight', dims: [H], type: GgmlType.F32, data: makeMatrixRows(1, H, encodeF32Row, () => 1) },
      { name: 'blk.0.ffn_gate_shexp.weight', dims: [H, inter], type: GgmlType.F16, data: makeMatrixRows(inter, H, encodeF16Row, () => 0.01) },
      { name: 'blk.0.ffn_up_shexp.weight', dims: [H, inter], type: GgmlType.F16, data: makeMatrixRows(inter, H, encodeF16Row, () => 0.01) },
      { name: 'blk.0.ffn_down_shexp.weight', dims: [inter, H], type: GgmlType.F16, data: makeMatrixRows(H, inter, encodeF16Row, () => 0.01) },
      { name: 'blk.0.ffn_gate_inp.weight', dims: [H, E], type: GgmlType.F32, data: makeMatrixRows(E, H, encodeF32Row, () => 0.05) },
      { name: 'blk.0.ffn_gate_exps.weight', dims: [H, moeInter, E], type: GgmlType.F16, data: makeMatrixRows(E * moeInter, H, encodeF16Row, (_r, c) => 0.2 + c * 0.01) },
      { name: 'blk.0.ffn_up_exps.weight', dims: [H, moeInter, E], type: GgmlType.F16, data: makeMatrixRows(E * moeInter, H, encodeF16Row, (_r, c) => 0.2 + c * 0.01) },
      { name: 'blk.0.ffn_down_exps.weight', dims: [moeInter, H, E], type: GgmlType.F16, data: makeMatrixRows(E * H, moeInter, encodeF16Row, (_r, c) => 0.2 + c * 0.01) },
    ];
    await fs.writeFile(ggufPath, buildSyntheticGgufBuffer(kvs, tensors));

    const savedBits = process.env.MTRAN_EXPORT_MOE_BITS;
    const savedAsym = process.env.MTRAN_EXPORT_MOE_ASYM;
    try {
      process.env.MTRAN_EXPORT_MOE_BITS = '3';
      delete process.env.MTRAN_EXPORT_MOE_ASYM;
      const q3Dir = path.join(TEST_TMP_ROOT, 'exp-q3-sym');
      await exportHyMt3Model({ input: ggufPath, variant: '30b-a3b', outputDir: q3Dir });
      const binQ3 = await fs.readFile(path.join(q3Dir, 'experts.mtran.bin'));
      expect(binQ3.readUInt32LE(36)).toBe(3);
      expect(binQ3.readUInt32LE(48)).toBe(3);

      process.env.MTRAN_EXPORT_MOE_BITS = '2';
      process.env.MTRAN_EXPORT_MOE_ASYM = '1';
      const q2AsymDir = path.join(TEST_TMP_ROOT, 'exp-q2-asym');
      await exportHyMt3Model({ input: ggufPath, variant: '30b-a3b', outputDir: q2AsymDir });
      const binQ2Asym = await fs.readFile(path.join(q2AsymDir, 'experts.mtran.bin'));
      expect(binQ2Asym.readUInt32LE(36)).toBe(2);
      expect(binQ2Asym.readUInt32LE(48)).toBe(7);
      // Verify flags=7 size includes guZ + downZ (each nb=1 -> 2B per row)
      const guQBytes = 2 * moeInter * 1 * 16;
      const guSBytes = 2 * moeInter * 1 * 2;
      const guZBytes = guSBytes;
      const downQBytes = H * 1 * 16;
      const downSBytes = H * 1 * 2;
      const downZBytes = downSBytes;
      const stride = (guQBytes + guSBytes + guZBytes + downQBytes + downSBytes + downZBytes + 63) & ~63;
      expect(binQ2Asym.length).toBe(4096 + E * stride);
    } finally {
      if (savedBits === undefined) delete process.env.MTRAN_EXPORT_MOE_BITS;
      else process.env.MTRAN_EXPORT_MOE_BITS = savedBits;
      if (savedAsym === undefined) delete process.env.MTRAN_EXPORT_MOE_ASYM;
      else process.env.MTRAN_EXPORT_MOE_ASYM = savedAsym;
    }
  });

  test('Phase 5: tight frequency-tiered CJK shortlist + length-bucketed wave batching', async () => {
    const vocab = buildMiniBpeVocab();
    const enc = new TextEncoder();
    const tokens = [...vocab.tokens];
    const tokenTypes = [...vocab.tokenTypes];
    // Add 300 single-char Han, 600 multi-char Han, 200 multi-char code punct, and 200 Latin words
    const singleHan: number[] = [];
    for (let i = 0; i < 300; i++) {
      singleHan.push(tokens.length);
      tokens.push(bytesToGpt2String(enc.encode(String.fromCodePoint(0x4e00 + i))));
      tokenTypes.push(1);
    }
    const multiHan: number[] = [];
    for (let i = 0; i < 600; i++) {
      multiHan.push(tokens.length);
      tokens.push(bytesToGpt2String(enc.encode(`词${String.fromCodePoint(0x4e00 + (i % 300))}`)));
      tokenTypes.push(1);
    }
    for (let i = 0; i < 200; i++) {
      tokens.push(bytesToGpt2String(enc.encode(`}}}\\${i}`)));
      tokenTypes.push(1);
    }
    const srcLatinId = tokens.length;
    tokens.push(bytesToGpt2String(enc.encode('BenchmarkToken')));
    tokenTypes.push(1);
    for (let i = 0; i < 1200; i++) {
      tokens.push(bytesToGpt2String(enc.encode(`latin${i}`)));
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

    const safeSl = tok.buildShortlist('zh-Hans', [srcLatinId])!;
    const tightSl = buildTargetShortlist(tok.shortlistIndex!, 'zh-Hans', [srcLatinId], {
      cjkMode: 'tight',
      cjkCap: 700,
    })!;
    expect(tightSl.length).toBeLessThan(safeSl.length);
    expect(tightSl.length).toBeLessThanOrEqual(701); // 700 base+CJK + 1 dynamic source token
    // Single-char Han, byte fallback (id=0), and dynamic source token are preserved
    expect(Array.from(tightSl)).toContain(0);
    expect(Array.from(tightSl)).toContain(singleHan[0]);
    expect(Array.from(tightSl)).toContain(singleHan[299]);
    expect(Array.from(tightSl)).toContain(srcLatinId);
    // Earliest multi-char Han preserved, tail multi-char Han pruned
    expect(Array.from(tightSl)).toContain(multiHan[0]);
    expect(Array.from(tightSl)).not.toContain(multiHan[599]);

    // Length-sorted wave bucketing splits short (2 tok) and long (50 tok) items so short items do not pad with stragglers
    const roleSuffixLen = tok.encodeTranslationPrompt('en', 'fr', '').suffixIds.length;
    const waveBatchSizes: number[] = [];
    const waveMaxLens: number[] = [];
    const session: any = {
      provider: 'cpu',
      runtime: 'native-llm',
      async translate(req: { suffixIds: Int32Array }) {
        waveBatchSizes.push(1);
        waveMaxLens.push(req.suffixIds.length);
        return req.suffixIds.slice(0, req.suffixIds.length - roleSuffixLen);
      },
      async translateBatch(req: { items: Array<{ suffixIds: Int32Array }> }) {
        waveBatchSizes.push(req.items.length);
        waveMaxLens.push(Math.max(...req.items.map(it => it.suffixIds.length)));
        return req.items.map(it => it.suffixIds.slice(0, it.suffixIds.length - roleSuffixLen));
      },
      async close() {},
    };
    const eng = new HyMt3EngineImpl(
      {
        directory: TEST_TMP_ROOT,
        identity: 'phase5-wave-bucket',
        variant: '1.8b',
        modelPath: path.join(TEST_TMP_ROOT, 'model.onnx'),
        onnxPath: path.join(TEST_TMP_ROOT, 'model.onnx'),
        externalDataPath: path.join(TEST_TMP_ROOT, 'model.onnx.data'),
        tokenizerPath: path.join(TEST_TMP_ROOT, 'tokenizer.json'),
        manifestPath: path.join(TEST_TMP_ROOT, 'manifest.json'),
        customOps: true,
        config: {
          arch: 'hunyuan-dense',
          modelType: 'hunyuan_v1_dense',
          vocabSize: tokens.length,
          hiddenSize: 256,
          intermediateSize: 256,
          numHiddenLayers: 2,
          numAttentionHeads: 2,
          numKeyValueHeads: 2,
          headDim: 128,
          rmsNormEps: 1e-5,
          ropeTheta: 11158840,
          maxPositionEmbeddings: 2048,
          tieWordEmbeddings: true,
          bosTokenId: vocab.bosId,
          eosTokenId: vocab.eosId,
          stopTokenIds: [vocab.eosId],
          numExperts: 0,
          numExpertsPerTok: 0,
          moeIntermediateSize: 0,
          sharedExpertIntermediateSize: 0,
          firstMoeLayer: 2,
          routerScalingFactor: 1.0,
          numSharedExperts: 0,
        },
        manifest: {
          schema: 1,
          identity: 'phase5-wave-bucket',
          variant: '1.8b',
          arch: 'hunyuan-dense',
          config: {} as any,
          customOps: true,
          hasGpuOnnx: false,
          files: [],
          tensors: {},
        },
      },
      tok,
      session,
      {
        provider: 'cpu',
        runtime: 'native-llm',
        cpuThreads: 0,
        variant: '1.8b',
        modelType: 'hunyuan_v1_dense',
        modelPath: path.join(TEST_TMP_ROOT, 'model.onnx'),
        memLimitMb: 0,
        customOps: true,
        numLayers: 2,
        vocabSize: tokens.length,
      }
    );
    try {
      const shortTxt = 'Hello';
      const longTxt = Array.from({ length: 45 }, () => 'Hello').join(' ');
      const out = await eng.translateBatchAsync('en', 'fr', [longTxt, shortTxt, longTxt, shortTxt]);
      expect(out).toEqual([longTxt, shortTxt, longTxt, shortTxt]);
      expect(waveBatchSizes).toEqual([2, 2]);
      expect(waveMaxLens[0]).toBeLessThan(waveMaxLens[1]);
    } finally {
      await eng.destroy();
    }
  });

  test('Algo-Quant: mixed Q2/Q3/Q4 export w/ float16 scales, lexical shortlist, and 1.8B->30B token cascade', async () => {
    const outDir = path.join(TEST_TMP_ROOT, 'mixed-export-synth');
    await fs.rm(outDir, { recursive: true, force: true });
    await fs.mkdir(outDir, { recursive: true });
    const ggufPath = path.join(TEST_TMP_ROOT, 'mixed-synth.gguf');
    const vocab = buildMiniBpeVocab();
    const V = vocab.tokens.length;
    const H = 64;
    const inter = 64;
    const L = 6;
    const kvs: SyntheticKv[] = [
      { key: 'general.architecture', type: GgufValueType.STRING, value: 'hunyuan-dense' },
      { key: 'hunyuan-dense.embedding_length', type: GgufValueType.UINT32, value: H },
      { key: 'hunyuan-dense.block_count', type: GgufValueType.UINT32, value: L },
      { key: 'hunyuan-dense.attention.head_count', type: GgufValueType.UINT32, value: 1 },
      { key: 'hunyuan-dense.attention.head_count_kv', type: GgufValueType.UINT32, value: 1 },
      { key: 'hunyuan-dense.attention.key_length', type: GgufValueType.UINT32, value: 64 },
      { key: 'hunyuan-dense.feed_forward_length', type: GgufValueType.UINT32, value: inter },
      { key: 'tokenizer.ggml.tokens', type: GgufValueType.ARRAY, value: { elemType: GgufValueType.STRING, items: vocab.tokens } },
      { key: 'tokenizer.ggml.token_type', type: GgufValueType.ARRAY, value: { elemType: GgufValueType.INT32, items: vocab.tokenTypes } },
      { key: 'tokenizer.ggml.merges', type: GgufValueType.ARRAY, value: { elemType: GgufValueType.STRING, items: vocab.merges } },
    ];
    const tensors: SyntheticTensor[] = [
      { name: 'token_embd.weight', dims: [H, V], type: GgmlType.F16, data: makeMatrixRows(V, H, encodeF16Row, () => 0.01) },
      { name: 'output_norm.weight', dims: [H], type: GgmlType.F32, data: makeMatrixRows(1, H, encodeF32Row, () => 1) },
    ];
    for (let l = 0; l < L; l++) {
      tensors.push(
        { name: `blk.${l}.attn_norm.weight`, dims: [H], type: GgmlType.F32, data: makeMatrixRows(1, H, encodeF32Row, () => 1) },
        { name: `blk.${l}.attn_q.weight`, dims: [H, 64], type: GgmlType.F16, data: makeMatrixRows(64, H, encodeF16Row, (r, c) => ((r + c + l) % 7) * 0.01) },
        { name: `blk.${l}.attn_k.weight`, dims: [H, 64], type: GgmlType.F16, data: makeMatrixRows(64, H, encodeF16Row, () => 0.01) },
        { name: `blk.${l}.attn_v.weight`, dims: [H, 64], type: GgmlType.F16, data: makeMatrixRows(64, H, encodeF16Row, () => 0.01) },
        { name: `blk.${l}.attn_output.weight`, dims: [64, H], type: GgmlType.F16, data: makeMatrixRows(H, 64, encodeF16Row, (r, c) => ((r + c + l) % 5) * 0.02) },
        { name: `blk.${l}.ffn_norm.weight`, dims: [H], type: GgmlType.F32, data: makeMatrixRows(1, H, encodeF32Row, () => 1) },
        { name: `blk.${l}.ffn_gate.weight`, dims: [H, inter], type: GgmlType.F16, data: makeMatrixRows(inter, H, encodeF16Row, (r, c) => ((r * 3 + c + l) % 9) * 0.01) },
        { name: `blk.${l}.ffn_up.weight`, dims: [H, inter], type: GgmlType.F16, data: makeMatrixRows(inter, H, encodeF16Row, () => 0.01) },
        { name: `blk.${l}.ffn_down.weight`, dims: [inter, H], type: GgmlType.F16, data: makeMatrixRows(H, inter, encodeF16Row, (r, c) => ((r + c * 2 + l) % 11) * 0.02) }
      );
    }
    await fs.writeFile(ggufPath, buildSyntheticGgufBuffer(kvs, tensors));
    const gguf = await GgufReader.open(ggufPath);
    try {
      const onnxPath = path.join(outDir, 'model.onnx');
      const dataPath = path.join(outDir, 'model.onnx.data');
      const res = await convertGgufToOnnx(gguf, {
        onnxPath,
        externalDataPath: dataPath,
        quantMode: 'mixed',
        fp16Scales: true,
        customOps: true,
      });
      expect(res.gpuOnnxBytes).toBeUndefined();
      // Layer 0 stays Q4; middle layers use Q3/Q4 (all attn=Q4) with float16 scales while emb/lm_head keep float32
      expect(res.tensors.l0_qkv_q4.bits).toBe(4);
      expect(res.tensors.l0_qkv_q4.qformat).toBe('q4_b64');
      expect(res.tensors.l0_qkv_scales.dtype).toBe('float16');
      expect(res.tensors.l3_qkv_q4.bits).toBe(4);
      expect(res.tensors.l3_gu_q4.bits === 3 || res.tensors.l3_gu_q4.bits === 4).toBe(true);
      expect(res.tensors.l3_gu_q4.qformat).toBe(res.tensors.l3_gu_q4.bits === 4 ? 'q4_b64' : 'q3_b64');
      expect([1, 2, 3, 4].some(l => res.tensors[`l${l}_gu_q4`].bits === 3)).toBe(true);
      expect(res.tensors.l3_gu_scales.dtype).toBe('float16');
      expect(res.tensors.emb_scales.dtype).toBe('float32');
      expect(res.tensors.lm_head_scales.dtype).toBe('float32');

      // Dense compact: Q4+Q2 (zero slow Q3; attn & down stay Q4, inner middle gu uses Q2)
      const resCompact = await convertGgufToOnnx(gguf, {
        onnxPath: path.join(outDir, 'compact.onnx'),
        externalDataPath: path.join(outDir, 'compact.onnx.data'),
        quantMode: 'compact',
        fp16Scales: true,
        customOps: true,
      });
      const layerBits = Object.entries(resCompact.tensors)
        .filter(([k]) => /^l\d+_(qkv|o|gu|d)_q4$/.test(k))
        .map(([, v]) => v.bits);
      expect(layerBits.includes(2)).toBe(true);
      expect(layerBits.includes(3)).toBe(false);
      expect(resCompact.tensors.l2_qkv_q4.bits).toBe(4);
      expect(resCompact.tensors.l2_d_q4.bits).toBe(4);

      // Q2_G16 export: 20B/blk [16B lo2 + 4B int8_t sub[-63..63]] + float16 super-scale
      const resG16 = await convertGgufToOnnx(gguf, {
        onnxPath: path.join(outDir, 'g16.onnx'),
        externalDataPath: path.join(outDir, 'g16.onnx.data'),
        quantMode: 'g16',
        fp16Scales: true,
        customOps: true,
      });
      expect(resG16.tensors.l0_gu_q4.bits).toBe(4);
      const g16GuCount = [2, 3].filter(l => resG16.tensors[`l${l}_gu_q4`].qformat === 'q2_g16').length;
      expect(g16GuCount).toBeGreaterThanOrEqual(1);
      const g16SampleL = [2, 3].find(l => resG16.tensors[`l${l}_gu_q4`].qformat === 'q2_g16')!;
      expect(resG16.tensors[`l${g16SampleL}_gu_q4`].bits).toBe(2);
      expect(resG16.tensors[`l${g16SampleL}_gu_q4`].dims.at(-1)).toBe(20);
      expect(resG16.tensors[`l${g16SampleL}_gu_scales`].dtype).toBe('float16');
      expect(resG16.tensors[`l${g16SampleL}_d_q4`].bits).toBe(4);
    } finally {
      await gguf.close();
    }

    // Lexical shortlist drops lowercase English noise, keeps acronyms/digits, and injects extraTargetIds
    const tokVocab = buildMiniBpeVocab();
    const enc = new TextEncoder();
    const tokens = [...tokVocab.tokens];
    const tokenTypes = [...tokVocab.tokenTypes];
    const extraWords = ['the', 'apple', 'NASA', '2026', '你', '好', 'あ', '한', '你好世界'];
    for (const w of extraWords) {
      tokens.push(bytesToGpt2String(enc.encode(w)));
      tokenTypes.push(1);
    }
    const tok = new HyMt3Tokenizer({
      version: 1,
      preTokenizer: 'hunyuan-dense',
      tokens,
      tokenTypes,
      merges: tokVocab.merges,
      bosTokenId: tokVocab.bosId,
      eosTokenId: tokVocab.eosId,
      stopTokenIds: [tokVocab.eosId],
      arch: 'hunyuan-dense',
    });
    const sl = tok.buildDynamicShortlist({
      toLang: 'zh-Hans',
      sourceIds: Int32Array.of(...tok.encodePlain('the'), ...tok.encodePlain('NASA'), ...tok.encodePlain('2026')),
      draftTexts: ['你好'],
      shortlistMode: 'lexical',
      maxFraction: 0.99,
    })!;
    expect(sl).not.toBeNull();
    const slSet = new Set(Array.from(sl));
    expect(slSet.has(tok.encodePlain('NASA')[0])).toBe(true);
    expect(slSet.has(tok.encodePlain('2026')[0])).toBe(true);
    expect(slSet.has(tok.encodePlain('the')[0])).toBe(false);
    expect(slSet.has(tok.encodePlain('你')[0])).toBe(true);
    const slZeroMulti = tok.buildShortlist('zh-Hans', tok.encodePlain('the'), {
      cjkMode: 'lexical',
      lexicalMultiHanLimit: 0,
      maxFraction: 0.99,
    })!;
    expect(slZeroMulti.includes(tok.encodePlain('你好世界')[0])).toBe(false);

    // 1.8B -> 30B cascade forwards direct tokenIds < 120000 and fast-accepts high-confidence items
    const capturedDraftIds: Int32Array[] = [];
    const capturedCascadeReqs: any[] = [];
    const mockTargetSession: any = {
      provider: 'cpu',
      runtime: 'native-llm',
      async translate(req: any) {
        capturedCascadeReqs.push(req);
        if (req.draftIds) capturedDraftIds.push(req.draftIds);
        return Int32Array.of(tok.encodePlain('你')[0]);
      },
      async translateBatch(req: any) {
        capturedCascadeReqs.push(req);
        for (const it of req.items) {
          if (it.draftIds) capturedDraftIds.push(it.draftIds);
        }
        return req.items.map(() => Int32Array.of(tok.encodePlain('你')[0]));
      },
      async close() {},
    };
    const cascadeEng = new HyMt3EngineImpl(
      {
        directory: TEST_TMP_ROOT,
        identity: 'cascade-test',
        variant: '30b-a3b',
        modelPath: path.join(TEST_TMP_ROOT, 'model.onnx'),
        onnxPath: path.join(TEST_TMP_ROOT, 'model.onnx'),
        externalDataPath: path.join(TEST_TMP_ROOT, 'model.onnx.data'),
        tokenizerPath: path.join(TEST_TMP_ROOT, 'tokenizer.json'),
        manifestPath: path.join(TEST_TMP_ROOT, 'manifest.json'),
        customOps: true,
        config: {
          arch: 'hunyuan-moe',
          modelType: 'hy_v3',
          vocabSize: tokens.length,
          hiddenSize: 256,
          intermediateSize: 256,
          numHiddenLayers: 2,
          numAttentionHeads: 2,
          numKeyValueHeads: 2,
          headDim: 128,
          rmsNormEps: 1e-5,
          ropeTheta: 11158840,
          maxPositionEmbeddings: 2048,
          tieWordEmbeddings: true,
          bosTokenId: vocab.bosId,
          eosTokenId: vocab.eosId,
          stopTokenIds: [vocab.eosId],
          numExperts: 4,
          numExpertsPerTok: 2,
          moeIntermediateSize: 128,
          sharedExpertIntermediateSize: 256,
          firstMoeLayer: 0,
          routerScalingFactor: 1.0,
          numSharedExperts: 1,
        },
        manifest: {
          schema: 1,
          identity: 'cascade-test',
          variant: '30b-a3b',
          arch: 'hunyuan-moe',
          config: {} as any,
          customOps: true,
          hasGpuOnnx: false,
          files: [],
          tensors: {},
        },
      },
      tok,
      mockTargetSession,
      {
        provider: 'cpu',
        runtime: 'native-llm',
        cpuThreads: 0,
        variant: '30b-a3b',
        modelType: 'hy_v3',
        modelPath: path.join(TEST_TMP_ROOT, 'model.onnx'),
        memLimitMb: 0,
        customOps: true,
        numLayers: 2,
        vocabSize: tokens.length,
      },
      undefined,
      undefined,
      undefined,
      {
        cascadeConfidenceThreshold: 0.92,
        draftTokenIdsBatchProvider: async (_from, _to, texts) =>
          texts.map(t =>
            t === 'easy'
              ? { tokenIds: Int32Array.of(tok.encodePlain('好')[0]), text: '好', minMaxProb: 0.96, meanMaxProb: 0.98 }
              : { tokenIds: Int32Array.of(tok.encodePlain('好')[0]), text: '好', minMaxProb: 0.65, meanMaxProb: 0.80 }
          ),
      }
    );
    try {
      const res = await cascadeEng.translateBatchAsync('en', 'zh-Hans', ['easy', 'hard']);
      expect(res).toEqual(['好', '你']);
      expect(capturedDraftIds).toHaveLength(1);
      expect(Array.from(capturedDraftIds[0])).toEqual([tok.encodePlain('好')[0]]);
      expect(capturedCascadeReqs[0].specDraftLen).toBe(48);
      expect(capturedCascadeReqs[0].specJudgeMargin).toBeCloseTo(1.0, 6);
    } finally {
      await cascadeEng.destroy();
    }

    // Selective Bergamot fast-path (ko->en, fr->en), CJK draft norm, Q2_G16 quant helper & cascade discovery
    expect(shouldUseBergamotFastPath({ fromLang: 'zh-Hans', toLang: 'en', content: '今天的天气真好。' }, 'The weather is great today.')).toBe(false);
    expect(shouldUseBergamotFastPath({ fromLang: 'ko', toLang: 'en', content: '오늘 날씨가 참 좋습니다.' }, 'The weather is really nice today.')).toBe(true);
    expect(shouldUseBergamotFastPath({ fromLang: 'fr', toLang: 'en', content: 'Le temps est beau.' }, 'The weather is nice.')).toBe(true);
    expect(shouldUseBergamotFastPath({ fromLang: 'de', toLang: 'en', content: 'Das Wetter ist heute gut.' }, 'The weather is good today.')).toBe(false);
    expect(shouldUseBergamotFastPath({ fromLang: 'en', toLang: 'zh-Hans', content: 'The weather is great.' }, '天气很好。')).toBe(false);
    expect(shouldUseBergamotFastPath({ fromLang: 'fr', toLang: 'de', content: 'Le temps est beau.' }, 'Das Wetter ist schoen.')).toBe(false);
    expect(shouldUseBergamotFastPath({ fromLang: 'ko', toLang: 'en', content: '2026년에 출시되었습니다.' }, 'Released in 2026.')).toBe(false);
    expect(shouldUseBergamotFastPath({ fromLang: 'fr', toLang: 'en', content: 'Le temps est beau.', glossary: { temps: 'weather' } }, 'The weather is nice.')).toBe(false);
    expect(normalizeBergamotCjkDraft('你 好, 世界. 圆周率是 3.14!', 'zh-Hans')).toBe('你好，世界。圆周率是 3.14！');
    expect(normalizeBergamotCjkDraft('Hello, world.', 'en')).toBe('Hello, world.');

    const g16Row = new Float32Array(64);
    for (let i = 0; i < 64; i++) g16Row[i] = (i < 16 ? 2.5 : -0.4) * Math.sin(i + 1);
    const g16Q = new Uint8Array(20);
    const g16S = new Uint16Array(1);
    quantizeRowBlock64Q2G16(g16Row, 64, g16Q, 0, g16S, 0);
    expect(fp16ToFloat32(g16S[0])).toBeGreaterThan(0);
    for (let g = 0; g < 4; g++) {
      const sSigned = (g16Q[16 + g] << 24) >> 24;
      expect(Math.abs(sSigned)).toBeLessThanOrEqual(63);
    }

    const cascDir = path.join(outDir, 'cascade-discovery');
    await fs.mkdir(path.join(cascDir, 'hy-mt3-1.8b-q2g16'), { recursive: true });
    await fs.writeFile(path.join(cascDir, 'hy-mt3-1.8b-q2g16', 'manifest.json'), '{}');
    expect(discoverCascadeDraftSpec(resolveHyMt3Variant('30b-a3b', cascDir), cascDir)).toBe('1.8b-q2g16');
    await fs.mkdir(path.join(cascDir, 'hy-mt3-1.8b'), { recursive: true });
    await fs.writeFile(path.join(cascDir, 'hy-mt3-1.8b', 'manifest.json'), '{}');
    expect(discoverCascadeDraftSpec(resolveHyMt3Variant('30b-a3b', cascDir), cascDir)).toBe('1.8b');
    await fs.mkdir(path.join(cascDir, 'hy-mt3-1.8b-mixed'), { recursive: true });
    await fs.writeFile(path.join(cascDir, 'hy-mt3-1.8b-mixed', 'manifest.json'), '{}');
    expect(discoverCascadeDraftSpec(resolveHyMt3Variant('30b-a3b', cascDir), cascDir)).toBe('1.8b-mixed');
    expect(discoverCascadeDraftSpec(resolveHyMt3Variant('30b-a3b', cascDir), cascDir, false)).toBeUndefined();

    // Invariant prefix-split shortlist ordering across >8192 vocabs: prefix [0 .. ((len-256)&~2047)-1] stays identical across dynamic inputs
    const bigTokens = [...tokens];
    for (let i = 0; i < 9000; i++) {
      bigTokens.push(String.fromCodePoint(0x4e00 + i));
    }
    for (let i = 0; i < 8000; i++) {
      bigTokens.push(`w${i}`);
    }
    const bigTok = new HyMt3Tokenizer({
      tokens: bigTokens,
      tokenTypes: new Array(bigTokens.length).fill(1),
      preTokenizer: 'default',
      bosTokenId: vocab.bosId,
      eosTokenId: vocab.eosId,
      stopTokenIds: [vocab.eosId],
      arch: 'hunyuan-dense',
      templateKind: '1.8b',
      merges: [],
    });
    const bigSrc1 = Int32Array.of(bigTokens.indexOf('w2500'));
    const bigSrc2 = Int32Array.of(bigTokens.indexOf('w2600'));
    const dyn1 = bigTok.buildDynamicShortlist({ toLang: 'zh-Hans', sourceTexts: ['w2500'], sourceIds: bigSrc1 })!;
    const dyn2 = bigTok.buildDynamicShortlist({ toLang: 'zh-Hans', sourceTexts: ['w2600'], sourceIds: bigSrc2 })!;
    const splitLen = (dyn1.length - 256) & ~2047;
    expect(dyn1.length).toBeGreaterThan(8192);
    expect(splitLen).toBeGreaterThanOrEqual(4096);
    expect(Array.from(dyn1.slice(0, splitLen))).toEqual(Array.from(dyn2.slice(0, splitLen)));
    expect(Array.from(dyn1.slice(splitLen))).toContain(bigSrc1[0]);
    expect(Array.from(dyn2.slice(splitLen))).toContain(bigSrc2[0]);

    expect(resolveHyMt3Variant('30b-q2')).toMatchObject({ variant: '30b-q2', packageDirName: 'hy-mt3-30b-a3b-q2', defaultExpertBits: 2 });
    expect(resolveHyMt3Variant('1.8b-q2g16')).toMatchObject({ variant: '1.8b-q2g16', packageDirName: 'hy-mt3-1.8b-q2g16', defaultExpertBits: 4 });
    expect(resolveHyMt3Variant('30b-q2g16')).toMatchObject({ variant: '30b-q2g16', packageDirName: 'hy-mt3-30b-a3b-q2g16', defaultExpertBits: 2 });
    expect(resolveExportSource('30b-a3b-q2g16')).toMatchObject({ variant: '30b-q2g16', filename: 'Hy-MT3-30B-A3B-IQ2.gguf', defaultExpertBits: 2, defaultQ2Group16: true });

    // Wave 6: safe mode skips preloadLexBridge/buildDynamicShortlist; B>=12 mixed-draft <50% caps specDraftLen to 8
    const origPreload = tok.preloadLexBridge.bind(tok);
    const origDyn = tok.buildDynamicShortlist.bind(tok);
    let preloadCalls = 0;
    let dynCalls = 0;
    (tok as any).preloadLexBridge = async (...args: [string, string]) => {
      preloadCalls++;
      return origPreload(...args);
    };
    (tok as any).buildDynamicShortlist = (params: any) => {
      dynCalls++;
      return origDyn(params);
    };
    const w6Reqs: any[] = [];
    const w6Session: any = {
      provider: 'cpu',
      runtime: 'native-llm',
      async translate(req: any) {
        w6Reqs.push(req);
        return Int32Array.of(tok.encodePlain('你')[0]);
      },
      async translateBatch(req: any) {
        w6Reqs.push(req);
        return req.items.map(() => Int32Array.of(tok.encodePlain('你')[0]));
      },
      async close() {},
    };
    const w6Eng = new HyMt3EngineImpl(
      {
        directory: TEST_TMP_ROOT,
        identity: 'w6-test',
        variant: '1.8b',
        modelPath: path.join(TEST_TMP_ROOT, 'model.onnx'),
        onnxPath: path.join(TEST_TMP_ROOT, 'model.onnx'),
        externalDataPath: path.join(TEST_TMP_ROOT, 'model.onnx.data'),
        tokenizerPath: path.join(TEST_TMP_ROOT, 'tokenizer.json'),
        manifestPath: path.join(TEST_TMP_ROOT, 'manifest.json'),
        customOps: true,
        config: {
          arch: 'hunyuan-dense',
          modelType: 'hunyuan_v1_dense',
          vocabSize: tokens.length,
          hiddenSize: 256,
          intermediateSize: 256,
          numHiddenLayers: 2,
          numAttentionHeads: 2,
          numKeyValueHeads: 2,
          headDim: 128,
          rmsNormEps: 1e-5,
          ropeTheta: 11158840,
          maxPositionEmbeddings: 2048,
          tieWordEmbeddings: true,
          bosTokenId: vocab.bosId,
          eosTokenId: vocab.eosId,
          stopTokenIds: [vocab.eosId],
          numExperts: 0,
          numExpertsPerTok: 0,
          moeIntermediateSize: 0,
          sharedExpertIntermediateSize: 0,
          firstMoeLayer: 2,
          routerScalingFactor: 1,
          numSharedExperts: 0,
        },
        manifest: {
          schema: 1,
          identity: 'w6-test',
          variant: '1.8b',
          arch: 'hunyuan-dense',
          config: {} as any,
          customOps: true,
          hasGpuOnnx: false,
          files: [],
          tensors: {},
        },
      },
      tok,
      w6Session,
      {
        provider: 'cpu',
        runtime: 'native-llm',
        cpuThreads: 0,
        variant: '1.8b',
        modelType: 'hunyuan_v1_dense',
        modelPath: path.join(TEST_TMP_ROOT, 'model.onnx'),
        memLimitMb: 0,
        customOps: true,
        numLayers: 2,
        vocabSize: tokens.length,
      },
      undefined,
      async (_from, _to, texts) => texts.map(t => (t.startsWith('withDraft') ? '好' : undefined))
    );
    try {
      await w6Eng.translateBatchAsync('en', 'zh-Hans', Array.from({ length: 12 }, (_, i) => (i < 4 ? `withDraft-${i}` : `noDraft-${i}`)));
      expect(preloadCalls).toBe(0);
      expect(dynCalls).toBe(0);
      expect(w6Reqs[0].specDraftLen).toBe(8);
      await w6Eng.translateBatchAsync('en', 'zh-Hans', Array.from({ length: 12 }, (_, i) => (i < 6 ? `withDraft-${i}` : `noDraft-${i}`)));
      expect(preloadCalls).toBe(0);
      expect(dynCalls).toBe(0);
      expect(w6Reqs[1].specDraftLen).toBe(32);
    } finally {
      await w6Eng.destroy();
    }

    // Standalone Korean without loaded .lex falls back to 'safe' shortlist (no lexical truncation);
    // loaded .lex uses 'lexical' on dense 1.8B and 'safe' on 30B MoE; cascade appends missing draftIds to tail.
    const origPreloadKo = tok.preloadLexBridge.bind(tok);
    const origDynKo = tok.buildDynamicShortlist.bind(tok);
    const origHasLex = tok.hasLexBridge.bind(tok);
    let dynKoCalls = 0;
    let fakeLexLoaded = false;
    (tok as any).preloadLexBridge = async () => false;
    (tok as any).hasLexBridge = () => fakeLexLoaded;
    (tok as any).buildDynamicShortlist = (params: any) => {
      dynKoCalls++;
      return origDynKo(params);
    };
    const koReqs: any[] = [];
    const koSession: any = {
      provider: 'cpu',
      runtime: 'native-llm',
      async translate(req: any) {
        koReqs.push(req);
        return Int32Array.of(tok.encodePlain('가')[0] ?? vocab.eosId);
      },
      async translateBatch(req: any) {
        koReqs.push(req);
        return req.items.map(() => Int32Array.of(tok.encodePlain('가')[0] ?? vocab.eosId));
      },
      async close() {},
    };
    const makeKoEng = (
      arch: 'hunyuan-dense' | 'hunyuan-moe',
      extraDraft?: Int32Array | null,
      customTok: HyMt3Tokenizer = tok
    ) =>
      new HyMt3EngineImpl(
        {
          directory: TEST_TMP_ROOT,
          identity: `ko-${arch}`,
          variant: arch === 'hunyuan-moe' ? '30b-a3b' : '1.8b',
          modelPath: path.join(TEST_TMP_ROOT, 'model.onnx'),
          onnxPath: path.join(TEST_TMP_ROOT, 'model.onnx'),
          externalDataPath: path.join(TEST_TMP_ROOT, 'model.onnx.data'),
          tokenizerPath: path.join(TEST_TMP_ROOT, 'tokenizer.json'),
          manifestPath: path.join(TEST_TMP_ROOT, 'manifest.json'),
          customOps: true,
          config: {
            arch,
            modelType: arch === 'hunyuan-moe' ? 'hy_v3' : 'hunyuan_v1_dense',
            vocabSize: customTok.vocabSize,
            hiddenSize: 256,
            intermediateSize: 256,
            numHiddenLayers: 2,
            numAttentionHeads: 2,
            numKeyValueHeads: 2,
            headDim: 128,
            rmsNormEps: 1e-5,
            ropeTheta: 11158840,
            maxPositionEmbeddings: 2048,
            tieWordEmbeddings: true,
            bosTokenId: customTok.bosTokenId,
            eosTokenId: customTok.eosTokenId,
            stopTokenIds: [customTok.eosTokenId],
            numExperts: arch === 'hunyuan-moe' ? 4 : 0,
            numExpertsPerTok: arch === 'hunyuan-moe' ? 2 : 0,
            moeIntermediateSize: arch === 'hunyuan-moe' ? 128 : 0,
            sharedExpertIntermediateSize: arch === 'hunyuan-moe' ? 256 : 0,
            firstMoeLayer: arch === 'hunyuan-moe' ? 0 : 2,
            routerScalingFactor: 1,
            numSharedExperts: arch === 'hunyuan-moe' ? 1 : 0,
          },
          manifest: {
            schema: 1,
            identity: `ko-${arch}`,
            variant: arch === 'hunyuan-moe' ? '30b-a3b' : '1.8b',
            arch,
            config: {} as any,
            customOps: true,
            hasGpuOnnx: false,
            files: [],
            tensors: {},
          },
        },
        customTok,
        koSession,
        {
          provider: 'cpu',
          runtime: 'native-llm',
          cpuThreads: 0,
          variant: arch === 'hunyuan-moe' ? '30b-a3b' : '1.8b',
          modelType: arch === 'hunyuan-moe' ? 'hy_v3' : 'hunyuan_v1_dense',
          modelPath: path.join(TEST_TMP_ROOT, 'model.onnx'),
          memLimitMb: 0,
          customOps: true,
          numLayers: 2,
          vocabSize: customTok.vocabSize,
        },
        undefined,
        undefined,
        undefined,
        extraDraft !== undefined
          ? {
              draftTokenIdsBatchProvider: async () => [{ tokenIds: extraDraft, text: 'fallback', minMaxProb: 0.2, meanMaxProb: 0.4 }],
            }
          : undefined
      );

    const savedSl = process.env.MTRAN_LLM_CJK_SHORTLIST;
    delete process.env.MTRAN_LLM_CJK_SHORTLIST;
    try {
      // Without .lex bridge -> buildDynamicShortlist returns 'safe' directly, and engine skips dynKoCalls.
      expect(tok.buildDynamicShortlist({ fromLang: 'en', toLang: 'ko', sourceTexts: ['hello'], sourceIds: tok.encodePlain('hello') })).toEqual(
        tok.buildShortlist('ko', tok.encodePlain('hello'))
      );

      dynKoCalls = 0;
      const denseNoLex = makeKoEng('hunyuan-dense');
      await denseNoLex.translateAsync('en', 'ko', 'hello');
      expect(dynKoCalls).toBe(0);
      await denseNoLex.destroy();

      fakeLexLoaded = true;
      const denseWithLex = makeKoEng('hunyuan-dense');
      await denseWithLex.translateAsync('en', 'ko', 'hello');
      expect(dynKoCalls).toBe(1);
      await denseWithLex.destroy();

      const moeWithLex = makeKoEng('hunyuan-moe');
      await moeWithLex.translateAsync('en', 'ko', 'hello');
      expect(dynKoCalls).toBe(1);
      await moeWithLex.destroy();

      // Missing cascade draftIds must be appended to shortlist tail while keeping invariant prefix intact.
      fakeLexLoaded = false;
      const absentId = bigTokens.indexOf('w2600');
      const baseSl = bigTok.buildShortlist('zh-Hans', bigTok.encodePlain('hello'))!;
      expect(Array.from(baseSl)).not.toContain(absentId);
      const cascShortlistEng = makeKoEng('hunyuan-moe', Int32Array.of(absentId), bigTok);
      await cascShortlistEng.translateAsync('en', 'zh-Hans', 'hello');
      const sentSl = koReqs.at(-1).shortlistIds as Int32Array;
      expect(sentSl.length).toBe(baseSl.length + 1);
      expect(Array.from(sentSl.slice(0, splitLen))).toEqual(Array.from(baseSl.slice(0, splitLen)));
      expect(sentSl[sentSl.length - 1]).toBe(absentId);
      await cascShortlistEng.destroy();
    } finally {
      if (savedSl !== undefined) process.env.MTRAN_LLM_CJK_SHORTLIST = savedSl;
      (tok as any).preloadLexBridge = origPreloadKo;
      (tok as any).buildDynamicShortlist = origDynKo;
      (tok as any).hasLexBridge = origHasLex;
    }
  });

  test('GpuWorkerClient.translateBatchWithStats sets flag 32 and parses minMaxProbs/meanMaxProbs', async () => {
    const mockWorkerPath = path.join(TEST_TMP_ROOT, 'mock-gpu-stats-worker.mjs');
    const runnerPath = path.join(TEST_TMP_ROOT, 'mock-gpu-stats-worker.sh');
    await fs.writeFile(
      mockWorkerPath,
      `
const chunks = [];
let buf = Buffer.alloc(0);
const readExact = (n) => new Promise((resolve) => {
  const tryRead = () => {
    if (buf.length >= n) {
      const out = buf.subarray(0, n);
      buf = buf.subarray(n);
      resolve(out);
    } else {
      waiters.push(tryRead);
    }
  };
  tryRead();
});
const waiters = [];
process.stdin.on('data', (d) => {
  buf = Buffer.concat([buf, d]);
  while (waiters.length) {
    const fn = waiters.shift();
    fn();
  }
});
const writeStartup = (msg) => {
  const mb = Buffer.from(msg, 'utf8');
  const h = Buffer.alloc(8);
  h.writeUInt32LE(0, 0);
  h.writeUInt32LE(mb.length, 4);
  process.stdout.write(Buffer.concat([h, mb]));
};
const readU32 = async () => (await readExact(4)).readUInt32LE(0);
const readVec = async () => {
  const n = await readU32();
  if (n > 0) await readExact(n * 4);
};
writeStartup('MockGPU');
while (true) {
  const cmd = await readU32();
  if (cmd === 2) break;
  const bs = await readU32();
  await readVec(); await readVec(); await readVec();
  await readExact(8); // eos + rep
  const flags = await readU32();
  const hasMeta = (flags & 8) !== 0;
  for (let i = 0; i < bs; i++) {
    await readVec(); await readVec(); await readExact(4);
    if (hasMeta) { await readVec(); await readVec(); }
  }
  if (flags & 2) await readExact(16);
  if (flags & 16) await readExact(12);
  const wantStats = (flags & 32) !== 0;
  const out = [];
  const hdr = Buffer.alloc(8);
  hdr.writeUInt32LE(0, 0);
  hdr.writeUInt32LE(bs, 4);
  out.push(hdr);
  for (let i = 0; i < bs; i++) {
    const ib = Buffer.alloc(12);
    ib.writeUInt32LE(2, 0);
    ib.writeInt32LE(10 + i, 4);
    ib.writeInt32LE(20 + i, 8);
    out.push(ib);
  }
  const trailer = Buffer.alloc(20);
  trailer.writeUInt32LE(0, 0);
  trailer.writeUInt32LE(3, 4);
  trailer.writeUInt32LE(1, 8);
  trailer.writeFloatLE(1.5, 12);
  trailer.writeFloatLE(2.5, 16);
  out.push(trailer);
  if (wantStats) {
    const sb = Buffer.alloc(bs * 8);
    for (let i = 0; i < bs; i++) {
      sb.writeFloatLE(0.25 + i * 0.5, i * 8);
      sb.writeFloatLE(0.5 + i * 0.25, i * 8 + 4);
    }
    out.push(sb);
  }
  process.stdout.write(Buffer.concat(out));
}
`,
      'utf8'
    );
    await fs.writeFile(runnerPath, `#!/bin/sh\nexec "${process.execPath}" "${mockWorkerPath}" "$@"\n`, 'utf8');
    await fs.chmod(runnerPath, 0o755);

    const client = await GpuWorkerClient.spawn(runnerPath, 'cuda', TEST_TMP_ROOT);
    try {
      expect(client.deviceName).toBe('MockGPU');
      const withStats = await client.translateBatchWithStats({
        eosTokenId: 2,
        items: [
          { suffixIds: Int32Array.of(1, 2), maxNewTokens: 4 },
          { suffixIds: Int32Array.of(3, 4), maxNewTokens: 4 },
        ],
      });
      expect(withStats.tokens.map(t => Array.from(t))).toEqual([
        [10, 20],
        [11, 21],
      ]);
      expect(withStats.itemMinMaxProbs).toBeDefined();
      expect(withStats.itemMeanMaxProbs).toBeDefined();
      expect(Math.abs(withStats.itemMinMaxProbs![0] - 0.25)).toBeLessThan(1e-6);
      expect(Math.abs(withStats.itemMinMaxProbs![1] - 0.75)).toBeLessThan(1e-6);
      expect(Math.abs(withStats.itemMeanMaxProbs![0] - 0.5)).toBeLessThan(1e-6);
      expect(Math.abs(withStats.itemMeanMaxProbs![1] - 0.75)).toBeLessThan(1e-6);
      expect(Math.abs(withStats.minMaxProb! - 0.25)).toBeLessThan(1e-6);
      expect(Math.abs(withStats.meanMaxProb! - 0.625)).toBeLessThan(1e-6);

      const plain = await client.translateBatch({
        eosTokenId: 2,
        items: [
          { suffixIds: Int32Array.of(5), maxNewTokens: 4 },
          { suffixIds: Int32Array.of(6), maxNewTokens: 4 },
        ],
      });
      expect(plain.map(t => Array.from(t))).toEqual([
        [10, 20],
        [11, 21],
      ]);
    } finally {
      await client.close();
    }
  });
});
