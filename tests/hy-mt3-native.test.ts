import assert from 'node:assert/strict';
import { afterAll, beforeAll, test } from 'bun:test';
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import protobuf from 'protobufjs';
import schema from '../src/converter/schema.json';
import { buildNative } from '../scripts/build-native';
import { createNativeLlmSession, hasNativeLlm, resolveNativeLlmEnvDefaults } from '../src/core/native-llm';

const root = path.resolve(import.meta.dir, '..');
const supported = ['linux', 'darwin', 'win32'].includes(process.platform) && ['x64', 'arm64'].includes(process.arch);
const modelType = protobuf.Root.fromJSON(schema).lookupType('onnx.ModelProto');

// Pack a [rows, cols] matrix into symmetric Q4 block64 layout (zp=8, nibble in [0..15]).
function packQ4Block64(rows: number, cols: number, fillFn: (r: number, c: number) => number, scaleVal = 1.0) {
  assert.equal(cols % 64, 0);
  const nb = cols / 64;
  const qdata = new Uint8Array(rows * nb * 32).fill(0x88);
  const scales = new Float32Array(rows * nb).fill(scaleVal);
  for (let r = 0; r < rows; r++) {
    for (let b = 0; b < nb; b++) {
      for (let j = 0; j < 32; j++) {
        const w0 = Math.max(-8, Math.min(7, Math.round(fillFn(r, b * 64 + 2 * j))));
        const w1 = Math.max(-8, Math.min(7, Math.round(fillFn(r, b * 64 + 2 * j + 1))));
        qdata[r * nb * 32 + b * 32 + j] = ((w0 + 8) & 0x0f) | (((w1 + 8) & 0x0f) << 4);
      }
    }
  }
  return { qdata, scales };
}

function buildMinimalHyMt3Model(repetitionPenalty = 1.3): Uint8Array {
  const V = 32;
  const H = 128;
  const nb = H / 64;
  const numQHeads = 1;
  const numKvHeads = 1;
  const headDim = 128;
  const inter = 64;
  const maxPos = 64;

  // Shared token embedding & LM head [V, H/2]: token v has +7 at dim v.
  const emb = packQ4Block64(V, H, (v, d) => (d === v ? 7 : 0), 1.0);

  // QKV [q_dim + 2*kv_dim, H] = [384, 128]:
  // - Q (rows 0..127): all tokens map dim 0..31 -> Q[0] = +7, Q[1] = +7 so attention matches past keys 3 & 4.
  // - K (rows 128..255): token 3 -> K[0] = +7; token 4 -> K[1] = +7; others -> 0.
  // - V (rows 256..383): token 3 -> V[64] = +7; token 4 -> V[65] = +7; others -> 0.
  const qkv = packQ4Block64(3 * H, H, (r, c) => {
    if (r === 0 && c < 32) return 7;
    if (r === 1 && c < 32) return 7;
    if (r === H + 0 && c === 3) return 7;
    if (r === H + 1 && c === 4) return 7;
    if (r === 2 * H + 64 && c === 3) return 7;
    if (r === 2 * H + 65 && c === 4) return 7;
    return 0;
  }, 1.0);

  // Wo [H, H]: maps attn_out[64] -> dim 19 (for prefix token 3 -> MLP maps 19->20),
  //            attn_out[65] -> dim 20 (for prefix token 4 -> MLP maps 20->21).
  const wo = packQ4Block64(H, H, (r, c) => {
    if (r === 19 && c === 64) return 7;
    if (r === 20 && c === 65) return 7;
    return 0;
  }, 0.002);

  // MLP transition table:
  // 5 -> 10 -> 11 -> 12 -> 13 -> 14 -> 15 -> 2 (EOS)
  // 6 -> 10 (tests repetition_penalty when 10 already seen vs fresh)
  // 19 -> 20 -> 21 -> 22 -> 2 (EOS)
  // 24 -> 25 -> (25 weight 7 vs 26 weight 6: 25 loses under rep_penalty 1.3!) -> 26 -> 2 (EOS)
  const transitions: Record<number, number> = {
    5: 10,
    6: 10,
    10: 11,
    11: 12,
    12: 13,
    13: 14,
    14: 15,
    15: 2,
    19: 20,
    20: 21,
    21: 22,
    22: 2,
    24: 25,
    25: 25,
    26: 2,
  };

  // gate_up [2*inter, H] = [128, 128]: inter channel v reads dim v for v in transitions.
  // Note: inter = 64 (> 32), so each token v < 32 gets its own dedicated channel v.
  const gateUp = packQ4Block64(2 * inter, H, (r, c) => {
    const ch = r < inter ? r : r - inter;
    if (ch in transitions && c === ch) return 7;
    return 0;
  }, 1.0);

  // down [H, inter] = [128, 64]: maps channel v -> dim transitions[v] with scale 12.0 to dominate residual.
  const down = packQ4Block64(H, inter, (r, c) => {
    if (c === 25 && r === 26) return 6;
    if (c in transitions && r === transitions[c]) return 7;
    return 0;
  }, 12.0);

  const cosCache = new Float32Array(maxPos * (headDim / 2));
  const sinCache = new Float32Array(maxPos * (headDim / 2));
  for (let p = 0; p < maxPos; p++) {
    for (let i = 0; i < headDim / 2; i++) {
      const ang = p * Math.pow(10000.0, (-2 * i) / headDim);
      cosCache[p * (headDim / 2) + i] = Math.cos(ang);
      sinCache[p * (headDim / 2) + i] = Math.sin(ang);
    }
  }
  const onesH = new Float32Array(H).fill(1.0);
  const onesHead = new Float32Array(headDim).fill(1.0);

  const f32Init = (name: string, dims: number[], arr: Float32Array) => ({
    name,
    dataType: 1,
    dims,
    rawData: Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength),
  });
  const u8Init = (name: string, dims: number[], arr: Uint8Array) => ({
    name,
    dataType: 2,
    dims,
    rawData: Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength),
  });
  const tensorVal = (name: string, elemType: number, dims: (number | string)[]) => ({
    name,
    type: {
      tensorType: {
        elemType,
        shape: { dim: dims.map(d => (typeof d === 'string' ? { dimParam: d } : { dimValue: d })) },
      },
    },
  });

  const model = modelType.create({
    irVersion: 8,
    opsetImport: [
      { domain: '', version: 23 },
      { domain: 'com.microsoft', version: 1 },
      { domain: 'com.mtran', version: 1 },
    ],
    graph: {
      name: 'hy_mt3_synthetic',
      input: [
        tensorVal('input_ids', 7, ['B', 'S']),
        tensorVal('pos_ids', 7, ['B', 'S']),
        tensorVal('seqlens_k', 6, ['B']),
        tensorVal('total_seqlen', 6, [1]),
        tensorVal('shortlist_ids', 6, ['N_short']),
        tensorVal('penalized_ids', 6, ['N_pen']),
        tensorVal('past_key_0', 1, ['B', numKvHeads, 'max_seq', headDim]),
        tensorVal('past_value_0', 1, ['B', numKvHeads, 'max_seq', headDim]),
      ],
      output: [
        tensorVal('next_tokens', 7, ['B', 'S']),
        tensorVal('present_key_0', 1, ['B', numKvHeads, 'max_seq', headDim]),
        tensorVal('present_value_0', 1, ['B', numKvHeads, 'max_seq', headDim]),
      ],
      initializer: [
        u8Init('emb_q4', [V, H / 2], emb.qdata),
        f32Init('emb_scales', [V, nb], emb.scales),
        f32Init('norm0_w', [H], onesH),
        f32Init('norm1_w', [H], onesH),
        f32Init('normf_w', [H], onesH),
        f32Init('q_norm_w', [headDim], onesHead),
        f32Init('k_norm_w', [headDim], onesHead),
        f32Init('cos_cache', [maxPos, headDim / 2], cosCache),
        f32Init('sin_cache', [maxPos, headDim / 2], sinCache),
        u8Init('qkv_q4', [3 * H, nb, 32], qkv.qdata),
        f32Init('qkv_s', [3 * H, nb], qkv.scales),
        u8Init('wo_q4', [H, nb, 32], wo.qdata),
        f32Init('wo_s', [H, nb], wo.scales),
        u8Init('gate_up_q4', [2 * inter, nb, 32], gateUp.qdata),
        f32Init('gate_up_s', [2 * inter, nb], gateUp.scales),
        u8Init('down_q4', [H, inter / 64, 32], down.qdata),
        f32Init('down_s', [H, inter / 64], down.scales),
      ],
      node: [
        {
          opType: 'GatherBlockQuantized',
          domain: 'com.microsoft',
          input: ['emb_q4', 'input_ids', 'emb_scales'],
          output: ['emb'],
          attribute: [
            { name: 'bits', type: 2, i: 4 },
            { name: 'block_size', type: 2, i: 64 },
            { name: 'gather_axis', type: 2, i: 0 },
            { name: 'quantize_axis', type: 2, i: 1 },
          ],
        },
        {
          opType: 'RMSNormalization',
          domain: '',
          input: ['emb', 'norm0_w'],
          output: ['norm0'],
          attribute: [
            { name: 'axis', type: 2, i: -1 },
            { name: 'epsilon', type: 1, f: 1e-5 },
          ],
        },
        {
          opType: 'MatMulNBits',
          domain: 'com.microsoft',
          input: ['norm0', 'qkv_q4', 'qkv_s'],
          output: ['qkv'],
          attribute: [
            { name: 'K', type: 2, i: H },
            { name: 'N', type: 2, i: 3 * H },
            { name: 'bits', type: 2, i: 4 },
            { name: 'block_size', type: 2, i: 64 },
            { name: 'accuracy_level', type: 2, i: 4 },
          ],
        },
        {
          opType: 'HunyuanRoPEQKNorm',
          domain: 'com.mtran',
          input: ['qkv', 'pos_ids', 'cos_cache', 'sin_cache', 'q_norm_w', 'k_norm_w'],
          output: ['q_rope', 'k_rope', 'v_rope'],
          attribute: [
            { name: 'num_q_heads', type: 2, i: numQHeads },
            { name: 'num_kv_heads', type: 2, i: numKvHeads },
            { name: 'head_dim', type: 2, i: headDim },
            { name: 'eps', type: 1, f: 1e-5 },
          ],
        },
        {
          opType: 'GroupQueryAttention',
          domain: 'com.microsoft',
          input: ['q_rope', 'k_rope', 'v_rope', 'past_key_0', 'past_value_0', 'seqlens_k', 'total_seqlen'],
          output: ['attn_out', 'present_key_0', 'present_value_0'],
          attribute: [
            { name: 'num_heads', type: 2, i: numQHeads },
            { name: 'kv_num_heads', type: 2, i: numKvHeads },
            { name: 'do_rotary', type: 2, i: 0 },
          ],
        },
        {
          opType: 'MatMulNBits',
          domain: 'com.microsoft',
          input: ['attn_out', 'wo_q4', 'wo_s'],
          output: ['wo_out'],
          attribute: [
            { name: 'K', type: 2, i: H },
            { name: 'N', type: 2, i: H },
            { name: 'bits', type: 2, i: 4 },
            { name: 'block_size', type: 2, i: 64 },
            { name: 'accuracy_level', type: 2, i: 4 },
          ],
        },
        {
          opType: 'SkipSimplifiedLayerNormalization',
          domain: 'com.microsoft',
          input: ['emb', 'wo_out', 'norm1_w'],
          output: ['norm1', '', '', 'sum1'],
          attribute: [{ name: 'epsilon', type: 1, f: 1e-5 }],
        },
        {
          opType: 'MatMulNBits',
          domain: 'com.microsoft',
          input: ['norm1', 'gate_up_q4', 'gate_up_s'],
          output: ['gate_up'],
          attribute: [
            { name: 'K', type: 2, i: H },
            { name: 'N', type: 2, i: 2 * inter },
            { name: 'bits', type: 2, i: 4 },
            { name: 'block_size', type: 2, i: 64 },
            { name: 'accuracy_level', type: 2, i: 4 },
          ],
        },
        {
          opType: 'SwiGLU',
          domain: 'com.mtran',
          input: ['gate_up'],
          output: ['act'],
        },
        {
          opType: 'MatMulNBits',
          domain: 'com.microsoft',
          input: ['act', 'down_q4', 'down_s'],
          output: ['mlp_out'],
          attribute: [
            { name: 'K', type: 2, i: inter },
            { name: 'N', type: 2, i: H },
            { name: 'bits', type: 2, i: 4 },
            { name: 'block_size', type: 2, i: 64 },
            { name: 'accuracy_level', type: 2, i: 4 },
          ],
        },
        {
          opType: 'SkipSimplifiedLayerNormalization',
          domain: 'com.microsoft',
          input: ['sum1', 'mlp_out', 'normf_w'],
          output: ['final_hidden', '', '', ''],
          attribute: [{ name: 'epsilon', type: 1, f: 1e-5 }],
        },
        {
          opType: 'ShortlistLmHeadQ4',
          domain: 'com.mtran',
          input: ['final_hidden', 'emb_q4', 'emb_scales', 'shortlist_ids', 'penalized_ids', 'input_ids'],
          output: ['next_tokens'],
          attribute: [{ name: 'repetition_penalty', type: 1, f: repetitionPenalty }],
        },
      ],
    },
  });
  return modelType.encode(model).finish();
}

function buildMinimalMoeArchive(filePath: string, bits: 2 | 4) {
  const numLayers = 2;
  const firstMoELayer = 1;
  const numExperts = 4;
  const topK = 2;
  const H = 128;
  const I = 64;
  const routeScale = 2.0;
  const bpb = bits === 4 ? 32 : 16;
  const nbH = H / 64;
  const nbI = I / 64;
  const gateQBytes = I * nbH * bpb;
  const gateBytes = gateQBytes + I * nbH * 4;
  const upQBytes = gateQBytes;
  const upBytes = gateBytes;
  const downQBytes = H * nbI * bpb;
  const downBytes = downQBytes + H * nbI * 4;
  const expertStride = (gateBytes + upBytes + downBytes + 63) & ~63;

  const header = Buffer.alloc(4096);
  header.write('MTMOE001', 0, 'ascii');
  header.writeUInt32LE(1, 8);
  header.writeUInt32LE(numLayers, 12);
  header.writeUInt32LE(firstMoELayer, 16);
  header.writeUInt32LE(numExperts, 20);
  header.writeUInt32LE(topK, 24);
  header.writeUInt32LE(H, 28);
  header.writeUInt32LE(I, 32);
  header.writeUInt32LE(bits, 36);
  header.writeUInt32LE(64, 40);
  header.writeFloatLE(routeScale, 44);
  header.writeUInt32LE(0, 48);
  header.writeBigUInt64LE(4096n, 64 + 1 * 8);

  const layerBuf = Buffer.alloc(numExperts * expertStride);
  for (let e = 0; e < numExperts; e++) {
    const base = e * expertStride;
    // Expert e writes +1 into channel 0..3 and down projects to hidden dim e + 10.
    layerBuf.fill(bits === 4 ? 0x88 : 0xaa, base, base + gateQBytes);
    for (let b = 0; b < I * nbH; b++) {
      layerBuf.writeFloatLE(1.0, base + gateQBytes + b * 4);
    }
    const upBase = base + gateBytes;
    layerBuf.fill(bits === 4 ? 0x88 : 0xaa, upBase, upBase + upQBytes);
    for (let b = 0; b < I * nbH; b++) {
      layerBuf.writeFloatLE(1.0, upBase + upQBytes + b * 4);
    }
    const downBase = upBase + upBytes;
    layerBuf.fill(bits === 4 ? 0x88 : 0xaa, downBase, downBase + downQBytes);
    for (let b = 0; b < H * nbI; b++) {
      layerBuf.writeFloatLE(1.0, downBase + downQBytes + b * 4);
    }
    // Set non-zero weight on row 0, col 5 for gate, up, and row (10+e), col 0 for down.
    if (bits === 4) {
      // col 5 is byte 2, high nibble (2*2+1 = 5) -> 0xf8
      layerBuf[base + 2] = 0xf8;
      layerBuf[upBase + 2] = 0xf8;
      layerBuf[downBase + (10 + e) * nbI * 32] = 0x8f;
    } else {
      layerBuf[base + 1] = 0xaa | 0x0c; // col 5 = (5 = 4*1 + 1) -> bits 2..3 = 3
      layerBuf[upBase + 1] = 0xaa | 0x0c;
      layerBuf[downBase + (10 + e) * nbI * 16] = 0xab;
    }
  }
  writeFileSync(filePath, Buffer.concat([header, layerBuf]));
}

function buildMoeVerifyModel(expertsRelPath: string): Uint8Array {
  const V = 32;
  const H = 128;
  const nb = H / 64;
  const E = 4;
  const emb = packQ4Block64(V, H, (v, d) => (d === v ? 7 : 0), 1.0);
  const routerW = new Float32Array(E * H);
  // Token 5 (emb[5]=7) strongly activates expert 2 (router[2,5]=5.0) and expert 3 (router[3,5]=4.0) -> dims 12 & 13!
  routerW[2 * H + 5] = 5.0;
  routerW[3 * H + 5] = 4.0;
  const expertBias = new Float32Array(E);
  const f32Init = (name: string, dims: number[], arr: Float32Array) => ({
    name,
    dataType: 1,
    dims,
    rawData: Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength),
  });
  const u8Init = (name: string, dims: number[], arr: Uint8Array) => ({
    name,
    dataType: 2,
    dims,
    rawData: Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength),
  });
  const tensorVal = (name: string, elemType: number, dims: (number | string)[]) => ({
    name,
    type: {
      tensorType: {
        elemType,
        shape: { dim: dims.map(d => (typeof d === 'string' ? { dimParam: d } : { dimValue: d })) },
      },
    },
  });

  const model = modelType.create({
    irVersion: 8,
    opsetImport: [
      { domain: '', version: 23 },
      { domain: 'com.microsoft', version: 1 },
      { domain: 'com.mtran', version: 1 },
    ],
    graph: {
      name: 'hy_mt3_moe_verify',
      input: [
        tensorVal('input_ids', 7, ['B', 'S']),
        tensorVal('shortlist_ids', 6, ['N_short']),
        tensorVal('penalized_ids', 6, ['N_pen']),
      ],
      output: [tensorVal('next_tokens', 7, ['B', 'S'])],
      initializer: [
        u8Init('emb_q4', [V, H / 2], emb.qdata),
        f32Init('emb_scales', [V, nb], emb.scales),
        f32Init('router_w', [E, H], routerW),
        f32Init('expert_bias', [E], expertBias),
      ],
      node: [
        {
          opType: 'GatherBlockQuantized',
          domain: 'com.microsoft',
          input: ['emb_q4', 'input_ids', 'emb_scales'],
          output: ['emb'],
          attribute: [
            { name: 'bits', type: 2, i: 4 },
            { name: 'block_size', type: 2, i: 64 },
            { name: 'gather_axis', type: 2, i: 0 },
            { name: 'quantize_axis', type: 2, i: 1 },
          ],
        },
        {
          opType: 'MmapMoE',
          domain: 'com.mtran',
          input: ['emb', 'router_w', 'expert_bias'],
          output: ['moe_out'],
          attribute: [
            { name: 'layer_idx', type: 2, i: 1 },
            { name: 'top_k', type: 2, i: 2 },
            { name: 'route_scale', type: 1, f: 2.0 },
            { name: 'experts_path', type: 3, s: Buffer.from(expertsRelPath, 'utf8') },
          ],
        },
        {
          opType: 'ShortlistLmHeadQ4',
          domain: 'com.mtran',
          input: ['moe_out', 'emb_q4', 'emb_scales', 'shortlist_ids', 'penalized_ids', 'input_ids'],
          output: ['next_tokens'],
          attribute: [{ name: 'repetition_penalty', type: 1, f: 1.0 }],
        },
      ],
    },
  });
  return modelType.encode(model).finish();
}

let tempDir = '';
let modelPath = '';
let moeModelPath = '';
let moeQ2ModelPath = '';

function ensureFixtures() {
  if (tempDir) return;
  if (!hasNativeLlm()) {
    const built = buildNative();
    assert(built, 'native addon build must succeed on supported host');
  }
  mkdirSync(path.join(root, '.tmp'), { recursive: true });
  tempDir = mkdtempSync(path.join(root, '.tmp/hy-mt3-native-test-'));
  modelPath = path.join(tempDir, 'synthetic-hy-mt3.onnx');
  writeFileSync(modelPath, buildMinimalHyMt3Model(1.3));
  const expertsPath = path.join(tempDir, 'experts.mtran.bin');
  buildMinimalMoeArchive(expertsPath, 4);
  moeModelPath = path.join(tempDir, 'synthetic-moe.onnx');
  writeFileSync(moeModelPath, buildMoeVerifyModel('experts.mtran.bin'));
  const expertsQ2Path = path.join(tempDir, 'experts-q2.mtran.bin');
  buildMinimalMoeArchive(expertsQ2Path, 2);
  moeQ2ModelPath = path.join(tempDir, 'synthetic-moe-q2.onnx');
  writeFileSync(moeQ2ModelPath, buildMoeVerifyModel('experts-q2.mtran.bin'));
}

beforeAll(() => {
  if (!supported) return;
  if (hasNativeLlm()) ensureFixtures();
});

afterAll(() => {
  if (tempDir) rmSync(tempDir, { recursive: true, force: true });
});

test.skipIf(!supported)('native addon exposes llmVersion=1 and executes Hy-MT3 custom ops + Prefix KV cache', async () => {
  ensureFixtures();
  assert.equal(hasNativeLlm(), true);
  const sess = await createNativeLlmSession(modelPath, {
    maxSeqLen: 4, // smaller than total tokens to also verify dynamic KV auto-grow
    prefixCacheCapacity: 2,
    intraOpThreads: 2,
    useLutGemm: true,
  });
  assert(sess);

  try {
    // 1. Cold run with Prefix A = [3] and suffix = [8] -> Prefix A V[64] steers output to 20 -> 21 -> 22 -> EOS(2).
    const resA1 = await sess.translate({
      prefixIds: Int32Array.of(3),
      suffixIds: Int32Array.of(8),
      eosTokenId: 2,
      maxNewTokens: 16,
      ngramSpeculative: false,
    });
    assert.deepEqual(Array.from(resA1.tokens), [20, 21, 22]);
    assert.equal(resA1.stats.prefixHit, false);

    // 2. Warm run with same Prefix A = [3] -> prefixHit === true, bit-exact tokens, 1 fewer forward call!
    const resA2 = await sess.translate({
      prefixIds: Int32Array.of(3),
      suffixIds: Int32Array.of(8),
      eosTokenId: 2,
      maxNewTokens: 16,
      ngramSpeculative: false,
    });
    assert.deepEqual(Array.from(resA2.tokens), Array.from(resA1.tokens));
    assert.equal(resA2.stats.prefixHit, true);
    assert.equal(resA2.stats.forwardCalls, resA1.stats.forwardCalls - 1);

    // 3. Different Prefix B = [4] steers output to [21, 22] via KV state!
    const resB = await sess.translate({
      prefixIds: Int32Array.of(4),
      suffixIds: Int32Array.of(8),
      eosTokenId: 2,
      maxNewTokens: 16,
      ngramSpeculative: false,
    });
    assert.deepEqual(Array.from(resB.tokens), [21, 22]);
    assert.equal(resB.stats.prefixHit, false);

    // 4. Insert Prefix C = [1] to evict LRU Prefix A (capacity = 2), leaving B and C cached.
    await sess.translate({
      prefixIds: Int32Array.of(1),
      suffixIds: Int32Array.of(8),
      eosTokenId: 2,
      maxNewTokens: 4,
      ngramSpeculative: false,
    });
    const resBHit = await sess.translate({
      prefixIds: Int32Array.of(4),
      suffixIds: Int32Array.of(8),
      eosTokenId: 2,
      maxNewTokens: 16,
      ngramSpeculative: false,
    });
    assert.equal(resBHit.stats.prefixHit, true);
    assert.deepEqual(Array.from(resBHit.tokens), [21, 22]);

    const resAMiss = await sess.translate({
      prefixIds: Int32Array.of(3),
      suffixIds: Int32Array.of(8),
      eosTokenId: 2,
      maxNewTokens: 16,
      ngramSpeculative: false,
    });
    assert.equal(resAMiss.stats.prefixHit, false);
    assert.deepEqual(Array.from(resAMiss.tokens), [20, 21, 22]);
  } finally {
    await sess.close();
  }
});

test.skipIf(!supported)('lossless draftIds and ngramSpeculative match S=1 baseline bit-exactly with reduced forwardCalls', async () => {
  ensureFixtures();
  const sess = await createNativeLlmSession(modelPath, { prefixCacheCapacity: 0 });
  assert(sess);
  try {
    // Baseline S=1 decode (no draftIds, no ngramSpeculative): 5 -> 10, 11, 12, 13, 14, 15 (EOS=2).
    const base = await sess.translate({
      suffixIds: Int32Array.of(5),
      eosTokenId: 2,
      maxNewTokens: 16,
      ngramSpeculative: false,
    });
    assert.deepEqual(Array.from(base.tokens), [10, 11, 12, 13, 14, 15]);
    assert.equal(base.stats.acceptedDraftTokens, 0);

    // 1. Exact Bergamot draftIds -> identical output, fewer forwardCalls!
    const exactDraft = await sess.translate({
      suffixIds: Int32Array.of(5),
      eosTokenId: 2,
      maxNewTokens: 16,
      draftIds: Int32Array.of(10, 11, 12, 13, 14, 15),
      specDraftLen: 4,
      ngramSpeculative: false,
    });
    assert.deepEqual(Array.from(exactDraft.tokens), Array.from(base.tokens));
    assert(exactDraft.stats.acceptedDraftTokens >= 4);
    assert(exactDraft.stats.forwardCalls < base.stats.forwardCalls);

    // 2. Partial/corrupted + shifted draftIds (tests mismatch rejection, KV overwrite & 8-token resync window).
    const noisyDraft = await sess.translate({
      suffixIds: Int32Array.of(5),
      eosTokenId: 2,
      maxNewTokens: 16,
      draftIds: Int32Array.of(9, 10, 11, 29, 13, 14, 15),
      specDraftLen: 4,
      ngramSpeculative: false,
    });
    assert.deepEqual(Array.from(noisyDraft.tokens), Array.from(base.tokens));
    assert(noisyDraft.stats.acceptedDraftTokens >= 2);
    assert(noisyDraft.stats.forwardCalls < base.stats.forwardCalls);

    // 3. 2/3-gram prompt lookup speculative decoding:
    // suffixIds contains [10, 11, 12, 13, 14, 15, 5]; suffix ends with 5 -> generates 10 -> matches [10] / [5]?
    // Put [5, 10, 11, 12, 13, 14, 15] then [5, 10] at end so 2-gram [5, 10] hits at index 0!
    const ngramBase = await sess.translate({
      suffixIds: Int32Array.of(5, 10, 11, 12, 13, 14, 15, 5, 10),
      eosTokenId: 2,
      maxNewTokens: 16,
      ngramSpeculative: false,
    });
    const ngramSpec = await sess.translate({
      suffixIds: Int32Array.of(5, 10, 11, 12, 13, 14, 15, 5, 10),
      eosTokenId: 2,
      maxNewTokens: 16,
      ngramSpeculative: true,
      specDraftLen: 4,
    });
    assert.deepEqual(Array.from(ngramSpec.tokens), Array.from(ngramBase.tokens));
    assert(ngramSpec.stats.acceptedDraftTokens > 0);
    assert(ngramSpec.stats.forwardCalls < ngramBase.stats.forwardCalls);

    // 4. Shortlist mapping + stopTokenIds + maxNewTokens clipping.
    const shortlisted = await sess.translate({
      suffixIds: Int32Array.of(5),
      shortlistIds: Int32Array.of(2, 10, 11, 12, 13, 14, 15),
      eosTokenId: 2,
      stopTokenIds: [13],
      maxNewTokens: 16,
      ngramSpeculative: false,
    });
    assert.deepEqual(Array.from(shortlisted.tokens), [10, 11, 12]);

    // 5. Repetition penalty bit-exactness across S=1 vs S=K+1 speculative verify:
    // 24 -> 25 (unpenalized), then 25 IS penalized in input_ids[0..s] -> 26 wins over 25 -> 2 (EOS).
    const repBase = await sess.translate({
      suffixIds: Int32Array.of(24),
      eosTokenId: 2,
      maxNewTokens: 8,
      ngramSpeculative: false,
    });
    assert.deepEqual(Array.from(repBase.tokens), [25, 26]);
    const repSpec = await sess.translate({
      suffixIds: Int32Array.of(24),
      eosTokenId: 2,
      maxNewTokens: 8,
      draftIds: Int32Array.of(25, 26),
      ngramSpeculative: false,
    });
    assert.deepEqual(Array.from(repSpec.tokens), [25, 26]);
    assert.equal(repSpec.stats.acceptedDraftTokens, 1);
    assert(repSpec.stats.forwardCalls < repBase.stats.forwardCalls);
  } finally {
    await sess.close();
  }
});

test.skipIf(!supported)('MmapMoE custom op resolves relative experts_path (4-bit and 2-bit) and runs inside ORT session', async () => {
  ensureFixtures();
  for (const mPath of [moeModelPath, moeQ2ModelPath]) {
    const sess = await createNativeLlmSession(mPath, { memLimitMb: 1 });
    assert(sess);
    try {
      const res = await sess.translate({
        suffixIds: Int32Array.of(5),
        eosTokenId: 12,
        maxNewTokens: 4,
        ngramSpeculative: false,
      });
      assert.deepEqual(Array.from(res.tokens), []);
      const res2 = await sess.translate({
        suffixIds: Int32Array.of(5),
        eosTokenId: 2,
        maxNewTokens: 1,
        ngramSpeculative: false,
      });
      assert.deepEqual(Array.from(res2.tokens), [12]);
    } finally {
      await sess.close();
    }
  }
});

test.skipIf(!supported)('llmInit / llmTranslate / llmClose validate handles and lifecycle cleanly', async () => {
  ensureFixtures();
  const require = createRequire(import.meta.url);
  const filename = `onnx-async-${process.platform}-${process.arch}.node`;
  const addon = require(path.join(root, 'dist', filename));
  assert.equal(addon.llmVersion, 1);
  assert.equal(typeof addon.llmBackend, 'string');
  const libraryName = process.platform === 'win32' ? 'onnxruntime.dll'
    : process.platform === 'darwin' ? 'libonnxruntime.1.dylib' : 'libonnxruntime.so.1';
  const library = path.resolve(path.dirname(require.resolve('onnxruntime-node')), '../bin/napi-v6', process.platform, process.arch, libraryName);

  await assert.rejects(addon.llmInit(modelPath + '.missing', library));
  const handle = await addon.llmInit(modelPath, library);
  await assert.rejects(addon.llmTranslate(handle, { eosTokenId: 2 }));
  await addon.llmClose(handle);
  await assert.rejects(addon.llmTranslate(handle, { suffixIds: Int32Array.of(5), eosTokenId: 2 }), /closing|closed/);
  await addon.llmClose(handle); // idempotent close
  assert(existsSync(path.join(root, 'dist', filename)));

  // Optional GPU EP request ('webgpu') falls back cleanly to CPU when unavailable.
  const gpuFallback = await createNativeLlmSession(modelPath, { provider: 'webgpu' });
  assert(gpuFallback);
  try {
    const res = await gpuFallback.translate({
      suffixIds: Int32Array.of(5),
      eosTokenId: 2,
      maxNewTokens: 16,
      ngramSpeculative: false,
    });
    assert.deepEqual(Array.from(res.tokens), [10, 11, 12, 13, 14, 15]);
  } finally {
    await gpuFallback.close();
  }
});

function buildDirectFixture(
  dir: string,
  opts: { moeFlags3?: boolean; repPenalty?: number } = {},
) {
  mkdirSync(dir, { recursive: true });
  const V = 32;
  const H = 128;
  const nb = H / 64;
  const maxPos = 64;
  const isMoe = Boolean(opts.moeFlags3);
  const numLayers = isMoe ? 2 : 1;
  const l0Inter = isMoe ? 128 : 64;
  const l1Inter = 64;

  const emb = packQ4Block64(V, H, (v, d) => (d === v ? 7 : 0), 1.0);
  const qkv = packQ4Block64(3 * H, H, (r, c) => {
    if (r === 0 && c < 32) return 7;
    if (r === 1 && c < 32) return 7;
    if (r === H + 0 && c === 3) return 7;
    if (r === H + 1 && c === 4) return 7;
    if (r === 2 * H + 64 && c === 3) return 7;
    if (r === 2 * H + 65 && c === 4) return 7;
    return 0;
  }, 1.0);
  const wo = packQ4Block64(H, H, (r, c) => {
    if (r === 19 && c === 64) return 7;
    if (r === 20 && c === 65) return 7;
    return 0;
  }, 0.002);

  const transitions: Record<number, number> = {
    5: 10, 6: 10, 10: 11, 11: 12, 12: 13, 13: 14, 14: 15, 15: 2,
    19: 20, 20: 21, 21: 22, 22: 2,
    24: 25, 25: 25, 26: 2,
  };

  const cosCache = new Float32Array(maxPos * 64);
  const sinCache = new Float32Array(maxPos * 64);
  for (let p = 0; p < maxPos; p++) {
    for (let i = 0; i < 64; i++) {
      const ang = p * Math.pow(10000.0, (-2 * i) / 128);
      cosCache[p * 64 + i] = Math.cos(ang);
      sinCache[p * 64 + i] = Math.sin(ang);
    }
  }
  const onesH = new Float32Array(H).fill(1.0);
  const onesHead = new Float32Array(128).fill(1.0);

  const chunks: Buffer[] = [];
  let offset = 0;
  const tensors: Record<string, { offset: number; length: number; dims: number[]; dtype: string }> = {};
  const addBuf = (name: string, dims: number[], dtype: string, data: ArrayBufferView) => {
    const raw = Buffer.from(data.buffer, data.byteOffset, data.byteLength);
    const pad = (64 - (raw.byteLength % 64)) % 64;
    tensors[name] = { offset, length: raw.byteLength, dims, dtype };
    chunks.push(raw);
    if (pad > 0) chunks.push(Buffer.alloc(pad));
    offset += raw.byteLength + pad;
  };

  addBuf('emb_q4', [V, H / 2], 'uint8', emb.qdata);
  addBuf('emb_scales', [V, nb], 'float32', emb.scales);
  tensors.lm_head_q4 = { ...tensors.emb_q4 };
  tensors.lm_head_scales = { ...tensors.emb_scales };
  addBuf('cos_cache', [maxPos, 64], 'float32', cosCache);
  addBuf('sin_cache', [maxPos, 64], 'float32', sinCache);
  addBuf('final_ln', [H], 'float32', onesH);

  for (let l = 0; l < numLayers; l++) {
    const p = `l${l}_`;
    const inter = l === 0 ? l0Inter : l1Inter;
    const gateUp = packQ4Block64(2 * inter, H, (r, c) => {
      const ch = r < inter ? r : r - inter;
      if (ch in transitions && c === ch) return 7;
      return 0;
    }, l === 0 && isMoe ? 0.5 : 1.0);
    const down = packQ4Block64(H, inter, (r, c) => {
      if (c === 25 && r === 26) return 6;
      if (c in transitions && r === transitions[c]) return 7;
      return 0;
    }, l === 0 && isMoe ? 6.0 : 12.0);
    const zeroQkv = packQ4Block64(3 * H, H, () => 0, 1.0);
    const zeroWo = packQ4Block64(H, H, () => 0, 1.0);
    addBuf(p + 'ln1', [H], 'float32', onesH);
    addBuf(p + 'ln2', [H], 'float32', onesH);
    addBuf(p + 'qn', [128], 'float32', onesHead);
    addBuf(p + 'kn', [128], 'float32', onesHead);
    addBuf(p + 'qkv_q4', [3 * H, H / 2], 'uint8', l === 0 ? qkv.qdata : zeroQkv.qdata);
    addBuf(p + 'qkv_scales', [3 * H, nb], 'float32', l === 0 ? qkv.scales : zeroQkv.scales);
    addBuf(p + 'o_q4', [H, H / 2], 'uint8', l === 0 ? wo.qdata : zeroWo.qdata);
    addBuf(p + 'o_scales', [H, nb], 'float32', l === 0 ? wo.scales : zeroWo.scales);
    addBuf(p + 'gu_q4', [2 * inter, H / 2], 'uint8', gateUp.qdata);
    addBuf(p + 'gu_scales', [2 * inter, nb], 'float32', gateUp.scales);
    addBuf(p + 'd_q4', [H, inter / 2], 'uint8', down.qdata);
    addBuf(p + 'd_scales', [H, inter / 64], 'float32', down.scales);
    if (isMoe && l === 1) {
      const routerW = new Float32Array(4 * H);
      routerW[2 * H + 5] = 4.0;
      routerW[3 * H + 5] = 3.0;
      const routerB = new Float32Array([0, 0, 0.25, 0.1]);
      addBuf(p + 'router_w', [4, H], 'float32', routerW);
      addBuf(p + 'router_bias', [4], 'float32', routerB);
    }
  }

  writeFileSync(path.join(dir, 'model.onnx.data'), Buffer.concat(chunks));
  writeFileSync(path.join(dir, 'model.onnx'), Buffer.from('placeholder'));

  if (isMoe) {
    // MTMOE001 flags=3 (bit0: fp16 scales = 0x3C00 = 1.0f, bit1: concatenated gate_up)
    const numExperts = 4;
    const topK = 2;
    const I = 64;
    const nbH = H / 64;
    const nbI = I / 64;
    const guQBytes = 2 * I * nbH * 32;
    const guBytes = guQBytes + 2 * I * nbH * 2;
    const downQBytes = H * nbI * 32;
    const downBytes = downQBytes + H * nbI * 2;
    const stride = (guBytes + downBytes + 63) & ~63;
    const hdr = Buffer.alloc(4096);
    hdr.write('MTMOE001', 0, 'ascii');
    hdr.writeUInt32LE(1, 8);
    hdr.writeUInt32LE(2, 12);
    hdr.writeUInt32LE(1, 16);
    hdr.writeUInt32LE(numExperts, 20);
    hdr.writeUInt32LE(topK, 24);
    hdr.writeUInt32LE(H, 28);
    hdr.writeUInt32LE(I, 32);
    hdr.writeUInt32LE(4, 36);
    hdr.writeUInt32LE(64, 40);
    hdr.writeFloatLE(2.0, 44);
    hdr.writeUInt32LE(3, 48); // flags = 3
    hdr.writeBigUInt64LE(4096n, 64 + 1 * 8);
    const lbuf = Buffer.alloc(numExperts * stride);
    for (let e = 0; e < numExperts; e++) {
      const base = e * stride;
      lbuf.fill(0x88, base, base + guQBytes);
      for (let b = 0; b < 2 * I * nbH; b++) lbuf.writeUInt16LE(0x3c00, base + guQBytes + b * 2);
      const dBase = base + guBytes;
      lbuf.fill(0x88, dBase, dBase + downQBytes);
      for (let b = 0; b < H * nbI; b++) lbuf.writeUInt16LE(0x3c00, dBase + downQBytes + b * 2);
      lbuf[base + 2] = 0xf8;
      lbuf[base + I * nbH * 32 + 2] = 0xf8;
      lbuf[dBase + (10 + e) * nbI * 32] = 0x8f;
    }
    writeFileSync(path.join(dir, 'experts.mtran.bin'), Buffer.concat([hdr, lbuf]));
  }

  writeFileSync(
    path.join(dir, 'manifest.json'),
    JSON.stringify({
      schema: 1,
      arch: isMoe ? 'hunyuan-moe' : 'hunyuan-dense',
      config: {
        arch: isMoe ? 'hunyuan-moe' : 'hunyuan-dense',
        modelType: isMoe ? 'hy_v3' : 'hunyuan_v1_dense',
        vocabSize: V,
        hiddenSize: H,
        intermediateSize: l0Inter,
        numHiddenLayers: numLayers,
        numAttentionHeads: 1,
        numKeyValueHeads: 1,
        headDim: 128,
        rmsNormEps: 1e-5,
        maxPositionEmbeddings: maxPos,
        eosTokenId: 2,
        numExperts: isMoe ? 4 : 0,
        numExpertsPerTok: isMoe ? 2 : 0,
        moeIntermediateSize: isMoe ? 64 : 0,
        sharedExpertIntermediateSize: isMoe ? 64 : 0,
        firstMoeLayer: isMoe ? 1 : 0,
        routerScalingFactor: isMoe ? 2.0 : 1.0,
        recommendedRepetitionPenalty: opts.repPenalty ?? 1.3,
      },
      tensors,
    }),
  );
  return path.join(dir, 'model.onnx');
}

test.skipIf(!supported)('DirectCpuLlmEngine translateBatch + subsequence draft resync + hy_v3 MTMOE001 flags=3', async () => {
  ensureFixtures();

  // 1. Batched ORT equivalence via translateBatch.
  const ortSess = await createNativeLlmSession(modelPath, { provider: 'cpu', intraOpThreads: 1 });
  try {
    const r0 = await ortSess.translate({ prefixIds: Int32Array.of(3), suffixIds: Int32Array.of(5), eosTokenId: 2, maxNewTokens: 16, ngramSpeculative: false });
    const r1 = await ortSess.translate({ prefixIds: Int32Array.of(3), suffixIds: Int32Array.of(24), eosTokenId: 2, maxNewTokens: 16, ngramSpeculative: false });
    const batchOrt = await ortSess.translateBatch({
      sharedPrefixIds: Int32Array.of(3),
      items: [
        { suffixIds: Int32Array.of(5), maxNewTokens: 16 },
        { suffixIds: Int32Array.of(24), draftIds: Int32Array.of(25, 26), maxNewTokens: 16 },
      ],
      eosTokenId: 2,
      ngramSpeculative: false,
    });
    assert.deepEqual(Array.from(batchOrt.tokens[0]), Array.from(r0.tokens));
    assert.deepEqual(Array.from(batchOrt.tokens[1]), Array.from(r1.tokens));
    assert(batchOrt.stats.acceptedDraftTokens >= 1);
  } finally {
    await ortSess.close();
  }

  // 2. DirectCpuLlmEngine dense + subsequence matcher (>8 token jump) + translateBatch bit-exactness.
  const directDenseDir = path.join(tempDir, 'direct-dense');
  const directDenseModel = buildDirectFixture(directDenseDir, { moeFlags3: false, repPenalty: 1.3 });
  const denseSess = await createNativeLlmSession(directDenseModel, { provider: 'cpu', intraOpThreads: 2 });
  try {
    const p3_5 = await denseSess.translate({ prefixIds: Int32Array.of(3), suffixIds: Int32Array.of(5), eosTokenId: 2, maxNewTokens: 16, ngramSpeculative: false });
    const p3_24 = await denseSess.translate({ prefixIds: Int32Array.of(3), suffixIds: Int32Array.of(24), eosTokenId: 2, maxNewTokens: 16, ngramSpeculative: false });
    assert.deepEqual(Array.from(p3_5.tokens), [10, 11, 12, 13, 14, 15]);
    assert.deepEqual(Array.from(p3_24.tokens), [25, 26]);
    assert(p3_5.stats.ttftMs > 0 && p3_5.stats.ttftMs < p3_5.stats.totalMs, `expected 0 < ttftMs < totalMs, got ttft=${p3_5.stats.ttftMs} total=${p3_5.stats.totalMs}`);

    // Insert 10 distractor tokens between 11 and 12 (> naive +8 window) -> DraftSubsequenceMatcher must resync!
    const jumpDraft = await denseSess.translate({
      prefixIds: Int32Array.of(3),
      suffixIds: Int32Array.of(5),
      draftIds: Int32Array.of(10, 11, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 12, 13, 14, 15),
      eosTokenId: 2,
      maxNewTokens: 16,
      specDraftLen: 8,
      ngramSpeculative: false,
    });
    assert.deepEqual(Array.from(jumpDraft.tokens), Array.from(p3_5.tokens));
    assert(jumpDraft.stats.acceptedDraftTokens >= 3, `expected >= 3 accepted after jump, got ${jumpDraft.stats.acceptedDraftTokens}`);

    const batchItems33 = Array.from({ length: 33 }, (_, i) =>
      i % 3 === 0
        ? { suffixIds: Int32Array.of(5), draftIds: Int32Array.of(10, 11, 12, 13, 14, 15), maxNewTokens: 16 }
        : i % 3 === 1
          ? { suffixIds: Int32Array.of(24), maxNewTokens: 16 }
          : { suffixIds: Int32Array.of(5), maxNewTokens: 3 },
    );
    const batchDirect = await denseSess.translateBatch({
      sharedPrefixIds: Int32Array.of(3),
      items: batchItems33,
      eosTokenId: 2,
      specDraftLen: 8,
      ngramSpeculative: false,
    });
    for (let i = 0; i < 33; i++) {
      const expected = i % 3 === 0 ? Array.from(p3_5.tokens) : i % 3 === 1 ? Array.from(p3_24.tokens) : [10, 11, 12];
      assert.deepEqual(Array.from(batchDirect.tokens[i]), expected);
    }
  } finally {
    await denseSess.close();
  }

  // 3. DirectCpuLlmEngine hy_v3 hunyuan-moe with MTMOE001 flags=3 (fp16 scales + concatenated gate_up).
  const directMoeDir = path.join(tempDir, 'direct-moe-flags3');
  const directMoeModel = buildDirectFixture(directMoeDir, { moeFlags3: true, repPenalty: 1.0 });
  const moeSess = await createNativeLlmSession(directMoeModel, { provider: 'cpu', intraOpThreads: 2 });
  try {
    const s0 = await moeSess.translate({ suffixIds: Int32Array.of(5), eosTokenId: 2, maxNewTokens: 8, ngramSpeculative: false });
    const s1 = await moeSess.translate({ prefixIds: Int32Array.of(3), suffixIds: Int32Array.of(5), eosTokenId: 2, maxNewTokens: 8, ngramSpeculative: false });
    assert(s0.tokens.length > 0);
    const bMoe = await moeSess.translateBatch({
      sharedPrefixIds: Int32Array.of(3),
      items: [{ suffixIds: Int32Array.of(5), maxNewTokens: 8 }, { suffixIds: Int32Array.of(5), maxNewTokens: 4 }],
      eosTokenId: 2,
      ngramSpeculative: false,
    });
    assert.deepEqual(Array.from(bMoe.tokens[0]), Array.from(s1.tokens));
    assert.deepEqual(Array.from(bMoe.tokens[1]), Array.from(s1.tokens).slice(0, 4));
  } finally {
    await moeSess.close();
  }

  // 4. N-API llmTranslateBatch handle/validation check.
  const require = createRequire(import.meta.url);
  const addon = require(path.join(root, 'dist', `onnx-async-${process.platform}-${process.arch}.node`));
  const libName = process.platform === 'win32' ? 'onnxruntime.dll' : process.platform === 'darwin' ? 'libonnxruntime.1.dylib' : 'libonnxruntime.so.1';
  const libPath = path.resolve(path.dirname(require.resolve('onnxruntime-node')), '../bin/napi-v6', process.platform, process.arch, libName);
  const h = await addon.llmInit(directDenseModel, libPath, {
    prefixCacheCapacity: 128,
    moeTopKThreshold: 0.9,
    moeMinTopK: 2,
  });
  await assert.rejects(addon.llmTranslateBatch(h, { items: [], eosTokenId: 2 }));
  await assert.rejects(
    addon.llmTranslate(h, { suffixIds: Int32Array.of(5), eosTokenId: 2, specJudgeMargin: -0.1 }),
    /specJudgeMargin/i,
  );
  await assert.rejects(
    addon.llmTranslateBatch(h, {
      items: [{ suffixIds: Int32Array.of(5) }],
      eosTokenId: 2,
      moeTopKThreshold: 0,
    }),
    /moeTopKThreshold/i,
  );
  await assert.rejects(
    addon.llmTranslateBatch(h, {
      items: [{ suffixIds: Int32Array.of(5) }],
      eosTokenId: 2,
      moeMinTopK: -1,
    }),
    /moeMinTopK/i,
  );
  await assert.rejects(
    addon.llmTranslate(h, { suffixIds: Int32Array.of(5), eosTokenId: 2, specJudgeStrictMargin: -0.1 }),
    /specJudgeStrictMargin/i,
  );
  await assert.rejects(
    addon.llmTranslateBatch(h, {
      items: [{ suffixIds: Int32Array.of(5) }],
      eosTokenId: 2,
      specJudgeUncertainMargin: -0.2,
    }),
    /specJudgeUncertainMargin/i,
  );

  // Per-item prefixIds & shortlistIds + specJudgeMargin / oneShotDraftPrefill / specDraftLen=0 vs 32
  const crossSess = await createNativeLlmSession(directDenseModel, {
    provider: 'cpu',
    intraOpThreads: 2,
    prefixCacheCapacity: 128,
    moeTopKThreshold: 1.0,
    moeMinTopK: 2,
  });
  assert(crossSess);
  try {
    const crossBatch = await crossSess.translateBatch({
      items: [
        {
          prefixIds: Int32Array.of(3),
          suffixIds: Int32Array.of(5),
          shortlistIds: Int32Array.of(2, 10, 11, 12, 13, 14, 15),
          draftIds: Int32Array.of(10, 11, 12, 13, 14, 15),
          maxNewTokens: 16,
        },
        {
          prefixIds: Int32Array.of(3),
          suffixIds: Int32Array.of(24),
          shortlistIds: Int32Array.of(2, 25, 26),
          maxNewTokens: 16,
        },
      ],
      eosTokenId: 2,
      ngramSpeculative: false,
      specDraftLen: 32,
      oneShotDraftPrefill: true,
      specJudgeMargin: 0,
      moeTopKThreshold: 1.0,
      moeMinTopK: 2,
      specJudgeStrictMargin: 0.5,
      specJudgeUncertainMargin: 2.0,
      specFullPassAccept: true,
    });
    assert.deepEqual(Array.from(crossBatch.tokens[0]), [10, 11, 12, 13, 14, 15]);
    assert.deepEqual(Array.from(crossBatch.tokens[1]), [25, 26]);
    assert(crossBatch.stats.acceptedDraftTokens >= 1);

    const noSpecBatch = await crossSess.translateBatch({
      items: [
        {
          prefixIds: Int32Array.of(3),
          suffixIds: Int32Array.of(5),
          draftIds: Int32Array.of(10, 11, 12, 13, 14, 15),
          maxNewTokens: 16,
        },
      ],
      eosTokenId: 2,
      ngramSpeculative: false,
      specDraftLen: 0,
      oneShotDraftPrefill: false,
    });
    assert.deepEqual(Array.from(noSpecBatch.tokens[0]), [10, 11, 12, 13, 14, 15]);
    assert.equal(noSpecBatch.stats.acceptedDraftTokens, 0);

    // Regression: prompt n-gram self-speculation (no draftIds) must remain strictly greedy even if specJudgeMargin > 0.
    const repeatedPromptSuffix = Int32Array.of(5, 6, 7, 8, 5, 6, 7, 8, 5);
    const greedyPrompt = await crossSess.translate({
      prefixIds: Int32Array.of(3),
      suffixIds: repeatedPromptSuffix,
      eosTokenId: 2,
      maxNewTokens: 16,
      ngramSpeculative: false,
      specJudgeMargin: 0,
    });
    const ngramWithLargeMargin = await crossSess.translate({
      prefixIds: Int32Array.of(3),
      suffixIds: repeatedPromptSuffix,
      eosTokenId: 2,
      maxNewTokens: 16,
      ngramSpeculative: true,
      specDraftLen: 8,
      specJudgeMargin: 5.0,
      specJudgeStrictMargin: 5.0,
      specJudgeUncertainMargin: 5.0,
    });
    assert.deepEqual(Array.from(ngramWithLargeMargin.tokens), Array.from(greedyPrompt.tokens));
  } finally {
    await crossSess.close();
  }

  await addon.llmClose(h);
  await assert.rejects(addon.llmTranslateBatch(h, { items: [{ suffixIds: Int32Array.of(5) }], eosTokenId: 2 }), /closing|closed/);
});

test('resolveNativeLlmEnvDefaults parses and defaults Wave 2.1 + Phase 5 tuning env vars safely', () => {
  const saved = {
    cap: process.env.MTRAN_LLM_PREFIX_CACHE_CAPACITY,
    margin: process.env.MTRAN_LLM_SPEC_JUDGE_MARGIN,
    thr: process.env.MTRAN_LLM_MOE_TOPK_THRESHOLD,
    minK: process.env.MTRAN_LLM_MOE_MIN_TOPK,
    strict: process.env.MTRAN_LLM_SPEC_STRICT_MARGIN,
    uncertain: process.env.MTRAN_LLM_SPEC_UNCERTAIN_MARGIN,
    fullPass: process.env.MTRAN_LLM_SPEC_FULL_PASS,
  };
  try {
    delete process.env.MTRAN_LLM_PREFIX_CACHE_CAPACITY;
    delete process.env.MTRAN_LLM_SPEC_JUDGE_MARGIN;
    delete process.env.MTRAN_LLM_MOE_TOPK_THRESHOLD;
    delete process.env.MTRAN_LLM_MOE_MIN_TOPK;
    delete process.env.MTRAN_LLM_SPEC_STRICT_MARGIN;
    delete process.env.MTRAN_LLM_SPEC_UNCERTAIN_MARGIN;
    delete process.env.MTRAN_LLM_SPEC_FULL_PASS;
    assert.deepEqual(resolveNativeLlmEnvDefaults(), {
      prefixCacheCapacity: 128,
      specJudgeMargin: 0,
      moeTopKThreshold: 1.0,
      moeMinTopK: 2,
      specJudgeStrictMargin: 0,
      specJudgeUncertainMargin: 0,
      specFullPassAccept: false,
    });

    process.env.MTRAN_LLM_PREFIX_CACHE_CAPACITY = '64';
    process.env.MTRAN_LLM_SPEC_JUDGE_MARGIN = '0.25';
    process.env.MTRAN_LLM_MOE_TOPK_THRESHOLD = '0.85';
    process.env.MTRAN_LLM_MOE_MIN_TOPK = '3';
    process.env.MTRAN_LLM_SPEC_STRICT_MARGIN = '0.5';
    process.env.MTRAN_LLM_SPEC_UNCERTAIN_MARGIN = '2.25';
    process.env.MTRAN_LLM_SPEC_FULL_PASS = '1';
    assert.deepEqual(resolveNativeLlmEnvDefaults(), {
      prefixCacheCapacity: 64,
      specJudgeMargin: 0.25,
      moeTopKThreshold: 0.85,
      moeMinTopK: 3,
      specJudgeStrictMargin: 0.5,
      specJudgeUncertainMargin: 2.25,
      specFullPassAccept: true,
    });

    process.env.MTRAN_LLM_PREFIX_CACHE_CAPACITY = '-5';
    process.env.MTRAN_LLM_SPEC_JUDGE_MARGIN = '-1';
    process.env.MTRAN_LLM_MOE_TOPK_THRESHOLD = '0';
    process.env.MTRAN_LLM_MOE_MIN_TOPK = '0';
    process.env.MTRAN_LLM_SPEC_STRICT_MARGIN = '-0.5';
    process.env.MTRAN_LLM_SPEC_UNCERTAIN_MARGIN = '-1';
    process.env.MTRAN_LLM_SPEC_FULL_PASS = 'invalid';
    assert.deepEqual(resolveNativeLlmEnvDefaults(), {
      prefixCacheCapacity: 128,
      specJudgeMargin: 0,
      moeTopKThreshold: 1.0,
      moeMinTopK: 2,
      specJudgeStrictMargin: 0,
      specJudgeUncertainMargin: 0,
      specFullPassAccept: false,
    });
  } finally {
    if (saved.cap === undefined) delete process.env.MTRAN_LLM_PREFIX_CACHE_CAPACITY;
    else process.env.MTRAN_LLM_PREFIX_CACHE_CAPACITY = saved.cap;
    if (saved.margin === undefined) delete process.env.MTRAN_LLM_SPEC_JUDGE_MARGIN;
    else process.env.MTRAN_LLM_SPEC_JUDGE_MARGIN = saved.margin;
    if (saved.thr === undefined) delete process.env.MTRAN_LLM_MOE_TOPK_THRESHOLD;
    else process.env.MTRAN_LLM_MOE_TOPK_THRESHOLD = saved.thr;
    if (saved.minK === undefined) delete process.env.MTRAN_LLM_MOE_MIN_TOPK;
    else process.env.MTRAN_LLM_MOE_MIN_TOPK = saved.minK;
    if (saved.strict === undefined) delete process.env.MTRAN_LLM_SPEC_STRICT_MARGIN;
    else process.env.MTRAN_LLM_SPEC_STRICT_MARGIN = saved.strict;
    if (saved.uncertain === undefined) delete process.env.MTRAN_LLM_SPEC_UNCERTAIN_MARGIN;
    else process.env.MTRAN_LLM_SPEC_UNCERTAIN_MARGIN = saved.uncertain;
    if (saved.fullPass === undefined) delete process.env.MTRAN_LLM_SPEC_FULL_PASS;
    else process.env.MTRAN_LLM_SPEC_FULL_PASS = saved.fullPass;
  }
});
