import * as ort from 'onnxruntime-node';
import { execFileSync, spawn, type ChildProcess } from 'node:child_process';
import { existsSync } from 'node:fs';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  createNativeLlmSession,
  hasNativeLlm,
  resolveNativeLlmEnvDefaults,
  type NativeLlmEnvDefaults,
} from '../core/native-llm.js';
import * as logger from '../logger/index.js';
import { normalizeGlossaryPairs, resolveHyMt3Language } from './languages.js';
import { prepareHyMt3Model, resolveHyMt3Variant } from './model-manager.js';
import {
  HyMt3Tokenizer,
  translateHtmlPreservingStructure,
  type SerializedHyMt3Tokenizer,
} from './tokenizer.js';
import type {
  GetSharedHyMt3EngineOptions,
  HyMt3ChatMessage,
  HyMt3ChatOptions,
  HyMt3ChatResult,
  HyMt3DeviceMode,
  HyMt3DraftBatchProvider,
  HyMt3DraftProvider,
  HyMt3DraftTokenBatchProvider,
  HyMt3DraftTokenResult,
  HyMt3GlossaryInput,
  HyMt3Provider,
  HyMt3RuntimeInfo,
  HyMt3RuntimeKind,
  HyMt3ServiceEngine,
  HyMt3ShortlistMode,
  HyMt3TranslateOptions,
  PreparedHyMt3Model,
} from './types.js';

const EMPTY_INT32 = new Int32Array(0);
const SAME_TOKENIZER_SHARED_BOUND = 120000;

interface TranslateBackendRequest {
  prefixIds?: Int32Array;
  suffixIds: Int32Array;
  shortlistIds?: Int32Array | null;
  penalizedIds?: Int32Array | null;
  eosTokenId: number;
  stopTokenIds?: number[];
  maxNewTokens?: number;
  repetitionPenalty: number;
  draftIds?: Int32Array | null;
  ngramSpeculative?: boolean;
  specDraftLen?: number;
  specJudgeMargin?: number;
  oneShotDraftPrefill?: boolean;
  moeTopKThreshold?: number;
  moeMinTopK?: number;
  specJudgeStrictMargin?: number;
  specJudgeUncertainMargin?: number;
  specFullPassAccept?: boolean;
}

interface TranslateBatchBackendItem {
  prefixIds?: Int32Array;
  suffixIds: Int32Array;
  shortlistIds?: Int32Array | null;
  draftIds?: Int32Array | null;
  maxNewTokens?: number;
}

interface TranslateBatchBackendRequest {
  sharedPrefixIds?: Int32Array;
  items: TranslateBatchBackendItem[];
  shortlistIds?: Int32Array | null;
  eosTokenId: number;
  stopTokenIds?: number[];
  repetitionPenalty: number;
  ngramSpeculative?: boolean;
  specDraftLen?: number;
  specJudgeMargin?: number;
  oneShotDraftPrefill?: boolean;
  moeTopKThreshold?: number;
  moeMinTopK?: number;
  specJudgeStrictMargin?: number;
  specJudgeUncertainMargin?: number;
  specFullPassAccept?: boolean;
}

interface LlmBackendSession {
  readonly provider: HyMt3Provider;
  readonly runtime: HyMt3RuntimeKind;
  readonly deviceName?: string;
  translate(req: TranslateBackendRequest): Promise<Int32Array>;
  translateBatch(req: TranslateBatchBackendRequest): Promise<Int32Array[]>;
  translateBatchWithStats?(req: TranslateBatchBackendRequest): Promise<{
    tokens: Int32Array[];
    meanMaxProb?: number;
    minMaxProb?: number;
    itemMeanMaxProbs?: Float32Array;
    itemMinMaxProbs?: Float32Array;
  }>;
  close(): Promise<void>;
}

export function hasNativeLlmAddon(): boolean {
  return hasNativeLlm();
}

export function defaultIntraOpThreads(): number {
  // Let DirectCpuLlmEngine::computeAutoCpuThreads() handle P-core / 6P+4E scheduling.
  return 0;
}

export function resolveEngineLlmTuning(
  overrides?: Partial<NativeLlmEnvDefaults>,
  hasDraftBatchProvider = false,
  isMoe = false
): NativeLlmEnvDefaults {
  const env = resolveNativeLlmEnvDefaults();
  const hasEnvThreshold = (process.env.MTRAN_LLM_MOE_TOPK_THRESHOLD?.trim() ?? '') !== '';
  const hasEnvMargin = (process.env.MTRAN_LLM_SPEC_JUDGE_MARGIN?.trim() ?? '') !== '';
  const hasEnvStrict = (process.env.MTRAN_LLM_SPEC_STRICT_MARGIN?.trim() ?? '') !== '';
  const hasEnvUncertain = (process.env.MTRAN_LLM_SPEC_UNCERTAIN_MARGIN?.trim() ?? '') !== '';
  const hasEnvFullPass = (process.env.MTRAN_LLM_SPEC_FULL_PASS?.trim() ?? '') !== '';
  const forcedZeroMargin = hasEnvMargin && env.specJudgeMargin === 0;
  // Lossless-calibrated Judge margins (keep FLORES/Unseen chrF++ >= baseline with specFullPassAccept off).
  const defaultCalib = hasDraftBatchProvider && !forcedZeroMargin;
  const defMid = isMoe ? 1.0 : 0.7;
  const defStrict = isMoe ? 0.5 : 0.45;
  const defUnc = isMoe ? 1.3 : 0.7;
  return {
    prefixCacheCapacity: overrides?.prefixCacheCapacity ?? env.prefixCacheCapacity,
    specJudgeMargin: overrides?.specJudgeMargin ?? (hasEnvMargin ? env.specJudgeMargin : (defaultCalib ? defMid : 0.0)),
    moeTopKThreshold: overrides?.moeTopKThreshold ?? (hasEnvThreshold ? env.moeTopKThreshold : 0.9),
    moeMinTopK: overrides?.moeMinTopK ?? env.moeMinTopK,
    specJudgeStrictMargin: overrides?.specJudgeStrictMargin ?? (hasEnvStrict ? env.specJudgeStrictMargin : (defaultCalib ? defStrict : 0.0)),
    specJudgeUncertainMargin: overrides?.specJudgeUncertainMargin ?? (hasEnvUncertain ? env.specJudgeUncertainMargin : (defaultCalib ? defUnc : 0.0)),
    specFullPassAccept: overrides?.specFullPassAccept ?? (hasEnvFullPass ? env.specFullPassAccept : false),
  };
}

function resolveGpuWorkerBinary(kind: 'cuda' | 'metal' | 'vulkan'): string | undefined {
  const exe = process.platform === 'win32' && (kind === 'cuda' || kind === 'vulkan')
    ? `hy-mt3-${kind}-worker.exe`
    : `hy-mt3-${kind}-worker`;
  const candidates = [
    fileURLToPath(new URL(`./${kind}/${exe}`, import.meta.url)),
    fileURLToPath(new URL(`../${kind}/${exe}`, import.meta.url)),
    fileURLToPath(new URL(`../../dist/${kind}/${exe}`, import.meta.url)),
    path.resolve(process.cwd(), 'dist', kind, exe),
  ];
  return candidates.find(p => existsSync(p));
}

export function probeGpuWorker(binPath: string): { ok: boolean; deviceName?: string } {
  try {
    const out = execFileSync(binPath, ['--check'], {
      encoding: 'utf8',
      timeout: 5000,
      stdio: ['ignore', 'pipe', 'pipe'],
    }).trim();
    if (out.startsWith('GPU_RUNTIME_OK')) {
      const deviceName = out.slice('GPU_RUNTIME_OK'.length).trim() || undefined;
      return { ok: true, deviceName };
    }
    return { ok: false };
  } catch {
    return { ok: false };
  }
}

export class GpuWorkerClient implements LlmBackendSession {
  readonly provider: HyMt3Provider;
  readonly runtime: HyMt3RuntimeKind;
  deviceName?: string;

  private proc: ChildProcess;
  private stdoutBuf: Buffer = Buffer.alloc(0);
  private pendingRead: {
    needed: number;
    resolve: (buf: Buffer) => void;
    reject: (err: Error) => void;
  } | null = null;
  private closed = false;
  private exitError: Error | null = null;
  private ioQueue: Promise<unknown> = Promise.resolve();

  private constructor(
    proc: ChildProcess,
    provider: 'cuda' | 'metal' | 'vulkan',
    deviceName?: string
  ) {
    this.proc = proc;
    this.provider = provider;
    this.runtime = provider === 'cuda' ? 'native-cuda' : provider === 'metal' ? 'native-metal' : 'native-vulkan';
    this.deviceName = deviceName;

    proc.stdout?.on('data', (chunk: Buffer) => {
      this.stdoutBuf = this.stdoutBuf.length === 0 ? chunk : Buffer.concat([this.stdoutBuf, chunk]);
      this.tryFulfill();
    });

    const onClose = (err?: Error) => {
      this.exitError = err ?? new Error(`${this.runtime} worker exited unexpectedly`);
      if (this.pendingRead) {
        const pending = this.pendingRead;
        this.pendingRead = null;
        pending.reject(this.exitError);
      }
    };

    proc.once('error', err => onClose(err));
    proc.once('exit', code => {
      if (!this.closed) {
        onClose(new Error(`${this.runtime} worker exited with code ${code}`));
      }
    });
  }

  private tryFulfill(): void {
    if (!this.pendingRead) return;
    if (this.stdoutBuf.length >= this.pendingRead.needed) {
      const pending = this.pendingRead;
      this.pendingRead = null;
      const out = this.stdoutBuf.subarray(0, pending.needed);
      this.stdoutBuf = this.stdoutBuf.subarray(pending.needed);
      pending.resolve(out);
    }
  }

  private readExact(bytes: number): Promise<Buffer> {
    if (bytes === 0) return Promise.resolve(Buffer.alloc(0));
    if (this.stdoutBuf.length >= bytes) {
      const out = this.stdoutBuf.subarray(0, bytes);
      this.stdoutBuf = this.stdoutBuf.subarray(bytes);
      return Promise.resolve(out);
    }
    if (this.exitError) {
      return Promise.reject(this.exitError);
    }
    return new Promise<Buffer>((resolve, reject) => {
      this.pendingRead = { needed: bytes, resolve, reject };
    });
  }

  private async readU32(): Promise<number> {
    const b = await this.readExact(4);
    return b.readUInt32LE(0);
  }

  private writeStdin(buf: Buffer): Promise<void> {
    return new Promise((resolve, reject) => {
      if (!this.proc.stdin || this.proc.stdin.destroyed) {
        reject(new Error(`${this.runtime} stdin is closed`));
        return;
      }
      this.proc.stdin.write(buf, err => (err ? reject(err) : resolve()));
    });
  }

  static async spawn(
    binPath: string,
    provider: 'cuda' | 'metal' | 'vulkan',
    modelDir: string,
    memLimitMb = 0
  ): Promise<GpuWorkerClient> {
    const args = memLimitMb > 0 ? [modelDir, String(memLimitMb)] : [modelDir];
    const proc = spawn(binPath, args, {
      stdio: ['pipe', 'pipe', 'pipe'],
    });

    const client = new GpuWorkerClient(proc, provider);
    try {
      const status = await client.readU32();
      const strLen = await client.readU32();
      const msg = (await client.readExact(strLen)).toString('utf8');
      if (status !== 0) {
        throw new Error(`${provider} worker init failed: ${msg}`);
      }
      client.deviceName = msg;
      return client;
    } catch (error) {
      await client.close().catch(() => {});
      throw error;
    }
  }

  private runSerialized<T>(fn: () => Promise<T>): Promise<T> {
    const next = this.ioQueue.then(fn, fn);
    this.ioQueue = next.catch(() => {});
    return next;
  }

  translate(req: TranslateBackendRequest): Promise<Int32Array> {
    return this.runSerialized(async () => {
      const prefix = req.prefixIds ?? new Int32Array(0);
      const suffix = req.suffixIds;
      const shortlist = req.shortlistIds ?? new Int32Array(0);
      const draft = req.draftIds ?? new Int32Array(0);
      const stop = req.stopTokenIds ?? [req.eosTokenId];
      const specDraftLen = Math.max(0, Math.min(64, req.specDraftLen ?? 8));
      const specJudgeMargin = req.specJudgeMargin ?? 0;
      const moeTopKThreshold = req.moeTopKThreshold ?? 1.0;
      const moeMinTopK = req.moeMinTopK && req.moeMinTopK > 0 ? req.moeMinTopK : 2;
      const oneShotDraftPrefill = req.oneShotDraftPrefill ?? true;
      const specJudgeStrictMargin = req.specJudgeStrictMargin ?? 0;
      const specJudgeUncertainMargin = req.specJudgeUncertainMargin ?? 0;
      const specFullPassAccept = req.specFullPassAccept ?? false;
      const hasExtTrailer =
        specJudgeMargin !== 0 ||
        moeTopKThreshold !== 1.0 ||
        moeMinTopK !== 2 ||
        !oneShotDraftPrefill;
      const hasExtSpecTrailer =
        specJudgeStrictMargin !== 0 ||
        specJudgeUncertainMargin !== 0 ||
        specFullPassAccept;

      const headerBytes =
        4 + // cmd
        4 + prefix.length * 4 +
        4 + suffix.length * 4 +
        4 + shortlist.length * 4 +
        4 + draft.length * 4 +
        4 + stop.length * 4 +
        4 + // eosTokenId
        4 + // maxNewTokens
        4 + // repetitionPenalty
        4 + // flags
        (hasExtTrailer ? 16 : 0) +
        (hasExtSpecTrailer ? 12 : 0);

      const buf = Buffer.allocUnsafe(headerBytes);
      let off = 0;
      const writeU32 = (v: number) => { buf.writeUInt32LE(v >>> 0, off); off += 4; };
      const writeI32 = (v: number) => { buf.writeInt32LE(v | 0, off); off += 4; };
      const writeI32Arr = (arr: ArrayLike<number>) => {
        writeU32(arr.length);
        for (let i = 0; i < arr.length; i++) writeI32(arr[i]);
      };

      writeU32(1); // cmd = translate
      writeI32Arr(prefix);
      writeI32Arr(suffix);
      writeI32Arr(shortlist);
      writeI32Arr(draft);
      writeI32Arr(stop);
      writeI32(req.eosTokenId);
      writeU32(req.maxNewTokens ?? 2048);
      buf.writeFloatLE(Math.fround(req.repetitionPenalty), off);
      off += 4;
      const flags =
        (req.ngramSpeculative === false ? 0 : 1) |
        (hasExtTrailer ? 2 : 0) |
        (specDraftLen === 0 ? 4 : 0) |
        (hasExtSpecTrailer ? 16 : 0) |
        ((specDraftLen & 0xff) << 8);
      writeU32(flags);
      if (hasExtTrailer) {
        buf.writeFloatLE(Math.fround(specJudgeMargin), off); off += 4;
        buf.writeFloatLE(Math.fround(moeTopKThreshold), off); off += 4;
        writeU32(moeMinTopK);
        writeU32(oneShotDraftPrefill ? 1 : 0);
      }
      if (hasExtSpecTrailer) {
        buf.writeFloatLE(Math.fround(specJudgeStrictMargin), off); off += 4;
        buf.writeFloatLE(Math.fround(specJudgeUncertainMargin), off); off += 4;
        writeU32(specFullPassAccept ? 1 : 0);
      }

      await this.writeStdin(buf);

      const status = await this.readU32();
      if (status !== 0) {
        const errLen = await this.readU32();
        const errMsg = (await this.readExact(errLen)).toString('utf8');
        throw new Error(`${this.runtime} translate failed: ${errMsg}`);
      }

      const outLen = await this.readU32();
      const outBuf = await this.readExact(outLen * 4);
      // Read trailing stats: prefixHit, forwardCalls, acceptedDraftTokens, prefillMs, decodeMs (5 * 4 = 20B)
      await this.readExact(20);

      const out = new Int32Array(outLen);
      for (let i = 0; i < outLen; i++) {
        out[i] = outBuf.readInt32LE(i * 4);
      }
      return out;
    });
  }

  translateBatch(req: TranslateBatchBackendRequest): Promise<Int32Array[]> {
    return this.translateBatchInternal(req, false).then(r => r.tokens);
  }

  translateBatchWithStats(req: TranslateBatchBackendRequest): Promise<{
    tokens: Int32Array[];
    meanMaxProb?: number;
    minMaxProb?: number;
    itemMeanMaxProbs?: Float32Array;
    itemMinMaxProbs?: Float32Array;
  }> {
    return this.translateBatchInternal(req, true);
  }

  private translateBatchInternal(
    req: TranslateBatchBackendRequest,
    returnProbStats: boolean
  ): Promise<{
    tokens: Int32Array[];
    meanMaxProb?: number;
    minMaxProb?: number;
    itemMeanMaxProbs?: Float32Array;
    itemMinMaxProbs?: Float32Array;
  }> {
    if (req.items.length === 0) {
      return Promise.resolve({ tokens: [] });
    }
    return this.runSerialized(async () => {
      const prefix = req.sharedPrefixIds ?? new Int32Array(0);
      const shortlist = req.shortlistIds ?? new Int32Array(0);
      const stop = req.stopTokenIds ?? [req.eosTokenId];
      const batchSize = req.items.length;
      const specDraftLen = Math.max(0, Math.min(64, req.specDraftLen ?? 8));
      const specJudgeMargin = req.specJudgeMargin ?? 0;
      const moeTopKThreshold = req.moeTopKThreshold ?? 1.0;
      const moeMinTopK = req.moeMinTopK && req.moeMinTopK > 0 ? req.moeMinTopK : 2;
      const oneShotDraftPrefill = req.oneShotDraftPrefill ?? true;
      const specJudgeStrictMargin = req.specJudgeStrictMargin ?? 0;
      const specJudgeUncertainMargin = req.specJudgeUncertainMargin ?? 0;
      const specFullPassAccept = req.specFullPassAccept ?? false;
      const hasPerItemMeta = req.items.some(
        it => (it.prefixIds !== undefined && it.prefixIds.length > 0) || (it.shortlistIds !== undefined && it.shortlistIds !== null)
      );
      const hasExtTrailer =
        specJudgeMargin !== 0 ||
        moeTopKThreshold !== 1.0 ||
        moeMinTopK !== 2 ||
        !oneShotDraftPrefill;
      const hasExtSpecTrailer =
        specJudgeStrictMargin !== 0 ||
        specJudgeUncertainMargin !== 0 ||
        specFullPassAccept;

      let totalBytes =
        4 + // cmd = 3
        4 + // batchSize
        4 + prefix.length * 4 +
        4 + shortlist.length * 4 +
        4 + stop.length * 4 +
        4 + // eosTokenId
        4 + // repPenalty
        4 + // flags
        (hasExtTrailer ? 16 : 0) +
        (hasExtSpecTrailer ? 12 : 0);
      for (const item of req.items) {
        totalBytes += 4 + item.suffixIds.length * 4 + 4 + (item.draftIds?.length ?? 0) * 4 + 4;
        if (hasPerItemMeta) {
          totalBytes += 4 + (item.prefixIds?.length ?? 0) * 4 + 4 + (item.shortlistIds?.length ?? 0) * 4;
        }
      }

      const buf = Buffer.allocUnsafe(totalBytes);
      let off = 0;
      const writeU32 = (v: number) => { buf.writeUInt32LE(v >>> 0, off); off += 4; };
      const writeI32 = (v: number) => { buf.writeInt32LE(v | 0, off); off += 4; };
      const writeI32Arr = (arr: ArrayLike<number>) => {
        writeU32(arr.length);
        for (let i = 0; i < arr.length; i++) writeI32(arr[i]);
      };

      writeU32(3); // cmd = translateBatch
      writeU32(batchSize);
      writeI32Arr(prefix);
      writeI32Arr(shortlist);
      writeI32Arr(stop);
      writeI32(req.eosTokenId);
      buf.writeFloatLE(Math.fround(req.repetitionPenalty), off);
      off += 4;
      const flags =
        (req.ngramSpeculative === false ? 0 : 1) |
        (hasExtTrailer ? 2 : 0) |
        (specDraftLen === 0 ? 4 : 0) |
        (hasPerItemMeta ? 8 : 0) |
        (hasExtSpecTrailer ? 16 : 0) |
        (returnProbStats ? 32 : 0) |
        ((specDraftLen & 0xff) << 8);
      writeU32(flags);

      for (const item of req.items) {
        writeI32Arr(item.suffixIds);
        writeI32Arr(item.draftIds ?? new Int32Array(0));
        writeU32(item.maxNewTokens ?? 2048);
        if (hasPerItemMeta) {
          writeI32Arr(item.prefixIds ?? new Int32Array(0));
          writeI32Arr(item.shortlistIds ?? new Int32Array(0));
        }
      }
      if (hasExtTrailer) {
        buf.writeFloatLE(Math.fround(specJudgeMargin), off); off += 4;
        buf.writeFloatLE(Math.fround(moeTopKThreshold), off); off += 4;
        writeU32(moeMinTopK);
        writeU32(oneShotDraftPrefill ? 1 : 0);
      }
      if (hasExtSpecTrailer) {
        buf.writeFloatLE(Math.fround(specJudgeStrictMargin), off); off += 4;
        buf.writeFloatLE(Math.fround(specJudgeUncertainMargin), off); off += 4;
        writeU32(specFullPassAccept ? 1 : 0);
      }

      await this.writeStdin(buf);

      const status = await this.readU32();
      if (status !== 0) {
        const errLen = await this.readU32();
        const errMsg = (await this.readExact(errLen)).toString('utf8');
        throw new Error(`${this.runtime} translateBatch failed: ${errMsg}`);
      }

      const respBatchSize = await this.readU32();
      const results: Int32Array[] = new Array(respBatchSize);
      for (let b = 0; b < respBatchSize; b++) {
        const outLen = await this.readU32();
        const outBuf = await this.readExact(outLen * 4);
        const out = new Int32Array(outLen);
        for (let i = 0; i < outLen; i++) {
          out[i] = outBuf.readInt32LE(i * 4);
        }
        results[b] = out;
      }
      // Read trailing stats: prefixHit, forwardCalls, acceptedDrafts, prefillMs, decodeMs (5 * 4 = 20B)
      await this.readExact(20);
      if (!returnProbStats) {
        return { tokens: results };
      }

      const probBuf = await this.readExact(respBatchSize * 8);
      const itemMinMaxProbs = new Float32Array(respBatchSize);
      const itemMeanMaxProbs = new Float32Array(respBatchSize);
      let globalMin = 1.0;
      let weightedSum = 0.0;
      let totalTokens = 0;
      for (let b = 0; b < respBatchSize; b++) {
        const mn = probBuf.readFloatLE(b * 8);
        const av = probBuf.readFloatLE(b * 8 + 4);
        itemMinMaxProbs[b] = mn;
        itemMeanMaxProbs[b] = av;
        if (results[b].length > 0 && av > 0) {
          globalMin = Math.min(globalMin, mn);
          weightedSum += av * results[b].length;
          totalTokens += results[b].length;
        }
      }
      return {
        tokens: results,
        minMaxProb: totalTokens > 0 ? globalMin : 1.0,
        meanMaxProb: totalTokens > 0 ? weightedSum / totalTokens : 0.0,
        itemMinMaxProbs,
        itemMeanMaxProbs,
      };
    });
  }

  async close(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    try {
      const shutdown = Buffer.allocUnsafe(4);
      shutdown.writeUInt32LE(2, 0);
      await this.writeStdin(shutdown).catch(() => {});
      this.proc.stdin?.end();
    } catch {
      // ignore
    }
    await new Promise<void>(resolve => {
      if (this.proc.exitCode !== null || this.proc.killed) {
        resolve();
        return;
      }
      const timer = setTimeout(() => {
        try { this.proc.kill('SIGKILL'); } catch { /* ignore */ }
        resolve();
      }, 2000);
      this.proc.once('exit', () => {
        clearTimeout(timer);
        resolve();
      });
    });
  }
}

async function createOrtSession(
  prepared: PreparedHyMt3Model,
  onnxPath: string,
  provider: HyMt3Provider,
  cpuThreads: number
): Promise<LlmBackendSession> {
  const session = await ort.InferenceSession.create(onnxPath, {
    executionProviders: [provider],
    intraOpNumThreads: cpuThreads,
    interOpNumThreads: 1,
    graphOptimizationLevel: 'all',
    enableMemPattern: !['dml', 'webgpu'].includes(provider),
  });
  const L = prepared.config.numHiddenLayers;
  const kvHeads = prepared.config.numKeyValueHeads;
  const headDim = prepared.config.headDim;
  const needsShortlist = session.inputNames.includes('shortlist_ids');
  const needsPenalized = session.inputNames.includes('penalized_ids');

  const runTranslate = async (req: TranslateBackendRequest): Promise<Int32Array> => {
    const prefixLen = req.prefixIds?.length ?? 0;
    const suffixLen = req.suffixIds.length;
    const promptLen = prefixLen + suffixLen;
    const maxNew = Math.max(1, req.maxNewTokens ?? 2048);
    const maxSeq = Math.max(512, promptLen + maxNew + 16);

    const prompt = new BigInt64Array(promptLen);
    if (req.prefixIds) {
      for (let i = 0; i < prefixLen; i++) prompt[i] = BigInt(req.prefixIds[i]);
    }
    for (let i = 0; i < suffixLen; i++) prompt[prefixLen + i] = BigInt(req.suffixIds[i]);

    const kvElemCount = kvHeads * maxSeq * headDim;
    const pastKeys = Array.from({ length: L }, () => new Float32Array(kvElemCount));
    const pastValues = Array.from({ length: L }, () => new Float32Array(kvElemCount));
    const kvShape = [1, kvHeads, maxSeq, headDim];

    const stopSet = new Set<number>([req.eosTokenId]);
    if (req.stopTokenIds) {
      for (let i = 0; i < req.stopTokenIds.length; i++) stopSet.add(Number(req.stopTokenIds[i]));
    }

    const emptyShortlist = needsShortlist
      ? new ort.Tensor(
          'int32',
          req.shortlistIds && req.shortlistIds.length > 0 ? req.shortlistIds : new Int32Array(0),
          [req.shortlistIds?.length ?? 0]
        )
      : null;
    const emptyPen = needsPenalized
      ? new ort.Tensor(
          'int32',
          req.penalizedIds && req.penalizedIds.length > 0 ? req.penalizedIds : new Int32Array(0),
          [req.penalizedIds?.length ?? 0]
        )
      : null;

    const runStep = async (stepIds: BigInt64Array, startPos: number) => {
      const s = stepIds.length;
      const posArr = new BigInt64Array(s);
      for (let i = 0; i < s; i++) posArr[i] = BigInt(startPos + i);

      const stepInputs: ort.Tensor[] = [];
      const inputIdsT = new ort.Tensor('int64', stepIds, [1, s]);
      const posIdsT = new ort.Tensor('int64', posArr, [1, s]);
      const seqlensT = new ort.Tensor('int32', Int32Array.of(startPos + s - 1), [1]);
      const totalSeqT = new ort.Tensor('int32', Int32Array.of(startPos + s), [1]);
      stepInputs.push(inputIdsT, posIdsT, seqlensT, totalSeqT);

      const feeds: Record<string, ort.Tensor> = {
        input_ids: inputIdsT,
        pos_ids: posIdsT,
        seqlens_k: seqlensT,
        total_seqlen: totalSeqT,
      };
      if (emptyShortlist) feeds.shortlist_ids = emptyShortlist;
      if (emptyPen) feeds.penalized_ids = emptyPen;
      for (let l = 0; l < L; l++) {
        const pkT = new ort.Tensor('float32', pastKeys[l], kvShape);
        const pvT = new ort.Tensor('float32', pastValues[l], kvShape);
        stepInputs.push(pkT, pvT);
        feeds[`past_key_${l}`] = pkT;
        feeds[`past_value_${l}`] = pvT;
      }
      const out = await session.run(feeds);
      try {
        for (let l = 0; l < L; l++) {
          const pk = out[`present_key_${l}`]?.data as Float32Array | undefined;
          const pv = out[`present_value_${l}`]?.data as Float32Array | undefined;
          if (pk && pk !== pastKeys[l]) pastKeys[l].set(pk);
          if (pv && pv !== pastValues[l]) pastValues[l].set(pv);
        }
        const nextTokens = out.next_tokens.data as BigInt64Array;
        return Number(nextTokens[s - 1]);
      } finally {
        for (const t of stepInputs) t.dispose();
        for (const t of Object.values(out)) t.dispose();
      }
    };

    try {
      const generated: number[] = [];
      let nextTok = await runStep(prompt, 0);
      let pastLen = promptLen;
      while (!stopSet.has(nextTok) && generated.length < maxNew) {
        generated.push(nextTok);
        if (generated.length >= maxNew) break;
        nextTok = await runStep(BigInt64Array.of(BigInt(nextTok)), pastLen);
        pastLen += 1;
      }
      return Int32Array.from(generated);
    } finally {
      emptyShortlist?.dispose();
      emptyPen?.dispose();
    }
  };

  return {
    provider,
    runtime: provider === 'cpu' ? 'ort-cpu' : 'ort-gpu',
    translate: runTranslate,
    async translateBatch(req) {
      const results: Int32Array[] = [];
      for (const item of req.items) {
        results.push(
          await runTranslate({
            prefixIds: item.prefixIds ?? req.sharedPrefixIds,
            suffixIds: item.suffixIds,
            shortlistIds: item.shortlistIds !== undefined ? item.shortlistIds : req.shortlistIds,
            penalizedIds: null,
            eosTokenId: req.eosTokenId,
            stopTokenIds: req.stopTokenIds,
            maxNewTokens: item.maxNewTokens,
            repetitionPenalty: req.repetitionPenalty,
            draftIds: item.draftIds,
            ngramSpeculative: req.ngramSpeculative,
            specDraftLen: req.specDraftLen,
            specJudgeMargin: req.specJudgeMargin,
            oneShotDraftPrefill: req.oneShotDraftPrefill,
          })
        );
      }
      return results;
    },
    close: () => session.release(),
  };
}

function splitOuterWhitespace(text: string): { before: string; content: string; after: string } | null {
  const match = text.match(/^(\s*)([\s\S]*?)(\s*)$/);
  if (!match || !match[2]) return null;
  return { before: match[1], content: match[2], after: match[3] };
}

const CJK_DRAFT_NORM_LANGS = new Set(['zh-Hans', 'zh-Hant', 'yue', 'ja']);

export function normalizeBergamotCjkDraft(text: string, toLang: string): string {
  const normTo = resolveHyMt3Language(toLang)?.code ?? toLang;
  if (!text || !CJK_DRAFT_NORM_LANGS.has(normTo) || !/[\u4e00-\u9fff\u3040-\u30ff]/.test(text)) return text;
  return text
    .replace(/([\u4e00-\u9fff\u3040-\u30ff])\s+([\u4e00-\u9fff\u3040-\u30ff])/g, '$1$2')
    .replace(/([\u4e00-\u9fff\u3040-\u30ffA-Za-z0-9)])\s*,\s*(?!\d)(?=$|[\u4e00-\u9fff\u3040-\u30ff\sA-Za-z0-9])/g, '$1，')
    .replace(/([\u4e00-\u9fff\u3040-\u30ffA-Za-z0-9)])\s*\.\s*(?=$|[\u4e00-\u9fff\u3040-\u30ff\s])/g, '$1。')
    .replace(/([\u4e00-\u9fff\u3040-\u30ffA-Za-z0-9)])\s*\?\s*(?=$|[\u4e00-\u9fff\u3040-\u30ff\s])/g, '$1？')
    .replace(/([\u4e00-\u9fff\u3040-\u30ffA-Za-z0-9)])\s*!\s*(?=$|[\u4e00-\u9fff\u3040-\u30ff\s])/g, '$1！')
    .replace(/([\u4e00-\u9fff\u3040-\u30ff])\s*:\s*/g, '$1：')
    .replace(/([\u4e00-\u9fff\u3040-\u30ffA-Za-z0-9)])\s*;\s*(?=$|[\u4e00-\u9fff\u3040-\u30ff\s])/g, '$1；')
    .replace(/([，。？！：；、])\s+/g, '$1');
}

export function shouldUseBergamotFastPath(
  item: {
    fromLang: string;
    toLang: string;
    content: string;
    glossary?: HyMt3GlossaryInput;
    context?: string;
    chatPrefixIds?: Int32Array;
  },
  draftText: string
): boolean {
  if (item.chatPrefixIds || item.context?.trim()) return false;
  if (item.glossary) {
    if (Array.isArray(item.glossary) ? item.glossary.length > 0 : Object.keys(item.glossary).length > 0) {
      return false;
    }
  }
  const normFrom = resolveHyMt3Language(item.fromLang)?.code ?? item.fromLang;
  const normTo = resolveHyMt3Language(item.toLang)?.code ?? item.toLang;
  if (!normFrom || !normTo || normFrom === 'auto' || normFrom === normTo || normTo !== 'en') return false;

  const src = item.content.trim();
  const out = draftText.trim();
  if (!src || !out) return false;
  // Exclude numbers, URLs/paths/emails, code tokens, quotes, brackets across all pairs
  if (/[0-9`{}[\]()<>\\/|+=@#^*~"“”'‘’「」『』【】《》]/.test(src)) return false;
  if ((src.match(/[，。；！？,.;!?、：:]/g) ?? []).length > 2) return false;

  // Strictly verified +chrF++ / zero-loss Bergamot fast-path pairs (ko->en, fr->en); zh->en/ja->en need LLM verification.
  if (normFrom === 'ko') {
    if (src.length > 90 || /[A-Za-z]/.test(src)) return false;
    if (/[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]/.test(out)) return false;
    return out.length >= 2 && out.length <= Math.max(24, src.length * 4.5);
  }
  if (normFrom === 'fr') {
    const words = src.split(/\s+/);
    if (src.length > 100 || words.length > 16) return false;
    return out.length >= 2 && out.length <= Math.max(24, src.length * 2.5);
  }

  return false;
}

const sentenceSegmenter = new Intl.Segmenter(undefined, { granularity: 'sentence' });

interface SegmentInput {
  before: string;
  content: string;
  after: string;
  sourceIds: Int32Array;
}

interface CoalesceItem extends SegmentInput {
  fromLang: string;
  toLang: string;
  glossary?: HyMt3GlossaryInput;
  context?: string;
  chatPrefixIds?: Int32Array;
  targetLangHint?: string;
  preEncodedSuffixIds?: Int32Array;
  maxTokens?: number;
  repetitionPenalty?: number;
  enqueuedWave?: number;
  resolve: (out: string) => void;
  reject: (err: unknown) => void;
  onChatComplete?: (text: string, completionTokens: number) => void;
  onTokensComplete?: (tokens: Int32Array, text: string, meanMaxProb?: number, minMaxProb?: number) => void;
}

interface WaveSpec {
  kind: 'translate' | 'chat';
  items: CoalesceItem[];
}

interface CoalesceGroup extends WaveSpec {}

interface PreparedWave {
  items: CoalesceItem[];
  order: number[];
  repetitionPenalty: number;
  singleRequest?: TranslateBackendRequest;
  batchRequest?: TranslateBatchBackendRequest;
}

function int32ArraysEqual(a: Int32Array | undefined, b: Int32Array | undefined): boolean {
  if (a === b) return true;
  if (!a || !b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

export class HyMt3EngineImpl implements HyMt3ServiceEngine {
  readonly identity: string;
  readonly backend: HyMt3RuntimeInfo;
  public lastActiveAt = Date.now();

  private readonly maxBatch: number;
  private readonly llmTuningOverrides?: Partial<NativeLlmEnvDefaults>;
  private readonly shortlistMode?: HyMt3ShortlistMode;
  private closing = false;
  private closed?: Promise<void>;
  private draftProvider?: HyMt3DraftProvider;
  private draftBatchProvider?: HyMt3DraftBatchProvider;
  private draftTokenIdsBatchProvider?: HyMt3DraftTokenBatchProvider;
  private cascadeConfidenceThreshold: number;
  private cascadeMeanConfidenceThreshold: number;
  private readonly pendingGroups = new Map<string, CoalesceGroup>();
  private readonly groupQueue: string[] = [];
  private drainImmediate: ReturnType<typeof setImmediate> | null = null;
  private prepRunning = false;
  private prepPromise: Promise<void> | null = null;
  private preppedWave: PreparedWave | null = null;
  private hwRunning = false;
  private hwPromise: Promise<void> | null = null;
  private waveSerial = 0;
  private shortlistScratchWords: Uint32Array | null = null;

  get busy(): boolean {
    return this.hwRunning || this.prepRunning || this.preppedWave !== null || this.groupQueue.length > 0;
  }

  constructor(
    private readonly prepared: PreparedHyMt3Model,
    private readonly tokenizer: HyMt3Tokenizer,
    private readonly session: LlmBackendSession,
    runtimeInfo: HyMt3RuntimeInfo,
    draftProvider?: HyMt3DraftProvider,
    draftBatchProvider?: HyMt3DraftBatchProvider,
    llmTuningOverrides?: Partial<NativeLlmEnvDefaults>,
    extraOptions?: {
      shortlistMode?: HyMt3ShortlistMode;
      draftTokenIdsBatchProvider?: HyMt3DraftTokenBatchProvider;
      cascadeConfidenceThreshold?: number;
    }
  ) {
    this.identity = prepared.identity;
    this.backend = runtimeInfo;
    this.draftProvider = draftProvider;
    this.draftBatchProvider = draftBatchProvider;
    this.llmTuningOverrides = llmTuningOverrides;
    this.shortlistMode = extraOptions?.shortlistMode;
    this.draftTokenIdsBatchProvider = extraOptions?.draftTokenIdsBatchProvider;
    const envSkipRaw = process.env.MTRAN_HY_MT3_CASCADE_SKIP_PROB?.trim();
    const envSkipMeanRaw = process.env.MTRAN_HY_MT3_CASCADE_SKIP_MEAN_PROB?.trim();
    const envSkip = envSkipRaw ? Number(envSkipRaw) : NaN;
    const envSkipMean = envSkipMeanRaw ? Number(envSkipMeanRaw) : NaN;
    if (extraOptions?.cascadeConfidenceThreshold !== undefined) {
      this.cascadeConfidenceThreshold = extraOptions.cascadeConfidenceThreshold;
      this.cascadeMeanConfidenceThreshold = Number.isFinite(envSkipMean) && envSkipMean > 0 ? envSkipMean : 0;
    } else if (envSkipRaw !== undefined && Number.isFinite(envSkip)) {
      this.cascadeConfidenceThreshold = envSkip;
      this.cascadeMeanConfidenceThreshold = Number.isFinite(envSkipMean) && envSkipMean > 0 ? envSkipMean : 0;
    } else {
      // Lossless default calibrated from 1.8B->30B Unseen-30 prob curves (keeps all pairs >= baseline).
      this.cascadeConfidenceThreshold = 0.75;
      this.cascadeMeanConfidenceThreshold = Number.isFinite(envSkipMean) && envSkipMean > 0 ? envSkipMean : 0.96;
    }
    this.maxBatch =
      runtimeInfo.runtime === 'native-llm' ||
      runtimeInfo.runtime === 'native-cuda' ||
      runtimeInfo.runtime === 'native-metal' ||
      runtimeInfo.runtime === 'native-vulkan'
        ? 64
        : 32;
  }

  setDraftProvider(provider?: HyMt3DraftProvider): void {
    this.draftProvider = provider;
  }

  setDraftBatchProvider(provider?: HyMt3DraftBatchProvider): void {
    this.draftBatchProvider = provider;
  }

  setDraftTokenIdsBatchProvider(provider?: HyMt3DraftTokenBatchProvider): void {
    this.draftTokenIdsBatchProvider = provider;
  }

  setCascadeConfidenceThreshold(threshold?: number): void {
    if (threshold !== undefined && Number.isFinite(threshold)) {
      this.cascadeConfidenceThreshold = threshold;
    }
  }

  private resolveLlmTuning(): NativeLlmEnvDefaults {
    return resolveEngineLlmTuning(
      this.llmTuningOverrides,
      Boolean(this.draftBatchProvider || this.draftTokenIdsBatchProvider),
      this.prepared.config.arch === 'hunyuan-moe'
    );
  }

  private resolveShortlistModeOverride(): HyMt3ShortlistMode | undefined {
    const envMode = process.env.MTRAN_LLM_CJK_SHORTLIST?.trim().toLowerCase();
    return (
      this.shortlistMode ??
      (envMode === 'safe' || envMode === 'tight' || envMode === 'lexical' ? envMode : undefined)
    );
  }

  private wantsAutoKoreanLex(toLang: string): boolean {
    if (this.resolveShortlistModeOverride() !== undefined) return false;
    if (this.prepared.config.arch === 'hunyuan-moe') return false;
    return resolveHyMt3Language(toLang)?.script === 'hang';
  }

  private needsLexicalShortlist(toLang: string, fromLang?: string): boolean {
    const resolved = this.resolveShortlistModeOverride();
    if (resolved === 'lexical' || resolved === 'tight') return true;
    if (resolved === 'safe') return false;
    if (this.prepared.config.arch === 'hunyuan-moe') return false;
    if (resolveHyMt3Language(toLang)?.script !== 'hang') return false;
    return Boolean(fromLang && fromLang !== 'auto' && this.tokenizer.hasLexBridge(fromLang, toLang));
  }

  private ensureDraftIdsInShortlist(
    shortlist: Int32Array | null,
    draftIdsList: ReadonlyArray<Int32Array | null | undefined>
  ): Int32Array | null {
    if (!shortlist || shortlist.length === 0 || draftIdsList.length === 0) return shortlist;
    const vocabSize = this.tokenizer.vocabSize;
    if (vocabSize <= 0) return shortlist;

    let anyDraftToken = false;
    for (let d = 0; d < draftIdsList.length; d++) {
      const ids = draftIdsList[d];
      if (ids && ids.length > 0) {
        anyDraftToken = true;
        break;
      }
    }
    if (!anyDraftToken) return shortlist;

    const neededWords = (vocabSize + 31) >>> 5;
    const words =
      this.shortlistScratchWords && this.shortlistScratchWords.length >= neededWords
        ? this.shortlistScratchWords
        : (this.shortlistScratchWords = new Uint32Array(neededWords));
    words.fill(0, 0, neededWords);
    for (let i = 0; i < shortlist.length; i++) {
      const id = shortlist[i];
      if (id >= 0 && id < vocabSize) words[id >>> 5] |= 1 << (id & 31);
    }

    const missing: number[] = [];
    for (let d = 0; d < draftIdsList.length; d++) {
      const ids = draftIdsList[d];
      if (!ids) continue;
      for (let j = 0; j < ids.length; j++) {
        const id = ids[j];
        if (id < 0 || id >= vocabSize) continue;
        const w = id >>> 5;
        const bit = 1 << (id & 31);
        if ((words[w] & bit) === 0) {
          words[w] |= bit;
          missing.push(id);
        }
      }
    }
    if (missing.length === 0) return shortlist;

    const merged = new Int32Array(shortlist.length + missing.length);
    merged.set(shortlist, 0);
    for (let i = 0; i < missing.length; i++) {
      merged[shortlist.length + i] = missing[i];
    }
    return merged;
  }

  private resolveAdaptiveSpecDraftLen(
    batchSize: number,
    hasDraft: boolean,
    isGpu: boolean,
    draftCount = hasDraft ? batchSize : 0
  ): number {
    if (!hasDraft) {
      if (isGpu) return 8;
      if (batchSize <= 8) return 8;
      if (batchSize <= 16) return 4;
      return 0;
    }
    if (isGpu) {
      return batchSize <= 16 ? 32 : 24;
    }
    if (batchSize >= 12 && draftCount * 2 < batchSize) {
      return 8;
    }
    if (this.prepared.config.arch === 'hunyuan-moe') {
      if (this.draftTokenIdsBatchProvider) {
        if (batchSize <= 8) return 48;
        if (batchSize <= 16) return 32;
        return 24;
      }
      return batchSize <= 3 ? 8 : 16;
    }
    if (batchSize <= 4) return 48;
    if (batchSize <= 16) return 32;
    if (batchSize <= 32) return 24;
    return 16;
  }

  private async preloadLexBridgesForItems(items: ReadonlyArray<CoalesceItem>): Promise<void> {
    if (items.length === 0) return;
    const seen = new Set<string>();
    const pairs: Array<{ from: string; to: string }> = [];
    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      if (!it.fromLang || it.fromLang === 'auto' || !it.toLang || it.toLang === 'auto') continue;
      if (!this.needsLexicalShortlist(it.toLang, it.fromLang) && !this.wantsAutoKoreanLex(it.toLang)) continue;
      const k = `${it.fromLang}\0${it.toLang}`;
      if (seen.has(k)) continue;
      seen.add(k);
      if (!this.tokenizer.hasLexBridge(it.fromLang, it.toLang)) {
        pairs.push({ from: it.fromLang, to: it.toLang });
      }
    }
    const searchDirs = [this.prepared.directory, path.dirname(this.prepared.directory)];
    if (pairs.length === 1) {
      await this.tokenizer.preloadLexBridge(pairs[0].from, pairs[0].to, searchDirs);
    } else if (pairs.length > 1) {
      await Promise.all(pairs.map(p => this.tokenizer.preloadLexBridge(p.from, p.to, searchDirs)));
    }
  }

  private buildGroupedShortlists(
    items: ReadonlyArray<CoalesceItem>,
    getLang: (item: CoalesceItem) => string | undefined,
    draftTexts?: ReadonlyArray<string | undefined>
  ): Map<string, Int32Array | null> {
    const byLang = new Map<
      string,
      {
        rawLang: string;
        fromLang: string;
        totalLen: number;
        indices: number[];
        sourceTexts: string[];
        drafts: string[];
        useDynamic: boolean;
      }
    >();
    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      const rawLang = getLang(it);
      if (!rawLang) continue;
      const normLang = resolveHyMt3Language(rawLang)?.code ?? rawLang;
      const itemUseDynamic = this.needsLexicalShortlist(rawLang, it.fromLang);
      let bucket = byLang.get(normLang);
      if (!bucket) {
        bucket = {
          rawLang,
          fromLang: it.fromLang,
          totalLen: 0,
          indices: [],
          sourceTexts: [],
          drafts: [],
          useDynamic: itemUseDynamic,
        };
        byLang.set(normLang, bucket);
      } else if (itemUseDynamic && !bucket.useDynamic) {
        bucket.useDynamic = true;
        bucket.fromLang = it.fromLang;
      }
      bucket.totalLen += it.sourceIds.length;
      bucket.indices.push(i);
      if (bucket.useDynamic) {
        if (it.content) bucket.sourceTexts.push(it.content);
        const d = draftTexts?.[i];
        if (d) bucket.drafts.push(d);
      }
    }
    const shortlists = new Map<string, Int32Array | null>();
    for (const [normLang, bucket] of byLang) {
      const unionSrc = new Int32Array(bucket.totalLen);
      let off = 0;
      for (let j = 0; j < bucket.indices.length; j++) {
        const src = items[bucket.indices[j]].sourceIds;
        unionSrc.set(src, off);
        off += src.length;
      }
      shortlists.set(
        normLang,
        bucket.useDynamic
          ? this.tokenizer.buildDynamicShortlist({
              fromLang: bucket.fromLang !== 'auto' ? bucket.fromLang : undefined,
              toLang: bucket.rawLang,
              sourceTexts: bucket.sourceTexts,
              sourceIds: unionSrc,
              draftTexts: bucket.drafts,
              shortlistMode: this.shortlistMode,
            })
          : this.tokenizer.buildShortlist(bucket.rawLang, unionSrc)
      );
    }
    return shortlists;
  }

  private async resolveDraftTexts(
    fromLang: string,
    toLang: string,
    contents: string[]
  ): Promise<Array<string | undefined>> {
    if (contents.length === 0) return [];
    if (this.draftBatchProvider) {
      try {
        const res = await this.draftBatchProvider(fromLang, toLang, contents);
        if (Array.isArray(res)) return res;
      } catch {
        // Fall through to per-item provider or no draft
      }
    }
    if (this.draftProvider) {
      return Promise.all(
        contents.map(async content => {
          try {
            return await this.draftProvider!(fromLang, toLang, content);
          } catch {
            return undefined;
          }
        })
      );
    }
    return new Array<undefined>(contents.length);
  }

  private async resolveWaveDraftTexts(items: CoalesceItem[]): Promise<Array<string | undefined>> {
    const out = new Array<string | undefined>(items.length);
    const byPair = new Map<string, { fromLang: string; toLang: string; indices: number[]; contents: string[] }>();
    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      const pairKey = `${it.fromLang}\0${it.toLang}`;
      let bucket = byPair.get(pairKey);
      if (!bucket) {
        bucket = { fromLang: it.fromLang, toLang: it.toLang, indices: [], contents: [] };
        byPair.set(pairKey, bucket);
      }
      bucket.indices.push(i);
      bucket.contents.push(it.content);
    }
    if (byPair.size === 1) {
      const only = byPair.values().next().value!;
      return this.resolveDraftTexts(only.fromLang, only.toLang, only.contents);
    }
    await Promise.all(
      Array.from(byPair.values(), async bucket => {
        const drafts = await this.resolveDraftTexts(bucket.fromLang, bucket.toLang, bucket.contents);
        for (let j = 0; j < bucket.indices.length; j++) {
          out[bucket.indices[j]] = drafts[j];
        }
      })
    );
    return out;
  }

  private sanitizeCascadeTokenIds(rawIds: Int32Array | null | undefined, fallbackText?: string): Int32Array | null {
    if (rawIds && rawIds.length > 0) {
      let safe = true;
      for (let i = 0; i < rawIds.length; i++) {
        if (rawIds[i] < 0 || rawIds[i] >= SAME_TOKENIZER_SHARED_BOUND) {
          safe = false;
          break;
        }
      }
      if (safe) return rawIds;
    }
    if (fallbackText && fallbackText.trim()) {
      return this.tokenizer.encodePlain(fallbackText);
    }
    return null;
  }

  private async resolveWaveDraftData(items: CoalesceItem[]): Promise<{
    draftIds: Array<Int32Array | null>;
    draftTexts: Array<string | undefined>;
    fastAcceptTexts: Array<string | undefined>;
  }> {
    const n = items.length;
    const draftIds = new Array<Int32Array | null>(n).fill(null);
    const draftTexts = new Array<string | undefined>(n);
    const fastAcceptTexts = new Array<string | undefined>(n);

    if (this.draftTokenIdsBatchProvider) {
      const byPair = new Map<string, { fromLang: string; toLang: string; indices: number[]; contents: string[] }>();
      for (let i = 0; i < n; i++) {
        const it = items[i];
        const pairKey = `${it.fromLang}\0${it.toLang}`;
        let bucket = byPair.get(pairKey);
        if (!bucket) {
          bucket = { fromLang: it.fromLang, toLang: it.toLang, indices: [], contents: [] };
          byPair.set(pairKey, bucket);
        }
        bucket.indices.push(i);
        bucket.contents.push(it.content);
      }
      await Promise.all(
        Array.from(byPair.values(), async bucket => {
          try {
            const res = await this.draftTokenIdsBatchProvider!(bucket.fromLang, bucket.toLang, bucket.contents);
            if (!Array.isArray(res)) return;
            for (let j = 0; j < bucket.indices.length; j++) {
              const idx = bucket.indices[j];
              const itemRes = res[j];
              if (!itemRes) continue;
              draftTexts[idx] = itemRes.text;
              if (
                this.cascadeConfidenceThreshold > 0 &&
                itemRes.text &&
                itemRes.minMaxProb !== undefined &&
                itemRes.minMaxProb >= this.cascadeConfidenceThreshold &&
                (this.cascadeMeanConfidenceThreshold <= 0 ||
                  (itemRes.meanMaxProb !== undefined && itemRes.meanMaxProb >= this.cascadeMeanConfidenceThreshold))
              ) {
                fastAcceptTexts[idx] = itemRes.text;
              } else {
                draftIds[idx] = this.sanitizeCascadeTokenIds(itemRes.tokenIds, itemRes.text);
              }
            }
          } catch {
            // Fall through to Bergamot text draft fallback for missing items
          }
        })
      );
    }

    const missingIndices: number[] = [];
    for (let i = 0; i < n; i++) {
      if (fastAcceptTexts[i] !== undefined || draftIds[i] !== null || draftTexts[i] !== undefined) continue;
      missingIndices.push(i);
    }
    if (missingIndices.length > 0 && (this.draftBatchProvider || this.draftProvider)) {
      const subset = missingIndices.map(i => items[i]);
      const texts = await this.resolveWaveDraftTexts(subset);
      const enableFastPath =
        this.resolveLlmTuning().specJudgeMargin > 0 && process.env.MTRAN_LLM_BERGAMOT_FASTPATH?.trim() === '1';
      for (let k = 0; k < missingIndices.length; k++) {
        const idx = missingIndices[k];
        const rawDraft = texts[k];
        if (rawDraft && rawDraft.trim()) {
          const normalized = normalizeBergamotCjkDraft(rawDraft, items[idx].toLang);
          if (enableFastPath && shouldUseBergamotFastPath(items[idx], normalized)) {
            fastAcceptTexts[idx] = normalized;
          }
          draftTexts[idx] = normalized;
          draftIds[idx] = this.tokenizer.encodePlain(normalized);
        }
      }
    }

    return { draftIds, draftTexts, fastAcceptTexts };
  }

  private hasFullBatchReady(): boolean {
    for (let i = 0; i < this.groupQueue.length; i++) {
      const g = this.pendingGroups.get(this.groupQueue[i]);
      if (g && g.items.length >= this.maxBatch) return true;
    }
    return false;
  }

  private popNextWave(): WaveSpec | null {
    while (this.groupQueue.length > 0) {
      const key = this.groupQueue.shift()!;
      const group = this.pendingGroups.get(key);
      if (!group || group.items.length === 0) {
        this.pendingGroups.delete(key);
        continue;
      }
      const curWave = this.waveSerial++;
      let starvedItem: CoalesceItem | undefined;
      for (let i = 0; i < group.items.length; i++) {
        const it = group.items[i];
        if (it.enqueuedWave !== undefined && curWave - it.enqueuedWave >= 4) {
          if (!starvedItem || it.enqueuedWave < starvedItem.enqueuedWave!) {
            starvedItem = it;
          }
        }
      }
      group.items.sort((a, b) => a.sourceIds.length - b.sourceIds.length);
      let items: CoalesceItem[];
      if (starvedItem) {
        // Prevent starvation of long items under steady short arrivals by bucketing around oldest aged item.
        const targetLen = starvedItem.sourceIds.length;
        const minLen = Math.floor(targetLen / 2);
        const maxLen = Math.max(targetLen * 2, targetLen + 32);
        const picked: CoalesceItem[] = [];
        const rest: CoalesceItem[] = [];
        for (let i = 0; i < group.items.length; i++) {
          const it = group.items[i];
          if (picked.length < this.maxBatch && it.sourceIds.length >= minLen && it.sourceIds.length <= maxLen) {
            picked.push(it);
          } else {
            rest.push(it);
          }
        }
        items = picked;
        group.items = rest;
      } else {
        const baseLen = group.items[0].sourceIds.length;
        const maxWaveLen = Math.max(baseLen * 2, baseLen + 32);
        const limit = Math.min(group.items.length, this.maxBatch);
        let take = 1;
        while (take < limit && group.items[take].sourceIds.length <= maxWaveLen) {
          take++;
        }
        if (take < group.items.length) {
          items = group.items.splice(0, take);
        } else {
          this.pendingGroups.delete(key);
          return group;
        }
      }
      if (group.items.length > 0) {
        this.groupQueue.push(key);
      } else {
        this.pendingGroups.delete(key);
      }
      return {
        kind: group.kind,
        items,
      };
    }
    return null;
  }

  private async buildPreparedWave(wave: WaveSpec): Promise<PreparedWave> {
    const { items } = wave;
    const defaultRepPenalty =
      this.prepared.config.recommendedRepetitionPenalty ??
      (this.prepared.config.arch === 'hunyuan-moe' ? 1.0 : 1.05);
    const isGpu =
      this.backend.runtime === 'native-cuda' ||
      this.backend.runtime === 'native-metal' ||
      this.backend.runtime === 'native-vulkan';
    const specCutoff = isGpu ? 16 : 6;
    const tuning = this.resolveLlmTuning();

    if (wave.kind === 'chat') {
      const repPenalty = items[0]?.repetitionPenalty ?? defaultRepPenalty;
      if (items.length === 1) {
        const item = items[0];
        const prefixIds = item.chatPrefixIds!;
        const shortlistIds = item.targetLangHint
          ? this.tokenizer.buildShortlist(item.targetLangHint, item.sourceIds)
          : null;
        const maxNewTokens = Math.min(4096, Math.max(1, item.maxTokens ?? Math.max(128, item.sourceIds.length * 4 + 64)));
        return {
          items,
          order: [0],
          repetitionPenalty: repPenalty,
          singleRequest: {
            prefixIds,
            suffixIds: item.preEncodedSuffixIds!,
            shortlistIds,
            penalizedIds: null,
            eosTokenId: this.tokenizer.eosTokenId,
            stopTokenIds: this.tokenizer.stopTokenIds,
            maxNewTokens,
            repetitionPenalty: repPenalty,
            draftIds: null,
            ngramSpeculative: true,
            specDraftLen: 8,
            specJudgeMargin: tuning.specJudgeMargin,
            oneShotDraftPrefill: true,
            moeTopKThreshold: tuning.moeTopKThreshold,
            moeMinTopK: tuning.moeMinTopK,
            specJudgeStrictMargin: tuning.specJudgeStrictMargin,
            specJudgeUncertainMargin: tuning.specJudgeUncertainMargin,
            specFullPassAccept: tuning.specFullPassAccept,
          },
        };
      }

      const firstPrefixIds = items[0].chatPrefixIds!;
      const firstHint = items[0].targetLangHint;
      let allSamePrefix = true;
      let allSameHint = true;
      for (let i = 0; i < items.length; i++) {
        if (allSamePrefix && !int32ArraysEqual(items[i].chatPrefixIds, firstPrefixIds)) allSamePrefix = false;
        if (allSameHint && items[i].targetLangHint !== firstHint) allSameHint = false;
      }

      const useSharedMeta = allSamePrefix && allSameHint;
      const groupShortlists = this.buildGroupedShortlists(items, it => it.targetLangHint);
      const rawItems: TranslateBatchBackendItem[] = new Array(items.length);
      for (let i = 0; i < items.length; i++) {
        const item = items[i];
        const normHint = item.targetLangHint ? (resolveHyMt3Language(item.targetLangHint)?.code ?? item.targetLangHint) : undefined;
        rawItems[i] = {
          ...(useSharedMeta ? {} : {
            prefixIds: item.chatPrefixIds!,
            shortlistIds: normHint ? (groupShortlists.get(normHint) ?? null) : null,
          }),
          suffixIds: item.preEncodedSuffixIds!,
          draftIds: null,
          maxNewTokens: Math.min(4096, Math.max(1, item.maxTokens ?? Math.max(128, item.sourceIds.length * 4 + 64))),
        };
      }
      const order = Array.from({ length: items.length }, (_, idx) => idx);
      order.sort((a, b) => rawItems[a].suffixIds.length - rawItems[b].suffixIds.length);
      const sortedItems = order.map(idx => rawItems[idx]);
      const firstNormHint = firstHint ? (resolveHyMt3Language(firstHint)?.code ?? firstHint) : undefined;
      const batchShortlist = useSharedMeta && firstNormHint
        ? (groupShortlists.get(firstNormHint) ?? null)
        : null;
      const enableSpec = isGpu ? items.length <= specCutoff : items.length < specCutoff;
      return {
        items,
        order,
        repetitionPenalty: repPenalty,
        batchRequest: {
          ...(useSharedMeta ? { sharedPrefixIds: firstPrefixIds } : {}),
          items: sortedItems,
          shortlistIds: batchShortlist,
          eosTokenId: this.tokenizer.eosTokenId,
          stopTokenIds: this.tokenizer.stopTokenIds,
          repetitionPenalty: repPenalty,
          ngramSpeculative: enableSpec,
          specDraftLen: enableSpec ? 8 : 0,
          specJudgeMargin: tuning.specJudgeMargin,
          oneShotDraftPrefill: enableSpec,
          moeTopKThreshold: tuning.moeTopKThreshold,
          moeMinTopK: tuning.moeMinTopK,
          specJudgeStrictMargin: tuning.specJudgeStrictMargin,
          specJudgeUncertainMargin: tuning.specJudgeUncertainMargin,
          specFullPassAccept: tuning.specFullPassAccept,
        },
      };
    }

    const repPenalty = defaultRepPenalty;
    await this.preloadLexBridgesForItems(items);
    const hasExternalDraft = Boolean(this.draftTokenIdsBatchProvider || this.draftBatchProvider || this.draftProvider);
    const {
      draftIds: waveDraftIds,
      draftTexts,
      fastAcceptTexts,
    } = hasExternalDraft
      ? await this.resolveWaveDraftData(items)
      : {
          draftIds: new Array<Int32Array | null>(items.length).fill(null),
          draftTexts: new Array<string | undefined>(items.length),
          fastAcceptTexts: new Array<string | undefined>(items.length),
        };

    const activeItems: CoalesceItem[] = [];
    const activeDraftIds: Array<Int32Array | null> = [];
    const activeDraftTexts: Array<string | undefined> = [];
    for (let i = 0; i < items.length; i++) {
      const fastText = fastAcceptTexts[i];
      if (fastText !== undefined) {
        const it = items[i];
        it.resolve(it.before + fastText + it.after);
      } else {
        activeItems.push(items[i]);
        activeDraftIds.push(waveDraftIds[i]);
        activeDraftTexts.push(draftTexts[i]);
      }
    }

    if (activeItems.length === 0) {
      return {
        items: [],
        order: [],
        repetitionPenalty: repPenalty,
      };
    }

    const useSingleDynamic = (item: CoalesceItem, draftText?: string): Int32Array | null => {
      if (!this.needsLexicalShortlist(item.toLang, item.fromLang)) {
        return this.tokenizer.buildShortlist(item.toLang, item.sourceIds);
      }
      return this.tokenizer.buildDynamicShortlist({
        fromLang: item.fromLang !== 'auto' ? item.fromLang : undefined,
        toLang: item.toLang,
        sourceTexts: [item.content],
        sourceIds: item.sourceIds,
        draftTexts: draftText ? [draftText] : undefined,
        shortlistMode: this.shortlistMode,
      });
    };

    if (activeItems.length === 1 && !(activeItems[0].onTokensComplete && this.session.translateBatchWithStats)) {
      const item = activeItems[0];
      const promptOpts = (item.glossary || item.context) ? { glossary: item.glossary, context: item.context } : undefined;
      const prompt = this.tokenizer.encodeTranslationPrompt(
        item.fromLang,
        item.toLang,
        item.content,
        item.sourceIds,
        promptOpts
      );
      const draftIds = activeDraftIds[0];
      const shortlistIds = this.ensureDraftIdsInShortlist(
        useSingleDynamic(item, activeDraftTexts[0]),
        [draftIds]
      );
      const hasDraft = Boolean(draftIds && draftIds.length > 0);
      const specDraftLen = this.resolveAdaptiveSpecDraftLen(1, hasDraft, isGpu);
      const maxNewTokens = Math.min(4096, Math.max(1, item.maxTokens ?? Math.max(64, item.sourceIds.length * 4 + 64)));
      return {
        items: activeItems,
        order: [0],
        repetitionPenalty: repPenalty,
        singleRequest: {
          prefixIds: prompt.prefixIds,
          suffixIds: prompt.suffixIds,
          shortlistIds,
          penalizedIds: null,
          eosTokenId: this.tokenizer.eosTokenId,
          stopTokenIds: this.tokenizer.stopTokenIds,
          maxNewTokens,
          repetitionPenalty: repPenalty,
          draftIds,
          ngramSpeculative: true,
          specDraftLen,
          specJudgeMargin: tuning.specJudgeMargin,
          oneShotDraftPrefill: true,
          moeTopKThreshold: tuning.moeTopKThreshold,
          moeMinTopK: tuning.moeMinTopK,
          specJudgeStrictMargin: tuning.specJudgeStrictMargin,
          specJudgeUncertainMargin: tuning.specJudgeUncertainMargin,
          specFullPassAccept: tuning.specFullPassAccept,
        },
      };
    }

    const encodedPrompts = new Array<ReturnType<HyMt3Tokenizer['encodeTranslationPrompt']>>(activeItems.length);
    let allSamePrefix = true;
    let allSameTargetLang = true;
    for (let i = 0; i < activeItems.length; i++) {
      const item = activeItems[i];
      const promptOpts = (item.glossary || item.context) ? { glossary: item.glossary, context: item.context } : undefined;
      const prompt = this.tokenizer.encodeTranslationPrompt(
        item.fromLang,
        item.toLang,
        item.content,
        item.sourceIds,
        promptOpts
      );
      encodedPrompts[i] = prompt;
      if (i > 0) {
        if (allSamePrefix && !int32ArraysEqual(prompt.prefixIds, encodedPrompts[0].prefixIds)) {
          allSamePrefix = false;
        }
        if (allSameTargetLang && item.toLang !== activeItems[0].toLang) {
          allSameTargetLang = false;
        }
      }
    }

    const useSharedMeta = allSamePrefix && allSameTargetLang;
    const groupShortlists = this.buildGroupedShortlists(activeItems, it => it.toLang, activeDraftTexts);
    if (!useSharedMeta && groupShortlists.size > 0) {
      const draftsByLang = new Map<string, Array<Int32Array | null>>();
      for (let i = 0; i < activeItems.length; i++) {
        const draftIds = activeDraftIds[i];
        if (!draftIds || draftIds.length === 0) continue;
        const normToLang = resolveHyMt3Language(activeItems[i].toLang)?.code ?? activeItems[i].toLang;
        let list = draftsByLang.get(normToLang);
        if (!list) {
          list = [];
          draftsByLang.set(normToLang, list);
        }
        list.push(draftIds);
      }
      for (const [normToLang, drafts] of draftsByLang) {
        const cur = groupShortlists.get(normToLang) ?? null;
        const merged = this.ensureDraftIdsInShortlist(cur, drafts);
        if (merged !== cur) groupShortlists.set(normToLang, merged);
      }
    }
    let draftItemCount = 0;
    const rawItems: TranslateBatchBackendItem[] = new Array(activeItems.length);
    for (let i = 0; i < activeItems.length; i++) {
      const item = activeItems[i];
      const prompt = encodedPrompts[i];
      const normToLang = resolveHyMt3Language(item.toLang)?.code ?? item.toLang;
      const draftIds = activeDraftIds[i];
      if (draftIds && draftIds.length > 0) draftItemCount++;
      const maxNewTokens = Math.min(4096, Math.max(1, item.maxTokens ?? Math.max(64, item.sourceIds.length * 4 + 64)));
      rawItems[i] = {
        ...(useSharedMeta ? {} : {
          prefixIds: prompt.prefixIds,
          shortlistIds: groupShortlists.get(normToLang) ?? null,
        }),
        suffixIds: prompt.suffixIds,
        draftIds,
        maxNewTokens,
      };
    }

    const order = Array.from({ length: activeItems.length }, (_, idx) => idx);
    order.sort((a, b) => rawItems[a].suffixIds.length - rawItems[b].suffixIds.length);
    const sortedItems = order.map(idx => rawItems[idx]);
    const firstNormToLang = resolveHyMt3Language(activeItems[0].toLang)?.code ?? activeItems[0].toLang;
    const batchShortlist = useSharedMeta
      ? this.ensureDraftIdsInShortlist(groupShortlists.get(firstNormToLang) ?? null, activeDraftIds)
      : null;

    const hasAnyDraft = draftItemCount > 0;
    const specDraftLen = this.resolveAdaptiveSpecDraftLen(activeItems.length, hasAnyDraft, isGpu, draftItemCount);
    const oneShotDraftPrefill = hasAnyDraft || specDraftLen > 0;
    const ngramSpeculative = specDraftLen > 0;

    return {
      items: activeItems,
      order,
      repetitionPenalty: repPenalty,
      batchRequest: {
        ...(useSharedMeta ? { sharedPrefixIds: encodedPrompts[0].prefixIds } : {}),
        items: sortedItems,
        shortlistIds: batchShortlist,
        eosTokenId: this.tokenizer.eosTokenId,
        stopTokenIds: this.tokenizer.stopTokenIds,
        repetitionPenalty: repPenalty,
        ngramSpeculative,
        specDraftLen,
        specJudgeMargin: tuning.specJudgeMargin,
        oneShotDraftPrefill,
        moeTopKThreshold: tuning.moeTopKThreshold,
        moeMinTopK: tuning.moeMinTopK,
        specJudgeStrictMargin: tuning.specJudgeStrictMargin,
        specJudgeUncertainMargin: tuning.specJudgeUncertainMargin,
        specFullPassAccept: tuning.specFullPassAccept,
      },
    };
  }

  private rejectWave(items: CoalesceItem[], err: unknown): void {
    for (let i = 0; i < items.length; i++) {
      items[i].reject(err);
    }
  }

  private dispatchWaveToHardware(wave: PreparedWave): void {
    if (wave.items.length === 0) {
      this.onHardwareIdle();
      return;
    }
    if (this.closing) {
      this.rejectWave(wave.items, new Error('Hy-MT3 engine is closing'));
      return;
    }
    this.hwRunning = true;
    const hwRun = (async () => {
      try {
        if (wave.singleRequest) {
          const outTokens = await this.session.translate(wave.singleRequest);
          const item = wave.items[0];
          const decoded = this.tokenizer.decode(outTokens, { skipSpecialTokens: true });
          if (item.onChatComplete) item.onChatComplete(decoded, outTokens.length);
          else if (item.onTokensComplete) item.onTokensComplete(outTokens, item.before + decoded + item.after);
          else item.resolve(item.before + decoded + item.after);
        } else {
          let tokenOutputs: Int32Array[];
          let meanMaxProb: number | undefined;
          let minMaxProb: number | undefined;
          let itemMeanMaxProbs: Float32Array | undefined;
          let itemMinMaxProbs: Float32Array | undefined;
          const needProbStats = wave.items.some(it => it.onTokensComplete !== undefined);
          if (needProbStats && this.session.translateBatchWithStats) {
            const batchOut = await this.session.translateBatchWithStats(wave.batchRequest!);
            tokenOutputs = batchOut.tokens;
            meanMaxProb = batchOut.meanMaxProb;
            minMaxProb = batchOut.minMaxProb;
            itemMeanMaxProbs = batchOut.itemMeanMaxProbs;
            itemMinMaxProbs = batchOut.itemMinMaxProbs;
          } else {
            tokenOutputs = await this.session.translateBatch(wave.batchRequest!);
          }
          for (let k = 0; k < wave.order.length; k++) {
            const item = wave.items[wave.order[k]];
            const outTokens = tokenOutputs[k] ?? EMPTY_INT32;
            const decoded = this.tokenizer.decode(outTokens, {
              skipSpecialTokens: true,
            });
            const itemMean = itemMeanMaxProbs?.[k];
            const itemMin = itemMinMaxProbs?.[k];
            const effMean = itemMean !== undefined && Number.isFinite(itemMean) ? itemMean : meanMaxProb;
            const effMin = itemMin !== undefined && Number.isFinite(itemMin) ? itemMin : minMaxProb;
            if (item.onChatComplete) item.onChatComplete(decoded, outTokens.length);
            else if (item.onTokensComplete) {
              item.onTokensComplete(outTokens, item.before + decoded + item.after, effMean, effMin);
            } else item.resolve(item.before + decoded + item.after);
          }
        }
      } catch (error) {
        this.rejectWave(wave.items, error);
      } finally {
        this.hwRunning = false;
        this.hwPromise = null;
        this.onHardwareIdle();
      }
    })();
    this.hwPromise = hwRun;
    this.maybeSchedulePrep();
  }

  private onHardwareIdle(): void {
    this.lastActiveAt = Date.now();
    if (this.closing) {
      if (this.preppedWave) {
        const leftover = this.preppedWave;
        this.preppedWave = null;
        this.rejectWave(leftover.items, new Error('Hy-MT3 engine is closing'));
      }
      return;
    }
    if (this.preppedWave) {
      const next = this.preppedWave;
      this.preppedWave = null;
      this.dispatchWaveToHardware(next);
      return;
    }
    if (this.groupQueue.length > 0 && !this.prepRunning) {
      if (this.drainImmediate) {
        clearImmediate(this.drainImmediate);
        this.drainImmediate = null;
      }
      this.startPrepNextWave();
    }
  }

  private startPrepNextWave(): void {
    if (this.closing || this.prepRunning || this.preppedWave !== null) return;
    const next = this.popNextWave();
    if (!next) return;

    this.prepRunning = true;
    const prepRun = (async () => {
      try {
        const wave = await this.buildPreparedWave(next);
        if (this.closing) {
          this.rejectWave(wave.items, new Error('Hy-MT3 engine is closing'));
          return;
        }
        this.prepRunning = false;
        this.prepPromise = null;
        if (!this.hwRunning) {
          this.dispatchWaveToHardware(wave);
        } else {
          this.preppedWave = wave;
        }
      } catch (error) {
        this.prepRunning = false;
        this.prepPromise = null;
        this.rejectWave(next.items, error);
        if (!this.hwRunning) {
          this.onHardwareIdle();
        }
      }
    })();
    this.prepPromise = prepRun;
  }

  private maybeSchedulePrep(): void {
    if (this.closing || this.prepRunning || this.preppedWave !== null || this.groupQueue.length === 0) {
      return;
    }
    if (this.hwRunning && this.hasFullBatchReady()) {
      if (this.drainImmediate) {
        clearImmediate(this.drainImmediate);
        this.drainImmediate = null;
      }
      this.startPrepNextWave();
      return;
    }
    if (!this.drainImmediate) {
      this.drainImmediate = setImmediate(() => {
        this.drainImmediate = null;
        this.startPrepNextWave();
      });
    }
  }

  private enqueueCoalescedSegment(
    fromLang: string,
    toLang: string,
    segment: SegmentInput,
    options: HyMt3TranslateOptions = {}
  ): Promise<string> {
    if (this.closing) {
      return Promise.reject(new Error('Hy-MT3 engine is closing'));
    }
    this.lastActiveAt = Date.now();
    const key = 'translate';
    const hasExtras = Boolean(
      (options.glossary && normalizeGlossaryPairs(options.glossary).length > 0) ||
      (typeof options.context === 'string' && options.context.trim().length > 0)
    );
    return new Promise<string>((resolve, reject) => {
      let group = this.pendingGroups.get(key);
      if (!group) {
        group = {
          kind: 'translate',
          items: [],
        };
        this.pendingGroups.set(key, group);
        this.groupQueue.push(key);
      }
      group.items.push({
        ...segment,
        fromLang,
        toLang,
        enqueuedWave: this.waveSerial,
        ...(hasExtras ? { glossary: options.glossary, context: options.context } : {}),
        ...(options.maxTokens !== undefined ? { maxTokens: options.maxTokens } : {}),
        resolve,
        reject,
      });
      this.maybeSchedulePrep();
    });
  }

  generateChatAsync(
    messages: HyMt3ChatMessage[],
    options: HyMt3ChatOptions = {}
  ): Promise<HyMt3ChatResult> {
    if (this.closing) {
      return Promise.reject(new Error('Hy-MT3 engine is closing'));
    }
    this.lastActiveAt = Date.now();
    const encoded = this.tokenizer.encodeChatPrompt(messages);
    const repKey = options.repetitionPenalty ?? '';
    const key = `chat\0${repKey}`;
    return new Promise<HyMt3ChatResult>((resolve, reject) => {
      let group = this.pendingGroups.get(key);
      if (!group) {
        group = {
          kind: 'chat',
          items: [],
        };
        this.pendingGroups.set(key, group);
        this.groupQueue.push(key);
      }
      group.items.push({
        before: '',
        content: '',
        after: '',
        fromLang: 'auto',
        toLang: options.targetLangHint || 'auto',
        chatPrefixIds: encoded.prefixIds,
        targetLangHint: options.targetLangHint,
        sourceIds: encoded.userIds,
        preEncodedSuffixIds: encoded.suffixIds,
        maxTokens: options.maxTokens,
        repetitionPenalty: options.repetitionPenalty,
        enqueuedWave: this.waveSerial,
        resolve: () => {},
        reject,
        onChatComplete: (text, completionTokens) => {
          resolve({
            text,
            promptTokens: encoded.promptTokens,
            completionTokens,
          });
        },
      });
      this.maybeSchedulePrep();
    });
  }

  private async translatePlain(
    fromLang: string,
    toLang: string,
    text: string,
    options: HyMt3TranslateOptions = {}
  ): Promise<string> {
    if (!text) return '';
    const split = splitOuterWhitespace(text);
    if (!split) return text;

    const { before, content, after } = split;
    const maxSourceTokens = 3072;
    const probeIds = this.tokenizer.encodePlain(content);
    if (probeIds.length <= maxSourceTokens) {
      return this.enqueueCoalescedSegment(fromLang, toLang, {
        before,
        content,
        after,
        sourceIds: probeIds,
      }, options);
    }

    const sentences = [...sentenceSegmenter.segment(content)].map(s => s.segment);
    if (sentences.length <= 1) {
      const mid = Math.floor(content.length / 2);
      if (mid === 0) {
        return this.enqueueCoalescedSegment(fromLang, toLang, {
          before,
          content,
          after,
          sourceIds: probeIds,
        }, options);
      }
      const left = await this.translatePlain(fromLang, toLang, content.slice(0, mid), options);
      const right = await this.translatePlain(fromLang, toLang, content.slice(mid), options);
      return before + left + right + after;
    }

    const parts = await this.translateBatchAsync(fromLang, toLang, sentences, { ...options, html: false });
    return before + parts.join('') + after;
  }

  async translateAsync(
    fromLang: string,
    toLang: string,
    text: string,
    options: HyMt3TranslateOptions = {}
  ): Promise<string> {
    if (this.closing) throw new Error('Hy-MT3 engine is closing');
    if (options.html) {
      return translateHtmlPreservingStructure(text, texts =>
        this.translateBatchAsync(fromLang, toLang, texts, { ...options, html: false })
      );
    }
    return this.translatePlain(fromLang, toLang, text, options);
  }

  async translateBatchAsync(
    fromLang: string,
    toLang: string,
    texts: string[],
    options: HyMt3TranslateOptions = {}
  ): Promise<string[]> {
    if (this.closing) throw new Error('Hy-MT3 engine is closing');
    if (texts.length === 0) return [];
    if (options.html) {
      return Promise.all(
        texts.map(t =>
          translateHtmlPreservingStructure(t, sub =>
            this.translateBatchAsync(fromLang, toLang, sub, { ...options, html: false })
          )
        )
      );
    }

    const maxSourceTokens = 3072;
    const tasks = new Array<Promise<string>>(texts.length);

    for (let i = 0; i < texts.length; i++) {
      const text = texts[i];
      if (!text) {
        tasks[i] = Promise.resolve('');
        continue;
      }
      const split = splitOuterWhitespace(text);
      if (!split) {
        tasks[i] = Promise.resolve(text);
        continue;
      }
      const probeIds = this.tokenizer.encodePlain(split.content);
      if (probeIds.length <= maxSourceTokens) {
        tasks[i] = this.enqueueCoalescedSegment(fromLang, toLang, {
          before: split.before,
          content: split.content,
          after: split.after,
          sourceIds: probeIds,
        }, options);
      } else {
        tasks[i] = this.translatePlain(fromLang, toLang, text, options);
      }
    }

    return Promise.all(tasks);
  }

  async translateTokenBatchForCascade(
    fromLang: string,
    toLang: string,
    texts: readonly string[]
  ): Promise<(HyMt3DraftTokenResult | undefined)[]> {
    if (this.closing) throw new Error('Hy-MT3 engine is closing');
    if (texts.length === 0) return [];
    const maxSourceTokens = 3072;
    const tasks = new Array<Promise<HyMt3DraftTokenResult | undefined>>(texts.length);
    for (let i = 0; i < texts.length; i++) {
      const text = texts[i];
      if (!text) {
        tasks[i] = Promise.resolve(undefined);
        continue;
      }
      const split = splitOuterWhitespace(text);
      if (!split) {
        tasks[i] = Promise.resolve(undefined);
        continue;
      }
      const probeIds = this.tokenizer.encodePlain(split.content);
      if (probeIds.length > maxSourceTokens) {
        tasks[i] = this.translatePlain(fromLang, toLang, text).then(
          out => ({ tokenIds: null, text: out }),
          () => undefined
        );
        continue;
      }
      tasks[i] = new Promise<HyMt3DraftTokenResult | undefined>(resolve => {
        this.lastActiveAt = Date.now();
        const key = 'translate';
        let group = this.pendingGroups.get(key);
        if (!group) {
          group = { kind: 'translate', items: [] };
          this.pendingGroups.set(key, group);
          this.groupQueue.push(key);
        }
        group.items.push({
          before: split.before,
          content: split.content,
          after: split.after,
          sourceIds: probeIds,
          fromLang,
          toLang,
          enqueuedWave: this.waveSerial,
          resolve: out => resolve({ tokenIds: null, text: out }),
          reject: () => resolve(undefined),
          onTokensComplete: (tokens, outText, meanMaxProb, minMaxProb) => {
            resolve({
              tokenIds: tokens,
              text: outText,
              ...(meanMaxProb !== undefined ? { meanMaxProb } : {}),
              ...(minMaxProb !== undefined ? { minMaxProb } : {}),
            });
          },
        });
        this.maybeSchedulePrep();
      });
    }
    return Promise.all(tasks);
  }

  destroy(): Promise<void> {
    if (this.closed) return this.closed;
    this.closing = true;
    if (this.drainImmediate) {
      clearImmediate(this.drainImmediate);
      this.drainImmediate = null;
    }
    const err = new Error('Hy-MT3 engine is closing');
    for (const [key, group] of this.pendingGroups) {
      this.pendingGroups.delete(key);
      this.rejectWave(group.items, err);
    }
    this.groupQueue.length = 0;
    if (this.preppedWave) {
      const prepped = this.preppedWave;
      this.preppedWave = null;
      this.rejectWave(prepped.items, err);
    }
    this.closed = (async () => {
      await this.prepPromise?.catch(() => {});
      await this.hwPromise?.catch(() => {});
      await this.session.close();
    })();
    return this.closed;
  }
}

async function tryNativeGpuWorker(
  kind: 'cuda' | 'metal' | 'vulkan',
  prepared: PreparedHyMt3Model,
  memLimitMb: number
): Promise<LlmBackendSession | undefined> {
  const binPath = resolveGpuWorkerBinary(kind);
  if (!binPath) return undefined;
  const check = probeGpuWorker(binPath);
  if (!check.ok) return undefined;
  return GpuWorkerClient.spawn(binPath, kind, prepared.directory, memLimitMb);
}

async function tryCpuSession(
  prepared: PreparedHyMt3Model,
  cpuThreads: number,
  memLimitMb: number,
  useLutGemm: boolean,
  tuning: NativeLlmEnvDefaults,
  forceCustomOps?: boolean,
  kvQuant?: 'f16' | 'i8'
): Promise<LlmBackendSession> {
  if (forceCustomOps !== false && prepared.customOps && hasNativeLlm()) {
    const native = await createNativeLlmSession(prepared.onnxPath, {
      numLayers: prepared.config.numHiddenLayers,
      numKvHeads: prepared.config.numKeyValueHeads,
      headDim: prepared.config.headDim,
      maxSeqLen: 2048,
      intraOpThreads: cpuThreads,
      interOpThreads: 1,
      useLutGemm,
      prefixCacheCapacity: tuning.prefixCacheCapacity,
      memLimitMb,
      moeTopKThreshold: tuning.moeTopKThreshold,
      moeMinTopK: tuning.moeMinTopK,
      prepackFullVocab: true,
      ...(kvQuant ? { kvQuant } : {}),
    });
    if (native) {
      const translateBatchWithStats = async (req: TranslateBatchBackendRequest) => {
        if (native.translateBatch) {
          const res = await native.translateBatch({
            sharedPrefixIds: req.sharedPrefixIds,
            items: req.items.map(it => ({
              ...(it.prefixIds ? { prefixIds: it.prefixIds } : {}),
              suffixIds: it.suffixIds,
              ...(it.shortlistIds !== undefined ? { shortlistIds: it.shortlistIds } : {}),
              draftIds: it.draftIds,
              maxNewTokens: it.maxNewTokens,
            })),
            shortlistIds: req.shortlistIds,
            eosTokenId: req.eosTokenId,
            stopTokenIds: req.stopTokenIds,
            repetitionPenalty: req.repetitionPenalty,
            ngramSpeculative: req.ngramSpeculative,
            specDraftLen: req.specDraftLen,
            specJudgeMargin: req.specJudgeMargin,
            oneShotDraftPrefill: req.oneShotDraftPrefill,
            moeTopKThreshold: req.moeTopKThreshold,
            moeMinTopK: req.moeMinTopK,
            specJudgeStrictMargin: req.specJudgeStrictMargin,
            specJudgeUncertainMargin: req.specJudgeUncertainMargin,
            specFullPassAccept: req.specFullPassAccept,
          });
          const stats = res.stats as {
            meanMaxProb?: number;
            minMaxProb?: number;
            itemMeanMaxProbs?: Float32Array;
            itemMinMaxProbs?: Float32Array;
          } | undefined;
          return {
            tokens: res.tokens,
            meanMaxProb: stats?.meanMaxProb,
            minMaxProb: stats?.minMaxProb,
            itemMeanMaxProbs: stats?.itemMeanMaxProbs,
            itemMinMaxProbs: stats?.itemMinMaxProbs,
          };
        }
        const tokens: Int32Array[] = [];
        const itemMeanMaxProbs = new Float32Array(req.items.length);
        const itemMinMaxProbs = new Float32Array(req.items.length);
        let meanSum = 0;
        let meanCount = 0;
        let minProb = Infinity;
        for (let i = 0; i < req.items.length; i++) {
          const item = req.items[i];
          const res = await native.translate({
            prefixIds: item.prefixIds ?? req.sharedPrefixIds,
            suffixIds: item.suffixIds,
            shortlistIds: item.shortlistIds !== undefined ? item.shortlistIds : req.shortlistIds,
            penalizedIds: null,
            eosTokenId: req.eosTokenId,
            stopTokenIds: req.stopTokenIds,
            maxNewTokens: item.maxNewTokens,
            repetitionPenalty: req.repetitionPenalty,
            draftIds: item.draftIds,
            ngramSpeculative: req.ngramSpeculative,
            specDraftLen: req.specDraftLen,
            specJudgeMargin: req.specJudgeMargin,
            oneShotDraftPrefill: req.oneShotDraftPrefill,
            specJudgeStrictMargin: req.specJudgeStrictMargin,
            specJudgeUncertainMargin: req.specJudgeUncertainMargin,
            specFullPassAccept: req.specFullPassAccept,
          });
          tokens.push(res.tokens);
          itemMeanMaxProbs[i] = res.stats?.meanMaxProb ?? NaN;
          itemMinMaxProbs[i] = res.stats?.minMaxProb ?? NaN;
          if (res.stats?.meanMaxProb !== undefined) {
            meanSum += res.stats.meanMaxProb;
            meanCount++;
          }
          if (res.stats?.minMaxProb !== undefined && res.stats.minMaxProb < minProb) {
            minProb = res.stats.minMaxProb;
          }
        }
        return {
          tokens,
          ...(meanCount > 0 ? { meanMaxProb: meanSum / meanCount } : {}),
          ...(Number.isFinite(minProb) ? { minMaxProb: minProb } : {}),
          itemMeanMaxProbs,
          itemMinMaxProbs,
        };
      };
      return {
        provider: 'cpu',
        runtime: 'native-llm',
        async translate(req) {
          const res = await native.translate({
            prefixIds: req.prefixIds,
            suffixIds: req.suffixIds,
            shortlistIds: req.shortlistIds,
            penalizedIds: req.penalizedIds,
            eosTokenId: req.eosTokenId,
            stopTokenIds: req.stopTokenIds,
            maxNewTokens: req.maxNewTokens,
            repetitionPenalty: req.repetitionPenalty,
            draftIds: req.draftIds,
            ngramSpeculative: req.ngramSpeculative,
            specDraftLen: req.specDraftLen,
            specJudgeMargin: req.specJudgeMargin,
            oneShotDraftPrefill: req.oneShotDraftPrefill,
            specJudgeStrictMargin: req.specJudgeStrictMargin,
            specJudgeUncertainMargin: req.specJudgeUncertainMargin,
            specFullPassAccept: req.specFullPassAccept,
          });
          return res.tokens;
        },
        translateBatchWithStats,
        async translateBatch(req) {
          const out = await translateBatchWithStats(req);
          return out.tokens;
        },
        close: () => native.close(),
      };
    }
  }

  const ortOnnx = prepared.gpuOnnxPath ?? (!prepared.customOps ? prepared.onnxPath : undefined);
  if (!ortOnnx) {
    throw new Error(
      'Native LLM addon is unavailable and model.gpu.onnx is not present in package'
    );
  }
  return createOrtSession(prepared, ortOnnx, 'cpu', cpuThreads);
}

async function selectBackendSession(
  prepared: PreparedHyMt3Model,
  deviceMode: HyMt3DeviceMode,
  cpuThreads: number,
  memLimitMb: number,
  useLutGemm: boolean,
  tuning: NativeLlmEnvDefaults,
  forceCustomOps?: boolean,
  kvQuant?: 'f16' | 'i8'
): Promise<LlmBackendSession> {
  const effectiveDevice: HyMt3DeviceMode = process.env.MT_CPU_ONLY === 'true' ? 'cpu' : deviceMode;

  if (effectiveDevice === 'cpu') {
    return tryCpuSession(prepared, cpuThreads, memLimitMb, useLutGemm, tuning, forceCustomOps, kvQuant);
  }

  if (effectiveDevice === 'cuda') {
    const cudaWorker = await tryNativeGpuWorker('cuda', prepared, memLimitMb).catch(err => {
      logger.warn(`Native CUDA worker unavailable, trying ORT CUDA EP: ${err}`);
      return undefined;
    });
    if (cudaWorker) return cudaWorker;
    if (prepared.gpuOnnxPath) {
      return createOrtSession(prepared, prepared.gpuOnnxPath, 'cuda', cpuThreads);
    }
    throw new Error('CUDA requested but neither hy-mt3-cuda-worker nor model.gpu.onnx is available');
  }

  if (effectiveDevice === 'metal') {
    const metalWorker = await tryNativeGpuWorker('metal', prepared, memLimitMb);
    if (!metalWorker) {
      throw new Error('Metal requested but hy-mt3-metal-worker is unavailable or failed --check');
    }
    return metalWorker;
  }

  if (effectiveDevice === 'vulkan') {
    const vulkanWorker = await tryNativeGpuWorker('vulkan', prepared, memLimitMb);
    if (!vulkanWorker) {
      throw new Error('Vulkan requested but hy-mt3-vulkan-worker is unavailable or failed --check');
    }
    return vulkanWorker;
  }

  if (effectiveDevice === 'webgpu' || effectiveDevice === 'dml') {
    if (!prepared.gpuOnnxPath) {
      throw new Error(`${effectiveDevice} requested but model.gpu.onnx is not present in package`);
    }
    return createOrtSession(prepared, prepared.gpuOnnxPath, effectiveDevice, cpuThreads);
  }

  if (effectiveDevice === 'gpu') {
    if (process.platform === 'linux' || process.platform === 'win32') {
      try {
        const w = await tryNativeGpuWorker('cuda', prepared, memLimitMb);
        if (w) return w;
      } catch (err) {
        logger.warn(`Native CUDA worker failed: ${err}`);
      }
    }
    if (process.platform === 'darwin' && process.arch === 'arm64') {
      try {
        const w = await tryNativeGpuWorker('metal', prepared, memLimitMb);
        if (w) return w;
      } catch (err) {
        logger.warn(`Native Metal worker failed: ${err}`);
      }
    }
    try {
      const w = await tryNativeGpuWorker('vulkan', prepared, memLimitMb);
      if (w) return w;
    } catch (err) {
      logger.warn(`Native Vulkan worker failed: ${err}`);
    }
    if (prepared.gpuOnnxPath) {
      const supported = new Set(ort.listSupportedBackends().map(b => b.name));
      for (const ep of ['cuda', 'webgpu', 'dml'] as const) {
        if (!supported.has(ep)) continue;
        try {
          return await createOrtSession(prepared, prepared.gpuOnnxPath, ep, cpuThreads);
        } catch (err) {
          logger.warn(`ORT ${ep} EP failed: ${err}`);
        }
      }
    }
    throw new Error('GPU mode requested but no supported CUDA/Metal/ORT GPU backend succeeded');
  }

  // effectiveDevice === 'auto': probe native GPU workers, gracefully fallback to CPU
  if (process.platform === 'linux' || process.platform === 'win32') {
    try {
      const w = await tryNativeGpuWorker('cuda', prepared, memLimitMb);
      if (w) return w;
    } catch (err) {
      logger.warn(`Auto CUDA worker init failed, falling back to CPU: ${err}`);
    }
  } else if (process.platform === 'darwin' && process.arch === 'arm64') {
    try {
      const w = await tryNativeGpuWorker('metal', prepared, memLimitMb);
      if (w) return w;
    } catch (err) {
      logger.warn(`Auto Metal worker init failed, falling back to CPU: ${err}`);
    }
  }

  return tryCpuSession(prepared, cpuThreads, memLimitMb, useLutGemm, tuning, forceCustomOps, kvQuant);
}

export async function createHyMt3Engine(
  options: GetSharedHyMt3EngineOptions & { modelDir: string }
): Promise<HyMt3EngineImpl> {
  const prepared = await prepareHyMt3Model({
    spec: options.spec,
    modelDir: options.modelDir,
    offline: options.offline,
    url: options.url,
    device: options.device,
  });

  const tokRaw = JSON.parse(await fs.readFile(prepared.tokenizerPath, 'utf8')) as SerializedHyMt3Tokenizer;
  const tokenizer = new HyMt3Tokenizer(tokRaw);
  const cpuThreads = options.intraOpThreads ?? defaultIntraOpThreads();
  const memLimitMb = options.memLimitMb ?? 0;
  const deviceMode: HyMt3DeviceMode = options.device ?? 'auto';
  const tuningOverrides: Partial<NativeLlmEnvDefaults> = {
    ...(options.prefixCacheCapacity !== undefined ? { prefixCacheCapacity: options.prefixCacheCapacity } : {}),
    ...(options.specJudgeMargin !== undefined ? { specJudgeMargin: options.specJudgeMargin } : {}),
    ...(options.moeTopKThreshold !== undefined ? { moeTopKThreshold: options.moeTopKThreshold } : {}),
    ...(options.moeMinTopK !== undefined ? { moeMinTopK: options.moeMinTopK } : {}),
    ...(options.specJudgeStrictMargin !== undefined ? { specJudgeStrictMargin: options.specJudgeStrictMargin } : {}),
    ...(options.specJudgeUncertainMargin !== undefined ? { specJudgeUncertainMargin: options.specJudgeUncertainMargin } : {}),
    ...(options.specFullPassAccept !== undefined ? { specFullPassAccept: options.specFullPassAccept } : {}),
  };
  const resolvedTuning = resolveEngineLlmTuning(
    tuningOverrides,
    Boolean(options.draftBatchProvider || options.draftTokenIdsBatchProvider),
    prepared.config.arch === 'hunyuan-moe'
  );

  const session = await selectBackendSession(
    prepared,
    deviceMode,
    cpuThreads,
    memLimitMb,
    options.useLutGemm ?? false,
    resolvedTuning,
    options.customOps,
    options.kvQuant
  );

  const modelPath = session.runtime === 'ort-gpu' || (session.runtime === 'ort-cpu' && prepared.gpuOnnxPath)
    ? prepared.gpuOnnxPath!
    : prepared.onnxPath;

  const runtimeInfo: HyMt3RuntimeInfo = {
    provider: session.provider,
    runtime: session.runtime,
    cpuThreads,
    variant: prepared.variant,
    modelType: prepared.config.modelType,
    modelPath,
    memLimitMb,
    customOps: prepared.customOps,
    numLayers: prepared.config.numHiddenLayers,
    vocabSize: prepared.config.vocabSize,
    ...(session.deviceName ? { deviceName: session.deviceName } : {}),
  };

  return new HyMt3EngineImpl(
    prepared,
    tokenizer,
    session,
    runtimeInfo,
    options.draftProvider,
    options.draftBatchProvider,
    Object.keys(tuningOverrides).length > 0 ? tuningOverrides : undefined,
    {
      shortlistMode: options.shortlistMode,
      draftTokenIdsBatchProvider: options.draftTokenIdsBatchProvider,
      cascadeConfidenceThreshold: options.cascadeConfidenceThreshold,
    }
  );
}

interface SharedHyMt3Entry {
  key: string;
  engine: HyMt3EngineImpl;
  lastUsedAt: number;
  timer?: NodeJS.Timeout;
  timerTimeoutMs?: number;
  touched?: boolean;
}

const sharedEngines = new Map<string, SharedHyMt3Entry>();
const sharedLoadings = new Map<string, Promise<HyMt3EngineImpl>>();

function touchSharedIdleTimer(entry: SharedHyMt3Entry, timeoutMs: number): void {
  if (timeoutMs <= 0) {
    if (entry.timer) {
      clearTimeout(entry.timer);
      entry.timer = undefined;
      entry.timerTimeoutMs = undefined;
    }
    entry.touched = false;
    return;
  }
  if (entry.timer && entry.timerTimeoutMs === timeoutMs) {
    entry.touched = true;
    return;
  }
  resetSharedIdleTimer(entry, timeoutMs);
}

function resetSharedIdleTimer(entry: SharedHyMt3Entry, timeoutMs: number): void {
  if (entry.timer) {
    clearTimeout(entry.timer);
  }
  entry.timer = undefined;
  entry.timerTimeoutMs = undefined;
  entry.touched = false;
  if (timeoutMs <= 0) return;

  entry.timerTimeoutMs = timeoutMs;
  entry.timer = setTimeout(() => {
    if (sharedEngines.get(entry.key) !== entry) return;
    if (entry.engine.busy || entry.touched) {
      entry.lastUsedAt = Math.max(entry.lastUsedAt, entry.engine.lastActiveAt, Date.now());
      resetSharedIdleTimer(entry, timeoutMs);
      return;
    }
    sharedEngines.delete(entry.key);
    void entry.engine.destroy().catch(() => {});
  }, timeoutMs);
  entry.timer.unref?.();
}

async function evictIdleSharedEngines(maxKeep: number): Promise<boolean> {
  let evictedAny = false;
  while (sharedEngines.size > maxKeep) {
    let victim: SharedHyMt3Entry | null = null;
    let oldestTs = Infinity;
    for (const entry of sharedEngines.values()) {
      if (entry.engine.busy) continue;
      const activeTs = Math.max(entry.lastUsedAt, entry.engine.lastActiveAt);
      if (activeTs < oldestTs) {
        oldestTs = activeTs;
        victim = entry;
      }
    }
    if (!victim) break;
    sharedEngines.delete(victim.key);
    if (victim.timer) clearTimeout(victim.timer);
    await victim.engine.destroy().catch(() => {});
    evictedAny = true;
  }
  return evictedAny;
}

async function resolveDefaultOptions(
  options: GetSharedHyMt3EngineOptions = {}
): Promise<GetSharedHyMt3EngineOptions & { modelDir: string; idleTimeoutSec: number }> {
  const { getConfig } = await import('../config/index.js');
  const cfg = getConfig() as ReturnType<typeof getConfig> & {
    hyMt3?: string | false;
    hyMt3MemLimit?: number;
    hyMt3Device?: HyMt3DeviceMode;
    hyMt3Url?: string;
    workerIdleTimeout?: number;
  };
  return {
    ...options,
    spec: options.spec ?? cfg.hyMt3 ?? '1.8b',
    modelDir: options.modelDir ?? cfg.modelDir,
    offline: options.offline ?? cfg.enableOfflineMode,
    memLimitMb: options.memLimitMb ?? cfg.hyMt3MemLimit ?? 0,
    device: options.device ?? cfg.hyMt3Device ?? 'auto',
    url: options.url ?? (cfg.hyMt3Url || undefined),
    idleTimeoutSec: options.idleTimeoutSec ?? cfg.workerIdleTimeout ?? 60,
  };
}

function applyDraftProviders(engine: HyMt3EngineImpl, resolved: GetSharedHyMt3EngineOptions): void {
  if (resolved.draftProvider !== undefined) {
    engine.setDraftProvider(resolved.draftProvider);
  }
  if (resolved.draftBatchProvider !== undefined) {
    engine.setDraftBatchProvider(resolved.draftBatchProvider);
  }
  if (resolved.draftTokenIdsBatchProvider !== undefined) {
    engine.setDraftTokenIdsBatchProvider(resolved.draftTokenIdsBatchProvider);
  }
  if (resolved.cascadeConfidenceThreshold !== undefined) {
    engine.setCascadeConfidenceThreshold(resolved.cascadeConfidenceThreshold);
  }
}

export function discoverCascadeDraftSpec(
  targetSpec: ReturnType<typeof resolveHyMt3Variant>,
  modelDir: string,
  cascadeOverride?: string | false
): string | undefined {
  const is30B =
    targetSpec.variant.toLowerCase().includes('30b') ||
    targetSpec.packageDirName.toLowerCase().includes('30b');
  if (!is30B || cascadeOverride === false) return undefined;
  const rawToggle = (process.env.MTRAN_HY_MT3_CASCADE ?? '').trim().toLowerCase();
  if (rawToggle === '0' || rawToggle === 'false' || rawToggle === 'off') return undefined;

  const explicit = typeof cascadeOverride === 'string' && cascadeOverride.trim()
    ? cascadeOverride.trim()
    : process.env.MTRAN_HY_MT3_CASCADE_SPEC?.trim();
  if (explicit) {
    return explicit.toLowerCase().includes('30b') ? undefined : explicit;
  }

  const parentDir = targetSpec.localDir ? path.dirname(targetSpec.localDir) : undefined;
  const candidates = ['hy-mt3-1.8b-mixed', 'hy-mt3-1.8b', 'hy-mt3-1.8b-q2g16', 'hy-mt3-1.8b-q3', 'hy-mt3-1.8b-compact'];
  for (const base of [modelDir, ...(parentDir ? [parentDir] : [])]) {
    if (!base) continue;
    for (const dirName of candidates) {
      if (existsSync(path.join(base, dirName, 'manifest.json'))) {
        return base === modelDir ? dirName.replace(/^hy-mt3-/, '') : path.join(base, dirName);
      }
    }
  }
  return undefined;
}

function buildSharedEngineKey(
  spec: ReturnType<typeof resolveHyMt3Variant>,
  opts: { modelDir: string; memLimitMb?: number; device?: HyMt3DeviceMode; url?: string }
): string {
  const effectiveDevice = process.env.MT_CPU_ONLY === 'true' ? 'cpu' : (opts.device ?? 'auto');
  return `${spec.localDir ?? spec.packageDirName}|${path.resolve(opts.modelDir)}|mem=${opts.memLimitMb ?? 0}|dev=${effectiveDevice}|url=${opts.url ?? ''}`;
}

export async function getSharedHyMt3Engine(options: GetSharedHyMt3EngineOptions = {}): Promise<HyMt3ServiceEngine> {
  const resolvedBase = await resolveDefaultOptions(options);
  const spec = resolveHyMt3Variant(resolvedBase.spec, resolvedBase.modelDir);
  const isExplicitCascade =
    typeof resolvedBase.cascadeDraftSpec === 'string' && resolvedBase.cascadeDraftSpec.trim().length > 0;
  const cascadeSpec =
    resolvedBase.draftTokenIdsBatchProvider === undefined
      ? discoverCascadeDraftSpec(spec, resolvedBase.modelDir, resolvedBase.cascadeDraftSpec)
      : undefined;
  const resolved: GetSharedHyMt3EngineOptions & { modelDir: string; idleTimeoutSec: number } =
    cascadeSpec && resolvedBase.draftTokenIdsBatchProvider === undefined
      ? {
          ...resolvedBase,
          cascadeDraftSpec: cascadeSpec,
          draftTokenIdsBatchProvider: async (fromLang: string, toLang: string, texts: string[]) => {
            if (!isExplicitCascade) {
              const draftKey = buildSharedEngineKey(
                resolveHyMt3Variant(cascadeSpec, resolvedBase.modelDir),
                resolvedBase
              );
              if (sharedEngines.get(draftKey)?.engine.busy) return [];
            }
            const draftEng = await getSharedHyMt3Engine({
              spec: cascadeSpec,
              modelDir: resolvedBase.modelDir,
              offline: resolvedBase.offline,
              memLimitMb: resolvedBase.memLimitMb,
              intraOpThreads: resolvedBase.intraOpThreads,
              useLutGemm: resolvedBase.useLutGemm,
              customOps: resolvedBase.customOps,
              device: resolvedBase.device,
              url: resolvedBase.url,
              idleTimeoutSec: resolvedBase.idleTimeoutSec,
              draftProvider: resolvedBase.draftProvider,
              draftBatchProvider: resolvedBase.draftBatchProvider,
              cascadeDraftSpec: false,
            });
            if (!isExplicitCascade && draftEng.busy) return [];
            if (draftEng.translateTokenBatchForCascade) {
              return draftEng.translateTokenBatchForCascade(fromLang, toLang, texts);
            }
            const outs = await draftEng.translateBatchAsync?.(fromLang, toLang, texts);
            return outs ? outs.map(text => ({ tokenIds: null, text })) : [];
          },
        }
      : resolvedBase;
  const key = buildSharedEngineKey(spec, resolved);
  const idleTimeoutMs = Math.max(0, Number(resolved.idleTimeoutSec) || 0) * 1000;

  const existing = sharedEngines.get(key);
  if (existing) {
    applyDraftProviders(existing.engine, resolved);
    existing.lastUsedAt = Date.now();
    touchSharedIdleTimer(existing, idleTimeoutMs);
    return existing.engine;
  }

  const loading = sharedLoadings.get(key);
  if (loading) {
    const engine = await loading;
    applyDraftProviders(engine, resolved);
    const loadedEntry = sharedEngines.get(key);
    if (loadedEntry) {
      loadedEntry.lastUsedAt = Date.now();
      touchSharedIdleTimer(loadedEntry, idleTimeoutMs);
    }
    return engine;
  }

  const maxLoaded = Math.max(1, Number(process.env.MT_HY_MT3_MAX_LOADED) || 2);
  const promise = (async (): Promise<HyMt3EngineImpl> => {
    if (sharedEngines.size >= maxLoaded) {
      await evictIdleSharedEngines(maxLoaded - 1);
    }

    let engine: HyMt3EngineImpl;
    try {
      engine = await createHyMt3Engine(resolved);
    } catch (firstError) {
      const freed = await evictIdleSharedEngines(0);
      if (!freed) throw firstError;
      engine = await createHyMt3Engine(resolved);
    }

    const entry: SharedHyMt3Entry = {
      key,
      engine,
      lastUsedAt: Date.now(),
    };
    resetSharedIdleTimer(entry, idleTimeoutMs);
    sharedEngines.set(key, entry);
    return engine;
  })().finally(() => {
    if (sharedLoadings.get(key) === promise) {
      sharedLoadings.delete(key);
    }
  });

  sharedLoadings.set(key, promise);
  return promise;
}

export async function cleanupSharedHyMt3Engine(): Promise<void> {
  if (sharedLoadings.size > 0) {
    await Promise.allSettled([...sharedLoadings.values()]);
  }
  const entries = [...sharedEngines.values()];
  sharedEngines.clear();
  for (const entry of entries) {
    if (entry.timer) clearTimeout(entry.timer);
  }
  await Promise.all(entries.map(entry => entry.engine.destroy().catch(() => {})));
}

export function getSharedHyMt3RuntimeInfos(): HyMt3RuntimeInfo[] {
  const entries = [...sharedEngines.values()].sort(
    (a, b) => Math.max(b.lastUsedAt, b.engine.lastActiveAt) - Math.max(a.lastUsedAt, a.engine.lastActiveAt)
  );
  return entries.map(e => e.engine.backend);
}

export function getSharedHyMt3RuntimeInfo(): HyMt3RuntimeInfo | null {
  return getSharedHyMt3RuntimeInfos()[0] ?? null;
}
