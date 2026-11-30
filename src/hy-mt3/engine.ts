import * as ort from 'onnxruntime-node';
import { execFileSync, spawn, type ChildProcess } from 'node:child_process';
import { existsSync } from 'node:fs';
import fs from 'node:fs/promises';
import { availableParallelism } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createNativeLlmSession, hasNativeLlm } from '../core/native-llm.js';
import * as logger from '../logger/index.js';
import { prepareHyMt3Model, resolveHyMt3Variant } from './model-manager.js';
import {
  HyMt3Tokenizer,
  translateHtmlPreservingStructure,
  type SerializedHyMt3Tokenizer,
} from './tokenizer.js';
import type {
  GetSharedHyMt3EngineOptions,
  HyMt3DeviceMode,
  HyMt3DraftBatchProvider,
  HyMt3DraftProvider,
  HyMt3Provider,
  HyMt3RuntimeInfo,
  HyMt3RuntimeKind,
  HyMt3ServiceEngine,
  HyMt3TranslateOptions,
  PreparedHyMt3Model,
} from './types.js';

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
}

interface TranslateBatchBackendItem {
  suffixIds: Int32Array;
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
}

interface LlmBackendSession {
  readonly provider: HyMt3Provider;
  readonly runtime: HyMt3RuntimeKind;
  readonly deviceName?: string;
  translate(req: TranslateBackendRequest): Promise<Int32Array>;
  translateBatch(req: TranslateBatchBackendRequest): Promise<Int32Array[]>;
  close(): Promise<void>;
}

export function hasNativeLlmAddon(): boolean {
  return hasNativeLlm();
}

function defaultIntraOpThreads(): number {
  const logical = availableParallelism();
  if (logical <= 4) return logical;
  return Math.min(10, Math.max(1, logical - 6));
}

function resolveGpuWorkerBinary(kind: 'cuda' | 'metal'): string | undefined {
  const exe = process.platform === 'win32' && kind === 'cuda'
    ? 'hy-mt3-cuda-worker.exe'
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
    provider: 'cuda' | 'metal',
    deviceName?: string
  ) {
    this.proc = proc;
    this.provider = provider;
    this.runtime = provider === 'cuda' ? 'native-cuda' : 'native-metal';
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
    provider: 'cuda' | 'metal',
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
        4; // flags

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
      const specDraftLen = Math.max(1, Math.min(255, req.specDraftLen ?? 8));
      const flags = (req.ngramSpeculative === false ? 0 : 1) | ((specDraftLen & 0xff) << 8);
      writeU32(flags);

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
    if (req.items.length === 0) return Promise.resolve([]);
    return this.runSerialized(async () => {
      const prefix = req.sharedPrefixIds ?? new Int32Array(0);
      const shortlist = req.shortlistIds ?? new Int32Array(0);
      const stop = req.stopTokenIds ?? [req.eosTokenId];
      const batchSize = req.items.length;

      let totalBytes =
        4 + // cmd = 3
        4 + // batchSize
        4 + prefix.length * 4 +
        4 + shortlist.length * 4 +
        4 + stop.length * 4 +
        4 + // eosTokenId
        4 + // repPenalty
        4; // flags
      for (const item of req.items) {
        totalBytes += 4 + item.suffixIds.length * 4 + 4 + (item.draftIds?.length ?? 0) * 4 + 4;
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
      const specDraftLen = Math.max(1, Math.min(255, req.specDraftLen ?? 8));
      const flags = (req.ngramSpeculative === false ? 0 : 1) | ((specDraftLen & 0xff) << 8);
      writeU32(flags);

      for (const item of req.items) {
        writeI32Arr(item.suffixIds);
        writeI32Arr(item.draftIds ?? new Int32Array(0));
        writeU32(item.maxNewTokens ?? 2048);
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
      return results;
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
            prefixIds: req.sharedPrefixIds,
            suffixIds: item.suffixIds,
            shortlistIds: req.shortlistIds,
            penalizedIds: null,
            eosTokenId: req.eosTokenId,
            stopTokenIds: req.stopTokenIds,
            maxNewTokens: item.maxNewTokens,
            repetitionPenalty: req.repetitionPenalty,
            draftIds: item.draftIds,
            ngramSpeculative: req.ngramSpeculative,
            specDraftLen: req.specDraftLen,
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

const sentenceSegmenter = new Intl.Segmenter(undefined, { granularity: 'sentence' });

const COALESCE_WINDOW_MS = 1.5;
const COALESCE_MAX_BATCH = 16;
const NATIVE_MAX_BATCH = 32;

interface SegmentInput {
  before: string;
  content: string;
  after: string;
  sourceIds: Int32Array;
}

interface CoalesceItem extends SegmentInput {
  resolve: (out: string) => void;
  reject: (err: unknown) => void;
}

interface CoalesceGroup {
  fromLang: string;
  toLang: string;
  items: CoalesceItem[];
  timer: ReturnType<typeof setTimeout> | null;
  microtaskScheduled: boolean;
}

export class HyMt3EngineImpl implements HyMt3ServiceEngine {
  readonly identity: string;
  readonly backend: HyMt3RuntimeInfo;

  private queue: Promise<unknown> = Promise.resolve();
  private inFlight = 0;
  private closing = false;
  private closed?: Promise<void>;
  private draftProvider?: HyMt3DraftProvider;
  private draftBatchProvider?: HyMt3DraftBatchProvider;
  private readonly pendingGroups = new Map<string, CoalesceGroup>();

  constructor(
    private readonly prepared: PreparedHyMt3Model,
    private readonly tokenizer: HyMt3Tokenizer,
    private readonly session: LlmBackendSession,
    runtimeInfo: HyMt3RuntimeInfo,
    draftProvider?: HyMt3DraftProvider,
    draftBatchProvider?: HyMt3DraftBatchProvider
  ) {
    this.identity = prepared.identity;
    this.backend = runtimeInfo;
    this.draftProvider = draftProvider;
    this.draftBatchProvider = draftBatchProvider;
  }

  setDraftProvider(provider?: HyMt3DraftProvider): void {
    this.draftProvider = provider;
  }

  setDraftBatchProvider(provider?: HyMt3DraftBatchProvider): void {
    this.draftBatchProvider = provider;
  }

  private enqueue<T>(fn: () => Promise<T>): Promise<T> {
    if (this.closing) {
      return Promise.reject(new Error('Hy-MT3 engine is closing'));
    }
    this.inFlight++;
    const run = this.queue.then(fn, fn);
    this.queue = run.then(
      () => {
        this.inFlight--;
      },
      () => {
        this.inFlight--;
      }
    );
    return run;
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

  private async executeSegmentBatch(
    fromLang: string,
    toLang: string,
    segments: SegmentInput[]
  ): Promise<string[]> {
    if (segments.length === 0) return [];

    const repPenalty = this.prepared.config.recommendedRepetitionPenalty
      ?? (this.prepared.config.arch === 'hunyuan-moe' ? 1.0 : 1.05);
    const firstPrompt = this.tokenizer.encodeTranslationPrompt(
      fromLang,
      toLang,
      segments[0].content,
      segments[0].sourceIds
    );
    const sharedPrefixIds = firstPrompt.prefixIds;

    const draftTexts = await this.resolveDraftTexts(
      fromLang,
      toLang,
      segments.map(s => s.content)
    );

    if (segments.length === 1) {
      const seg = segments[0];
      const shortlistIds = this.tokenizer.buildShortlist(toLang, seg.sourceIds);
      const draftText = draftTexts[0];
      const draftIds = draftText && draftText.trim() ? this.tokenizer.encodePlain(draftText) : null;
      const maxNewTokens = Math.min(4096, Math.max(64, seg.sourceIds.length * 4 + 64));

      const outTokens = await this.enqueue(() =>
        this.session.translate({
          prefixIds: sharedPrefixIds,
          suffixIds: firstPrompt.suffixIds,
          shortlistIds,
          penalizedIds: null,
          eosTokenId: this.tokenizer.eosTokenId,
          stopTokenIds: this.tokenizer.stopTokenIds,
          maxNewTokens,
          repetitionPenalty: repPenalty,
          draftIds,
          ngramSpeculative: true,
          specDraftLen: 8,
        })
      );
      const decoded = this.tokenizer.decode(outTokens, { skipSpecialTokens: true });
      return [seg.before + decoded + seg.after];
    }

    let totalSourceLen = 0;
    for (let i = 0; i < segments.length; i++) {
      totalSourceLen += segments[i].sourceIds.length;
    }
    const unionSourceIds = new Int32Array(totalSourceLen);
    let unionOff = 0;
    const batchItems: TranslateBatchBackendItem[] = new Array(segments.length);
    for (let i = 0; i < segments.length; i++) {
      const seg = segments[i];
      unionSourceIds.set(seg.sourceIds, unionOff);
      unionOff += seg.sourceIds.length;
      const prompt = i === 0
        ? firstPrompt
        : this.tokenizer.encodeTranslationPrompt(fromLang, toLang, seg.content, seg.sourceIds);
      const draftText = draftTexts[i];
      const draftIds = draftText && draftText.trim() ? this.tokenizer.encodePlain(draftText) : null;
      const maxNewTokens = Math.min(4096, Math.max(64, seg.sourceIds.length * 4 + 64));
      batchItems[i] = {
        suffixIds: prompt.suffixIds,
        draftIds,
        maxNewTokens,
      };
    }

    const shortlistIds = this.tokenizer.buildShortlist(toLang, unionSourceIds);
    const tokenOutputs = await this.enqueue(() =>
      this.session.translateBatch({
        sharedPrefixIds,
        items: batchItems,
        shortlistIds,
        eosTokenId: this.tokenizer.eosTokenId,
        stopTokenIds: this.tokenizer.stopTokenIds,
        repetitionPenalty: repPenalty,
        ngramSpeculative: true,
        specDraftLen: 8,
      })
    );

    const outStrings = new Array<string>(segments.length);
    for (let i = 0; i < segments.length; i++) {
      const decoded = this.tokenizer.decode(tokenOutputs[i] ?? new Int32Array(0), { skipSpecialTokens: true });
      outStrings[i] = segments[i].before + decoded + segments[i].after;
    }
    return outStrings;
  }

  private flushCoalesceGroup(key: string): void {
    const group = this.pendingGroups.get(key);
    if (!group) return;
    this.pendingGroups.delete(key);
    if (group.timer) {
      clearTimeout(group.timer);
      group.timer = null;
    }
    group.microtaskScheduled = false;
    if (group.items.length === 0) return;

    this.executeSegmentBatch(group.fromLang, group.toLang, group.items).then(
      outputs => {
        for (let i = 0; i < group.items.length; i++) {
          group.items[i].resolve(outputs[i]);
        }
      },
      err => {
        for (let i = 0; i < group.items.length; i++) {
          group.items[i].reject(err);
        }
      }
    );
  }

  private enqueueCoalescedSegment(
    fromLang: string,
    toLang: string,
    segment: SegmentInput
  ): Promise<string> {
    if (this.closing) {
      return Promise.reject(new Error('Hy-MT3 engine is closing'));
    }
    const key = `${fromLang}\0${toLang}`;
    return new Promise<string>((resolve, reject) => {
      let group = this.pendingGroups.get(key);
      if (!group) {
        group = {
          fromLang,
          toLang,
          items: [],
          timer: null,
          microtaskScheduled: false,
        };
        this.pendingGroups.set(key, group);
      }
      group.items.push({ ...segment, resolve, reject });

      if (group.items.length >= COALESCE_MAX_BATCH) {
        this.flushCoalesceGroup(key);
        return;
      }

      if (!group.timer && !group.microtaskScheduled) {
        if (this.inFlight > 0) {
          group.timer = setTimeout(() => {
            this.flushCoalesceGroup(key);
          }, COALESCE_WINDOW_MS);
        } else {
          group.microtaskScheduled = true;
          const capturedGroup = group;
          queueMicrotask(() => {
            if (this.pendingGroups.get(key) === capturedGroup) {
              this.flushCoalesceGroup(key);
            }
          });
        }
      }
    });
  }

  private async translatePlain(fromLang: string, toLang: string, text: string): Promise<string> {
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
      });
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
        });
      }
      const left = await this.translatePlain(fromLang, toLang, content.slice(0, mid));
      const right = await this.translatePlain(fromLang, toLang, content.slice(mid));
      return before + left + right + after;
    }

    const parts = await this.translateBatchAsync(fromLang, toLang, sentences, { html: false });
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
        this.translateBatchAsync(fromLang, toLang, texts, { html: false })
      );
    }
    return this.translatePlain(fromLang, toLang, text);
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
            this.translateBatchAsync(fromLang, toLang, sub, { html: false })
          )
        )
      );
    }

    const results = new Array<string>(texts.length);
    const segmentItems: Array<{ index: number; seg: SegmentInput }> = [];
    const longTasks: Array<{ index: number; promise: Promise<string> }> = [];
    const maxSourceTokens = 3072;

    for (let i = 0; i < texts.length; i++) {
      const text = texts[i];
      if (!text) {
        results[i] = '';
        continue;
      }
      const split = splitOuterWhitespace(text);
      if (!split) {
        results[i] = text;
        continue;
      }
      const probeIds = this.tokenizer.encodePlain(split.content);
      if (probeIds.length <= maxSourceTokens) {
        segmentItems.push({
          index: i,
          seg: {
            before: split.before,
            content: split.content,
            after: split.after,
            sourceIds: probeIds,
          },
        });
      } else {
        longTasks.push({ index: i, promise: this.translatePlain(fromLang, toLang, text) });
      }
    }

    for (let start = 0; start < segmentItems.length; start += NATIVE_MAX_BATCH) {
      const slice = segmentItems.slice(start, start + NATIVE_MAX_BATCH);
      const outputs = await this.executeSegmentBatch(
        fromLang,
        toLang,
        slice.map(s => s.seg)
      );
      for (let j = 0; j < slice.length; j++) {
        results[slice[j].index] = outputs[j];
      }
    }

    if (longTasks.length > 0) {
      const longOuts = await Promise.all(longTasks.map(t => t.promise));
      for (let j = 0; j < longTasks.length; j++) {
        results[longTasks[j].index] = longOuts[j];
      }
    }

    return results;
  }

  destroy(): Promise<void> {
    if (this.closed) return this.closed;
    this.closing = true;
    for (const [key, group] of this.pendingGroups) {
      this.pendingGroups.delete(key);
      if (group.timer) clearTimeout(group.timer);
      const err = new Error('Hy-MT3 engine is closing');
      for (const item of group.items) item.reject(err);
    }
    this.closed = (async () => {
      await this.queue.catch(() => {});
      await this.session.close();
    })();
    return this.closed;
  }
}

async function tryNativeGpuWorker(
  kind: 'cuda' | 'metal',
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
  forceCustomOps?: boolean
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
      prefixCacheCapacity: 16,
      memLimitMb,
    });
    if (native) {
      const nativeWithBatch = native as typeof native & {
        translateBatch?: (req: {
          sharedPrefixIds?: Int32Array | BigInt64Array;
          items: Array<{
            suffixIds: Int32Array | BigInt64Array;
            draftIds?: Int32Array | BigInt64Array | null;
            maxNewTokens?: number;
          }>;
          shortlistIds?: Int32Array | null;
          eosTokenId: number;
          stopTokenIds?: Int32Array | number[];
          repetitionPenalty?: number;
          ngramSpeculative?: boolean;
          specDraftLen?: number;
        }) => Promise<{ tokens: Int32Array[] }>;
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
            draftIds: req.draftIds,
            ngramSpeculative: req.ngramSpeculative,
            specDraftLen: req.specDraftLen,
          });
          return res.tokens;
        },
        async translateBatch(req) {
          if (nativeWithBatch.translateBatch) {
            const res = await nativeWithBatch.translateBatch({
              sharedPrefixIds: req.sharedPrefixIds,
              items: req.items.map(it => ({
                suffixIds: it.suffixIds,
                draftIds: it.draftIds,
                maxNewTokens: it.maxNewTokens,
              })),
              shortlistIds: req.shortlistIds,
              eosTokenId: req.eosTokenId,
              stopTokenIds: req.stopTokenIds,
              repetitionPenalty: req.repetitionPenalty,
              ngramSpeculative: req.ngramSpeculative,
              specDraftLen: req.specDraftLen,
            });
            return res.tokens;
          }
          const out: Int32Array[] = [];
          for (const item of req.items) {
            const res = await native.translate({
              prefixIds: req.sharedPrefixIds,
              suffixIds: item.suffixIds,
              shortlistIds: req.shortlistIds,
              penalizedIds: null,
              eosTokenId: req.eosTokenId,
              stopTokenIds: req.stopTokenIds,
              maxNewTokens: item.maxNewTokens,
              draftIds: item.draftIds,
              ngramSpeculative: req.ngramSpeculative,
              specDraftLen: req.specDraftLen,
            });
            out.push(res.tokens);
          }
          return out;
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
  forceCustomOps?: boolean
): Promise<LlmBackendSession> {
  const effectiveDevice: HyMt3DeviceMode = process.env.MT_CPU_ONLY === 'true' ? 'cpu' : deviceMode;

  if (effectiveDevice === 'cpu') {
    return tryCpuSession(prepared, cpuThreads, memLimitMb, useLutGemm, forceCustomOps);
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

  return tryCpuSession(prepared, cpuThreads, memLimitMb, useLutGemm, forceCustomOps);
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

  const session = await selectBackendSession(
    prepared,
    deviceMode,
    cpuThreads,
    memLimitMb,
    options.useLutGemm ?? false,
    options.customOps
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
    options.draftBatchProvider
  );
}

let sharedEngine: HyMt3EngineImpl | null = null;
let sharedEngineKey = '';
let sharedLoading: { key: string; promise: Promise<HyMt3EngineImpl> } | null = null;

async function resolveDefaultOptions(
  options: GetSharedHyMt3EngineOptions = {}
): Promise<GetSharedHyMt3EngineOptions & { modelDir: string }> {
  if (options.modelDir !== undefined && options.spec !== undefined) {
    return options as GetSharedHyMt3EngineOptions & { modelDir: string };
  }
  const { getConfig } = await import('../config/index.js');
  const cfg = getConfig() as ReturnType<typeof getConfig> & {
    hyMt3?: string | false;
    hyMt3MemLimit?: number;
    hyMt3Device?: HyMt3DeviceMode;
    hyMt3Url?: string;
  };
  return {
    ...options,
    spec: options.spec ?? cfg.hyMt3 ?? '1.8b',
    modelDir: options.modelDir ?? cfg.modelDir,
    offline: options.offline ?? cfg.enableOfflineMode,
    memLimitMb: options.memLimitMb ?? cfg.hyMt3MemLimit ?? 0,
    device: options.device ?? cfg.hyMt3Device ?? 'auto',
    url: options.url ?? (cfg.hyMt3Url || undefined),
  };
}

export async function getSharedHyMt3Engine(options: GetSharedHyMt3EngineOptions = {}): Promise<HyMt3ServiceEngine> {
  const resolved = await resolveDefaultOptions(options);
  const spec = resolveHyMt3Variant(resolved.spec);
  const effectiveDevice = process.env.MT_CPU_ONLY === 'true' ? 'cpu' : (resolved.device ?? 'auto');
  const key = `${spec.localDir ?? spec.packageDirName}|${path.resolve(resolved.modelDir)}|mem=${resolved.memLimitMb ?? 0}|dev=${effectiveDevice}|url=${resolved.url ?? ''}`;

  if (sharedEngine && sharedEngineKey === key) {
    if (resolved.draftProvider !== undefined) {
      sharedEngine.setDraftProvider(resolved.draftProvider);
    }
    if (resolved.draftBatchProvider !== undefined) {
      sharedEngine.setDraftBatchProvider(resolved.draftBatchProvider);
    }
    return sharedEngine;
  }

  if (sharedLoading && sharedLoading.key === key) {
    const engine = await sharedLoading.promise;
    if (resolved.draftProvider !== undefined) {
      engine.setDraftProvider(resolved.draftProvider);
    }
    if (resolved.draftBatchProvider !== undefined) {
      engine.setDraftBatchProvider(resolved.draftBatchProvider);
    }
    return engine;
  }

  if (sharedEngine && sharedEngineKey !== key) {
    const old = sharedEngine;
    sharedEngine = null;
    sharedEngineKey = '';
    await old.destroy().catch(() => {});
  }

  const promise = createHyMt3Engine(resolved)
    .then(engine => {
      sharedEngine = engine;
      sharedEngineKey = key;
      return engine;
    })
    .finally(() => {
      if (sharedLoading?.key === key) sharedLoading = null;
    });

  sharedLoading = { key, promise };
  return promise;
}

export async function cleanupSharedHyMt3Engine(): Promise<void> {
  if (sharedLoading) {
    await sharedLoading.promise.catch(() => {});
  }
  if (sharedEngine) {
    const engine = sharedEngine;
    sharedEngine = null;
    sharedEngineKey = '';
    await engine.destroy();
  }
}

export function getSharedHyMt3RuntimeInfo(): HyMt3RuntimeInfo | null {
  return sharedEngine ? sharedEngine.backend : null;
}
