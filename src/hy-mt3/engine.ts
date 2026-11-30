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

interface LlmBackendSession {
  readonly provider: HyMt3Provider;
  readonly runtime: HyMt3RuntimeKind;
  readonly deviceName?: string;
  translate(req: TranslateBackendRequest): Promise<Int32Array>;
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

  async translate(req: TranslateBackendRequest): Promise<Int32Array> {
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
    const specDraftLen = Math.max(1, Math.min(255, req.specDraftLen ?? 4));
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

  return {
    provider,
    runtime: provider === 'cpu' ? 'ort-cpu' : 'ort-gpu',
    async translate(req) {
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

export class HyMt3EngineImpl implements HyMt3ServiceEngine {
  readonly identity: string;
  readonly backend: HyMt3RuntimeInfo;

  private queue: Promise<unknown> = Promise.resolve();
  private inFlight = 0;
  private closing = false;
  private closed?: Promise<void>;
  private draftProvider?: HyMt3DraftProvider;

  constructor(
    private readonly prepared: PreparedHyMt3Model,
    private readonly tokenizer: HyMt3Tokenizer,
    private readonly session: LlmBackendSession,
    runtimeInfo: HyMt3RuntimeInfo,
    draftProvider?: HyMt3DraftProvider
  ) {
    this.identity = prepared.identity;
    this.backend = runtimeInfo;
    this.draftProvider = draftProvider;
  }

  setDraftProvider(provider?: HyMt3DraftProvider): void {
    this.draftProvider = provider;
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

  private async translateSingleSegment(
    fromLang: string,
    toLang: string,
    content: string,
    preEncodedSourceIds?: Int32Array
  ): Promise<string> {
    const { prefixIds, suffixIds, sourceIds } = this.tokenizer.encodeTranslationPrompt(
      fromLang,
      toLang,
      content,
      preEncodedSourceIds
    );
    const shortlistIds = this.tokenizer.buildShortlist(toLang, sourceIds);

    let draftIds: Int32Array | null = null;
    if (this.draftProvider) {
      try {
        const draftText = await this.draftProvider(fromLang, toLang, content);
        if (draftText && draftText.trim()) {
          draftIds = this.tokenizer.encodePlain(draftText);
        }
      } catch {
        draftIds = null;
      }
    }

    const maxNewTokens = Math.min(4096, Math.max(64, sourceIds.length * 4 + 64));
    const repPenalty = this.prepared.config.recommendedRepetitionPenalty
      ?? (this.prepared.config.arch === 'hunyuan-moe' ? 1.0 : 1.05);

    const outTokens = await this.enqueue(() =>
      this.session.translate({
        prefixIds,
        suffixIds,
        shortlistIds,
        penalizedIds: null,
        eosTokenId: this.tokenizer.eosTokenId,
        stopTokenIds: this.tokenizer.stopTokenIds,
        maxNewTokens,
        repetitionPenalty: repPenalty,
        draftIds,
        ngramSpeculative: true,
        specDraftLen: 4,
      })
    );

    return this.tokenizer.decode(outTokens, { skipSpecialTokens: true });
  }

  private async translatePlain(fromLang: string, toLang: string, text: string): Promise<string> {
    if (!text) return '';
    const split = splitOuterWhitespace(text);
    if (!split) return text;

    const { before, content, after } = split;
    const maxSourceTokens = 3072;
    const probeIds = this.tokenizer.encodePlain(content);
    if (probeIds.length <= maxSourceTokens) {
      const translated = await this.translateSingleSegment(fromLang, toLang, content, probeIds);
      return before + translated + after;
    }

    const sentences = [...sentenceSegmenter.segment(content)].map(s => s.segment);
    if (sentences.length <= 1) {
      const mid = Math.floor(content.length / 2);
      if (mid === 0) {
        const translated = await this.translateSingleSegment(fromLang, toLang, content);
        return before + translated + after;
      }
      const left = await this.translatePlain(fromLang, toLang, content.slice(0, mid));
      const right = await this.translatePlain(fromLang, toLang, content.slice(mid));
      return before + left + right + after;
    }

    const parts: string[] = [];
    for (const s of sentences) {
      parts.push(await this.translatePlain(fromLang, toLang, s));
    }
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
    const results = new Array<string>(texts.length);
    for (let i = 0; i < texts.length; i++) {
      results[i] = await this.translateAsync(fromLang, toLang, texts[i], options);
    }
    return results;
  }

  destroy(): Promise<void> {
    if (this.closed) return this.closed;
    this.closing = true;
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

  return new HyMt3EngineImpl(prepared, tokenizer, session, runtimeInfo, options.draftProvider);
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
    return sharedEngine;
  }

  if (sharedLoading && sharedLoading.key === key) {
    const engine = await sharedLoading.promise;
    if (resolved.draftProvider !== undefined) {
      engine.setDraftProvider(resolved.draftProvider);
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
