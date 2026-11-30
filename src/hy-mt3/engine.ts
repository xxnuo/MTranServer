import * as ort from 'onnxruntime-node';
import { existsSync } from 'node:fs';
import fs from 'node:fs/promises';
import { createRequire } from 'node:module';
import { availableParallelism } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as logger from '../logger/index.js';
import { prepareHyMt3Model, resolveHyMt3Variant } from './model-manager.js';
import {
  HyMt3Tokenizer,
  translateHtmlPreservingStructure,
  type SerializedHyMt3Tokenizer,
} from './tokenizer.js';
import type {
  GetSharedHyMt3EngineOptions,
  HyMt3DraftProvider,
  HyMt3RuntimeInfo,
  HyMt3ServiceEngine,
  HyMt3TranslateOptions,
  PreparedHyMt3Model,
} from './types.js';

interface NativeLlmInitOptions {
  numLayers?: number;
  numKvHeads?: number;
  headDim?: number;
  maxSeqLen?: number;
  intraOpThreads?: number;
  interOpThreads?: number;
  useLutGemm?: boolean;
  prefixCacheCapacity?: number;
  memLimitMb?: number;
}

interface NativeLlmTranslateRequest {
  prefixIds?: Int32Array | BigInt64Array;
  suffixIds: Int32Array | BigInt64Array;
  shortlistIds?: Int32Array | null;
  penalizedIds?: Int32Array | null;
  eosTokenId: number;
  stopTokenIds?: Int32Array | number[];
  maxNewTokens?: number;
  draftIds?: Int32Array | BigInt64Array | null;
  ngramSpeculative?: boolean;
  specDraftLen?: number;
}

interface NativeLlmTranslateResult {
  tokens: Int32Array;
  stats?: {
    prefixHit: boolean;
    forwardCalls: number;
    promptTokens: number;
    generatedTokens: number;
    acceptedDraftTokens: number;
    speculativeSteps: number;
    ttftMs: number;
    totalMs: number;
  };
}

interface NativeLlmBinding {
  llmVersion?: number;
  llmInit?: (modelPath: string, ortLibraryPath: string, options?: NativeLlmInitOptions) => Promise<object>;
  llmTranslate?: (handle: object, req: NativeLlmTranslateRequest) => Promise<NativeLlmTranslateResult>;
  llmClose?: (handle: object) => Promise<void>;
}

let cachedNativeBinding: NativeLlmBinding | undefined;
let bindingProbed = false;

function loadNativeLlmBinding(): NativeLlmBinding | undefined {
  if (bindingProbed) return cachedNativeBinding;
  bindingProbed = true;
  if (!['win32', 'linux', 'darwin'].includes(process.platform) || !['x64', 'arm64'].includes(process.arch)) {
    return undefined;
  }
  const filename = `onnx-async-${process.platform}-${process.arch}.node`;
  const candidates = [
    new URL(`./${filename}`, import.meta.url),
    new URL(`../../dist/${filename}`, import.meta.url),
  ];
  const addon = candidates.find(url => existsSync(url));
  if (!addon) return undefined;
  try {
    const require = createRequire(import.meta.url);
    const mod = require(fileURLToPath(addon)) as NativeLlmBinding;
    if (
      mod?.llmVersion === 1 &&
      typeof mod.llmInit === 'function' &&
      typeof mod.llmTranslate === 'function' &&
      typeof mod.llmClose === 'function'
    ) {
      cachedNativeBinding = mod;
    }
  } catch (error) {
    logger.warn(`Native Hy-MT3 LLM addon unavailable; falling back to ORT JS: ${error}`);
  }
  return cachedNativeBinding;
}

export function hasNativeLlmAddon(): boolean {
  return !!loadNativeLlmBinding();
}

function resolveOrtLibraryPath(): string {
  const require = createRequire(import.meta.url);
  const libraryName =
    process.platform === 'win32'
      ? 'onnxruntime.dll'
      : process.platform === 'darwin'
        ? 'libonnxruntime.1.dylib'
        : 'libonnxruntime.so.1';
  return path.resolve(
    path.dirname(require.resolve('onnxruntime-node')),
    '../bin/napi-v6',
    process.platform,
    process.arch,
    libraryName
  );
}

function defaultIntraOpThreads(): number {
  const logical = availableParallelism();
  if (logical <= 4) return logical;
  return Math.min(10, Math.max(1, logical - 6));
}

interface LlmBackendSession {
  readonly runtime: 'native-llm' | 'ort-cpu';
  translate(req: NativeLlmTranslateRequest): Promise<Int32Array>;
  close(): Promise<void>;
}

async function createNativeSessionWrapper(
  modelPath: string,
  options: NativeLlmInitOptions
): Promise<LlmBackendSession | undefined> {
  const binding = loadNativeLlmBinding();
  if (!binding || !binding.llmInit || !binding.llmTranslate || !binding.llmClose) return undefined;
  const ortLibrary = resolveOrtLibraryPath();
  const handle = await binding.llmInit(modelPath, ortLibrary, options);
  return {
    runtime: 'native-llm',
    async translate(req) {
      const res = await binding.llmTranslate!(handle, req);
      return res.tokens;
    },
    close: () => binding.llmClose!(handle),
  };
}

async function createOrtFallbackSession(
  prepared: PreparedHyMt3Model,
  cpuThreads: number
): Promise<LlmBackendSession> {
  const session = await ort.InferenceSession.create(prepared.onnxPath, {
    executionProviders: ['cpu'],
    intraOpNumThreads: cpuThreads,
    interOpNumThreads: 1,
    graphOptimizationLevel: 'all',
  });
  const L = prepared.config.numHiddenLayers;
  const kvHeads = prepared.config.numKeyValueHeads;
  const headDim = prepared.config.headDim;

  return {
    runtime: 'ort-cpu',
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

      const emptyShortlist = new ort.Tensor(
        'int32',
        req.shortlistIds && req.shortlistIds.length > 0 ? req.shortlistIds : new Int32Array(0),
        [req.shortlistIds?.length ?? 0]
      );
      const emptyPen = new ort.Tensor(
        'int32',
        req.penalizedIds && req.penalizedIds.length > 0 ? req.penalizedIds : new Int32Array(0),
        [req.penalizedIds?.length ?? 0]
      );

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
          shortlist_ids: emptyShortlist,
          penalized_ids: emptyPen,
        };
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
        emptyShortlist.dispose();
        emptyPen.dispose();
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

  private async translateSingleSegment(fromLang: string, toLang: string, content: string): Promise<string> {
    const { prefixIds, suffixIds, sourceIds } = this.tokenizer.encodeTranslationPrompt(fromLang, toLang, content);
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

    const maxNewTokens = Math.min(
      4096,
      Math.max(64, sourceIds.length * 4 + 64)
    );

    const outTokens = await this.enqueue(() =>
      this.session.translate({
        prefixIds,
        suffixIds,
        shortlistIds,
        penalizedIds: null,
        eosTokenId: this.tokenizer.eosTokenId,
        stopTokenIds: this.tokenizer.stopTokenIds,
        maxNewTokens,
        draftIds,
        ngramSpeculative: true,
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
      const translated = await this.translateSingleSegment(fromLang, toLang, content);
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

export async function createHyMt3Engine(options: GetSharedHyMt3EngineOptions & { modelDir: string }): Promise<HyMt3EngineImpl> {
  const hasAddon = hasNativeLlmAddon();
  const customOps = options.customOps ?? hasAddon;
  const prepared = await prepareHyMt3Model({
    spec: options.spec,
    modelDir: options.modelDir,
    offline: options.offline,
    customOps,
  });

  const tokRaw = JSON.parse(await fs.readFile(prepared.tokenizerPath, 'utf8')) as SerializedHyMt3Tokenizer;
  const tokenizer = new HyMt3Tokenizer(tokRaw);
  const cpuThreads = options.intraOpThreads ?? defaultIntraOpThreads();
  const memLimitMb = options.memLimitMb ?? 0;

  let session: LlmBackendSession | undefined;
  if (customOps && hasAddon) {
    try {
      session = await createNativeSessionWrapper(prepared.onnxPath, {
        numLayers: prepared.config.numHiddenLayers,
        numKvHeads: prepared.config.numKeyValueHeads,
        headDim: prepared.config.headDim,
        maxSeqLen: 2048,
        intraOpThreads: cpuThreads,
        interOpThreads: 1,
        useLutGemm: options.useLutGemm ?? true,
        prefixCacheCapacity: 16,
        memLimitMb,
      });
    } catch (error) {
      logger.warn(`Native Hy-MT3 LLM session init failed: ${error}`);
      session = undefined;
    }
  }

  if (!session) {
    if (customOps) {
      throw new Error(
        `Hy-MT3 model requires native addon (llmVersion=1) for customOps=true, but addon could not be initialized`
      );
    }
    session = await createOrtFallbackSession(prepared, cpuThreads);
  }

  const runtimeInfo: HyMt3RuntimeInfo = {
    provider: 'cpu',
    runtime: session.runtime,
    cpuThreads,
    variant: prepared.variant,
    modelType: prepared.config.modelType,
    modelPath: prepared.onnxPath,
    memLimitMb,
    customOps: prepared.customOps,
    numLayers: prepared.config.numHiddenLayers,
    vocabSize: prepared.config.vocabSize,
  };

  return new HyMt3EngineImpl(prepared, tokenizer, session, runtimeInfo, options.draftProvider);
}

let sharedEngine: HyMt3EngineImpl | null = null;
let sharedEngineKey = '';
let sharedLoading: { key: string; promise: Promise<HyMt3EngineImpl> } | null = null;

async function resolveDefaultOptions(options: GetSharedHyMt3EngineOptions = {}): Promise<GetSharedHyMt3EngineOptions & { modelDir: string }> {
  if (options.modelDir !== undefined && options.spec !== undefined) {
    return options as GetSharedHyMt3EngineOptions & { modelDir: string };
  }
  const { getConfig } = await import('../config/index.js');
  const cfg = getConfig() as ReturnType<typeof getConfig> & { hyMt3?: string | false; hyMt3MemLimit?: number };
  return {
    ...options,
    spec: options.spec ?? cfg.hyMt3 ?? '1.8b',
    modelDir: options.modelDir ?? cfg.modelDir,
    offline: options.offline ?? cfg.enableOfflineMode,
    memLimitMb: options.memLimitMb ?? cfg.hyMt3MemLimit ?? 0,
  };
}

export async function getSharedHyMt3Engine(options: GetSharedHyMt3EngineOptions = {}): Promise<HyMt3ServiceEngine> {
  const resolved = await resolveDefaultOptions(options);
  const spec = resolveHyMt3Variant(resolved.spec);
  const customOps = resolved.customOps ?? hasNativeLlmAddon();
  const key = `${spec.cacheKey}|${path.resolve(resolved.modelDir)}|mem=${resolved.memLimitMb ?? 0}|custom=${customOps}`;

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
