import { loadNativeBinding, NativeRunError, resolveOrtLibraryPath } from './native.js';
import * as logger from '../logger/index.js';

export type LlmInitOptions = {
  numLayers?: number;
  numKvHeads?: number;
  headDim?: number;
  maxSeqLen?: number;
  intraOpThreads?: number;
  interOpThreads?: number;
  useLutGemm?: boolean;
  prefixCacheCapacity?: number;
  memLimitMb?: number;
  provider?: 'cpu' | 'webgpu' | 'cuda' | 'dml' | 'coreml';
  moeTopKThreshold?: number;
  moeMinTopK?: number;
  kvQuant?: 'f16' | 'i8';
  prepackFullVocab?: boolean;
};

export type LlmTranslateRequest = {
  prefixIds?: Int32Array | BigInt64Array | number[];
  suffixIds?: Int32Array | BigInt64Array | number[];
  shortlistIds?: Int32Array | null;
  penalizedIds?: Int32Array | null;
  eosTokenId: number;
  stopTokenIds?: Int32Array | number[];
  maxNewTokens?: number;
  repetitionPenalty?: number;
  draftIds?: Int32Array | BigInt64Array | number[] | null;
  ngramSpeculative?: boolean;
  specDraftLen?: number;
  specJudgeMargin?: number;
  oneShotDraftPrefill?: boolean;
  specJudgeStrictMargin?: number;
  specJudgeUncertainMargin?: number;
  specFullPassAccept?: boolean;
};

export type LlmBatchTranslateItem = {
  prefixIds?: Int32Array | BigInt64Array | number[];
  suffixIds: Int32Array | BigInt64Array | number[];
  shortlistIds?: Int32Array | null;
  draftIds?: Int32Array | BigInt64Array | number[] | null;
  maxNewTokens?: number;
};

export type LlmBatchTranslateRequest = {
  sharedPrefixIds?: Int32Array | BigInt64Array | number[];
  items: LlmBatchTranslateItem[];
  shortlistIds?: Int32Array | null;
  eosTokenId: number;
  stopTokenIds?: Int32Array | number[];
  repetitionPenalty?: number;
  ngramSpeculative?: boolean;
  specDraftLen?: number;
  specJudgeMargin?: number;
  oneShotDraftPrefill?: boolean;
  moeTopKThreshold?: number;
  moeMinTopK?: number;
  specJudgeStrictMargin?: number;
  specJudgeUncertainMargin?: number;
  specFullPassAccept?: boolean;
};

export type LlmBatchTranslateStats = {
  prefixHit: boolean;
  forwardCalls: number;
  promptTokens: number;
  generatedTokens: number;
  acceptedDraftTokens: number;
  totalMs: number;
  meanMaxProb?: number;
  minMaxProb?: number;
  itemMeanMaxProbs?: Float32Array;
  itemMinMaxProbs?: Float32Array;
};

export type LlmBatchTranslateResult = {
  tokens: Int32Array[];
  stats: LlmBatchTranslateStats;
};

export type LlmTranslateStats = {
  prefixHit: boolean;
  forwardCalls: number;
  promptTokens: number;
  generatedTokens: number;
  acceptedDraftTokens: number;
  speculativeSteps: number;
  ttftMs: number;
  totalMs: number;
  meanMaxProb?: number;
  minMaxProb?: number;
  itemMeanMaxProbs?: Float32Array;
  itemMinMaxProbs?: Float32Array;
};

export type LlmTranslateResult = {
  tokens: Int32Array;
  stats: LlmTranslateStats;
};

export type NativeLlmSession = {
  backend: string;
  translate(request: LlmTranslateRequest): Promise<LlmTranslateResult>;
  translateBatch?(request: LlmBatchTranslateRequest): Promise<LlmBatchTranslateResult>;
  close(): Promise<void>;
};

export function hasNativeLlm() {
  return loadNativeBinding()?.llmVersion === 1;
}

export function getNativeLlmBackend() {
  return loadNativeBinding()?.llmBackend;
}

export type NativeLlmEnvDefaults = {
  prefixCacheCapacity: number;
  specJudgeMargin: number;
  moeTopKThreshold: number;
  moeMinTopK: number;
  specJudgeStrictMargin: number;
  specJudgeUncertainMargin: number;
  specFullPassAccept: boolean;
  kvQuant?: 'f16' | 'i8';
};

function parseNonNegIntEnv(raw: string | undefined, fallback: number, minVal = 0): number {
  if (raw === undefined || raw.trim() === '') return fallback;
  const n = Number(raw);
  return Number.isSafeInteger(n) && n >= minVal ? n : fallback;
}

function parseFloatEnv(raw: string | undefined, fallback: number, minExclusive: boolean, minVal: number, maxVal = Infinity): number {
  if (raw === undefined || raw.trim() === '') return fallback;
  const n = Number(raw);
  if (!Number.isFinite(n)) return fallback;
  if (minExclusive ? n <= minVal : n < minVal) return fallback;
  return Math.min(maxVal, n);
}

function parseBoolEnv(raw: string | undefined, fallback: boolean): boolean {
  if (raw === undefined || raw.trim() === '') return fallback;
  const norm = raw.trim().toLowerCase();
  if (norm === '1' || norm === 'true' || norm === 'yes') return true;
  if (norm === '0' || norm === 'false' || norm === 'no') return false;
  return fallback;
}

/** Read Hy-MT3 performance tuning env vars with safe lossless defaults. */
export function resolveNativeLlmEnvDefaults(): NativeLlmEnvDefaults {
  const rawKv = process.env.MTRAN_LLM_KV_QUANT?.trim().toLowerCase();
  const kvQuant: 'f16' | 'i8' | undefined = rawKv === 'i8' || rawKv === 'int8' ? 'i8' : rawKv === 'f16' || rawKv === 'fp16' ? 'f16' : undefined;
  return {
    prefixCacheCapacity: parseNonNegIntEnv(process.env.MTRAN_LLM_PREFIX_CACHE_CAPACITY, 128, 0),
    specJudgeMargin: parseFloatEnv(process.env.MTRAN_LLM_SPEC_JUDGE_MARGIN, 0.0, false, 0.0),
    moeTopKThreshold: parseFloatEnv(process.env.MTRAN_LLM_MOE_TOPK_THRESHOLD, 1.0, true, 0.0, 1.0),
    moeMinTopK: parseNonNegIntEnv(process.env.MTRAN_LLM_MOE_MIN_TOPK, 2, 1),
    specJudgeStrictMargin: parseFloatEnv(process.env.MTRAN_LLM_SPEC_STRICT_MARGIN, 0.0, false, 0.0),
    specJudgeUncertainMargin: parseFloatEnv(process.env.MTRAN_LLM_SPEC_UNCERTAIN_MARGIN, 0.0, false, 0.0),
    specFullPassAccept: parseBoolEnv(process.env.MTRAN_LLM_SPEC_FULL_PASS, false),
    ...(kvQuant ? { kvQuant } : {}),
  };
}

export async function createNativeLlmSession(
  model: string,
  options: LlmInitOptions = {},
): Promise<NativeLlmSession | undefined> {
  const binding = loadNativeBinding() as (ReturnType<typeof loadNativeBinding> & {
    llmTranslateBatch?: (handle: object, request: LlmBatchTranslateRequest) => Promise<LlmBatchTranslateResult>;
  }) | undefined;
  if (!binding || binding.llmVersion !== 1 || !binding.llmInit || !binding.llmTranslate || !binding.llmClose) return;
  try {
    let library = '';
    try {
      library = resolveOrtLibraryPath();
    } catch {
      // DirectCpuLlmEngine runs standalone without libonnxruntime; C++ ORT fallback reports if needed.
    }
    const envDefaults = resolveNativeLlmEnvDefaults();
    const resolvedOptions: LlmInitOptions = {
      ...options,
      useLutGemm: options.useLutGemm ?? false,
      prefixCacheCapacity: options.prefixCacheCapacity ?? envDefaults.prefixCacheCapacity,
      moeTopKThreshold: options.moeTopKThreshold ?? envDefaults.moeTopKThreshold,
      moeMinTopK: options.moeMinTopK ?? envDefaults.moeMinTopK,
      ...(options.kvQuant ?? envDefaults.kvQuant ? { kvQuant: options.kvQuant ?? envDefaults.kvQuant } : {}),
    };
    const handle = await binding.llmInit(model, library, resolvedOptions);
    let closed: Promise<void> | undefined;
    return {
      backend: binding.llmBackend ?? 'scalar',
      translate: async (request: LlmTranslateRequest) => {
        if (closed) throw new Error('LLM session is closing');
        try {
          const req: LlmTranslateRequest = {
            ...request,
            specJudgeMargin: request.specJudgeMargin ?? envDefaults.specJudgeMargin,
            specJudgeStrictMargin: request.specJudgeStrictMargin ?? envDefaults.specJudgeStrictMargin,
            specJudgeUncertainMargin: request.specJudgeUncertainMargin ?? envDefaults.specJudgeUncertainMargin,
            specFullPassAccept: request.specFullPassAccept ?? envDefaults.specFullPassAccept,
          };
          return await binding.llmTranslate!(handle, req);
        } catch (error) {
          throw new NativeRunError(String(error));
        }
      },
      ...(binding.llmTranslateBatch
        ? {
            translateBatch: async (request: LlmBatchTranslateRequest) => {
              if (closed) throw new Error('LLM session is closing');
              try {
                const req: LlmBatchTranslateRequest = {
                  ...request,
                  specJudgeMargin: request.specJudgeMargin ?? envDefaults.specJudgeMargin,
                  moeTopKThreshold: request.moeTopKThreshold ?? envDefaults.moeTopKThreshold,
                  moeMinTopK: request.moeMinTopK ?? envDefaults.moeMinTopK,
                  specJudgeStrictMargin: request.specJudgeStrictMargin ?? envDefaults.specJudgeStrictMargin,
                  specJudgeUncertainMargin: request.specJudgeUncertainMargin ?? envDefaults.specJudgeUncertainMargin,
                  specFullPassAccept: request.specFullPassAccept ?? envDefaults.specFullPassAccept,
                };
                return await binding.llmTranslateBatch!(handle, req);
              } catch (error) {
                throw new NativeRunError(String(error));
              }
            },
          }
        : {}),
      close: () => (closed ??= binding.llmClose!(handle)),
    };
  } catch (error) {
    logger.warn(`Native LLM runtime unavailable; using standard runtime: ${error}`);
    return undefined;
  }
}
