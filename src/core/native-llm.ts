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
};

export type LlmBatchTranslateItem = {
  suffixIds: Int32Array | BigInt64Array | number[];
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
};

export type LlmBatchTranslateStats = {
  prefixHit: boolean;
  forwardCalls: number;
  promptTokens: number;
  generatedTokens: number;
  acceptedDraftTokens: number;
  totalMs: number;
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

export async function createNativeLlmSession(
  model: string,
  options: LlmInitOptions = {},
): Promise<NativeLlmSession | undefined> {
  const binding = loadNativeBinding() as (ReturnType<typeof loadNativeBinding> & {
    llmTranslateBatch?: (handle: object, request: LlmBatchTranslateRequest) => Promise<LlmBatchTranslateResult>;
  }) | undefined;
  if (!binding || binding.llmVersion !== 1 || !binding.llmInit || !binding.llmTranslate || !binding.llmClose) return;
  try {
    const library = resolveOrtLibraryPath();
    const resolvedOptions: LlmInitOptions = { ...options, useLutGemm: options.useLutGemm ?? false };
    const handle = await binding.llmInit(model, library, resolvedOptions);
    let closed: Promise<void> | undefined;
    return {
      backend: binding.llmBackend ?? 'scalar',
      translate: async (request: LlmTranslateRequest) => {
        if (closed) throw new Error('LLM session is closing');
        try {
          return await binding.llmTranslate!(handle, request);
        } catch (error) {
          throw new NativeRunError(String(error));
        }
      },
      ...(binding.llmTranslateBatch
        ? {
            translateBatch: async (request: LlmBatchTranslateRequest) => {
              if (closed) throw new Error('LLM session is closing');
              try {
                return await binding.llmTranslateBatch!(handle, request);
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
