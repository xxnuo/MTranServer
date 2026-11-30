import * as ort from 'onnxruntime-node';
import { existsSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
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
};

export type LlmTranslateRequest = {
  prefixIds?: Int32Array | BigInt64Array | number[];
  suffixIds?: Int32Array | BigInt64Array | number[];
  shortlistIds?: Int32Array | null;
  penalizedIds?: Int32Array | null;
  eosTokenId: number;
  stopTokenIds?: Int32Array | number[];
  maxNewTokens?: number;
  draftIds?: Int32Array | BigInt64Array | number[] | null;
  ngramSpeculative?: boolean;
  specDraftLen?: number;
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
  close(): Promise<void>;
};

export type InferenceSession = Pick<ort.InferenceSession, 'inputNames' | 'run' | 'release'> & {
  runRaw?(input: BigInt64Array, candidates: BigInt64Array | null, eos: bigint): Promise<BigInt64Array>;
  runBatch?(inputs: BigInt64Array[], candidates: (BigInt64Array | null)[], eos: bigint): Promise<BigInt64Array[]>;
};
export class NativeRunError extends Error {}
interface NativeBinding {
  ssruVersion?: number;
  llmVersion?: number;
  llmBackend?: string;
  init(model: string, library: string, cpuThreads: number): Promise<object>;
  run(handle: object, input: BigInt64Array, candidates: BigInt64Array | null, eos: bigint): Promise<BigInt64Array>;
  runBatch?(handle: object, inputs: BigInt64Array[], candidates: (BigInt64Array | null)[], eos: bigint): Promise<BigInt64Array[]>;
  close(handle: object): Promise<void>;
  llmInit?(model: string, library: string, options?: LlmInitOptions): Promise<object>;
  llmTranslate?(handle: object, request: LlmTranslateRequest): Promise<LlmTranslateResult>;
  llmClose?(handle: object): Promise<void>;
}

let loadedBinding: NativeBinding | undefined;
function loadBinding(): NativeBinding | undefined {
  if (loadedBinding) return loadedBinding;
  if (!['win32', 'linux', 'darwin'].includes(process.platform) || !['x64', 'arm64'].includes(process.arch)) return;
  const filename = `onnx-async-${process.platform}-${process.arch}.node`;
  const candidates = [new URL(`./${filename}`, import.meta.url), new URL(`../../dist/${filename}`, import.meta.url)];
  const addon = candidates.find(url => existsSync(url));
  if (!addon) return;
  try {
    const require = createRequire(import.meta.url);
    return loadedBinding = require(fileURLToPath(addon)) as NativeBinding;
  } catch (error) {
    logger.warn(`Native ONNX binding unavailable; using standard runtime: ${error}`);
  }
}

export function hasNativeSsru() { return loadBinding()?.ssruVersion === 1; }
export function hasNativeLlm() { return loadBinding()?.llmVersion === 1; }
export function getNativeLlmBackend() { return loadBinding()?.llmBackend; }
export function hasNativeAddon() { return !!loadBinding(); }

function resolveOrtLibraryPath(): string {
  const require = createRequire(import.meta.url);
  const libraryName = process.platform === 'win32' ? 'onnxruntime.dll'
    : process.platform === 'darwin' ? 'libonnxruntime.1.dylib' : 'libonnxruntime.so.1';
  return path.resolve(path.dirname(require.resolve('onnxruntime-node')), '../bin/napi-v6', process.platform, process.arch, libraryName);
}

export async function createNativeLlmSession(model: string, options: LlmInitOptions = {}): Promise<NativeLlmSession | undefined> {
  const binding = loadBinding();
  if (!binding || binding.llmVersion !== 1 || !binding.llmInit || !binding.llmTranslate || !binding.llmClose) return;
  try {
    const library = resolveOrtLibraryPath();
    const handle = await binding.llmInit(model, library, options);
    let closed: Promise<void> | undefined;
    return {
      backend: binding.llmBackend ?? 'scalar',
      translate: async (request: LlmTranslateRequest) => {
        if (closed) throw new Error('LLM session is closing');
        try { return await binding.llmTranslate!(handle, request); }
        catch (error) { throw new NativeRunError(String(error)); }
      },
      close: () => closed ??= binding.llmClose!(handle),
    };
  } catch (error) {
    logger.warn(`Native LLM runtime unavailable; using standard runtime: ${error}`);
    return undefined;
  }
}

export async function createNativeSession(model: string, inputNames: readonly string[], cpuThreads: number, requireSsru = false): Promise<InferenceSession | undefined> {
  const binding = loadBinding();
  if (!binding || (requireSsru && binding.ssruVersion !== 1)) return;
  try {
    const library = resolveOrtLibraryPath();
    const handle = await binding.init(model, library, cpuThreads);
    let closed: Promise<void> | undefined;
    const runRaw = async (input: BigInt64Array, candidates: BigInt64Array | null, eos: bigint) => {
      if (closed) throw new Error('ONNX session is closing');
      try { return await binding.run(handle, input, candidates, eos); }
      catch (error) { throw new NativeRunError(String(error)); }
    };
    const runBatch = async (inputs: BigInt64Array[], candidates: (BigInt64Array | null)[], eos: bigint): Promise<BigInt64Array[]> => {
      if (closed) throw new Error('ONNX session is closing');
      if (inputs.length === 0) return [];
      if (inputs.length !== candidates.length) throw new Error('Batch inputs and candidates length mismatch');
      if (typeof binding.runBatch === 'function') {
        try { return await binding.runBatch(handle, inputs, candidates, eos); }
        catch (error) { throw new NativeRunError(String(error)); }
      }
      return Promise.all(inputs.map((input, i) => runRaw(input, candidates[i] ?? null, eos)));
    };
    return {
      inputNames: [...inputNames],
      release: () => closed ??= binding.close(handle),
      runRaw,
      runBatch,
      run: async feeds => {
        if (closed) throw new Error('ONNX session is closing');
        const input = feeds.X.data, ids = inputNames.includes('candidate_ids') ? feeds.candidate_ids?.data : null, eos = feeds.eos_id.data;
        if (!(input instanceof BigInt64Array) || (ids !== null && !(ids instanceof BigInt64Array)) || !(eos instanceof BigInt64Array) || eos.length !== 1)
          throw new Error('Native translation requires int64 input, candidates and EOS');
        const output = await runRaw(input, ids, eos[0]);
        return { Y: new ort.Tensor('int64', output, [output.length]) };
      },
    };
  } catch (error) {
    logger.warn(`Native ONNX parallel execution unavailable; using standard runtime: ${error}`);
    return undefined;
  }
}
