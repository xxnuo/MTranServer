import type { HyMt3Device } from '@/config/index.js';
import { NormalizeLanguageCode } from '@/utils/lang-alias.js';

export type { HyMt3Device };

export interface HyMt3RuntimeInfo {
  provider: string;
  runtime: string;
  cpuThreads: number;
  variant: string;
  modelType: string;
  modelPath: string;
  memLimitMb: number;
  customOps: boolean;
  numLayers: number;
  vocabSize: number;
  device?: HyMt3Device;
  tuning?: unknown;
}

export type HyMt3DraftProvider = (
  fromLang: string,
  toLang: string,
  text: string
) => Promise<string | undefined> | string | undefined;

export type HyMt3DraftBatchProvider = (
  fromLang: string,
  toLang: string,
  texts: string[]
) => Promise<(string | undefined)[]>;

export interface HyMt3DraftTokenResult {
  tokenIds: Int32Array | null;
  text?: string;
  meanMaxProb?: number;
  minMaxProb?: number;
}

export type HyMt3DraftTokenBatchProvider = (
  fromLang: string,
  toLang: string,
  texts: string[]
) => Promise<(HyMt3DraftTokenResult | undefined)[]>;

export interface HyMt3GlossaryEntry {
  source: string;
  target: string;
}

export type HyMt3GlossaryInput = Record<string, string> | HyMt3GlossaryEntry[];

export interface HyMt3ChatMessage {
  role: 'system' | 'developer' | 'user' | 'assistant';
  content: string;
}

export interface HyMt3ChatOptions {
  maxTokens?: number;
  repetitionPenalty?: number;
  targetLangHint?: string;
}

export interface HyMt3ChatResult {
  text: string;
  promptTokens: number;
  completionTokens: number;
}

export interface HyMt3TranslateOptions {
  html?: boolean;
  glossary?: HyMt3GlossaryInput;
  context?: string;
  maxTokens?: number;
}

export interface HyMt3ServiceEngine {
  readonly identity: string;
  readonly backend: HyMt3RuntimeInfo;
  readonly busy?: boolean;
  translateAsync(
    fromLang: string,
    toLang: string,
    text: string,
    options?: HyMt3TranslateOptions
  ): Promise<string>;
  translateBatchAsync?(
    fromLang: string,
    toLang: string,
    texts: string[],
    options?: HyMt3TranslateOptions
  ): Promise<string[]>;
  generateChatAsync?(
    messages: HyMt3ChatMessage[],
    options?: HyMt3ChatOptions
  ): Promise<HyMt3ChatResult>;
  translateTokenBatchForCascade?(
    fromLang: string,
    toLang: string,
    texts: readonly string[]
  ): Promise<(HyMt3DraftTokenResult | undefined)[]>;
  destroy(): Promise<void>;
}

export interface HyMt3PrepareModelOptions {
  spec?: string | false;
  modelDir: string;
  offline?: boolean;
  force?: boolean;
  customOps?: boolean;
  expertBits?: 2 | 4;
  device?: HyMt3Device;
  url?: string;
}

export interface PreparedHyMt3Model {
  directory?: string;
  identity?: string;
  variant?: string;
  modelPath?: string;
  onnxPath?: string;
  gpuOnnxPath?: string;
}

export interface HyMt3SharedEngineOptions {
  spec?: string | false;
  modelDir?: string;
  offline?: boolean;
  memLimitMb?: number;
  intraOpThreads?: number;
  useLutGemm?: boolean;
  customOps?: boolean;
  device?: HyMt3Device;
  url?: string;
  idleTimeoutSec?: number;
  prefixCacheCapacity?: number;
  specJudgeMargin?: number;
  moeTopKThreshold?: number;
  moeMinTopK?: number;
  kvQuant?: 'f16' | 'i8';
  shortlistMode?: 'safe' | 'tight' | 'lexical';
  cascadeDraftSpec?: string | false;
  cascadeConfidenceThreshold?: number;
  draftProvider?: HyMt3DraftProvider;
  draftBatchProvider?: HyMt3DraftBatchProvider;
  draftTokenIdsBatchProvider?: HyMt3DraftTokenBatchProvider;
}

export interface HyMt3Adapter {
  prepareHyMt3Model(opts: HyMt3PrepareModelOptions): Promise<PreparedHyMt3Model>;
  getSharedHyMt3Engine(opts?: HyMt3SharedEngineOptions): Promise<HyMt3ServiceEngine>;
  cleanupSharedHyMt3Engine(): Promise<void>;
  getSharedHyMt3RuntimeInfo(): HyMt3RuntimeInfo | null;
  getSharedHyMt3RuntimeInfos?(): HyMt3RuntimeInfo[];
  isHyMt3LanguageSupported?(code: string): boolean;
  getHyMt3SupportedLanguages?(): string[];
  getHyMt3LanguagePairs?(): string[];
}

export const HY_MT3_LANGUAGE_CODES: readonly string[] = [
  'zh-Hans', 'zh-Hant', 'en', 'fr', 'pt', 'es', 'ja', 'tr', 'ru', 'ar',
  'ko', 'th', 'it', 'de', 'vi', 'ms', 'id', 'tl', 'hi', 'pl',
  'cs', 'nl', 'km', 'my', 'fa', 'gu', 'ur', 'te', 'mr', 'he',
  'bn', 'ta', 'uk', 'bo', 'kk', 'mn', 'yue', 'ug', 'el', 'ro',
  'hu', 'bg', 'sr', 'hr', 'sk', 'sl', 'sq', 'mk', 'be', 'lt',
  'lv', 'et', 'fi', 'sv', 'da', 'nb', 'nn', 'is', 'ga', 'gd',
  'cy', 'ca', 'gl', 'eu', 'af', 'lb', 'mt', 'eo', 'yi', 'hy',
  'ka', 'az', 'uz', 'ky', 'tk', 'tg', 'tt', 'ba', 'ku', 'ckb',
  'ps', 'ne', 'si', 'pa', 'sd', 'as', 'or', 'kn', 'ml', 'sa',
  'lo', 'jv', 'su', 'ceb', 'war', 'sw', 'am', 'so', 'mg', 'ht',
  'kk-Cyrl', 'mn-Cyrl',
];

const HY_MT3_LANGUAGE_SET = new Set<string>(HY_MT3_LANGUAGE_CODES);
const HY_MT3_LOWER_MAP = new Map<string, string>(
  HY_MT3_LANGUAGE_CODES.map(code => [code.toLowerCase(), code])
);
let fallbackPairsCache: string[] | null = null;

let testAdapter: HyMt3Adapter | null = null;
let loadedAdapter: HyMt3Adapter | null = null;
let loadPromise: Promise<HyMt3Adapter> | null = null;

function resolveFallbackHyMt3Code(code: string): string | null {
  if (!code) return null;
  if (HY_MT3_LANGUAGE_SET.has(code)) return code;
  const lower = code.trim().toLowerCase().replace(/_/g, '-');
  const direct = HY_MT3_LOWER_MAP.get(lower);
  if (direct) return direct;
  if (lower === 'no') return 'nb';
  const normalized = NormalizeLanguageCode(code);
  if (normalized === 'no') return 'nb';
  if (HY_MT3_LANGUAGE_SET.has(normalized)) return normalized;
  return HY_MT3_LOWER_MAP.get(normalized.toLowerCase()) ?? null;
}

function getActiveAdapterSync(): HyMt3Adapter | null {
  return testAdapter ?? loadedAdapter;
}

async function loadHyMt3Adapter(): Promise<HyMt3Adapter> {
  if (testAdapter) return testAdapter;
  if (loadedAdapter) return loadedAdapter;
  if (!loadPromise) {
    loadPromise = (async () => {
      const mod: HyMt3Adapter = await import('./hy-mt3/index.js');
      loadedAdapter = mod;
      return mod;
    })().finally(() => {
      loadPromise = null;
    });
  }
  return loadPromise;
}

export function setHyMt3AdapterForTests(adapter: HyMt3Adapter | null): void {
  testAdapter = adapter;
}

export function isHyMt3LanguageSupported(code: string): boolean {
  const adapter = getActiveAdapterSync();
  if (adapter?.isHyMt3LanguageSupported) {
    return adapter.isHyMt3LanguageSupported(code);
  }
  return resolveFallbackHyMt3Code(code) !== null;
}

export function getHyMt3SupportedLanguages(): string[] {
  const adapter = getActiveAdapterSync();
  if (adapter?.getHyMt3SupportedLanguages) {
    return adapter.getHyMt3SupportedLanguages();
  }
  return [...HY_MT3_LANGUAGE_CODES];
}

export function getHyMt3LanguagePairs(): string[] {
  const adapter = getActiveAdapterSync();
  if (adapter?.getHyMt3LanguagePairs) {
    return adapter.getHyMt3LanguagePairs();
  }
  if (!fallbackPairsCache) {
    const pairs: string[] = [];
    for (const from of HY_MT3_LANGUAGE_CODES) {
      for (const to of HY_MT3_LANGUAGE_CODES) {
        if (from !== to) pairs.push(`${from}_${to}`);
      }
    }
    fallbackPairsCache = pairs;
  }
  return [...fallbackPairsCache];
}

export async function prepareHyMt3Model(opts: HyMt3PrepareModelOptions): Promise<PreparedHyMt3Model> {
  const adapter = await loadHyMt3Adapter();
  return adapter.prepareHyMt3Model(opts);
}

export async function getSharedHyMt3Engine(opts?: HyMt3SharedEngineOptions): Promise<HyMt3ServiceEngine> {
  const adapter = await loadHyMt3Adapter();
  return adapter.getSharedHyMt3Engine(opts);
}

export async function cleanupSharedHyMt3Engine(): Promise<void> {
  const adapter = getActiveAdapterSync();
  if (!adapter) return;
  await adapter.cleanupSharedHyMt3Engine();
}

export function getSharedHyMt3RuntimeInfo(): HyMt3RuntimeInfo | null {
  const adapter = getActiveAdapterSync();
  if (!adapter) return null;
  return adapter.getSharedHyMt3RuntimeInfo();
}

export function getSharedHyMt3RuntimeInfos(): HyMt3RuntimeInfo[] {
  const adapter = getActiveAdapterSync();
  if (!adapter) return [];
  if (typeof adapter.getSharedHyMt3RuntimeInfos === 'function') {
    return adapter.getSharedHyMt3RuntimeInfos();
  }
  const single = adapter.getSharedHyMt3RuntimeInfo();
  return single ? [single] : [];
}
