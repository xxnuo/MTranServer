import path from 'path';
import { parseFragment } from 'parse5';
import { readFileSync, statSync } from 'fs';
import { access, readFile, readdir } from 'fs/promises';
import * as coreEngine from '@/core/engine.js';
import type { TranslationEngine } from '@/core/engine.js';
import { getConfig, getEffectiveHyMt3Device, type Config } from '@/config/index.js';
import {
  cleanupSharedHyMt3Engine,
  getSharedHyMt3Engine,
  getSharedHyMt3RuntimeInfos,
  isHyMt3LanguageSupported,
  type HyMt3GlossaryInput,
  type HyMt3ServiceEngine,
} from '@/hy-mt3-bridge.js';
import * as logger from '@/logger/index.js';
import * as models from '@/models/index.js';
import { detectLanguage, detectMultipleLanguages } from './detector.js';
import { readCache, writeCache } from '@/utils/cache.js';
import { VALID_PAIR_RE } from '../converter/fs-utils.js';

interface EngineInfo {
  engine: TranslationEngine;
  lexicalShortlist: boolean;
  workersPerLanguage: number;
  lastUsed: Date;
  fromLang: string;
  toLang: string;
  timer?: NodeJS.Timeout;
  timerTimeoutMs?: number;
  touched?: boolean;
  manifestPath: string;
  manifestModelDir: string;
  manifestCheckedAt: number;
}

const engines = new Map<string, EngineInfo>();
const inFlightTranslations = new WeakMap<object, Map<string, Promise<string>>>();
const hyMt3InFlightTranslations = new Map<string, Promise<string>>();
const loadingPromises = new Map<string, { lexicalShortlist: boolean; workersPerLanguage: number; promise: Promise<EngineInfo> }>();
const manifestIdentityCache = new Map<string, { ino: bigint; size: bigint; mtimeNs: bigint; ctimeNs: bigint; identity: unknown }>();
const manifestExistsCache = new Map<string, { exists: boolean; checkedAt: number }>();
const tuningStringCache = new WeakMap<object, string>();
const EMPTY_CACHE_ARGS: readonly unknown[] = [];
const MANIFEST_CHECK_INTERVAL_MS = 2000;
let warmupPromise: Promise<void> | undefined;
let warmupController: AbortController | undefined;
const zhCommaTest = /,/;
const zhCommaGlobal = /,/g;
const sentenceSegmenter = new Intl.Segmenter(undefined, { granularity: 'sentence' });

function isGenerationLimitError(error: unknown): boolean {
  return typeof coreEngine.GenerationLimitError === 'function'
    ? error instanceof coreEngine.GenerationLimitError
    : error instanceof Error && error.name === 'GenerationLimitError';
}

function readManifestIdentitySync(manifestPath: string): unknown {
  try {
    const st = statSync(manifestPath, { bigint: true, throwIfNoEntry: false });
    if (!st) {
      manifestIdentityCache.delete(manifestPath);
      return null;
    }
    const settled = Number(st.mtimeMs) + 25 < Date.now();
    const cached = manifestIdentityCache.get(manifestPath);
    if (settled && cached && cached.ino === st.ino && cached.size === st.size
      && cached.mtimeNs === st.mtimeNs && cached.ctimeNs === st.ctimeNs) {
      return cached.identity;
    }
    const identity = JSON.parse(readFileSync(manifestPath, 'utf8')).identity;
    if (settled) {
      if (manifestIdentityCache.size >= 128) manifestIdentityCache.delete(manifestIdentityCache.keys().next().value!);
      manifestIdentityCache.set(manifestPath, { ino: st.ino, size: st.size, mtimeNs: st.mtimeNs, ctimeNs: st.ctimeNs, identity });
    } else {
      manifestIdentityCache.delete(manifestPath);
    }
    return identity;
  } catch {
    manifestIdentityCache.delete(manifestPath);
    return null;
  }
}

function hasLocalManifestSync(manifestPath: string): boolean {
  const now = Date.now();
  const cached = manifestExistsCache.get(manifestPath);
  if (cached && now - cached.checkedAt < MANIFEST_CHECK_INTERVAL_MS) {
    return cached.exists;
  }
  let exists = false;
  try {
    const st = statSync(manifestPath, { throwIfNoEntry: false });
    exists = Boolean(st && st.isFile());
  } catch {
    exists = false;
  }
  if (manifestExistsCache.size >= 128) {
    manifestExistsCache.delete(manifestExistsCache.keys().next().value!);
  }
  manifestExistsCache.set(manifestPath, { exists, checkedAt: now });
  return exists;
}

function hasLocalBergamotManifest(modelDir: string, fromLang: string, toLang: string): boolean {
  if (!fromLang || !toLang || fromLang === toLang) return false;
  return hasLocalManifestSync(path.join(modelDir, `${fromLang}_${toLang}`, 'manifest.json'));
}

async function hyMt3DraftProvider(
  fromLang: string,
  toLang: string,
  text: string
): Promise<string | undefined> {
  if (!text || fromLang === toLang) return undefined;
  const config = getConfig();
  if (!hasLocalBergamotManifest(config.modelDir, fromLang, toLang)) return undefined;
  try {
    const engine = await getOrCreateSingleEngine(fromLang, toLang, text, true);
    const draft = await engine.translateAsync(text, { html: false });
    return draft || undefined;
  } catch (error) {
    logger.debug(`Hy-MT3 Bergamot draft skipped for ${fromLang} -> ${toLang}: ${error}`);
    return undefined;
  }
}

export async function getHyMt3DraftBatch(
  fromLang: string,
  toLang: string,
  texts: string[]
): Promise<(string | undefined)[]> {
  if (texts.length === 0) return [];
  const fallback = () => new Array<string | undefined>(texts.length).fill(undefined);
  if (fromLang === toLang) return fallback();
  const sampleText = texts.find(t => t.length > 0);
  if (!sampleText) return fallback();

  const config = getConfig();
  if (!hasLocalBergamotManifest(config.modelDir, fromLang, toLang)) return fallback();

  try {
    const localEngine = await getOrCreateSingleEngine(fromLang, toLang, sampleText, true);
    const drafts = await runEngineBatch(localEngine, texts, false);
    return texts.map((text, idx) => (text && drafts[idx] ? drafts[idx] : undefined));
  } catch (error) {
    logger.debug(`Hy-MT3 Bergamot batch draft skipped for ${fromLang} -> ${toLang}: ${error}`);
    return fallback();
  }
}

export interface TranslateServiceOptions {
  backend?: 'auto' | 'bergamot' | 'hy-mt3';
  variantSpec?: string;
  glossary?: HyMt3GlossaryInput;
  context?: string;
}

function resolveHyMt3SpecForLlm(config: Config, variantSpec?: string): string | false | undefined {
  if (!variantSpec) return config.hyMt3 || '1.8b';
  if (typeof config.hyMt3 === 'string' && config.hyMt3) {
    const base = path.basename(config.hyMt3).toLowerCase();
    const norm = variantSpec.toLowerCase();
    if (config.hyMt3.toLowerCase() === norm || base === `hy-mt3-${norm}`) {
      return config.hyMt3;
    }
  }
  return variantSpec;
}

function ensureHyMt3Engine(config: Config = getConfig(), variantSpec?: string): Promise<HyMt3ServiceEngine> {
  return getSharedHyMt3Engine({
    spec: resolveHyMt3SpecForLlm(config, variantSpec),
    modelDir: config.modelDir,
    offline: config.enableOfflineMode,
    memLimitMb: config.hyMt3MemLimit,
    device: getEffectiveHyMt3Device(config.hyMt3Device),
    url: config.hyMt3Url || undefined,
    idleTimeoutSec: config.workerIdleTimeout,
    draftProvider: hyMt3DraftProvider,
    draftBatchProvider: getHyMt3DraftBatch,
  });
}

export function getHyMt3EngineForLlm(variantSpec?: string): Promise<HyMt3ServiceEngine> {
  return ensureHyMt3Engine(getConfig(), variantSpec);
}

function serializePromptExtrasForCache(options?: TranslateServiceOptions): string {
  if (!options?.glossary && !options?.context?.trim()) return '';
  const glossaryNorm = Array.isArray(options.glossary)
    ? options.glossary
    : options.glossary && typeof options.glossary === 'object'
      ? Object.entries(options.glossary).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
      : undefined;
  return `|p=${JSON.stringify({ g: glossaryNorm, c: options.context?.trim() ?? '' })}`;
}

function getHyMt3CacheScope(
  hyMt3Engine: HyMt3ServiceEngine,
  config: Config,
  options?: TranslateServiceOptions
): string {
  const specLabel = options?.variantSpec || config.hyMt3 || '1.8b';
  return `hy-mt3:${hyMt3Engine.identity}:${specLabel}:${getEffectiveHyMt3Device(config.hyMt3Device)}${serializePromptExtrasForCache(options)}`;
}

function formatChinesePunctuation(text: string, toLang: string, isHTML: boolean, enabled: boolean): string {
  if (!enabled || isHTML || !toLang.startsWith('zh')) {
    return text;
  }
  if (!zhCommaTest.test(text)) {
    return text;
  }
  return text.replace(zhCommaGlobal, '，');
}

function shouldUseHyMt3Backend(config: Config, options?: TranslateServiceOptions): boolean {
  if (options?.backend === 'bergamot') return false;
  if (options?.backend === 'hy-mt3') return true;
  return Boolean(config.hyMt3);
}

function needsPivotTranslation(
  fromLang: string,
  toLang: string,
  backendMode: 'auto' | 'bergamot' | 'hy-mt3' = 'auto'
): boolean {
  if (fromLang === 'en' || toLang === 'en') {
    return false;
  }

  if (backendMode === 'hy-mt3') {
    return !(fromLang !== toLang && isHyMt3LanguageSupported(fromLang) && isHyMt3LanguageSupported(toLang));
  }

  if (backendMode === 'bergamot') {
    const hasBergamot = typeof models.hasBergamotLanguagePair === 'function'
      ? models.hasBergamotLanguagePair(fromLang, toLang)
      : models.hasLanguagePair(fromLang, toLang);
    return !hasBergamot;
  }

  if (models.hasLanguagePair(fromLang, toLang)) {
    return false;
  }

  return true;
}

async function getOrCreateSingleEngine(
  fromLang: string,
  toLang: string,
  sampleText = 'Hello, this is a translation test.',
  localOnly = false,
  signal?: AbortSignal
): Promise<TranslationEngine> {
  const key = `${fromLang}-${toLang}`;

  while (true) {
    signal?.throwIfAborted();
    let loading = loadingPromises.get(key);
    if (!loading) {
      const fastConfig = getConfig();
      const existingFast = engines.get(key);
      if (existingFast && existingFast.lexicalShortlist === (fastConfig.lexicalShortlist === true)
        && existingFast.workersPerLanguage === fastConfig.workersPerLanguage) {
        const now = Date.now();
        let valid = existingFast.manifestModelDir === fastConfig.modelDir
          && now - existingFast.manifestCheckedAt < MANIFEST_CHECK_INTERVAL_MS;
        if (!valid) {
          const manifestPath = existingFast.manifestModelDir === fastConfig.modelDir
            ? existingFast.manifestPath
            : path.join(fastConfig.modelDir, `${fromLang}_${toLang}`, 'manifest.json');
          if (readManifestIdentitySync(manifestPath) === existingFast.engine.identity) {
            existingFast.manifestModelDir = fastConfig.modelDir;
            existingFast.manifestPath = manifestPath;
            existingFast.manifestCheckedAt = now;
            valid = true;
          }
        }
        if (valid) {
          touchIdleTimer(existingFast);
          return existingFast.engine;
        }
      }
      const request = {
        lexicalShortlist: fastConfig.lexicalShortlist === true,
        workersPerLanguage: fastConfig.workersPerLanguage,
        promise: Promise.resolve().then(async (): Promise<EngineInfo> => {
          const config = getConfig();
          request.lexicalShortlist = config.lexicalShortlist === true;
          request.workersPerLanguage = config.workersPerLanguage;
          const existing = engines.get(key);
          const manifestPath = path.join(config.modelDir, `${fromLang}_${toLang}`, 'manifest.json');
          if (existing) {
            resetIdleTimer(existing);
            const identity = await readFile(manifestPath, 'utf8').then(s => JSON.parse(s).identity).catch(() => null);
            if (identity === existing.engine.identity && existing.lexicalShortlist === request.lexicalShortlist
              && existing.workersPerLanguage === request.workersPerLanguage) {
              existing.lastUsed = new Date();
              existing.manifestModelDir = config.modelDir;
              existing.manifestPath = manifestPath;
              existing.manifestCheckedAt = Date.now();
              resetIdleTimer(existing);
              return existing;
            }
            if (existing.timer) clearTimeout(existing.timer);
            engines.delete(key);
            await existing.engine.destroy();
          }

          logger.info(`Creating new engine for ${fromLang} -> ${toLang}`);
          const model = localOnly
            ? await models.prepareModel(toLang, fromLang, undefined, request.lexicalShortlist, true)
            : await models.prepareModel(toLang, fromLang, undefined, request.lexicalShortlist);
          signal?.throwIfAborted();
          const engine = new coreEngine.TranslationEngine({ sourceLang: fromLang, targetLang: toLang });
          try {
            await engine.init(model, {
              'max-length-break': config.maxSentenceLength,
              'max-concurrent-runs': request.workersPerLanguage === 0 ? undefined : request.workersPerLanguage,
            }, sampleText);
          } catch (error) {
            await engine.destroy().catch(cleanup => logger.error(`Engine cleanup failed: ${cleanup}`));
            throw error;
          }
          const info: EngineInfo = {
            engine,
            // Keep the requested mode even when a model without lex falls back to K9.
            lexicalShortlist: request.lexicalShortlist,
            workersPerLanguage: request.workersPerLanguage,
            lastUsed: new Date(),
            fromLang,
            toLang,
            manifestPath,
            manifestModelDir: config.modelDir,
            manifestCheckedAt: Date.now(),
          };
          resetIdleTimer(info);
          engines.set(key, info);
          logger.info(`Engine created successfully for ${fromLang} -> ${toLang}`);
          return info;
        }).finally(() => loadingPromises.delete(key)),
      };
      loadingPromises.set(key, request);
      loading = request;
    }

    try {
      const info = await loading.promise;
      signal?.throwIfAborted();
      if (info.lexicalShortlist === (getConfig().lexicalShortlist === true)
        && info.workersPerLanguage === getConfig().workersPerLanguage) return info.engine;
    } catch (error) {
      if (loading.lexicalShortlist === (getConfig().lexicalShortlist === true)
        && loading.workersPerLanguage === getConfig().workersPerLanguage) throw error;
    }
    // Configuration changed while waiting; prepare again before serving a translation.
  }
}

function touchIdleTimer(info: EngineInfo) {
  if (warmupPromise) {
    if (info.timer) {
      clearTimeout(info.timer);
      info.timer = undefined;
      info.timerTimeoutMs = undefined;
    }
    info.touched = false;
    return;
  }
  const timeout = getConfig().workerIdleTimeout * 1000;
  if (info.timer && info.timerTimeoutMs === timeout) {
    info.touched = true;
    return;
  }
  resetIdleTimer(info);
}

function resetIdleTimer(info: EngineInfo) {
  if (info.timer) {
    clearTimeout(info.timer);
  }
  info.timer = undefined;
  info.timerTimeoutMs = undefined;
  info.touched = false;
  if (warmupPromise) return;

  const config = getConfig();
  const timeout = config.workerIdleTimeout * 1000;
  info.timerTimeoutMs = timeout;

  info.timer = setTimeout(() => {
    const key = `${info.fromLang}-${info.toLang}`;
    if (engines.get(key) !== info) return;
    if (info.engine.busy || info.touched) {
      info.lastUsed = new Date();
      resetIdleTimer(info);
      return;
    }
    logger.info(`Engine ${key} idle timeout, stopping...`);
    void info.engine.destroy().catch(error => logger.error(`Engine cleanup failed: ${error}`));
    engines.delete(key);
    logger.info(`Engine ${key} stopped due to idle timeout`);
  }, timeout);
}

export function warmupEngines(): Promise<void> {
  if (warmupPromise) return warmupPromise;
  const controller = warmupController = new AbortController();
  return warmupPromise = Promise.resolve().then(async () => {
    for (const info of engines.values()) resetIdleTimer(info);
    if (getConfig().hyMt3) {
      while (true) {
        controller.signal.throwIfAborted();
        const current = getConfig();
        if (!current.hyMt3) break;
        logger.info(`Warming up Hy-MT3 engine (${current.hyMt3})...`);
        await ensureHyMt3Engine(current);
        controller.signal.throwIfAborted();
        const after = getConfig();
        if (after.hyMt3 === current.hyMt3 && after.modelDir === current.modelDir
          && after.hyMt3MemLimit === current.hyMt3MemLimit && after.enableOfflineMode === current.enableOfflineMode
          && getEffectiveHyMt3Device(after.hyMt3Device) === getEffectiveHyMt3Device(current.hyMt3Device)
          && after.hyMt3Url === current.hyMt3Url) {
          return;
        }
      }
    }
    while (true) {
      controller.signal.throwIfAborted();
      const { modelDir, lexicalShortlist, workersPerLanguage } = getConfig();
      const entries = (await readdir(modelDir, { withFileTypes: true })).sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
      for (const entry of entries) {
        controller.signal.throwIfAborted();
        if (!entry.isDirectory() || !VALID_PAIR_RE.test(entry.name)) continue;
        const [fromLang, toLang] = entry.name.split('_');
        try {
          try { await access(path.join(modelDir, entry.name, 'manifest.json')); }
          catch (error: any) { if (error.code === 'ENOENT') continue; throw error; }
          logger.info(`Warming up engine for ${fromLang} -> ${toLang}`);
          await getOrCreateSingleEngine(fromLang, toLang, undefined, true, controller.signal);
        } catch (error) {
          controller.signal.throwIfAborted();
          logger.warn(`Engine warmup failed for ${fromLang} -> ${toLang}: ${error}`);
        }
      }
      controller.signal.throwIfAborted();
      const current = getConfig();
      if (modelDir === current.modelDir && lexicalShortlist === current.lexicalShortlist
        && workersPerLanguage === current.workersPerLanguage) return;
    }
  }).finally(() => {
    warmupPromise = undefined;
    warmupController = undefined;
    // Start the idle budget after all models have finished warming up.
    for (const info of engines.values()) resetIdleTimer(info);
  });
}

function serializeTuning(tuning: unknown): string {
  if (!tuning || typeof tuning !== 'object') return String(tuning ?? '');
  let cached = tuningStringCache.get(tuning);
  if (cached === undefined) {
    cached = JSON.stringify(tuning);
    tuningStringCache.set(tuning, cached);
  }
  return cached;
}

type CachedEngineLike = {
  identity: string;
  backend?: { provider?: string; runtime?: string; cpuThreads?: number; tuning?: unknown };
};

function getCachePrefix(
  fromLang: string,
  toLang: string,
  engine: CachedEngineLike,
  isHTML: boolean,
  cacheScope = ''
) {
  const backend = engine.backend;
  const tuning = serializeTuning(backend?.tuning);
  const scopePrefix = cacheScope ? `${cacheScope}\0` : '';
  return {
    flat: `${scopePrefix}${fromLang}\0${toLang}\0${engine.identity}\0${backend?.provider ?? ''}\0${backend?.runtime ?? ''}\0${backend?.cpuThreads ?? ''}\0${tuning}\0${isHTML ? '1' : '0'}`,
    tuning,
    backend,
  };
}

function buildCacheArgs(
  fromLang: string,
  toLang: string,
  engine: CachedEngineLike,
  tuning: string,
  text: string,
  isHTML: boolean,
  cacheScope = ''
): unknown[] {
  const backend = engine.backend;
  return cacheScope
    ? [cacheScope, fromLang, toLang, engine.identity, backend?.provider, backend?.runtime, backend?.cpuThreads, tuning, text, isHTML]
    : [fromLang, toLang, engine.identity, backend?.provider, backend?.runtime, backend?.cpuThreads, tuning, text, isHTML];
}

function getInFlightMap(engine: object, cacheScope = ''): Map<string, Promise<string>> {
  if (cacheScope) return hyMt3InFlightTranslations;
  let pending = inFlightTranslations.get(engine);
  if (!pending) {
    pending = new Map();
    inFlightTranslations.set(engine, pending);
  }
  return pending;
}

function runEngineBatch(engine: TranslationEngine, texts: string[], isHTML: boolean): Promise<string[]> {
  return typeof engine.translateBatchAsync === 'function'
    ? engine.translateBatchAsync(texts, { html: isHTML })
    : Promise.all(texts.map(text => engine.translateAsync(text, { html: isHTML })));
}

function runHyMt3Batch(
  engine: HyMt3ServiceEngine,
  fromLang: string,
  toLang: string,
  texts: string[],
  isHTML: boolean,
  options?: TranslateServiceOptions
): Promise<string[]> {
  const hyOpts = {
    html: isHTML,
    ...(options?.glossary !== undefined ? { glossary: options.glossary } : {}),
    ...(options?.context !== undefined ? { context: options.context } : {}),
  };
  return typeof engine.translateBatchAsync === 'function'
    ? engine.translateBatchAsync(fromLang, toLang, texts, hyOpts)
    : Promise.all(texts.map(text => engine.translateAsync(fromLang, toLang, text, hyOpts)));
}

async function translateCachedText(
  engine: CachedEngineLike,
  fromLang: string,
  toLang: string,
  text: string,
  isHTML: boolean,
  cacheScope: string,
  runSingle: (input: string) => Promise<string>
): Promise<string> {
  if (getConfig().cacheSize <= 0) {
    const cached = readCache(EMPTY_CACHE_ARGS as any[]);
    if (cached !== null) return cached;
    return runSingle(text);
  }
  const startPrefix = getCachePrefix(fromLang, toLang, engine, isHTML, cacheScope);
  const startKey = buildCacheArgs(fromLang, toLang, engine, startPrefix.tuning, text, isHTML, cacheScope);
  const cached = readCache(startKey);
  if (cached !== null) return cached;
  const key = `${startPrefix.flat}\0${text}`;
  const translate = async () => {
    const result = await runSingle(text);
    if (getCachePrefix(fromLang, toLang, engine, isHTML, cacheScope).flat === startPrefix.flat) writeCache(result, startKey);
    return result;
  };

  const pending = getInFlightMap(engine, cacheScope);
  const existing = pending.get(key);
  if (existing) return existing;
  const promise = translate().finally(() => pending.delete(key));
  pending.set(key, promise);
  return promise;
}

async function translateCachedBatch(
  engine: CachedEngineLike,
  fromLang: string,
  toLang: string,
  texts: string[],
  isHTML: boolean,
  cacheScope: string,
  runBatch: (inputs: string[]) => Promise<string[]>
): Promise<string[]> {
  if (getConfig().cacheSize <= 0) {
    readCache(EMPTY_CACHE_ARGS as any[]);
    return runBatch(texts);
  }

  const startPrefix = getCachePrefix(fromLang, toLang, engine, isHTML, cacheScope);
  const results = new Array<Promise<string> | string>(texts.length);
  const pending = getInFlightMap(engine, cacheScope);

  const misses: Array<{ text: string; key: string; startKey: unknown[]; resolve: (v: string) => void; reject: (e: unknown) => void }> = [];
  for (let i = 0; i < texts.length; i++) {
    const text = texts[i];
    const startKey = buildCacheArgs(fromLang, toLang, engine, startPrefix.tuning, text, isHTML, cacheScope);
    const cached = readCache(startKey);
    if (cached !== null) {
      results[i] = cached;
      continue;
    }
    const key = `${startPrefix.flat}\0${text}`;
    const existing = pending.get(key);
    if (existing) {
      results[i] = existing;
      continue;
    }
    let resolve!: (v: string) => void;
    let reject!: (e: unknown) => void;
    const itemPromise = new Promise<string>((res, rej) => { resolve = res; reject = rej; });
    const tracked = itemPromise.finally(() => pending.delete(key));
    pending.set(key, tracked);
    misses.push({ text, key, startKey, resolve, reject });
    results[i] = tracked;
  }

  if (misses.length > 0) {
    const batchInputs = misses.map(m => m.text);
    runBatch(batchInputs).then(
      batchResults => {
        const stable = getCachePrefix(fromLang, toLang, engine, isHTML, cacheScope).flat === startPrefix.flat;
        for (let i = 0; i < misses.length; i++) {
          const value = batchResults[i];
          if (stable) writeCache(value, misses[i].startKey);
          misses[i].resolve(value);
        }
      },
      error => {
        for (const miss of misses) miss.reject(error);
      }
    );
  }

  return Promise.all(results);
}

async function translateSingleLanguageText(
  fromLang: string,
  toLang: string,
  text: string,
  isHTML: boolean,
  options?: TranslateServiceOptions
): Promise<string> {
  const config = getConfig();
  if (shouldUseHyMt3Backend(config, options)) {
    const hyMt3Engine = await ensureHyMt3Engine(config, options?.variantSpec);
    const cacheScope = getHyMt3CacheScope(hyMt3Engine, config, options);
    const hyOpts = {
      html: isHTML,
      ...(options?.glossary !== undefined ? { glossary: options.glossary } : {}),
      ...(options?.context !== undefined ? { context: options.context } : {}),
    };
    return translateCachedText(
      hyMt3Engine,
      fromLang,
      toLang,
      text,
      isHTML,
      cacheScope,
      input => hyMt3Engine.translateAsync(fromLang, toLang, input, hyOpts)
    );
  }
  const engine = await getOrCreateSingleEngine(fromLang, toLang, text);
  return translateCachedText(
    engine,
    fromLang,
    toLang,
    text,
    isHTML,
    '',
    input => engine.translateAsync(input, { html: isHTML })
  );
}

async function translateSingleLanguageBatch(
  fromLang: string,
  toLang: string,
  texts: string[],
  isHTML: boolean,
  options?: TranslateServiceOptions
): Promise<string[]> {
  if (texts.length === 0) return [];
  if (texts.length === 1) return [await translateSingleLanguageText(fromLang, toLang, texts[0], isHTML, options)];

  const config = getConfig();
  if (shouldUseHyMt3Backend(config, options)) {
    const hyMt3Engine = await ensureHyMt3Engine(config, options?.variantSpec);
    const cacheScope = getHyMt3CacheScope(hyMt3Engine, config, options);
    return translateCachedBatch(
      hyMt3Engine,
      fromLang,
      toLang,
      texts,
      isHTML,
      cacheScope,
      inputs => runHyMt3Batch(hyMt3Engine, fromLang, toLang, inputs, isHTML, options)
    );
  }

  const engine = await getOrCreateSingleEngine(fromLang, toLang, texts[0]);
  return translateCachedBatch(
    engine,
    fromLang,
    toLang,
    texts,
    isHTML,
    '',
    inputs => runEngineBatch(engine, inputs, isHTML)
  );
}

async function translateSegmentBatch(
  fromLang: string,
  toLang: string,
  texts: string[],
  isHTML: boolean,
  options?: TranslateServiceOptions
): Promise<string[]> {
  if (fromLang === toLang) return texts;
  const backendMode = options?.backend ?? 'auto';
  if (!needsPivotTranslation(fromLang, toLang, backendMode)) {
    return translateSingleLanguageBatch(fromLang, toLang, texts, isHTML, options);
  }
  const intermediate = await translateSingleLanguageBatch(fromLang, 'en', texts, isHTML, options);
  return translateSingleLanguageBatch('en', toLang, intermediate, isHTML, options);
}

export async function translateBatchWithPivot(
  fromLang: string,
  toLang: string,
  texts: string[],
  isHTML: boolean = false,
  options?: TranslateServiceOptions
): Promise<string[]> {
  if (texts.length === 0) return [];
  if (texts.length === 1) return [await translateWithPivot(fromLang, toLang, texts[0], isHTML, options)];

  let results: string[];
  if (fromLang !== 'auto' && fromLang === toLang) {
    results = [...texts];
  } else if (fromLang !== 'auto') {
    results = await translateSegmentBatch(fromLang, toLang, texts, isHTML, options);
  } else if (isHTML) {
    results = await Promise.all(texts.map(text => translateWithPivot(fromLang, toLang, text, true, options)));
  } else {
    const config = getConfig();
    const detected = await Promise.all(texts.map(async text => {
      const segments = await detectMultipleLanguages(text);
      if (segments.length <= 1) {
        const lang = segments.length === 1 ? segments[0].language : await detectLanguage(text);
        if (!lang) throw new Error('Failed to detect source language');
        return { lang, text, multi: false as const };
      }
      return { lang: '', text, multi: true as const };
    }));
    const groups = new Map<string, number[]>();
    const out = new Array<string>(texts.length);
    const complexPromises: Array<Promise<void>> = [];
    for (let i = 0; i < detected.length; i++) {
      const item = detected[i];
      if (!item.multi && item.lang === toLang) {
        out[i] = item.text;
      } else if (!item.multi && item.text.length <= config.maxSentenceLength) {
        let indices = groups.get(item.lang);
        if (!indices) { indices = []; groups.set(item.lang, indices); }
        indices.push(i);
      } else {
        complexPromises.push(
          translateWithPivot(fromLang, toLang, item.text, false, options).then(res => { out[i] = res; })
        );
      }
    }
    const groupPromises = [...groups.entries()].map(async ([lang, indices]) => {
      const batchTexts = indices.map(idx => texts[idx]);
      const batchOut = await translateSegmentBatch(lang, toLang, batchTexts, false, options);
      for (let j = 0; j < indices.length; j++) out[indices[j]] = batchOut[j];
    });
    await Promise.all([...groupPromises, ...complexPromises]);
    results = out;
  }

  if (!toLang.startsWith('zh')) return results;
  const { fullwidthZhPunctuation } = getConfig();
  return results.map(r => formatChinesePunctuation(r, toLang, isHTML, fullwidthZhPunctuation));
}

async function translateSegment(
  fromLang: string,
  toLang: string,
  text: string,
  isHTML: boolean,
  options?: TranslateServiceOptions
): Promise<string> {
  if (fromLang === toLang) {
    return text;
  }

  const backendMode = options?.backend ?? 'auto';
  if (!needsPivotTranslation(fromLang, toLang, backendMode)) {
    return translateSingleLanguageText(fromLang, toLang, text, isHTML, options);
  }

  const intermediateText = await translateSingleLanguageText(fromLang, 'en', text, isHTML, options);
  return translateSingleLanguageText('en', toLang, intermediateText, isHTML, options);
}

export async function translateWithPivot(
  fromLang: string,
  toLang: string,
  text: string,
  isHTML: boolean = false,
  options?: TranslateServiceOptions
): Promise<string> {
  logger.debug(
    `TranslateWithPivot: ${fromLang} -> ${toLang}, text length: ${text.length}, isHTML: ${isHTML}`
  );

  let config: ReturnType<typeof getConfig> | null = null;
  let result = text;

  if (fromLang !== 'auto' && fromLang === toLang) {
    result = text;
  } else if (fromLang !== 'auto') {
    result = await translateSegment(fromLang, toLang, text, isHTML, options);
  } else if (isHTML) {
    const parts: string[] = [];
    const visit = (node: any) => {
      if (['script', 'style', 'noscript'].includes(node.tagName)) return;
      if (node.nodeName === '#text') parts.push(node.value);
      for (const child of node.childNodes ?? []) visit(child);
    };
    visit(parseFragment(text));
    const language = await detectLanguage(parts.join(' '));
    if (!language) throw new Error('Failed to detect source language');
    result = language === toLang ? text : await translateSegment(language, toLang, text, true, options);
  } else {
    const segments = await detectMultipleLanguages(text);

    if (segments.length <= 1) {
      let effectiveFromLang: string;
      if (segments.length === 1) {
        effectiveFromLang = segments[0].language;
      } else if (fromLang === 'auto') {
        const detected = await detectLanguage(text);
        if (!detected) {
          throw new Error('Failed to detect source language');
        }
        effectiveFromLang = detected;
      } else {
        effectiveFromLang = fromLang;
      }

      if (effectiveFromLang === toLang) {
        result = text;
      } else if (!isHTML) {
        config = config ?? getConfig();
        result = text.length > config.maxSentenceLength
          ? await translateLongText(effectiveFromLang, toLang, text, options)
          : await translateSegment(effectiveFromLang, toLang, text, isHTML, options);
      } else {
        result = await translateSegment(effectiveFromLang, toLang, text, isHTML, options);
      }
    } else {
      logger.debug(`Detected ${segments.length} language segments`);
      const translatedSegments = await Promise.all(
        segments.map(async seg => {
          if (seg.language === toLang) return seg.text;
          try {
            return await translateSegment(seg.language, toLang, seg.text, isHTML, options);
          } catch (error) {
            if (isGenerationLimitError(error)) throw error;
            logger.error(`Failed to translate segment: ${error}`);
            return seg.text;
          }
        })
      );
      result = '';
      let lastEnd = 0;
      for (let i = 0; i < segments.length; i++) {
        const seg = segments[i];
        if (seg.start > lastEnd) {
          result += text.substring(lastEnd, seg.start);
        }
        result += translatedSegments[i];
        lastEnd = seg.end;
      }

      if (lastEnd < text.length) {
        result += text.substring(lastEnd);
      }
    }
  }

  if (!toLang.startsWith('zh')) {
    return result;
  }
  config = config ?? getConfig();
  return formatChinesePunctuation(result, toLang, isHTML, config.fullwidthZhPunctuation);
}

async function translateLongText(
  fromLang: string,
  toLang: string,
  text: string,
  options?: TranslateServiceOptions
): Promise<string> {
  logger.debug(`Splitting long text (${text.length} chars) into sentences`);

  const sentences = Array.from(sentenceSegmenter.segment(text));

  logger.debug(`Split into ${sentences.length} sentences`);
  const segments = sentences.map(s => s.segment);
  if (segments.length === 0) return '';

  try {
    const translated = await translateSegmentBatch(fromLang, toLang, segments, false, options);
    return translated.join('');
  } catch {
    const results = await Promise.all(
      segments.map(async (segment, i) => {
        try {
          return await translateSegment(fromLang, toLang, segment, false, options);
        } catch (error) {
          if (isGenerationLimitError(error)) throw error;
          logger.error(`Failed to translate sentence ${i + 1}: ${error}`);
          return segment;
        }
      })
    );
    return results.join('');
  }
}

export interface AvailableModelCard {
  id: string;
  object: 'model';
  created: number;
  owned_by: string;
  type: 'llm' | 'mt';
  backend: 'hy-mt3' | 'bergamot';
  local: boolean;
  loaded: boolean;
  default: boolean;
  variant?: string;
  arch?: string;
  from?: string;
  to?: string;
}

const BUILTIN_HY_VARIANTS: Array<{ id: string; variant: string; dir: string }> = [
  { id: 'hy-mt3-1.8b', variant: '1.8b', dir: 'hy-mt3-1.8b' },
  { id: 'hy-mt3-7b', variant: '7b', dir: 'hy-mt3-7b' },
  { id: 'hy-mt3-30b-a3b', variant: '30b-a3b', dir: 'hy-mt3-30b-a3b' },
];

export async function listAvailableModels(
  options: { includeRemotePairs?: boolean } = {}
): Promise<AvailableModelCard[]> {
  const config = getConfig();
  const created = Math.floor(Date.now() / 1000);
  const loadedHyInfos = getSharedHyMt3RuntimeInfos();
  const loadedHyVariants = new Set(loadedHyInfos.map(r => r.variant.toLowerCase()));
  const loadedHyDirs = new Set(loadedHyInfos.map(r => path.basename(path.dirname(r.modelPath)).toLowerCase()));

  const localHyDirs = new Map<string, { arch?: string; variant?: string }>();
  const localBergamotPairs = new Set<string>();

  const entries = await readdir(config.modelDir, { withFileTypes: true }).catch(() => []);
  for (const entry of entries) {
    if (!entry.isDirectory()) continue;
    const manifestPath = path.join(config.modelDir, entry.name, 'manifest.json');
    try {
      const raw = await readFile(manifestPath, 'utf8');
      const parsed = JSON.parse(raw) as {
        schema?: unknown;
        variant?: unknown;
        arch?: unknown;
        config?: { arch?: unknown; modelType?: unknown };
      };
      if (parsed?.schema === 1 && typeof parsed?.config?.modelType === 'string') {
        const arch = typeof parsed.arch === 'string'
          ? parsed.arch
          : (typeof parsed.config?.arch === 'string' ? parsed.config.arch : undefined);
        const variant = typeof parsed.variant === 'string' ? parsed.variant : undefined;
        localHyDirs.set(entry.name, { arch, variant });
        continue;
      }
      if (VALID_PAIR_RE.test(entry.name)) {
        localBergamotPairs.add(entry.name);
      }
    } catch {
      continue;
    }
  }

  const defaultHyVariant = typeof config.hyMt3 === 'string'
    ? (config.hyMt3.toLowerCase().startsWith('hy-mt3-')
        ? config.hyMt3.slice('hy-mt3-'.length)
        : (config.hyMt3.toLowerCase() === 'hy-mt3' ? '1.8b' : config.hyMt3))
    : '1.8b';
  const defaultHyIsCustom = Boolean(
    typeof config.hyMt3 === 'string' && (config.hyMt3.includes('/') || config.hyMt3.includes('\\'))
  );
  const defaultHyDirName = defaultHyIsCustom && typeof config.hyMt3 === 'string'
    ? path.basename(config.hyMt3)
    : `hy-mt3-${defaultHyVariant === '30b' ? '30b-a3b' : defaultHyVariant}`;

  const seen = new Set<string>();
  const cards: AvailableModelCard[] = [];
  const push = (card: AvailableModelCard) => {
    if (!card.id || seen.has(card.id)) return;
    seen.add(card.id);
    cards.push(card);
  };

  const hasLoadedBergamot = engines.size > 0;
  const hasAnyLocalBergamot = localBergamotPairs.size > 0;

  push({
    id: 'mtran',
    object: 'model',
    created,
    owned_by: 'mtranserver',
    type: 'mt',
    backend: 'bergamot',
    local: hasAnyLocalBergamot,
    loaded: hasLoadedBergamot,
    default: !config.hyMt3,
  });

  push({
    id: 'bergamot',
    object: 'model',
    created,
    owned_by: 'mozilla',
    type: 'mt',
    backend: 'bergamot',
    local: hasAnyLocalBergamot,
    loaded: hasLoadedBergamot,
    default: false,
  });

  const defaultHyLoaded = loadedHyInfos.length > 0 && (
    loadedHyVariants.has(defaultHyVariant.toLowerCase()) ||
    loadedHyDirs.has(defaultHyDirName.toLowerCase()) ||
    (defaultHyVariant === '30b' && loadedHyVariants.has('30b-a3b'))
  );

  push({
    id: 'hy-mt3',
    object: 'model',
    created,
    owned_by: 'tencent',
    type: 'llm',
    backend: 'hy-mt3',
    local: localHyDirs.has(defaultHyDirName),
    loaded: defaultHyLoaded,
    default: Boolean(config.hyMt3),
    variant: defaultHyVariant,
  });

  for (const preset of BUILTIN_HY_VARIANTS) {
    const localMeta = localHyDirs.get(preset.dir);
    const isLoaded = loadedHyVariants.has(preset.variant) || loadedHyDirs.has(preset.dir);
    const isDefault = Boolean(
      config.hyMt3 && (
        defaultHyVariant.toLowerCase() === preset.variant ||
        (preset.variant === '30b-a3b' && defaultHyVariant.toLowerCase() === '30b')
      )
    );
    push({
      id: preset.id,
      object: 'model',
      created,
      owned_by: 'tencent',
      type: 'llm',
      backend: 'hy-mt3',
      local: Boolean(localMeta),
      loaded: isLoaded,
      default: isDefault,
      variant: localMeta?.variant ?? preset.variant,
      ...(localMeta?.arch ? { arch: localMeta.arch } : {}),
    });
  }

  for (const [dirName, meta] of [...localHyDirs.entries()].sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))) {
    const id = dirName;
    const isLoaded = loadedHyDirs.has(dirName.toLowerCase()) ||
      Boolean(meta.variant && loadedHyVariants.has(meta.variant.toLowerCase()));
    push({
      id,
      object: 'model',
      created,
      owned_by: 'tencent',
      type: 'llm',
      backend: 'hy-mt3',
      local: true,
      loaded: isLoaded,
      default: Boolean(defaultHyIsCustom && dirName === defaultHyDirName),
      variant: meta.variant ?? dirName,
      ...(meta.arch ? { arch: meta.arch } : {}),
    });
  }

  for (const pair of [...localBergamotPairs].sort()) {
    const [from, to] = pair.split('_');
    push({
      id: `mtran:${from}->${to}`,
      object: 'model',
      created,
      owned_by: 'mtranserver',
      type: 'mt',
      backend: 'bergamot',
      local: true,
      loaded: engines.has(`${from}-${to}`),
      default: false,
      from,
      to,
    });
  }

  if (options.includeRemotePairs && models.globalRecords?.data) {
    const remotePairs = new Set<string>();
    for (const record of models.globalRecords.data) {
      if (record.sourceLanguage && record.targetLanguage) {
        remotePairs.add(`${record.sourceLanguage}_${record.targetLanguage}`);
      }
    }
    for (const pair of [...remotePairs].sort()) {
      const [from, to] = pair.split('_');
      push({
        id: `mtran:${from}->${to}`,
        object: 'model',
        created,
        owned_by: 'mtranserver',
        type: 'mt',
        backend: 'bergamot',
        local: localBergamotPairs.has(pair),
        loaded: engines.has(`${from}-${to}`),
        default: false,
        from,
        to,
      });
    }
  }

  return cards;
}

export function getEngineRuntimes() {
  const runtimes: Array<Record<string, unknown>> = [...engines.values()].map(
    ({ fromLang, toLang, engine }) => ({ from: fromLang, to: toLang, ...engine.backend })
  );
  const hyRuntimes = getSharedHyMt3RuntimeInfos();
  for (let i = hyRuntimes.length - 1; i >= 0; i--) {
    runtimes.unshift({
      from: 'auto',
      to: 'multi',
      engine: 'hy-mt3',
      ...hyRuntimes[i],
    });
  }
  return runtimes;
}

export async function cleanupAllEngines() {
  warmupController?.abort(new Error('Engine warmup interrupted by shutdown'));
  await warmupPromise?.catch(() => {});
  await Promise.allSettled([...loadingPromises.values()].map(loading => loading.promise));
  const closing: Promise<void>[] = [];
  logger.info(`Cleaning up ${engines.size} engine(s)...`);

  for (const [key, info] of engines.entries()) {
    if (info.timer) {
      clearTimeout(info.timer);
    }
    closing.push(info.engine.destroy());
    logger.debug(`Stopped engine: ${key}`);
  }

  engines.clear();
  manifestIdentityCache.clear();
  manifestExistsCache.clear();
  closing.push(cleanupSharedHyMt3Engine());
  await Promise.all(closing);
  logger.info('All engines cleaned up successfully');
}
