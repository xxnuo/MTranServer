import { assertTokenInputs, TokenExtractionOptions } from '@/middleware/auth.js';

let utilsCache: Promise<typeof import('@/utils/index.js')> | undefined;
let servicesCache: Promise<typeof import('@/services/index.js')> | undefined;
let modelsCache: Promise<typeof import('@/models/index.js')> | undefined;
let detectorCache: Promise<typeof import('@/services/detector.js')> | undefined;
let versionCache: Promise<typeof import('@/version/index.js')> | undefined;
let loggerCache: Promise<typeof import('@/logger/index.js')> | undefined;

export function getUtils() {
  return utilsCache ??= import('@/utils/index.js');
}

export function getServices() {
  return servicesCache ??= import('@/services/index.js');
}

export function getModels() {
  return modelsCache ??= import('@/models/index.js');
}

export function getDetector() {
  return detectorCache ??= import('@/services/detector.js');
}

export function getVersionModule() {
  return versionCache ??= import('@/version/index.js');
}

export function getLogger() {
  return loggerCache ??= import('@/logger/index.js');
}

/**
 * Verifies API token for plugin routes that accept provider-specific headers or query params.
 */
export function assertPluginAuth(
  authorization?: string,
  queryToken?: string,
  options?: TokenExtractionOptions
): void {
  assertTokenInputs(authorization, queryToken, options);
}

/**
 * Normalizes source and target language codes, defaulting empty source to `defaultFrom`.
 */
export async function normalizeLangPair(
  from: string | undefined,
  to: string,
  defaultFrom = 'auto'
): Promise<{ from: string; to: string }> {
  const { NormalizeLanguageCode } = await getUtils();
  return {
    from: from ? NormalizeLanguageCode(from) : defaultFrom,
    to: NormalizeLanguageCode(to),
  };
}

/**
 * Translates a single text through the shared pivot service.
 */
export async function translatePluginText(
  from: string,
  to: string,
  text: string,
  html = false,
  options?: import('@/services/engine.js').TranslateServiceOptions
): Promise<string> {
  const { translateWithPivot } = await getServices();
  if (options) {
    return translateWithPivot(from, to, text, html, options);
  }
  return translateWithPivot(from, to, text, html);
}

/**
 * Translates a list of texts through the shared pivot batch service.
 */
export async function translatePluginBatch(
  from: string,
  to: string,
  texts: string[],
  html = false,
  options?: import('@/services/engine.js').TranslateServiceOptions
): Promise<string[]> {
  const { translateBatchWithPivot } = await getServices();
  if (options) {
    return translateBatchWithPivot(from, to, texts, html, options);
  }
  return translateBatchWithPivot(from, to, texts, html);
}

/**
 * Translates non-empty string entries in batch and falls back per item on batch failure.
 */
export async function translateBatchWithItemFallback(
  from: string,
  to: string,
  items: string[],
  html = false,
  errorLabel = 'Plugin',
  options?: import('@/services/engine.js').TranslateServiceOptions
): Promise<string[]> {
  const output = new Array<string>(items.length);
  const validIndices: number[] = [];
  const validTexts: string[] = [];

  for (let i = 0; i < items.length; i++) {
    const text = items[i];
    if (!text || typeof text !== 'string') {
      output[i] = '';
    } else {
      validIndices.push(i);
      validTexts.push(text);
    }
  }

  if (validTexts.length === 0) return output;

  try {
    const results = await translatePluginBatch(from, to, validTexts, html, options);
    for (let i = 0; i < validIndices.length; i++) {
      output[validIndices[i]] = results[i];
    }
  } catch {
    const logger = await getLogger();
    await Promise.all(
      validIndices.map(async (origIdx, j) => {
        const text = validTexts[j];
        try {
          output[origIdx] = await translatePluginText(from, to, text, html, options);
        } catch (err) {
          if (options?.strict) throw err;
          logger.error(`${errorLabel} translation failed at index ${origIdx}: ${err}`);
          output[origIdx] = text;
        }
      })
    );
  }

  return output;
}

/**
 * Builds a static language code mapper with an optional fallback transform.
 */
export function createLangMapper(
  mapping: Record<string, string>,
  fallback: (code: string) => string = code => code
): (code: string) => string {
  return (code: string) => mapping[code] ?? fallback(code);
}

/**
 * Detects CJK script heuristically for providers expecting quick script classification.
 */
export function detectCjkOrFallback(text: string, fallback = 'en'): string {
  for (const ch of text) {
    const code = ch.charCodeAt(0);
    if (code >= 0x4e00 && code <= 0x9fff) return 'zh-Hans';
    if ((code >= 0x3040 && code <= 0x309f) || (code >= 0x30a0 && code <= 0x30ff)) return 'ja';
    if (code >= 0xac00 && code <= 0xd7af) return 'ko';
  }
  return fallback;
}
