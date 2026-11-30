import path from 'path';
import { fileURLToPath } from 'url';
import { isCJKCode } from '@/utils/lang-alias.js';
import loadCLD2 from '@/lib/cld2/cld2.js';
import wasmPath from '@/lib/cld2/cld2.wasm' with { type: 'file' };
import * as logger from '@/logger/index.js';
import { readFile } from 'fs/promises';

export interface TextSegment {
  text: string;
  language: string;
  start: number;
  end: number;
  confidence: number;
}

const DEFAULT_CONFIDENCE_THRESHOLD = 0.5;
const MAXIMUM_LANGUAGES_IN_ONE_TEXT = 2;
const MAX_DETECTION_BYTES = 511;
const MAX_FALLBACK_DETECTION_BYTES = 1023;
const sentenceSegmenter = new Intl.Segmenter(undefined, { granularity: 'sentence' });
const utf8Encoder = new TextEncoder();
const utf8Decoder = new TextDecoder('utf-8', { fatal: true });

let cldModule: any = null;
let initPromise: Promise<void> | null = null;

function sanitizeInput(text: string): string {
  let sanitized = text.replace(/\0/g, '');
  sanitized = sanitized.replace(/[\x01-\x08\x0B-\x0C\x0E-\x1F\x7F]/g, '');
  return sanitized;
}

function truncateByUtf8Bytes(text: string, maxBytes: number): string {
  const bytes = utf8Encoder.encode(text);

  if (bytes.length <= maxBytes) {
    return text;
  }

  let truncated = bytes.slice(0, maxBytes);

  while (truncated.length > 0) {
    try {
      return utf8Decoder.decode(truncated);
    } catch {
      truncated = truncated.slice(0, -1);
    }
  }

  return '';
}

function validateAndSanitizeInput(text: string, maxBytes: number = MAX_DETECTION_BYTES): string {
  if (!text || text.length === 0) {
    return text;
  }

  const sanitized = sanitizeInput(text);
  const truncated = truncateByUtf8Bytes(sanitized, maxBytes);

  if (truncated !== text) {
    logger.debug(
      `Input sanitized/truncated: ${text.length} → ${truncated.length} chars (limit: ${maxBytes})`
    );
  }

  return truncated;
}

function handleCldError(error: any, context?: {
  text?: string;
  operation?: string
}) {
  const errStr = error.toString();
  if (errStr.includes('RuntimeError') || errStr.includes('memory access')) {
    logger.error('CLD2 crashed (RuntimeError), resetting module', {
      error: errStr,
      stack: error.stack,
      textLength: context?.text?.length,
      textPreview: context?.text?.substring(0, 100),
      operation: context?.operation
    });
    cldModule = null;
    initPromise = null;
  }
}

async function initCLD(): Promise<void> {
  if (cldModule) return;

  if (initPromise) {
    return initPromise;
  }

  initPromise = (async () => {
    try {
      logger.debug('Initializing CLD2 language detector');

      const currentDir = path.dirname(fileURLToPath(import.meta.url));
      const absoluteWasmPath = path.resolve(currentDir, wasmPath);

      const wasmBuffer = await readFile(absoluteWasmPath);

      const module: any = await loadCLD2({
        print: (msg: string) => logger.debug(`[CLD2]: ${msg}`),
        printErr: (msg: string) => logger.error(`[CLD2 Error]: ${msg}`),
        wasmBinary: wasmBuffer,
      });

      if (module.LanguageInfo && module.LanguageInfo.prototype) {
        if (module.LanguageInfo.prototype.detectLanguage) {
          module.LanguageInfo.detectLanguage = module.LanguageInfo.prototype.detectLanguage;
        }
        if (module.LanguageInfo.prototype.detectLanguageWithLength) {
          module.LanguageInfo.detectLanguageWithLength = module.LanguageInfo.prototype.detectLanguageWithLength;
        }
      }

      cldModule = module;
      logger.debug('CLD2 language detector initialized');
    } catch (error) {
      initPromise = null;
      logger.error(`Failed to initialize CLD2: ${error}`);
      throw error;
    }
  })();

  return initPromise;
}

function detectLanguageWithCLD(text: string, isHTML: boolean = false, maxBytes: number = MAX_DETECTION_BYTES) {
  if (!cldModule) {
    throw new Error('CLD2 module not initialized');
  }

  const validatedText = validateAndSanitizeInput(text, maxBytes);

  if (!validatedText) {
    logger.warn('Input validation resulted in empty text');
    return {
      language: 'un',
      confident: false,
      languages: [],
      percentScore: 0
    };
  }

  const LanguageInfo = cldModule.LanguageInfo;
  if (!LanguageInfo || !LanguageInfo.detectLanguage) {
    throw new Error('CLD2 LanguageInfo or detectLanguage not available');
  }

  const result = LanguageInfo.detectLanguage(validatedText, !isHTML);

  const languages = Array(3).fill(0).map((_, i) => {
    const lang = result.get_languages(i);
    return {
      languageCode: lang.getLanguageCode(),
      percent: lang.getPercent()
    };
  }).filter(l => l.languageCode !== 'un' || l.percent > 0);

  const output = {
    language: result.getLanguageCode(),
    confident: result.getIsReliable(),
    languages,
    percentScore: languages[0]?.percent || 0
  };

  cldModule.destroy(result);

  return output;
}

function bcp47Normalize(code: string): string {
  switch (code) {
    case 'zh':
      return 'zh-Hans';
    default:
      return code.toLowerCase();
  }
}

function isKanaCode(code: number): boolean {
  return code >= 0x3040 && code <= 0x30ff;
}

function isHangulCode(code: number): boolean {
  return code >= 0xac00 && code <= 0xd7af;
}

function isHanCode(code: number): boolean {
  return code >= 0x4e00 && code <= 0x9fff;
}

function detectDistinctCjkScript(text: string, startIndex: number = 0): 'ja' | 'ko' | null {
  const limit = Math.min(text.length, startIndex + 2000);
  let kanaCount = 0;
  let hangulCount = 0;
  for (let i = startIndex; i < limit; i++) {
    const code = text.charCodeAt(i);
    if (isKanaCode(code)) kanaCount++;
    else if (isHangulCode(code)) hangulCount++;
  }
  if (kanaCount === 0 && hangulCount === 0) return null;
  return kanaCount >= hangulCount ? 'ja' : 'ko';
}

function detectPureCjkLanguage(text: string, startIndex: number = 0): string | null {
  const limit = Math.min(text.length, startIndex + 2000);

  let hasHan = false;
  let hasKanaChar = false;
  let hasHangulChar = false;

  for (let i = startIndex; i < limit; i++) {
    const code = text.charCodeAt(i);

    if ((code >= 0x0041 && code <= 0x005a) || (code >= 0x0061 && code <= 0x007a)) {
      return null;
    }

    if (isKanaCode(code)) {
      hasKanaChar = true;
      continue;
    }

    if (isHangulCode(code)) {
      hasHangulChar = true;
      continue;
    }

    if (code >= 0x4e00 && code <= 0x9fff) {
      hasHan = true;
      continue;
    }
  }

  if (hasKanaChar) return 'ja';
  if (hasHangulChar) return 'ko';
  if (hasHan) return 'zh-Hans';
  return null;
}

function getValidContentStartIndex(text: string): number {
  const match = text.match(/^[^\p{L}\p{N}]+/u);
  return match ? match[0].length : 0;
}

export async function detectLanguage(text: string, maxBytes: number = MAX_DETECTION_BYTES): Promise<string> {
  if (!text) {
    return '';
  }

  const startIndex = getValidContentStartIndex(text);
  if (startIndex >= text.length) return 'en';

  const pureCjk = detectPureCjkLanguage(text, startIndex);
  if (pureCjk) {
    return pureCjk;
  }

  await initCLD();

  const cleanText = text.slice(startIndex);

  try {
    const result = detectLanguageWithCLD(cleanText, false, maxBytes);
    const normalized = bcp47Normalize(result.language);
    const confidence = result.percentScore / 100;
    if (confidence < DEFAULT_CONFIDENCE_THRESHOLD || normalized === 'un') {
      const distinctCjk = detectDistinctCjkScript(cleanText);
      if (distinctCjk) {
        return distinctCjk;
      }
    }
    return normalized;
  } catch (error) {
    logger.warn(`Language detection failed: ${error}`);
    handleCldError(error, { text: cleanText, operation: 'detectLanguage' });
    return detectDistinctCjkScript(cleanText) ?? 'en';
  }
}

export async function detectLanguageWithConfidence(
  text: string,
  minConfidence: number = DEFAULT_CONFIDENCE_THRESHOLD,
  maxBytes: number = MAX_DETECTION_BYTES
): Promise<{ language: string; confidence: number }> {
  if (!text) {
    return { language: '', confidence: 0 };
  }

  const startIndex = getValidContentStartIndex(text);
  if (startIndex >= text.length) return { language: 'en', confidence: 0 };

  const pureCjk = detectPureCjkLanguage(text, startIndex);
  if (pureCjk) {
    return { language: pureCjk, confidence: 1.0 };
  }

  await initCLD();

  const cleanText = text.slice(startIndex);

  try {
    const result = detectLanguageWithCLD(cleanText, false, maxBytes);
    const confidence = result.percentScore / 100;

    if (confidence < minConfidence) {
      return { language: '', confidence };
    }

    return {
      language: bcp47Normalize(result.language),
      confidence
    };
  } catch (error) {
    logger.warn(`Language detection with confidence failed: ${error}`);
    handleCldError(error, { text: cleanText, operation: 'detectLanguageWithConfidence' });
    return { language: 'en', confidence: 0 };
  }
}

function isCjkCodePoint(code: number): boolean {
  return isHanCode(code) || isKanaCode(code) || isHangulCode(code);
}

function isAsciiLetter(code: number): boolean {
  return (code >= 0x0041 && code <= 0x005a) || (code >= 0x0061 && code <= 0x007a);
}

function scanScripts(text: string, stopWhenMixed = false): { cjkCount: number; latinCount: number } {
  let cjkCount = 0;
  let latinCount = 0;
  for (const char of text) {
    const code = char.charCodeAt(0);
    if (isCjkCodePoint(code)) {
      cjkCount++;
    } else if (isAsciiLetter(code)) {
      latinCount++;
    }
    if (stopWhenMixed && cjkCount > 0 && latinCount > 0) break;
  }
  return { cjkCount, latinCount };
}

function hasMixedScripts(text: string): boolean {
  const { cjkCount, latinCount } = scanScripts(text, true);
  return cjkCount > 0 && latinCount > 0;
}

function getScriptType(text: string): 'Latin' | 'CJK' | 'Mixed' | 'Other' {
  const { cjkCount, latinCount } = scanScripts(text, true);
  if (cjkCount > 0 && latinCount > 0) return 'Mixed';
  if (cjkCount > 0) return 'CJK';
  if (latinCount > 0) return 'Latin';
  return 'Other';
}

function getDominantScript(text: string): 'Latin' | 'CJK' | 'Other' {
  const { cjkCount, latinCount } = scanScripts(text);
  if (cjkCount > latinCount) return 'CJK';
  if (latinCount > cjkCount) return 'Latin';
  return 'Other';
}

function resolveSegmentLanguage(
  segment: string,
  detectedLang: string,
  confidence: number,
  threshold: number,
  effectiveFallback: string,
  scriptType: 'Latin' | 'CJK' | 'Mixed' | 'Other'
): { finalLang: string; usedLogic: string } {
  if (confidence >= threshold) {
    return { finalLang: detectedLang, usedLogic: 'confidence' };
  }
  const distinctCjk = detectDistinctCjkScript(segment);
  if (scriptType === 'Latin' && isCJKCode(effectiveFallback)) {
    return detectedLang && detectedLang !== 'un'
      ? { finalLang: detectedLang, usedLogic: 'script-override-latin' }
      : { finalLang: 'en', usedLogic: 'script-override-en' };
  }
  if (scriptType === 'CJK') {
    if (distinctCjk) {
      return { finalLang: distinctCjk, usedLogic: 'script-override-cjk-distinct' };
    }
    if (!isCJKCode(effectiveFallback) && detectedLang && detectedLang !== 'un') {
      return { finalLang: detectedLang, usedLogic: 'script-override-cjk' };
    }
  }
  if (scriptType === 'Mixed') {
    if (distinctCjk) {
      return { finalLang: distinctCjk, usedLogic: 'mixed-distinct-cjk-script' };
    }
    const dominant = getDominantScript(segment);
    if (dominant === 'CJK') {
      return detectedLang && isCJKCode(detectedLang)
        ? { finalLang: detectedLang, usedLogic: 'mixed-dominant-cjk-detected' }
        : { finalLang: 'zh-Hans', usedLogic: 'mixed-dominant-cjk-default' };
    }
    if (dominant === 'Latin') {
      return detectedLang && detectedLang !== 'un' && !isCJKCode(detectedLang)
        ? { finalLang: detectedLang, usedLogic: 'mixed-dominant-latin-detected' }
        : { finalLang: 'en', usedLogic: 'mixed-dominant-latin-default' };
    }
  }
  return { finalLang: effectiveFallback, usedLogic: 'fallback' };
}

export async function detectMultipleLanguages(text: string): Promise<TextSegment[]> {
  return detectMultipleLanguagesWithThreshold(text, DEFAULT_CONFIDENCE_THRESHOLD);
}

export async function detectMultipleLanguagesWithThreshold(
  text: string,
  threshold: number
): Promise<TextSegment[]> {
  if (!text) {
    return [];
  }

  await initCLD();

  const fallbackLang = await detectLanguage(text, MAX_FALLBACK_DETECTION_BYTES);
  const effectiveFallback = fallbackLang || 'en';

  if (!hasMixedScripts(text)) {
    logger.debug(`DetectMultipleLanguages: no mixed scripts, using single language: ${effectiveFallback}`);
    return [{
      text,
      language: effectiveFallback,
      start: 0,
      end: text.length,
      confidence: 1.0
    }];
  }

  logger.debug(`DetectMultipleLanguages: mixed scripts detected, fallback=${effectiveFallback}, threshold=${threshold.toFixed(2)}`);

  const segments: TextSegment[] = [];
  const sentenceSegments = Array.from(sentenceSegmenter.segment(text));

  for (const { segment, index } of sentenceSegments) {
    try {
      if (!cldModule) await initCLD();
      const result = detectLanguageWithCLD(segment);
      const detectedLang = bcp47Normalize(result.language);
      const confidence = result.percentScore / 100;
      const scriptType = getScriptType(segment);
      const { finalLang, usedLogic } = resolveSegmentLanguage(
        segment,
        detectedLang,
        confidence,
        threshold,
        effectiveFallback,
        scriptType
      );

      logger.debug(`Segment[${segments.length}]: "${segment.replace(/\n/g, '\\n')}" -> lang=${detectedLang}, conf=${confidence.toFixed(2)}, script=${scriptType}, final=${finalLang} (${usedLogic})`);

      segments.push({
        text: segment,
        language: finalLang,
        start: index,
        end: index + segment.length,
        confidence
      });
    } catch (error) {
      logger.warn(`Failed to detect language for segment: ${error}`);
      handleCldError(error, { text: segment, operation: 'detectMultipleLanguages' });
      segments.push({
        text: segment,
        language: effectiveFallback,
        start: index,
        end: index + segment.length,
        confidence: 0
      });
    }
  }

  const mergedSegments = mergeAdjacentSegments(segments, text);
  const limitedSegments = limitLanguages(mergedSegments, text, MAXIMUM_LANGUAGES_IN_ONE_TEXT);

  logger.debug(`DetectMultipleLanguages: ${sentenceSegments.length} sentences -> ${mergedSegments.length} merged -> ${limitedSegments.length} final segments`);

  return limitedSegments;
}

function mergeAdjacentSegments(segments: TextSegment[], originalText: string): TextSegment[] {
  if (segments.length <= 1) {
    return segments;
  }

  const merged: TextSegment[] = [];
  let current = segments[0];

  for (let i = 1; i < segments.length; i++) {
    const next = segments[i];
    if (current.language === next.language) {
      current.text = originalText.substring(current.start, next.end);
      current.end = next.end;
      if (next.confidence > current.confidence) {
        current.confidence = next.confidence;
      }
    } else {
      merged.push(current);
      current = next;
    }
  }
  merged.push(current);

  return merged;
}

function limitLanguages(
  segments: TextSegment[],
  originalText: string,
  maxLangs: number
): TextSegment[] {
  if (segments.length <= 1) {
    return segments;
  }

  const langBytes = new Map<string, number>();
  for (const seg of segments) {
    langBytes.set(seg.language, (langBytes.get(seg.language) || 0) + (seg.end - seg.start));
  }

  if (langBytes.size <= maxLangs) {
    return segments;
  }

  const sorted = Array.from(langBytes.entries())
    .sort((a, b) => b[1] - a[1]);

  const keepLangs = new Set(sorted.slice(0, maxLangs).map(([lang]) => lang));
  const primaryLang = sorted[0][0];

  for (const seg of segments) {
    if (!keepLangs.has(seg.language)) {
      seg.language = primaryLang;
    }
  }

  const result = mergeAdjacentSegments(segments, originalText);
  logger.debug(`limitLanguages: reduced to ${maxLangs} languages, ${result.length} segments`);

  return result;
}
