import { randomUUID } from 'node:crypto';
import { existsSync } from 'node:fs';
import path from 'node:path';
import type { Express, NextFunction, Request, Response } from 'express';
import { Body, Controller, Get, Header, Post, Route, SuccessResponse, Tags } from 'tsoa';
import { getConfig, type Config } from '@/config/index.js';
import { VALID_PAIR_RE } from '@/converter/fs-utils.js';
import { HY_MT3_LANGUAGES, resolveHyMt3Language } from '@/hy-mt3/languages.js';
import type { HyMt3ChatMessage, HyMt3GlossaryInput } from '@/hy-mt3-bridge.js';
import { UnauthorizedError, extractRequestToken, verifyApiToken } from '@/middleware/auth.js';
import type { TranslateServiceOptions } from '@/services/engine.js';
import { getDetector, getServices } from './common.js';

export type LlmBackendKind = 'bergamot' | 'hy-mt3';

export interface ResolvedLlmModelSpec {
  backend: LlmBackendKind;
  variantSpec?: string;
  modelId: string;
  modelFrom?: string;
  modelTo?: string;
}

export interface TranslationIntent {
  fromLang: string;
  toLang: string;
  cleanText: string;
  glossary?: Record<string, string>;
  context?: string;
  hasCustomSystemPrompt: boolean;
  hasExplicitDirection: boolean;
}

interface ChatCompletionMessagePayload {
  role: 'system' | 'developer' | 'user' | 'assistant';
  content: string;
}

interface ChatCompletionRequestBody {
  model: string;
  messages: ChatCompletionMessagePayload[];
  stream?: boolean;
  max_tokens?: number;
  max_completion_tokens?: number;
  temperature?: number;
  from?: string;
  to?: string;
  html?: boolean;
  glossary?: Record<string, string>;
  context?: string;
}

interface CompletionRequestBody {
  model: string;
  prompt: string;
  stream?: boolean;
  max_tokens?: number;
  temperature?: number;
  from?: string;
  to?: string;
  html?: boolean;
  glossary?: Record<string, string>;
  context?: string;
}

interface AnthropicMessageRequestBody {
  model: string;
  messages: Array<{ role: 'user' | 'assistant'; content: string }>;
  system?: string;
  stream?: boolean;
  max_tokens?: number;
  from?: string;
  to?: string;
  html?: boolean;
  glossary?: Record<string, string>;
  context?: string;
}

interface ModelCard {
  id: string;
  object: 'model';
  created: number;
  owned_by: string;
}

interface ModelListResponse {
  object: 'list';
  data: ModelCard[];
}

interface LlmJsonResponse {
  id: string;
  object: string;
  created?: number;
  model: string;
  choices?: unknown[];
  content?: unknown[];
  role?: string;
  type?: string;
  stop_reason?: string | null;
  stop_sequence?: string | null;
  usage?: Record<string, number>;
}

const LANGUAGE_ALIAS_MAP = new Map<string, string>();
const RAW_EXTRA_ALIASES: Array<[string, string]> = [
  ['简体中文', 'zh-Hans'],
  ['中文简体', 'zh-Hans'],
  ['现代标准汉语', 'zh-Hans'],
  ['普通话', 'zh-Hans'],
  ['汉语', 'zh-Hans'],
  ['中文', 'zh-Hans'],
  ['简体', 'zh-Hans'],
  ['繁体中文', 'zh-Hant'],
  ['繁體中文', 'zh-Hant'],
  ['正体中文', 'zh-Hant'],
  ['繁体', 'zh-Hant'],
  ['繁體', 'zh-Hant'],
  ['简体字', 'zh-Hans'],
  ['simplified chinese', 'zh-Hans'],
  ['chinese (simplified)', 'zh-Hans'],
  ['traditional chinese', 'zh-Hant'],
  ['chinese (traditional)', 'zh-Hant'],
  ['zh-cn', 'zh-Hans'],
  ['zh-sg', 'zh-Hans'],
  ['zh-tw', 'zh-Hant'],
  ['zh-hk', 'zh-Hant'],
  ['zh-mo', 'zh-Hant'],
  ['英语', 'en'],
  ['英文', 'en'],
  ['美式英语', 'en'],
  ['英式英语', 'en'],
  ['日语', 'ja'],
  ['日文', 'ja'],
  ['日本語', 'ja'],
  ['韩语', 'ko'],
  ['韩文', 'ko'],
  ['朝鲜语', 'ko'],
  ['한국어', 'ko'],
  ['法语', 'fr'],
  ['法文', 'fr'],
  ['français', 'fr'],
  ['德语', 'de'],
  ['德文', 'de'],
  ['deutsch', 'de'],
  ['西班牙语', 'es'],
  ['西班牙文', 'es'],
  ['español', 'es'],
  ['葡萄牙语', 'pt'],
  ['葡萄牙文', 'pt'],
  ['português', 'pt'],
  ['俄语', 'ru'],
  ['俄文', 'ru'],
  ['русский', 'ru'],
  ['意大利语', 'it'],
  ['意大利文', 'it'],
  ['阿拉伯语', 'ar'],
  ['阿拉伯文', 'ar'],
  ['越南语', 'vi'],
  ['越南文', 'vi'],
  ['泰语', 'th'],
  ['泰文', 'th'],
  ['印尼语', 'id'],
  ['印度尼西亚语', 'id'],
  ['马来语', 'ms'],
  ['土耳其语', 'tr'],
  ['波兰语', 'pl'],
  ['荷兰语', 'nl'],
  ['乌克兰语', 'uk'],
  ['广东话', 'yue'],
  ['廣東話', 'yue'],
  ['粵語', 'yue'],
  ['粤语', 'yue'],
];

for (const entry of HY_MT3_LANGUAGES) {
  LANGUAGE_ALIAS_MAP.set(entry.code.toLowerCase(), entry.code);
  LANGUAGE_ALIAS_MAP.set(entry.hyMt3Code.toLowerCase(), entry.code);
  LANGUAGE_ALIAS_MAP.set(entry.enName.toLowerCase(), entry.code);
  LANGUAGE_ALIAS_MAP.set(entry.zhName.toLowerCase(), entry.code);
}
for (const [alias, canonical] of RAW_EXTRA_ALIASES) {
  LANGUAGE_ALIAS_MAP.set(alias.toLowerCase(), canonical);
}

const SORTED_LANGUAGE_ALIASES = [...LANGUAGE_ALIAS_MAP.keys()]
  .filter(k => k.length >= 2)
  .sort((a, b) => b.length - a.length);

const LANG_NAME_PATTERN = SORTED_LANGUAGE_ALIASES
  .map(k => k.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'))
  .join('|');

function resolveLanguageName(raw: string | undefined): string | undefined {
  if (!raw) return undefined;
  const cleaned = raw
    .trim()
    .replace(/^["'`[{<(《「『]+|["'`\]}>)》」』.,;!?。，；！？\s]+$/g, '')
    .toLowerCase();
  if (!cleaned) return undefined;
  const direct = LANGUAGE_ALIAS_MAP.get(cleaned) ?? LANGUAGE_ALIAS_MAP.get(cleaned.replace(/_/g, '-'));
  if (direct) return direct;
  const resolved = resolveHyMt3Language(cleaned);
  return resolved?.code;
}

function normalizeDirectionCode(raw: string | undefined, utilsNorm?: (c: string) => string): string | undefined {
  if (!raw) return undefined;
  const viaAlias = resolveLanguageName(raw);
  if (viaAlias) return viaAlias;
  const norm = utilsNorm ? utilsNorm(raw) : raw.trim();
  if (!norm) return undefined;
  return resolveHyMt3Language(norm)?.code ?? norm;
}

const KNOWN_HY_BARE_VARIANTS = new Set([
  '1.8b',
  '1.8b-q8',
  '1.8b-q4',
  '30b',
  '30b-a3b',
  '30b-q4',
]);

const KNOWN_BERGAMOT_BASES = new Set([
  'fast',
  '快速',
  '快速 - 机器翻译',
  'fast - machine translation',
  '高速 - 機械翻訳',
  'firefox',
  'firefox-nmt',
  'mtran',
  'mtran-mt',
  'bergamot',
  'bergamot-mt',
  'mt',
  'nmt',
  'firefox-translations',
  '快速 - 机器翻译(firefox nmt)',
  '快速 - 机器翻译 (firefox nmt)',
]);

const DISPLAY_LABEL_TO_VARIANT = new Map<string, string>([
  ['balanced', '1.8b'],
  ['均衡', '1.8b'],
  ['均衡 - 大模型翻译', '1.8b'],
  ['balanced - llm translation', '1.8b'],
  ['バランス - llm翻訳', '1.8b'],
  ['均衡 - 大模型翻译(hy-mt-1.8b)', '1.8b'],
  ['均衡 - 大模型翻译 (hy-mt-1.8b)', '1.8b'],
  ['accurate', '30b-a3b'],
  ['准确', '30b-a3b'],
  ['准确 - 大模型翻译', '30b-a3b'],
  ['accurate - llm translation', '30b-a3b'],
  ['高精度 - llm翻訳', '30b-a3b'],
  ['准确 - 大模型翻译(hy-mt-30b-a3b)', '30b-a3b'],
  ['准确 - 大模型翻译 (hy-mt-30b-a3b)', '30b-a3b'],
]);

function splitBaseAndDirection(raw: string): { base: string; directionPart: string } {
  const colonIdx = raw.indexOf(':');
  const slashIdx = raw.indexOf('/');
  const splitIdx =
    colonIdx >= 0 && slashIdx >= 0
      ? Math.min(colonIdx, slashIdx)
      : Math.max(colonIdx, slashIdx);

  if (splitIdx > 0) {
    return {
      base: raw.slice(0, splitIdx).trim(),
      directionPart: raw.slice(splitIdx + 1).trim(),
    };
  }
  return { base: raw.trim(), directionPart: '' };
}

function parseDirectionPart(directionPart: string): { modelFrom?: string; modelTo?: string } {
  if (!directionPart) return {};
  const arrowParts = directionPart.split(/\s*(?:->|=>|→)\s*/);
  if (arrowParts.length === 2) {
    return {
      modelFrom: resolveLanguageName(arrowParts[0]) ?? arrowParts[0].trim(),
      modelTo: resolveLanguageName(arrowParts[1]) ?? arrowParts[1].trim(),
    };
  }
  if (directionPart.includes('_')) {
    const underParts = directionPart.split('_');
    if (underParts.length === 2) {
      return {
        modelFrom: resolveLanguageName(underParts[0]) ?? underParts[0].trim(),
        modelTo: resolveLanguageName(underParts[1]) ?? underParts[1].trim(),
      };
    }
  }
  return { modelTo: resolveLanguageName(directionPart) ?? directionPart };
}

function extractHyMt3VariantSpec(base: string): string | undefined {
  const lowerBase = base.toLowerCase();
  if (lowerBase === 'hy-mt3' || lowerBase === 'hy-mt') return undefined;
  if (lowerBase.startsWith('hy-mt3-')) return base.slice('hy-mt3-'.length);
  if (lowerBase.startsWith('hy-mt-')) return base.slice('hy-mt-'.length);
  if (KNOWN_HY_BARE_VARIANTS.has(lowerBase)) return lowerBase;
  return base;
}

function isSupportedHyMt3Base(base: string, modelDir?: string): boolean {
  const trimmed = base.trim();
  if (!trimmed) return false;
  const lower = trimmed.toLowerCase();
  if (lower === 'hy-mt3' || lower === 'hy-mt') return true;
  const stripped = lower.startsWith('hy-mt3-')
    ? lower.slice('hy-mt3-'.length)
    : (lower.startsWith('hy-mt-') ? lower.slice('hy-mt-'.length) : lower);
  if (KNOWN_HY_BARE_VARIANTS.has(stripped)) return true;
  if (modelDir && !trimmed.includes('..') && !trimmed.includes('\\') && !VALID_PAIR_RE.test(trimmed)) {
    const rawStripped = lower.startsWith('hy-mt3-')
      ? trimmed.slice('hy-mt3-'.length)
      : (lower.startsWith('hy-mt-') ? trimmed.slice('hy-mt-'.length) : trimmed);
    for (const candidate of [trimmed, `hy-mt3-${rawStripped}`, `hy-mt-${rawStripped}`]) {
      if (existsSync(path.join(modelDir, candidate, 'manifest.json'))) {
        return true;
      }
    }
  }
  return false;
}

export function resolveLlmModelSpec(
  rawModel: string | undefined,
  config: Pick<Config, 'hyMt3'> & { modelDir?: string } = getConfig()
): ResolvedLlmModelSpec {
  const trimmed = (rawModel ?? '').trim();
  if (!trimmed) {
    const defaultTierId =
      typeof config.hyMt3 === 'string' && config.hyMt3.toLowerCase().includes('30b')
        ? 'accurate'
        : 'balanced';
    return {
      backend: config.hyMt3 ? 'hy-mt3' : 'bergamot',
      modelId: config.hyMt3 ? defaultTierId : 'fast',
    };
  }

  const nsMatch = trimmed.match(/^(nmt|mnt|llm)\/(.+)$/i);
  if (nsMatch) {
    const ns = nsMatch[1].toLowerCase();
    const { base: innerBase, directionPart } = splitBaseAndDirection(nsMatch[2].trim());
    const { modelFrom, modelTo } = parseDirectionPart(directionPart);
    if (ns === 'nmt' || ns === 'mnt') {
      return { backend: 'bergamot', modelId: trimmed, modelFrom, modelTo };
    }
    const variantSpec = extractHyMt3VariantSpec(innerBase);
    return {
      backend: 'hy-mt3',
      ...(variantSpec !== undefined ? { variantSpec } : {}),
      modelId: trimmed,
      modelFrom,
      modelTo,
    };
  }

  const { base, directionPart } = splitBaseAndDirection(trimmed);
  const { modelFrom, modelTo } = parseDirectionPart(directionPart);

  const lowerBase = base.toLowerCase();
  if (KNOWN_BERGAMOT_BASES.has(lowerBase)) {
    const publicId = lowerBase === 'fast' && !directionPart ? 'fast' : trimmed;
    return { backend: 'bergamot', modelId: publicId, modelFrom, modelTo };
  }
  const displayVariant = DISPLAY_LABEL_TO_VARIANT.get(lowerBase);
  if (displayVariant) {
    const publicId =
      (lowerBase === 'balanced' || lowerBase === 'accurate') && !directionPart ? lowerBase : trimmed;
    return { backend: 'hy-mt3', variantSpec: displayVariant, modelId: publicId, modelFrom, modelTo };
  }
  if (lowerBase === 'hy-mt3' || lowerBase === 'hy-mt') {
    return { backend: 'hy-mt3', variantSpec: undefined, modelId: trimmed, modelFrom, modelTo };
  }
  if (lowerBase.startsWith('hy-mt3-') || lowerBase.startsWith('hy-mt-') || KNOWN_HY_BARE_VARIANTS.has(lowerBase)) {
    const variantSpec = extractHyMt3VariantSpec(base);
    return { backend: 'hy-mt3', variantSpec, modelId: trimmed, modelFrom, modelTo };
  }

  if (
    config.modelDir &&
    !base.includes('..') &&
    !base.includes('\\') &&
    !VALID_PAIR_RE.test(base)
  ) {
    const candidateManifest = path.join(config.modelDir, base, 'manifest.json');
    if (existsSync(candidateManifest)) {
      return { backend: 'hy-mt3', variantSpec: base, modelId: trimmed, modelFrom, modelTo };
    }
  }

  return {
    backend: config.hyMt3 ? 'hy-mt3' : 'bergamot',
    modelId: trimmed,
    modelFrom,
    modelTo,
  };
}

export function resolvePluginModelOptions(rawModel: unknown): TranslateServiceOptions | undefined {
  if (rawModel === undefined) return undefined;

  const model = typeof rawModel === 'string' ? rawModel.trim().toLowerCase() : '';
  if (model !== 'fast' && model !== 'balanced' && model !== 'accurate') {
    throw Object.assign(new Error('mt_model must be fast, balanced or accurate'), { status: 400 });
  }

  const { backend, variantSpec } = resolveLlmModelSpec(model);
  return { backend, ...(variantSpec ? { variantSpec } : {}), strict: true };
}

export function flattenLlmMessageContent(content: unknown): string {
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) {
    const parts: string[] = [];
    for (const part of content) {
      if (typeof part === 'string') {
        parts.push(part);
      } else if (part && typeof part === 'object') {
        const rec = part as Record<string, unknown>;
        if (typeof rec.text === 'string') parts.push(rec.text);
        else if (typeof rec.content === 'string') parts.push(rec.content);
      }
    }
    return parts.join('');
  }
  return '';
}

function normalizeMessages(
  rawMessages: unknown,
  topSystem?: unknown
): HyMt3ChatMessage[] {
  const out: HyMt3ChatMessage[] = [];
  if (typeof topSystem === 'string' && topSystem.trim()) {
    out.push({ role: 'system', content: topSystem });
  } else if (Array.isArray(topSystem)) {
    const sysText = flattenLlmMessageContent(topSystem);
    if (sysText.trim()) out.push({ role: 'system', content: sysText });
  }
  if (!Array.isArray(rawMessages)) return out;
  for (const item of rawMessages) {
    if (!item || typeof item !== 'object') continue;
    const rec = item as Record<string, unknown>;
    const roleRaw = typeof rec.role === 'string' ? rec.role.toLowerCase() : 'user';
    const role: HyMt3ChatMessage['role'] =
      roleRaw === 'system' || roleRaw === 'developer' || roleRaw === 'assistant' ? roleRaw : 'user';
    const content = flattenLlmMessageContent(rec.content);
    out.push({ role, content });
  }
  return out;
}

function parseGlossaryBlock(block: string, zhMode: boolean): Record<string, string> | undefined {
  const glossary: Record<string, string> = {};
  const lines = block.split(/\r?\n/);
  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const match = zhMode
      ? trimmed.match(/^(.+?)\s+翻译成\s+(.+)$/)
      : trimmed.match(/^(.+?)\s+translates\s+to\s+(.+)$/i);
    if (match) {
      const src = match[1].trim();
      const dst = match[2].trim();
      if (src && dst) glossary[src] = dst;
    }
  }
  return Object.keys(glossary).length > 0 ? glossary : undefined;
}

function extractDirectionFromInstruction(text: string): { fromLang?: string; toLang?: string } {
  const zhFromTo = text.match(
    new RegExp(`从\\s*(${LANG_NAME_PATTERN})\\s*(?:翻译|译)?(?:成|为|到)\\s*(${LANG_NAME_PATTERN})(?![a-z0-9-])`, 'i')
  );
  if (zhFromTo) {
    return {
      fromLang: resolveLanguageName(zhFromTo[1]),
      toLang: resolveLanguageName(zhFromTo[2]),
    };
  }

  const enFromTo = text.match(
    new RegExp(`from\\s+(${LANG_NAME_PATTERN})\\s+(?:into|to)\\s+(${LANG_NAME_PATTERN})(?![a-z0-9-])`, 'i')
  );
  if (enFromTo) {
    return {
      fromLang: resolveLanguageName(enFromTo[1]),
      toLang: resolveLanguageName(enFromTo[2]),
    };
  }

  const zhTo = text.match(
    new RegExp(`(?:翻译|译|转译)(?:成|为|到)\\s*(${LANG_NAME_PATTERN})(?![a-z0-9-])`, 'i')
  );
  if (zhTo) {
    return { toLang: resolveLanguageName(zhTo[1]) };
  }

  const enTo = text.match(
    new RegExp(`(?:translate(?:d)?|output|target(?:_|\s+)language)\\b[^\\n]{0,60}?(?:into|to|[:：])\\s*(${LANG_NAME_PATTERN})(?![a-z0-9-])`, 'i')
  );
  if (enTo) {
    return { toLang: resolveLanguageName(enTo[1]) };
  }

  return {};
}

function unwrapPromptText(userText: string): {
  cleanText: string;
  fromLang?: string;
  toLang?: string;
  glossary?: Record<string, string>;
  context?: string;
} {
  const hyZhGlossRe = new RegExp(
    `^([\\s\\S]*?)参考下面的翻译[：:]\\s*\\n([\\s\\S]*?)\\n将以下文本翻译为\\s*(${LANG_NAME_PATTERN})[^:：\\n]*[：:]\\s*\\n+([\\s\\S]+)$`,
    'i'
  );
  const hyZhGloss = userText.match(hyZhGlossRe);
  if (hyZhGloss) {
    return {
      context: hyZhGloss[1].trim() || undefined,
      glossary: parseGlossaryBlock(hyZhGloss[2], true),
      toLang: resolveLanguageName(hyZhGloss[3]),
      cleanText: hyZhGloss[4],
    };
  }

  const hyEnGlossRe = new RegExp(
    `^([\\s\\S]*?)Reference the following translations[：:]\\s*\\n([\\s\\S]*?)\\nTranslate the following (?:text|segment) into\\s+(${LANG_NAME_PATTERN})[^:\\n]*:\\s*\\n+([\\s\\S]+)$`,
    'i'
  );
  const hyEnGloss = userText.match(hyEnGlossRe);
  if (hyEnGloss) {
    return {
      context: hyEnGloss[1].trim() || undefined,
      glossary: parseGlossaryBlock(hyEnGloss[2], false),
      toLang: resolveLanguageName(hyEnGloss[3]),
      cleanText: hyEnGloss[4],
    };
  }

  const hyZhCtxRe = new RegExp(
    `^([\\s\\S]+?)\\n参考上面的信息，把下面的文本翻译(?:成|为)\\s*(${LANG_NAME_PATTERN})[^:：\\n]*[：:]\\s*\\n+([\\s\\S]+)$`,
    'i'
  );
  const hyZhCtx = userText.match(hyZhCtxRe);
  if (hyZhCtx) {
    return {
      context: hyZhCtx[1].trim() || undefined,
      toLang: resolveLanguageName(hyZhCtx[2]),
      cleanText: hyZhCtx[3],
    };
  }

  const hyEnCtxRe = new RegExp(
    `^([\\s\\S]+?)\\nReferring to the above information,\\s*translate the following text into\\s+(${LANG_NAME_PATTERN})[^:\\n]*:\\s*\\n+([\\s\\S]+)$`,
    'i'
  );
  const hyEnCtx = userText.match(hyEnCtxRe);
  if (hyEnCtx) {
    return {
      context: hyEnCtx[1].trim() || undefined,
      toLang: resolveLanguageName(hyEnCtx[2]),
      cleanText: hyEnCtx[3],
    };
  }

  const genericZhRe = new RegExp(
    `^(?:请)?(?:帮我)?(?:将|把)?(?:以下|下面|下述)?(?:的)?(?:文本|文字|内容|段落|句子|话)?(?:从\\s*(${LANG_NAME_PATTERN})\\s*)?(?:翻译|译)(?:成|为|到)\\s*(${LANG_NAME_PATTERN})[^:：\\n]*[：:]\\s*\\n*([\\s\\S]+)$`,
    'i'
  );
  const genericZh = userText.match(genericZhRe);
  if (genericZh) {
    return {
      fromLang: resolveLanguageName(genericZh[1]),
      toLang: resolveLanguageName(genericZh[2]),
      cleanText: genericZh[3],
    };
  }

  const genericEnRe = new RegExp(
    `^(?:please\\s+)?translate\\s+(?:the\\s+following\\s+(?:text|segment|passage|content|paragraph|sentence)s?\\s+)?(?:from\\s+(${LANG_NAME_PATTERN})\\s+)?(?:into|to)\\s+(${LANG_NAME_PATTERN})[^:\\n]*:\\s*\\n*([\\s\\S]+)$`,
    'i'
  );
  const genericEn = userText.match(genericEnRe);
  if (genericEn) {
    return {
      fromLang: resolveLanguageName(genericEn[1]),
      toLang: resolveLanguageName(genericEn[2]),
      cleanText: genericEn[3],
    };
  }

  const sourceTag = userText.match(/<source>([\s\S]+?)<\/source>/i);
  if (sourceTag) {
    const dirs = extractDirectionFromInstruction(userText);
    return {
      cleanText: sourceTag[1],
      ...dirs,
    };
  }

  return { cleanText: userText };
}

export async function extractTranslationIntent(
  messages: HyMt3ChatMessage[],
  options: {
    explicitFrom?: string;
    explicitTo?: string;
    modelFrom?: string;
    modelTo?: string;
    detectLanguage?: (text: string) => Promise<string | null | undefined>;
    normalizeCode?: (code: string) => string;
  } = {}
): Promise<TranslationIntent> {
  const sysText = messages
    .filter(m => m.role === 'system' || m.role === 'developer')
    .map(m => m.content.trim())
    .filter(Boolean)
    .join('\n\n');

  let lastUserText = '';
  for (let i = messages.length - 1; i >= 0; i--) {
    if (messages[i].role === 'user') {
      lastUserText = messages[i].content;
      break;
    }
  }
  if (!lastUserText && messages.length > 0) {
    lastUserText = messages[messages.length - 1].content;
  }

  const unwrapped = unwrapPromptText(lastUserText);
  const sysDirs = sysText ? extractDirectionFromInstruction(sysText) : {};

  let fromLang =
    normalizeDirectionCode(options.explicitFrom, options.normalizeCode) ??
    options.modelFrom ??
    unwrapped.fromLang ??
    sysDirs.fromLang;

  let toLang =
    normalizeDirectionCode(options.explicitTo, options.normalizeCode) ??
    options.modelTo ??
    unwrapped.toLang ??
    sysDirs.toLang;

  const hasExplicitDirection = Boolean(options.explicitTo || options.modelTo || unwrapped.toLang || sysDirs.toLang);

  if (!toLang && unwrapped.cleanText.trim()) {
    let detected: string | null | undefined;
    if (options.detectLanguage) {
      try {
        detected = await options.detectLanguage(unwrapped.cleanText);
      } catch {
        detected = undefined;
      }
    }
    if (!fromLang && detected) fromLang = detected;
    const effective = detected ?? fromLang ?? 'en';
    toLang = effective.toLowerCase().startsWith('zh') ? 'en' : 'zh-Hans';
  }

  return {
    fromLang: fromLang || 'auto',
    toLang: toLang || 'en',
    cleanText: unwrapped.cleanText,
    glossary: unwrapped.glossary,
    context: unwrapped.context,
    hasCustomSystemPrompt: Boolean(sysText),
    hasExplicitDirection,
  };
}

function estimateTokens(text: string): number {
  if (!text) return 0;
  return Math.max(1, Math.ceil(Buffer.byteLength(text, 'utf8') / 3));
}

function normalizeGlossaryInput(raw: unknown): HyMt3GlossaryInput | undefined {
  if (!raw || typeof raw !== 'object') return undefined;
  return raw as HyMt3GlossaryInput;
}

function mergeGlossary(
  explicitGlossary: HyMt3GlossaryInput | undefined,
  parsedGlossary: Record<string, string> | undefined
): HyMt3GlossaryInput | undefined {
  return explicitGlossary ?? parsedGlossary;
}

const OPENAI_MODEL_CREATED = 1735689600;

function buildFallbackModelsList(): ModelListResponse {
  return {
    object: 'list',
    data: [
      { id: 'fast', object: 'model', created: OPENAI_MODEL_CREATED, owned_by: 'mtran' },
      { id: 'balanced', object: 'model', created: OPENAI_MODEL_CREATED, owned_by: 'mtran' },
      { id: 'accurate', object: 'model', created: OPENAI_MODEL_CREATED, owned_by: 'mtran' },
    ],
  };
}

async function buildModelsList(): Promise<ModelListResponse> {
  const services = await getServices();
  if (typeof services.listAvailableModels === 'function') {
    const data = await services.listAvailableModels();
    return { object: 'list', data };
  }
  return buildFallbackModelsList();
}

async function findModelCard(modelId: string): Promise<ModelCard | null> {
  const decodedId = decodeURIComponent(modelId).trim();
  if (!decodedId) return null;
  const list = await buildModelsList();
  const publicMatch = list.data.find(m => m.id === decodedId || m.id.toLowerCase() === decodedId.toLowerCase());
  if (publicMatch) return publicMatch;

  const modelDir = getConfig().modelDir;
  const nsMatch = decodedId.match(/^(nmt|mnt|llm)\/(.+)$/i);
  if (nsMatch) {
    const ns = nsMatch[1].toLowerCase();
    const { base: innerBase } = splitBaseAndDirection(nsMatch[2].trim());
    const isValidHidden = (ns === 'nmt' || ns === 'mnt')
      ? KNOWN_BERGAMOT_BASES.has(innerBase.toLowerCase())
      : isSupportedHyMt3Base(innerBase, modelDir);
    return isValidHidden
      ? { id: decodedId, object: 'model', created: OPENAI_MODEL_CREATED, owned_by: 'mtran' }
      : null;
  }

  const { base } = splitBaseAndDirection(decodedId);
  const lowerBase = base.toLowerCase();
  const isValid =
    KNOWN_BERGAMOT_BASES.has(lowerBase) ||
    DISPLAY_LABEL_TO_VARIANT.has(lowerBase) ||
    isSupportedHyMt3Base(base, modelDir);
  return isValid
    ? { id: decodedId, object: 'model', created: OPENAI_MODEL_CREATED, owned_by: 'mtran' }
    : null;
}

function writeSseEvent(res: Response, payload: unknown, eventName?: string): void {
  if (eventName) {
    res.write(`event: ${eventName}\n`);
  }
  res.write(`data: ${typeof payload === 'string' ? payload : JSON.stringify(payload)}\n\n`);
}

function beginSse(res: Response): void {
  res.status(200);
  res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
  res.setHeader('Cache-Control', 'no-cache');
  res.setHeader('Connection', 'keep-alive');
  res.flushHeaders?.();
}

function extractLlmApiToken(req: Request): string {
  const xApiKey = typeof req.headers['x-api-key'] === 'string' ? req.headers['x-api-key'] : '';
  return (
    extractRequestToken(req, { allowRawAuth: true }) ||
    xApiKey
  );
}

function sendLlmAuthError(req: Request, res: Response): void {
  const isAnthropic = req.path.endsWith('/messages');
  if (isAnthropic) {
    res.status(401).json({
      type: 'error',
      error: { type: 'authentication_error', message: 'Invalid API key' },
    });
    return;
  }
  res.status(401).json({
    error: {
      message: 'Invalid API key',
      type: 'authentication_error',
      param: null,
      code: 'invalid_api_key',
    },
  });
}

function sendLlmBadRequest(req: Request, res: Response, message: string): void {
  const isAnthropic = req.path.endsWith('/messages');
  if (isAnthropic) {
    res.status(400).json({
      type: 'error',
      error: { type: 'invalid_request_error', message },
    });
    return;
  }
  res.status(400).json({
    error: {
      message,
      type: 'invalid_request_error',
      param: null,
      code: 'invalid_request_error',
    },
  });
}

async function executeLlmGeneration(
  body: Record<string, unknown>,
  rawMessages: HyMt3ChatMessage[],
  kind: 'chat' | 'completion' | 'anthropic'
): Promise<{ modelId: string; text: string; promptTokens: number; completionTokens: number }> {
  const config = getConfig();
  const modelSpec = resolveLlmModelSpec(typeof body.model === 'string' ? body.model : undefined, config);
  const { services, detectLanguage } = await (async () => {
    const [svc, det] = await Promise.all([getServices(), getDetector()]);
    return { services: svc, detectLanguage: det.detectLanguage };
  })();

  const explicitFrom = typeof body.from === 'string'
    ? body.from
    : (typeof body.source_lang === 'string' ? body.source_lang : undefined);
  const explicitTo = typeof body.to === 'string'
    ? body.to
    : (typeof body.target_lang === 'string' ? body.target_lang : undefined);
  const explicitGlossary = normalizeGlossaryInput(body.glossary);
  const explicitContext = typeof body.context === 'string' ? body.context : undefined;
  const maxTokensRaw = typeof body.max_completion_tokens === 'number'
    ? body.max_completion_tokens
    : (typeof body.max_tokens === 'number' ? body.max_tokens : undefined);
  const isHtml = Boolean(body.html);

  const intent = await extractTranslationIntent(rawMessages, {
    explicitFrom,
    explicitTo,
    modelFrom: modelSpec.modelFrom,
    modelTo: modelSpec.modelTo,
    detectLanguage,
  });

  const mergedGlossary = mergeGlossary(explicitGlossary, intent.glossary);
  const mergedContext = explicitContext?.trim() ? explicitContext : intent.context;

  // Always check whether caller is requesting Hy-MT3 freeform/chat/custom-system inference
  // vs explicit translation mode.
  const canUseHyMt3Chat =
    modelSpec.backend === 'hy-mt3' &&
    typeof services.getHyMt3EngineForLlm === 'function' &&
    (rawMessages.filter(m => m.role === 'user' || m.role === 'assistant').length > 1 ||
      (intent.hasCustomSystemPrompt && !explicitTo && !modelSpec.modelTo && !mergedGlossary && !mergedContext) ||
      (kind === 'completion' && !intent.hasExplicitDirection && !explicitTo && !modelSpec.modelTo));

  if (canUseHyMt3Chat) {
    const hyEngine = await services.getHyMt3EngineForLlm(modelSpec.variantSpec);
    if (typeof hyEngine.generateChatAsync === 'function') {
      const chatRes = await hyEngine.generateChatAsync(rawMessages, {
        maxTokens: maxTokensRaw,
        targetLangHint: intent.hasExplicitDirection ? intent.toLang : undefined,
      });
      return {
        modelId: modelSpec.modelId,
        text: chatRes.text,
        promptTokens: chatRes.promptTokens,
        completionTokens: chatRes.completionTokens,
      };
    }
    const text = await hyEngine.translateAsync(intent.fromLang, intent.toLang, intent.cleanText, {
      html: isHtml,
      glossary: mergedGlossary,
      context: mergedContext,
      maxTokens: maxTokensRaw,
    });
    return {
      modelId: modelSpec.modelId,
      text,
      promptTokens: estimateTokens(intent.cleanText),
      completionTokens: estimateTokens(text),
    };
  }

  const translateOpts =
    modelSpec.backend === 'bergamot'
      ? { backend: 'bergamot' as const }
      : {
          backend: 'hy-mt3' as const,
          ...(modelSpec.variantSpec ? { variantSpec: modelSpec.variantSpec } : {}),
          ...(mergedGlossary ? { glossary: mergedGlossary } : {}),
          ...(mergedContext ? { context: mergedContext } : {}),
        };

  const translated = await services.translateWithPivot(
    intent.fromLang,
    intent.toLang,
    intent.cleanText,
    isHtml,
    translateOpts
  );

  return {
    modelId: modelSpec.modelId,
    text: translated,
    promptTokens: estimateTokens(intent.cleanText),
    completionTokens: estimateTokens(translated),
  };
}

function buildChatCompletionPayload(
  id: string,
  created: number,
  res: { modelId: string; text: string; promptTokens: number; completionTokens: number }
): LlmJsonResponse {
  return {
    id,
    object: 'chat.completion',
    created,
    model: res.modelId,
    choices: [
      {
        index: 0,
        message: { role: 'assistant', content: res.text },
        finish_reason: 'stop',
      },
    ],
    usage: {
      prompt_tokens: res.promptTokens,
      completion_tokens: res.completionTokens,
      total_tokens: res.promptTokens + res.completionTokens,
    },
  };
}

function buildCompletionPayload(
  id: string,
  created: number,
  res: { modelId: string; text: string; promptTokens: number; completionTokens: number }
): LlmJsonResponse {
  return {
    id,
    object: 'text_completion',
    created,
    model: res.modelId,
    choices: [
      {
        text: res.text,
        index: 0,
        logprobs: null,
        finish_reason: 'stop',
      },
    ],
    usage: {
      prompt_tokens: res.promptTokens,
      completion_tokens: res.completionTokens,
      total_tokens: res.promptTokens + res.completionTokens,
    },
  };
}

function buildAnthropicPayload(
  id: string,
  res: { modelId: string; text: string; promptTokens: number; completionTokens: number }
): LlmJsonResponse {
  return {
    id,
    type: 'message',
    object: 'message',
    role: 'assistant',
    model: res.modelId,
    content: [{ type: 'text', text: res.text }],
    stop_reason: 'end_turn',
    stop_sequence: null,
    usage: {
      input_tokens: res.promptTokens,
      output_tokens: res.completionTokens,
    },
  };
}

function isInvalidModelError(error: unknown): error is Error {
  if (!(error instanceof Error)) return false;
  return (
    error.message.startsWith('Unsupported Hy-MT3 variant') ||
    error.message.startsWith('Local Hy-MT3 pre-exported package directory not found') ||
    error.message.startsWith('Raw GGUF files cannot be converted')
  );
}

export function registerLlmRoutes(app: Express): void {
  const requireAuth = (req: Request, res: Response): boolean => {
    const token = extractLlmApiToken(req);
    if (!verifyApiToken(token)) {
      sendLlmAuthError(req, res);
      return false;
    }
    return true;
  };

  app.get(['/v1/models', '/models'], async (req: Request, res: Response, next: NextFunction) => {
    try {
      if (!requireAuth(req, res)) return;
      res.json(await buildModelsList());
    } catch (error) {
      next(error);
    }
  });

  app.get(['/v1/models/*model', '/models/*model'], async (req: Request, res: Response, next: NextFunction) => {
    try {
      if (!requireAuth(req, res)) return;
      const rawParam = Array.isArray(req.params.model) ? req.params.model.join('/') : (req.params.model ?? '');
      const card = await findModelCard(rawParam);
      if (!card) {
        res.status(404).json({
          error: {
            message: `The model '${rawParam}' does not exist`,
            type: 'invalid_request_error',
            param: 'model',
            code: 'model_not_found',
          },
        });
        return;
      }
      res.json(card);
    } catch (error) {
      next(error);
    }
  });

  app.post(['/v1/chat/completions', '/chat/completions'], async (req: Request, res: Response, next: NextFunction) => {
    try {
      if (!requireAuth(req, res)) return;
      const body = req.body as Record<string, unknown> | undefined;
      if (!body || typeof body !== 'object' || !Array.isArray(body.messages) || body.messages.length === 0) {
        sendLlmBadRequest(req, res, 'messages must be a non-empty array');
        return;
      }
      const messages = normalizeMessages(body.messages, body.system);
      if (messages.length === 0) {
        sendLlmBadRequest(req, res, 'messages must contain valid message entries');
        return;
      }

      const id = `chatcmpl-${randomUUID().replace(/-/g, '').slice(0, 24)}`;
      const created = Math.floor(Date.now() / 1000);
      const out = await executeLlmGeneration(body, messages, 'chat');

      if (body.stream === true) {
        beginSse(res);
        writeSseEvent(res, {
          id,
          object: 'chat.completion.chunk',
          created,
          model: out.modelId,
          choices: [{ index: 0, delta: { role: 'assistant', content: '' }, finish_reason: null }],
        });
        writeSseEvent(res, {
          id,
          object: 'chat.completion.chunk',
          created,
          model: out.modelId,
          choices: [{ index: 0, delta: { content: out.text }, finish_reason: null }],
        });
        const includeUsage = Boolean((body.stream_options as Record<string, unknown> | undefined)?.include_usage);
        writeSseEvent(res, {
          id,
          object: 'chat.completion.chunk',
          created,
          model: out.modelId,
          choices: [{ index: 0, delta: {}, finish_reason: 'stop' }],
          ...(includeUsage
            ? {
                usage: {
                  prompt_tokens: out.promptTokens,
                  completion_tokens: out.completionTokens,
                  total_tokens: out.promptTokens + out.completionTokens,
                },
              }
            : {}),
        });
        writeSseEvent(res, '[DONE]');
        res.end();
        return;
      }

      res.json(buildChatCompletionPayload(id, created, out));
    } catch (error) {
      if (isInvalidModelError(error)) {
        sendLlmBadRequest(req, res, error.message);
        return;
      }
      next(error);
    }
  });

  app.post(['/v1/completions', '/completions'], async (req: Request, res: Response, next: NextFunction) => {
    try {
      if (!requireAuth(req, res)) return;
      const body = req.body as Record<string, unknown> | undefined;
      const promptRaw = body?.prompt;
      const promptText = Array.isArray(promptRaw)
        ? promptRaw.map(p => String(p)).join('\n')
        : (typeof promptRaw === 'string' ? promptRaw : '');
      if (!body || typeof body !== 'object' || !promptText) {
        sendLlmBadRequest(req, res, 'prompt must be a non-empty string');
        return;
      }

      const id = `cmpl-${randomUUID().replace(/-/g, '').slice(0, 24)}`;
      const created = Math.floor(Date.now() / 1000);
      const out = await executeLlmGeneration(body, [{ role: 'user', content: promptText }], 'completion');

      if (body.stream === true) {
        beginSse(res);
        writeSseEvent(res, {
          id,
          object: 'text_completion',
          created,
          model: out.modelId,
          choices: [{ text: out.text, index: 0, logprobs: null, finish_reason: null }],
        });
        writeSseEvent(res, {
          id,
          object: 'text_completion',
          created,
          model: out.modelId,
          choices: [{ text: '', index: 0, logprobs: null, finish_reason: 'stop' }],
        });
        writeSseEvent(res, '[DONE]');
        res.end();
        return;
      }

      res.json(buildCompletionPayload(id, created, out));
    } catch (error) {
      if (isInvalidModelError(error)) {
        sendLlmBadRequest(req, res, error.message);
        return;
      }
      next(error);
    }
  });

  app.post(['/v1/messages', '/messages'], async (req: Request, res: Response, next: NextFunction) => {
    try {
      if (!requireAuth(req, res)) return;
      const body = req.body as Record<string, unknown> | undefined;
      if (!body || typeof body !== 'object' || !Array.isArray(body.messages) || body.messages.length === 0) {
        sendLlmBadRequest(req, res, 'messages must be a non-empty array');
        return;
      }
      const messages = normalizeMessages(body.messages, body.system);
      if (messages.length === 0) {
        sendLlmBadRequest(req, res, 'messages must contain valid message entries');
        return;
      }

      const id = `msg_${randomUUID().replace(/-/g, '').slice(0, 24)}`;
      const out = await executeLlmGeneration(body, messages, 'anthropic');

      if (body.stream === true) {
        beginSse(res);
        writeSseEvent(
          res,
          {
            type: 'message_start',
            message: {
              id,
              type: 'message',
              role: 'assistant',
              model: out.modelId,
              content: [],
              stop_reason: null,
              stop_sequence: null,
              usage: { input_tokens: out.promptTokens, output_tokens: 0 },
            },
          },
          'message_start'
        );
        writeSseEvent(
          res,
          { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } },
          'content_block_start'
        );
        writeSseEvent(
          res,
          { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: out.text } },
          'content_block_delta'
        );
        writeSseEvent(res, { type: 'content_block_stop', index: 0 }, 'content_block_stop');
        writeSseEvent(
          res,
          {
            type: 'message_delta',
            delta: { stop_reason: 'end_turn', stop_sequence: null },
            usage: { output_tokens: out.completionTokens },
          },
          'message_delta'
        );
        writeSseEvent(res, { type: 'message_stop' }, 'message_stop');
        res.end();
        return;
      }

      res.json(buildAnthropicPayload(id, out));
    } catch (error) {
      if (isInvalidModelError(error)) {
        sendLlmBadRequest(req, res, error.message);
        return;
      }
      next(error);
    }
  });
}

@Route('v1')
@Tags('Compatible APIs')
export class LlmController extends Controller {
  @Get('models')
  @SuccessResponse('200', 'Success')
  public async listModels(
    @Header('Authorization') authorization?: string
  ): Promise<ModelListResponse> {
    if (!verifyApiToken(authorization?.replace(/^Bearer\s+/i, '') ?? '')) {
      throw new UnauthorizedError();
    }
    return buildModelsList();
  }

  @Post('chat/completions')
  @SuccessResponse('200', 'Success')
  public async createChatCompletion(
    @Body() body: ChatCompletionRequestBody,
    @Header('Authorization') authorization?: string
  ): Promise<LlmJsonResponse> {
    if (!verifyApiToken(authorization?.replace(/^Bearer\s+/i, '') ?? '')) {
      throw new UnauthorizedError();
    }
    const messages = normalizeMessages(body.messages);
    const out = await executeLlmGeneration(body as unknown as Record<string, unknown>, messages, 'chat');
    return buildChatCompletionPayload(
      `chatcmpl-${randomUUID().replace(/-/g, '').slice(0, 24)}`,
      Math.floor(Date.now() / 1000),
      out
    );
  }

  @Post('completions')
  @SuccessResponse('200', 'Success')
  public async createCompletion(
    @Body() body: CompletionRequestBody,
    @Header('Authorization') authorization?: string
  ): Promise<LlmJsonResponse> {
    if (!verifyApiToken(authorization?.replace(/^Bearer\s+/i, '') ?? '')) {
      throw new UnauthorizedError();
    }
    const out = await executeLlmGeneration(
      body as unknown as Record<string, unknown>,
      [{ role: 'user', content: body.prompt }],
      'completion'
    );
    return buildCompletionPayload(
      `cmpl-${randomUUID().replace(/-/g, '').slice(0, 24)}`,
      Math.floor(Date.now() / 1000),
      out
    );
  }

  @Post('messages')
  @SuccessResponse('200', 'Success')
  public async createAnthropicMessage(
    @Body() body: AnthropicMessageRequestBody,
    @Header('Authorization') authorization?: string
  ): Promise<LlmJsonResponse> {
    if (!verifyApiToken(authorization?.replace(/^Bearer\s+/i, '') ?? '')) {
      throw new UnauthorizedError();
    }
    const messages = normalizeMessages(body.messages, body.system);
    const out = await executeLlmGeneration(body as unknown as Record<string, unknown>, messages, 'anthropic');
    return buildAnthropicPayload(`msg_${randomUUID().replace(/-/g, '').slice(0, 24)}`, out);
  }
}
