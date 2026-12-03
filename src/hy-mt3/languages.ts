import type { HyMt3GlossaryInput, HyMt3LanguageEntry, HyMt3ScriptFamily, HyMt3ShortlistMode } from './types.js';

export const HY_MT3_LANGUAGES: readonly HyMt3LanguageEntry[] = [
  // 33 core languages (supported since Hy-MT2)
  { code: 'zh-Hans', hyMt3Code: 'zh', enName: 'Chinese', zhName: '中文', script: 'zh', tier: 'core33' },
  { code: 'en', hyMt3Code: 'en', enName: 'English', zhName: '英语', script: 'latn', tier: 'core33' },
  { code: 'fr', hyMt3Code: 'fr', enName: 'French', zhName: '法语', script: 'latn', tier: 'core33' },
  { code: 'pt', hyMt3Code: 'pt', enName: 'Portuguese', zhName: '葡萄牙语', script: 'latn', tier: 'core33' },
  { code: 'es', hyMt3Code: 'es', enName: 'Spanish', zhName: '西班牙语', script: 'latn', tier: 'core33' },
  { code: 'ja', hyMt3Code: 'ja', enName: 'Japanese', zhName: '日语', script: 'jpan', tier: 'core33' },
  { code: 'tr', hyMt3Code: 'tr', enName: 'Turkish', zhName: '土耳其语', script: 'latn', tier: 'core33' },
  { code: 'ru', hyMt3Code: 'ru', enName: 'Russian', zhName: '俄语', script: 'cyrl', tier: 'core33' },
  { code: 'ar', hyMt3Code: 'ar', enName: 'Arabic', zhName: '阿拉伯语', script: 'arab', tier: 'core33' },
  { code: 'ko', hyMt3Code: 'ko', enName: 'Korean', zhName: '韩语', script: 'hang', tier: 'core33' },
  { code: 'th', hyMt3Code: 'th', enName: 'Thai', zhName: '泰语', script: 'thai', tier: 'core33' },
  { code: 'it', hyMt3Code: 'it', enName: 'Italian', zhName: '意大利语', script: 'latn', tier: 'core33' },
  { code: 'de', hyMt3Code: 'de', enName: 'German', zhName: '德语', script: 'latn', tier: 'core33' },
  { code: 'vi', hyMt3Code: 'vi', enName: 'Vietnamese', zhName: '越南语', script: 'latn', tier: 'core33' },
  { code: 'ms', hyMt3Code: 'ms', enName: 'Malay', zhName: '马来语', script: 'latn', tier: 'core33' },
  { code: 'id', hyMt3Code: 'id', enName: 'Indonesian', zhName: '印尼语', script: 'latn', tier: 'core33' },
  { code: 'tl', hyMt3Code: 'tl', enName: 'Filipino', zhName: '菲律宾语', script: 'latn', tier: 'core33' },
  { code: 'hi', hyMt3Code: 'hi', enName: 'Hindi', zhName: '印地语', script: 'deva', tier: 'core33' },
  { code: 'zh-Hant', hyMt3Code: 'zh-TR', enName: 'Traditional Chinese', zhName: '繁体中文', script: 'zh', tier: 'core33' },
  { code: 'pl', hyMt3Code: 'pl', enName: 'Polish', zhName: '波兰语', script: 'latn', tier: 'core33' },
  { code: 'cs', hyMt3Code: 'cs', enName: 'Czech', zhName: '捷克语', script: 'latn', tier: 'core33' },
  { code: 'nl', hyMt3Code: 'nl', enName: 'Dutch', zhName: '荷兰语', script: 'latn', tier: 'core33' },
  { code: 'km', hyMt3Code: 'km', enName: 'Khmer', zhName: '高棉语', script: 'khmr', tier: 'core33' },
  { code: 'my', hyMt3Code: 'my', enName: 'Burmese', zhName: '缅甸语', script: 'mymr', tier: 'core33' },
  { code: 'fa', hyMt3Code: 'fa', enName: 'Persian', zhName: '波斯语', script: 'arab', tier: 'core33' },
  { code: 'gu', hyMt3Code: 'gu', enName: 'Gujarati', zhName: '古吉拉特语', script: 'gujr', tier: 'core33' },
  { code: 'ur', hyMt3Code: 'ur', enName: 'Urdu', zhName: '乌尔都语', script: 'arab', tier: 'core33' },
  { code: 'te', hyMt3Code: 'te', enName: 'Telugu', zhName: '泰卢固语', script: 'telu', tier: 'core33' },
  { code: 'mr', hyMt3Code: 'mr', enName: 'Marathi', zhName: '马拉地语', script: 'deva', tier: 'core33' },
  { code: 'he', hyMt3Code: 'he', enName: 'Hebrew', zhName: '希伯来语', script: 'hebr', tier: 'core33' },
  { code: 'bn', hyMt3Code: 'bn', enName: 'Bengali', zhName: '孟加拉语', script: 'beng', tier: 'core33' },
  { code: 'ta', hyMt3Code: 'ta', enName: 'Tamil', zhName: '泰米尔语', script: 'taml', tier: 'core33' },
  { code: 'uk', hyMt3Code: 'uk', enName: 'Ukrainian', zhName: '乌克兰语', script: 'cyrl', tier: 'core33' },

  // 5 Chinese minority languages and dialects (supported since Hy-MT2)
  { code: 'bo', hyMt3Code: 'bo', enName: 'Tibetan', zhName: '藏语', script: 'tibt', tier: 'minority5' },
  { code: 'kk', hyMt3Code: 'kk', enName: 'Arabic Kazakh', zhName: '阿拉伯字母哈萨克语', script: 'arab', tier: 'minority5' },
  { code: 'mn', hyMt3Code: 'mn', enName: 'Traditional Mongolian', zhName: '传统蒙古语', script: 'mong', tier: 'minority5' },
  { code: 'yue', hyMt3Code: 'yue', enName: 'Cantonese', zhName: '粤语', script: 'zh', tier: 'minority5' },
  { code: 'ug', hyMt3Code: 'ug', enName: 'Uyghur', zhName: '维吾尔语', script: 'arab', tier: 'minority5' },

  // 64 newly supported languages in Hy-MT3
  { code: 'el', hyMt3Code: 'el', enName: 'Greek', zhName: '希腊语', script: 'grek', tier: 'extended64' },
  { code: 'ro', hyMt3Code: 'ro', enName: 'Romanian', zhName: '罗马尼亚语', script: 'latn', tier: 'extended64' },
  { code: 'hu', hyMt3Code: 'hu', enName: 'Hungarian', zhName: '匈牙利语', script: 'latn', tier: 'extended64' },
  { code: 'bg', hyMt3Code: 'bg', enName: 'Bulgarian', zhName: '保加利亚语', script: 'cyrl', tier: 'extended64' },
  { code: 'sr', hyMt3Code: 'sr', enName: 'Serbian', zhName: '塞尔维亚语', script: 'cyrl', tier: 'extended64' },
  { code: 'hr', hyMt3Code: 'hr', enName: 'Croatian', zhName: '克罗地亚语', script: 'latn', tier: 'extended64' },
  { code: 'sk', hyMt3Code: 'sk', enName: 'Slovak', zhName: '斯洛伐克语', script: 'latn', tier: 'extended64' },
  { code: 'sl', hyMt3Code: 'sl', enName: 'Slovenian', zhName: '斯洛文尼亚语', script: 'latn', tier: 'extended64' },
  { code: 'sq', hyMt3Code: 'sq', enName: 'Albanian', zhName: '阿尔巴尼亚语', script: 'latn', tier: 'extended64' },
  { code: 'mk', hyMt3Code: 'mk', enName: 'Macedonian', zhName: '马其顿语', script: 'cyrl', tier: 'extended64' },
  { code: 'be', hyMt3Code: 'be', enName: 'Belarusian', zhName: '白俄罗斯语', script: 'cyrl', tier: 'extended64' },
  { code: 'lt', hyMt3Code: 'lt', enName: 'Lithuanian', zhName: '立陶宛语', script: 'latn', tier: 'extended64' },
  { code: 'lv', hyMt3Code: 'lv', enName: 'Latvian', zhName: '拉脱维亚语', script: 'latn', tier: 'extended64' },
  { code: 'et', hyMt3Code: 'et', enName: 'Estonian', zhName: '爱沙尼亚语', script: 'latn', tier: 'extended64' },
  { code: 'fi', hyMt3Code: 'fi', enName: 'Finnish', zhName: '芬兰语', script: 'latn', tier: 'extended64' },
  { code: 'sv', hyMt3Code: 'sv', enName: 'Swedish', zhName: '瑞典语', script: 'latn', tier: 'extended64' },
  { code: 'da', hyMt3Code: 'da', enName: 'Danish', zhName: '丹麦语', script: 'latn', tier: 'extended64' },
  { code: 'nb', hyMt3Code: 'nb', enName: 'Norwegian', zhName: '挪威语', script: 'latn', tier: 'extended64' },
  { code: 'nn', hyMt3Code: 'nn', enName: 'Norwegian Nynorsk', zhName: '新挪威语', script: 'latn', tier: 'extended64' },
  { code: 'is', hyMt3Code: 'is', enName: 'Icelandic', zhName: '冰岛语', script: 'latn', tier: 'extended64' },
  { code: 'ga', hyMt3Code: 'ga', enName: 'Irish', zhName: '爱尔兰语', script: 'latn', tier: 'extended64' },
  { code: 'gd', hyMt3Code: 'gd', enName: 'Scottish Gaelic', zhName: '苏格兰盖尔语', script: 'latn', tier: 'extended64' },
  { code: 'cy', hyMt3Code: 'cy', enName: 'Welsh', zhName: '威尔士语', script: 'latn', tier: 'extended64' },
  { code: 'ca', hyMt3Code: 'ca', enName: 'Catalan', zhName: '加泰罗尼亚语', script: 'latn', tier: 'extended64' },
  { code: 'gl', hyMt3Code: 'gl', enName: 'Galician', zhName: '加利西亚语', script: 'latn', tier: 'extended64' },
  { code: 'eu', hyMt3Code: 'eu', enName: 'Basque', zhName: '巴斯克语', script: 'latn', tier: 'extended64' },
  { code: 'af', hyMt3Code: 'af', enName: 'Afrikaans', zhName: '南非荷兰语', script: 'latn', tier: 'extended64' },
  { code: 'lb', hyMt3Code: 'lb', enName: 'Luxembourgish', zhName: '卢森堡语', script: 'latn', tier: 'extended64' },
  { code: 'mt', hyMt3Code: 'mt', enName: 'Maltese', zhName: '马耳他语', script: 'latn', tier: 'extended64' },
  { code: 'eo', hyMt3Code: 'eo', enName: 'Esperanto', zhName: '世界语', script: 'latn', tier: 'extended64' },
  { code: 'yi', hyMt3Code: 'yi', enName: 'Yiddish', zhName: '意第绪语', script: 'hebr', tier: 'extended64' },
  { code: 'hy', hyMt3Code: 'hy', enName: 'Armenian', zhName: '亚美尼亚语', script: 'armn', tier: 'extended64' },
  { code: 'ka', hyMt3Code: 'ka', enName: 'Georgian', zhName: '格鲁吉亚语', script: 'geor', tier: 'extended64' },
  { code: 'az', hyMt3Code: 'az', enName: 'Azerbaijani', zhName: '阿塞拜疆语', script: 'latn', tier: 'extended64' },
  { code: 'uz', hyMt3Code: 'uz', enName: 'Uzbek', zhName: '乌兹别克语', script: 'latn', tier: 'extended64' },
  { code: 'ky', hyMt3Code: 'ky', enName: 'Kyrgyz', zhName: '吉尔吉斯语', script: 'cyrl', tier: 'extended64' },
  { code: 'tk', hyMt3Code: 'tk', enName: 'Turkmen', zhName: '土库曼语', script: 'latn', tier: 'extended64' },
  { code: 'tg', hyMt3Code: 'tg', enName: 'Tajik', zhName: '塔吉克语', script: 'cyrl', tier: 'extended64' },
  { code: 'tt', hyMt3Code: 'tt', enName: 'Tatar', zhName: '鞑靼语', script: 'cyrl', tier: 'extended64' },
  { code: 'ba', hyMt3Code: 'ba', enName: 'Bashkir', zhName: '巴什基尔语', script: 'cyrl', tier: 'extended64' },
  { code: 'ku', hyMt3Code: 'ku', enName: 'Kurdish', zhName: '库尔德语', script: 'latn', tier: 'extended64' },
  { code: 'ckb', hyMt3Code: 'ckb', enName: 'Central Kurdish', zhName: '中库尔德语', script: 'arab', tier: 'extended64' },
  { code: 'ps', hyMt3Code: 'ps', enName: 'Pashto', zhName: '普什图语', script: 'arab', tier: 'extended64' },
  { code: 'ne', hyMt3Code: 'ne', enName: 'Nepali', zhName: '尼泊尔语', script: 'deva', tier: 'extended64' },
  { code: 'si', hyMt3Code: 'si', enName: 'Sinhala', zhName: '僧伽罗语', script: 'sinh', tier: 'extended64' },
  { code: 'pa', hyMt3Code: 'pa', enName: 'Punjabi', zhName: '旁遮普语', script: 'guru', tier: 'extended64' },
  { code: 'sd', hyMt3Code: 'sd', enName: 'Sindhi', zhName: '信德语', script: 'arab', tier: 'extended64' },
  { code: 'as', hyMt3Code: 'as', enName: 'Assamese', zhName: '阿萨姆语', script: 'beng', tier: 'extended64' },
  { code: 'or', hyMt3Code: 'or', enName: 'Odia', zhName: '奥里亚语', script: 'orya', tier: 'extended64' },
  { code: 'kn', hyMt3Code: 'kn', enName: 'Kannada', zhName: '卡纳达语', script: 'knda', tier: 'extended64' },
  { code: 'ml', hyMt3Code: 'ml', enName: 'Malayalam', zhName: '马拉雅拉姆语', script: 'mlym', tier: 'extended64' },
  { code: 'sa', hyMt3Code: 'sa', enName: 'Sanskrit', zhName: '梵语', script: 'deva', tier: 'extended64' },
  { code: 'lo', hyMt3Code: 'lo', enName: 'Lao', zhName: '老挝语', script: 'laoo', tier: 'extended64' },
  { code: 'jv', hyMt3Code: 'jv', enName: 'Javanese', zhName: '爪哇语', script: 'latn', tier: 'extended64' },
  { code: 'su', hyMt3Code: 'su', enName: 'Sundanese', zhName: '巽他语', script: 'latn', tier: 'extended64' },
  { code: 'ceb', hyMt3Code: 'ceb', enName: 'Cebuano', zhName: '宿务语', script: 'latn', tier: 'extended64' },
  { code: 'war', hyMt3Code: 'war', enName: 'Waray', zhName: '瓦瑞语', script: 'latn', tier: 'extended64' },
  { code: 'sw', hyMt3Code: 'sw', enName: 'Swahili', zhName: '斯瓦希里语', script: 'latn', tier: 'extended64' },
  { code: 'am', hyMt3Code: 'am', enName: 'Amharic', zhName: '阿姆哈拉语', script: 'ethi', tier: 'extended64' },
  { code: 'so', hyMt3Code: 'so', enName: 'Somali', zhName: '索马里语', script: 'latn', tier: 'extended64' },
  { code: 'mg', hyMt3Code: 'mg', enName: 'Malagasy', zhName: '马达加斯加语', script: 'latn', tier: 'extended64' },
  { code: 'ht', hyMt3Code: 'ht', enName: 'Haitian Creole', zhName: '海地克里奥尔语', script: 'latn', tier: 'extended64' },
  { code: 'kk-Cyrl', hyMt3Code: 'kk-Cyrl', enName: 'Cyrillic Kazakh', zhName: '西里尔哈萨克语', script: 'cyrl', tier: 'extended64' },
  { code: 'mn-Cyrl', hyMt3Code: 'mn-Cyrl', enName: 'Cyrillic Mongolian', zhName: '西里尔蒙古语', script: 'cyrl', tier: 'extended64' },
];

const ENTRY_BY_LOWER_CODE = new Map<string, HyMt3LanguageEntry>();
const EXTRA_ALIASES: Record<string, string> = {
  zh: 'zh-Hans',
  'zh-cn': 'zh-Hans',
  'zh-sg': 'zh-Hans',
  'zh-hans': 'zh-Hans',
  cmn: 'zh-Hans',
  chinese: 'zh-Hans',
  'zh-tw': 'zh-Hant',
  'zh-hk': 'zh-Hant',
  'zh-mo': 'zh-Hant',
  'zh-hant': 'zh-Hant',
  'zh-tr': 'zh-Hant',
  cht: 'zh-Hant',
  'zh-yue': 'yue',
  no: 'nb',
  fil: 'tl',
  jp: 'ja',
  kr: 'ko',
};

for (const entry of HY_MT3_LANGUAGES) {
  ENTRY_BY_LOWER_CODE.set(entry.code.toLowerCase(), entry);
  ENTRY_BY_LOWER_CODE.set(entry.hyMt3Code.toLowerCase(), entry);
}

for (const [alias, target] of Object.entries(EXTRA_ALIASES)) {
  const entry = ENTRY_BY_LOWER_CODE.get(target.toLowerCase());
  if (entry) ENTRY_BY_LOWER_CODE.set(alias.toLowerCase(), entry);
}

export const CHINESE_PROMPT_CODES = new Set<string>(['zh-Hans', 'zh-Hant', 'yue', 'bo', 'ug', 'mn', 'kk']);

export function resolveHyMt3Language(code: string): HyMt3LanguageEntry | undefined {
  if (!code) return undefined;
  const normalized = code.trim().toLowerCase().replace(/_/g, '-');
  const direct = ENTRY_BY_LOWER_CODE.get(normalized);
  if (direct) return direct;
  const base = normalized.split('-')[0];
  return ENTRY_BY_LOWER_CODE.get(base);
}

export function isHyMt3LanguageSupported(code: string): boolean {
  return resolveHyMt3Language(code) !== undefined;
}

export function getHyMt3SupportedLanguages(): string[] {
  return HY_MT3_LANGUAGES.map(l => l.code);
}

let cachedPairs: string[] | null = null;
export function getHyMt3LanguagePairs(): string[] {
  if (cachedPairs) return cachedPairs;
  const pairs: string[] = [];
  for (let i = 0; i < HY_MT3_LANGUAGES.length; i++) {
    for (let j = 0; j < HY_MT3_LANGUAGES.length; j++) {
      if (i !== j) pairs.push(`${HY_MT3_LANGUAGES[i].code}_${HY_MT3_LANGUAGES[j].code}`);
    }
  }
  cachedPairs = pairs;
  return pairs;
}

export function shouldUseChinesePrompt(fromLang: string, toLang: string): boolean {
  const from = resolveHyMt3Language(fromLang)?.code ?? fromLang;
  const to = resolveHyMt3Language(toLang)?.code ?? toLang;
  return CHINESE_PROMPT_CODES.has(from) || CHINESE_PROMPT_CODES.has(to);
}

export function normalizeGlossaryPairs(glossary?: HyMt3GlossaryInput): Array<[string, string]> {
  if (!glossary) return [];
  const pairs: Array<[string, string]> = [];
  if (Array.isArray(glossary)) {
    for (const entry of glossary) {
      if (!entry || typeof entry !== 'object') continue;
      const src = typeof entry.source === 'string' ? entry.source.trim() : '';
      const dst = typeof entry.target === 'string' ? entry.target.trim() : '';
      if (src && dst) pairs.push([src, dst]);
    }
    return pairs;
  }
  for (const [rawSrc, rawDst] of Object.entries(glossary)) {
    const src = rawSrc.trim();
    const dst = typeof rawDst === 'string' ? rawDst.trim() : '';
    if (src && dst) pairs.push([src, dst]);
  }
  return pairs;
}

export function buildHyMt3PromptParts(
  fromLang: string,
  toLang: string,
  options?: { glossary?: HyMt3GlossaryInput; context?: string }
): {
  instruction: string;
  useChinesePrompt: boolean;
  targetEntry: HyMt3LanguageEntry;
} {
  const targetEntry = resolveHyMt3Language(toLang);
  if (!targetEntry) {
    throw new Error(`Unsupported Hy-MT3 target language: ${toLang}`);
  }
  const useChinesePrompt = shouldUseChinesePrompt(fromLang, toLang);
  const pairs = normalizeGlossaryPairs(options?.glossary);
  const contextText = typeof options?.context === 'string' ? options.context.trim() : '';

  if (pairs.length > 0) {
    const ctxPrefix = contextText ? `${contextText}\n` : '';
    const instruction = useChinesePrompt
      ? `${ctxPrefix}参考下面的翻译：\n${pairs.map(([s, t]) => `${s} 翻译成 ${t}`).join('\n')}\n将以下文本翻译为${targetEntry.zhName}，注意只需要输出翻译后的结果，不要额外解释：\n\n`
      : `${ctxPrefix}Reference the following translations:\n${pairs.map(([s, t]) => `${s} translates to ${t}`).join('\n')}\nTranslate the following text into ${targetEntry.enName}. Note that you should only output the translated result without any additional explanation:\n\n`;
    return { instruction, useChinesePrompt, targetEntry };
  }

  if (contextText) {
    const instruction = useChinesePrompt
      ? `${contextText}\n参考上面的信息，把下面的文本翻译成${targetEntry.zhName}，注意不需要翻译上文，也不要额外解释：\n\n`
      : `${contextText}\nReferring to the above information, translate the following text into ${targetEntry.enName}. Do not translate the context, and output only the translated result without any additional explanation:\n\n`;
    return { instruction, useChinesePrompt, targetEntry };
  }

  const instruction = useChinesePrompt
    ? `将以下文本翻译为${targetEntry.zhName}，注意只需要输出翻译后的结果，不要额外解释：\n\n`
    : `Translate the following text into ${targetEntry.enName}. Note that you should only output the translated result without any additional explanation:\n\n`;
  return { instruction, useChinesePrompt, targetEntry };
}

type UnicodeRange = readonly [number, number];

const SCRIPT_RANGES: Record<Exclude<HyMt3ScriptFamily, 'other'>, readonly UnicodeRange[]> = {
  zh: [
    [0x4e00, 0x9fff], // CJK Unified Ideographs
    [0x3400, 0x4dbf], // CJK Extension A
    [0xf900, 0xfaff], // CJK Compatibility Ideographs
    [0x3000, 0x303f], // CJK Symbols & Punctuation
    [0x3100, 0x312f], // Bopomofo
    [0xff00, 0xffef], // Halfwidth and Fullwidth Forms
    [0x20000, 0x2ebef], // CJK Extensions B..F
  ],
  jpan: [
    [0x3040, 0x309f], // Hiragana
    [0x30a0, 0x30ff], // Katakana
    [0x31f0, 0x31ff], // Katakana Phonetic Extensions
    [0x4e00, 0x9fff], // Kanji
    [0x3400, 0x4dbf],
    [0x3000, 0x303f],
    [0xff00, 0xffef],
  ],
  hang: [
    [0xac00, 0xd7af], // Hangul Syllables
    [0x1100, 0x11ff], // Hangul Jamo
    [0x3130, 0x318f], // Hangul Compatibility Jamo
    [0xa960, 0xa97f],
    [0xd7b0, 0xd7ff],
    [0x4e00, 0x9fff], // Hanja
    [0x3000, 0x303f],
    [0xff00, 0xffef],
  ],
  latn: [
    [0x0080, 0x024f], // Latin-1 Supplement + Latin Extended-A/B
    [0x1e00, 0x1eff], // Latin Extended Additional (Vietnamese, etc.)
    [0x2c60, 0x2c7f], // Latin Extended-C
    [0xa720, 0xa7ff], // Latin Extended-D
  ],
  cyrl: [
    [0x0400, 0x052f], // Cyrillic + Cyrillic Supplement
    [0x2de0, 0x2dff], // Cyrillic Extended-A
    [0xa640, 0xa69f], // Cyrillic Extended-B
  ],
  arab: [
    [0x0600, 0x06ff], // Arabic
    [0x0750, 0x077f], // Arabic Supplement
    [0x08a0, 0x08ff], // Arabic Extended-A
    [0xfb50, 0xfdff], // Arabic Presentation Forms-A
    [0xfe70, 0xfeff], // Arabic Presentation Forms-B
  ],
  deva: [
    [0x0900, 0x097f], // Devanagari
    [0xa8e0, 0xa8ff], // Devanagari Extended
  ],
  beng: [[0x0980, 0x09ff]],
  guru: [[0x0a00, 0x0a7f]],
  gujr: [[0x0a80, 0x0aff]],
  orya: [[0x0b00, 0x0b7f]],
  taml: [[0x0b80, 0x0bff]],
  telu: [[0x0c00, 0x0c7f]],
  knda: [[0x0c80, 0x0cff]],
  mlym: [[0x0d00, 0x0d7f]],
  sinh: [[0x0d80, 0x0dff]],
  thai: [[0x0e00, 0x0e7f]],
  laoo: [[0x0e80, 0x0eff]],
  tibt: [[0x0f00, 0x0fff]],
  mymr: [
    [0x1000, 0x109f],
    [0xaa60, 0xaa7f],
  ],
  geor: [
    [0x10a0, 0x10ff],
    [0x1c90, 0x1cbf],
    [0x2d00, 0x2d2f],
  ],
  ethi: [
    [0x1200, 0x137f],
    [0x1380, 0x139f],
    [0x2d80, 0x2ddf],
  ],
  khmr: [
    [0x1780, 0x17ff],
    [0x19e0, 0x19ff],
  ],
  mong: [[0x1800, 0x18af]],
  grek: [
    [0x0370, 0x03ff],
    [0x1f00, 0x1fff],
  ],
  hebr: [
    [0x0590, 0x05ff],
    [0xfb1d, 0xfb4f],
  ],
  armn: [
    [0x0530, 0x058f],
    [0xfb00, 0xfb17],
  ],
};

function matchesRanges(cp: number, ranges: readonly UnicodeRange[]): boolean {
  for (let i = 0; i < ranges.length; i++) {
    if (cp >= ranges[i][0] && cp <= ranges[i][1]) return true;
  }
  return false;
}

function isAsciiLetter(cp: number): boolean {
  return (cp >= 0x41 && cp <= 0x5a) || (cp >= 0x61 && cp <= 0x7a);
}

function isCommonPunctOrSymbol(cp: number): boolean {
  if (cp <= 0x7f) return !isAsciiLetter(cp);
  if (cp >= 0x2000 && cp <= 0x206f) return true; // General Punctuation
  if (cp >= 0x20a0 && cp <= 0x20cf) return true; // Currency Symbols
  if (cp >= 0x00a0 && cp <= 0x00bf) return true; // Latin-1 punctuation/symbols
  return false;
}

export interface VocabShortlistIndex {
  readonly vocabSize: number;
  readonly baseIds: Int32Array;
  readonly tightBaseIds?: Int32Array;
  readonly compactBaseIds?: Int32Array;
  readonly scriptTokens: Map<HyMt3ScriptFamily, Int32Array>;
  readonly cjkTieredTokens?: Map<
    HyMt3ScriptFamily,
    { priority: Int32Array; pureScript: Int32Array; multiHan: Int32Array }
  >;
  readonly wordCount: number;
  readonly sourceVariantTokens?: Map<number, Int32Array>;
  readonly highSignalSourceWords?: Uint32Array;
  readonly targetBitsetCache?: Map<string, { words: Uint32Array; count: number; baseIds?: Int32Array | null }>;
}

export interface TargetShortlistOptions {
  maxFraction?: number;
  cjkMode?: HyMt3ShortlistMode;
  cjkCap?: number;
  extraTargetIds?: ArrayLike<number>;
  lexicalSingleHanLimit?: number;
  lexicalMultiHanLimit?: number;
  filterSourceNoise?: boolean;
}

function isKanaOrHangulCp(cp: number): boolean {
  return (
    (cp >= 0x3040 && cp <= 0x30ff) ||
    (cp >= 0x31f0 && cp <= 0x31ff) ||
    (cp >= 0xac00 && cp <= 0xd7af) ||
    (cp >= 0x1100 && cp <= 0x11ff) ||
    (cp >= 0x3130 && cp <= 0x318f) ||
    (cp >= 0xa960 && cp <= 0xa97f) ||
    (cp >= 0xd7b0 && cp <= 0xd7ff)
  );
}

function isHanCp(cp: number): boolean {
  return (
    (cp >= 0x4e00 && cp <= 0x9fff) ||
    (cp >= 0x3400 && cp <= 0x4dbf) ||
    (cp >= 0x20000 && cp <= 0x2a6df) ||
    (cp >= 0xf900 && cp <= 0xfaff)
  );
}

const EN_FUNCTION_STOPWORDS = new Set([
  'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'am',
  'of', 'in', 'to', 'for', 'with', 'on', 'at', 'by', 'from', 'as', 'and', 'or',
  'but', 'if', 'that', 'this', 'these', 'those', 'it', 'its', 'they', 'them',
  'their', 'he', 'she', 'his', 'her', 'we', 'our', 'you', 'your', 'who', 'which',
  'what', 'when', 'where', 'why', 'how', 'will', 'would', 'can', 'could', 'should',
  'may', 'might', 'have', 'has', 'had', 'do', 'does', 'did', 'not',
]);

function resolveCjkShortlistConfig(options?: number | TargetShortlistOptions): {
  maxFraction: number;
  cjkMode: HyMt3ShortlistMode;
  cjkCap: number;
  lexicalSingleHanLimit: number;
  lexicalMultiHanLimit: number;
  extraTargetIds?: ArrayLike<number>;
  filterSourceNoise?: boolean;
} {
  const opts = typeof options === 'number' ? { maxFraction: options } : (options ?? {});
  const maxFraction = opts.maxFraction ?? 0.6;
  const rawMode = process.env.MTRAN_LLM_CJK_SHORTLIST?.trim().toLowerCase();
  const cjkMode: HyMt3ShortlistMode =
    opts.cjkMode ?? (rawMode === 'lexical' ? 'lexical' : rawMode === 'tight' ? 'tight' : 'safe');
  let cjkCap = opts.cjkCap ?? 18000;
  if (opts.cjkCap === undefined) {
    const rawCap = process.env.MTRAN_LLM_CJK_SHORTLIST_CAP?.trim();
    if (rawCap) {
      const parsed = Number(rawCap);
      if (Number.isSafeInteger(parsed) && parsed >= 1000) {
        cjkCap = parsed;
      }
    }
  }
  return {
    maxFraction,
    cjkMode,
    cjkCap,
    lexicalSingleHanLimit: opts.lexicalSingleHanLimit ?? 3000,
    lexicalMultiHanLimit: opts.lexicalMultiHanLimit ?? 1500,
    extraTargetIds: opts.extraTargetIds,
    filterSourceNoise: opts.filterSourceNoise,
  };
}

export function buildVocabShortlistIndex(
  vocabSize: number,
  decodeTokenText: (id: number) => string | null,
  tokenTypes?: ReadonlyArray<number>,
  extraBaseIds: ReadonlyArray<number> = []
): VocabShortlistIndex {
  const baseList: number[] = [];
  const tightBaseList: number[] = [];
  const compactBaseList: number[] = [];
  const wordCount = (vocabSize + 31) >>> 5;
  const highSignalSourceWords = new Uint32Array(wordCount);
  const baseSet = new Set<number>();
  for (const id of extraBaseIds) {
    if (id >= 0 && id < vocabSize) baseSet.add(id);
  }

  const scriptBuckets = new Map<HyMt3ScriptFamily, number[]>();
  const scriptFamilies = Object.keys(SCRIPT_RANGES) as Array<Exclude<HyMt3ScriptFamily, 'other'>>;
  for (const s of scriptFamilies) scriptBuckets.set(s, []);
  const cjkPriorityBuckets = new Map<HyMt3ScriptFamily, number[]>([
    ['zh', []],
    ['jpan', []],
    ['hang', []],
  ]);
  const cjkPureScriptBuckets = new Map<HyMt3ScriptFamily, number[]>([
    ['zh', []],
    ['jpan', []],
    ['hang', []],
  ]);
  const cjkMultiHanBuckets = new Map<HyMt3ScriptFamily, number[]>([
    ['zh', []],
    ['jpan', []],
    ['hang', []],
  ]);
  const asciiVariantGroups = new Map<string, number[]>();

  for (let id = 0; id < vocabSize; id++) {
    const isSpecial = tokenTypes !== undefined && tokenTypes[id] === 3;
    if (isSpecial || baseSet.has(id)) {
      baseList.push(id);
      tightBaseList.push(id);
      if (baseSet.has(id)) {
        compactBaseList.push(id);
      }
      continue;
    }
    const text = decodeTokenText(id);
    if (text === null || text.length === 0) {
      // Raw byte-level partial UTF-8 sequence or empty token: keep in all base sets so BPE Hangul/Katakana splits never fail
      baseList.push(id);
      compactBaseList.push(id);
      if (id < 256) {
        tightBaseList.push(id);
      }
      continue;
    }

    let asciiLetters = 0;
    let nonCommonCount = 0;
    let charCount = 0;
    let hasKanaOrHangul = false;
    let hasHan = false;
    const matchedScripts = new Set<HyMt3ScriptFamily>();
    for (const ch of text) {
      charCount++;
      const cp = ch.codePointAt(0)!;
      if (isAsciiLetter(cp)) {
        asciiLetters++;
        continue;
      }
      if (isCommonPunctOrSymbol(cp)) continue;
      nonCommonCount++;
      if (isKanaOrHangulCp(cp)) hasKanaOrHangul = true;
      if (isHanCp(cp)) hasHan = true;
      for (const s of scriptFamilies) {
        if (matchesRanges(cp, SCRIPT_RANGES[s])) {
          matchedScripts.add(s);
        }
      }
    }

    if (nonCommonCount > 0 || asciiLetters === 0 || !EN_FUNCTION_STOPWORDS.has(text.trim().toLowerCase())) {
      highSignalSourceWords[id >>> 5] |= 1 << (id & 31);
    }

    if (nonCommonCount === 0) {
      if (asciiLetters === 0) {
        baseList.push(id);
        // Keep byte-fallback tokens (<0x..> / single bytes) and 1-2 char punct/digits in tight & compact bases.
        if (id < 256 || charCount <= 2 || /^<0x[0-9a-fA-F]{2}>$/.test(text)) {
          tightBaseList.push(id);
          compactBaseList.push(id);
        }
      } else if (asciiLetters === 1 && text.trim().length === 1) {
        // Keep single ASCII letters in base set as safe fallback while excluding 62k+ multi-char English/Latin words
        baseList.push(id);
        tightBaseList.push(id);
        compactBaseList.push(id);
      } else {
        scriptBuckets.get('latn')!.push(id);
        const norm = text.trim().toLowerCase();
        if (norm.length >= 2) {
          let grp = asciiVariantGroups.get(norm);
          if (!grp) {
            grp = [];
            asciiVariantGroups.set(norm, grp);
          }
          grp.push(id);
        }
      }
    } else {
      for (const s of matchedScripts) {
        scriptBuckets.get(s)!.push(id);
        if (s === 'zh' || s === 'jpan' || s === 'hang') {
          if (hasKanaOrHangul && !hasHan && (s === 'jpan' || s === 'hang')) {
            cjkPureScriptBuckets.get(s)!.push(id);
          }
          if (charCount <= 1 || hasKanaOrHangul) {
            cjkPriorityBuckets.get(s)!.push(id);
          } else {
            cjkMultiHanBuckets.get(s)!.push(id);
          }
        }
      }
    }
  }

  const scriptTokens = new Map<HyMt3ScriptFamily, Int32Array>();
  for (const [s, arr] of scriptBuckets) {
    scriptTokens.set(s, Int32Array.from(arr));
  }
  const cjkTieredTokens = new Map<
    HyMt3ScriptFamily,
    { priority: Int32Array; pureScript: Int32Array; multiHan: Int32Array }
  >();
  for (const s of ['zh', 'jpan', 'hang'] as const) {
    cjkTieredTokens.set(s, {
      priority: Int32Array.from(cjkPriorityBuckets.get(s)!),
      pureScript: Int32Array.from(cjkPureScriptBuckets.get(s)!),
      multiHan: Int32Array.from(cjkMultiHanBuckets.get(s)!),
    });
  }

  const sourceVariantTokens = new Map<number, Int32Array>();
  for (const grp of asciiVariantGroups.values()) {
    if (grp.length <= 1 || grp.length > 16) continue;
    const packed = Int32Array.from(grp);
    for (let i = 0; i < grp.length; i++) {
      sourceVariantTokens.set(grp[i], packed);
    }
  }

  return {
    vocabSize,
    baseIds: Int32Array.from(baseList),
    tightBaseIds: Int32Array.from(tightBaseList),
    compactBaseIds: Int32Array.from(compactBaseList),
    scriptTokens,
    cjkTieredTokens,
    wordCount,
    sourceVariantTokens,
    highSignalSourceWords,
    targetBitsetCache: new Map(),
  };
}

function getBaseTargetBitset(
  index: VocabShortlistIndex,
  entry: HyMt3LanguageEntry,
  cjkMode: HyMt3ShortlistMode = 'safe',
  cjkCap = 18000,
  lexicalSingleHanLimit = 2500,
  lexicalMultiHanLimit = 0
): { words: Uint32Array; count: number; baseIds?: Int32Array | null; cachedFraction?: number } | null {
  const isCjk = entry.script === 'zh' || entry.script === 'jpan' || entry.script === 'hang';
  const useLexicalCjk = isCjk && cjkMode === 'lexical' && index.cjkTieredTokens?.has(entry.script);
  const useTightCjk = !useLexicalCjk && isCjk && cjkMode === 'tight' && index.cjkTieredTokens?.has(entry.script);
  const cacheKey = useLexicalCjk
    ? `${entry.code}:lexical:${lexicalSingleHanLimit}:${lexicalMultiHanLimit}`
    : useTightCjk
      ? `${entry.code}:tight:${cjkCap}`
      : entry.code;
  const cached = index.targetBitsetCache?.get(cacheKey);
  if (cached) return cached;

  const scriptArr = index.scriptTokens.get(entry.script);
  if (!scriptArr) return null;

  const words = new Uint32Array(index.wordCount);
  let count = 0;
  const addId = (id: number) => {
    if (id < 0 || id >= index.vocabSize) return;
    const w = id >>> 5;
    const b = 1 << (id & 31);
    if ((words[w] & b) === 0) {
      words[w] |= b;
      count++;
    }
  };

  if (useLexicalCjk) {
    const base = index.compactBaseIds ?? index.tightBaseIds ?? index.baseIds;
    for (let i = 0; i < base.length; i++) addId(base[i]);
    const tiered = index.cjkTieredTokens!.get(entry.script)!;
    if (entry.script === 'zh') {
      const singleLim = Math.min(lexicalSingleHanLimit, tiered.priority.length);
      for (let i = 0; i < singleLim; i++) addId(tiered.priority[i]);
      const multiLim = Math.min(lexicalMultiHanLimit, tiered.multiHan.length);
      for (let i = 0; i < multiLim; i++) addId(tiered.multiHan[i]);
    } else if (entry.script === 'jpan') {
      for (let i = 0; i < tiered.pureScript.length; i++) addId(tiered.pureScript[i]);
      for (let i = 0; i < tiered.priority.length; i++) addId(tiered.priority[i]);
      const jaMultiLim = Math.min(Math.min(500, lexicalMultiHanLimit), tiered.multiHan.length);
      for (let i = 0; i < jaMultiLim; i++) addId(tiered.multiHan[i]);
    } else {
      for (let i = 0; i < tiered.pureScript.length; i++) addId(tiered.pureScript[i]);
    }
  } else if (useTightCjk) {
    const base = index.tightBaseIds ?? index.baseIds;
    for (let i = 0; i < base.length; i++) addId(base[i]);
    const tiered = index.cjkTieredTokens!.get(entry.script)!;
    for (let i = 0; i < tiered.priority.length; i++) addId(tiered.priority[i]);
    // Fill remaining budget up to cjkCap with frequency-ranked (lowest BPE ID) multi-char Han tokens.
    const multi = tiered.multiHan;
    for (let i = 0; i < multi.length && count < cjkCap; i++) {
      addId(multi[i]);
    }
  } else {
    for (let i = 0; i < index.baseIds.length; i++) addId(index.baseIds[i]);
    for (let i = 0; i < scriptArr.length; i++) addId(scriptArr[i]);
    // Serbian officially uses both Cyrillic and Latin scripts
    if (entry.code === 'sr') {
      const latnArr = index.scriptTokens.get('latn');
      if (latnArr) {
        for (let i = 0; i < latnArr.length; i++) addId(latnArr[i]);
      }
    }
  }

  const built: { words: Uint32Array; count: number; baseIds?: Int32Array | null; cachedFraction?: number } = { words, count };
  index.targetBitsetCache?.set(cacheKey, built);
  return built;
}

function extractSortedIds(words: Uint32Array, count: number): Int32Array {
  const out = new Int32Array(count);
  let pos = 0;
  for (let w = 0; w < words.length; w++) {
    let bits = words[w];
    const base = w << 5;
    while (bits !== 0) {
      const lsb = bits & -bits;
      out[pos++] = base + (31 - Math.clz32(lsb));
      bits ^= lsb;
    }
  }
  return out;
}

function getCachedBaseShortlist(
  index: VocabShortlistIndex,
  baseTarget: { words: Uint32Array; count: number; baseIds?: Int32Array | null },
  maxFraction: number
): Int32Array | null {
  if (baseTarget.count === 0 || baseTarget.count > Math.floor(index.vocabSize * maxFraction)) {
    return null;
  }
  if (maxFraction === 0.6) {
    if (baseTarget.baseIds === undefined) {
      baseTarget.baseIds = extractSortedIds(baseTarget.words, baseTarget.count);
    }
    return baseTarget.baseIds;
  }
  return extractSortedIds(baseTarget.words, baseTarget.count);
}

function hasSortedTokenId(sorted: Int32Array, id: number): boolean {
  let lo = 0;
  let hi = sorted.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >>> 1;
    const v = sorted[mid];
    if (v === id) return true;
    if (v < id) lo = mid + 1;
    else hi = mid - 1;
  }
  return false;
}

/**
 * Union dynamic per-request source tokens (plus leading-space/case variants for ASCII words)
 * into a precomputed target shortlist without bloating universal baseIds.
 */
export function unionSourceTokensIntoShortlist(
  index: VocabShortlistIndex,
  baseShortlist: Int32Array | null,
  sourceIds?: ArrayLike<number>,
  maxFraction = 0.6
): Int32Array | null {
  if (!baseShortlist) return null;
  if (!sourceIds || sourceIds.length === 0) return baseShortlist;

  let hasMissing = false;
  for (let i = 0; i < sourceIds.length; i++) {
    const sid = sourceIds[i];
    if (sid >= 0 && sid < index.vocabSize && !hasSortedTokenId(baseShortlist, sid)) {
      hasMissing = true;
      break;
    }
    const variants = index.sourceVariantTokens?.get(sid);
    if (variants) {
      for (let j = 0; j < variants.length; j++) {
        const vid = variants[j];
        if (vid >= 0 && vid < index.vocabSize && !hasSortedTokenId(baseShortlist, vid)) {
          hasMissing = true;
          break;
        }
      }
      if (hasMissing) break;
    }
  }
  if (!hasMissing) return baseShortlist;

  const words = new Uint32Array(index.wordCount);
  let count = 0;
  const addId = (id: number) => {
    if (id < 0 || id >= index.vocabSize) return;
    const w = id >>> 5;
    const b = 1 << (id & 31);
    if ((words[w] & b) === 0) {
      words[w] |= b;
      count++;
    }
  };

  for (let i = 0; i < baseShortlist.length; i++) addId(baseShortlist[i]);
  for (let i = 0; i < sourceIds.length; i++) {
    const sid = sourceIds[i];
    addId(sid);
    const variants = index.sourceVariantTokens?.get(sid);
    if (variants) {
      for (let j = 0; j < variants.length; j++) addId(variants[j]);
    }
  }

  if (count === 0 || count > Math.floor(index.vocabSize * maxFraction)) {
    return null;
  }
  return extractSortedIds(words, count);
}

export function buildTargetShortlist(
  index: VocabShortlistIndex,
  toLang: string,
  sourceIds?: ArrayLike<number>,
  maxFractionOrOptions: number | TargetShortlistOptions = 0.6
): Int32Array | null {
  const entry = resolveHyMt3Language(toLang);
  if (!entry || entry.script === 'other') {
    return null;
  }

  const {
    maxFraction,
    cjkMode,
    cjkCap,
    lexicalSingleHanLimit,
    lexicalMultiHanLimit,
    extraTargetIds,
    filterSourceNoise,
  } = resolveCjkShortlistConfig(maxFractionOrOptions);
  const baseTarget = getBaseTargetBitset(
    index,
    entry,
    cjkMode,
    cjkCap,
    lexicalSingleHanLimit,
    lexicalMultiHanLimit
  );
  if (!baseTarget) {
    return null;
  }

  const hasExtra = extraTargetIds !== undefined && extraTargetIds.length > 0;
  const hasSource = sourceIds !== undefined && sourceIds.length > 0;
  if (!hasSource && !hasExtra) {
    return getCachedBaseShortlist(index, baseTarget, maxFraction);
  }

  const applyNoiseFilter = filterSourceNoise ?? (cjkMode === 'lexical' && entry.script !== 'latn');
  const highSignal = applyNoiseFilter ? index.highSignalSourceWords : undefined;
  const isKeepSourceId = (sid: number): boolean => {
    if (sid < 0 || sid >= index.vocabSize) return false;
    if (!highSignal) return true;
    return (highSignal[sid >>> 5] & (1 << (sid & 31))) !== 0;
  };

  const baseWords = baseTarget.words;
  let hasMissing = false;
  if (hasExtra) {
    for (let i = 0; i < extraTargetIds!.length; i++) {
      const tid = extraTargetIds![i];
      if (tid >= 0 && tid < index.vocabSize && (baseWords[tid >>> 5] & (1 << (tid & 31))) === 0) {
        hasMissing = true;
        break;
      }
    }
  }
  if (!hasMissing && hasSource) {
    for (let i = 0; i < sourceIds!.length; i++) {
      const sid = sourceIds![i];
      if (!isKeepSourceId(sid)) continue;
      if ((baseWords[sid >>> 5] & (1 << (sid & 31))) === 0) {
        hasMissing = true;
        break;
      }
      const variants = index.sourceVariantTokens?.get(sid);
      if (variants) {
        for (let j = 0; j < variants.length; j++) {
          const vid = variants[j];
          if (vid >= 0 && vid < index.vocabSize && (baseWords[vid >>> 5] & (1 << (vid & 31))) === 0) {
            hasMissing = true;
            break;
          }
        }
        if (hasMissing) break;
      }
    }
  }
  if (!hasMissing) {
    return getCachedBaseShortlist(index, baseTarget, maxFraction);
  }

  const words = baseWords.slice();
  let count = baseTarget.count;
  const addId = (id: number) => {
    if (id < 0 || id >= index.vocabSize) return;
    const w = id >>> 5;
    const b = 1 << (id & 31);
    if ((words[w] & b) === 0) {
      words[w] |= b;
      count++;
    }
  };

  if (hasExtra) {
    for (let i = 0; i < extraTargetIds!.length; i++) {
      addId(extraTargetIds![i]);
    }
  }

  if (hasSource) {
    for (let i = 0; i < sourceIds!.length; i++) {
      const sid = sourceIds![i];
      if (!isKeepSourceId(sid)) continue;
      addId(sid);
      const variants = index.sourceVariantTokens?.get(sid);
      if (variants) {
        for (let j = 0; j < variants.length; j++) addId(variants[j]);
      }
    }
  }

  if (count === 0 || count > Math.floor(index.vocabSize * maxFraction)) {
    return null;
  }

  return extractSortedIds(words, count);
}
