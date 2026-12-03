import { existsSync, readdirSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { parseFragment } from 'parse5';
import protobuf from 'protobufjs';
import { parseLexicon } from '../core/shortlist.js';
import { Tokenizer as SpTokenizer } from '../core/tokenizer.js';
import {
  buildHyMt3PromptParts,
  buildTargetShortlist,
  buildVocabShortlistIndex,
  normalizeGlossaryPairs,
  resolveHyMt3Language,
  type TargetShortlistOptions,
  type VocabShortlistIndex,
} from './languages.js';
import type {
  HyMt3ArchitectureConfig,
  HyMt3ChatMessage,
  HyMt3GlossaryInput,
  HyMt3ShortlistMode,
} from './types.js';

const TEXT_ENCODER = new TextEncoder();
const TEXT_DECODER = new TextDecoder('utf-8', { fatal: false });
const STRICT_UTF8_DECODER = new TextDecoder('utf-8', { fatal: true });

// GPT-2 byte <-> unicode mapping
const BYTE_TO_UNICODE: string[] = new Array(256);
const UNICODE_TO_BYTE = new Map<string, number>();

{
  const bs: number[] = [];
  for (let b = 33; b <= 126; b++) bs.push(b);
  for (let b = 161; b <= 172; b++) bs.push(b);
  for (let b = 174; b <= 255; b++) bs.push(b);
  const cs = [...bs];
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  for (let i = 0; i < bs.length; i++) {
    const ch = String.fromCodePoint(cs[i]);
    BYTE_TO_UNICODE[bs[i]] = ch;
    UNICODE_TO_BYTE.set(ch, bs[i]);
  }
}

export function bytesToGpt2String(bytes: Uint8Array): string {
  let out = '';
  for (let i = 0; i < bytes.length; i++) {
    out += BYTE_TO_UNICODE[bytes[i]];
  }
  return out;
}

export function gpt2StringToBytes(str: string): Uint8Array | null {
  const bytes: number[] = [];
  for (const ch of str) {
    const b = UNICODE_TO_BYTE.get(ch);
    if (b === undefined) return null;
    bytes.push(b);
  }
  return Uint8Array.from(bytes);
}

const PRE_TOKENIZER_HUNYUAN_DENSE: readonly RegExp[] = [
  /\p{N}{1,3}/gu,
  /[一-龥぀-ゟ゠-ヿ]+/gu,
  /[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu,
];

const PRE_TOKENIZER_HUNYUAN_MOE: readonly RegExp[] = [
  /(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu,
];

const PRE_TOKENIZER_GPT2: readonly RegExp[] = [
  /(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu,
];

function splitByRegexSequence(text: string, regexes: readonly RegExp[]): string[] {
  if (!text) return [];
  let segments = [text];
  for (let r = 0; r < regexes.length; r++) {
    const re = regexes[r];
    const next: string[] = [];
    for (let s = 0; s < segments.length; s++) {
      const seg = segments[s];
      if (!seg) continue;
      re.lastIndex = 0;
      let last = 0;
      let match: RegExpExecArray | null;
      while ((match = re.exec(seg)) !== null) {
        if (match[0].length === 0) {
          re.lastIndex++;
          continue;
        }
        if (match.index > last) {
          next.push(seg.slice(last, match.index));
        }
        next.push(match[0]);
        last = match.index + match[0].length;
      }
      if (last < seg.length) {
        next.push(seg.slice(last));
      }
    }
    segments = next;
  }
  return segments;
}

interface SpecialTrieNode {
  children: Map<string, SpecialTrieNode>;
  tokenId?: number;
}

function insertTrie(root: SpecialTrieNode, token: string, id: number): void {
  let node = root;
  for (let i = 0; i < token.length; i++) {
    const ch = token[i];
    let next = node.children.get(ch);
    if (!next) {
      next = { children: new Map() };
      node.children.set(ch, next);
    }
    node = next;
  }
  node.tokenId = id;
}

export type HyMt3ChatTemplateKind = '1.8b' | '30b-a3b';

export interface SerializedHyMt3Tokenizer {
  version: 1;
  preTokenizer: string;
  tokens: string[];
  tokenTypes: number[];
  merges: string[];
  bosTokenId: number;
  eosTokenId: number;
  padTokenId?: number;
  stopTokenIds: number[];
  chatTemplate?: string;
  arch: 'hunyuan-dense' | 'hunyuan-moe';
}

export interface HyMt3PromptTokens {
  prefixIds: Int32Array;
  suffixIds: Int32Array;
  sourceIds: Int32Array;
  templateKind: HyMt3ChatTemplateKind;
}

const KNOWN_SPECIAL_TOKEN_PATTERNS = [
  '<｜hy_begin▁of▁sentence｜>',
  '<｜hy_end▁of▁sentence｜>',
  '<｜hy_▁pad▁｜>',
  '<｜hy_User｜>',
  '<｜hy_Assistant｜>',
  '<｜hy_place▁holder▁no▁2｜>',
  '<｜hy_place▁holder▁no▁3｜>',
  '<｜hy_place▁holder▁no▁8｜>',
  '<｜reasoning_mode｜>',
  '<think>',
  '</think>',
  '<|startoftext|>',
  '<|endoftext|>',
  '<|bos|>',
  '<|eos|>',
  '<|pad|>',
  '<|extra_0|>',
  '<|extra_4|>',
  '<eos:6124c78e>',
];

export class HyMt3Tokenizer {
  readonly vocabSize: number;
  readonly tokens: string[];
  readonly tokenTypes: number[];
  readonly preTokenizer: string;
  readonly bosTokenId: number;
  readonly eosTokenId: number;
  readonly padTokenId?: number;
  readonly stopTokenIds: number[];
  readonly stopTokenIdSet: Set<number>;
  readonly chatTemplate?: string;
  readonly arch: 'hunyuan-dense' | 'hunyuan-moe';
  readonly templateKind: HyMt3ChatTemplateKind;

  private readonly tokenToId = new Map<string, number>();
  private readonly mergeRanks = new Map<string, number>();
  private readonly specialTrie: SpecialTrieNode = { children: new Map() };
  private readonly specialIds = new Set<number>();
  private readonly bpeCache = new Map<string, number[]>();
  private readonly regexes: readonly RegExp[];
  private readonly prefixCache = new Map<string, Int32Array>();
  private readonly customPrefixCache = new Map<string, Int32Array>();
  private readonly shortlistIndex: VocabShortlistIndex;
  private readonly roleSuffixIds: Int32Array;
  private readonly templatePrefix: string;
  private readonly templateSuffix: string;

  constructor(data: SerializedHyMt3Tokenizer) {
    this.tokens = data.tokens;
    this.tokenTypes = data.tokenTypes;
    this.vocabSize = data.tokens.length;
    this.preTokenizer = data.preTokenizer;
    this.bosTokenId = data.bosTokenId;
    this.eosTokenId = data.eosTokenId;
    this.padTokenId = data.padTokenId;
    this.stopTokenIds = [...new Set(data.stopTokenIds)];
    this.stopTokenIdSet = new Set(this.stopTokenIds);
    this.chatTemplate = data.chatTemplate;
    this.arch = data.arch;

    for (let i = 0; i < data.tokens.length; i++) {
      const tok = data.tokens[i];
      if (!this.tokenToId.has(tok)) {
        this.tokenToId.set(tok, i);
      }
      const ttype = data.tokenTypes[i] ?? 1;
      if (ttype === 3 || ttype === 4) {
        this.specialIds.add(i);
        insertTrie(this.specialTrie, tok, i);
      }
    }

    for (const pat of KNOWN_SPECIAL_TOKEN_PATTERNS) {
      const id = this.tokenToId.get(pat);
      if (id !== undefined && !this.specialIds.has(id)) {
        this.specialIds.add(id);
        insertTrie(this.specialTrie, pat, id);
      }
    }

    // Also register any `<think:...>` / `</think:...>` / `<eos:...>` special tokens
    for (let i = 0; i < data.tokens.length; i++) {
      const tok = data.tokens[i];
      if (
        (tok.startsWith('<｜') && tok.endsWith('｜>')) ||
        (tok.startsWith('<|') && tok.endsWith('|>')) ||
        /^<\/?think(?::[0-9a-f]+)?>/.test(tok) ||
        /^<eos:[0-9a-f]+>$/.test(tok)
      ) {
        if (!this.specialIds.has(i)) {
          this.specialIds.add(i);
          insertTrie(this.specialTrie, tok, i);
        }
      }
    }

    for (let i = 0; i < data.merges.length; i++) {
      this.mergeRanks.set(data.merges[i], i);
    }

    if (this.preTokenizer === 'hunyuan-dense') {
      this.regexes = PRE_TOKENIZER_HUNYUAN_DENSE;
    } else if (this.preTokenizer === 'hunyuan') {
      this.regexes = PRE_TOKENIZER_HUNYUAN_MOE;
    } else {
      this.regexes = PRE_TOKENIZER_GPT2;
    }

    this.templateKind = this.detectTemplateKind();
    const { prefix, suffix } = this.buildTemplateAffixes(this.templateKind);
    this.templatePrefix = prefix;
    this.templateSuffix = suffix;
    this.roleSuffixIds = this.encode(suffix, { parseSpecial: true });

    const extraBaseIds = [this.bosTokenId, this.eosTokenId, ...this.stopTokenIds, ...this.specialIds];
    if (this.padTokenId !== undefined) extraBaseIds.push(this.padTokenId);
    this.shortlistIndex = buildVocabShortlistIndex(
      this.vocabSize,
      id => this.decodeTokenForClassification(id),
      this.tokenTypes,
      extraBaseIds
    );
  }

  static fromGgufMetadata(
    kv: Record<string, unknown>,
    config: HyMt3ArchitectureConfig
  ): HyMt3Tokenizer {
    const rawTokens = kv['tokenizer.ggml.tokens'];
    if (!Array.isArray(rawTokens) || rawTokens.length === 0) {
      throw new Error('GGUF metadata missing tokenizer.ggml.tokens');
    }
    const tokens = rawTokens.map(t => String(t));
    const rawTypes = kv['tokenizer.ggml.token_type'];
    const tokenTypes = Array.isArray(rawTypes)
      ? rawTypes.map(t => Number(t))
      : new Array<number>(tokens.length).fill(1);
    const rawMerges = kv['tokenizer.ggml.merges'];
    const merges = Array.isArray(rawMerges) ? rawMerges.map(m => String(m)) : [];
    const preTokenizer = typeof kv['tokenizer.ggml.pre'] === 'string'
      ? kv['tokenizer.ggml.pre']
      : config.arch === 'hunyuan-moe'
        ? 'hunyuan'
        : 'hunyuan-dense';

    return new HyMt3Tokenizer({
      version: 1,
      preTokenizer,
      tokens,
      tokenTypes,
      merges,
      bosTokenId: config.bosTokenId,
      eosTokenId: config.eosTokenId,
      padTokenId: config.padTokenId,
      stopTokenIds: config.stopTokenIds,
      chatTemplate: config.chatTemplate,
      arch: config.arch,
    });
  }

  toJSON(): SerializedHyMt3Tokenizer {
    return {
      version: 1,
      preTokenizer: this.preTokenizer,
      tokens: this.tokens,
      tokenTypes: this.tokenTypes,
      merges: [...this.mergeRanks.keys()],
      bosTokenId: this.bosTokenId,
      eosTokenId: this.eosTokenId,
      padTokenId: this.padTokenId,
      stopTokenIds: this.stopTokenIds,
      chatTemplate: this.chatTemplate,
      arch: this.arch,
    };
  }

  private detectTemplateKind(): HyMt3ChatTemplateKind {
    const tpl = this.chatTemplate ?? '';
    if (
      tpl.includes('reasoning_mode') ||
      tpl.includes('reasoning_effort') ||
      tpl.includes('HYTK') ||
      this.arch === 'hunyuan-moe'
    ) {
      return '30b-a3b';
    }
    return '1.8b';
  }

  private buildTemplateAffixes(kind: HyMt3ChatTemplateKind): { prefix: string; suffix: string } {
    if (kind === '30b-a3b') {
      const tpl = this.chatTemplate ?? '';
      const hytkMatch = tpl.match(/set\s+HYTK\s*=\s*['"]([^'"]*)['"]/);
      let hytk = hytkMatch ? hytkMatch[1] : '';
      if (!hytk) {
        const inlineMatch = tpl.match(/<think:([0-9a-f]+)>/);
        if (inlineMatch) hytk = inlineMatch[1];
      }
      if (!hytk && !this.tokenToId.has('<think>')) {
        for (const tok of this.tokens) {
          const m = tok.match(/^<think:([0-9a-f]+)>$/);
          if (m) {
            hytk = m[1];
            break;
          }
        }
      }
      const thinkBegin = hytk ? `<think:${hytk}>` : '<think>';
      const thinkEnd = hytk ? `</think:${hytk}>` : '</think>';
      const bos = '<｜hy_begin▁of▁sentence｜>';
      const reasoning = '<｜reasoning_mode｜>';
      const user = '<｜hy_User｜>';
      const assistant = '<｜hy_Assistant｜>';
      return {
        prefix: `${bos}${reasoning}reasoning_effort:no_think${user}`,
        suffix: `${assistant}${thinkBegin}${thinkEnd}`,
      };
    }
    return {
      prefix: '<｜hy_begin▁of▁sentence｜><｜hy_User｜>',
      suffix: '<｜hy_Assistant｜>',
    };
  }

  private bpePiece(piece: string): number[] {
    const cached = this.bpeCache.get(piece);
    if (cached !== undefined) return cached;

    const bytes = TEXT_ENCODER.encode(piece);
    const gpt2Str = bytesToGpt2String(bytes);
    const wholeId = this.tokenToId.get(gpt2Str);
    if (wholeId !== undefined && !this.specialIds.has(wholeId)) {
      const out = [wholeId];
      if (this.bpeCache.size < 32768) this.bpeCache.set(piece, out);
      return out;
    }

    let word: string[] = Array.from(gpt2Str);
    if (word.length > 1) {
      while (word.length > 1) {
        let bestRank = Infinity;
        let bestIdx = -1;
        for (let i = 0; i < word.length - 1; i++) {
          const rank = this.mergeRanks.get(`${word[i]} ${word[i + 1]}`);
          if (rank !== undefined && rank < bestRank) {
            bestRank = rank;
            bestIdx = i;
          }
        }
        if (bestIdx === -1) break;
        const merged = word[bestIdx] + word[bestIdx + 1];
        const next: string[] = [];
        let i = 0;
        while (i < word.length) {
          if (i < word.length - 1 && word[i] === word[bestIdx] && word[i + 1] === word[bestIdx + 1]) {
            next.push(merged);
            i += 2;
          } else {
            next.push(word[i]);
            i += 1;
          }
        }
        word = next;
      }
    }

    const ids: number[] = [];
    for (let i = 0; i < word.length; i++) {
      const id = this.tokenToId.get(word[i]);
      if (id !== undefined) {
        ids.push(id);
      } else {
        // Byte-level fallback per character
        const subBytes = gpt2StringToBytes(word[i]) ?? TEXT_ENCODER.encode(word[i]);
        for (let j = 0; j < subBytes.length; j++) {
          const bId = this.tokenToId.get(BYTE_TO_UNICODE[subBytes[j]]);
          if (bId !== undefined) ids.push(bId);
        }
      }
    }
    if (this.bpeCache.size < 32768) this.bpeCache.set(piece, ids);
    return ids;
  }

  private encodeNormalSegment(text: string, out: number[]): void {
    if (!text) return;
    const pieces = splitByRegexSequence(text, this.regexes);
    for (let i = 0; i < pieces.length; i++) {
      const ids = this.bpePiece(pieces[i]);
      for (let j = 0; j < ids.length; j++) out.push(ids[j]);
    }
  }

  encode(text: string, options: { parseSpecial?: boolean } = {}): Int32Array {
    if (!text) return new Int32Array(0);
    const parseSpecial = options.parseSpecial ?? true;
    const out: number[] = [];

    if (!parseSpecial) {
      this.encodeNormalSegment(text, out);
      return Int32Array.from(out);
    }

    let pos = 0;
    let plainStart = 0;
    while (pos < text.length) {
      let node: SpecialTrieNode | undefined = this.specialTrie;
      let matchId: number | undefined;
      let matchEnd = pos;
      let cur = pos;
      while (cur < text.length && node) {
        node = node.children.get(text[cur]);
        if (!node) break;
        cur++;
        if (node.tokenId !== undefined) {
          matchId = node.tokenId;
          matchEnd = cur;
        }
      }
      if (matchId !== undefined) {
        if (pos > plainStart) {
          this.encodeNormalSegment(text.slice(plainStart, pos), out);
        }
        out.push(matchId);
        pos = matchEnd;
        plainStart = matchEnd;
      } else {
        pos++;
      }
    }
    if (plainStart < text.length) {
      this.encodeNormalSegment(text.slice(plainStart), out);
    }
    return Int32Array.from(out);
  }

  encodePlain(text: string): Int32Array {
    return this.encode(text, { parseSpecial: false });
  }

  private decodeTokenForClassification(id: number): string | null {
    const tok = this.tokens[id];
    if (!tok) return null;
    if (this.specialIds.has(id)) return null;
    const raw = gpt2StringToBytes(tok);
    if (!raw) return tok;
    try {
      return STRICT_UTF8_DECODER.decode(raw);
    } catch {
      return null;
    }
  }

  decode(ids: ArrayLike<number>, options: { skipSpecialTokens?: boolean } = {}): string {
    const skipSpecial = options.skipSpecialTokens ?? true;
    const byteChunks: number[] = [];
    const textParts: string[] = [];

    const flushBytes = () => {
      if (byteChunks.length > 0) {
        textParts.push(TEXT_DECODER.decode(Uint8Array.from(byteChunks)));
        byteChunks.length = 0;
      }
    };

    for (let i = 0; i < ids.length; i++) {
      const id = Number(ids[i]);
      if (id < 0 || id >= this.vocabSize) continue;
      if (skipSpecial && (this.specialIds.has(id) || this.stopTokenIdSet.has(id))) {
        continue;
      }
      const tok = this.tokens[id];
      if (!tok) continue;
      if (this.specialIds.has(id)) {
        flushBytes();
        textParts.push(tok);
        continue;
      }
      const raw = gpt2StringToBytes(tok);
      if (raw) {
        for (let j = 0; j < raw.length; j++) byteChunks.push(raw[j]);
      } else {
        flushBytes();
        textParts.push(tok);
      }
    }
    flushBytes();
    let result = textParts.join('');
    if (skipSpecial) {
      result = result
        .replace(/<think(?::[0-9a-f]+)?\s*>\s*<\/think(?::[0-9a-f]+)?\s*>\s*/gi, '')
        .replace(/^\s*<\/think(?::[0-9a-f]+)?\s*>\s*/i, '');
    }
    return result;
  }

  private getCachedCustomPrefix(prefixText: string): Int32Array {
    let ids = this.customPrefixCache.get(prefixText);
    if (ids) return ids;
    ids = this.encode(prefixText, { parseSpecial: true });
    if (this.customPrefixCache.size >= 256) {
      const oldest = this.customPrefixCache.keys().next().value;
      if (oldest !== undefined) this.customPrefixCache.delete(oldest);
    }
    this.customPrefixCache.set(prefixText, ids);
    return ids;
  }

  encodeTranslationPrompt(
    fromLang: string,
    toLang: string,
    sourceText: string,
    preEncodedSourceIds?: Int32Array,
    options?: { glossary?: HyMt3GlossaryInput; context?: string }
  ): HyMt3PromptTokens {
    const glossaryPairs = normalizeGlossaryPairs(options?.glossary);
    const contextText = typeof options?.context === 'string' ? options.context.trim() : '';
    const hasCustomPrompt = glossaryPairs.length > 0 || contextText.length > 0;

    let prefixIds: Int32Array;
    if (!hasCustomPrompt) {
      const pairKey = `${fromLang}\0${toLang}`;
      const fastPrefix = this.pairPrefixCache.get(pairKey);
      if (fastPrefix) {
        prefixIds = fastPrefix;
      } else {
        const { instruction, useChinesePrompt, targetEntry } = buildHyMt3PromptParts(fromLang, toLang);
        const cacheKey = `${useChinesePrompt ? 'zh' : 'en'}:${targetEntry.code}`;
        let cached = this.prefixCache.get(cacheKey);
        if (!cached) {
          cached = this.encode(`${this.templatePrefix}${instruction}`, { parseSpecial: true });
          this.prefixCache.set(cacheKey, cached);
        }
        prefixIds = cached;
        this.pairPrefixCache.set(pairKey, prefixIds);
      }
    } else {
      const { instruction } = buildHyMt3PromptParts(fromLang, toLang, {
        glossary: options?.glossary,
        context: contextText,
      });
      prefixIds = this.getCachedCustomPrefix(`${this.templatePrefix}${instruction}`);
    }

    const sourceIds = preEncodedSourceIds ?? this.encodePlain(sourceText);
    const suffixIds = new Int32Array(sourceIds.length + this.roleSuffixIds.length);
    suffixIds.set(sourceIds, 0);
    suffixIds.set(this.roleSuffixIds, sourceIds.length);
    return {
      prefixIds,
      suffixIds,
      sourceIds,
      templateKind: this.templateKind,
    };
  }

  encodeChatPrompt(messages: HyMt3ChatMessage[]): {
    prefixKey: string;
    prefixIds: Int32Array;
    suffixIds: Int32Array;
    userIds: Int32Array;
    promptTokens: number;
  } {
    const systemParts: string[] = [];
    const turns: Array<{ role: 'user' | 'assistant'; content: string }> = [];
    for (const msg of messages) {
      if (!msg || typeof msg.content !== 'string') continue;
      if (msg.role === 'system' || msg.role === 'developer') {
        const trimmed = msg.content.trim();
        if (trimmed) systemParts.push(trimmed);
      } else if (msg.role === 'user' || msg.role === 'assistant') {
        turns.push({ role: msg.role, content: msg.content });
      }
    }

    const systemText = systemParts.join('\n\n');
    const lastUserIdx = (() => {
      for (let i = turns.length - 1; i >= 0; i--) {
        if (turns[i].role === 'user') return i;
      }
      return -1;
    })();
    const lastUserContent = lastUserIdx >= 0 ? turns[lastUserIdx].content : '';

    let prefixStr = this.templatePrefix;
    let userBody = lastUserContent;

    if (turns.length <= 1) {
      if (systemText) {
        prefixStr = `${this.templatePrefix}${systemText}\n\n`;
      } else {
        const headerMatch = lastUserContent.match(/^([^\n]{4,240}[:：]\s*\n+)([\s\S]+)$/);
        if (headerMatch) {
          prefixStr = `${this.templatePrefix}${headerMatch[1]}`;
          userBody = headerMatch[2];
        }
      }
    } else {
      const prefixChunks: string[] = [this.templatePrefix];
      if (systemText) prefixChunks.push(`${systemText}\n\n`);
      const turnEnd = this.tokenToId.has('<｜hy_place▁holder▁no▁2｜>')
        ? '<｜hy_place▁holder▁no▁2｜>'
        : (this.tokens[this.eosTokenId] ?? '');
      const userTag = '<｜hy_User｜>';
      const limit = lastUserIdx >= 0 ? lastUserIdx : turns.length;
      for (let i = 0; i < limit; i++) {
        const turn = turns[i];
        if (turn.role === 'user') {
          prefixChunks.push(turn.content, this.templateSuffix);
        } else {
          prefixChunks.push(turn.content, turnEnd, userTag);
        }
      }
      if (lastUserIdx < 0 && turns.length > 0 && turns[turns.length - 1].role === 'assistant') {
        userBody = '';
      }
      prefixStr = prefixChunks.join('');
    }

    const prefixIds = this.getCachedCustomPrefix(prefixStr);
    const userIds = this.encodePlain(userBody);
    const suffixIds = new Int32Array(userIds.length + this.roleSuffixIds.length);
    suffixIds.set(userIds, 0);
    suffixIds.set(this.roleSuffixIds, userIds.length);

    return {
      prefixKey: prefixStr,
      prefixIds,
      suffixIds,
      userIds,
      promptTokens: prefixIds.length + suffixIds.length,
    };
  }

  private readonly lexPairCache = new Map<string, Promise<LoadedLexPair | null>>();
  private readonly loadedLexPairs = new Map<string, LoadedLexPair | null>();
  private readonly pairPrefixCache = new Map<string, Int32Array>();
  private readonly invariantHeadCache = new Map<string, Int32Array>();
  private readonly prioritizedBaseCache = new WeakMap<Int32Array, Map<string, Int32Array>>();
  private seenScratch: Uint8Array | null = null;
  private zhCharToMultiHan: Map<string, Int32Array> | null = null;

  private getInvariantShortlistHead(
    toLang: string,
    cjkMode: HyMt3ShortlistMode,
    options?: number | TargetShortlistOptions
  ): { key: string; head: Int32Array } | null {
    const entry = resolveHyMt3Language(toLang);
    if (!entry || entry.script === 'other') return null;
    const isCjk = entry.script === 'zh' || entry.script === 'jpan' || entry.script === 'hang';
    const key = isCjk ? `${entry.script}:${cjkMode}` : entry.code;
    const cached = this.invariantHeadCache.get(key);
    if (cached) return { key, head: cached };

    const staticBase = buildTargetShortlist(this.shortlistIndex, toLang, undefined, options);
    if (!staticBase || staticBase.length <= 2048) return null;
    const priorityLimit = 2048;
    const headLimit = staticBase.length > 8192 ? ((staticBase.length - 256) & ~255) : priorityLimit;

    // Restrict invariant head elements strictly to staticBase so every member is guaranteed present in any superset shortlist.
    const seen = (this.seenScratch && this.seenScratch.length >= this.vocabSize)
      ? this.seenScratch
      : (this.seenScratch = new Uint8Array(this.vocabSize));
    seen.fill(0);
    for (let i = 0; i < staticBase.length; i++) seen[staticBase[i]] = 1;

    const headArr: number[] = [];
    const pushed = new Uint8Array(this.vocabSize);
    const pushId = (id: number, limit: number) => {
      if (id < 0 || id >= this.vocabSize || seen[id] === 0 || pushed[id] !== 0 || headArr.length >= limit) return;
      pushed[id] = 1;
      headArr.push(id);
    };

    const cjk = this.shortlistIndex.cjkTieredTokens?.get(entry.script);
    if (isCjk && cjk) {
      pushId(this.eosTokenId, priorityLimit);
      for (let i = 0; i < this.stopTokenIds.length; i++) pushId(this.stopTokenIds[i], priorityLimit);
      const baseTokens = this.shortlistIndex.tightBaseIds ?? this.shortlistIndex.baseIds;
      for (let i = 0; i < baseTokens.length && headArr.length < 256; i++) pushId(baseTokens[i], priorityLimit);
      if (entry.script === 'jpan') {
        for (let i = 0; i < cjk.pureScript.length && headArr.length < 640; i++) pushId(cjk.pureScript[i], priorityLimit);
      } else if (entry.script === 'hang') {
        for (let i = 0; i < cjk.pureScript.length && headArr.length < 1300; i++) pushId(cjk.pureScript[i], priorityLimit);
      }
      // Merge priority + multiHan in ascending BPE ID (merge frequency order) up to 2048.
      let ip = 0;
      let im = 0;
      while ((ip < cjk.priority.length || im < cjk.multiHan.length) && headArr.length < priorityLimit) {
        const vp = ip < cjk.priority.length ? cjk.priority[ip] : 0x7fffffff;
        const vm = im < cjk.multiHan.length ? cjk.multiHan[im] : 0x7fffffff;
        if (vp <= vm) {
          pushId(vp, priorityLimit);
          ip++;
        } else {
          pushId(vm, priorityLimit);
          im++;
        }
      }
    }
    for (let i = 0; i < staticBase.length && headArr.length < priorityLimit; i++) {
      pushId(staticBase[i], priorityLimit);
    }
    headArr.sort((a, b) => a - b);
    // For large shortlists (>8192), extend invariant head deterministically up to (len - 256) & ~255 for prefix-split LRU hits.
    if (headLimit > priorityLimit) {
      for (let i = 0; i < staticBase.length && headArr.length < headLimit; i++) {
        pushId(staticBase[i], headLimit);
      }
    }
    const built = Int32Array.from(headArr);
    this.invariantHeadCache.set(key, built);
    return { key, head: built };
  }

  private applyInvariantShortlistHead(
    toLang: string,
    cjkMode: HyMt3ShortlistMode,
    raw: Int32Array | null,
    options?: number | TargetShortlistOptions
  ): Int32Array | null {
    if (!raw || raw.length <= 2048) return raw;
    const headInfo = this.getInvariantShortlistHead(toLang, cjkMode, options);
    if (!headInfo || raw.length <= headInfo.head.length) return raw;

    // Preserve === reference identity when buildTargetShortlist returned an unextended cached base Int32Array.
    const entry = resolveHyMt3Language(toLang);
    const cacheKey = entry ? `${entry.code}:${cjkMode}:${raw.length}` : `${toLang}:${cjkMode}:${raw.length}`;
    let byKey = this.prioritizedBaseCache.get(raw);
    const hit = byKey?.get(cacheKey);
    if (hit) return hit;

    const seen = (this.seenScratch && this.seenScratch.length >= this.vocabSize)
      ? this.seenScratch
      : (this.seenScratch = new Uint8Array(this.vocabSize));
    seen.fill(0);

    const out = new Int32Array(raw.length);
    const head = headInfo.head;
    let pos = 0;
    for (let i = 0; i < head.length; i++) {
      const id = head[i];
      out[pos++] = id;
      seen[id] = 1;
    }
    for (let i = 0; i < raw.length; i++) {
      const id = raw[i];
      if (seen[id] !== 0) continue;
      seen[id] = 1;
      out[pos++] = id;
    }
    const finalOut = pos === out.length ? out : out.subarray(0, pos);
    if (!byKey) {
      byKey = new Map<string, Int32Array>();
      this.prioritizedBaseCache.set(raw, byKey);
    }
    byKey.set(cacheKey, finalOut);
    return finalOut;
  }

  buildShortlist(
    toLang: string,
    sourceIds?: ArrayLike<number>,
    options?: number | TargetShortlistOptions
  ): Int32Array | null {
    const raw = buildTargetShortlist(this.shortlistIndex, toLang, sourceIds, options);
    const mode: HyMt3ShortlistMode =
      typeof options === 'object' && options?.cjkMode ? options.cjkMode : 'safe';
    return this.applyInvariantShortlistHead(toLang, mode, raw, options);
  }

  private getZhCharToMultiHanMap(): Map<string, Int32Array> {
    if (this.zhCharToMultiHan) return this.zhCharToMultiHan;
    const raw = new Map<string, number[]>();
    const multi = this.shortlistIndex.cjkTieredTokens?.get('zh')?.multiHan;
    if (multi) {
      for (let i = 0; i < multi.length; i++) {
        const id = multi[i];
        const txt = this.decode([id], { skipSpecialTokens: false });
        for (const ch of txt) {
          let arr = raw.get(ch);
          if (!arr) {
            arr = [];
            raw.set(ch, arr);
          }
          arr.push(id);
        }
      }
    }
    const packed = new Map<string, Int32Array>();
    for (const [ch, arr] of raw) {
      packed.set(ch, Int32Array.from(arr));
    }
    this.zhCharToMultiHan = packed;
    return packed;
  }

  async preloadLexBridge(
    fromLang: string,
    toLang: string,
    searchDirs?: readonly string[]
  ): Promise<boolean> {
    const key = `${fromLang}->${toLang}`;
    const cached = this.loadedLexPairs.get(key);
    if (cached !== undefined) return cached !== null;
    let pending = this.lexPairCache.get(key);
    if (!pending) {
      pending = loadLexPairForTokenizer(this, fromLang, toLang, searchDirs).then(
        entry => {
          this.loadedLexPairs.set(key, entry);
          return entry;
        },
        () => {
          this.loadedLexPairs.set(key, null);
          return null;
        }
      );
      this.lexPairCache.set(key, pending);
    }
    return (await pending) !== null;
  }

  hasLexBridge(fromLang: string, toLang: string): boolean {
    const entry = this.loadedLexPairs.get(`${fromLang}->${toLang}`);
    return entry !== undefined && entry !== null;
  }

  buildDynamicShortlist(params: {
    fromLang?: string;
    toLang: string;
    sourceTexts?: readonly string[];
    sourceIds?: ArrayLike<number>;
    draftTexts?: ReadonlyArray<string | null | undefined>;
    shortlistMode?: HyMt3ShortlistMode;
    cjkCap?: number;
    lexTopK?: number;
    maxFraction?: number;
  }): Int32Array | null {
    const { fromLang, toLang, sourceTexts, sourceIds, draftTexts, shortlistMode, cjkCap, lexTopK = 50, maxFraction } = params;
    const lexEntry = fromLang ? this.loadedLexPairs.get(`${fromLang}->${toLang}`) ?? null : null;
    let hasDraft = false;
    if (draftTexts) {
      for (let i = 0; i < draftTexts.length; i++) {
        if (draftTexts[i]) {
          hasDraft = true;
          break;
        }
      }
    }

    const envRaw = process.env.MTRAN_LLM_CJK_SHORTLIST?.trim().toLowerCase();
    const targetEntry = resolveHyMt3Language(toLang);
    const resolvedMode: HyMt3ShortlistMode =
      shortlistMode ??
      (envRaw === 'safe' || envRaw === 'tight' || envRaw === 'lexical'
        ? envRaw
        : targetEntry?.script === 'hang' && lexEntry !== null
          ? 'lexical'
          : 'safe');

    const extraIds: number[] = [];
    const expandChars = new Set<string>();
    if (lexEntry && sourceTexts && sourceTexts.length > 0) {
      lexEntry.collectTargetIds(sourceTexts, extraIds, lexTopK, resolvedMode === 'lexical' ? expandChars : undefined);
    }
    if (sourceTexts && sourceTexts.length > 0 && resolvedMode !== 'safe') {
      const stop = new Set(['the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can', 'had', 'her', 'was', 'one', 'our', 'out', 'has', 'his', 'how', 'man', 'new', 'now', 'old', 'see', 'two', 'way', 'who', 'did', 'its', 'let', 'put', 'say', 'she', 'too', 'use', 'with', 'that', 'this', 'from', 'they', 'have', 'were', 'been', 'will', 'what', 'when', 'make', 'like', 'time', 'just', 'know', 'take', 'into', 'year', 'your', 'good', 'some', 'them', 'than', 'then', 'look', 'only', 'come', 'over', 'also']);
      for (let i = 0; i < sourceTexts.length; i++) {
        const matches = sourceTexts[i].match(/[A-Za-z]{2,12}|[0-9]{1,4}/g);
        if (!matches) continue;
        for (let j = 0; j < matches.length; j++) {
          const m = matches[j];
          if (/^[a-z]+$/.test(m) && stop.has(m)) continue;
          for (const id of this.encodePlain(m)) extraIds.push(id);
          for (const id of this.encodePlain(' ' + m)) extraIds.push(id);
        }
      }
    }
    if (draftTexts && hasDraft) {
      const seenChars = new Set<string>();
      for (let i = 0; i < draftTexts.length; i++) {
        const d = draftTexts[i];
        if (!d) continue;
        const draftIds = this.encodePlain(d);
        for (let j = 0; j < draftIds.length; j++) extraIds.push(draftIds[j]);
        const dChars = Array.from(d);
        if (resolvedMode !== 'safe') {
          for (let s = 0; s < dChars.length; s++) {
            for (let len = 2; len <= 4 && s + len <= dChars.length; len++) {
              const id = this.tokenToId.get(bytesToGpt2String(TEXT_ENCODER.encode(dChars.slice(s, s + len).join(''))));
              if (id !== undefined) extraIds.push(id);
            }
          }
        }
        for (const ch of dChars) {
          if (ch.codePointAt(0)! >= 0x4e00 && resolvedMode === 'lexical') {
            expandChars.add(ch);
          }
          if (seenChars.has(ch)) continue;
          seenChars.add(ch);
          const cids = this.encodePlain(ch);
          for (let j = 0; j < cids.length; j++) extraIds.push(cids[j]);
        }
      }
    }
    if (resolvedMode === 'lexical' && targetEntry?.script === 'hang') {
      // Ensure Korean lexical shortlist retains common digits/subwords + top Hanja/CJK chars (~5.4k total, zero chrF++ loss).
      const tightBase = this.shortlistIndex.tightBaseIds;
      if (tightBase) {
        for (let i = 0; i < tightBase.length; i++) extraIds.push(tightBase[i]);
      }
      const koPrio = this.shortlistIndex.cjkTieredTokens?.get('hang')?.priority;
      if (koPrio) {
        const lim = Math.min(1500, koPrio.length);
        for (let i = 0; i < lim; i++) extraIds.push(koPrio[i]);
      }
    } else if (resolvedMode === 'lexical' && targetEntry?.script === 'zh' && expandChars.size > 0 && this.vocabSize > 1000) {
      const charMap = this.getZhCharToMultiHanMap();
      for (const ch of expandChars) {
        const multiList = charMap.get(ch);
        if (!multiList) continue;
        const lim = Math.min(80, multiList.length);
        for (let i = 0; i < lim; i++) extraIds.push(multiList[i]);
      }
    }

    const baseOpts: TargetShortlistOptions = {
      cjkMode: resolvedMode,
      ...(maxFraction !== undefined ? { maxFraction } : {}),
      ...(cjkCap !== undefined ? { cjkCap } : {}),
    };
    const raw = buildTargetShortlist(this.shortlistIndex, toLang, sourceIds, {
      ...baseOpts,
      ...(extraIds.length > 0 ? { extraTargetIds: extraIds } : {}),
    });
    return this.applyInvariantShortlistHead(toLang, resolvedMode, raw, baseOpts);
  }
}

interface LoadedLexPair {
  collectTargetIds(
    sourceTexts: readonly string[],
    out: number[],
    topK: number,
    expandChars?: Set<string>
  ): void;
  close(): void;
}

function extractSpPiecesFromBytes(bytes: Uint8Array): string[] {
  const reader = protobuf.Reader.create(bytes);
  const pieces: string[] = [];
  while (reader.pos < reader.len) {
    const tag = reader.uint32();
    if (tag !== 10) {
      reader.skipType(tag & 7);
      continue;
    }
    const piece = protobuf.Reader.create(reader.bytes());
    let text = '';
    while (piece.pos < piece.len) {
      const p = piece.uint32();
      if (p === 10) text = piece.string();
      else piece.skipType(p & 7);
    }
    pieces.push(text);
  }
  return pieces;
}

function getBergamotSearchDirs(extraDirs?: readonly string[]): string[] {
  const dirs: string[] = [];
  const push = (d?: string) => {
    if (!d) return;
    const trimmed = d.trim();
    if (trimmed && !dirs.includes(trimmed)) dirs.push(trimmed);
  };
  if (extraDirs) {
    for (const d of extraDirs) push(d);
  }
  push(process.env.MTRAN_BERGAMOT_MODEL_DIR);
  push(process.env.MT_MODEL_DIR);
  push(path.resolve('.tmp', 'bergamot-models'));
  push(path.resolve('models'));
  return dirs;
}

function getLangCodeAliases(code: string): string[] {
  const out = [code];
  const entry = resolveHyMt3Language(code);
  if (entry) {
    if (!out.includes(entry.code)) out.push(entry.code);
    if (!out.includes(entry.hyMt3Code)) out.push(entry.hyMt3Code);
  }
  if (code === 'zh') out.push('zh-Hans');
  if (code === 'zh-Hans') out.push('zh');
  if (code === 'zh-TW' || code === 'zh-TR') out.push('zh-Hant');
  return out;
}

function findBergamotPairFiles(
  fromAliases: readonly string[],
  toAliases: readonly string[],
  dirs: readonly string[]
): { lexPath: string; srcPath: string; trgPath: string } | null {
  for (const base of dirs) {
    for (const f of fromAliases) {
      for (const t of toAliases) {
        const pairDir = path.join(base, `${f}_${t}`);
        if (!existsSync(pairDir)) continue;
        let files: string[];
        try {
          files = readdirSync(pairDir);
        } catch {
          continue;
        }
        const lexFile = files.find(n => n.startsWith('lex.') && n.endsWith('.bin'));
        const srcFile =
          files.find(n => n.startsWith('srcvocab.') && n.endsWith('.spm')) ??
          files.find(n => n.startsWith('vocab.') && n.endsWith('.spm'));
        const trgFile =
          files.find(n => n.startsWith('trgvocab.') && n.endsWith('.spm')) ??
          files.find(n => n.startsWith('vocab.') && n.endsWith('.spm'));
        if (lexFile && srcFile && trgFile) {
          return {
            lexPath: path.join(pairDir, lexFile),
            srcPath: path.join(pairDir, srcFile),
            trgPath: path.join(pairDir, trgFile),
          };
        }
      }
    }
  }
  return null;
}

function mapPiecesToHyIds(tokenizer: HyMt3Tokenizer, pieces: readonly string[]): Int32Array[] {
  const mapped: Int32Array[] = new Array(pieces.length);
  for (let i = 0; i < pieces.length; i++) {
    const spaced = pieces[i].replace(/\u2581/g, ' ');
    const trimmed = spaced.trim();
    const ids = new Set<number>();
    if (trimmed) {
      for (const id of tokenizer.encodePlain(trimmed)) ids.add(id);
      for (const ch of trimmed) {
        for (const cid of tokenizer.encodePlain(ch)) ids.add(cid);
      }
    }
    if (spaced && spaced !== trimmed) {
      for (const id of tokenizer.encodePlain(spaced)) ids.add(id);
    }
    mapped[i] = Int32Array.from(ids);
  }
  return mapped;
}

async function loadLexPairForTokenizer(
  tokenizer: HyMt3Tokenizer,
  fromLang: string,
  toLang: string,
  extraDirs?: readonly string[]
): Promise<LoadedLexPair | null> {
  const dirs = getBergamotSearchDirs(extraDirs);
  const fromAliases = getLangCodeAliases(fromLang);
  const toAliases = getLangCodeAliases(toLang);

  const direct = findBergamotPairFiles(fromAliases, toAliases, dirs);
  if (direct) {
    const srcPieces = extractSpPiecesFromBytes(readFileSync(direct.srcPath));
    const trgPieces = extractSpPiecesFromBytes(readFileSync(direct.trgPath));
    const lex = parseLexicon(readFileSync(direct.lexPath), trgPieces.length, srcPieces.length);
    const sp = await SpTokenizer.load(direct.srcPath);
    const trgToHy = mapPiecesToHyIds(tokenizer, trgPieces);
    const topCommon = Math.min(lex.first, trgToHy.length);
    return {
      collectTargetIds(sourceTexts: readonly string[], out: number[], topK: number, expandChars?: Set<string>) {
        for (let i = 0; i < topCommon; i++) {
          const hy = trgToHy[i];
          for (let k = 0; k < hy.length; k++) out.push(hy[k]);
        }
        for (let t = 0; t < sourceTexts.length; t++) {
          const spIds = sp.encode(sourceTexts[t]);
          for (let i = 0; i < spIds.length; i++) {
            const spId = spIds[i];
            if (spId < 0 || spId >= lex.offsets.length - 1) continue;
            const start = lex.offsets[spId];
            const end = Math.min(lex.offsets[spId + 1], start + topK);
            for (let j = start; j < end; j++) {
              const tid = lex.targets[j];
              const hy = trgToHy[tid];
              if (!hy) continue;
              for (let k = 0; k < hy.length; k++) out.push(hy[k]);
              if (expandChars && j - start < 5) {
                for (const ch of trgPieces[tid]) {
                  if (ch.codePointAt(0)! >= 0x4e00) expandChars.add(ch);
                }
              }
            }
          }
        }
      },
      close() {
        sp.close();
      },
    };
  }

  const reverse = findBergamotPairFiles(toAliases, fromAliases, dirs);
  if (reverse) {
    const srcPieces = extractSpPiecesFromBytes(readFileSync(reverse.srcPath));
    const trgPieces = extractSpPiecesFromBytes(readFileSync(reverse.trgPath));
    const lex = parseLexicon(readFileSync(reverse.lexPath), trgPieces.length, srcPieces.length);
    const sp = await SpTokenizer.load(reverse.trgPath);
    const revMap: number[][] = Array.from({ length: trgPieces.length }, () => []);
    for (let x = 0; x < srcPieces.length && x < lex.offsets.length - 1; x++) {
      const s = lex.offsets[x];
      const e = Math.min(lex.offsets[x + 1], s + 16);
      for (let j = s; j < e; j++) {
        const y = lex.targets[j];
        if (y < revMap.length && revMap[y].length < 32) revMap[y].push(x);
      }
    }
    const srcToHy = mapPiecesToHyIds(tokenizer, srcPieces);
    return {
      collectTargetIds(sourceTexts: readonly string[], out: number[]) {
        for (let t = 0; t < sourceTexts.length; t++) {
          const spIds = sp.encode(sourceTexts[t]);
          for (let i = 0; i < spIds.length; i++) {
            const spId = spIds[i];
            const list = spId >= 0 && spId < revMap.length ? revMap[spId] : undefined;
            if (!list) continue;
            for (let j = 0; j < list.length; j++) {
              const hy = srcToHy[list[j]];
              if (!hy) continue;
              for (let k = 0; k < hy.length; k++) out.push(hy[k]);
            }
          }
        }
      },
      close() {
        sp.close();
      },
    };
  }

  return null;
}

function escapeHtmlText(text: string): string {
  return text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

function splitOuterWhitespace(text: string): { before: string; content: string; after: string } | null {
  const match = text.match(/^(\s*)([\s\S]*?)(\s*)$/);
  if (!match || !match[2]) return null;
  return { before: match[1], content: match[2], after: match[3] };
}

/**
 * Translate HTML while preserving tags, attributes, script/style/noscript/template blocks,
 * translate="no", and class="notranslate" regions.
 */
export async function translateHtmlPreservingStructure(
  html: string,
  translateBatch: (texts: string[]) => Promise<string[]>
): Promise<string> {
  const document = parseFragment(html, { sourceCodeLocationInfo: true });
  const nodes: Array<{
    start: number;
    end: number;
    before: string;
    content: string;
    after: string;
  }> = [];

  const visit = (node: any, blocked = false) => {
    const attrs: Array<{ name: string; value: string }> = node.attrs ?? [];
    const nextBlocked =
      blocked ||
      ['script', 'style', 'noscript', 'template'].includes(node.tagName) ||
      attrs.some(a => a.name === 'translate' && a.value.toLowerCase() === 'no') ||
      attrs.some(a => a.name === 'class' && a.value.split(/\s+/).includes('notranslate'));
    if (nextBlocked) return;
    if (node.nodeName === '#text' && typeof node.value === 'string' && node.value.trim() && node.sourceCodeLocation) {
      const split = splitOuterWhitespace(node.value);
      if (split) {
        nodes.push({
          start: node.sourceCodeLocation.startOffset,
          end: node.sourceCodeLocation.endOffset,
          ...split,
        });
      }
    }
    for (const child of node.childNodes ?? []) {
      visit(child, nextBlocked);
    }
  };
  visit(document);

  if (nodes.length === 0) return html;

  const translated = await translateBatch(nodes.map(n => n.content));
  const edits = nodes.map((n, i) => ({
    start: n.start,
    end: n.end,
    text: n.before + escapeHtmlText(translated[i]) + n.after,
  }));
  edits.sort((a, b) => b.start - a.start);
  let out = html;
  for (const edit of edits) {
    out = out.slice(0, edit.start) + edit.text + out.slice(edit.end);
  }
  return out;
}
