import { Controller, Post, Body, Query, Route, Tags, Security, SuccessResponse } from 'tsoa';
import { createLangMapper, detectCjkOrFallback, translatePluginBatch } from './common.js';
import { resolvePluginModelOptions } from './llm.controller.js';

interface HcfyTranslateRequest {
  name?: string;
  text: string;
  destination: string[];
  source?: string;
}

interface HcfyTranslateResponse {
  text: string;
  from: string;
  to: string;
  ttsURI?: string;
  link?: string;
  phonetic?: any[];
  dict?: any[];
  result?: string[];
}

const convertHcfyLangToBCP47 = createLangMapper({
  '中文(简体)': 'zh-Hans',
  '中文(繁体)': 'zh-Hant',
  '英语': 'en',
  '日语': 'ja',
  '韩语': 'ko',
  '法语': 'fr',
  '德语': 'de',
  '西班牙语': 'es',
  '俄语': 'ru',
  '意大利语': 'it',
  '葡萄牙语': 'pt',
});

const convertBCP47ToHcfyLang = createLangMapper({
  'zh-Hans': '中文(简体)',
  'zh-CN': '中文(简体)',
  'zh-Hant': '中文(繁体)',
  'zh-TW': '中文(繁体)',
  'en': '英语',
  'ja': '日语',
  'ko': '韩语',
  'fr': '法语',
  'de': '德语',
  'es': '西班牙语',
  'ru': '俄语',
  'it': '意大利语',
  'pt': '葡萄牙语',
});

@Route('hcfy')
@Tags('Compatible APIs')
export class HcfyController extends Controller {
  @Post('/')
  @Security('api_token')
  @SuccessResponse('200', 'Success')
  public async translate(
    @Body() body: HcfyTranslateRequest,
    @Query('mt_model') mtModel?: unknown
  ): Promise<HcfyTranslateResponse> {
    const options = resolvePluginModelOptions(mtModel);
    if (!body.destination || body.destination.length === 0) {
      throw new Error('Missing destination language');
    }

    const sourceLang = body.source ? convertHcfyLangToBCP47(body.source) : 'auto';
    let targetLang = convertHcfyLangToBCP47(body.destination[0]);

    const detectedSourceLang = sourceLang === 'auto'
      ? detectCjkOrFallback(body.text, 'en')
      : sourceLang;

    if (detectedSourceLang === targetLang && body.destination.length > 1) {
      targetLang = convertHcfyLangToBCP47(body.destination[1]);
    }

    const paragraphs = body.text.split('\n');
    const activeIndices: number[] = [];
    const activeTexts: string[] = [];
    for (let i = 0; i < paragraphs.length; i++) {
      if (paragraphs[i].trim()) {
        activeIndices.push(i);
        activeTexts.push(paragraphs[i]);
      }
    }
    const results = new Array<string>(paragraphs.length).fill('');
    if (activeTexts.length > 0) {
      const translated = await translatePluginBatch(detectedSourceLang, targetLang, activeTexts, false, options);
      for (let i = 0; i < activeIndices.length; i++) {
        results[activeIndices[i]] = translated[i];
      }
    }

    return {
      text: body.text,
      from: convertBCP47ToHcfyLang(detectedSourceLang),
      to: body.destination[0],
      result: results,
    };
  }
}
