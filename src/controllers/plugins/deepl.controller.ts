import { Controller, Post, Body, Route, Tags, SuccessResponse, Header, Query } from 'tsoa';
import {
  assertPluginAuth,
  createLangMapper,
  normalizeLangPair,
  translatePluginBatch,
} from './common.js';
import { resolvePluginModelOptions } from './llm.controller.js';

interface DeeplTranslateRequest {
  text: string | string[];
  source_lang?: string;
  target_lang: string;
  tag_handling?: 'html' | 'xml' | 'text';
}

interface DeeplTranslation {
  detected_source_language: string;
  text: string;
}

interface DeeplTranslateResponse {
  translations: DeeplTranslation[];
}

const convertBCP47ToDeeplLang = createLangMapper(
  {
    'no': 'NB',
    'zh-Hans': 'ZH',
    'zh-CN': 'ZH-CN',
    'zh-Hant': 'ZH-TW',
    'zh-TW': 'ZH-TW',
  },
  code => code.toUpperCase()
);

@Route('deepl')
@Tags('Compatible APIs')
export class DeeplController extends Controller {
  @Post('/')
  @SuccessResponse('200', 'Success')
  public async translate(
    @Body() body: DeeplTranslateRequest,
    @Header('Authorization') authorization?: string,
    @Query('mt_model') mtModel?: unknown
  ): Promise<DeeplTranslateResponse> {
    assertPluginAuth(authorization, undefined, { authPrefixes: ['DeepL-Auth-Key ', 'Bearer '] });
    const options = resolvePluginModelOptions(mtModel);

    const textArray = Array.isArray(body.text) ? body.text : [body.text];
    const { from: sourceLang, to: targetLang } = await normalizeLangPair(body.source_lang, body.target_lang);
    const isHTML = body.tag_handling === 'html' || body.tag_handling === 'xml';
    const detectedLang = body.source_lang || convertBCP47ToDeeplLang(sourceLang);
    const results = await translatePluginBatch(sourceLang, targetLang, textArray, isHTML, options);

    return {
      translations: results.map(text => ({
        detected_source_language: detectedLang,
        text,
      })),
    };
  }
}
