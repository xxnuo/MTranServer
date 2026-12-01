import { Controller, Post, Get, Body, Route, Tags, Security, SuccessResponse, Query } from 'tsoa';
import {
  createLangMapper,
  normalizeLangPair,
  translatePluginBatch,
  translatePluginText,
} from './common.js';
import { resolvePluginModelOptions } from './llm.controller.js';

interface GoogleTranslateRequest {
  q: string | string[];
  source: string;
  target: string;
  format?: 'text' | 'html';
}

interface GoogleTranslateResponse {
  data: {
    translations: Array<{
      translatedText: string;
      detectedSourceLanguage?: string;
    }>;
  };
}

const convertBCP47ToGoogleLang = createLangMapper({
  'zh-Hans': 'zh-CN',
  'zh-Hant': 'zh-TW',
});

@Route('google')
@Tags('Compatible APIs')
export class GoogleController extends Controller {
  @Post('language/translate/v2')
  @Security('api_token')
  @SuccessResponse('200', 'Success')
  public async translateCompat(
    @Body() body: GoogleTranslateRequest,
    @Query('mt_model') mtModel?: unknown
  ): Promise<GoogleTranslateResponse> {
    const options = resolvePluginModelOptions(mtModel);
    const queries = Array.isArray(body.q) ? body.q : [body.q];
    const { from: sourceBCP47, to: targetBCP47 } = await normalizeLangPair(body.source, body.target, '');
    const results = await translatePluginBatch(sourceBCP47, targetBCP47, queries, body.format === 'html', options);

    return {
      data: {
        translations: results.map(translatedText => ({
          translatedText,
          detectedSourceLanguage: body.source,
        })),
      },
    };
  }

  @Get('translate_a/single')
  @Security('api_token')
  @SuccessResponse('200', 'Success')
  public async translateSingle(
    @Query() sl: string = 'auto',
    @Query() tl: string,
    @Query() q: string,
    @Query('mt_model') mtModel?: unknown
  ): Promise<any> {
    const options = resolvePluginModelOptions(mtModel);
    const { from: sourceBCP47, to: targetBCP47 } = await normalizeLangPair(sl, tl, '');
    const result = await translatePluginText(sourceBCP47, targetBCP47, q, false, options);
    const detectedLang = convertBCP47ToGoogleLang(sourceBCP47);

    return [
      [[result, q, null, null, 1]],
      null,
      detectedLang,
      null,
      null,
      null,
      null,
      [],
    ];
  }
}
