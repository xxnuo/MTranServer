import { Controller, Post, Body, Query, Route, Tags, Security, SuccessResponse } from 'tsoa';
import { normalizeLangPair, translatePluginBatch, translatePluginText } from './common.js';
import { resolvePluginModelOptions } from './llm.controller.js';

interface KissTranslateRequest {
  from: string;
  to: string;
  text?: string;
  texts?: string[];
}

interface KissTranslateResponse {
  text?: string;
  src?: string;
  translations?: Array<{
    text: string;
    src: string;
  }>;
}

@Route('kiss')
@Tags('Compatible APIs')
export class KissController extends Controller {
  @Post('/')
  @Security('api_token')
  @SuccessResponse('200', 'Success')
  public async translate(
    @Body() body: KissTranslateRequest,
    @Query('mt_model') mtModel?: unknown
  ): Promise<KissTranslateResponse> {
    const options = resolvePluginModelOptions(mtModel);
    const { from: fromLang, to: toLang } = await normalizeLangPair(body.from, body.to, '');

    if (body.texts && Array.isArray(body.texts) && body.texts.length > 0) {
      const results = await translatePluginBatch(fromLang, toLang, body.texts, false, options);
      return {
        translations: results.map(text => ({ text, src: body.from })),
      };
    }

    if (body.text) {
      const result = await translatePluginText(fromLang, toLang, body.text, false, options);
      return {
        text: result,
        src: body.from,
      };
    }

    throw new Error('Missing text or texts field');
  }
}
