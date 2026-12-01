import { Controller, Post, Body, Route, Tags, Query, SuccessResponse } from 'tsoa';
import {
  assertPluginAuth,
  normalizeLangPair,
  translateBatchWithItemFallback,
} from './common.js';
import { resolvePluginModelOptions } from './llm.controller.js';

interface ImmeTranslateRequest {
  source_lang: string;
  target_lang: string;
  text_list: string[];
}

interface ImmeTranslation {
  detected_source_lang: string;
  text: string;
}

interface ImmeTranslateResponse {
  translations: ImmeTranslation[];
}

@Route('imme')
@Tags('Compatible APIs')
export class ImmeController extends Controller {
  @Post('/')
  @SuccessResponse('200', 'Success')
  public async translate(
    @Body() body: ImmeTranslateRequest,
    @Query() token?: string,
    @Query('mt_model') mtModel?: unknown
  ): Promise<ImmeTranslateResponse> {
    assertPluginAuth(undefined, token, { allowQueryToken: true });
    const options = resolvePluginModelOptions(mtModel);

    const { to: targetLang } = await normalizeLangPair(undefined, body.target_lang);
    const results = await translateBatchWithItemFallback('auto', targetLang, body.text_list, false, 'Imme', options);

    return {
      translations: results.map(text => ({
        detected_source_lang: body.source_lang,
        text,
      })),
    };
  }
}
