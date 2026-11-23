import { Controller, Post, Body, Route, Tags, Security, SuccessResponse } from 'tsoa';
import { normalizeLangPair, translatePluginBatch, translatePluginText } from './plugins/common.js';

interface TranslateRequest {
  from: string;
  to: string;
  text: string;
  html?: boolean;
}

interface TranslateResponse {
  result: string;
}

interface TranslateBatchRequest {
  from: string;
  to: string;
  texts: string[];
  html?: boolean;
}

interface TranslateBatchResponse {
  results: string[];
}

@Route('translate')
@Tags('Translation')
export class TranslateController extends Controller {
  @Post('/')
  @Security('api_token')
  @SuccessResponse('200', 'Success')
  public async translate(@Body() body: TranslateRequest): Promise<TranslateResponse> {
    const { from, to } = await normalizeLangPair(body.from, body.to, '');
    const result = await translatePluginText(from, to, body.text, body.html || false);
    return { result };
  }

  @Post('batch')
  @Security('api_token')
  @SuccessResponse('200', 'Success')
  public async translateBatch(
    @Body() body: TranslateBatchRequest
  ): Promise<TranslateBatchResponse> {
    const { from, to } = await normalizeLangPair(body.from, body.to, '');
    const results = await translatePluginBatch(from, to, body.texts, body.html || false);
    return { results };
  }
}
