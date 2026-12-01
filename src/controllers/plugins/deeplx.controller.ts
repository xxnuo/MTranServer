import { Controller, Post, Body, Route, Tags, SuccessResponse, Header, Query, Path } from 'tsoa';
import { extractAuthHeaderToken, UnauthorizedError } from '@/middleware/auth.js';
import { normalizeLangPair, translatePluginText } from './common.js';
import { resolvePluginModelOptions } from './llm.controller.js';

export interface DeeplxTranslateRequest {
  text: string;
  source_lang?: string;
  target_lang: string;
}

export interface DeeplxTranslateResponse {
  alternatives: string[];
  code: number;
  data: string;
  id: number;
  method: string;
  source_lang: string;
  target_lang: string;
}

export interface DeeplxAuthOptions {
  pathToken?: string;
  authorization?: string;
  tokenQuery?: string;
}

export function extractDeeplxToken(options: DeeplxAuthOptions): string {
  if (options.pathToken) {
    return options.pathToken;
  }
  if (options.authorization) {
    return extractAuthHeaderToken(options.authorization, ['Bearer '], true);
  }
  if (options.tokenQuery) {
    return options.tokenQuery;
  }
  return '';
}

export async function handleDeeplxTranslate(
  body: DeeplxTranslateRequest,
  options: DeeplxAuthOptions = {},
  mtModel?: unknown
): Promise<DeeplxTranslateResponse> {
  const { getConfig } = await import('@/config/index.js');
  const apiToken = getConfig().apiToken;

  if (apiToken && extractDeeplxToken(options) !== apiToken) {
    throw new UnauthorizedError();
  }

  if (!body || typeof body !== 'object' || typeof body.text !== 'string' || typeof body.target_lang !== 'string') {
    throw Object.assign(new Error('Invalid request parameters'), { status: 422 });
  }

  const translateOptions = resolvePluginModelOptions(mtModel);
  const { from: sourceLang, to: targetLang } = await normalizeLangPair(body.source_lang, body.target_lang);
  const result = await translatePluginText(sourceLang, targetLang, body.text, false, translateOptions);

  return {
    alternatives: [],
    code: 200,
    data: result,
    id: Math.floor(Math.random() * 10000000000),
    method: 'Free',
    source_lang: sourceLang.toUpperCase(),
    target_lang: targetLang.toUpperCase(),
  };
}

@Route('deeplx')
@Tags('Compatible APIs')
export class DeeplxController extends Controller {
  @Post('/')
  @SuccessResponse('200', 'Success')
  public async translate(
    @Body() body: DeeplxTranslateRequest,
    @Header('Authorization') authorization?: string,
    @Query('token') tokenQuery?: string,
    @Query('mt_model') mtModel?: unknown
  ): Promise<DeeplxTranslateResponse> {
    try {
      return await handleDeeplxTranslate(body, { authorization, tokenQuery }, mtModel);
    } catch (err: any) {
      if (err?.status) this.setStatus(err.status);
      throw err;
    }
  }

  @Post('/translate')
  @SuccessResponse('200', 'Success')
  public async translatePath(
    @Body() body: DeeplxTranslateRequest,
    @Header('Authorization') authorization?: string,
    @Query('token') tokenQuery?: string,
    @Query('mt_model') mtModel?: unknown
  ): Promise<DeeplxTranslateResponse> {
    try {
      return await handleDeeplxTranslate(body, { authorization, tokenQuery }, mtModel);
    } catch (err: any) {
      if (err?.status) this.setStatus(err.status);
      throw err;
    }
  }

  @Post('/{token}/translate')
  @SuccessResponse('200', 'Success')
  public async translateWithToken(
    @Path() token: string,
    @Body() body: DeeplxTranslateRequest,
    @Header('Authorization') authorization?: string,
    @Query('token') tokenQuery?: string,
    @Query('mt_model') mtModel?: unknown
  ): Promise<DeeplxTranslateResponse> {
    try {
      return await handleDeeplxTranslate(body, { pathToken: token, authorization, tokenQuery }, mtModel);
    } catch (err: any) {
      if (err?.status) this.setStatus(err.status);
      throw err;
    }
  }
}
