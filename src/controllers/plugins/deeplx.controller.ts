import { Controller, Post, Body, Route, Tags, SuccessResponse, Header, Query, Path } from 'tsoa';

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
    return options.authorization.startsWith('Bearer ')
      ? options.authorization.slice(7)
      : options.authorization;
  }
  if (options.tokenQuery) {
    return options.tokenQuery;
  }
  return '';
}

export async function handleDeeplxTranslate(
  body: DeeplxTranslateRequest,
  options: DeeplxAuthOptions = {}
): Promise<DeeplxTranslateResponse> {
  const { NormalizeLanguageCode } = await import('@/utils/index.js');
  const { translateWithPivot } = await import('@/services/index.js');
  const { getConfig } = await import('@/config/index.js');

  const config = getConfig();
  const apiToken = config.apiToken;

  if (apiToken) {
    const token = extractDeeplxToken(options);
    if (token !== apiToken) {
      throw Object.assign(new Error('Unauthorized'), { status: 401 });
    }
  }

  if (!body || typeof body !== 'object' || typeof body.text !== 'string' || typeof body.target_lang !== 'string') {
    throw Object.assign(new Error('Invalid request parameters'), { status: 422 });
  }

  const sourceLang = body.source_lang ? NormalizeLanguageCode(body.source_lang) : 'auto';
  const targetLang = NormalizeLanguageCode(body.target_lang);

  const text = body.text;

  // Use pivot translation. Assuming plain text for simplicity as per DeepLX usual usage.
  const result = await translateWithPivot(sourceLang, targetLang, text, false);

  const id = Math.floor(Math.random() * 10000000000);

  return {
    alternatives: [],
    code: 200,
    data: result,
    id: id,
    method: 'Free',
    source_lang: sourceLang.toUpperCase(),
    target_lang: targetLang.toUpperCase()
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
    @Query('token') tokenQuery?: string
  ): Promise<DeeplxTranslateResponse> {
    try {
      return await handleDeeplxTranslate(body, { authorization, tokenQuery });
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
    @Query('token') tokenQuery?: string
  ): Promise<DeeplxTranslateResponse> {
    try {
      return await handleDeeplxTranslate(body, { authorization, tokenQuery });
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
    @Query('token') tokenQuery?: string
  ): Promise<DeeplxTranslateResponse> {
    try {
      return await handleDeeplxTranslate(body, { pathToken: token, authorization, tokenQuery });
    } catch (err: any) {
      if (err?.status) this.setStatus(err.status);
      throw err;
    }
  }
}
