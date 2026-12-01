import { Controller, Post, Body, Route, Tags, Security, SuccessResponse } from 'tsoa';
import { normalizeLangPair, translatePluginBatch, translatePluginText } from './plugins/common.js';
import { resolveLlmModelSpec } from './plugins/llm.controller.js';
import type { HyMt3GlossaryInput } from '@/hy-mt3-bridge.js';
import type { TranslateServiceOptions } from '@/services/engine.js';

interface GlossaryPair {
  source: string;
  target: string;
}

interface TranslateRequest {
  from: string;
  to: string;
  text: string;
  html?: boolean;
  model?: string;
  glossary?: Record<string, string> | GlossaryPair[];
  context?: string;
}

interface TranslateResponse {
  result: string;
}

interface TranslateBatchRequest {
  from: string;
  to: string;
  texts: string[];
  html?: boolean;
  model?: string;
  glossary?: Record<string, string> | GlossaryPair[];
  context?: string;
}

interface TranslateBatchResponse {
  results: string[];
}

function buildTranslateOptions(
  model?: string,
  glossary?: HyMt3GlossaryInput,
  context?: string
): TranslateServiceOptions | undefined {
  const modelStr = typeof model === 'string' ? model.trim() : '';
  const spec = modelStr ? resolveLlmModelSpec(modelStr) : undefined;
  if (!spec && glossary === undefined && context === undefined) return undefined;
  return {
    ...(spec ? { backend: spec.backend, ...(spec.variantSpec ? { variantSpec: spec.variantSpec } : {}) } : {}),
    ...(glossary !== undefined ? { glossary } : {}),
    ...(context !== undefined ? { context } : {}),
  };
}

@Route('translate')
@Tags('Translation')
export class TranslateController extends Controller {
  @Post('/')
  @Security('api_token')
  @SuccessResponse('200', 'Success')
  public async translate(@Body() body: TranslateRequest): Promise<TranslateResponse> {
    const { from, to } = await normalizeLangPair(body.from, body.to, '');
    const result = await translatePluginText(
      from,
      to,
      body.text,
      body.html || false,
      buildTranslateOptions(body.model, body.glossary, body.context)
    );
    return { result };
  }

  @Post('batch')
  @Security('api_token')
  @SuccessResponse('200', 'Success')
  public async translateBatch(
    @Body() body: TranslateBatchRequest
  ): Promise<TranslateBatchResponse> {
    const { from, to } = await normalizeLangPair(body.from, body.to, '');
    const results = await translatePluginBatch(
      from,
      to,
      body.texts,
      body.html || false,
      buildTranslateOptions(body.model, body.glossary, body.context)
    );
    return { results };
  }
}
