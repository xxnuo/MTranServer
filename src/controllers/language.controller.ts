import { Controller, Get, Post, Body, Query, Route, Tags, Security, SuccessResponse } from 'tsoa';
import { getHyMt3LanguagePairs, getHyMt3SupportedLanguages } from '@/hy-mt3-bridge.js';
import { getDetector, getModels } from './plugins/common.js';
import { resolveLlmModelSpec } from './plugins/llm.controller.js';

interface LanguagePair {
  from: string;
  to: string;
}

interface LanguageListResponse {
  languages: string[];
  pairs: LanguagePair[];
}

interface DetectLanguageRequest {
  text: string;
  minConfidence?: number;
}

interface DetectLanguageResponse {
  language: string;
  confidence?: number;
}

@Route('')
@Tags('Language')
export class LanguageController extends Controller {
  @Get('languages')
  @Security('api_token')
  @SuccessResponse('200', 'Success')
  public async getLanguages(@Query() model?: string): Promise<LanguageListResponse> {
    const { getSupportedLanguages, getLanguagePairs, globalRecords } = await getModels();
    if (model && model.trim()) {
      const resolved = resolveLlmModelSpec(model);
      if (resolved.backend === 'hy-mt3') {
        const languages = getHyMt3SupportedLanguages();
        const pairStrings = getHyMt3LanguagePairs();
        const pairs: LanguagePair[] = pairStrings.map((p) => {
          const [from, to] = p.split('_');
          return { from, to };
        });
        return { languages, pairs };
      }
      const pairSet = new Set<string>();
      const langSet = new Set<string>();
      for (const r of globalRecords?.data ?? []) {
        if (r.sourceLanguage && r.targetLanguage) {
          langSet.add(r.sourceLanguage);
          langSet.add(r.targetLanguage);
          pairSet.add(`${r.sourceLanguage}_${r.targetLanguage}`);
        }
      }
      const pairs: LanguagePair[] = [...pairSet].map((p) => {
        const [from, to] = p.split('_');
        return { from, to };
      });
      return { languages: [...langSet], pairs };
    }
    const languages = getSupportedLanguages();
    const pairStrings = getLanguagePairs();
    const pairs: LanguagePair[] = pairStrings.map((p) => {
      const [from, to] = p.split('_');
      return { from, to };
    });
    return { languages, pairs };
  }

  @Post('detect')
  @Security('api_token')
  @SuccessResponse('200', 'Success')
  public async detectLanguage(
    @Body() body: DetectLanguageRequest
  ): Promise<DetectLanguageResponse> {
    const { detectLanguage, detectLanguageWithConfidence } = await getDetector();

    if (body.minConfidence !== undefined) {
      return detectLanguageWithConfidence(body.text, body.minConfidence);
    }
    const language = await detectLanguage(body.text);
    return { language };
  }
}
