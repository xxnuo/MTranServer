import { Controller, Get, Post, Body, Route, Tags, Security, SuccessResponse } from 'tsoa';
import { getDetector, getModels } from './plugins/common.js';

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
  public async getLanguages(): Promise<LanguageListResponse> {
    const { getSupportedLanguages, getLanguagePairs } = await getModels();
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
