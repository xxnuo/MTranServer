import { describe, expect, test } from 'bun:test';
import { detectLanguage, detectMultipleLanguages } from '@/services/detector';

describe('Mixed-script Japanese and Korean detection (#129)', () => {
  test.each([
    'GitHub Issues の管理',
    'OK です',
    'HTML と CSS',
    'README.md を読む',
    'Docker Compose で起動する',
    'API カタカナ',
  ])('detects mixed-script Japanese text with Kana as ja: %s', async text => {
    expect(await detectLanguage(text)).toBe('ja');
    const segments = await detectMultipleLanguages(text);
    expect(segments).toHaveLength(1);
    expect(segments[0].language).toBe('ja');
    expect(segments[0].text).toBe(text);
  });

  test.each([
    'GitHub Issues 관리',
    'Go 언어',
    'OK 입니다',
  ])('detects mixed-script Korean text with Hangul as ko: %s', async text => {
    expect(await detectLanguage(text)).toBe('ko');
    const segments = await detectMultipleLanguages(text);
    expect(segments).toHaveLength(1);
    expect(segments[0].language).toBe('ko');
    expect(segments[0].text).toBe(text);
  });

  test('preserves multi-language segmentation for English + Japanese/Korean sentences', async () => {
    const enJa = await detectMultipleLanguages('Hello world. これはテストです。');
    expect(enJa.map(s => s.language)).toEqual(['en', 'ja']);

    const enShortJa = await detectMultipleLanguages('Hello world. です。');
    expect(enShortJa.map(s => s.language)).toEqual(['en', 'ja']);

    const enKo = await detectMultipleLanguages('Hello world. 이것은 테스트입니다.');
    expect(enKo.map(s => s.language)).toEqual(['en', 'ko']);
  });

  test('does not regress Chinese, English, French, or high-confidence English detection', async () => {
    expect(await detectLanguage('中文测试文本')).toBe('zh-Hans');
    expect(await detectLanguage('React 组件开发')).toBe('zh-Hans');
    expect((await detectMultipleLanguages('使用 Docker 部署服务'))[0].language).toBe('zh-Hans');

    expect(await detectLanguage('Hello world')).toBe('en');
    expect((await detectMultipleLanguages('This is a pure English sentence.'))[0].language).toBe('en');
    expect(await detectLanguage('Bonjour tout le monde')).toBe('fr');

    const englishWithKana = 'This is a long English sentence mentioning の in passing';
    expect(await detectLanguage(englishWithKana)).toBe('en');
    expect((await detectMultipleLanguages(englishWithKana))[0].language).toBe('en');
  });
});
