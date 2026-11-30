import { afterEach, expect, test } from 'bun:test';
import { mkdir, mkdtemp, rm } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(fileURLToPath(new URL('..', import.meta.url)));
const tempDirs: string[] = [];

afterEach(async () => {
  await Promise.all(tempDirs.splice(0).map(dir => rm(dir, { recursive: true, force: true })));
});

async function makeTempDir(prefix: string): Promise<string> {
  const base = path.join(root, '.tmp/swarm-core-engine');
  await mkdir(base, { recursive: true });
  const dir = await mkdtemp(path.join(base, prefix));
  tempDirs.push(dir);
  return dir;
}

async function runIsolated(script: string) {
  const child = Bun.spawn([process.execPath, '--eval', script], {
    cwd: root,
    stdout: 'pipe',
    stderr: 'pipe',
  });
  const [stdout, stderr, code] = await Promise.all([
    new Response(child.stdout).text(),
    new Response(child.stderr).text(),
    child.exited,
  ]);
  expect(code, stdout + stderr).toBe(0);
}

test('detector handles pure CJK shortcuts, confidence thresholds, mixed-script limitLanguages, and CLD2 init retry', async () => {
  const script = `
    import { mock } from 'bun:test';
    import assert from 'node:assert/strict';

    let initAttempts = 0;
    mock.module('./src/lib/cld2/cld2.js', () => ({
      default: async () => {
        initAttempts++;
        if (initAttempts === 1) throw new Error('transient wasm load failure');
        const LanguageInfo = function () {};
        LanguageInfo.detectLanguage = text => {
          const lower = text.toLowerCase();
          let code = 'en';
          let percent = 95;
          if (/bonjour|merci|monde/.test(lower)) code = 'fr';
          else if (/hallo|welt|danke/.test(lower)) code = 'de';
          else if (/[\\u4e00-\\u9fff]/.test(text) && !/[a-z]/i.test(text)) code = 'zh';
          else if (/ambiguous/i.test(lower)) { code = 'un'; percent = 20; }
          return {
            getLanguageCode: () => code,
            getIsReliable: () => percent >= 50,
            get_languages: i => ({ getLanguageCode: () => (i === 0 ? code : 'un'), getPercent: () => (i === 0 ? percent : 0) }),
          };
        };
        return { LanguageInfo, destroy() {} };
      },
    }));

    const detector = await import('./src/services/detector.ts');

    // Empty / punctuation-only / pure CJK fast paths do not require CLD2.
    assert.equal(await detector.detectLanguage(''), '');
    assert.equal(await detector.detectLanguage('... --- !!!'), 'en');
    assert.equal(await detector.detectLanguage('こんにちは世界'), 'ja');
    assert.equal(await detector.detectLanguage('안녕하세요'), 'ko');
    assert.equal(await detector.detectLanguage('... 中文测试'), 'zh-Hans');
    assert.deepEqual(await detector.detectLanguageWithConfidence(''), { language: '', confidence: 0 });
    assert.deepEqual(await detector.detectLanguageWithConfidence('中文测试'), { language: 'zh-Hans', confidence: 1 });

    // Transient initCLD failure must not poison subsequent calls.
    await assert.rejects(() => detector.detectLanguage('Hello world'), /transient wasm load failure/);
    assert.equal(initAttempts, 1);
    assert.equal(await detector.detectLanguage('Bonjour tout le monde'), 'fr');
    assert.equal(initAttempts, 2);

    // Threshold gating.
    const low = await detector.detectLanguageWithConfidence('ambiguous input', 0.8);
    assert.deepEqual(low, { language: '', confidence: 0.2 });

    // Mixed scripts across >2 languages get merged and clamped to at most 2 languages.
    const multi = await detector.detectMultipleLanguagesWithThreshold(
      'Bonjour tout le monde. Hallo liebe Welt! 这是一段很长的中文测试文本。',
      0.5
    );
    const langs = new Set(multi.map(s => s.language));
    assert.ok(langs.size <= 2, 'expected <= 2 languages, got ' + [...langs].join(','));
    assert.equal(multi.map(s => s.text).join(''), 'Bonjour tout le monde. Hallo liebe Welt! 这是一段很长的中文测试文本。');
  `;
  await runIsolated(script);
});

test('service engine handles direct vs pivot routing, batch auto grouping, zh punctuation, and runtime reporting', async () => {
  const dir = await makeTempDir('service-pivot-');
  const script = `
    import { mock } from 'bun:test';
    import assert from 'node:assert/strict';
    import { mkdir, writeFile } from 'node:fs/promises';
    import path from 'node:path';
    import { setConfig } from './src/config/index.ts';

    const root = ${JSON.stringify(dir)};
    for (const pair of ['fr_en', 'en_zh-Hans', 'en_de']) {
      await mkdir(path.join(root, pair), { recursive: true });
      await writeFile(path.join(root, pair, 'manifest.json'), JSON.stringify({ identity: pair }));
    }

    const calls = [];
    mock.module('./src/core/engine.ts', () => ({
      TranslationEngine: class {
        identity = '';
        busy = false;
        backend = { provider: 'cpu', runtime: 'native-ssru', cpuThreads: 1, maxConcurrentRuns: 2, tuning: {}, measurements: [] };
        constructor(opts) {
          this.from = opts.sourceLang;
          this.to = opts.targetLang;
        }
        async init(model) { this.identity = model.identity; }
        async translateAsync(text, opts) {
          calls.push(this.from + '->' + this.to + ':' + (opts?.html ? 'html:' : '') + text);
          return '[' + this.from + '->' + this.to + ':' + text + ']';
        }
        async translateBatchAsync(texts, opts) {
          return Promise.all(texts.map(t => this.translateAsync(t, opts)));
        }
        async destroy() {}
      },
    }));

    mock.module('./src/models/index.ts', () => ({
      hasLanguagePair: (from, to) => from === 'en' || to === 'en',
      prepareModel: async (to, from) => ({ identity: from + '_' + to }),
    }));
    mock.module('./src/services/detector.ts', () => ({
      detectLanguage: async text => (text.includes('bonjour') ? 'fr' : text.includes('hallo') ? 'de' : 'en'),
      detectMultipleLanguages: async text => [{ text, language: text.includes('bonjour') ? 'fr' : text.includes('hallo') ? 'de' : 'en', start: 0, end: text.length, confidence: 1 }],
    }));
    mock.module('./src/utils/cache.ts', () => ({ readCache: () => null, writeCache: () => {} }));

    setConfig({ modelDir: root, cacheSize: 0, workerIdleTimeout: 3600, maxSentenceLength: 40, fullwidthZhPunctuation: true });
    const service = await import('./src/services/engine.ts');

    try {
      // Same-language is a no-op except Chinese comma formatting when enabled.
      assert.equal(await service.translateWithPivot('en', 'en', 'hello, world', false), 'hello, world');
      assert.equal(await service.translateWithPivot('zh-Hans', 'zh-Hans', 'a, b', false), 'a， b');
      assert.equal(await service.translateWithPivot('zh-Hans', 'zh-Hans', '<p>a, b</p>', true), '<p>a, b</p>');

      // Pivot fr -> zh-Hans routes via en and applies fullwidth zh commas.
      const pivoted = await service.translateWithPivot('fr', 'zh-Hans', 'bonjour, ami', false);
      assert.equal(pivoted, '[en->zh-Hans:[fr->en:bonjour， ami]]');

      // Auto batch groups by detected language, skips target language, and handles long/pivot items.
      const batch = await service.translateBatchWithPivot('auto', 'en', ['hello', 'bonjour', 'hallo']);
      assert.deepEqual(batch, ['hello', '[fr->en:bonjour]', '[de->en:hallo]']);

      const runtimes = service.getEngineRuntimes();
      assert.ok(runtimes.some(r => r.from === 'fr' && r.to === 'en' && r.runtime === 'native-ssru'));
      assert.ok(runtimes.some(r => r.from === 'en' && r.to === 'zh-Hans'));
      assert.ok(calls.length >= 4);
    } finally {
      await service.cleanupAllEngines();
    }
  `;
  await runIsolated(script);
});
