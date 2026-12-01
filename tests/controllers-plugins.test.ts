import { expect, test } from 'bun:test';
import { fileURLToPath } from 'node:url';

async function isolated(script: string) {
  const child = Bun.spawn([process.execPath, '--eval', script], {
    cwd: fileURLToPath(new URL('..', import.meta.url)),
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

test('system, language, and all 6 plugin controllers preserve schemas, auth, and support model selection', async () => {
  await isolated(`
    import { mock } from 'bun:test';
    import assert from 'node:assert/strict';
    import { createServer } from 'node:net';
    import { mkdir, mkdtemp, rm } from 'node:fs/promises';
    import path from 'node:path';
    import { setConfig } from './src/config/index.ts';

    await mkdir('.tmp', { recursive: true });
    const root = await mkdtemp(path.resolve('.tmp/controllers-plugins-'));
    const freePort = await new Promise((resolve, reject) => {
      const s = createServer();
      s.listen(0, '127.0.0.1', () => {
        const addr = s.address();
        s.close(() => resolve(typeof addr === 'object' && addr ? addr.port : 0));
      });
      s.on('error', reject);
    });

    setConfig({
      host: '127.0.0.1',
      port: String(freePort),
      modelDir: root,
      configDir: root,
      logConsole: false,
      logToFile: false,
      checkUpdate: false,
      apiToken: 'tok-123',
    });

    mock.module('./src/models/index.ts', () => ({
      initRecords: async () => {},
      getSupportedLanguages: () => ['en', 'zh-Hans', 'ja'],
      getLanguagePairs: () => ['en_zh-Hans', 'zh-Hans_en'],
    }));
    mock.module('./src/assets/index.ts', () => ({ cleanupLegacyBin: async () => {} }));
    mock.module('./src/middleware/ui.ts', () => ({ uiStatic: (_req, _res, next) => next() }));
    mock.module('./src/middleware/swagger.ts', () => ({ swaggerStatic: (_req, _res, next) => next() }));
    mock.module('./src/services/detector.ts', () => ({
      detectLanguage: async (text) => text.includes('hola') ? 'es' : 'en',
      detectLanguageWithConfidence: async (_text, minConf) => ({ language: 'en', confidence: Math.max(0.9, minConf) }),
    }));
    const selectedOptions = [];
    mock.module('./src/services/index.ts', () => ({
      warmupEngines: async () => {},
      cleanupAllEngines: async () => {},
      getEngineRuntimes: () => [],
      translateWithPivot: async (f, t, text, html, options) => {
        if (options) selectedOptions.push(options);
        if (text === 'FAIL_ITEM') throw new Error('item fail');
        return f + '->' + t + ':' + text + ':' + html;
      },
      translateBatchWithPivot: async (f, t, texts, html, options) => {
        if (options) selectedOptions.push(options);
        if (texts.includes('TRIGGER_BATCH_FAIL')) throw new Error('batch fail');
        return texts.map(s => f + '->' + t + ':' + s + ':' + html);
      },
    }));

    const { startServer } = await import('./src/server/index.ts');
    const server = await startServer({ handleSignals: false });
    const base = 'http://127.0.0.1:' + freePort;

    try {
      // System endpoints (public)
      const ver = await fetch(base + '/version');
      assert.equal(ver.status, 200);
      assert.ok((await ver.json()).version);

      const health = await fetch(base + '/health');
      assert.deepEqual(await health.json(), { status: 'ok' });
      assert.equal((await fetch(base + '/__heartbeat__')).status, 200);
      assert.equal((await fetch(base + '/__lbheartbeat__')).status, 200);

      // Language endpoints (secured via @Security)
      assert.equal((await fetch(base + '/languages')).status, 401);
      const langs = await fetch(base + '/languages', { headers: { 'x-api-token': 'tok-123' } });
      assert.equal(langs.status, 200);
      assert.deepEqual(await langs.json(), {
        languages: ['en', 'zh-Hans', 'ja'],
        pairs: [{ from: 'en', to: 'zh-Hans' }, { from: 'zh-Hans', to: 'en' }],
      });

      const det1 = await fetch(base + '/detect?api_token=tok-123', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ text: 'hola mundo' }),
      });
      assert.deepEqual(await det1.json(), { language: 'es' });

      const det2 = await fetch(base + '/detect', {
        method: 'POST',
        headers: { 'content-type': 'application/json', authorization: 'Bearer tok-123' },
        body: JSON.stringify({ text: 'hello', minConfidence: 0.5 }),
      });
      assert.deepEqual(await det2.json(), { language: 'en', confidence: 0.9 });

      // DeepL plugin: DeepL-Auth-Key & Bearer auth, real 401 on invalid token, html/xml tag_handling
      const deepl401 = await fetch(base + '/deepl', {
        method: 'POST',
        headers: { 'content-type': 'application/json', authorization: 'DeepL-Auth-Key wrong' },
        body: JSON.stringify({ text: 'hi', target_lang: 'ZH' }),
      });
      assert.equal(deepl401.status, 401);

      const deeplOk = await fetch(base + '/deepl', {
        method: 'POST',
        headers: { 'content-type': 'application/json', authorization: 'DeepL-Auth-Key tok-123' },
        body: JSON.stringify({ text: ['<b>a</b>', 'b'], target_lang: 'zh-CN', tag_handling: 'html' }),
      });
      assert.equal(deeplOk.status, 200);
      assert.deepEqual(await deeplOk.json(), {
        translations: [
          { detected_source_language: 'AUTO', text: 'auto->zh-Hans:<b>a</b>:true' },
          { detected_source_language: 'AUTO', text: 'auto->zh-Hans:b:true' },
        ],
      });

      // DeepLX plugin: raw Authorization, Bearer, ?token=, real 401
      assert.equal((await fetch(base + '/deeplx', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ text: 'hi', source_lang: 'EN', target_lang: 'ZH' }),
      })).status, 401);

      const deeplxRaw = await fetch(base + '/deeplx', {
        method: 'POST',
        headers: { 'content-type': 'application/json', authorization: 'tok-123' },
        body: JSON.stringify({ text: 'hi', source_lang: 'EN', target_lang: 'ZH' }),
      });
      assert.equal(deeplxRaw.status, 200);
      const deeplxData = await deeplxRaw.json();
      assert.equal(deeplxData.code, 200);
      assert.equal(deeplxData.data, 'en->zh-Hans:hi:false');
      assert.equal(deeplxData.source_lang, 'EN');
      assert.equal(deeplxData.target_lang, 'ZH-HANS');

      const deeplxQuery = await fetch(base + '/deeplx?token=tok-123', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ text: 'yo', source_lang: '', target_lang: 'ja' }),
      });
      assert.equal(deeplxQuery.status, 200);
      assert.equal((await deeplxQuery.json()).data, 'auto->ja:yo:false');

      // Google plugin (v2 + translate_a/single)
      const gV2 = await fetch(base + '/google/language/translate/v2', {
        method: 'POST',
        headers: { 'content-type': 'application/json', authorization: 'Bearer tok-123' },
        body: JSON.stringify({ q: ['hello'], source: 'en', target: 'zh-CN', format: 'html' }),
      });
      assert.equal(gV2.status, 200);
      assert.deepEqual(await gV2.json(), {
        data: { translations: [{ translatedText: 'en->zh-Hans:hello:true', detectedSourceLanguage: 'en' }] },
      });

      const gSingle = await fetch(base + '/google/translate_a/single?sl=zh-CN&tl=en&q=hi&token=tok-123');
      assert.equal(gSingle.status, 200);
      const gSingleData = await gSingle.json();
      assert.equal(gSingleData[0][0][0], 'zh-Hans->en:hi:false');
      assert.equal(gSingleData[2], 'zh-CN');

      // HCFY plugin: CJK detection, multi-paragraph preservation, fallback destination
      const hcfy = await fetch(base + '/hcfy', {
        method: 'POST',
        headers: { 'content-type': 'application/json', authorization: 'Bearer tok-123' },
        body: JSON.stringify({ text: '你好\\n\\n世界', destination: ['中文(简体)', '英语'] }),
      });
      assert.equal(hcfy.status, 200);
      assert.deepEqual(await hcfy.json(), {
        text: '你好\\n\\n世界',
        from: '中文(简体)',
        to: '中文(简体)',
        result: ['zh-Hans->en:你好:false', '', 'zh-Hans->en:世界:false'],
      });

      // Imme plugin: ?token= auth, 401, empty preservation, and per-item fallback on batch failure
      assert.equal((await fetch(base + '/imme?token=bad', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ source_lang: 'en', target_lang: 'zh-CN', text_list: ['hi'] }),
      })).status, 401);

      const imme = await fetch(base + '/imme?token=tok-123', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          source_lang: 'en',
          target_lang: 'zh-CN',
          text_list: ['TRIGGER_BATCH_FAIL', '', 'FAIL_ITEM'],
        }),
      });
      assert.equal(imme.status, 200);
      assert.deepEqual(await imme.json(), {
        translations: [
          { detected_source_lang: 'en', text: 'auto->zh-Hans:TRIGGER_BATCH_FAIL:false' },
          { detected_source_lang: 'en', text: '' },
          { detected_source_lang: 'en', text: 'FAIL_ITEM' },
        ],
      });

      // Kiss plugin: single text, batch texts, and error on missing text/texts
      const kissSingle = await fetch(base + '/kiss', {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-api-token': 'tok-123' },
        body: JSON.stringify({ from: 'en', to: 'ja', text: 'hello' }),
      });
      assert.deepEqual(await kissSingle.json(), { text: 'en->ja:hello:false', src: 'en' });

      const kissBatch = await fetch(base + '/kiss', {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-api-token': 'tok-123' },
        body: JSON.stringify({ from: 'en', to: 'ja', texts: ['a', 'b'] }),
      });
      assert.deepEqual(await kissBatch.json(), {
        translations: [
          { text: 'en->ja:a:false', src: 'en' },
          { text: 'en->ja:b:false', src: 'en' },
        ],
      });

      const kissMissing = await fetch(base + '/kiss', {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-api-token': 'tok-123' },
        body: JSON.stringify({ from: 'en', to: 'ja' }),
      });
      assert.equal(kissMissing.status, 500);

      assert.deepEqual(selectedOptions, []);
      const deeplxBody = { text: 'hi', source_lang: 'en', target_lang: 'ja' };
      const routes = [
        ['/deepl', deeplxBody],
        ['/deeplx', deeplxBody],
        ['/deeplx/translate', deeplxBody],
        ['/deeplx/tok-123/translate', deeplxBody],
        ['/tok-123/translate', deeplxBody],
        ['/google/language/translate/v2?token=tok-123', { q: 'hi', source: 'en', target: 'ja' }],
        ['/google/translate_a/single?sl=en&tl=ja&q=hi&token=tok-123'],
        ['/hcfy', { text: 'hi', destination: ['日语'] }],
        ['/imme?token=tok-123', { source_lang: 'en', target_lang: 'ja', text_list: ['hi', ''] }],
        ['/kiss', { from: 'en', to: 'ja', text: 'hi' }],
        ['/kiss', { from: 'en', to: 'ja', texts: ['hi', 'bye'] }],
      ];
      for (const [route, body] of routes) {
        const url = new URL(route, base);
        url.searchParams.set('mt_model', 'balanced');
        const headers = { 'content-type': 'application/json' };
        if (!url.searchParams.has('token') && !url.pathname.includes('/tok-123/')) {
          headers.authorization = 'Bearer tok-123';
        }
        const response = await fetch(url, {
          method: body ? 'POST' : 'GET',
          headers,
          body: JSON.stringify(body),
        });
        assert.equal(response.status, 200, route + ': ' + await response.text());
        assert.deepEqual(selectedOptions.splice(0), [{ backend: 'hy-mt3', variantSpec: '1.8b', strict: true }], route);
      }

      const explicitImme = (text_list) => fetch(base + '/imme?token=tok-123&mt_model=accurate', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ source_lang: 'en', target_lang: 'ja', text_list }),
      });
      const retried = await explicitImme(['TRIGGER_BATCH_FAIL', '']);
      assert.equal(retried.status, 200);
      assert.equal((await retried.json()).translations[0].text, 'auto->ja:TRIGGER_BATCH_FAIL:false');
      const accurate = { backend: 'hy-mt3', variantSpec: '30b-a3b', strict: true };
      assert.deepEqual(selectedOptions.splice(0), [accurate, accurate]);
      assert.equal((await explicitImme(['TRIGGER_BATCH_FAIL', 'FAIL_ITEM'])).status, 500);
      assert.deepEqual(selectedOptions.splice(0), [accurate, accurate, accurate]);

      for (const query of ['mt_model=', 'mt_model=unknown', 'mt_model=fast&mt_model=accurate']) {
        const response = await fetch(base + '/tok-123/translate?' + query, {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify(deeplxBody),
        });
        assert.equal(response.status, 400);
        assert.match((await response.json()).message, /mt_model/);
      }
      assert.deepEqual(selectedOptions, []);
      assert.equal((await fetch(base + '/google/translate_a/single?sl=en&tl=ja&q=hi&mt_model=unknown')).status, 401);
    } finally {
      await server.stop();
      await rm(root, { recursive: true, force: true });
    }
  `);
});
