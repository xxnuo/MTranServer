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

test('DeepLX supports /:token/translate, /deeplx/:token/translate, /deeplx/translate with auth and without shadowing existing routes', async () => {
  await isolated(`
    import { mock } from 'bun:test';
    import assert from 'node:assert/strict';
    import { mkdir, mkdtemp, rm } from 'node:fs/promises';
    import path from 'node:path';
    import { once } from 'node:events';
    import { resetConfig, setConfig } from './src/config/index.ts';

    await mkdir('.tmp', { recursive: true });
    const root = await mkdtemp(path.resolve('.tmp/deeplx-routes-'));

    mock.module('./src/models/index.ts', () => ({ initRecords: async () => {} }));
    mock.module('./src/assets/index.ts', () => ({ cleanupLegacyBin: async () => {} }));
    mock.module('./src/middleware/ui.ts', () => ({ uiStatic: (_req, _res, next) => next() }));
    mock.module('./src/middleware/swagger.ts', () => ({ swaggerStatic: (_req, _res, next) => next() }));
    mock.module('./src/services/index.ts', () => ({
      warmupEngines: async () => {},
      cleanupAllEngines: async () => {},
      getEngineRuntimes: () => [],
      translateWithPivot: async (f, t, text) => f + '->' + t + ':' + text,
      translateBatchWithPivot: async (f, t, texts) => texts.map(s => f + '->' + t + ':' + s),
    }));

    const { startServer } = await import('./src/server/index.ts');

    const withServer = async (apiToken, fn) => {
      resetConfig();
      setConfig({
        host: '127.0.0.1',
        port: '0',
        modelDir: root,
        configDir: root,
        logConsole: false,
        logToFile: false,
        checkUpdate: false,
        apiToken,
      });
      const { server, stop } = await startServer({ handleSignals: false });
      try {
        if (!server.listening) await once(server, 'listening');
        const base = 'http://127.0.0.1:' + server.address().port;
        await fn(base);
      } finally {
        await stop();
      }
    };

    try {
      // 1. Authenticated mode
      await withServer('secret-123', async (base) => {
        const body = JSON.stringify({ text: 'Hello world', source_lang: 'EN', target_lang: 'ZH' });
        const headers = { 'content-type': 'application/json' };

        // POST /:token/translate — valid & invalid token
        const rPathOk = await fetch(base + '/secret-123/translate', { method: 'POST', headers, body });
        assert.equal(rPathOk.status, 200);
        const dPathOk = await rPathOk.json();
        assert.equal(dPathOk.code, 200);
        assert.equal(dPathOk.data, 'en->zh-Hans:Hello world');

        const rPathBad = await fetch(base + '/wrong-token/translate', { method: 'POST', headers, body });
        assert.equal(rPathBad.status, 401);

        // POST /deeplx/:token/translate — valid & invalid token
        const rPrefixedOk = await fetch(base + '/deeplx/secret-123/translate', { method: 'POST', headers, body });
        assert.equal(rPrefixedOk.status, 200);
        const dPrefixedOk = await rPrefixedOk.json();
        assert.equal(dPrefixedOk.code, 200);
        assert.equal(dPrefixedOk.data, 'en->zh-Hans:Hello world');

        const rPrefixedBad = await fetch(base + '/deeplx/wrong-token/translate', { method: 'POST', headers, body });
        assert.equal(rPrefixedBad.status, 401);

        // POST /deeplx/translate — missing auth -> 401, Bearer / query token -> 200
        const rNoAuth = await fetch(base + '/deeplx/translate', { method: 'POST', headers, body });
        assert.equal(rNoAuth.status, 401);

        const rBearer = await fetch(base + '/deeplx/translate', {
          method: 'POST',
          headers: { ...headers, authorization: 'Bearer secret-123' },
          body,
        });
        assert.equal(rBearer.status, 200);
        assert.equal((await rBearer.json()).data, 'en->zh-Hans:Hello world');

        const rQuery = await fetch(base + '/deeplx/translate?token=secret-123', { method: 'POST', headers, body });
        assert.equal(rQuery.status, 200);
        assert.equal((await rQuery.json()).data, 'en->zh-Hans:Hello world');

        // POST /deeplx — existing route still enforces 401 and works with Bearer
        const rLegacyBad = await fetch(base + '/deeplx', { method: 'POST', headers, body });
        assert.equal(rLegacyBad.status, 401);

        const rLegacyOk = await fetch(base + '/deeplx', {
          method: 'POST',
          headers: { ...headers, authorization: 'Bearer secret-123' },
          body,
        });
        assert.equal(rLegacyOk.status, 200);
        assert.equal((await rLegacyOk.json()).data, 'en->zh-Hans:Hello world');

        // Existing routes remain unshadowed and operational
        const rTranslate = await fetch(base + '/translate', {
          method: 'POST',
          headers: { ...headers, authorization: 'Bearer secret-123' },
          body: JSON.stringify({ from: 'en', to: 'zh', text: 'hi' }),
        });
        assert.equal(rTranslate.status, 200);
        assert.deepEqual(await rTranslate.json(), { result: 'en->zh-Hans:hi' });

        const rBatch = await fetch(base + '/translate/batch', {
          method: 'POST',
          headers: { ...headers, authorization: 'Bearer secret-123' },
          body: JSON.stringify({ from: 'en', to: 'zh', texts: ['a', 'b'] }),
        });
        assert.equal(rBatch.status, 200);
        assert.deepEqual(await rBatch.json(), { results: ['en->zh-Hans:a', 'en->zh-Hans:b'] });

        const rDeepl = await fetch(base + '/deepl', {
          method: 'POST',
          headers: { ...headers, authorization: 'DeepL-Auth-Key secret-123' },
          body: JSON.stringify({ text: ['hi'], source_lang: 'EN', target_lang: 'ZH' }),
        });
        assert.equal(rDeepl.status, 200);

        const rImme = await fetch(base + '/imme?token=secret-123', {
          method: 'POST',
          headers,
          body: JSON.stringify({ source_lang: 'en', target_lang: 'zh', text_list: ['hi'] }),
        });
        assert.equal(rImme.status, 200);

        const rVer = await fetch(base + '/version');
        assert.equal(rVer.status, 200);
      });

      // 2. No-token mode (apiToken = '')
      await withServer('', async (base) => {
        const headers = { 'content-type': 'application/json' };
        const body = JSON.stringify({ text: 'Good morning', target_lang: 'DE' });

        for (const route of ['/deeplx', '/deeplx/translate', '/any-token/translate', '/deeplx/any-token/translate']) {
          const res = await fetch(base + route, { method: 'POST', headers, body });
          assert.equal(res.status, 200, route);
          const data = await res.json();
          assert.equal(data.code, 200, route);
          assert.equal(data.data, 'auto->de:Good morning', route);
          assert.equal(data.source_lang, 'AUTO', route);
          assert.equal(data.target_lang, 'DE', route);
        }
      });
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  `);
});
