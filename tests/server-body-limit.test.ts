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

test('server enforces configurable maxBodySize, returns 413 on oversized body, and 400 on malformed JSON', async () => {
  await isolated(`
    import { mock } from 'bun:test';
    import assert from 'node:assert/strict';
    import { mkdir, mkdtemp, rm } from 'node:fs/promises';
    import path from 'node:path';
    import { once } from 'node:events';
    import { resetConfig, setConfig } from './src/config/index.ts';

    await mkdir('.tmp', { recursive: true });
    const root = await mkdtemp(path.resolve('.tmp/body-limit-'));

    mock.module('./src/models/index.ts', () => ({ initRecords: async () => {} }));
    mock.module('./src/assets/index.ts', () => ({ cleanupLegacyBin: async () => {} }));
    mock.module('./src/middleware/ui.ts', () => ({ uiStatic: (_req, _res, next) => next() }));
    mock.module('./src/middleware/swagger.ts', () => ({ swaggerStatic: (_req, _res, next) => next() }));
    mock.module('./src/generated/routes.ts', () => ({ RegisterRoutes: () => {} }));
    mock.module('./src/services/index.ts', () => ({
      warmupEngines: async () => {},
      cleanupAllEngines: async () => {},
      getEngineRuntimes: () => [],
      translateWithPivot: async (_f, _t, text) => 'ok:' + text.length,
      translateBatchWithPivot: async (_f, _t, texts) => texts.map(s => 'ok:' + s.length),
    }));

    const { startServer } = await import('./src/server/index.ts');

    const runWithLimit = async (maxBodySize, fn) => {
      resetConfig();
      setConfig({
        host: '127.0.0.1',
        port: '0',
        modelDir: root,
        configDir: root,
        logConsole: false,
        logToFile: false,
        checkUpdate: false,
        apiToken: '',
        ...(maxBodySize ? { maxBodySize } : {}),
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
      // Default 10mb limit accepts payloads well above Express's 100kb default.
      await runWithLimit(undefined, async (base) => {
        const bigText = 'a'.repeat(200 * 1024);
        const res = await fetch(base + '/translate', {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({ from: 'en', to: 'zh', text: bigText }),
        });
        assert.equal(res.status, 200);
        assert.deepEqual(await res.json(), { result: 'ok:' + bigText.length });
      });

      // Custom small limit rejects oversized payload with HTTP 413 and malformed JSON with HTTP 400.
      await runWithLimit('2kb', async (base) => {
        const smallRes = await fetch(base + '/translate', {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({ from: 'en', to: 'zh', text: 'hello' }),
        });
        assert.equal(smallRes.status, 200);

        const oversizedRes = await fetch(base + '/translate', {
          method: 'POST',
          headers: { 'content-type': 'application/json', 'x-request-id': 'req-413' },
          body: JSON.stringify({ from: 'en', to: 'zh', text: 'x'.repeat(4096) }),
        });
        assert.equal(oversizedRes.status, 413);
        const oversizedBody = await oversizedRes.json();
        assert.equal(oversizedBody.error, 'Payload Too Large');
        assert.equal(oversizedBody.requestId, 'req-413');
        assert.equal(typeof oversizedBody.message, 'string');

        const badJsonRes = await fetch(base + '/translate', {
          method: 'POST',
          headers: { 'content-type': 'application/json', 'x-request-id': 'req-400' },
          body: '{"from":"en", broken',
        });
        assert.equal(badJsonRes.status, 400);
        const badJsonBody = await badJsonRes.json();
        assert.equal(badJsonBody.error, 'Bad Request');
        assert.equal(badJsonBody.requestId, 'req-400');
      });
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  `);
});
