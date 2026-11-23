import { expect, test, spyOn, afterEach } from 'bun:test';
import { fileURLToPath } from 'node:url';
import type { Request, Response, NextFunction } from 'express';
import {
  UnauthorizedError,
  auth,
  cors,
  errorHandler,
  extractAuthHeaderToken,
  extractRequestToken,
  requestId,
  verifyApiToken,
} from '../src/middleware/index.js';
import { formatLanguageRows, runLanguagesCommand } from '../src/server/languages.js';
import { runDownloadCommand } from '../src/server/download.js';

afterEach(() => {
  // Ensure console spies are cleaned up when tests finish.
});

test('auth helpers extract tokens across headers and queries consistently', () => {
  expect(extractAuthHeaderToken('Bearer my-token')).toBe('my-token');
  expect(extractAuthHeaderToken('DeepL-Auth-Key my-token', ['DeepL-Auth-Key ', 'Bearer '])).toBe('my-token');
  expect(extractAuthHeaderToken('raw-token', ['Bearer '], true)).toBe('raw-token');
  expect(extractAuthHeaderToken(undefined)).toBe('');

  const req = {
    headers: { authorization: 'Bearer hdr', 'x-api-token': 'xtok' },
    query: { api_token: 'qapi', token: 'qtok' },
  } as unknown as Request;
  expect(extractRequestToken(req)).toBe('hdr');

  const reqQueryOnly = {
    headers: {},
    query: { token: 'qtok' },
  } as unknown as Request;
  expect(extractRequestToken(reqQueryOnly)).toBe('qtok');
  expect(extractRequestToken(reqQueryOnly, { allowQueryToken: false })).toBe('');

  expect(verifyApiToken('anything', '')).toBe(true);
  expect(verifyApiToken('tok', 'tok')).toBe(true);
  expect(verifyApiToken('wrong', 'tok')).toBe(false);
});

test('auth, cors, requestId, and errorHandler middlewares behave cleanly', () => {
  let statusCode = 0;
  let jsonBody: unknown = null;
  let nextErr: unknown = null;
  let nextCalled = false;
  const headers: Record<string, string> = {};

  const makeRes = () => ({
    headersSent: false,
    setHeader(k: string, v: string) { headers[k] = v; },
    status(code: number) { statusCode = code; return this; },
    json(body: unknown) { jsonBody = body; return this; },
    sendStatus(code: number) { statusCode = code; return this; },
  }) as unknown as Response;

  // auth middleware rejects missing token and passes valid token
  const authMw = auth('secret');
  authMw({ headers: {}, query: {} } as unknown as Request, makeRes(), () => { nextCalled = true; });
  expect(statusCode).toBe(401);
  expect(jsonBody).toEqual({ error: 'Unauthorized' });
  expect(nextCalled).toBe(false);

  statusCode = 0;
  authMw({ headers: { 'x-api-token': 'secret' }, query: {} } as unknown as Request, makeRes(), () => { nextCalled = true; });
  expect(nextCalled).toBe(true);

  // cors handles OPTIONS preflight and sets headers
  let sentStatus = 0;
  cors()(
    { method: 'OPTIONS' } as unknown as Request,
    { setHeader: (k: string, v: string) => { headers[k] = v; }, sendStatus: (c: number) => { sentStatus = c; } } as unknown as Response,
    (() => {}) as NextFunction
  );
  expect(sentStatus).toBe(204);
  expect(headers['Access-Control-Allow-Origin']).toBe('*');

  // requestId generates and preserves X-Request-ID
  const reqWithId = { headers: { 'x-request-id': 'abc-1' } } as unknown as Request;
  requestId()(reqWithId, makeRes(), () => {});
  expect(reqWithId.id).toBe('abc-1');
  expect(headers['X-Request-ID']).toBe('abc-1');

  const reqNoId = { headers: {} } as unknown as Request;
  requestId()(reqNoId, makeRes(), () => {});
  expect(reqNoId.id.length).toBeGreaterThan(6);

  // errorHandler handles 401 UnauthorizedError vs 500
  const errMw = errorHandler();
  errMw(new UnauthorizedError(), { id: 'r1' } as Request, makeRes(), ((e: unknown) => { nextErr = e; }) as NextFunction);
  expect(statusCode).toBe(401);
  expect(jsonBody).toEqual({ error: 'Unauthorized', requestId: 'r1' });
  expect(nextErr).toBeNull();

  errMw(new Error('boom'), { id: 'r2' } as Request, makeRes(), (() => {}) as NextFunction);
  expect(statusCode).toBe(500);
  expect((jsonBody as any).error).toBe('Internal Server Error');
  expect((jsonBody as any).requestId).toBe('r2');
});

test('server CLI command helpers format languages and validate download pairs', async () => {
  const rows = formatLanguageRows(['zh-Hans_en', 'en_zh-Hans', 'en_ja'], 'ja');
  expect(rows).toEqual(['Available language pairs:', 'en_ja  ']);

  const logSpy = spyOn(console, 'log').mockImplementation(() => {});
  try {
    await runLanguagesCommand(() => ['en_de', 'de_en'], ['node', 'mtran', '--languages', 'de']);
    expect(logSpy).toHaveBeenCalled();
  } finally {
    logSpy.mockRestore();
  }

  const downloaded: Array<{ to: string; from: string }> = [];
  const records = {
    version: 1,
    data: [
      { sourceLanguage: 'en', targetLanguage: 'zh-Hans' },
      { sourceLanguage: 'en', targetLanguage: 'ja' },
    ],
  } as any;

  expect(await runDownloadCommand(records, async () => {}, ['node', 'mtran', '--download'])).toBe(1);
  const code = await runDownloadCommand(
    records,
    async (to, from) => { downloaded.push({ to, from }); },
    ['node', 'mtran', '--download', 'en-zh', 'en_zh', 'invalidpair', 'en-fr']
  );
  expect(code).toBe(0);
  expect(downloaded).toEqual([{ to: 'zh-Hans', from: 'en' }]);
});

test('server static redirects, 404, settings API, offline update guard, and MTran facade work', async () => {
  const child = Bun.spawn([process.execPath, '--eval', `
    import { mock } from 'bun:test';
    import assert from 'node:assert/strict';
    import { createServer } from 'node:net';
    import { mkdir, mkdtemp, rm } from 'node:fs/promises';
    import path from 'node:path';
    import { setConfig } from './src/config/index.ts';

    await mkdir('.tmp', { recursive: true });
    const root = await mkdtemp(path.resolve('.tmp/server-routes-'));
    const freePort = await new Promise((resolve, reject) => {
      const s = createServer();
      s.listen(0, '127.0.0.1', () => {
        const addr = s.address();
        s.close(() => resolve(typeof addr === 'object' && addr ? addr.port : 0));
      });
      s.on('error', reject);
    });

    let updateCalls = 0;
    const origFetch = globalThis.fetch;
    globalThis.fetch = (url, ...args) => {
      if (String(url).startsWith('https://github.com/')) {
        updateCalls++;
        return Promise.resolve(new Response('', { status: 200 }));
      }
      return origFetch(url, ...args);
    };

    setConfig({
      homeDir: root,
      host: '127.0.0.1',
      port: String(freePort),
      modelDir: root,
      configDir: root,
      logConsole: false,
      logToFile: false,
      checkUpdate: true,
      enableOfflineMode: true,
    });

    mock.module('./src/models/index.ts', () => ({
      initRecords: async () => {},
      downloadModel: async () => {},
      getSupportedLanguages: () => ['en'],
      getLanguagePairs: () => ['en_ja'],
    }));
    mock.module('./src/assets/index.ts', () => ({ cleanupLegacyBin: async () => {} }));
    mock.module('./src/middleware/ui.ts', () => ({ uiStatic: (_req, res) => res.send('ui-ok') }));
    mock.module('./src/middleware/swagger.ts', () => ({ swaggerStatic: (_req, _res, next) => next() }));
    mock.module('./src/services/detector.ts', () => ({
      detectLanguage: async () => 'en',
      detectLanguageWithConfidence: async () => ({ language: 'en', confidence: 1 }),
    }));
    mock.module('./src/services/index.ts', () => ({
      warmupEngines: async () => {},
      cleanupAllEngines: async () => {},
      getEngineRuntimes: () => [],
      translateWithPivot: async (f, t, text) => f + ':' + t + ':' + text,
      translateBatchWithPivot: async (_f, _t, texts) => texts,
    }));

    const { startServer } = await import('./src/server/index.ts');
    const { MTran } = await import('./src/index.ts');
    const server = await startServer({ handleSignals: false });
    const base = 'http://127.0.0.1:' + freePort;

    try {
      // Offline mode must suppress outbound GitHub update check
      assert.equal(updateCalls, 0);

      const rRoot = await origFetch(base + '/', { redirect: 'manual' });
      assert.equal(rRoot.status, 301);
      assert.equal(rRoot.headers.get('location'), '/ui/');

      const rUi = await origFetch(base + '/ui', { redirect: 'manual' });
      assert.equal(rUi.status, 301);

      const r404 = await origFetch(base + '/nonexistent-path');
      assert.equal(r404.status, 404);

      const settingsRes = await origFetch(base + '/ui/api/settings');
      assert.equal(settingsRes.status, 200);
      const settingsJson = await settingsRes.json();
      assert.equal(settingsJson.config.server.enableOfflineMode, true);
      assert.equal(settingsJson.config.server.fullwidthZhPunctuation, true);

      const client = new MTran();
      await client.init();
      assert.equal(await client.translate('en-US', 'zh-CN', 'hi'), 'en:zh-Hans:hi');
      assert.equal(await client.detect('hi'), 'en');
      await client.close();
    } finally {
      globalThis.fetch = origFetch;
      await server.stop();
      await rm(root, { recursive: true, force: true });
    }
  `], {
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
});
