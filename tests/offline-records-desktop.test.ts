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

test('loadRecords falls back to valid cached records.json when online download fails, and throws if cache is absent or invalid', async () => {
  await isolated(`
    import { mock } from 'bun:test';
    import assert from 'node:assert/strict';
    import { mkdir, mkdtemp, writeFile, rm } from 'node:fs/promises';
    import path from 'node:path';
    import { resetConfig, setConfig } from './src/config/index.ts';

    await mkdir('.tmp', { recursive: true });
    const root = await mkdtemp(path.resolve('.tmp/records-fallback-'));
    const warnings = [];

    mock.module('./src/logger/index.ts', () => ({
      info() {},
      debug() {},
      warn(msg) { warnings.push(String(msg)); },
      error() {},
      important() {},
    }));
    mock.module('./src/core/factory.ts', () => ({
      createDownloader: () => ({
        download: async () => { throw new Error('ETIMEDOUT simulated network failure'); },
        decompress: async () => {},
      }),
    }));

    const recordsMod = await import('./src/models/records.ts');

    try {
      // 1. Valid cached records.json allows startup to succeed in online mode when network is unreachable.
      const dirWithCache = path.join(root, 'with-cache');
      await mkdir(dirWithCache, { recursive: true });
      await writeFile(path.join(dirWithCache, 'records.json'), JSON.stringify({
        data: [{
          name: 'model.en-zh.intgemm.alphas.bin.zst',
          schema: 1,
          version: '1.0',
          fileType: 'model',
          attachment: { hash: 'h', size: 1, filename: 'model.bin.zst', location: 'loc', mimetype: 'application/octet-stream' },
          sourceLanguage: 'en',
          targetLanguage: 'zh',
          id: '1',
          last_modified: 1,
        }],
      }));
      resetConfig();
      setConfig({ configDir: dirWithCache, modelDir: dirWithCache, enableOfflineMode: false });
      await recordsMod.initRecords();
      assert.equal(recordsMod.hasLanguagePair('en', 'zh'), true);
      assert.ok(warnings.some(w => w.includes('Falling back to cached records.json')));

      // 2. Missing cached records.json rethrows the original download error.
      const dirNoCache = path.join(root, 'no-cache');
      await mkdir(dirNoCache, { recursive: true });
      resetConfig();
      setConfig({ configDir: dirNoCache, modelDir: dirNoCache, enableOfflineMode: false });
      await assert.rejects(recordsMod.initRecords(), /ETIMEDOUT simulated network failure/);

      // 3. Corrupted cached records.json rethrows the original download error.
      const dirBadCache = path.join(root, 'bad-cache');
      await mkdir(dirBadCache, { recursive: true });
      await writeFile(path.join(dirBadCache, 'records.json'), '{"not_data": true}');
      resetConfig();
      setConfig({ configDir: dirBadCache, modelDir: dirBadCache, enableOfflineMode: false });
      await assert.rejects(recordsMod.initRecords(), /ETIMEDOUT simulated network failure/);
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  `);
});

test('desktop HTTP settings apply, restart, and reset respond before restarting without deadlocking', async () => {
  await isolated(`
    import { mock, spyOn } from 'bun:test';
    import assert from 'node:assert/strict';
    import fs from 'node:fs/promises';
    import path from 'node:path';
    import YAML from 'yaml';
    import { once } from 'node:events';
    import { resetConfig, setConfig } from './src/config/index.ts';

    await fs.mkdir('.tmp', { recursive: true });
    const root = await fs.mkdtemp(path.resolve('.tmp/desktop-restart-http-'));
    const original = {
      locale: 'zh-CN',
      server: {
        host: '127.0.0.1',
        port: 0,
        modelDir: root,
        configDir: root,
        logDir: root,
        enableOfflineMode: false,
        checkUpdate: false,
        cacheSize: 0,
      },
    };
    let saved = YAML.stringify(original);
    let starts = 0;
    let stops = 0;
    let active;
    let waitStartResolve;
    const waitForStart = (targetCount) => new Promise((resolve, reject) => {
      if (starts >= targetCount && active?.server?.listening) return resolve();
      const timer = setTimeout(() => reject(new Error('Timed out waiting for restart #' + targetCount)), 4000);
      waitStartResolve = () => {
        if (starts >= targetCount && active?.server?.listening) {
          clearTimeout(timer);
          waitStartResolve = undefined;
          resolve();
        }
      };
    });

    const readFile = fs.readFile.bind(fs);
    const writeFile = fs.writeFile.bind(fs);
    const mkdir = fs.mkdir.bind(fs);
    const unlink = fs.unlink.bind(fs);
    spyOn(fs, 'readFile').mockImplementation((file, ...args) =>
      String(file).endsWith('desktop.yml') ? Promise.resolve(saved) : readFile(file, ...args));
    spyOn(fs, 'writeFile').mockImplementation((file, data, ...args) => {
      if (String(file).endsWith('desktop.yml')) { saved = String(data); return Promise.resolve(); }
      return writeFile(file, data, ...args);
    });
    spyOn(fs, 'mkdir').mockImplementation((file, ...args) =>
      String(file).startsWith(root) ? mkdir(file, ...args) : Promise.resolve());
    spyOn(fs, 'unlink').mockImplementation((file, ...args) => {
      if (String(file).endsWith('desktop.yml')) { saved = ''; return Promise.resolve(); }
      return unlink(file, ...args);
    });

    mock.module('electron', () => ({
      app: {
        on() {},
        getVersion: () => '5.5.0',
        getLocale: () => 'zh-CN',
        getLoginItemSettings: () => ({ openAtLogin: false }),
        quit() { throw new Error('unexpected quit'); },
      },
      dialog: { showMessageBox: async () => ({ response: 0 }) },
      nativeImage: { createFromPath: () => ({ addRepresentation() {}, setTemplateImage() {}, toPNG() { return Buffer.alloc(0); } }) },
      shell: {},
      Menu: { setApplicationMenu() {} },
      screen: { getPrimaryDisplay: () => ({ scaleFactor: 1 }) },
    }));
    mock.module('./desktop/tray.js', () => ({ createTray: () => ({}), updateTrayMenu() {} }));
    mock.module('./desktop/ipc.js', () => ({ registerIpcHandlers() {} }));
    mock.module('./desktop/ports.js', () => ({ isPortAvailable: async () => true, getFreePort: async () => 0 }));
    mock.module('./src/models/index.ts', () => ({ initRecords: async () => {} }));
    mock.module('./src/services/index.ts', () => ({ cleanupAllEngines: async () => {}, getEngineRuntimes: () => [], warmupEngines: async () => {} }));
    mock.module('./src/generated/routes.ts', () => ({ RegisterRoutes() {} }));
    mock.module('./src/middleware/ui.ts', () => ({ uiStatic: (_req, _res, next) => next() }));
    mock.module('./src/middleware/swagger.ts', () => ({ swaggerStatic: (_req, _res, next) => next() }));

    const { startServer } = await import('./src/server/index.ts');
    mock.module('./dist/desktop.js', () => ({
      resetConfig,
      setConfig,
      startServer: async (options) => {
        if (process.env.MT_PORT === '8989') {
          setConfig({ host: '127.0.0.1', port: '0', modelDir: root, configDir: root, logDir: root, checkUpdate: false });
        }
        active = await startServer(options);
        starts++;
        waitStartResolve?.();
        return {
          server: active.server,
          stop: async () => { stops++; await active.stop(); },
        };
      },
    }));

    const originalFetch = globalThis.fetch;
    globalThis.fetch = (url, ...args) =>
      String(url).startsWith('https://github.com/') ? Promise.resolve(new Response('', { status: 503 })) : originalFetch(url, ...args);

    const { startDesktop } = await import('./desktop/app.js');
    const { stopServerInstance } = await import('./desktop/server.js');

    try {
      await startDesktop();
      if (!active.server.listening) await once(active.server, 'listening');
      let base = 'http://127.0.0.1:' + active.server.address().port;

      // 1. Apply non-fastOnly change (enableOfflineMode: true) -> must respond immediately without deadlocking, then restart.
      const applyRes = await originalFetch(base + '/ui/api/settings/apply', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ config: { server: { enableOfflineMode: true } } }),
        signal: AbortSignal.timeout(2000),
      });
      assert.equal(applyRes.status, 200);
      const applyPayload = await applyRes.json();
      assert.equal(applyPayload.config.server.enableOfflineMode, true);
      assert.equal(applyPayload.restarting, true);

      await waitForStart(2);
      assert.equal(stops, 1);
      assert.equal(process.env.MT_OFFLINE, 'true');
      assert.equal(YAML.parse(saved).server.enableOfflineMode, true);

      // 2. Explicit restart endpoint -> responds without deadlocking and restarts server.
      base = 'http://127.0.0.1:' + active.server.address().port;
      const restartRes = await originalFetch(base + '/ui/api/settings/restart', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: '{}',
        signal: AbortSignal.timeout(2000),
      });
      assert.equal(restartRes.status, 200);
      const restartPayload = await restartRes.json();
      assert.equal(restartPayload.restarting, true);

      await waitForStart(3);
      assert.equal(stops, 2);

      // 3. Reset endpoint -> responds without deadlocking, clears config, and restarts server.
      base = 'http://127.0.0.1:' + active.server.address().port;
      const resetRes = await originalFetch(base + '/ui/api/settings/reset', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: '{}',
        signal: AbortSignal.timeout(2000),
      });
      assert.equal(resetRes.status, 200);
      const resetPayload = await resetRes.json();
      assert.equal(resetPayload.config.server.enableOfflineMode, false);
      assert.equal(resetPayload.restarting, true);

      await waitForStart(4);
      assert.equal(stops, 3);
      assert.equal(saved, '');
    } finally {
      delete globalThis.mtranDesktopControl;
      globalThis.fetch = originalFetch;
      await stopServerInstance();
      mock.restore();
      await fs.rm(root, { recursive: true, force: true });
    }
  `);
}, 15000);

test('desktop/config.js recovers invalid individual fields in desktop.yml without resetting valid settings', async () => {
  await isolated(`
    import { spyOn } from 'bun:test';
    import assert from 'node:assert/strict';
    import fs from 'node:fs/promises';
    import YAML from 'yaml';

    const yamlContent = YAML.stringify({
      locale: 'zh-CN',
      server: {
        enableOfflineMode: true,
        apiToken: 'preserve-token',
        workersPerLanguage: null,
        port: -5,
        cacheSize: 'not-a-number',
        maxSentenceLength: 0,
        host: null,
      },
    });

    spyOn(fs, 'readFile').mockResolvedValue(yamlContent);
    spyOn(fs, 'mkdir').mockResolvedValue(undefined);
    spyOn(fs, 'writeFile').mockResolvedValue(undefined);
    spyOn(fs, 'unlink').mockResolvedValue(undefined);

    const { loadDesktopConfig, getDefaultDesktopConfig } = await import('./desktop/config.js');
    const defaults = getDefaultDesktopConfig();
    const loaded = await loadDesktopConfig();

    assert.equal(loaded.locale, 'zh-CN');
    assert.equal(loaded.server.enableOfflineMode, true);
    assert.equal(loaded.server.apiToken, 'preserve-token');
    assert.equal(loaded.server.workersPerLanguage, defaults.server.workersPerLanguage);
    assert.equal(loaded.server.port, defaults.server.port);
    assert.equal(loaded.server.cacheSize, defaults.server.cacheSize);
    assert.equal(loaded.server.maxSentenceLength, defaults.server.maxSentenceLength);
    assert.equal(loaded.server.host, defaults.server.host);
  `);
});
