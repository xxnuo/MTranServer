import { expect, test, spyOn } from 'bun:test';
import fsPromises from 'node:fs/promises';
import net from 'node:net';
import { fileURLToPath } from 'node:url';
import YAML from 'yaml';

test('desktop config handles fullwidthZhPunctuation, diff persistence, and default cleanup', async () => {
  const desktop = await import('../desktop/config.js');
  const defaults = desktop.getDefaultDesktopConfig();
  expect(defaults.server.fullwidthZhPunctuation).toBe(true);
  expect(defaults.server.workersPerLanguage).toBe(0);

  let saved = '';
  let unlinked = 0;
  const mkdirSpy = spyOn(fsPromises, 'mkdir').mockResolvedValue(undefined);
  const writeSpy = spyOn(fsPromises, 'writeFile').mockImplementation(async (_file, data) => {
    saved = String(data);
  });
  const unlinkSpy = spyOn(fsPromises, 'unlink').mockImplementation(async () => {
    unlinked++;
  });

  try {
    const custom = await desktop.saveDesktopConfig({
      server: { fullwidthZhPunctuation: false, maxSentenceLength: 256 },
    });
    expect(custom.server.fullwidthZhPunctuation).toBe(false);
    expect(custom.server.maxSentenceLength).toBe(256);
    expect(YAML.parse(saved).server).toEqual({
      maxSentenceLength: 256,
      fullwidthZhPunctuation: false,
    });

    // Saving defaults removes the diff file instead of writing an empty file
    await desktop.saveDesktopConfig(defaults);
    expect(unlinked).toBe(1);

    await desktop.resetDesktopConfig();
    expect(unlinked).toBe(2);
  } finally {
    mkdirSpy.mockRestore();
    writeSpy.mockRestore();
    unlinkSpy.mockRestore();
  }
});

test('desktop ports checks occupied vs free ports cleanly', async () => {
  const { getFreePort, isPortAvailable } = await import('../desktop/ports.js');
  const free = await getFreePort();
  expect(await isPortAvailable(free, '127.0.0.1')).toBe(true);

  const server = net.createServer();
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', () => resolve()));
  const addr = server.address();
  const occupied = typeof addr === 'object' && addr ? addr.port : 0;
  try {
    expect(await isPortAvailable(occupied, '127.0.0.1')).toBe(false);
  } finally {
    await new Promise<void>(resolve => server.close(() => resolve()));
  }
});

test('desktop server strips CLI flags including --max-sentence-length and propagates fullwidthZhPunctuation', async () => {
  const child = Bun.spawn([process.execPath, '--eval', `
    import { mock } from 'bun:test';
    import assert from 'node:assert/strict';
    import { resetConfig, getConfig } from './src/config/index.ts';

    mock.module('./dist/desktop.js', () => ({
      resetConfig,
      setConfig() {},
      startServer: async () => ({ server: {}, stop: async () => {} }),
    }));

    const { getDefaultDesktopConfig } = await import('./desktop/config.js');
    const { startServerWithConfig, stopServerInstance } = await import('./desktop/server.js');

    process.argv.push('--max-sentence-length', '128', '--no-fullwidth-zh-punctuation', '--port=9999');
    await startServerWithConfig({
      ...getDefaultDesktopConfig().server,
      maxSentenceLength: 512,
      fullwidthZhPunctuation: false,
      apiToken: '',
    });

    assert.ok(!process.argv.includes('--max-sentence-length'));
    assert.ok(!process.argv.includes('128'));
    assert.ok(!process.argv.includes('--no-fullwidth-zh-punctuation'));
    assert.ok(!process.argv.includes('--port=9999'));
    assert.equal(process.env.MT_FULLWIDTH_ZH_PUNCTUATION, 'false');
    assert.equal(getConfig().fullwidthZhPunctuation, false);
    assert.equal(getConfig().maxSentenceLength, 512);
    assert.equal(getConfig().apiToken, '');
    await stopServerInstance();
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
