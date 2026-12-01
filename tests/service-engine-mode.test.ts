import { expect, test } from 'bun:test';
import { fileURLToPath } from 'node:url';

test.each(['loaded', 'missing-lex'])('service engine always prepares shortlist mode with K9 fallback: %s', async scenario => {
  const script = `
    import { mock } from 'bun:test';
    import assert from 'node:assert/strict';
    import { mkdir, mkdtemp, writeFile, rm } from 'node:fs/promises';
    import path from 'node:path';
    import { setConfig } from './src/config/index.ts';
    const scenario = ${JSON.stringify(scenario)};
    const temporary = path.resolve('.tmp');
    await mkdir(temporary, {recursive:true});
    const root = await mkdtemp(path.join(temporary, 'service-mode-'));
    await mkdir(path.join(root, 'en_de'));
    let prepared = [], instances = [];
    mock.module('./src/core/engine.ts', () => ({ TranslationEngine: class {
      identity = ''; busy = false; destroyed = false; mode = false;
      constructor() { instances.push(this); }
      async init(model) {
        this.identity = model.identity;
        this.mode = model.mode;
      }
      async translateAsync() { assert.equal(this.destroyed, false); return this.mode ? 'shortlist' : 'K9'; }
      async destroy() { this.destroyed = true; }
    } }));
    mock.module('./src/models/index.ts', () => ({
      initRecords: async () => {}, downloadModel: async () => {}, hasLanguagePair: () => true,
      prepareModel: async (_to, _from, version, requested) => {
        assert.equal(version, undefined);
        assert.equal(requested, true);
        prepared.push(requested);
        const mode = scenario === 'missing-lex' ? false : requested;
        const identity = mode ? 'shortlist' : 'K9';
        await writeFile(path.join(root, 'en_de/manifest.json'), JSON.stringify({identity}));
        return {identity, mode};
      },
    }));
    mock.module('./src/services/detector.ts', () => ({ detectLanguage: async () => 'en', detectMultipleLanguages: async () => [] }));
    mock.module('./src/utils/cache.ts', () => ({ readCache: () => null, writeCache: () => {} }));
    const { translateWithPivot, cleanupAllEngines } = await import('./src/services/engine.ts');
    const translate = () => translateWithPivot('en', 'de', 'text');
    setConfig({ modelDir:root, workerIdleTimeout:3600, cacheSize:0 });
    try {
      const expected = scenario === 'missing-lex' ? 'K9' : 'shortlist';
      assert.equal(await translate(), expected);
      assert.equal(await translate(), expected);
      assert.deepEqual(prepared, [true]);
      assert.equal(instances.length, 1);
      assert.equal(instances[0].destroyed, false);
    } finally { await cleanupAllEngines(); await rm(root, {recursive:true,force:true}); }
  `;
  const child = Bun.spawn([process.execPath, '--eval', script], { cwd: fileURLToPath(new URL('..', import.meta.url)), stdout: 'pipe', stderr: 'pipe' });
  const [, stderr, code] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited]);
  expect(code, stderr).toBe(0);
});
