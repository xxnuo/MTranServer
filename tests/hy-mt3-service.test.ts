import { afterEach, expect, spyOn, test } from 'bun:test';
import fs from 'node:fs';
import { mkdir, mkdtemp, rm } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { getConfig, resetConfig, saveConfigFile, setConfig } from '../src/config/index.js';
import {
  HY_MT3_LANGUAGE_CODES,
  getHyMt3LanguagePairs,
  getHyMt3SupportedLanguages,
  getSharedHyMt3Engine,
  isHyMt3LanguageSupported,
  setHyMt3AdapterForTests,
  type HyMt3Adapter,
  type HyMt3SharedEngineOptions,
} from '../src/hy-mt3-bridge.js';
import { runDownloadCommand } from '../src/server/download.js';
import { runLanguagesCommand } from '../src/server/languages.js';
import { NormalizeLanguageCode } from '../src/utils/lang-alias.js';

const repoRoot = path.resolve(fileURLToPath(new URL('..', import.meta.url)));

async function runIsolated(script: string): Promise<void> {
  const child = Bun.spawn([process.execPath, '--eval', script], {
    cwd: repoRoot,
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

const savedArgv = process.argv;
const savedEnv = {
  MT_HY_MT3: process.env.MT_HY_MT3,
  MT_HY_MT3_MEM_LIMIT: process.env.MT_HY_MT3_MEM_LIMIT,
  MT_HY_MT3_DEVICE: process.env.MT_HY_MT3_DEVICE,
  MT_HY_MT3_URL: process.env.MT_HY_MT3_URL,
  MT_CPU_ONLY: process.env.MT_CPU_ONLY,
};

afterEach(() => {
  process.argv = savedArgv;
  if (savedEnv.MT_HY_MT3 === undefined) delete process.env.MT_HY_MT3;
  else process.env.MT_HY_MT3 = savedEnv.MT_HY_MT3;
  if (savedEnv.MT_HY_MT3_MEM_LIMIT === undefined) delete process.env.MT_HY_MT3_MEM_LIMIT;
  else process.env.MT_HY_MT3_MEM_LIMIT = savedEnv.MT_HY_MT3_MEM_LIMIT;
  if (savedEnv.MT_HY_MT3_DEVICE === undefined) delete process.env.MT_HY_MT3_DEVICE;
  else process.env.MT_HY_MT3_DEVICE = savedEnv.MT_HY_MT3_DEVICE;
  if (savedEnv.MT_HY_MT3_URL === undefined) delete process.env.MT_HY_MT3_URL;
  else process.env.MT_HY_MT3_URL = savedEnv.MT_HY_MT3_URL;
  if (savedEnv.MT_CPU_ONLY === undefined) delete process.env.MT_CPU_ONLY;
  else process.env.MT_CPU_ONLY = savedEnv.MT_CPU_ONLY;
  setHyMt3AdapterForTests(null);
  resetConfig();
});

test('hyMt3, hyMt3MemLimit, hyMt3Device, and hyMt3Url parse CLI flags, env vars, and server.json with exact precedence and validation', () => {
  const read = spyOn(fs, 'readFileSync');
  const write = spyOn(fs, 'writeFileSync').mockImplementation(() => {});
  const mkdirSpy = spyOn(fs, 'mkdirSync').mockImplementation(() => undefined);

  const configure = (
    file: Record<string, unknown>,
    env: { hyMt3?: string; mem?: string; device?: string; url?: string },
    flags: string[]
  ) => {
    read.mockReturnValue(JSON.stringify(file));
    process.argv = ['bun', 'mtranserver', ...flags];
    if (env.hyMt3 === undefined) delete process.env.MT_HY_MT3;
    else process.env.MT_HY_MT3 = env.hyMt3;
    if (env.mem === undefined) delete process.env.MT_HY_MT3_MEM_LIMIT;
    else process.env.MT_HY_MT3_MEM_LIMIT = env.mem;
    if (env.device === undefined) delete process.env.MT_HY_MT3_DEVICE;
    else process.env.MT_HY_MT3_DEVICE = env.device;
    if (env.url === undefined) delete process.env.MT_HY_MT3_URL;
    else process.env.MT_HY_MT3_URL = env.url;
    resetConfig();
  };

  try {
    configure({}, {}, []);
    expect(getConfig().hyMt3).toBe(false);
    expect(getConfig().hyMt3MemLimit).toBe(0);
    expect(getConfig().hyMt3Device).toBe('auto');
    expect(getConfig().hyMt3Url).toBe('');

    // Bare --hy-mt3 at end or before another flag resolves to '1.8b'
    configure({}, {}, ['--hy-mt3']);
    expect(getConfig().hyMt3).toBe('1.8b');

    configure({}, {}, ['--hy-mt3', '--port', '8989']);
    expect(getConfig().hyMt3).toBe('1.8b');
    expect(getConfig().port).toBe('8989');

    // Explicit variants and paths preserve trimmed string
    configure({}, {}, ['--hy-mt3=30b']);
    expect(getConfig().hyMt3).toBe('30b');

    configure({}, {}, ['--hy-mt3=30b-a3b']);
    expect(getConfig().hyMt3).toBe('30b-a3b');

    configure({}, {}, ['--hy-mt3=30b-q4']);
    expect(getConfig().hyMt3).toBe('30b-q4');

    configure({}, { hyMt3: '30b-a3b' }, []);
    expect(getConfig().hyMt3).toBe('30b-a3b');

    configure({}, {}, ['--hy-mt3', '  30b-q4  ']);
    expect(getConfig().hyMt3).toBe('30b-q4');

    configure({}, {}, ['--hy-mt3=/models/hy=1/Hy-MT3.gguf']);
    expect(getConfig().hyMt3).toBe('/models/hy=1/Hy-MT3.gguf');

    // Boolean-like strings and --no-hy-mt3
    configure({}, { hyMt3: 'true' }, []);
    expect(getConfig().hyMt3).toBe('1.8b');

    configure({}, { hyMt3: '1' }, []);
    expect(getConfig().hyMt3).toBe('1.8b');

    configure({}, { hyMt3: 'false' }, []);
    expect(getConfig().hyMt3).toBe(false);

    configure({}, { hyMt3: '0' }, []);
    expect(getConfig().hyMt3).toBe(false);

    configure({ hyMt3: '30b' }, { hyMt3: '1.8b' }, ['--no-hy-mt3']);
    expect(getConfig().hyMt3).toBe(false);

    configure({ hyMt3: '30b' }, { hyMt3: 'false' }, []);
    expect(getConfig().hyMt3).toBe(false);

    configure({ hyMt3: '30b' }, {}, []);
    expect(getConfig().hyMt3).toBe('30b');

    // Memory limit parsing: CLI > env > file, non-negative integer
    configure({ hyMt3MemLimit: 1024 }, {}, []);
    expect(getConfig().hyMt3MemLimit).toBe(1024);

    configure({ hyMt3MemLimit: 1024 }, { mem: '2048' }, []);
    expect(getConfig().hyMt3MemLimit).toBe(2048);

    configure({ hyMt3MemLimit: 1024 }, { mem: '2048' }, ['--hy-mt3-mem-limit', '4096']);
    expect(getConfig().hyMt3MemLimit).toBe(4096);

    configure({}, { mem: '-10' }, []);
    expect(getConfig().hyMt3MemLimit).toBe(0);

    // setConfig / saveConfigFile normalization
    configure({}, {}, []);
    setConfig({ hyMt3: '1', hyMt3MemLimit: 512.9, hyMt3Device: 'cuda', hyMt3Url: ' https://mirror.example/hy-mt3 ' });
    expect(getConfig().hyMt3).toBe('1.8b');
    expect(getConfig().hyMt3MemLimit).toBe(512);
    expect(getConfig().hyMt3Device).toBe('cuda');
    expect(getConfig().hyMt3Url).toBe('https://mirror.example/hy-mt3');
    saveConfigFile({ hyMt3: '30b', hyMt3MemLimit: 1536, hyMt3Device: 'metal', hyMt3Url: 'https://cdn.example/hy-mt3' });
    expect(write).toHaveBeenCalled();

    // Device and URL precedence: CLI > env > file
    configure({ hyMt3Device: 'cpu', hyMt3Url: 'https://file.example' }, {}, []);
    expect(getConfig().hyMt3Device).toBe('cpu');
    expect(getConfig().hyMt3Url).toBe('https://file.example');

    configure({ hyMt3Device: 'cpu', hyMt3Url: 'https://file.example' }, { device: 'webgpu', url: 'https://env.example' }, []);
    expect(getConfig().hyMt3Device).toBe('webgpu');
    expect(getConfig().hyMt3Url).toBe('https://env.example');

    configure({ hyMt3Device: 'cpu', hyMt3Url: 'https://file.example' }, { device: 'webgpu', url: 'https://env.example' }, ['--hy-mt3-device', 'CUDA', '--hy-mt3-url', 'https://cli.example']);
    expect(getConfig().hyMt3Device).toBe('cuda');
    expect(getConfig().hyMt3Url).toBe('https://cli.example');

    for (const mode of ['auto', 'cpu', 'gpu', 'cuda', 'metal', 'webgpu', 'dml'] as const) {
      configure({}, {}, [`--hy-mt3-device=${mode}`]);
      expect(getConfig().hyMt3Device).toBe(mode);
    }

    // Invalid hyMt3Device throws clear errors
    for (const invalidFlags of [['--hy-mt3-device', 'npu'], ['--hy-mt3-device=tpu'], ['--hy-mt3-device']]) {
      configure({}, {}, invalidFlags);
      expect(() => getConfig()).toThrow('Invalid hyMt3Device');
    }
    configure({}, { device: 'invalid' }, []);
    expect(() => getConfig()).toThrow('Invalid hyMt3Device');
    configure({ hyMt3Device: 'rocm' }, {}, []);
    expect(() => getConfig()).toThrow('Invalid hyMt3Device');
    configure({}, {}, []);
    expect(() => setConfig({ hyMt3Device: 'invalid' as any })).toThrow('Invalid hyMt3Device');
  } finally {
    read.mockRestore();
    write.mockRestore();
    mkdirSpy.mockRestore();
  }
});

test('NormalizeLanguageCode and 102-language Hy-MT3 registry handle aliases and regional/script codes', () => {
  expect(NormalizeLanguageCode('zh-yue')).toBe('yue');
  expect(NormalizeLanguageCode('zh_yue')).toBe('yue');
  expect(NormalizeLanguageCode('zh-tr')).toBe('zh-Hant');
  expect(NormalizeLanguageCode('zh_TR')).toBe('zh-Hant');
  expect(NormalizeLanguageCode('kk-Cyrl')).toBe('kk-Cyrl');
  expect(NormalizeLanguageCode('kk_cyrl')).toBe('kk-Cyrl');
  expect(NormalizeLanguageCode('mn-Cyrl')).toBe('mn-Cyrl');
  expect(NormalizeLanguageCode('mn_cyrl')).toBe('mn-Cyrl');
  expect(NormalizeLanguageCode('fil')).toBe('tl');
  expect(NormalizeLanguageCode('nb')).toBe('no');

  const languages = getHyMt3SupportedLanguages();
  expect(languages.length).toBe(102);
  expect(new Set(languages).size).toBe(102);
  expect(HY_MT3_LANGUAGE_CODES.length).toBe(102);

  const pairs = getHyMt3LanguagePairs();
  expect(pairs.length).toBe(102 * 101);

  for (const code of ['zh-Hans', 'zh-Hant', 'zh-yue', 'zh-tr', 'kk-Cyrl', 'mn-Cyrl', 'fil', 'no', 'nb', 'ja', 'fr', 'tl', 'yue']) {
    expect(isHyMt3LanguageSupported(code)).toBe(true);
  }
  expect(isHyMt3LanguageSupported('xx-nonexistent')).toBe(false);
});

test('main --help lists --hy-mt3, --hy-mt3-mem-limit, MT_HY_MT3, and MT_HY_MT3_MEM_LIMIT', async () => {
  const child = Bun.spawn([process.execPath, 'src/main.ts', '--help'], {
    cwd: repoRoot,
    stdout: 'pipe',
    stderr: 'pipe',
  });
  const [stdout, stderr, code] = await Promise.all([
    new Response(child.stdout).text(),
    new Response(child.stderr).text(),
    child.exited,
  ]);
  expect(code, stderr).toBe(0);
  expect(stdout).toContain('--hy-mt3');
  expect(stdout).toContain('--hy-mt3-mem-limit');
  expect(stdout).toContain('--hy-mt3-device');
  expect(stdout).toContain('--hy-mt3-url');
  expect(stdout).toContain('MT_HY_MT3');
  expect(stdout).toContain('MT_HY_MT3_MEM_LIMIT');
  expect(stdout).toContain('MT_HY_MT3_DEVICE');
  expect(stdout).toContain('MT_HY_MT3_URL');
});

test('--download handles --hy-mt3 --download, --download hy-mt3*, and regular Bergamot pairs', async () => {
  await mkdir(path.join(repoRoot, '.tmp'), { recursive: true });
  const tempRoot = await mkdtemp(path.join(repoRoot, '.tmp', 'hy-mt3-dl-'));
  const prepared: Array<{ spec?: string | false; modelDir: string; offline?: boolean; device?: string; url?: string }> = [];
  const bergamotDownloads: Array<{ to: string; from: string }> = [];

  const adapter: HyMt3Adapter = {
    async prepareHyMt3Model(opts) {
      prepared.push(opts);
      return { identity: `mock:${opts.spec}` };
    },
    async getSharedHyMt3Engine() {
      throw new Error('unused');
    },
    async cleanupSharedHyMt3Engine() {},
    getSharedHyMt3RuntimeInfo() {
      return null;
    },
  };

  setHyMt3AdapterForTests(adapter);
  setConfig({
    modelDir: tempRoot,
    configDir: tempRoot,
    enableOfflineMode: true,
    hyMt3: false,
    hyMt3Device: 'cuda',
    hyMt3Url: 'https://mirror.example/hy-mt3',
  });

  const records = {
    data: [
      { sourceLanguage: 'en', targetLanguage: 'zh-Hans' },
      { sourceLanguage: 'ja', targetLanguage: 'en' },
    ],
  } as any;

  try {
    expect(
      await runDownloadCommand(
        records,
        async (to, from) => { bergamotDownloads.push({ to, from }); },
        ['node', 'mtran', '--hy-mt3', '--download']
      )
    ).toBe(0);
    expect(
      await runDownloadCommand(
        records,
        async (to, from) => { bergamotDownloads.push({ to, from }); },
        ['node', 'mtran', '--download', 'hy-mt3']
      )
    ).toBe(0);
    expect(
      await runDownloadCommand(
        records,
        async (to, from) => { bergamotDownloads.push({ to, from }); },
        ['node', 'mtran', '--download', 'hy-mt3-30b']
      )
    ).toBe(0);
    expect(
      await runDownloadCommand(
        records,
        async (to, from) => { bergamotDownloads.push({ to, from }); },
        ['node', 'mtran', '--hy-mt3=30b-a3b', '--download']
      )
    ).toBe(0);
    expect(
      await runDownloadCommand(
        records,
        async (to, from) => { bergamotDownloads.push({ to, from }); },
        ['node', 'mtran', '--download', 'hy-mt3-30b-q4']
      )
    ).toBe(0);
    expect(
      await runDownloadCommand(
        records,
        async (to, from) => { bergamotDownloads.push({ to, from }); },
        ['node', 'mtran', '--hy-mt3', '--download', 'en_zh']
      )
    ).toBe(0);

    expect(prepared).toEqual([
      { spec: '1.8b', modelDir: tempRoot, offline: true, device: 'cuda', url: 'https://mirror.example/hy-mt3' },
      { spec: '1.8b', modelDir: tempRoot, offline: true, device: 'cuda', url: 'https://mirror.example/hy-mt3' },
      { spec: '30b', modelDir: tempRoot, offline: true, device: 'cuda', url: 'https://mirror.example/hy-mt3' },
      { spec: '30b-a3b', modelDir: tempRoot, offline: true, device: 'cuda', url: 'https://mirror.example/hy-mt3' },
      { spec: '30b-q4', modelDir: tempRoot, offline: true, device: 'cuda', url: 'https://mirror.example/hy-mt3' },
    ]);
    process.env.MT_CPU_ONLY = 'true';
    expect(
      await runDownloadCommand(
        records,
        async (to, from) => { bergamotDownloads.push({ to, from }); },
        ['node', 'mtran', '--download', 'hy-mt-1.8b']
      )
    ).toBe(0);
    expect(prepared[5]).toEqual({
      spec: '1.8b',
      modelDir: tempRoot,
      offline: true,
      device: 'cpu',
      url: 'https://mirror.example/hy-mt3',
    });
    delete process.env.MT_CPU_ONLY;
    expect(bergamotDownloads).toEqual([{ to: 'zh-Hans', from: 'en' }]);

    const logLines: string[] = [];
    const logSpy = spyOn(console, 'log').mockImplementation((msg?: unknown) => {
      logLines.push(String(msg ?? ''));
    });
    try {
      setConfig({ hyMt3: '1.8b' });
      const { getLanguagePairs } = await import('../src/models/records.js');
      await runLanguagesCommand(getLanguagePairs, ['node', 'mtran', '--languages', 'kk-cyrl']);
      const output = logLines.join('\n');
      expect(output).toContain('kk-Cyrl_en');
      expect(output).toContain('en_kk-Cyrl');
    } finally {
      logSpy.mockRestore();
    }
  } finally {
    await rm(tempRoot, { recursive: true, force: true });
  }
});

test('models initRecords tolerates missing records.json in hyMt3 offline/online modes and exposes non-pivot pairs', async () => {
  await runIsolated(`
    import { mock } from 'bun:test';
    import assert from 'node:assert/strict';
    import { mkdir, mkdtemp, rm } from 'node:fs/promises';
    import path from 'node:path';
    import { resetConfig, setConfig } from './src/config/index.ts';

    await mkdir('.tmp', { recursive: true });
    const root = await mkdtemp(path.resolve('.tmp/hy-mt3-records-'));

    mock.module('./src/core/factory.ts', () => ({
      createDownloader: () => ({
        download: async () => { throw new Error('network disabled in test'); },
        decompress: async () => {},
      }),
    }));

    const records = await import('./src/models/records.ts');

    try {
      // Offline mode with hyMt3 enabled does not throw when records.json is missing
      resetConfig();
      setConfig({ configDir: root, modelDir: root, enableOfflineMode: true, hyMt3: '1.8b' });
      await records.initRecords();
      assert.deepEqual(records.globalRecords, { data: [] });
      assert.equal(records.hasLanguagePair('ja', 'fr'), true);
      assert.equal(records.hasLanguagePair('de', 'zh-Hans'), true);
      assert.equal(records.hasLanguagePair('en', 'en'), false);
      assert.equal(records.getSupportedLanguages().length, 102);
      assert.equal(records.getLanguagePairs().length, 102 * 101);

      // Online failure fallback with hyMt3 enabled also succeeds with empty Bergamot registry
      resetConfig();
      setConfig({ configDir: root, modelDir: root, enableOfflineMode: false, hyMt3: '30b' });
      await records.initRecords();
      assert.deepEqual(records.globalRecords, { data: [] });
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  `);
});

test('service routing, non-pivot ja->fr, cache isolation, Bergamot local draftProvider, and HTTP endpoints work end-to-end', async () => {
  await runIsolated(`
    import { mock } from 'bun:test';
    import assert from 'node:assert/strict';
    import { mkdir, mkdtemp, writeFile, rm } from 'node:fs/promises';
    import { once } from 'node:events';
    import path from 'node:path';
    import { getConfig, resetConfig, setConfig } from './src/config/index.ts';
    import { setHyMt3AdapterForTests } from './src/hy-mt3-bridge.ts';

    await mkdir('.tmp', { recursive: true });
    const root = await mkdtemp(path.resolve('.tmp/hy-mt3-service-'));
    await mkdir(path.join(root, 'en_zh-Hans'), { recursive: true });
    await writeFile(path.join(root, 'en_zh-Hans', 'manifest.json'), JSON.stringify({ identity: 'bergamot-en-zh' }));
    await mkdir(path.join(root, 'fr_en'), { recursive: true });
    await writeFile(path.join(root, 'fr_en', 'manifest.json'), JSON.stringify({ identity: 'bergamot-fr-en' }));
    await mkdir(path.join(root, 'en_de'), { recursive: true });
    await writeFile(path.join(root, 'en_de', 'manifest.json'), JSON.stringify({ identity: 'bergamot-en-de' }));

    const actualRecords = await import('./src/models/records.ts');
    const bergamotPrepareCalls = [];
    const bergamotTranslateCalls = [];
    const bergamotBatchCalls = [];
    mock.module('./src/core/engine.ts', () => ({
      TranslationEngine: class {
        identity = '';
        busy = false;
        backend = { provider: 'cpu', runtime: 'native-async', cpuThreads: 2, tuning: { spinning: true } };
        constructor(opts) {
          this.from = opts.sourceLang;
          this.to = opts.targetLang;
        }
        async init(model) {
          this.identity = model.identity;
        }
        async translateAsync(text, opts) {
          bergamotTranslateCalls.push({ from: this.from, to: this.to, text, html: opts?.html });
          if (this.from === 'en' && this.to === 'de') {
            throw new Error('simulated local bergamot failure');
          }
          return 'bergamot-draft:' + this.from + '->' + this.to + ':' + text;
        }
        async translateBatchAsync(texts, opts) {
          bergamotBatchCalls.push({ from: this.from, to: this.to, texts: [...texts], html: opts?.html });
          if (this.from === 'en' && this.to === 'de') {
            throw new Error('simulated local bergamot batch failure');
          }
          return texts.map(t => (t ? 'bergamot-draft:' + this.from + '->' + this.to + ':' + t : ''));
        }
        async destroy() {}
      },
    }));

    mock.module('./src/models/index.ts', () => ({
      ...actualRecords,
      prepareModel: async (to, from, _version, _fast, localOnly) => {
        bergamotPrepareCalls.push({ from, to, localOnly });
        return { identity: 'bergamot-' + from + '-' + to };
      },
    }));

    mock.module('./src/middleware/ui.ts', () => ({ uiStatic: (_req, _res, next) => next() }));
    mock.module('./src/middleware/swagger.ts', () => ({ swaggerStatic: (_req, _res, next) => next() }));

    mock.module('./src/services/detector.ts', () => ({
      detectLanguage: async text => (text.includes('bonjour') ? 'fr' : 'en'),
      detectMultipleLanguages: async text => [
        { text, language: text.includes('bonjour') ? 'fr' : 'en', start: 0, end: text.length, confidence: 1 },
      ],
    }));

    const hySingleCalls = [];
    const hyBatchCalls = [];
    const draftResults = [];
    const batchDraftResults = [];
    const seenEngineOptions = [];
    let currentDraftProvider;
    let currentDraftBatchProvider;
    let cleanupCount = 0;
    let activeRuntime = null;
    let sharedEngine = null;
    let sharedKey = '';

    setHyMt3AdapterForTests({
      async prepareHyMt3Model(opts) {
        return { identity: 'prepared:' + opts.spec };
      },
      async getSharedHyMt3Engine(opts) {
        currentDraftProvider = opts?.draftProvider;
        currentDraftBatchProvider = opts?.draftBatchProvider;
        const spec = String(opts?.spec || getConfig().hyMt3 || '1.8b');
        const device = String(opts?.device || getConfig().hyMt3Device || 'auto');
        seenEngineOptions.push({ spec, device, url: opts?.url });
        const nextKey = spec + ':' + device;
        if (sharedEngine && sharedKey === nextKey) {
          return sharedEngine;
        }
        const runtime = {
          provider: device === 'cuda' ? 'cuda' : 'cpu',
          runtime: device === 'cuda' ? 'native-cuda' : 'native-llm',
          cpuThreads: 8,
          variant: spec,
          modelType: spec.startsWith('30b') ? 'hy_v3' : 'hunyuan_v1_dense',
          modelPath: path.join(root, 'hy-mt3-' + spec + '.onnx'),
          memLimitMb: opts?.memLimitMb ?? 0,
          customOps: true,
          numLayers: spec.startsWith('30b') ? 48 : 24,
          vocabSize: 128000,
          device,
        };
        activeRuntime = runtime;
        sharedKey = nextKey;
        sharedEngine = {
          identity: 'hy-mt3-id-' + spec,
          backend: runtime,
          async translateAsync(fromLang, toLang, text, options) {
            const draft = currentDraftProvider ? await currentDraftProvider(fromLang, toLang, text) : undefined;
            draftResults.push({ fromLang, toLang, text, draft });
            hySingleCalls.push({ spec, device, fromLang, toLang, text, html: Boolean(options?.html) });
            await new Promise(resolve => setTimeout(resolve, 10));
            return '[hy:' + spec + ':' + fromLang + '->' + toLang + ':' + (options?.html ? 'html:' : '') + text + ']';
          },
          async translateBatchAsync(fromLang, toLang, texts, options) {
            const drafts = currentDraftBatchProvider
              ? await currentDraftBatchProvider(fromLang, toLang, texts)
              : undefined;
            batchDraftResults.push({ fromLang, toLang, texts: [...texts], drafts });
            hyBatchCalls.push({ spec, device, fromLang, toLang, texts: [...texts], html: Boolean(options?.html) });
            return texts.map(t => '[hy:' + spec + ':' + fromLang + '->' + toLang + ':' + t + ']');
          },
          async destroy() {},
        };
        return sharedEngine;
      },
      async cleanupSharedHyMt3Engine() {
        cleanupCount++;
        activeRuntime = null;
        sharedEngine = null;
        sharedKey = '';
      },
      getSharedHyMt3RuntimeInfo() {
        return activeRuntime;
      },
    });

    setConfig({
      homeDir: root,
      configDir: root,
      modelDir: root,
      logDir: root,
      host: '127.0.0.1',
      port: '0',
      enableOfflineMode: true,
      checkUpdate: false,
      logConsole: false,
      logToFile: false,
      cacheSize: 100,
      fullwidthZhPunctuation: true,
      hyMt3: '1.8b',
      hyMt3MemLimit: 2048,
      hyMt3Device: 'cuda',
      hyMt3Url: 'https://custom.example/hy-mt3',
    });

    const service = await import('./src/services/engine.ts');
    const { startServer } = await import('./src/server/index.ts');
    const { server, stop } = await startServer({ handleSignals: false });

    try {
      if (!server.listening) await once(server, 'listening');
      const base = 'http://127.0.0.1:' + server.address().port;

      // Startup is lazy: 0 engines preloaded until first translation request
      assert.equal(activeRuntime, null);
      const beforeSettingsRes = await fetch(base + '/ui/api/settings');
      assert.equal(beforeSettingsRes.status, 200);
      const beforeSettingsJson = await beforeSettingsRes.json();
      assert.equal(beforeSettingsJson.config.server.hyMt3, '1.8b');
      assert.equal(beforeSettingsJson.config.server.hyMt3MemLimit, 2048);
      assert.equal(beforeSettingsJson.config.server.hyMt3Device, 'cuda');
      assert.equal(beforeSettingsJson.config.server.hyMt3Url, 'https://custom.example/hy-mt3');
      assert.equal(beforeSettingsJson.engines.length, 0);

      // /languages returns 102 languages and 102*101 pairs
      const langsRes = await fetch(base + '/languages');
      assert.equal(langsRes.status, 200);
      const langsJson = await langsRes.json();
      assert.equal(langsJson.languages.length, 102);
      assert.equal(langsJson.pairs.length, 102 * 101);

      // Direct non-pivot ja -> fr routing lazy-loads Hy-MT3 on first request (only 1 call, no English pivot)
      const jaFrRes = await fetch(base + '/translate', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ from: 'ja', to: 'fr', text: 'こんにちは' }),
      });
      assert.equal(jaFrRes.status, 200);
      assert.deepEqual(await jaFrRes.json(), { result: '[hy:1.8b:ja->fr:こんにちは]' });
      assert.equal(hySingleCalls.length, 1);
      assert.equal(draftResults[0].draft, undefined);
      assert.ok(activeRuntime !== null);
      assert.deepEqual(seenEngineOptions[0], { spec: '1.8b', device: 'cuda', url: 'https://custom.example/hy-mt3' });
      const afterSettingsRes = await fetch(base + '/ui/api/settings');
      assert.equal(afterSettingsRes.status, 200);
      const afterSettingsJson = await afterSettingsRes.json();
      assert.ok(afterSettingsJson.engines.some(e => e.engine === 'hy-mt3' && e.runtime === 'native-cuda'));

      // html=true and zh-tr -> zh-Hant + fullwidthZhPunctuation
      const htmlRes = await fetch(base + '/translate', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ from: 'en', to: 'zh-tr', text: '<p>Hello, world</p>', html: true }),
      });
      assert.equal(htmlRes.status, 200);
      assert.deepEqual(await htmlRes.json(), { result: '[hy:1.8b:en->zh-Hant:html:<p>Hello, world</p>]' });

      // en -> zh-Hans triggers local-only Bergamot draftProvider AND fullwidthZhPunctuation
      const enZhRes = await fetch(base + '/translate', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ from: 'en', to: 'zh-CN', text: 'Hello, world' }),
      });
      assert.equal(enZhRes.status, 200);
      assert.deepEqual(await enZhRes.json(), { result: '[hy:1.8b:en->zh-Hans:Hello， world]' });
      assert.equal(draftResults.at(-1).draft, 'bergamot-draft:en->zh-Hans:Hello, world');
      assert.deepEqual(bergamotPrepareCalls, [{ from: 'en', to: 'zh-Hans', localOnly: true }]);

      // Draft provider failure on en -> de returns undefined silently and translation succeeds
      const enDeRes = await fetch(base + '/translate', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ from: 'en', to: 'de', text: 'Draft fail test' }),
      });
      assert.equal(enDeRes.status, 200);
      assert.deepEqual(await enDeRes.json(), { result: '[hy:1.8b:en->de:Draft fail test]' });
      assert.equal(draftResults.at(-1).draft, undefined);

      // Cache hit on repeated en -> zh-CN does NOT invoke Hy-MT3 again
      const enZhCached = await fetch(base + '/translate', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ from: 'en', to: 'zh-CN', text: 'Hello, world' }),
      });
      assert.equal(enZhCached.status, 200);
      assert.deepEqual(await enZhCached.json(), { result: '[hy:1.8b:en->zh-Hans:Hello， world]' });
      assert.equal(hySingleCalls.length, 4);

      // Switching hyMt3 spec to '30b' isolates cache key so it does not collide with '1.8b'
      setConfig({ hyMt3: '30b' });
      const enZh30b = await fetch(base + '/translate', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ from: 'en', to: 'zh-CN', text: 'Hello, world' }),
      });
      assert.equal(enZh30b.status, 200);
      assert.deepEqual(await enZh30b.json(), { result: '[hy:30b:en->zh-Hans:Hello， world]' });
      assert.equal(hySingleCalls.length, 5);

      // /translate/batch and /deeplx/translate
      const batchRes = await fetch(base + '/translate/batch', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ from: 'kk-Cyrl', to: 'mn-Cyrl', texts: ['one', 'two'] }),
      });
      assert.equal(batchRes.status, 200);
      assert.deepEqual(await batchRes.json(), {
        results: ['[hy:30b:kk-Cyrl->mn-Cyrl:one]', '[hy:30b:kk-Cyrl->mn-Cyrl:two]'],
      });
      assert.equal(hyBatchCalls.length, 1);

      const deeplxRes = await fetch(base + '/deeplx/translate', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ source_lang: 'zh-yue', target_lang: 'en', text: '你好' }),
      });
      assert.equal(deeplxRes.status, 200);
      const deeplxJson = await deeplxRes.json();
      assert.equal(deeplxJson.code, 200);
      assert.equal(deeplxJson.data, '[hy:30b:yue->en:你好]');

      // Cache isolation vs Bergamot mode (hyMt3: false)
      setConfig({ hyMt3: false });
      const bergamotRes = await service.translateWithPivot('en', 'zh-Hans', 'Hello, world', false);
      assert.equal(bergamotRes, 'bergamot-draft:en->zh-Hans:Hello， world');

      // /ui/api/settings/apply updates hyMt3, hyMt3MemLimit, hyMt3Device, and hyMt3Url cleanly
      const applyRes = await fetch(base + '/ui/api/settings/apply', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ server: { hyMt3: '1.8b', hyMt3MemLimit: 4096, hyMt3Device: 'cpu', hyMt3Url: 'https://next.example/hy-mt3' } }),
      });
      assert.equal(applyRes.status, 200);
      const applyJson = await applyRes.json();
      assert.equal(applyJson.config.server.hyMt3, '1.8b');
      assert.equal(applyJson.config.server.hyMt3MemLimit, 4096);
      assert.equal(applyJson.config.server.hyMt3Device, 'cpu');
      assert.equal(applyJson.config.server.hyMt3Url, 'https://next.example/hy-mt3');

      // In-flight deduplication for concurrent identical Hy-MT3 requests
      const beforeDedupCalls = hySingleCalls.length;
      const [d1, d2] = await Promise.all([
        service.translateWithPivot('fr', 'de', 'Bonjour dedup', false),
        service.translateWithPivot('fr', 'de', 'Bonjour dedup', false),
      ]);
      assert.equal(d1, '[hy:1.8b:fr->de:Bonjour dedup]');
      assert.equal(d2, '[hy:1.8b:fr->de:Bonjour dedup]');
      assert.equal(hySingleCalls.length, beforeDedupCalls + 1);

      // Device change isolates cache key cleanly
      setConfig({ hyMt3Device: 'webgpu' });
      const d3 = await service.translateWithPivot('fr', 'de', 'Bonjour dedup', false);
      assert.equal(d3, '[hy:1.8b:fr->de:Bonjour dedup]');
      assert.equal(hySingleCalls.length, beforeDedupCalls + 2);
      assert.equal(hySingleCalls.at(-1).device, 'webgpu');

      // 30b, 30b-a3b, and 30b-q4 service flow + cache isolation + /translate/batch + draftBatchProvider
      for (const variant of ['30b', '30b-a3b', '30b-q4']) {
        const applyVariantRes = await fetch(base + '/ui/api/settings/apply', {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({ server: { hyMt3: variant, hyMt3Device: 'cuda' } }),
        });
        assert.equal(applyVariantRes.status, 200);
        const applyVariantJson = await applyVariantRes.json();
        assert.equal(applyVariantJson.config.server.hyMt3, variant);

        const single30b = await fetch(base + '/translate', {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({ from: 'en', to: 'zh-CN', text: 'MoE single' }),
        });
        assert.equal(single30b.status, 200);
        assert.deepEqual(await single30b.json(), { result: '[hy:' + variant + ':en->zh-Hans:MoE single]' });
      }

      // Batch routing: all cache misses (deduplicated) go in ONE translateBatchAsync call + batched Bergamot drafts
      const beforeBatchCount = hyBatchCalls.length;
      const beforeBergamotBatchCount = bergamotBatchCalls.length;
      const batchZhRes = await fetch(base + '/translate/batch', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          from: 'en',
          to: 'zh-CN',
          texts: ['MoE single', 'Batch alpha, 1', 'MoE single', 'Batch beta, 2'],
        }),
      });
      assert.equal(batchZhRes.status, 200);
      assert.deepEqual(await batchZhRes.json(), {
        results: [
          '[hy:30b-q4:en->zh-Hans:MoE single]',
          '[hy:30b-q4:en->zh-Hans:Batch alpha， 1]',
          '[hy:30b-q4:en->zh-Hans:MoE single]',
          '[hy:30b-q4:en->zh-Hans:Batch beta， 2]',
        ],
      });
      assert.equal(hyBatchCalls.length, beforeBatchCount + 1);
      assert.deepEqual(hyBatchCalls.at(-1).texts, ['Batch alpha, 1', 'Batch beta, 2']);
      assert.deepEqual(batchDraftResults.at(-1).drafts, [
        'bergamot-draft:en->zh-Hans:Batch alpha, 1',
        'bergamot-draft:en->zh-Hans:Batch beta, 2',
      ]);
      assert.equal(bergamotBatchCalls.length, beforeBergamotBatchCount + 1);
      assert.deepEqual(bergamotBatchCalls.at(-1), {
        from: 'en',
        to: 'zh-Hans',
        texts: ['Batch alpha, 1', 'Batch beta, 2'],
        html: false,
      });

      // getHyMt3DraftBatch direct edge cases: empty array, same-lang, empty items, missing manifest, failure fallback
      assert.deepEqual(await service.getHyMt3DraftBatch('en', 'zh-Hans', []), []);
      assert.deepEqual(await service.getHyMt3DraftBatch('en', 'en', ['One', 'Two']), [undefined, undefined]);
      assert.deepEqual(await service.getHyMt3DraftBatch('ja', 'fr', ['One', 'Two']), [undefined, undefined]);
      assert.deepEqual(await service.getHyMt3DraftBatch('en', 'zh-Hans', ['', '']), [undefined, undefined]);
      assert.deepEqual(await service.getHyMt3DraftBatch('en', 'zh-Hans', ['', 'Draft item']), [
        undefined,
        'bergamot-draft:en->zh-Hans:Draft item',
      ]);
      assert.deepEqual(await service.getHyMt3DraftBatch('en', 'de', ['Fail A', 'Fail B']), [undefined, undefined]);
      assert.deepEqual(await service.getHyMt3DraftBatch('fr', 'zh-Hans', ['', 'Bonjour']), [
        undefined,
        'bergamot-draft:en->zh-Hans:bergamot-draft:fr->en:Bonjour',
      ]);

      // translateLongText splits and dispatches via translateSegmentBatch in ONE hyEngine.translateBatchAsync call
      setConfig({ maxSentenceLength: 20 });
      const beforeLongBatch = hyBatchCalls.length;
      const longResult = await service.translateWithPivot('auto', 'zh-Hans', 'First sentence. Second sentence. Third sentence.', false);
      assert.equal(
        longResult,
        '[hy:30b-q4:en->zh-Hans:First sentence. ][hy:30b-q4:en->zh-Hans:Second sentence. ][hy:30b-q4:en->zh-Hans:Third sentence.]'
      );
      assert.equal(hyBatchCalls.length, beforeLongBatch + 1);
      assert.equal(hyBatchCalls.at(-1).texts.length, 3);
    } finally {
      await stop();
      assert.equal(cleanupCount, 1);
      setHyMt3AdapterForTests(null);
      resetConfig();
      await rm(root, { recursive: true, force: true });
    }
  `);
}, 15000);

test('HyMt3SharedEngineOptions forwards Wave 2.1 tuning fields through hy-mt3-bridge', async () => {
  const seenOpts: HyMt3SharedEngineOptions[] = [];
  const adapter: HyMt3Adapter = {
    async prepareHyMt3Model(opts) {
      return { identity: `mock:${opts.spec}` };
    },
    async getSharedHyMt3Engine(opts = {}) {
      seenOpts.push(opts);
      return {
        identity: `mock:${opts.spec ?? '1.8b'}`,
        variant: '1.8b',
        provider: 'cpu',
        runtime: 'native-llm',
        async translateAsync(from, to, text) {
          return `[${from}->${to}:${text}]`;
        },
        async translateBatchAsync(from, to, texts) {
          return texts.map(t => `[${from}->${to}:${t}]`);
        },
        async destroy() {},
      };
    },
    async cleanupSharedHyMt3Engine() {},
    getSharedHyMt3RuntimeInfo() {
      return null;
    },
  };

  setHyMt3AdapterForTests(adapter);
  const eng = await getSharedHyMt3Engine({
    spec: '30b-a3b',
    device: 'cpu',
    prefixCacheCapacity: 128,
    specJudgeMargin: 0.15,
    moeTopKThreshold: 0.9,
    moeMinTopK: 2,
  });
  expect(seenOpts).toHaveLength(1);
  expect(seenOpts[0].prefixCacheCapacity).toBe(128);
  expect(seenOpts[0].specJudgeMargin).toBe(0.15);
  expect(seenOpts[0].moeTopKThreshold).toBe(0.9);
  expect(seenOpts[0].moeMinTopK).toBe(2);
  expect(await eng.translateAsync('en', 'zh-Hans', 'hello')).toBe('[en->zh-Hans:hello]');
});
