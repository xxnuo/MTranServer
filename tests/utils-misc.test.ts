import { expect, test, afterEach } from 'bun:test';
import { NormalizeLanguageCode, isCJKCode } from '../src/utils/lang-alias.js';
import { compareVersions, getLargestVersion } from '../src/utils/version.js';
import { readCache, writeCache } from '../src/utils/cache.js';
import { getFreePort } from '../src/utils/port.js';
import { resetConfig, setConfig } from '../src/config/index.js';
import { checkForUpdate } from '../src/utils/update-checker.js';

const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
  resetConfig();
});

test('NormalizeLanguageCode and isCJKCode handle aliases, underscores, and empty values', () => {
  expect(NormalizeLanguageCode('')).toBe('');
  expect(NormalizeLanguageCode('zh_CN')).toBe('zh-Hans');
  expect(NormalizeLanguageCode('zh-HK')).toBe('zh-Hant');
  expect(NormalizeLanguageCode('en_US')).toBe('en');
  expect(NormalizeLanguageCode('jp')).toBe('ja');
  expect(NormalizeLanguageCode('kr')).toBe('ko');
  expect(NormalizeLanguageCode('nb')).toBe('no');
  expect(NormalizeLanguageCode('fr-CA')).toBe('fr');

  expect(isCJKCode('zh-Hans')).toBe(true);
  expect(isCJKCode('ja')).toBe(true);
  expect(isCJKCode('ko')).toBe(true);
  expect(isCJKCode('en')).toBe(false);
  expect(isCJKCode('')).toBe(false);
});

test('compareVersions and getLargestVersion compare semver and v-prefixed strings', () => {
  expect(compareVersions('v5.5.0', '5.5.0')).toBe(0);
  expect(compareVersions('5.5.1', '5.5.0')).toBe(1);
  expect(compareVersions('5.4.9', '5.5.0')).toBe(-1);
  expect(compareVersions('5.5', '5.5.0')).toBe(0);

  expect(getLargestVersion([])).toBe('');
  expect(getLargestVersion(['1.0.0'])).toBe('1.0.0');
  expect(getLargestVersion(['1.2.0', '1.10.0', '1.3.5'])).toBe('1.10.0');
});

test('readCache and writeCache react dynamically to cacheSize config updates and avoid key collisions', () => {
  setConfig({ cacheSize: 0 });
  writeCache('disabled', ['en', 'ja', 'hi']);
  expect(readCache(['en', 'ja', 'hi'])).toBeNull();

  setConfig({ cacheSize: 2 });
  writeCache('res1', ['ab', 'c']);
  writeCache('res2', ['a', 'bc']);
  expect(readCache(['ab', 'c'])).toBe('res1');
  expect(readCache(['a', 'bc'])).toBe('res2');

  // Resizing cache clears old entries cleanly and disabling stops hits
  setConfig({ cacheSize: 0 });
  expect(readCache(['ab', 'c'])).toBeNull();
});

test('getFreePort returns an available ephemeral port', async () => {
  const port = await getFreePort();
  expect(port).toBeGreaterThan(0);
  expect(port).toBeLessThan(65536);
});

test('checkForUpdate handles release HTML and network errors without throwing', async () => {
  globalThis.fetch = (async () =>
    new Response('<a href="/xxnuo/MTranServer/releases/tag/v99.0.0">v99.0.0</a>', { status: 200 })) as unknown as typeof fetch;
  await expect(checkForUpdate()).resolves.toBeUndefined();

  globalThis.fetch = (async () => {
    throw new Error('offline');
  }) as unknown as typeof fetch;
  await expect(checkForUpdate()).resolves.toBeUndefined();
});
