import { expect, test, spyOn } from 'bun:test';
import fs from 'node:fs';
import fsPromises from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { getConfig, resetConfig, setConfig, saveConfigFile, clearConfigFile, resolveHomeDir } from '../src/config';

test('workers default to auto, preserve explicit counts and reject invalid config values', () => {
  const argv = process.argv;
  const env = process.env.MT_WORKERS_PER_LANGUAGE;
  const read = spyOn(fs, 'readFileSync');
  const write = spyOn(fs, 'writeFileSync').mockImplementation(() => {});
  const mkdir = spyOn(fs, 'mkdirSync').mockImplementation(() => undefined);
  const configure = (file: unknown, environment: string | undefined, flags: string[]) => {
    read.mockReturnValue(JSON.stringify(file));
    process.argv = ['bun', 'fixture', ...flags];
    if (environment === undefined) delete process.env.MT_WORKERS_PER_LANGUAGE;
    else process.env.MT_WORKERS_PER_LANGUAGE = environment;
    resetConfig();
  };
  try {
    for (const [file, environment, flags, expected] of [
      [{}, undefined, [], 0], [{ workersPerLanguage: 1 }, undefined, [], 1],
      [{ workersPerLanguage: 8 }, '1', [], 1],
      [{ workersPerLanguage: 1 }, '4', ['--workers-per-language', '0'], 0],
      [{}, '0', ['--workers-per-language=1'], 1], [{}, undefined, ['--workers-per-language=16'], 16],
    ] as const) {
      configure(file, environment, [...flags]);
      expect(getConfig().workersPerLanguage).toBe(expected);
    }
    for (const value of ['1.5', '-1', 'NaN', 'Infinity', '1junk', '', '9007199254740992', '1=oops']) {
      for (const flags of [['--workers-per-language', value], [`--workers-per-language=${value}`]]) {
        configure({}, undefined, flags);
        expect(() => getConfig()).toThrow('non-negative safe integer');
      }
      configure({}, value, []);
      expect(() => getConfig()).toThrow('non-negative safe integer');
    }
    for (const value of [-1, 1.5, Number.MAX_SAFE_INTEGER + 1, null, '1', true]) {
      configure({ workersPerLanguage: value }, undefined, []);
      expect(() => getConfig()).toThrow('non-negative safe integer');
    }
    configure({}, undefined, []);
    for (const value of [0, 1, 16]) {
      setConfig({ workersPerLanguage: value });
      expect(getConfig().workersPerLanguage).toBe(value);
      saveConfigFile({ workersPerLanguage: value });
    }
    for (const value of [-1, 1.5, NaN, Infinity, Number.MAX_SAFE_INTEGER + 1]) {
      expect(() => setConfig({ workersPerLanguage: value })).toThrow('non-negative safe integer');
      expect(() => saveConfigFile({ workersPerLanguage: value })).toThrow('non-negative safe integer');
      expect(getConfig().workersPerLanguage).toBe(16);
    }
  } finally {
    read.mockRestore(); write.mockRestore(); mkdir.mockRestore();
    process.argv = argv;
    if (env === undefined) delete process.env.MT_WORKERS_PER_LANGUAGE;
    else process.env.MT_WORKERS_PER_LANGUAGE = env;
    resetConfig();
  }
});

test('desktop workers default to auto and validate explicit counts before persistence', async () => {
  const { getDefaultDesktopConfig, saveDesktopConfig } = await import('../desktop/config.js');
  const mkdir = spyOn(fsPromises, 'mkdir').mockResolvedValue(undefined);
  const write = spyOn(fsPromises, 'writeFile').mockResolvedValue(undefined);
  const unlink = spyOn(fsPromises, 'unlink').mockResolvedValue(undefined);
  try {
    expect(getDefaultDesktopConfig().server.workersPerLanguage).toBe(0);
    for (const value of [0, 1, 16, '1']) {
      expect((await saveDesktopConfig({ server: { workersPerLanguage: value } })).server.workersPerLanguage).toBe(Number(value));
    }
    for (const value of [-1, 1.5, NaN, Infinity, Number.MAX_SAFE_INTEGER + 1, '1.5', '1junk', '', null, true]) {
      await expect(saveDesktopConfig({ server: { workersPerLanguage: value } })).rejects.toThrow('non-negative safe integer');
    }
  } finally { mkdir.mockRestore(); write.mockRestore(); unlink.mockRestore(); }
});

test('fast and lexicalShortlist are no longer exposed on server config', () => {
  const argv = process.argv;
  const read = spyOn(fs, 'readFileSync').mockImplementation(() => JSON.stringify({ fast: false, lexicalShortlist: false }));
  process.argv = ['bun', 'fixture'];
  resetConfig();
  try {
    const config = getConfig() as unknown as Record<string, unknown>;
    expect('fast' in config).toBe(false);
    expect('lexicalShortlist' in config).toBe(false);
  } finally {
    read.mockRestore();
    process.argv = argv;
    resetConfig();
  }
});

test('maxBodySize defaults to 10mb and obeys CLI > environment > file', () => {
  const argv = process.argv;
  const env = process.env.MT_MAX_BODY_SIZE;
  const read = spyOn(fs, 'readFileSync');
  try {
    for (const [file, environment, flags, expected] of [
      [{}, undefined, [], '10mb'],
      [{ maxBodySize: '25mb' }, undefined, [], '25mb'],
      [{ maxBodySize: '25mb' }, '50mb', [], '50mb'],
      [{ maxBodySize: '25mb' }, '50mb', ['--max-body-size', '2mb'], '2mb'],
      [{}, undefined, ['--max-body-size=512kb'], '512kb'],
    ] as const) {
      read.mockReturnValue(JSON.stringify(file));
      process.argv = ['bun', 'fixture', ...flags];
      if (environment === undefined) delete process.env.MT_MAX_BODY_SIZE;
      else process.env.MT_MAX_BODY_SIZE = environment;
      resetConfig();
      expect(getConfig().maxBodySize).toBe(expected);
    }
  } finally {
    read.mockRestore();
    process.argv = argv;
    if (env === undefined) delete process.env.MT_MAX_BODY_SIZE;
    else process.env.MT_MAX_BODY_SIZE = env;
    resetConfig();
  }
});

test('resolveHomeDir and clearConfigFile support non-root Docker UID execution safely', () => {
  const argv = process.argv;
  const savedEnv = {
    MT_HOME_DIR: process.env.MT_HOME_DIR,
    MT_CONFIG_DIR: process.env.MT_CONFIG_DIR,
    MT_LOG_DIR: process.env.MT_LOG_DIR,
  };
  const homedir = spyOn(os, 'homedir');
  const getuid = typeof process.getuid === 'function' ? spyOn(process, 'getuid') : null;
  const read = spyOn(fs, 'readFileSync').mockImplementation(() => { throw new Error('ENOENT'); });
  const exists = spyOn(fs, 'existsSync');
  const unlink = spyOn(fs, 'unlinkSync').mockImplementation(() => {});

  const resetEnv = () => {
    process.argv = ['bun', 'fixture'];
    delete process.env.MT_HOME_DIR;
    delete process.env.MT_CONFIG_DIR;
    delete process.env.MT_LOG_DIR;
    resetConfig();
  };

  try {
    // 1. Explicit MT_HOME_DIR / --home-dir wins over everything
    resetEnv();
    homedir.mockReturnValue('/');
    process.env.MT_HOME_DIR = '/custom/home';
    expect(resolveHomeDir('/data/server')).toBe('/custom/home');

    resetEnv();
    process.argv = ['bun', 'fixture', '--home-dir', '/cli/home'];
    expect(resolveHomeDir('/data/server')).toBe('/cli/home');

    // 2. Non-root with explicit MT_CONFIG_DIR and homedir='/' or '/root' derives homeDir from configDir parent
    if (getuid) {
      getuid.mockReturnValue(1001);
      for (const badHome of ['/', '/root']) {
        resetEnv();
        homedir.mockReturnValue(badHome);
        process.env.MT_CONFIG_DIR = '/data/server';
        const cfg = getConfig();
        expect(cfg.homeDir).toBe('/data');
        expect(cfg.configDir).toBe('/data/server');
        expect(cfg.logDir).toBe('/data/logs');
      }

      // Also works with --config-dir CLI flag
      resetEnv();
      homedir.mockReturnValue('/');
      process.argv = ['bun', 'fixture', '--config-dir', '/var/mtran/server'];
      const cliCfg = getConfig();
      expect(cliCfg.homeDir).toBe('/var/mtran');
      expect(cliCfg.configDir).toBe('/var/mtran/server');

      // 3. Root user keeps /root/.config/mtran for backward compatibility
      resetEnv();
      getuid.mockReturnValue(0);
      homedir.mockReturnValue('/root');
      process.env.MT_CONFIG_DIR = '/root/.config/mtran/server';
      expect(getConfig().homeDir).toBe('/root/.config/mtran');

      // 4. Normal non-root user with a real home dir keeps ~/.config/mtran
      resetEnv();
      getuid.mockReturnValue(1000);
      homedir.mockReturnValue('/home/alice');
      process.env.MT_CONFIG_DIR = '/data/server';
      expect(getConfig().homeDir).toBe('/home/alice/.config/mtran');
    }

    // 5. os.homedir() throwing falls back to explicitConfigDir parent or cwd/.config/mtran
    resetEnv();
    homedir.mockImplementation(() => { throw new Error('homedir unavailable'); });
    process.env.MT_CONFIG_DIR = '/data/server';
    expect(getConfig().homeDir).toBe('/data');

    resetEnv();
    homedir.mockImplementation(() => { throw new Error('homedir unavailable'); });
    expect(resolveHomeDir()).toBe(path.join(process.cwd(), '.config', 'mtran'));

    // 6. clearConfigFile uses safe resolver instead of raw os.homedir()
    resetEnv();
    homedir.mockImplementation(() => { throw new Error('homedir unavailable'); });
    process.env.MT_CONFIG_DIR = '/data/server';
    exists.mockImplementation((p) => String(p) === '/data/server.json');
    clearConfigFile();
    expect(unlink).toHaveBeenCalledWith('/data/server.json');
  } finally {
    homedir.mockRestore();
    getuid?.mockRestore();
    read.mockRestore();
    exists.mockRestore();
    unlink.mockRestore();
    process.argv = argv;
    for (const [key, val] of Object.entries(savedEnv)) {
      if (val === undefined) delete process.env[key];
      else process.env[key] = val;
    }
    resetConfig();
  }
});
