import fs from 'fs';
import fsPromises from 'fs/promises';
import os from 'os';
import path from 'path';
import YAML from 'yaml';

const configRoot = path.join(os.homedir(), '.config', 'mtran');
const serverConfigDir = path.join(configRoot, 'server');
const desktopConfigPath = path.join(serverConfigDir, 'desktop.yml');

function getDefaultModelDir() {
  const localModelsDir = path.join(process.cwd(), 'models');
  if (fs.existsSync(localModelsDir)) {
    return localModelsDir;
  }
  return path.join(configRoot, 'models');
}

export function getDesktopConfigPath() {
  return desktopConfigPath;
}

export function getDesktopConfigDir() {
  return serverConfigDir;
}

export function getDefaultDesktopConfig() {
  return {
    locale: 'system',
    server: {
      host: '0.0.0.0',
      port: 8989,
      logLevel: 'warn',
      enableWebUI: true,
      enableOfflineMode: false,
      workerIdleTimeout: 60,
      workersPerLanguage: 0,
      apiToken: '',
      logDir: path.join(configRoot, 'logs'),
      logToFile: false,
      logConsole: true,
      logRequests: false,
      maxSentenceLength: 512,
      fullwidthZhPunctuation: true,
      checkUpdate: true,
      cacheSize: 1000,
      fast: false,
      modelDir: getDefaultModelDir(),
      configDir: serverConfigDir
    }
  };
}

function normalizeNumber(value, fallback, { min = 0, max = Infinity, integer = false } = {}) {
  if (value === null || value === undefined || typeof value === 'boolean') return fallback;
  if (typeof value === 'string' && !value.trim()) return fallback;
  const parsed = Number(value);
  if (!Number.isFinite(parsed) || parsed < min || parsed > max) return fallback;
  if (integer && !Number.isSafeInteger(parsed)) return fallback;
  return parsed;
}

function normalizeString(value, fallback, { allowEmpty = false } = {}) {
  if (typeof value !== 'string') return fallback;
  if (!allowEmpty && !value) return fallback;
  return value;
}

function normalizeConfig(input, { strict = false } = {}) {
  const defaults = getDefaultDesktopConfig();
  const server = input?.server && typeof input.server === 'object' ? input.server : {};
  const workers = server.workersPerLanguage === undefined ? defaults.server.workersPerLanguage : server.workersPerLanguage;
  const parsedWorkers = typeof workers === 'string' && workers.trim() ? Number(workers) : workers;
  let workersPerLanguage;
  if (Number.isSafeInteger(parsedWorkers) && parsedWorkers >= 0) {
    workersPerLanguage = parsedWorkers;
  } else if (strict) {
    throw new Error('workersPerLanguage must be a non-negative safe integer');
  } else {
    workersPerLanguage = defaults.server.workersPerLanguage;
  }
  return {
    locale: normalizeString(input?.locale, defaults.locale),
    server: {
      host: normalizeString(server.host, defaults.server.host),
      port: normalizeNumber(server.port, defaults.server.port, { min: 0, max: 65535, integer: true }),
      logLevel: normalizeString(server.logLevel, defaults.server.logLevel),
      enableWebUI: typeof server.enableWebUI === 'boolean' ? server.enableWebUI : defaults.server.enableWebUI,
      enableOfflineMode: typeof server.enableOfflineMode === 'boolean' ? server.enableOfflineMode : defaults.server.enableOfflineMode,
      workerIdleTimeout: normalizeNumber(server.workerIdleTimeout, defaults.server.workerIdleTimeout, { min: 0 }),
      workersPerLanguage,
      apiToken: normalizeString(server.apiToken, defaults.server.apiToken, { allowEmpty: true }),
      logDir: normalizeString(server.logDir, defaults.server.logDir),
      logToFile: typeof server.logToFile === 'boolean' ? server.logToFile : defaults.server.logToFile,
      logConsole: typeof server.logConsole === 'boolean' ? server.logConsole : defaults.server.logConsole,
      logRequests: typeof server.logRequests === 'boolean' ? server.logRequests : defaults.server.logRequests,
      maxSentenceLength: normalizeNumber(server.maxSentenceLength, defaults.server.maxSentenceLength, { min: 1 }),
      fullwidthZhPunctuation: typeof server.fullwidthZhPunctuation === 'boolean'
        ? server.fullwidthZhPunctuation
        : defaults.server.fullwidthZhPunctuation,
      checkUpdate: typeof server.checkUpdate === 'boolean' ? server.checkUpdate : defaults.server.checkUpdate,
      cacheSize: normalizeNumber(server.cacheSize, defaults.server.cacheSize, { min: 0 }),
      fast: typeof server.fast === 'boolean' ? server.fast : server.lexicalShortlist === true,
      modelDir: normalizeString(server.modelDir, defaults.server.modelDir),
      configDir: normalizeString(server.configDir, defaults.server.configDir)
    }
  };
}

function getDiffConfig(config) {
  const defaults = getDefaultDesktopConfig();
  const diff = {};
  if (config.locale !== defaults.locale) {
    diff.locale = config.locale;
  }
  const serverDiff = {};
  const serverKeys = Object.keys(defaults.server);
  for (const key of serverKeys) {
    if (config.server[key] !== defaults.server[key]) {
      serverDiff[key] = config.server[key];
    }
  }
  if (Object.keys(serverDiff).length > 0) {
    diff.server = serverDiff;
  }
  return diff;
}

export async function loadDesktopConfig() {
  try {
    const raw = await fsPromises.readFile(desktopConfigPath, 'utf8');
    const parsed = YAML.parse(raw);
    const normalized = normalizeConfig(parsed);
    const diff = getDiffConfig(normalized);
    if (Object.keys(diff).length === 0) {
      try {
        await fsPromises.unlink(desktopConfigPath);
      } catch {
      }
    } else {
      const parsedKeys = Object.keys(parsed?.server || {});
      const defaultKeys = Object.keys(getDefaultDesktopConfig().server);
      const hasRemovedKeys = parsedKeys.some(k => !defaultKeys.includes(k));
      if (hasRemovedKeys) {
        await fsPromises.mkdir(serverConfigDir, { recursive: true });
        const data = YAML.stringify(diff);
        await fsPromises.writeFile(desktopConfigPath, data, 'utf8');
      }
    }
    return normalized;
  } catch {
    return getDefaultDesktopConfig();
  }
}

export async function saveDesktopConfig(config) {
  const normalized = normalizeConfig(config, { strict: true });
  const diff = getDiffConfig(normalized);
  if (Object.keys(diff).length === 0) {
    try {
      await fsPromises.unlink(desktopConfigPath);
    } catch {
    }
  } else {
    await fsPromises.mkdir(serverConfigDir, { recursive: true });
    const data = YAML.stringify(diff);
    await fsPromises.writeFile(desktopConfigPath, data, 'utf8');
  }
  return normalized;
}

export async function resetDesktopConfig() {
  try {
    await fsPromises.unlink(desktopConfigPath);
  } catch {
  }
  return getDefaultDesktopConfig();
}
