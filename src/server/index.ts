import express, { Express, Request, Response, NextFunction } from 'express';
import fs from 'fs/promises';
import { createServer } from 'node:http';
import swaggerUi from 'swagger-ui-express';
import {
  getConfig,
  setConfig,
  resetConfig,
  saveConfigFile,
  clearConfigFile,
  parseHyMt3Option,
  parseHyMt3MemLimitOption,
  parseHyMt3DeviceOption,
} from '@/config/index.js';
import * as logger from '@/logger/index.js';
import { initRecords } from '@/models/index.js';
import { cleanupAllEngines, getEngineRuntimes, warmupEngines } from '@/services/index.js';
import { cleanupLegacyBin } from '@/assets/index.js';
import {
  UnauthorizedError,
  cors,
  errorHandler,
  extractRequestToken,
  requestId,
  requestLogger,
  verifyApiToken,
} from '@/middleware/index.js';
import { RegisterRoutes } from '@/generated/routes.js';
import { handleDeeplxTranslate } from '@/controllers/plugins/deeplx.controller.js';
import { registerLlmRoutes, resolveLlmModelSpec } from '@/controllers/plugins/llm.controller.js';
import swaggerDocument from '@/generated/swagger.json';
import { uiStatic } from '@/middleware/ui.js';
import { swaggerStatic } from '@/middleware/swagger.js';
import { checkForUpdate } from '@/utils/update-checker.js';
import { VERSION } from '@/version';

const getDesktopControl = () => (globalThis as any).mtranDesktopControl;

function toNumber(value: unknown, fallback: number): number {
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function toBool(value: unknown, fallback: boolean): boolean {
  return typeof value === 'boolean' ? value : fallback;
}

function toString(value: unknown, fallback: string): string {
  return typeof value === 'string' ? value : fallback;
}

export function getSettingsPayload() {
  const current = getConfig();
  return {
    config: {
      locale: 'system',
      server: {
        host: current.host,
        port: Number(current.port),
        logLevel: current.logLevel,
        enableWebUI: current.enableWebUI,
        enableOfflineMode: current.enableOfflineMode,
        workerIdleTimeout: current.workerIdleTimeout,
        workersPerLanguage: current.workersPerLanguage,
        apiToken: current.apiToken,
        logDir: current.logDir,
        logToFile: current.logToFile,
        logConsole: current.logConsole,
        logRequests: current.logRequests,
        maxSentenceLength: current.maxSentenceLength,
        fullwidthZhPunctuation: current.fullwidthZhPunctuation,
        checkUpdate: current.checkUpdate,
        cacheSize: current.cacheSize,
        fast: current.fast,
        hyMt3: current.hyMt3,
        hyMt3MemLimit: current.hyMt3MemLimit,
        hyMt3Device: current.hyMt3Device,
        hyMt3Url: current.hyMt3Url,
        modelDir: current.modelDir,
        configDir: current.configDir,
      },
    },
    status: 'running',
    version: VERSION,
    engines: getEngineRuntimes(),
  };
}

function applyServerConfig(input: Record<string, unknown>) {
  const current = getConfig();
  const next = {
    host: toString(input.host, current.host),
    port: String(toNumber(input.port, Number(current.port))),
    logLevel: toString(input.logLevel, current.logLevel),
    enableWebUI: toBool(input.enableWebUI, current.enableWebUI),
    enableOfflineMode: toBool(input.enableOfflineMode, current.enableOfflineMode),
    workerIdleTimeout: toNumber(input.workerIdleTimeout, current.workerIdleTimeout),
    workersPerLanguage: toNumber(input.workersPerLanguage, current.workersPerLanguage),
    apiToken: toString(input.apiToken, current.apiToken),
    logDir: toString(input.logDir, current.logDir),
    logToFile: toBool(input.logToFile, current.logToFile),
    logConsole: toBool(input.logConsole, current.logConsole),
    logRequests: toBool(input.logRequests, current.logRequests),
    maxSentenceLength: toNumber(input.maxSentenceLength, current.maxSentenceLength),
    fullwidthZhPunctuation: toBool(input.fullwidthZhPunctuation, current.fullwidthZhPunctuation),
    checkUpdate: toBool(input.checkUpdate, current.checkUpdate),
    cacheSize: toNumber(input.cacheSize, current.cacheSize),
    fast: toBool(input.fast, toBool(input.lexicalShortlist, current.fast)),
    hyMt3: input.hyMt3 !== undefined ? parseHyMt3Option(input.hyMt3) : current.hyMt3,
    hyMt3MemLimit: input.hyMt3MemLimit !== undefined
      ? parseHyMt3MemLimitOption(input.hyMt3MemLimit, current.hyMt3MemLimit)
      : current.hyMt3MemLimit,
    hyMt3Device: input.hyMt3Device !== undefined
      ? parseHyMt3DeviceOption(input.hyMt3Device)
      : current.hyMt3Device,
    hyMt3Url: input.hyMt3Url !== undefined
      ? toString(input.hyMt3Url, current.hyMt3Url).trim()
      : current.hyMt3Url,
    modelDir: toString(input.modelDir, current.modelDir),
    configDir: toString(input.configDir, current.configDir),
  };
  setConfig(next);
  saveConfigFile(next);
  logger.setLogLevel(next.logLevel as any);
}

function scheduleDesktopRestart(res: Response, control: any) {
  if (typeof control?.triggerRestart !== 'function') return;
  let triggered = false;
  const runRestart = () => {
    if (triggered) return;
    triggered = true;
    setImmediate(() => {
      Promise.resolve(control.triggerRestart()).catch((error: unknown) => {
        logger.error(`Failed to restart desktop server: ${error}`);
      });
    });
  };
  res.once('finish', runRestart);
  res.once('close', runRestart);
}

function registerSettingsRoutes(app: Express) {
  app.get('/ui/api/settings', async (_, res, next) => {
    try {
      const control = getDesktopControl();
      if (control?.getConfig) {
        const payload = await control.getConfig();
        res.json({ ...payload, engines: getEngineRuntimes() });
        return;
      }
      res.json(getSettingsPayload());
    } catch (error) {
      next(error);
    }
  });

  app.post('/ui/api/settings/apply', async (req, res, next) => {
    try {
      const control = getDesktopControl();
      if (control?.applyConfig) {
        const canDefer = typeof control.triggerRestart === 'function';
        const payload = await control.applyConfig(
          req.body?.config || req.body,
          canDefer ? { deferRestart: true } : undefined,
        );
        if (canDefer && payload?.restarting) {
          res.setHeader('Connection', 'close');
          scheduleDesktopRestart(res, control);
        }
        res.json(payload);
        return;
      }
      const input = req.body?.config?.server || req.body?.server || {};
      applyServerConfig(input);
      res.json(getSettingsPayload());
    } catch (error) {
      next(error);
    }
  });

  app.post('/ui/api/settings/reset', async (_, res, next) => {
    try {
      const control = getDesktopControl();
      if (control?.resetConfig) {
        const canDefer = typeof control.triggerRestart === 'function';
        const payload = await control.resetConfig(canDefer ? { deferRestart: true } : undefined);
        if (canDefer && payload?.restarting) {
          res.setHeader('Connection', 'close');
          scheduleDesktopRestart(res, control);
        }
        res.json(payload);
        return;
      }
      clearConfigFile();
      resetConfig();
      res.json(getSettingsPayload());
    } catch (error) {
      next(error);
    }
  });

  app.post('/ui/api/settings/restart', async (_, res, next) => {
    try {
      const control = getDesktopControl();
      if (control?.restartServer) {
        const canDefer = typeof control.triggerRestart === 'function';
        const payload = await control.restartServer(canDefer ? { deferRestart: true } : undefined);
        if (canDefer && payload?.restarting) {
          res.setHeader('Connection', 'close');
          scheduleDesktopRestart(res, control);
        }
        res.json(payload);
        return;
      }
      res.json(getSettingsPayload());
    } catch (error) {
      next(error);
    }
  });
}

function parseOptionalBoolean(value: unknown): boolean | undefined {
  if (typeof value === 'boolean') return value;
  if (value === 'true' || value === '1' || value === 1) return true;
  if (value === 'false' || value === '0' || value === 0) return false;
  return undefined;
}

function validationError(message: string) {
  return Object.assign(new Error(message), { status: 422 });
}

function validateTranslateBody(
  body: unknown,
  allowedKeys: Set<string>
): { from: string; to: string; html: boolean; record: Record<string, unknown> } {
  if (!body || typeof body !== 'object' || Array.isArray(body)) {
    throw validationError('Invalid request body');
  }
  const record = body as Record<string, unknown>;
  const { from, to, html: rawHtml } = record;
  if (typeof from !== 'string' || typeof to !== 'string') {
    throw validationError('Invalid request parameters');
  }
  let html = false;
  if (rawHtml !== undefined) {
    const coerced = parseOptionalBoolean(rawHtml);
    if (coerced === undefined) throw validationError('Invalid html parameter');
    html = coerced;
  }
  for (const key in record) {
    if (!allowedKeys.has(key)) {
      throw validationError(`Excess property '${key}' is not allowed`);
    }
  }
  return { from, to, html, record };
}

function registerHotTranslateRoutes(app: Express) {
  let cachedHotDeps: {
    utils: typeof import('@/utils/index.js');
    services: typeof import('@/services/index.js');
  } | undefined;
  const loadHotDeps = async () => {
    if (cachedHotDeps) return cachedHotDeps;
    const [utils, services] = await Promise.all([
      import('@/utils/index.js'),
      import('@/services/index.js'),
    ]);
    return cachedHotDeps = { utils, services };
  };

  const singleAllowedKeys = new Set(['from', 'to', 'text', 'html', 'glossary', 'context', 'model']);
  const batchAllowedKeys = new Set(['from', 'to', 'texts', 'html', 'glossary', 'context', 'model']);

  const extractTranslateRequestOptions = (record: Record<string, unknown>, from: string, to: string) => {
    const rawGlossary = record.glossary;
    const rawContext = record.context;
    const rawModel = record.model;
    if (rawContext !== undefined && typeof rawContext !== 'string') {
      throw validationError('Invalid context parameter');
    }
    if (rawGlossary !== undefined && (!rawGlossary || typeof rawGlossary !== 'object')) {
      throw validationError('Invalid glossary parameter');
    }
    if (rawModel !== undefined && typeof rawModel !== 'string') {
      throw validationError('Invalid model parameter');
    }
    const modelStr = typeof rawModel === 'string' ? rawModel.trim() : '';
    const modelSpec = modelStr ? resolveLlmModelSpec(modelStr, getConfig()) : undefined;
    const effectiveFrom = from === 'auto' && modelSpec?.modelFrom ? modelSpec.modelFrom : from;
    const effectiveTo = modelSpec?.modelTo ?? to;
    if (!modelSpec && rawGlossary === undefined && rawContext === undefined) {
      return { from: effectiveFrom, to: effectiveTo, serviceOptions: undefined };
    }
    return {
      from: effectiveFrom,
      to: effectiveTo,
      serviceOptions: {
        ...(modelSpec ? { backend: modelSpec.backend, ...(modelSpec.variantSpec ? { variantSpec: modelSpec.variantSpec } : {}) } : {}),
        ...(rawGlossary !== undefined ? { glossary: rawGlossary as Record<string, string> } : {}),
        ...(rawContext !== undefined ? { context: rawContext } : {}),
      },
    };
  };

  const verifyHotAuth = (req: Request) => {
    const token = extractRequestToken(req, { allowRawAuth: true });
    if (!verifyApiToken(token)) {
      throw new UnauthorizedError();
    }
  };

  // Direct hot handlers bypass tsoa ExpressTemplateService validation + Promise.any auth per request.
  app.post('/translate', async (req: Request, res: Response, next: NextFunction) => {
    try {
      verifyHotAuth(req);
      const { from, to, html, record } = validateTranslateBody(req.body, singleAllowedKeys);
      if (typeof record.text !== 'string') {
        throw validationError('Invalid request parameters');
      }
      const { from: rawFrom, to: rawTo, serviceOptions } = extractTranslateRequestOptions(record, from, to);
      const { utils, services } = cachedHotDeps ?? await loadHotDeps();
      const fromNorm = utils.NormalizeLanguageCode(rawFrom);
      const toNorm = utils.NormalizeLanguageCode(rawTo);
      const result = serviceOptions
        ? await services.translateWithPivot(fromNorm, toNorm, record.text, html, serviceOptions)
        : await services.translateWithPivot(fromNorm, toNorm, record.text, html);
      res.json({ result });
    } catch (error) {
      next(error);
    }
  });

  app.post('/translate/batch', async (req: Request, res: Response, next: NextFunction) => {
    try {
      verifyHotAuth(req);
      const { from, to, html, record } = validateTranslateBody(req.body, batchAllowedKeys);
      const texts = record.texts;
      if (!Array.isArray(texts)) {
        throw validationError('Invalid request parameters');
      }
      for (let i = 0; i < texts.length; i++) {
        if (typeof texts[i] !== 'string') throw validationError('Invalid texts item');
      }
      const { from: rawFrom, to: rawTo, serviceOptions } = extractTranslateRequestOptions(record, from, to);
      const { utils, services } = cachedHotDeps ?? await loadHotDeps();
      const fromNorm = utils.NormalizeLanguageCode(rawFrom);
      const toNorm = utils.NormalizeLanguageCode(rawTo);
      const results = serviceOptions
        ? await services.translateBatchWithPivot(fromNorm, toNorm, texts as string[], html, serviceOptions)
        : await services.translateBatchWithPivot(fromNorm, toNorm, texts as string[], html);
      res.json({ results });
    } catch (error) {
      next(error);
    }
  });
}

export function createApp(): Express {
  const config = getConfig();
  const app = express();

  app.use(requestId());
  app.use(express.json({ limit: config.maxBodySize }));
  app.use(cors());
  if (config.logRequests) {
    app.use(requestLogger());
  }

  registerSettingsRoutes(app);
  registerHotTranslateRoutes(app);
  registerLlmRoutes(app);
  RegisterRoutes(app);

  const handleDeeplxRoute = (withPathToken: boolean) => async (req: Request, res: Response, next: NextFunction) => {
    try {
      const rawToken = withPathToken ? req.params.token : undefined;
      const pathToken = Array.isArray(rawToken) ? rawToken[0] : rawToken;
      const authorization = typeof req.headers.authorization === 'string' ? req.headers.authorization : undefined;
      const q = req.query as Record<string, unknown>;
      const tokenQuery = typeof q.token === 'string' ? q.token : undefined;
      const result = await handleDeeplxTranslate(req.body, { pathToken, authorization, tokenQuery });
      res.json(result);
    } catch (error) {
      next(error);
    }
  };

  app.post('/deeplx/translate', handleDeeplxRoute(false));
  app.post('/deeplx/:token/translate', handleDeeplxRoute(true));
  app.post('/:token/translate', handleDeeplxRoute(true));

  app.use('/ui', (req: Request, res: Response, next: NextFunction) => {
    if (req.originalUrl === '/ui') {
      return res.redirect(301, '/ui/');
    }
    next();
  }, uiStatic);

  app.use('/docs', (req: Request, res: Response, next: NextFunction) => {
    if (req.originalUrl === '/docs') {
      return res.redirect(301, '/docs/');
    }
    next();
  }, swaggerStatic, swaggerUi.serve, swaggerUi.setup(swaggerDocument));

  app.get('/', (_, res) => res.redirect(301, '/ui/'));
  app.use((_, res) => res.status(404).send('404'));
  app.use(errorHandler());

  return app;
}

export async function startServer({ handleSignals = true, signal, warmup = false }: { handleSignals?: boolean; signal?: AbortSignal; warmup?: boolean } = {}) {
  const config = getConfig();
  const app = createApp();
  const server = createServer(app);
  const listening = new AbortController();
  let stopping: Promise<void> | undefined;

  const stop = () => stopping ??= (async () => {
    logger.info('Shutting down server...');
    listening.abort(signal?.aborted ? signal.reason : new Error('Server startup interrupted by shutdown'));
    try {
      await new Promise<void>((resolve) => {
        server.close(() => resolve());
        server.closeIdleConnections?.();
        server.closeAllConnections?.();
      });
      await cleanupAllEngines();
    } finally {
      signal?.removeEventListener('abort', abort);
      process.off('SIGINT', shutdown);
      process.off('SIGTERM', shutdown);
    }
    logger.info('Server shutdown complete');
  })();

  const abort = () => { void stop().catch(error => logger.error(`Server shutdown failed: ${error}`)); };
  let shuttingDown = false;
  const shutdown = async () => {
    if (shuttingDown) return;
    shuttingDown = true;
    const timeout = setTimeout(() => {
      logger.error('Forced shutdown after timeout');
      process.exit(1);
    }, 10000);
    try { await stop(); }
    finally { clearTimeout(timeout); }
    process.exit(0);
  };

  if (handleSignals) {
    process.on('SIGINT', shutdown);
    process.on('SIGTERM', shutdown);
  }
  signal?.addEventListener('abort', abort, { once: true });
  if (signal?.aborted) abort();

  try {
    listening.signal.throwIfAborted();
    logger.info('Initializing MTranServer...');
    await fs.mkdir(config.modelDir, { recursive: true });
    listening.signal.throwIfAborted();
    await fs.mkdir(config.configDir, { recursive: true });
    listening.signal.throwIfAborted();
    await cleanupLegacyBin(config.configDir);
    listening.signal.throwIfAborted();
    logger.info('Initializing model records...');
    await initRecords();
    listening.signal.throwIfAborted();
    if (warmup) {
      await warmupEngines();
      listening.signal.throwIfAborted();
    }
    await new Promise<void>((resolve, reject) => {
      const clear = () => { server.off('error', failed); server.off('close', closed); };
      const failed = (error: Error) => { clear(); reject(error); };
      const closed = () => failed(new Error('Server startup interrupted by shutdown'));
      server.once('error', failed);
      server.once('close', closed);
      server.listen({ port: parseInt(config.port), host: config.host, signal: listening.signal }, () => {
        clear();
        resolve();
      });
    });
    listening.signal.throwIfAborted();
  } catch (error) {
    await stop();
    throw error;
  }

  logger.important(`MTranServer v${VERSION} is running!`);
  logger.important(`Web UI: http://${config.host}:${config.port}/ui/`);
  logger.important(`Swagger Docs: http://${config.host}:${config.port}/docs/`);
  logger.important(`Log level set to: ${config.logLevel}`);

  if (config.checkUpdate && !config.enableOfflineMode) {
    checkForUpdate();
  }

  return { server, stop };
}

export async function run() {
  const { server } = await startServer({ handleSignals: true });
  return server;
}
