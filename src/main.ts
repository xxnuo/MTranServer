#!/usr/bin/env node

import * as logger from '@/logger/index.js';
import { DownloadCommand, isHyMt3OnlyDownloadArgv } from './server/download';
import { LanguagesCommand } from './server/languages';

if (process.argv.includes('--help') || process.argv.includes('-h')) {
  console.log(`
MTranServer - Machine Translation Server

Usage: mtranserver [options]

Options:
  --host <ip>              Server host address (default: 0.0.0.0)
  --port <port>            Server port (default: 8989)
  --log-level <level>      Log level (debug, info, warn, error) (default: warn)
  --config-dir <path>      Config directory
  --model-dir <path>       Model directory
  --log-dir <path>         Log directory
  --ui / --no-ui           Enable/Disable web UI (default: true)
  --offline                Enable offline mode (default: false)
  --worker-idle-timeout    Worker idle timeout in seconds (default: 60)
  --workers-per-language <count>  Workers per language pair (default: 0, auto)
  --max-sentence-length <length>  Text splitting limit (default: 512)
  --cache-size <count>      Cached translation results (default: 1000; 0 disables caching)
  --fullwidth-zh-punctuation  Fullwidth punctuation for Chinese output (default: true)
  --fast / --no-fast       Faster translation, but may reduce accuracy; falls back without lex (default: false)
  --lexical-shortlist / --no-lexical-shortlist  Compatibility aliases for --fast / --no-fast
  --hy-mt3 [variant|path]  Enable Hy-MT3 LLM engine (default: false; bare flag uses 1.8b)
  --no-hy-mt3              Disable Hy-MT3 LLM engine
  --hy-mt3-mem-limit <mb>  Memory limit in MB for Hy-MT3 mmap experts (default: 0, unlimited)
  --hy-mt3-device <mode>   Hy-MT3 device: auto, cpu, gpu, cuda, metal, webgpu, dml (default: auto)
  --hy-mt3-url <url>       Base URL for pre-exported Hy-MT3 ONNX packages
  --api-token <token>      API access token
  --log-to-file            Enable logging to file (default: false)
  --log-requests           Log translation requests (default: false)
  --log-console            Enable logging to console (default: true)
  --no-log-console         Disable logging to console
  --check-update / --no-check-update  Enable/Disable update check (default: true)

Commands:
  --download <pairs...>    Download and prepare translation files (e.g., --download en_zh zh_en, or --download hy-mt3)
  --language / --languages [filter] List available language pairs

Environment Variables:
  MT_HOST, MT_PORT, MT_LOG_LEVEL, MT_CONFIG_DIR, MT_MODEL_DIR,
  MT_LOG_DIR, MT_ENABLE_UI, MT_OFFLINE, MT_WORKER_IDLE_TIMEOUT,
  MT_WORKERS_PER_LANGUAGE, MT_MAX_SENTENCE_LENGTH, MT_CACHE_SIZE, MT_API_TOKEN,
  MT_LOG_TO_FILE, MT_LOG_CONSOLE, MT_LOG_REQUESTS, MT_CHECK_UPDATE,
  MT_FULLWIDTH_ZH_PUNCTUATION, MT_FAST, MT_LEXICAL_SHORTLIST (alias of MT_FAST),
  MT_HY_MT3, MT_HY_MT3_MEM_LIMIT, MT_HY_MT3_DEVICE, MT_HY_MT3_URL,
  MT_NATIVE_SSRU (CPU default: enabled; set 0 to disable)
`);
  process.exit(0);
}

if (process.argv.includes('--languages') || process.argv.includes('--language') || process.argv.includes('--download')) {
  try {
    const models = await import('@/models/index.js');
    try {
      await models.initRecords();
    } catch (error) {
      if (!isHyMt3OnlyDownloadArgv(process.argv)) {
        throw error;
      }
      logger.warn(`Continuing Hy-MT3 download without Bergamot records.json: ${error}`);
    }

    const records = models.globalRecords ?? { data: [] };
    if (!models.globalRecords && !process.argv.includes('--download')) {
      throw new Error('Failed to Initialize records');
    }

    if (process.argv.includes('--languages') || process.argv.includes('--language')) {
      await LanguagesCommand(models.getLanguagePairs);
    }

    if (process.argv.includes('--download')) {
      await DownloadCommand(records, models.downloadModel);
    }

  } catch (error) {
    logger.fatal('Error:', error);
    process.exit(1);
  }
}

process.on('uncaughtException', (error) => {
  logger.fatal('Uncaught Exception:', error);
});

process.on('unhandledRejection', (reason, promise) => {
  logger.error('Unhandled Rejection at:', promise, 'reason:', reason);
});

const { run } = await import('@/server/index.js');
run().catch(error => {
  logger.fatal('Failed to start server:', error);
});
