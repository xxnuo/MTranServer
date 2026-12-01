import { getConfig, getEffectiveHyMt3Device, parseHyMt3FromArgv } from '@/config/index.js';
import { prepareHyMt3Model } from '@/hy-mt3-bridge.js';
import * as logger from '@/logger/index.js';
import { RecordsData } from '@/models';
import { NormalizeLanguageCode } from '@/utils/index.js';

export type DownloadModelFn = (to: string, from: string) => Promise<unknown>;

export function parseHyMt3DownloadSpec(arg: string, defaultSpec: string | false = false): string | null {
  const trimmed = arg.trim();
  const lower = trimmed.toLowerCase();
  if (lower === 'hy-mt3' || lower === 'hy-mt') {
    return typeof defaultSpec === 'string' && defaultSpec ? defaultSpec : '1.8b';
  }
  if (lower.startsWith('hy-mt3-')) {
    const suffix = trimmed.slice('hy-mt3-'.length).trim();
    return suffix || '1.8b';
  }
  if (lower.startsWith('hy-mt-')) {
    const suffix = trimmed.slice('hy-mt-'.length).trim();
    return suffix || '1.8b';
  }
  return null;
}

function getDownloadArgs(argv: string[]): string[] {
  const downloadIndex = argv.indexOf('--download');
  if (downloadIndex < 0) return [];
  const args: string[] = [];
  for (let i = downloadIndex + 1; i < argv.length; i++) {
    const arg = argv[i];
    if (arg.startsWith('-')) break;
    args.push(arg);
  }
  return args;
}

export function isHyMt3OnlyDownloadArgv(argv: string[]): boolean {
  if (!argv.includes('--download')) return false;
  const inputArgs = getDownloadArgs(argv);
  if (inputArgs.length === 0) {
    return Boolean(parseHyMt3FromArgv(argv).value || getConfig().hyMt3);
  }
  return inputArgs.every(arg => parseHyMt3DownloadSpec(arg) !== null);
}

export async function runDownloadCommand(
  globalRecords: RecordsData,
  downloadModel: DownloadModelFn,
  argv: string[] = process.argv
): Promise<number> {
  const inputArgs = getDownloadArgs(argv);
  const config = getConfig();
  const cliHyMt3 = parseHyMt3FromArgv(argv);
  const effectiveHyMt3 = cliHyMt3.found ? cliHyMt3.value : config.hyMt3;

  const hyMt3Specs: string[] = [];
  const inputPairs: string[] = [];

  for (const arg of inputArgs) {
    const hySpec = parseHyMt3DownloadSpec(arg, effectiveHyMt3);
    if (hySpec !== null) {
      hyMt3Specs.push(hySpec);
    } else {
      inputPairs.push(arg);
    }
  }

  if (inputArgs.length === 0) {
    if (effectiveHyMt3) {
      hyMt3Specs.push(effectiveHyMt3);
    } else {
      logger.error('Please specify at least one language pair (e.g., --download en-zh)');
      return 1;
    }
  }

  for (const spec of new Set(hyMt3Specs)) {
    logger.info(`Preparing Hy-MT3 model (${spec})...`);
    await prepareHyMt3Model({
      spec,
      modelDir: config.modelDir,
      offline: config.enableOfflineMode,
      device: getEffectiveHyMt3Device(config.hyMt3Device),
      url: config.hyMt3Url || undefined,
    });
  }

  if (inputPairs.length === 0) {
    return 0;
  }

  const availablePairs: { from: string; to: string }[] = [];
  const recordsData = globalRecords.data;

  for (const inputPair of inputPairs) {
    const delimiter = inputPair.includes('_') ? '_' : '-';
    const parts = inputPair.split(delimiter);

    if (parts.length !== 2) {
      logger.warn(`Invalid language pair: ${inputPair}. Use format from-to or from_to.`);
      continue;
    }

    const fromLang = NormalizeLanguageCode(parts[0]);
    const toLang = NormalizeLanguageCode(parts[1]);

    const exactMatch = recordsData.find(r =>
      NormalizeLanguageCode(r.sourceLanguage) === fromLang &&
      NormalizeLanguageCode(r.targetLanguage) === toLang
    );

    if (exactMatch) {
      availablePairs.push({ from: exactMatch.sourceLanguage, to: exactMatch.targetLanguage });
    } else {
      logger.warn(`Could not find model for pair: ${inputPair} (normalized: ${fromLang}_${toLang})`);
    }
  }

  if (availablePairs.length === 0) {
    logger.warn('No valid models found to download.');
  } else {
    logger.info(`Found ${availablePairs.length} pair(s) to download...`);
    const unique = availablePairs.filter((v, i, a) => a.findIndex(t => t.from === v.from && t.to === v.to) === i);

    for (const pair of unique) {
      await downloadModel(pair.to, pair.from);
    }
  }
  return 0;
}

export async function DownloadCommand(globalRecords: RecordsData, downloadModel: DownloadModelFn) {
  const code = await runDownloadCommand(globalRecords, downloadModel);
  process.exit(code);
}
