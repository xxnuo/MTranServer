import { NormalizeLanguageCode } from '@/utils/index.js';

export type GetLanguagePairsFn = () => string[];

export function formatLanguageRows(pairs: string[], filterArg?: string): string[] {
  const filter = filterArg && !filterArg.startsWith('-') ? NormalizeLanguageCode(filterArg) : null;
  const rows: string[] = ['Available language pairs:'];
  let currentRow = '';
  for (const pair of [...pairs].sort()) {
    const [from, to] = pair.split('_');
    if (filter && NormalizeLanguageCode(from) !== filter && NormalizeLanguageCode(to) !== filter) {
      continue;
    }

    if (currentRow.length > 80) {
      rows.push(currentRow);
      currentRow = '';
    }
    currentRow += pair + '  ';
  }
  if (currentRow) rows.push(currentRow);
  return rows;
}

export async function runLanguagesCommand(
  getLanguagePairs: GetLanguagePairsFn,
  argv: string[] = process.argv
): Promise<void> {
  const argIndex = argv.findIndex(a => a === '--languages' || a === '--language');
  const filterArg = argIndex >= 0 ? argv[argIndex + 1] : undefined;
  for (const line of formatLanguageRows(getLanguagePairs(), filterArg)) {
    console.log(line);
  }
}

export async function LanguagesCommand(getLanguagePairs: GetLanguagePairsFn) {
  await runLanguagesCommand(getLanguagePairs);
  process.exit(0);
}