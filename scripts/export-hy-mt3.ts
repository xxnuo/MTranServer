import path from 'node:path';
import { exportHyMt3Model } from '../src/hy-mt3/exporter.js';

function getFlagValue(argv: string[], flag: string): string | undefined {
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === flag && i + 1 < argv.length) {
      return argv[i + 1];
    }
    if (arg.startsWith(`${flag}=`)) {
      return arg.slice(flag.length + 1);
    }
  }
  return undefined;
}

function printHelp(): void {
  console.log(`Usage: bun scripts/export-hy-mt3.ts [options]

Options:
  --input <path|variant>   Local GGUF file path or variant name
  --variant <name>         Model variant: 1.8b (default Q8_0), 7b, 30b
  --output <dir>           Output package directory (default: ./dist-hy-mt3/hy-mt3-<variant>)
  --expert-bits <2|4>      MoE expert quantization bits (2 or 4)
  --cache-dir <dir>        Directory to cache downloaded GGUF files
  --help                   Show this help message`);
}

const argv = process.argv.slice(2);
if (argv.includes('--help') || argv.includes('-h')) {
  printHelp();
  process.exit(0);
}

const input = getFlagValue(argv, '--input');
const variant = getFlagValue(argv, '--variant') ?? (input ? undefined : '1.8b');
const expertBitsRaw = getFlagValue(argv, '--expert-bits');
const expertBits = expertBitsRaw === '2' ? 2 : expertBitsRaw === '4' ? 4 : undefined;
const cacheDir = getFlagValue(argv, '--cache-dir');
const resolvedVariant = variant ?? 'custom';
const outputDir = path.resolve(
  getFlagValue(argv, '--output') ?? path.join('dist-hy-mt3', `hy-mt3-${resolvedVariant}`)
);

const manifest = await exportHyMt3Model({
  input,
  variant,
  outputDir,
  expertBits,
  cacheDir,
});

console.log(
  JSON.stringify(
    {
      outputDir,
      identity: manifest.identity,
      variant: manifest.variant,
      arch: manifest.arch,
      hasGpuOnnx: manifest.hasGpuOnnx,
      files: manifest.files,
      tensorCount: Object.keys(manifest.tensors).length,
    },
    null,
    2
  )
);
