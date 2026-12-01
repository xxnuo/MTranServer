import { $ } from 'bun';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { buildCuda } from './build-cuda';
import { buildHyMt3Cuda } from './build-hy-mt3-cuda';
import { buildHyMt3Metal } from './build-hy-mt3-metal';
import { buildHyMt3Vulkan } from './build-hy-mt3-vulkan';
import { buildMetal } from './build-metal';
import { collectNative } from './collect-native';
import { verifyBundle } from './prepare-ort-macos-x64';

const RUNTIME_EXTERNALS = ['onnxruntime-node', '@sctg/sentencepiece-js'];
const LIB_EXTERNALS = [
  ...RUNTIME_EXTERNALS,
  'zstd-wasm-decoder',
  'express',
  'express-validator',
  'fzstd',
  'lru-cache',
  'swagger-ui-express',
];
const BOOTSTRAP_BANNER = "import './bootstrap-runtime.js';";

function runBun(args: string[]): void {
  const result = Bun.spawnSync([process.execPath, ...args], {
    stdio: ['inherit', 'inherit', 'inherit'],
  });
  if (result.exitCode !== 0) {
    throw new Error(`bun ${args.join(' ')} failed with exit code ${result.exitCode}`);
  }
}

function buildBundle(
  entrypoints: string[],
  options: { outdir?: string; outfile?: string; externals: string[]; minify?: boolean },
): void {
  const args = [
    'build',
    ...entrypoints,
    '--target',
    'node',
    '--format',
    'esm',
    '--banner',
    BOOTSTRAP_BANNER,
  ];
  if (options.outdir) args.push('--outdir', options.outdir);
  if (options.outfile) args.push('--outfile', options.outfile);
  if (options.minify) args.push('--minify');
  for (const pkg of options.externals) args.push('--external', pkg);
  runBun(args);
}

const args = new Set(Bun.argv.slice(2));
const isLib = args.has('--lib');
const isNode = args.has('--node') || args.has('--dev');
const isSingle = args.has('--single');
const isAll = args.has('--all') || (!isLib && !isNode && !isSingle);

if (args.has('--publish') && !process.env.MTRAN_NATIVE_ARTIFACT_DIR) {
  throw new Error('Publishing requires MTRAN_NATIVE_ARTIFACT_DIR with all six verified native artifacts');
}

if (isSingle || isAll) {
  throw new Error('ONNX builds currently support --node or --lib; native runtime packaging is required for standalone releases');
}

console.log('Cleaning dist...');
fs.rmSync('dist', { recursive: true, force: true });
fs.mkdirSync('dist', { recursive: true });

runBun(['run', 'scripts/build-native.ts']);
if (process.env.MTRAN_NATIVE_ARTIFACT_DIR) {
  collectNative(process.env.MTRAN_NATIVE_ARTIFACT_DIR, 'dist');
}

runBun(['build', 'scripts/prepare-ort-macos-x64.ts', '--target=node', '--packages=external', '--outfile=dist/prepare-ort-macos-x64.js']);
runBun(['build', 'scripts/bootstrap-runtime.ts', '--target=node', '--packages=external', '--outfile=dist/bootstrap-runtime.js']);

if (process.platform === 'darwin' && process.arch === 'x64' && !process.env.MTRAN_NATIVE_ARTIFACT_DIR) {
  const require = createRequire(import.meta.url);
  const ort = path.join(path.dirname(require.resolve('onnxruntime-node/package.json')), 'bin/napi-v6/darwin/x64');
  verifyBundle(ort);
  fs.cpSync(ort, 'dist/ort/darwin/x64', { recursive: true });
}

for (const dependency of ['gemmology', 'xsimd']) {
  const directory = `dist/licenses/${dependency}`;
  fs.mkdirSync(directory, { recursive: true });
  for (const filename of ['LICENSE', 'PROVENANCE.json']) {
    fs.copyFileSync(`native/ssru/third_party/${dependency}/${filename}`, `${directory}/${filename}`);
  }
}
fs.mkdirSync('dist/licenses/onnxruntime', { recursive: true });
fs.copyFileSync('native/onnx-async/LICENSE.onnxruntime', 'dist/licenses/onnxruntime/LICENSE');

buildMetal();
buildCuda();
buildHyMt3Metal(false);
buildHyMt3Cuda(false);
buildHyMt3Vulkan(false);

console.log('Building UI...');
if (!fs.existsSync('ui/node_modules')) {
  await $`cd ui && bun install`;
}
await $`cd ui && bun run build`;

console.log('Generating UI assets map...');
runBun(['run', 'scripts/gen-ui-assets.ts']);

console.log('Generating Swagger assets map...');
runBun(['run', 'scripts/gen-swagger-assets.ts']);

console.log('Generating routes and spec...');
runBun(['tsoa', 'spec-and-routes']);

buildBundle(['src/converter/worker.ts'], {
  outfile: 'dist/converter-worker.js',
  externals: RUNTIME_EXTERNALS,
});

if (isLib) {
  console.log('Building library...');
  buildBundle(['src/index.ts', 'src/main.ts'], {
    outdir: 'dist',
    externals: LIB_EXTERNALS,
  });
  runBun(['tsc', '-p', 'tsconfig.lib.json']);
  console.log('Build complete!');
  process.exit(0);
}

if (isNode) {
  console.log('Building for Node...');
  buildBundle(['src/main.ts', 'src/desktop.ts'], {
    outdir: 'dist',
    externals: RUNTIME_EXTERNALS,
    minify: true,
  });
  console.log('Build complete!');
  process.exit(0);
}
