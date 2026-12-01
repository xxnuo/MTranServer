import { mkdirSync, renameSync, rmSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));

export function buildHyMt3Metal(required = false): string | null {
  const outputDir = path.join(root, 'dist/metal');
  const outputBin = path.join(outputDir, 'hy-mt3-metal-worker');
  const stagingDir = `${outputDir}.hy-mt3-build-${process.pid}`;

  try {
    if (process.platform !== 'darwin' || process.arch !== 'arm64') {
      throw new Error('Metal runtime requires macOS arm64');
    }
    const compiler = ['/usr/bin/clang++', process.env.CXX, 'clang++', 'c++']
      .filter((c): c is string => !!c)
      .find(cmd => spawnSync(cmd, ['--version'], { stdio: 'ignore' }).status === 0);
    if (!compiler) {
      throw new Error('clang++ compiler not found');
    }

    mkdirSync(stagingDir, { recursive: true });
    const stagedBin = path.join(stagingDir, 'hy-mt3-metal-worker');
    const source = path.join(root, 'native/hy-mt3/metal_llm.mm');
    const aneSource = path.join(root, 'native/hy-mt3/ane_accel.mm');

    const compile = spawnSync(
      compiler,
      [
        '-std=c++20',
        '-O3',
        '-Wall',
        '-Wextra',
        '-fobjc-arc',
        '-arch',
        'arm64',
        '-framework',
        'Metal',
        '-framework',
        'Foundation',
        '-framework',
        'CoreML',
        '-framework',
        'CoreVideo',
        '-framework',
        'IOSurface',
        source,
        aneSource,
        '-o',
        stagedBin,
      ],
      { encoding: 'utf8', timeout: 120_000 }
    );
    if (compile.status !== 0) {
      throw new Error(compile.error?.message || compile.stderr.trim() || compile.stdout.trim() || 'Metal compilation failed');
    }

    const sign = spawnSync('codesign', ['--force', '--sign', '-', stagedBin], { encoding: 'utf8' });
    if (sign.status !== 0) {
      throw new Error(sign.error?.message || sign.stderr.trim() || 'codesign failed');
    }

    const check = spawnSync(stagedBin, ['--check'], { encoding: 'utf8', timeout: 30_000 });
    if (check.status !== 0 || !check.stdout.trim().startsWith('GPU_RUNTIME_OK')) {
      throw new Error(check.error?.message || check.stderr.trim() || check.stdout.trim() || 'Metal self-check failed');
    }

    mkdirSync(outputDir, { recursive: true });
    renameSync(stagedBin, outputBin);
    rmSync(stagingDir, { recursive: true, force: true });
    console.log(`[hy-mt3-metal] Built ${path.relative(root, outputBin)} (${check.stdout.trim()})`);
    return outputBin;
  } catch (error) {
    rmSync(stagingDir, { recursive: true, force: true });
    if (required) throw error;
    console.warn(`[hy-mt3-metal] ${error}; CPU runtime remains available`);
    return null;
  }
}

if (import.meta.main) {
  buildHyMt3Metal(true);
}
