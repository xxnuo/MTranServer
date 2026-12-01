import { existsSync, mkdirSync, renameSync, rmSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));

function findNvcc(): string | null {
  const candidates = [
    process.env.NVCC,
    'nvcc',
    '/opt/cuda/bin/nvcc',
    '/usr/local/cuda/bin/nvcc',
    ...(process.platform === 'win32' && process.env.CUDA_PATH
      ? [path.join(process.env.CUDA_PATH, 'bin/nvcc.exe')]
      : []),
  ].filter((c): c is string => !!c);

  for (const cmd of candidates) {
    const res = spawnSync(cmd, ['--version'], { stdio: 'ignore' });
    if (res.status === 0) return cmd;
  }
  return null;
}

function detectCudaArchFlags(): string[] {
  const override = process.env.HY_MT3_CUDA_ARCH?.trim();
  if (override) {
    const items = override
      .split(',')
      .map(s => s.trim())
      .filter(Boolean);
    if (items.length === 1) {
      const arch = items[0];
      return [
        arch.startsWith('-arch') || arch.startsWith('--generate-code') || arch.startsWith('-gencode')
          ? arch
          : `-arch=${arch}`,
      ];
    }
    const flags: string[] = [];
    for (const arch of items) {
      if (arch.startsWith('-arch') || arch.startsWith('--generate-code') || arch.startsWith('-gencode')) {
        flags.push(arch);
      } else if (/^sm_\d+[a-z]*$/.test(arch)) {
        const cap = arch.slice(3);
        flags.push(`-gencode=arch=compute_${cap},code=${arch}`);
      } else {
        flags.push(`-arch=${arch}`);
      }
    }
    return flags;
  }
  if (process.env.HY_MT3_CUDA_SKIP_CHECK === '1') {
    return ['75', '80', '86', '87', '89', '90', '100', '110', '120', '121'].map(
      cap => `-gencode=arch=compute_${cap},code=sm_${cap}`,
    );
  }
  const smi = spawnSync('nvidia-smi', ['--query-gpu=compute_cap', '--format=csv,noheader'], {
    encoding: 'utf8',
  });
  if (smi.status === 0) {
    const caps = smi.stdout
      .split(/\r?\n/)
      .map(line => line.trim().replace('.', ''))
      .filter(line => /^\d+$/.test(line));
    if (caps.length > 0) {
      return [`-arch=sm_${caps[0]}`];
    }
  }
  return ['-arch=native'];
}

export function buildHyMt3Cuda(required = false): string | null {
  const outputDir = path.join(root, 'dist/cuda');
  const workerName = process.platform === 'win32' ? 'hy-mt3-cuda-worker.exe' : 'hy-mt3-cuda-worker';
  const outputBin = path.join(outputDir, workerName);
  const stagingDir = `${outputDir}.hy-mt3-build-${process.pid}`;

  try {
    const nvcc = findNvcc();
    if (!nvcc) {
      throw new Error('nvcc not found (set NVCC or install CUDA Toolkit)');
    }
    mkdirSync(stagingDir, { recursive: true });
    const stagedBin = path.join(stagingDir, workerName);
    const source = path.join(root, 'native/hy-mt3/cuda_llm.cu');
    const archFlags = detectCudaArchFlags();

    const compile = spawnSync(
      nvcc,
      ['-O3', '-std=c++17', '--cudart=static',
        ...(process.platform === 'win32' ? ['-Xcompiler=/MT'] : []), ...archFlags, source, '-o', stagedBin],
      { encoding: 'utf8', timeout: 600_000 }
    );
    if (compile.status !== 0) {
      throw new Error(compile.error?.message || compile.stderr.trim() || compile.stdout.trim() || 'nvcc compilation failed');
    }

    let checkOut = 'check skipped';
    if (process.env.HY_MT3_CUDA_SKIP_CHECK !== '1') {
      const check = spawnSync(stagedBin, ['--check'], { encoding: 'utf8', timeout: 30_000 });
      if (check.status !== 0 || !check.stdout.trim().startsWith('GPU_RUNTIME_OK')) {
        throw new Error(check.error?.message || check.stderr.trim() || check.stdout.trim() || 'CUDA self-check failed');
      }
      checkOut = check.stdout.trim();
    }

    mkdirSync(outputDir, { recursive: true });
    renameSync(stagedBin, outputBin);
    rmSync(stagingDir, { recursive: true, force: true });
    console.log(`[hy-mt3-cuda] Built ${path.relative(root, outputBin)} (${checkOut})`);
    return outputBin;
  } catch (error) {
    rmSync(stagingDir, { recursive: true, force: true });
    if (required) throw error;
    console.warn(`[hy-mt3-cuda] ${error}; CPU runtime remains available`);
    return null;
  }
}

if (import.meta.main) {
  buildHyMt3Cuda(true);
}
