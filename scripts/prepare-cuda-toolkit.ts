import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync } from 'node:fs';
import path from 'node:path';

const base = 'https://developer.download.nvidia.com/compute/cuda/redist';
const version = '13.5.0';
const manifestHash = '401529e951b845788177f999c0756c520c4d0db1cd4cd05c0a295e331884b596';
const [platform, destination] = Bun.argv.slice(2);
assert(['linux-x86_64', 'linux-sbsa', 'windows-x86_64', 'windows-arm64'].includes(platform) && destination,
  'Usage: bun scripts/prepare-cuda-toolkit.ts <NVIDIA platform> <destination>');

function run(command: string, args: string[]) {
  const result = spawnSync(command, args, { stdio: 'inherit' });
  assert.equal(result.status, 0, result.error?.message ?? `${command} failed (${result.status})`);
}

function download(relativePath: string, filename: string, sha256: string) {
  run('curl', ['--fail', '--silent', '--show-error', '--location', '--retry', '3', `${base}/${relativePath}`, '--output', filename]);
  const actual = createHash('sha256').update(readFileSync(filename)).digest('hex');
  assert.equal(actual, sha256, `CUDA checksum mismatch: ${relativePath}`);
}

mkdirSync(destination, { recursive: true });
const staging = mkdtempSync(path.join(destination, 'download-'));
const tar = process.platform === 'win32' ? path.join(process.env.SystemRoot!, 'System32/tar.exe') : 'tar';
try {
  const manifestFile = path.join(staging, 'manifest.json');
  download(`redistrib_${version}.json`, manifestFile, manifestHash);
  const manifest = JSON.parse(readFileSync(manifestFile, 'utf8'));
  for (const component of ['cuda_nvcc', 'cuda_crt', 'cuda_cudart', 'cccl', 'libnvvm']) {
    const entry = manifest[component][platform];
    const archive = path.join(staging, path.basename(entry.relative_path));
    download(entry.relative_path, archive, entry.sha256);
    run(tar, ['-xf', archive, '--strip-components', '1', '-C', destination]);
  }
  if (process.platform === 'linux' && !existsSync(path.join(destination, 'lib64'))) {
    // The redistributable archives use lib, while nvcc's linker profile uses lib64.
    symlinkSync('lib', path.join(destination, 'lib64'));
  }
} finally {
  rmSync(staging, { recursive: true, force: true });
}
