import { createHash } from 'node:crypto';
import { readFileSync, readdirSync } from 'node:fs';
import path from 'node:path';

export function nativeInputHashes(root = process.cwd()): Record<string, string> {
  const files = ['scripts/build-native.ts', 'scripts/build-portable-native.sh', 'native/ssru/Dockerfile.portable',
    'scripts/native-inputs.ts', 'scripts/verify-ssru-platform.ts',
    'scripts/ssru-platform-models.json', 'src/converter/graph.ts', 'src/converter/release.ts'];
  const optionalFiles = ['scripts/build-hy-mt3-cuda.ts', 'scripts/build-hy-mt3-metal.ts', 'scripts/build-hy-mt3-vulkan.ts', 'src/core/native-llm.ts'];
  for (const f of optionalFiles) files.push(f);
  const sources = new Set([
    'addon.cc', 'ssru_op.cc', 'ssru.cc', 'encoder.cc', 'ops.cc', 'pcore_pool.cc',
    'packed.cc', 'packed_vnni.cc', 'packed_avx512vnni.cc',
    'llm_ops.cc', 'llm_ops_avx2.cc', 'llm_ops_vnni.cc', 'llm_ops_avx512.cc',
    'llm_ops_arm64.cc', 'llm_ops_arm64_dotprod.cc', 'llm_ops_arm64_i8mm.cc',
    'cpu_llm.cc', 'llm_session.cc',
    'cuda_llm.cu', 'metal_llm.mm', 'vulkan_llm.cc',
  ]);
  function visit(directory: string) {
    for (const entry of readdirSync(path.join(root, directory), { withFileTypes: true })) {
      const name = `${directory}/${entry.name}`;
      if (entry.isDirectory() && !entry.name.startsWith('.')) visit(name);
      else if (entry.isFile() && (/\.(h|hpp)$/.test(entry.name) || sources.has(entry.name))) files.push(name);
    }
  }
  visit('native/onnx-async'); visit('native/ssru'); visit('native/hy-mt3');
  return Object.fromEntries(files.sort().map(filename => [filename, createHash('sha256').update(readFileSync(path.join(root, filename))).digest('hex')]));
}
