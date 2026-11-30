import { createHash } from 'node:crypto';
import { createReadStream, existsSync } from 'node:fs';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { VERSION } from '../version/index.js';
import { GgufReader } from './gguf.js';
import { convertGgufToOnnx } from './graph-builder.js';
import { HyMt3Tokenizer } from './tokenizer.js';
import type { HyMt3ManifestFileEntry, HyMt3PackageManifest } from './types.js';

interface ExportSourceSpec {
  variant: string;
  repoId?: string;
  filename?: string;
  localPath?: string;
  recommendedRepetitionPenalty: number;
  defaultExpertBits: 2 | 4;
}

const EXPORT_VARIANTS: Record<string, ExportSourceSpec> = {
  '1.8b': {
    variant: '1.8b',
    repoId: 'tencent/Hy-MT3-1.8B-GGUF',
    filename: 'Hy-MT3-1.8B-Q8_0.gguf',
    recommendedRepetitionPenalty: 1.05,
    defaultExpertBits: 4,
  },
  '1.8b-q8': {
    variant: '1.8b-q8',
    repoId: 'tencent/Hy-MT3-1.8B-GGUF',
    filename: 'Hy-MT3-1.8B-Q8_0.gguf',
    recommendedRepetitionPenalty: 1.05,
    defaultExpertBits: 4,
  },
  '1.8b-q4': {
    variant: '1.8b-q4',
    repoId: 'tencent/Hy-MT3-1.8B-GGUF',
    filename: 'Hy-MT3-1.8B-Q4_K_M.gguf',
    recommendedRepetitionPenalty: 1.05,
    defaultExpertBits: 4,
  },
  '7b': {
    variant: '7b',
    repoId: 'tencent/Hy-MT3-7B-GGUF',
    filename: 'Hy-MT3-7B-Q8_0.gguf',
    recommendedRepetitionPenalty: 1.05,
    defaultExpertBits: 4,
  },
  '7b-q4': {
    variant: '7b-q4',
    repoId: 'tencent/Hy-MT3-7B-GGUF',
    filename: 'Hy-MT3-7B-Q4_K_M.gguf',
    recommendedRepetitionPenalty: 1.05,
    defaultExpertBits: 4,
  },
  '30b': {
    variant: '30b-a3b',
    repoId: 'tencent/Hy-MT3-30B-A3B-GGUF',
    filename: 'Hy-MT3-30B-A3B-IQ2.gguf',
    recommendedRepetitionPenalty: 1.0,
    defaultExpertBits: 2,
  },
  '30b-a3b': {
    variant: '30b-a3b',
    repoId: 'tencent/Hy-MT3-30B-A3B-GGUF',
    filename: 'Hy-MT3-30B-A3B-IQ2.gguf',
    recommendedRepetitionPenalty: 1.0,
    defaultExpertBits: 2,
  },
  '30b-q4': {
    variant: '30b-q4',
    repoId: 'tencent/Hy-MT3-30B-A3B-GGUF',
    filename: 'Hy-MT3-30B-A3B-Q4_K_M.gguf',
    recommendedRepetitionPenalty: 1.0,
    defaultExpertBits: 4,
  },
};

function getHfEndpoints(): string[] {
  const endpoints: string[] = [];
  const envEndpoint = process.env.HF_ENDPOINT?.trim().replace(/\/+$/, '');
  if (envEndpoint) endpoints.push(envEndpoint);
  for (const fallback of ['https://huggingface.co', 'https://hf-mirror.com']) {
    if (!endpoints.includes(fallback)) endpoints.push(fallback);
  }
  return endpoints;
}

async function downloadStreaming(url: string, destPath: string): Promise<void> {
  const tmpPath = `${destPath}.download`;
  await fs.rm(tmpPath, { force: true });
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 3600_000);
  const fh = await fs.open(tmpPath, 'w');
  try {
    const response = await fetch(url, {
      signal: controller.signal,
      redirect: 'follow',
      headers: { 'User-Agent': `MTranServer/${VERSION}` },
    });
    if (!response.ok || !response.body) {
      throw new Error(`HTTP ${response.status}: ${response.statusText}`);
    }
    const reader = response.body.getReader();
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value && value.byteLength > 0) {
        let written = 0;
        while (written < value.byteLength) {
          const res = await fh.write(value, written, value.byteLength - written);
          written += res.bytesWritten;
        }
      }
    }
    await fh.close();
    await fs.rename(tmpPath, destPath);
  } catch (error) {
    await fh.close().catch(() => {});
    await fs.rm(tmpPath, { force: true }).catch(() => {});
    throw error;
  } finally {
    clearTimeout(timeoutId);
  }
}

async function hashAndSizeFile(filePath: string): Promise<{ size: number; sha256: string }> {
  const st = await fs.stat(filePath);
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(filePath)) {
    hash.update(chunk);
  }
  return { size: st.size, sha256: hash.digest('hex') };
}

function resolveExportSource(input?: string, variant?: string): ExportSourceSpec {
  const rawInput = (input ?? '').trim();
  const rawVariant = (variant ?? '').trim().toLowerCase();

  if (rawInput) {
    const lowerInput = rawInput.toLowerCase();
    if (EXPORT_VARIANTS[lowerInput]) {
      return EXPORT_VARIANTS[lowerInput];
    }
    const resolved = path.resolve(rawInput);
    const stem = path.basename(resolved, path.extname(resolved)).toLowerCase();
    const inferredVariant = rawVariant || (stem.includes('30b') ? '30b-a3b' : stem.includes('7b') ? '7b' : '1.8b');
    return {
      variant: inferredVariant,
      localPath: resolved,
      recommendedRepetitionPenalty: stem.includes('30b') ? 1.0 : 1.05,
      defaultExpertBits: stem.includes('iq2') ? 2 : 4,
    };
  }

  const key = rawVariant || '1.8b';
  const spec = EXPORT_VARIANTS[key];
  if (!spec) {
    throw new Error(`Unsupported Hy-MT3 export variant: ${key}`);
  }
  return spec;
}

export interface ExportHyMt3ModelOptions {
  input?: string;
  variant?: string;
  outputDir: string;
  expertBits?: 2 | 4;
  cacheDir?: string;
  maxRopePositions?: number;
}

export async function exportHyMt3Model(options: ExportHyMt3ModelOptions): Promise<HyMt3PackageManifest> {
  const spec = resolveExportSource(options.input, options.variant);
  const expertBits = options.expertBits ?? spec.defaultExpertBits;
  const outputDir = path.resolve(options.outputDir);
  await fs.mkdir(outputDir, { recursive: true });

  let ggufPath: string;
  if (spec.localPath) {
    if (!existsSync(spec.localPath)) {
      throw new Error(`Input GGUF file not found: ${spec.localPath}`);
    }
    ggufPath = spec.localPath;
  } else {
    const repoRoot = fileURLToPath(new URL('../..', import.meta.url));
    const cacheDir = path.resolve(
      options.cacheDir ??
        (process.env.MTRAN_TMP_DIR
          ? path.join(process.env.MTRAN_TMP_DIR, 'hy-mt3-gguf')
          : path.join(repoRoot, '.tmp', 'hy-mt3-gguf'))
    );
    await fs.mkdir(cacheDir, { recursive: true });
    ggufPath = path.join(cacheDir, spec.filename!);
    if (!existsSync(ggufPath)) {
      let lastError: unknown;
      for (const base of getHfEndpoints()) {
        const url = `${base}/${spec.repoId}/resolve/main/${encodeURIComponent(spec.filename!)}`;
        try {
          await downloadStreaming(url, ggufPath);
          lastError = undefined;
          break;
        } catch (error) {
          lastError = error;
        }
      }
      if (lastError) {
        throw new Error(`Failed to download ${spec.filename}: ${lastError}`);
      }
    }
  }

  const onnxPath = path.join(outputDir, 'model.onnx');
  const gpuOnnxPath = path.join(outputDir, 'model.gpu.onnx');
  const externalDataPath = path.join(outputDir, 'model.onnx.data');
  const expertsPath = path.join(outputDir, 'experts.mtran.bin');
  const tokenizerPath = path.join(outputDir, 'tokenizer.json');
  const manifestPath = path.join(outputDir, 'manifest.json');

  const stagedOnnx = `${onnxPath}.staging`;
  const stagedGpuOnnx = `${gpuOnnxPath}.staging`;
  const stagedData = `${externalDataPath}.staging`;
  const stagedExperts = `${expertsPath}.staging`;
  const stagedTokenizer = `${tokenizerPath}.staging`;

  const gguf = await GgufReader.open(ggufPath);
  try {
    const config = gguf.getArchitectureConfig();
    config.recommendedRepetitionPenalty = spec.recommendedRepetitionPenalty;

    const tokenizer = HyMt3Tokenizer.fromGgufMetadata(gguf.metadata.kv, config);
    await fs.writeFile(stagedTokenizer, JSON.stringify(tokenizer.toJSON()));

    const converted = await convertGgufToOnnx(gguf, {
      onnxPath: stagedOnnx,
      externalDataPath: stagedData,
      externalDataFilename: 'model.onnx.data',
      expertsPath: stagedExperts,
      customOps: true,
      emitGpuOnnx: config.arch === 'hunyuan-dense',
      maxRopePositions: options.maxRopePositions,
      repetitionPenalty: spec.recommendedRepetitionPenalty,
      expertBits,
    });

    await fs.writeFile(stagedOnnx, converted.onnxBytes);
    if (converted.gpuOnnxBytes) {
      await fs.writeFile(stagedGpuOnnx, converted.gpuOnnxBytes);
    }

    await fs.rename(stagedData, externalDataPath);
    await fs.rename(stagedOnnx, onnxPath);
    await fs.rename(stagedTokenizer, tokenizerPath);

    if (converted.gpuOnnxBytes) {
      await fs.rename(stagedGpuOnnx, gpuOnnxPath);
    } else {
      await fs.rm(gpuOnnxPath, { force: true });
    }

    if (converted.hasExperts) {
      await fs.rename(stagedExperts, expertsPath);
    } else {
      await fs.rm(stagedExperts, { force: true });
      await fs.rm(expertsPath, { force: true });
    }

    const fileNames = [
      'model.onnx',
      ...(converted.gpuOnnxBytes ? ['model.gpu.onnx'] : []),
      'model.onnx.data',
      'tokenizer.json',
      ...(converted.hasExperts ? ['experts.mtran.bin'] : []),
    ];

    const files: HyMt3ManifestFileEntry[] = [];
    for (const name of fileNames) {
      const { size, sha256 } = await hashAndSizeFile(path.join(outputDir, name));
      files.push({ name, size, sha256 });
    }

    const identity = createHash('sha256')
      .update(JSON.stringify({ variant: spec.variant, files }))
      .digest('hex')
      .slice(0, 16);

    const manifest: HyMt3PackageManifest = {
      schema: 1,
      identity,
      variant: spec.variant,
      arch: converted.config.arch,
      config: converted.config,
      customOps: true,
      hasGpuOnnx: Boolean(converted.gpuOnnxBytes),
      files,
      tensors: converted.tensors,
    };

    await fs.writeFile(manifestPath, JSON.stringify(manifest, null, 2));
    return manifest;
  } catch (error) {
    await fs.rm(stagedOnnx, { force: true }).catch(() => {});
    await fs.rm(stagedGpuOnnx, { force: true }).catch(() => {});
    await fs.rm(stagedData, { force: true }).catch(() => {});
    await fs.rm(stagedExperts, { force: true }).catch(() => {});
    await fs.rm(stagedTokenizer, { force: true }).catch(() => {});
    throw error;
  } finally {
    await gguf.close().catch(() => {});
  }
}
