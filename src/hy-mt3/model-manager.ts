import { createHash } from 'node:crypto';
import { existsSync, readdirSync, statSync } from 'node:fs';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { lock } from 'proper-lockfile';
import * as logger from '../logger/index.js';
import { VERSION } from '../version/index.js';
import { GgufReader } from './gguf.js';
import { convertGgufToOnnx } from './graph-builder.js';
import { HyMt3Tokenizer } from './tokenizer.js';
import type {
  HyMt3ArchitectureConfig,
  HyMt3ModelSpec,
  PreparedHyMt3Model,
  PrepareHyMt3ModelOptions,
} from './types.js';

const CONVERSION_SCHEMA_VERSION = 1;

const VARIANT_MAP: Record<string, Omit<HyMt3ModelSpec, 'cacheKey'>> = {
  '1.8b': {
    variant: '1.8b',
    repoId: 'tencent/Hy-MT3-1.8B-GGUF',
    filename: 'Hy-MT3-1.8B-Q4_K_M.gguf',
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
  '7b': {
    variant: '7b',
    repoId: 'tencent/Hy-MT3-7B-GGUF',
    filename: 'Hy-MT3-7B-Q4_K_M.gguf',
    recommendedRepetitionPenalty: 1.05,
    defaultExpertBits: 4,
  },
  '7b-q8': {
    variant: '7b-q8',
    repoId: 'tencent/Hy-MT3-7B-GGUF',
    filename: 'Hy-MT3-7B-Q8_0.gguf',
    recommendedRepetitionPenalty: 1.05,
    defaultExpertBits: 4,
  },
  '30b': {
    variant: '30b',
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

function expandHome(p: string): string {
  if (p === '~') return os.homedir();
  if (p.startsWith('~/')) return path.join(os.homedir(), p.slice(2));
  return p;
}

export function resolveHyMt3Variant(spec?: string | false): HyMt3ModelSpec {
  const raw = typeof spec === 'string' ? spec.trim() : '';
  const lower = raw.toLowerCase();
  if (!raw || lower === 'true' || lower === '1' || lower === 'hy-mt3' || lower === 'hy-mt3-1.8b') {
    const base = VARIANT_MAP['1.8b'];
    return { ...base, cacheKey: '1.8b-q4_k_m' };
  }

  const stripped = lower.startsWith('hy-mt3-') ? lower.slice('hy-mt3-'.length) : lower;
  if (VARIANT_MAP[stripped]) {
    const base = VARIANT_MAP[stripped];
    const stem = base.filename!.replace(/\.gguf$/i, '').toLowerCase();
    return { ...base, cacheKey: stem };
  }

  const resolvedPath = path.resolve(expandHome(raw));
  let ggufPath = resolvedPath;
  if (existsSync(resolvedPath) && statSync(resolvedPath).isDirectory()) {
    const files = statDirectoryGgufs(resolvedPath);
    if (files.length === 0) {
      throw new Error(`No .gguf file found in directory: ${resolvedPath}`);
    }
    ggufPath = files[0];
  } else if (!lower.endsWith('.gguf')) {
    throw new Error(`Unsupported Hy-MT3 variant or missing GGUF path: ${raw}`);
  }

  const hash = createHash('sha256').update(ggufPath).digest('hex').slice(0, 12);
  const stem = path.basename(ggufPath, path.extname(ggufPath)).toLowerCase();
  const is30b = stem.includes('30b');
  return {
    variant: stem,
    localPath: ggufPath,
    cacheKey: `local-${stem}-${hash}`,
    recommendedRepetitionPenalty: is30b ? 1.0 : 1.05,
    defaultExpertBits: stem.includes('iq2') ? 2 : 4,
  };
}

function statDirectoryGgufs(dir: string): string[] {
  const entries = readdirSync(dir);
  return entries
    .filter(name => name.toLowerCase().endsWith('.gguf'))
    .sort()
    .map(name => path.join(dir, name));
}

function getHfEndpoints(): string[] {
  const endpoints: string[] = [];
  const envEndpoint = process.env.HF_ENDPOINT?.trim().replace(/\/+$/, '');
  if (envEndpoint) endpoints.push(envEndpoint);
  for (const fallback of ['https://huggingface.co', 'https://hf-mirror.com']) {
    if (!endpoints.includes(fallback)) endpoints.push(fallback);
  }
  return endpoints;
}

async function downloadFileStreaming(url: string, destPath: string): Promise<void> {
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

async function ensureGgufPresent(spec: HyMt3ModelSpec, targetDir: string, offline: boolean): Promise<string> {
  if (spec.localPath) {
    if (!existsSync(spec.localPath)) {
      throw new Error(`Local Hy-MT3 GGUF file not found: ${spec.localPath}`);
    }
    return spec.localPath;
  }
  if (!spec.repoId || !spec.filename) {
    throw new Error(`Invalid Hy-MT3 model spec: ${spec.variant}`);
  }
  const ggufPath = path.join(targetDir, spec.filename);
  if (existsSync(ggufPath)) {
    return ggufPath;
  }
  if (offline) {
    throw new Error(`Offline mode enabled and Hy-MT3 model is not present: ${ggufPath}`);
  }

  await fs.mkdir(targetDir, { recursive: true });
  const endpoints = getHfEndpoints();
  let lastError: unknown;
  for (const base of endpoints) {
    const url = `${base}/${spec.repoId}/resolve/main/${encodeURIComponent(spec.filename)}`;
    logger.info(`Downloading Hy-MT3 GGUF from ${url}`);
    try {
      await downloadFileStreaming(url, ggufPath);
      return ggufPath;
    } catch (error) {
      lastError = error;
      logger.warn(`Download failed from ${base}: ${error}`);
    }
  }
  throw new Error(`Failed to download ${spec.filename} from all HuggingFace endpoints: ${lastError}`);
}

interface HyMt3Manifest {
  schemaVersion: number;
  variant: string;
  customOps: boolean;
  expertBits: 2 | 4;
  ggufPath: string;
  ggufSize: number;
  ggufMtimeMs: number;
  identity: string;
  hasExperts: boolean;
}

const pendingPrepares = new Map<string, Promise<PreparedHyMt3Model>>();

async function pathExists(p: string): Promise<boolean> {
  try {
    await fs.access(p);
    return true;
  } catch {
    return false;
  }
}

async function isManifestValid(
  dir: string,
  manifestPath: string,
  ggufPath: string,
  customOps: boolean,
  expertBits: 2 | 4
): Promise<HyMt3Manifest | null> {
  try {
    const raw = await fs.readFile(manifestPath, 'utf8');
    const manifest = JSON.parse(raw) as HyMt3Manifest;
    if (
      manifest.schemaVersion !== CONVERSION_SCHEMA_VERSION ||
      manifest.customOps !== customOps ||
      manifest.expertBits !== expertBits
    ) {
      return null;
    }
    const st = await fs.stat(ggufPath);
    if (st.size !== manifest.ggufSize || Math.abs(st.mtimeMs - manifest.ggufMtimeMs) > 1) {
      return null;
    }
    const required = [
      path.join(dir, 'model.onnx'),
      path.join(dir, 'model.onnx.data'),
      path.join(dir, 'hy-mt3-tokenizer.json'),
      path.join(dir, 'hy-mt3-config.json'),
    ];
    if (manifest.hasExperts) required.push(path.join(dir, 'experts.mtran.bin'));
    for (const f of required) {
      if (!(await pathExists(f))) return null;
    }
    return manifest;
  } catch {
    return null;
  }
}

export async function prepareHyMt3Model(options: PrepareHyMt3ModelOptions): Promise<PreparedHyMt3Model> {
  const spec = resolveHyMt3Variant(options.spec);
  const customOps = options.customOps ?? true;
  const expertBits = options.expertBits ?? spec.defaultExpertBits;
  const cacheDir = path.join(options.modelDir, 'hy-mt3', spec.cacheKey);
  const dedupKey = `${cacheDir}|customOps=${customOps}|bits=${expertBits}`;

  const existingTask = pendingPrepares.get(dedupKey);
  if (existingTask) return existingTask;

  const task = (async (): Promise<PreparedHyMt3Model> => {
    await fs.mkdir(cacheDir, { recursive: true });
    const releaseLock = await lock(cacheDir, {
      retries: { retries: 10, minTimeout: 100, maxTimeout: 1000 },
      stale: 600_000,
    });
    try {
      const ggufPath = await ensureGgufPresent(spec, cacheDir, options.offline === true);
      const onnxPath = path.join(cacheDir, 'model.onnx');
      const externalDataPath = path.join(cacheDir, 'model.onnx.data');
      const expertsPath = path.join(cacheDir, 'experts.mtran.bin');
      const tokenizerPath = path.join(cacheDir, 'hy-mt3-tokenizer.json');
      const configPath = path.join(cacheDir, 'hy-mt3-config.json');
      const manifestPath = path.join(cacheDir, 'hy-mt3-manifest.json');

      if (!options.force) {
        const valid = await isManifestValid(cacheDir, manifestPath, ggufPath, customOps, expertBits);
        if (valid) {
          const config = JSON.parse(await fs.readFile(configPath, 'utf8')) as HyMt3ArchitectureConfig;
          return {
            directory: cacheDir,
            identity: valid.identity,
            variant: spec.variant,
            ggufPath,
            onnxPath,
            externalDataPath,
            ...(valid.hasExperts ? { expertsPath } : {}),
            tokenizerPath,
            configPath,
            customOps,
            config,
          };
        }
      }

      logger.info(`Converting Hy-MT3 GGUF -> ONNX (${spec.variant}, customOps=${customOps}): ${ggufPath}`);
      const ggufSt = await fs.stat(ggufPath);
      const gguf = await GgufReader.open(ggufPath);
      const stagedOnnx = `${onnxPath}.staging`;
      const stagedData = `${externalDataPath}.staging`;
      const stagedExperts = `${expertsPath}.staging`;
      try {
        const config = gguf.getArchitectureConfig();
        const tokenizer = HyMt3Tokenizer.fromGgufMetadata(gguf.metadata.kv, config);
        await fs.writeFile(tokenizerPath, JSON.stringify(tokenizer.toJSON()));
        await fs.writeFile(configPath, JSON.stringify(config, null, 2));

        const converted = await convertGgufToOnnx(gguf, {
          onnxPath: stagedOnnx,
          externalDataPath: stagedData,
          externalDataFilename: 'model.onnx.data',
          expertsPath: stagedExperts,
          customOps,
          repetitionPenalty: spec.recommendedRepetitionPenalty,
          expertBits,
        });

        // Write model.onnx pointing to final model.onnx.data / experts.mtran.bin names
        await fs.writeFile(stagedOnnx, converted.onnxBytes);
        await fs.rename(stagedData, externalDataPath);
        if (converted.hasExperts) {
          await fs.rename(stagedExperts, expertsPath);
        } else {
          await fs.rm(stagedExperts, { force: true });
        }
        await fs.rename(stagedOnnx, onnxPath);

        const identity = createHash('sha256')
          .update(`${spec.cacheKey}:${ggufSt.size}:${ggufSt.mtimeMs}:customOps=${customOps}:bits=${expertBits}`)
          .digest('hex')
          .slice(0, 16);

        const manifest: HyMt3Manifest = {
          schemaVersion: CONVERSION_SCHEMA_VERSION,
          variant: spec.variant,
          customOps,
          expertBits,
          ggufPath,
          ggufSize: ggufSt.size,
          ggufMtimeMs: ggufSt.mtimeMs,
          identity,
          hasExperts: converted.hasExperts,
        };
        await fs.writeFile(manifestPath, JSON.stringify(manifest, null, 2));

        return {
          directory: cacheDir,
          identity,
          variant: spec.variant,
          ggufPath,
          onnxPath,
          externalDataPath,
          ...(converted.hasExperts ? { expertsPath } : {}),
          tokenizerPath,
          configPath,
          customOps,
          config,
        };
      } catch (error) {
        await fs.rm(stagedOnnx, { force: true }).catch(() => {});
        await fs.rm(stagedData, { force: true }).catch(() => {});
        await fs.rm(stagedExperts, { force: true }).catch(() => {});
        throw error;
      } finally {
        await gguf.close().catch(() => {});
      }
    } finally {
      await releaseLock().catch(() => {});
    }
  })().finally(() => {
    pendingPrepares.delete(dedupKey);
  });

  pendingPrepares.set(dedupKey, task);
  return task;
}
