import { createHash } from 'node:crypto';
import { createReadStream, existsSync, statSync } from 'node:fs';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { lock } from 'proper-lockfile';
import * as logger from '../logger/index.js';
import { VERSION } from '../version/index.js';
import type {
  HyMt3ManifestFileEntry,
  HyMt3ModelSpec,
  HyMt3PackageManifest,
  PreparedHyMt3Model,
  PrepareHyMt3ModelOptions,
} from './types.js';

export const DEFAULT_MODELSCOPE_REPO_BASE = 'https://modelscope.cn/models/Area4343/mtran-hy-mt3/resolve/master';
export const DEFAULT_HF_MIRROR_REPO_BASE = 'https://hf-mirror.com/xxnuo/mtran-hy-mt3/resolve/main';
export const DEFAULT_HF_REPO_BASE = 'https://huggingface.co/xxnuo/mtran-hy-mt3/resolve/main';

const VARIANT_MAP: Record<string, HyMt3ModelSpec> = {
  '1.8b': {
    variant: '1.8b',
    packageDirName: 'hy-mt3-1.8b',
    recommendedRepetitionPenalty: 1.05,
    defaultExpertBits: 4,
  },
  '1.8b-q8': {
    variant: '1.8b',
    packageDirName: 'hy-mt3-1.8b',
    recommendedRepetitionPenalty: 1.05,
    defaultExpertBits: 4,
  },
  '1.8b-q4': {
    variant: '1.8b',
    packageDirName: 'hy-mt3-1.8b',
    recommendedRepetitionPenalty: 1.05,
    defaultExpertBits: 4,
  },
  '1.8b-q3': {
    variant: '1.8b-q3',
    packageDirName: 'hy-mt3-1.8b-q3',
    recommendedRepetitionPenalty: 1.05,
    defaultExpertBits: 4,
  },
  '1.8b-mixed': {
    variant: '1.8b-mixed',
    packageDirName: 'hy-mt3-1.8b-mixed',
    recommendedRepetitionPenalty: 1.05,
    defaultExpertBits: 4,
  },
  '1.8b-compact': {
    variant: '1.8b-compact',
    packageDirName: 'hy-mt3-1.8b-compact',
    recommendedRepetitionPenalty: 1.05,
    defaultExpertBits: 4,
  },
  '1.8b-q2g16': {
    variant: '1.8b-q2g16',
    packageDirName: 'hy-mt3-1.8b-q2g16',
    recommendedRepetitionPenalty: 1.05,
    defaultExpertBits: 4,
  },
  '30b': {
    variant: '30b-a3b',
    packageDirName: 'hy-mt3-30b-a3b',
    recommendedRepetitionPenalty: 1.0,
    defaultExpertBits: 4,
  },
  '30b-a3b': {
    variant: '30b-a3b',
    packageDirName: 'hy-mt3-30b-a3b',
    recommendedRepetitionPenalty: 1.0,
    defaultExpertBits: 4,
  },
  '30b-q2': {
    variant: '30b-q2',
    packageDirName: 'hy-mt3-30b-a3b-q2',
    recommendedRepetitionPenalty: 1.0,
    defaultExpertBits: 2,
  },
  '30b-a3b-q2': {
    variant: '30b-q2',
    packageDirName: 'hy-mt3-30b-a3b-q2',
    recommendedRepetitionPenalty: 1.0,
    defaultExpertBits: 2,
  },
  '30b-q2g16': {
    variant: '30b-q2g16',
    packageDirName: 'hy-mt3-30b-a3b-q2g16',
    recommendedRepetitionPenalty: 1.0,
    defaultExpertBits: 2,
  },
  '30b-a3b-q2g16': {
    variant: '30b-q2g16',
    packageDirName: 'hy-mt3-30b-a3b-q2g16',
    recommendedRepetitionPenalty: 1.0,
    defaultExpertBits: 2,
  },
  '30b-q4': {
    variant: '30b-q4',
    packageDirName: 'hy-mt3-30b-q4',
    recommendedRepetitionPenalty: 1.0,
    defaultExpertBits: 4,
  },
  '30b-q3': {
    variant: '30b-q3',
    packageDirName: 'hy-mt3-30b-q3',
    recommendedRepetitionPenalty: 1.0,
    defaultExpertBits: 3,
  },
  '30b-mixed': {
    variant: '30b-mixed',
    packageDirName: 'hy-mt3-30b-mixed',
    recommendedRepetitionPenalty: 1.0,
    defaultExpertBits: 3,
  },
  '30b-compact': {
    variant: '30b-compact',
    packageDirName: 'hy-mt3-30b-compact',
    recommendedRepetitionPenalty: 1.0,
    defaultExpertBits: 2,
  },
};

function expandHome(p: string): string {
  if (p === '~') return os.homedir();
  if (p.startsWith('~/')) return path.join(os.homedir(), p.slice(2));
  return p;
}

function tryResolveLocalPackageDir(candidatePath: string, stripped: string): HyMt3ModelSpec | null {
  try {
    if (
      existsSync(candidatePath) &&
      statSync(candidatePath).isDirectory() &&
      existsSync(path.join(candidatePath, 'manifest.json'))
    ) {
      const base = path.basename(candidatePath);
      const is30b = base.toLowerCase().includes('30b');
      return {
        variant: stripped || base,
        packageDirName: base,
        localDir: candidatePath,
        recommendedRepetitionPenalty: is30b ? 1.0 : 1.05,
        defaultExpertBits: 4,
      };
    }
  } catch {
    return null;
  }
  return null;
}

export function resolveHyMt3Variant(spec?: string | false, modelDir?: string): HyMt3ModelSpec {
  const raw = typeof spec === 'string' ? spec.trim() : '';
  const lower = raw.toLowerCase();

  if (lower.endsWith('.gguf')) {
    throw new Error(
      `Raw GGUF files cannot be converted at runtime (${raw}). Export an ONNX package offline via: bun run export:hy-mt3 --input "${raw}" --output <dir>`
    );
  }

  if (
    !raw ||
    lower === 'true' ||
    lower === '1' ||
    lower === 'hy-mt3' ||
    lower === 'hy-mt' ||
    lower === 'hy-mt3-1.8b' ||
    lower === 'hy-mt-1.8b'
  ) {
    return { ...VARIANT_MAP['1.8b'] };
  }

  const stripped = lower.startsWith('hy-mt3-')
    ? lower.slice('hy-mt3-'.length)
    : (lower.startsWith('hy-mt-') ? lower.slice('hy-mt-'.length) : lower);

  if (VARIANT_MAP[stripped]) {
    return { ...VARIANT_MAP[stripped] };
  }

  if (modelDir && !path.isAbsolute(raw) && !raw.includes('..') && !raw.includes('\\')) {
    const cleanRel = raw.replace(/^\/+|\/+$/g, '');
    const cleanLower = cleanRel.toLowerCase();
    const cleanStripped = cleanLower.startsWith('hy-mt3-')
      ? cleanRel.slice('hy-mt3-'.length)
      : (cleanLower.startsWith('hy-mt-') ? cleanRel.slice('hy-mt-'.length) : cleanRel);
    for (const relName of [cleanRel, `hy-mt3-${cleanStripped}`, `hy-mt-${cleanStripped}`]) {
      const localSpec = tryResolveLocalPackageDir(path.join(modelDir, relName), cleanStripped);
      if (localSpec) return localSpec;
    }
  }

  const resolvedPath = path.resolve(expandHome(raw));
  if (existsSync(resolvedPath) && statSync(resolvedPath).isDirectory()) {
    const base = path.basename(resolvedPath);
    const lowerBase = base.toLowerCase();
    const is30b = lowerBase.includes('30b');
    return {
      variant: base,
      packageDirName: base,
      localDir: resolvedPath,
      recommendedRepetitionPenalty: is30b ? 1.0 : 1.05,
      defaultExpertBits: 4,
    };
  }

  const looksLikePath =
    raw.includes('/') || raw.includes('\\') || raw.startsWith('.') || raw.startsWith('~');
  if (looksLikePath) {
    throw new Error(`Local Hy-MT3 pre-exported package directory not found: ${resolvedPath}`);
  }

  throw new Error(`Unsupported Hy-MT3 variant: ${raw}`);
}

export function buildDownloadBaseCandidates(customUrl?: string): string[] {
  const candidates: string[] = [];
  const pushUnique = (u: string) => {
    const clean = u.replace(/\/+$/, '');
    if (clean && !candidates.includes(clean)) candidates.push(clean);
  };

  const envEndpoint = process.env.HF_ENDPOINT?.trim().replace(/\/+$/, '');
  const msEndpoint = process.env.MT_MODELSCOPE_ENDPOINT?.trim().replace(/\/+$/, '');
  const baseUrl = customUrl?.trim() || process.env.MT_HY_MT3_URL?.trim() || '';

  if (baseUrl) {
    if (envEndpoint && baseUrl.startsWith('https://huggingface.co')) {
      pushUnique(envEndpoint + baseUrl.slice('https://huggingface.co'.length));
    }
    pushUnique(baseUrl);
    if (baseUrl.startsWith('https://huggingface.co')) {
      pushUnique('https://hf-mirror.com' + baseUrl.slice('https://huggingface.co'.length));
    }
    return candidates;
  }

  if (msEndpoint) {
    pushUnique(`${msEndpoint}/models/Area4343/mtran-hy-mt3/resolve/master`);
  }
  pushUnique(DEFAULT_MODELSCOPE_REPO_BASE);
  if (envEndpoint) {
    pushUnique(`${envEndpoint}/xxnuo/mtran-hy-mt3/resolve/main`);
  }
  pushUnique(DEFAULT_HF_MIRROR_REPO_BASE);
  pushUnique(DEFAULT_HF_REPO_BASE);
  return candidates;
}

async function fetchJson(url: string): Promise<unknown> {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 15_000);
  try {
    const res = await fetch(url, {
      signal: controller.signal,
      redirect: 'follow',
      headers: { 'User-Agent': `MTranServer/${VERSION}` },
    });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}: ${res.statusText}`);
    }
    return await res.json();
  } finally {
    clearTimeout(timeoutId);
  }
}

async function downloadFileWithVerify(
  url: string,
  destPath: string,
  expectedSize?: number,
  expectedSha256?: string
): Promise<void> {
  const tmpPath = `${destPath}.download`;
  await fs.rm(tmpPath, { force: true });

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 3600_000);
  const fh = await fs.open(tmpPath, 'w');
  const hash = createHash('sha256');
  let received = 0;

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
    const headerSize = Number(response.headers.get('content-length') ?? 0);
    const totalBytes = expectedSize ?? (Number.isFinite(headerSize) && headerSize > 0 ? headerSize : 0);
    const shouldLogProgress = totalBytes >= 50 * 1024 * 1024;
    let nextLogPct = 10;
    const fileLabel = path.basename(destPath);
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value && value.byteLength > 0) {
        hash.update(value);
        received += value.byteLength;
        let written = 0;
        while (written < value.byteLength) {
          const res = await fh.write(value, written, value.byteLength - written);
          written += res.bytesWritten;
        }
        if (shouldLogProgress) {
          const pct = Math.min(100, Math.floor((received * 100) / totalBytes));
          while (pct >= nextLogPct) {
            const dlMb = (received / (1024 * 1024)).toFixed(1);
            const totMb = (totalBytes / (1024 * 1024)).toFixed(1);
            logger.info(`Downloading ${fileLabel}: ${nextLogPct}% (${dlMb}/${totMb} MB)`);
            nextLogPct += 10;
          }
        }
      }
    }
    await fh.close();

    if (expectedSize !== undefined && received !== expectedSize) {
      throw new Error(`Downloaded size mismatch for ${path.basename(destPath)}: got ${received}, expected ${expectedSize}`);
    }
    if (expectedSha256) {
      const actualSha = hash.digest('hex');
      if (actualSha !== expectedSha256) {
        throw new Error(`Downloaded SHA-256 mismatch for ${path.basename(destPath)}: got ${actualSha}, expected ${expectedSha256}`);
      }
    }

    await fs.rename(tmpPath, destPath);
  } catch (error) {
    await fh.close().catch(() => {});
    await fs.rm(tmpPath, { force: true }).catch(() => {});
    throw error;
  } finally {
    clearTimeout(timeoutId);
  }
}

async function fileSha256(filePath: string): Promise<string> {
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(filePath)) {
    hash.update(chunk);
  }
  return hash.digest('hex');
}

async function validateLocalPackage(
  dir: string,
  verifyChecksums: boolean
): Promise<HyMt3PackageManifest | null> {
  const manifestPath = path.join(dir, 'manifest.json');
  try {
    const raw = await fs.readFile(manifestPath, 'utf8');
    const manifest = JSON.parse(raw) as HyMt3PackageManifest;
    if (manifest.schema !== 1 || !manifest.config || !Array.isArray(manifest.files)) {
      return null;
    }
    for (const file of manifest.files) {
      const fullPath = path.join(dir, file.name);
      const st = await fs.stat(fullPath);
      if (st.size !== file.size) return null;
      if (verifyChecksums && file.sha256) {
        if ((await fileSha256(fullPath)) !== file.sha256) return null;
      }
    }
    return manifest;
  } catch {
    return null;
  }
}

async function downloadPreExportedPackage(
  targetDir: string,
  packageDirName: string,
  customUrl?: string,
  force = false
): Promise<HyMt3PackageManifest> {
  const baseCandidates = buildDownloadBaseCandidates(customUrl);
  let manifest: HyMt3PackageManifest | null = null;
  let resolvedRootUrl = '';
  let lastError: unknown;

  for (const base of baseCandidates) {
    const probeUrls = customUrl
      ? [`${base}/${packageDirName}`, base]
      : [`${base}/${packageDirName}`];

    for (const rootUrl of probeUrls) {
      const manifestUrl = `${rootUrl}/manifest.json`;
      try {
        logger.info(`Fetching Hy-MT3 manifest from ${manifestUrl}`);
        const parsed = (await fetchJson(manifestUrl)) as HyMt3PackageManifest;
        if (parsed && parsed.schema === 1 && Array.isArray(parsed.files) && parsed.config) {
          manifest = parsed;
          resolvedRootUrl = rootUrl;
          break;
        }
      } catch (error) {
        lastError = error;
        logger.warn(`Failed to fetch manifest from ${manifestUrl}: ${error}`);
      }
    }
    if (manifest) break;
  }

  if (!manifest) {
    throw new Error(`Failed to fetch Hy-MT3 pre-exported manifest from any endpoint: ${lastError}`);
  }

  for (const file of manifest.files) {
    const destPath = path.join(targetDir, file.name);
    if (!force && existsSync(destPath)) {
      const st = await fs.stat(destPath);
      if (st.size === file.size && (!file.sha256 || (await fileSha256(destPath)) === file.sha256)) {
        continue;
      }
    }

    // Try resolved endpoint first, then fallback endpoints for the same relative package path
    const relSuffix = resolvedRootUrl.endsWith(`/${packageDirName}`) ? `${packageDirName}/${file.name}` : file.name;
    const fileUrls = [
      `${resolvedRootUrl}/${file.name}`,
      ...baseCandidates
        .map(b => `${b}/${relSuffix}`)
        .filter(u => u !== `${resolvedRootUrl}/${file.name}`),
    ];

    let downloaded = false;
    let fileErr: unknown;
    for (const fileUrl of fileUrls) {
      try {
        logger.info(`Downloading Hy-MT3 artifact ${file.name} from ${fileUrl}`);
        await downloadFileWithVerify(fileUrl, destPath, file.size, file.sha256);
        downloaded = true;
        break;
      } catch (error) {
        fileErr = error;
        logger.warn(`Download failed for ${fileUrl}: ${error}`);
      }
    }
    if (!downloaded) {
      throw new Error(`Failed to download Hy-MT3 file ${file.name}: ${fileErr}`);
    }
  }

  await fs.writeFile(path.join(targetDir, 'manifest.json'), JSON.stringify(manifest, null, 2));
  return manifest;
}

const pendingPrepares = new Map<string, Promise<PreparedHyMt3Model>>();

function buildPreparedResult(dir: string, manifest: HyMt3PackageManifest): PreparedHyMt3Model {
  const onnxPath = path.join(dir, 'model.onnx');
  const gpuOnnxPath = manifest.hasGpuOnnx && existsSync(path.join(dir, 'model.gpu.onnx'))
    ? path.join(dir, 'model.gpu.onnx')
    : undefined;
  const externalDataPath = path.join(dir, 'model.onnx.data');
  const expertsCandidate = path.join(dir, 'experts.mtran.bin');
  const expertsPath = existsSync(expertsCandidate) ? expertsCandidate : undefined;
  const tokenizerCandidate = path.join(dir, 'tokenizer.json');
  const legacyTokenizerCandidate = path.join(dir, 'hy-mt3-tokenizer.json');
  const tokenizerPath = existsSync(tokenizerCandidate) ? tokenizerCandidate : legacyTokenizerCandidate;
  const manifestPath = path.join(dir, 'manifest.json');

  return {
    directory: dir,
    identity: manifest.identity,
    variant: manifest.variant,
    modelPath: onnxPath,
    onnxPath,
    ...(gpuOnnxPath ? { gpuOnnxPath } : {}),
    externalDataPath,
    ...(expertsPath ? { expertsPath } : {}),
    tokenizerPath,
    manifestPath,
    customOps: manifest.customOps,
    config: manifest.config,
    manifest,
  };
}

export async function prepareHyMt3Model(options: PrepareHyMt3ModelOptions): Promise<PreparedHyMt3Model> {
  const spec = resolveHyMt3Variant(options.spec, options.modelDir);
  const targetDir = spec.localDir ?? path.join(options.modelDir, spec.packageDirName);
  const dedupKey = `${path.resolve(targetDir)}|force=${Boolean(options.force)}|url=${options.url ?? ''}`;

  const existingTask = pendingPrepares.get(dedupKey);
  if (existingTask) return existingTask;

  const task = (async (): Promise<PreparedHyMt3Model> => {
    await fs.mkdir(targetDir, { recursive: true });
    const releaseLock = await lock(targetDir, {
      retries: { retries: 10, minTimeout: 100, maxTimeout: 1000 },
      stale: 600_000,
    });
    try {
      if (!options.force) {
        const valid = await validateLocalPackage(targetDir, false);
        if (valid) {
          return buildPreparedResult(targetDir, valid);
        }
      }

      if (spec.localDir) {
        const strictValid = await validateLocalPackage(targetDir, true);
        if (!strictValid) {
          throw new Error(
            `Pre-exported Hy-MT3 package missing or corrupted in directory: ${targetDir}`
          );
        }
        return buildPreparedResult(targetDir, strictValid);
      }

      if (options.offline) {
        throw new Error(
          `Offline mode enabled and Hy-MT3 pre-exported package is not present: ${targetDir}`
        );
      }

      const manifest = await downloadPreExportedPackage(
        targetDir,
        spec.packageDirName,
        options.url,
        Boolean(options.force)
      );
      return buildPreparedResult(targetDir, manifest);
    } finally {
      await releaseLock().catch(() => {});
    }
  })().finally(() => {
    pendingPrepares.delete(dedupKey);
  });

  pendingPrepares.set(dedupKey, task);
  return task;
}
