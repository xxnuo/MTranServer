import { createHash } from 'node:crypto';
import { createReadStream, existsSync } from 'node:fs';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { VERSION } from '../version/index.js';
import { GgufReader } from './gguf.js';
import { convertGgufToOnnx } from './graph-builder.js';
import { HyMt3Tokenizer } from './tokenizer.js';
import type { HyMt3ManifestFileEntry, HyMt3PackageManifest, HyMt3QuantMode } from './types.js';

interface ExportSourceSpec {
  variant: string;
  repoId?: string;
  filename?: string;
  localPath?: string;
  recommendedRepetitionPenalty: number;
  defaultExpertBits: 2 | 3 | 4;
  defaultQuantMode?: HyMt3QuantMode;
  defaultQ2Group16?: boolean;
}

const EXPORT_VARIANTS: Record<string, ExportSourceSpec> = {
  '1.8b': {
    variant: '1.8b',
    repoId: 'tencent/Hy-MT3-1.8B-GGUF',
    filename: 'Hy-MT3-1.8B-Q8_0.gguf',
    recommendedRepetitionPenalty: 1.05,
    defaultExpertBits: 4,
    defaultQuantMode: 'q4',
  },
  '1.8b-q8': {
    variant: '1.8b-q8',
    repoId: 'tencent/Hy-MT3-1.8B-GGUF',
    filename: 'Hy-MT3-1.8B-Q8_0.gguf',
    recommendedRepetitionPenalty: 1.05,
    defaultExpertBits: 4,
    defaultQuantMode: 'q4',
  },
  '1.8b-q4': {
    variant: '1.8b-q4',
    repoId: 'tencent/Hy-MT3-1.8B-GGUF',
    filename: 'Hy-MT3-1.8B-Q4_K_M.gguf',
    recommendedRepetitionPenalty: 1.05,
    defaultExpertBits: 4,
    defaultQuantMode: 'q4',
  },
  '1.8b-q3': {
    variant: '1.8b-q3',
    repoId: 'tencent/Hy-MT3-1.8B-GGUF',
    filename: 'Hy-MT3-1.8B-Q8_0.gguf',
    recommendedRepetitionPenalty: 1.05,
    defaultExpertBits: 4,
    defaultQuantMode: 'q3',
  },
  '1.8b-mixed': {
    variant: '1.8b-mixed',
    repoId: 'tencent/Hy-MT3-1.8B-GGUF',
    filename: 'Hy-MT3-1.8B-Q8_0.gguf',
    recommendedRepetitionPenalty: 1.05,
    defaultExpertBits: 4,
    defaultQuantMode: 'mixed',
  },
  '1.8b-compact': {
    variant: '1.8b-compact',
    repoId: 'tencent/Hy-MT3-1.8B-GGUF',
    filename: 'Hy-MT3-1.8B-Q8_0.gguf',
    recommendedRepetitionPenalty: 1.05,
    defaultExpertBits: 4,
    defaultQuantMode: 'compact',
  },
  '1.8b-q2g16': {
    variant: '1.8b-q2g16',
    repoId: 'tencent/Hy-MT3-1.8B-GGUF',
    filename: 'Hy-MT3-1.8B-Q8_0.gguf',
    recommendedRepetitionPenalty: 1.05,
    defaultExpertBits: 4,
    defaultQuantMode: 'g16',
    defaultQ2Group16: true,
  },
  '30b': {
    variant: '30b-a3b',
    repoId: 'tencent/Hy-MT3-30B-A3B-GGUF',
    filename: 'Hy-MT3-30B-A3B-IQ2.gguf',
    recommendedRepetitionPenalty: 1.0,
    defaultExpertBits: 4,
    defaultQuantMode: 'q4',
  },
  '30b-a3b': {
    variant: '30b-a3b',
    repoId: 'tencent/Hy-MT3-30B-A3B-GGUF',
    filename: 'Hy-MT3-30B-A3B-IQ2.gguf',
    recommendedRepetitionPenalty: 1.0,
    defaultExpertBits: 4,
    defaultQuantMode: 'q4',
  },
  '30b-q2': {
    variant: '30b-q2',
    repoId: 'tencent/Hy-MT3-30B-A3B-GGUF',
    filename: 'Hy-MT3-30B-A3B-IQ2.gguf',
    recommendedRepetitionPenalty: 1.0,
    defaultExpertBits: 2,
    defaultQuantMode: 'q4',
  },
  '30b-a3b-q2': {
    variant: '30b-q2',
    repoId: 'tencent/Hy-MT3-30B-A3B-GGUF',
    filename: 'Hy-MT3-30B-A3B-IQ2.gguf',
    recommendedRepetitionPenalty: 1.0,
    defaultExpertBits: 2,
    defaultQuantMode: 'q4',
  },
  '30b-q2g16': {
    variant: '30b-q2g16',
    repoId: 'tencent/Hy-MT3-30B-A3B-GGUF',
    filename: 'Hy-MT3-30B-A3B-IQ2.gguf',
    recommendedRepetitionPenalty: 1.0,
    defaultExpertBits: 2,
    defaultQuantMode: 'q4',
    defaultQ2Group16: true,
  },
  '30b-a3b-q2g16': {
    variant: '30b-q2g16',
    repoId: 'tencent/Hy-MT3-30B-A3B-GGUF',
    filename: 'Hy-MT3-30B-A3B-IQ2.gguf',
    recommendedRepetitionPenalty: 1.0,
    defaultExpertBits: 2,
    defaultQuantMode: 'q4',
    defaultQ2Group16: true,
  },
  '30b-q4': {
    variant: '30b-q4',
    repoId: 'tencent/Hy-MT3-30B-A3B-GGUF',
    filename: 'Hy-MT3-30B-A3B-Q4_K_M.gguf',
    recommendedRepetitionPenalty: 1.0,
    defaultExpertBits: 4,
    defaultQuantMode: 'q4',
  },
  '30b-q3': {
    variant: '30b-q3',
    repoId: 'tencent/Hy-MT3-30B-A3B-GGUF',
    filename: 'Hy-MT3-30B-A3B-IQ2.gguf',
    recommendedRepetitionPenalty: 1.0,
    defaultExpertBits: 3,
    defaultQuantMode: 'q3',
  },
  '30b-mixed': {
    variant: '30b-mixed',
    repoId: 'tencent/Hy-MT3-30B-A3B-GGUF',
    filename: 'Hy-MT3-30B-A3B-IQ2.gguf',
    recommendedRepetitionPenalty: 1.0,
    defaultExpertBits: 3,
    defaultQuantMode: 'mixed',
  },
  '30b-compact': {
    variant: '30b-compact',
    repoId: 'tencent/Hy-MT3-30B-A3B-GGUF',
    filename: 'Hy-MT3-30B-A3B-IQ2.gguf',
    recommendedRepetitionPenalty: 1.0,
    defaultExpertBits: 2,
    defaultQuantMode: 'compact',
  },
};

function getHfEndpoints(): string[] {
  const endpoints: string[] = [];
  const envEndpoint = process.env.HF_ENDPOINT?.trim().replace(/\/+$/, '');
  if (envEndpoint) endpoints.push(envEndpoint);
  for (const fallback of ['https://hf-mirror.com', 'https://huggingface.co']) {
    if (!endpoints.includes(fallback)) endpoints.push(fallback);
  }
  return endpoints;
}

interface RangeProbeResult {
  supportsRange: boolean;
  totalSize: number;
}

async function probeRemoteRange(url: string, headers: Record<string, string>): Promise<RangeProbeResult> {
  try {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 30_000);
    try {
      const res = await fetch(url, { method: 'HEAD', signal: ctrl.signal, redirect: 'follow', headers });
      if (res.ok) {
        const len = Number(res.headers.get('content-length') ?? 0);
        const acceptRanges = (res.headers.get('accept-ranges') ?? '').toLowerCase();
        if (Number.isFinite(len) && len > 0 && acceptRanges.includes('bytes')) {
          return { supportsRange: true, totalSize: len };
        }
      }
    } finally {
      clearTimeout(timer);
    }
  } catch {
    // Fall through to 0-0 Range probe
  }

  try {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 30_000);
    try {
      const res = await fetch(url, {
        method: 'GET',
        signal: ctrl.signal,
        redirect: 'follow',
        headers: { ...headers, Range: 'bytes=0-0' },
      });
      await res.body?.cancel().catch(() => {});
      if (res.status === 206) {
        const cr = res.headers.get('content-range') ?? '';
        const m = cr.match(/bytes\s+\d+-\d+\/(\d+)/i);
        const total = m ? Number(m[1]) : 0;
        if (Number.isFinite(total) && total > 0) {
          return { supportsRange: true, totalSize: total };
        }
      }
      if (res.ok) {
        const len = Number(res.headers.get('content-length') ?? 0);
        return { supportsRange: false, totalSize: Number.isFinite(len) && len > 0 ? len : 0 };
      }
    } finally {
      clearTimeout(timer);
    }
  } catch {
    // Ignore probe errors and fall back to single-stream download
  }

  return { supportsRange: false, totalSize: 0 };
}

export interface DownloadStreamingOptions {
  concurrency?: number;
  minRangeBytes?: number;
}

export async function downloadStreaming(
  url: string,
  destPath: string,
  options: DownloadStreamingOptions = {}
): Promise<void> {
  const concurrency = Math.max(1, options.concurrency ?? 8);
  const minRangeBytes = options.minRangeBytes ?? 4 * 1024 * 1024;
  const headers = { 'User-Agent': `MTranServer/${VERSION}` };
  const fileName = path.basename(destPath);
  const tmpPath = `${destPath}.download`;
  await fs.rm(tmpPath, { force: true });

  const probe = await probeRemoteRange(url, headers);
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 3600_000);
  const fh = await fs.open(tmpPath, 'w+');

  try {
    let downloaded = 0;
    let nextLogPct = 5;
    const reportProgress = (total: number) => {
      if (total <= 0) return;
      const pct = Math.min(100, Math.floor((downloaded * 100) / total));
      if (pct >= nextLogPct) {
        while (nextLogPct <= pct) nextLogPct += 5;
        const dlMb = (downloaded / (1024 * 1024)).toFixed(1);
        const totMb = (total / (1024 * 1024)).toFixed(1);
        console.log(`[hy-mt3] download ${fileName}: ${pct}% (${dlMb}/${totMb} MB)`);
      }
    };

    if (probe.supportsRange && probe.totalSize >= minRangeBytes && concurrency > 1) {
      const totalSize = probe.totalSize;
      await fh.truncate(totalSize);

      const chunkSize = Math.min(
        32 * 1024 * 1024,
        Math.max(256 * 1024, Math.ceil(totalSize / (concurrency * 8)))
      );
      const chunks: Array<{ start: number; end: number }> = [];
      for (let start = 0; start < totalSize; start += chunkSize) {
        chunks.push({ start, end: Math.min(totalSize - 1, start + chunkSize - 1) });
      }

      let cursor = 0;
      const workerCount = Math.min(concurrency, chunks.length);
      const runWorker = async () => {
        while (true) {
          const idx = cursor++;
          if (idx >= chunks.length) return;
          const chunk = chunks[idx];
          let pos = chunk.start;
          const end = chunk.end;
          let lastErr: unknown;

          for (let attempt = 0; attempt < 3 && pos <= end; attempt++) {
            try {
              const res = await fetch(url, {
                signal: controller.signal,
                redirect: 'follow',
                headers: { ...headers, Range: `bytes=${pos}-${end}` },
              });
              if (res.status !== 206 || !res.body) {
                await res.body?.cancel().catch(() => {});
                throw new Error(`Expected HTTP 206 for range ${pos}-${end}, got ${res.status}`);
              }
              const reader = res.body.getReader();
              while (true) {
                const { done, value } = await reader.read();
                if (done) break;
                if (value && value.byteLength > 0) {
                  const maxLen = Math.min(value.byteLength, end - pos + 1);
                  let written = 0;
                  while (written < maxLen) {
                    const wr = await fh.write(value, written, maxLen - written, pos + written);
                    written += wr.bytesWritten;
                  }
                  pos += maxLen;
                  downloaded += maxLen;
                  reportProgress(totalSize);
                  if (pos > end) {
                    await reader.cancel().catch(() => {});
                    break;
                  }
                }
              }
              if (pos > end) {
                lastErr = undefined;
                break;
              }
              throw new Error(`Incomplete range ${chunk.start}-${end}: stopped at ${pos}`);
            } catch (error) {
              lastErr = error;
              if (controller.signal.aborted) throw error;
            }
          }
          if (lastErr) throw lastErr;
        }
      };

      await Promise.all(Array.from({ length: workerCount }, () => runWorker()));
      if (downloaded !== totalSize) {
        throw new Error(`Downloaded size mismatch for ${fileName}: got ${downloaded}, expected ${totalSize}`);
      }
    } else {
      const response = await fetch(url, {
        signal: controller.signal,
        redirect: 'follow',
        headers,
      });
      if (!response.ok || !response.body) {
        throw new Error(`HTTP ${response.status}: ${response.statusText}`);
      }
      const total = Number(response.headers.get('content-length') ?? probe.totalSize) || 0;
      const reader = response.body.getReader();
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (value && value.byteLength > 0) {
          let written = 0;
          while (written < value.byteLength) {
            const res = await fh.write(value, written, value.byteLength - written, downloaded + written);
            written += res.bytesWritten;
          }
          downloaded += value.byteLength;
          reportProgress(total);
        }
      }
    }

    await fh.close();
    await fs.rename(tmpPath, destPath);
  } catch (error) {
    controller.abort();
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

export function resolveExportSource(input?: string, variant?: string): ExportSourceSpec {
  const rawInput = (input ?? '').trim();
  const rawVariant = (variant ?? '').trim().toLowerCase();

  if (rawInput) {
    const lowerInput = rawInput.toLowerCase();
    if (EXPORT_VARIANTS[lowerInput]) {
      return EXPORT_VARIANTS[lowerInput];
    }
    const resolved = path.resolve(rawInput);
    const stem = path.basename(resolved, path.extname(resolved)).toLowerCase();
    const variantSpec = rawVariant ? EXPORT_VARIANTS[rawVariant] : undefined;
    const inferredVariant = variantSpec?.variant || rawVariant || (stem.includes('30b') ? '30b-a3b' : '1.8b');
    return {
      variant: inferredVariant,
      localPath: resolved,
      recommendedRepetitionPenalty: variantSpec?.recommendedRepetitionPenalty ?? (stem.includes('30b') ? 1.0 : 1.05),
      defaultExpertBits: variantSpec?.defaultExpertBits ?? 4,
      defaultQuantMode: variantSpec?.defaultQuantMode,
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
  expertBits?: 2 | 3 | 4;
  asymmetricMoe?: boolean;
  q2Group16?: boolean;
  quantMode?: HyMt3QuantMode;
  fp16Scales?: boolean;
  cacheDir?: string;
  maxRopePositions?: number;
}

function parseEnvQuantMode(): HyMt3QuantMode | undefined {
  const raw = process.env.MTRAN_EXPORT_QUANT?.trim().toLowerCase();
  if (raw === 'q4' || raw === 'q3' || raw === 'mixed' || raw === 'compact' || raw === 'g16') {
    return raw;
  }
  return undefined;
}

export async function exportHyMt3Model(options: ExportHyMt3ModelOptions): Promise<HyMt3PackageManifest> {
  const spec = resolveExportSource(options.input, options.variant);
  const envBitsRaw = process.env.MTRAN_EXPORT_MOE_BITS?.trim();
  const envBits: 2 | 3 | 4 | undefined =
    envBitsRaw === '2' ? 2 : envBitsRaw === '3' ? 3 : envBitsRaw === '4' ? 4 : undefined;
  const expertBits = options.expertBits ?? envBits ?? spec.defaultExpertBits;
  const quantMode = options.quantMode ?? parseEnvQuantMode() ?? spec.defaultQuantMode ?? 'q4';
  const q2Group16 = options.q2Group16 ?? spec.defaultQ2Group16 ?? (quantMode === 'g16');
  const fp16Env = process.env.MTRAN_EXPORT_FP16_SCALES?.trim().toLowerCase();
  const fp16Scales =
    options.fp16Scales ??
    (fp16Env === '1' || fp16Env === 'true' ? true : fp16Env === '0' || fp16Env === 'false' ? false : quantMode !== 'q4');
  const asymEnv = process.env.MTRAN_EXPORT_MOE_ASYM?.trim().toLowerCase();
  const asymmetricMoe = options.asymmetricMoe ?? (asymEnv === '1' || asymEnv === 'true' || asymEnv === 'yes');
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
      emitGpuOnnx: config.arch === 'hunyuan-dense' && quantMode === 'q4' && !fp16Scales,
      maxRopePositions: options.maxRopePositions,
      repetitionPenalty: spec.recommendedRepetitionPenalty,
      expertBits,
      asymmetricMoe,
      q2Group16,
      quantMode,
      fp16Scales,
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
