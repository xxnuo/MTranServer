import { endianness } from 'node:os';
import { createRequire } from 'node:module';
import path from 'node:path';

export const littleEndian = endianness() === 'LE';

export function getOrtNativeDir(): string {
  const require = createRequire(import.meta.url);
  return path.resolve(path.dirname(require.resolve('onnxruntime-node')), '../bin/napi-v6', process.platform, process.arch);
}

export interface GateState {
  running: number;
  waiters: Array<() => void>;
}

/** Acquire a FIFO slot under `limit`; returns undefined synchronously when a slot is free. */
export function acquireGate(gate: GateState, limit: number): Promise<void> | undefined {
  if (gate.running >= limit) {
    return new Promise<void>(resolve => gate.waiters.push(resolve));
  }
  gate.running++;
  return undefined;
}

/** Release a slot and wake queued waiters while under `limit`. */
export function releaseGate(gate: GateState, limit: number): void {
  gate.running--;
  while (gate.waiters.length && gate.running < limit) {
    gate.running++;
    gate.waiters.shift()!();
  }
}

/** Execute `count` indexed items across up to `concurrency` async workers, stopping on first error or yield. */
export async function runBoundedPool<T>(
  count: number,
  concurrency: number,
  worker: (index: number, workerIndex: number) => Promise<T>,
  shouldYield?: (workerIndex: number) => boolean
): Promise<T[]> {
  const results = new Array<T>(count);
  let next = 0;
  let failed = false;
  let failure: unknown;
  await Promise.all(
    Array.from({ length: Math.min(count, Math.max(1, concurrency)) }, async (_, workerIndex) => {
      while (!failed && next < count) {
        if (shouldYield?.(workerIndex)) return;
        const index = next++;
        try {
          results[index] = await worker(index, workerIndex);
        } catch (error) {
          if (!failed) {
            failed = true;
            failure = error;
          }
        }
      }
    })
  );
  if (failed) throw failure;
  return results;
}

/** Split leading and trailing whitespace while preserving exact outer substrings; returns null for blank text. */
export function splitOuterWhitespace(text: string): { before: string; content: string; after: string } | null {
  if (!text) return null;
  let before = '';
  let content = text;
  let after = '';
  const firstCode = text.charCodeAt(0);
  const lastCode = text.charCodeAt(text.length - 1);
  if (firstCode <= 32 || lastCode <= 32 || firstCode >= 160 || lastCode >= 160) {
    const trimmed = text.trim();
    if (!trimmed) return null;
    if (trimmed.length !== text.length) {
      const start = text.indexOf(trimmed);
      before = text.slice(0, start);
      content = trimmed;
      after = text.slice(start + trimmed.length);
    }
  }
  return { before, content, after };
}

/** Pack non-negative 32-bit integers into a BigInt64Array, optionally appending a trailing element. */
export function encodeInt64Ids(ids: ArrayLike<number>, trailing?: number): BigInt64Array {
  const len = ids.length;
  const out = new BigInt64Array(trailing === undefined ? len : len + 1);
  if (littleEndian) {
    const i32 = new Int32Array(out.buffer);
    for (let i = 0; i < len; i++) i32[i << 1] = ids[i];
    if (trailing !== undefined) i32[len << 1] = trailing;
  } else {
    for (let i = 0; i < len; i++) out[i] = BigInt(ids[i]);
    if (trailing !== undefined) out[len] = BigInt(trailing);
  }
  return out;
}
