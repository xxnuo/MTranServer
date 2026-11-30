import { createHash } from 'node:crypto';
import { createReadStream, statSync } from 'node:fs';
import fs from 'node:fs/promises';
import path from 'node:path';

export const VALID_PAIR_RE = /^[A-Za-z0-9-]+_[A-Za-z0-9-]+$/;

/** Compute streaming SHA-256 hex digest without buffering the entire file in memory. */
export async function fileHash(file: string): Promise<string> {
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(file)) hash.update(chunk);
  return hash.digest('hex');
}

export interface StatToken {
  ino: string;
  size: string;
  mtimeNs: string;
}

/** Read inode/size/mtimeNs and whether the file has been untouched long enough to avoid coarse timestamp races. */
export function readSettledStat(filePath: string): { token: StatToken; settled: boolean } | null {
  try {
    const st = statSync(filePath, { bigint: true, throwIfNoEntry: false });
    if (!st) return null;
    const mtimeMs = Number(st.mtimeNs / 1_000_000n);
    return {
      token: { ino: st.ino.toString(), size: st.size.toString(), mtimeNs: st.mtimeNs.toString() },
      settled: mtimeMs + 25 < Date.now(),
    };
  } catch {
    return null;
  }
}

export function sameStat(a: StatToken | undefined, b: StatToken | undefined): boolean {
  return !!a && !!b && a.ino === b.ino && a.size === b.size && a.mtimeNs === b.mtimeNs;
}

export async function pathExists(file: string): Promise<boolean> {
  try {
    await fs.access(file);
    return true;
  } catch {
    return false;
  }
}

/** Atomically replace `destination` with `staged`, rolling back via `.previous` if the rename fails. */
export async function replaceFile(staged: string, destination: string): Promise<void> {
  const previous = destination + '.previous';
  await fs.rm(previous, { force: true });
  if (await pathExists(destination)) await fs.rename(destination, previous);
  try {
    await fs.rename(staged, destination);
    await fs.rm(previous, { force: true });
  } catch (error) {
    if (await pathExists(previous)) await fs.rename(previous, destination);
    throw error;
  }
}

export function assertSafeFilename(filename: string): string {
  if (!filename || path.basename(filename) !== filename) {
    throw new Error('Invalid model filename');
  }
  return filename;
}
