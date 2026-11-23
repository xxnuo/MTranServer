import crypto from 'crypto';
import { LRUCache } from 'lru-cache';
import { getConfig } from '@/config/index.js';

let cache: LRUCache<string, string> | null = null;
let currentMaxSize = 0;

function getActiveCache(): LRUCache<string, string> | null {
  const maxSize = getConfig().cacheSize;
  if (maxSize <= 0) {
    cache = null;
    currentMaxSize = 0;
    return null;
  }
  if (!cache || currentMaxSize !== maxSize) {
    cache = new LRUCache<string, string>({ max: maxSize });
    currentMaxSize = maxSize;
  }
  return cache;
}

/**
 * Generates a collision-resistant cache key from arguments.
 * Uses a null character separator to distinguish boundaries.
 */
function getCacheKey(args: any[]): string {
  const hash = crypto.createHash('sha1');
  for (const arg of args) {
    hash.update(String(arg));
    // Use a null character as a separator to prevent collisions
    // e.g. ["ab", "c"] vs ["a", "bc"]
    hash.update('\0');
  }
  return hash.digest('hex');
}

export function readCache(args: any[]): string | null {
  const active = getActiveCache();
  if (!active) return null;

  const key = getCacheKey(args);
  return active.get(key) || null;
}

export function writeCache(result: string, args: any[]): void {
  const active = getActiveCache();
  if (!active) return;

  const key = getCacheKey(args);
  active.set(key, result);
}