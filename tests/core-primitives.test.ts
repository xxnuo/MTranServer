import { afterEach, expect, mock, spyOn, test } from 'bun:test';
import { createHash } from 'node:crypto';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import protobuf from 'protobufjs';
import { SentencePieceProcessor } from '@sctg/sentencepiece-js';
import { createDownloader, Downloader } from '../src/core/factory';
import { acquireGate, encodeInt64Ids, releaseGate, runBoundedPool, splitOuterWhitespace, type GateState } from '../src/core/internal';
import { Tokenizer } from '../src/core/tokenizer';
import { TranslationEngine } from '../src/core/engine';

const tempDirs: string[] = [];

afterEach(async () => {
  mock.restore();
  await Promise.all(tempDirs.splice(0).map(dir => rm(dir, { recursive: true, force: true })));
});

async function makeTempDir(prefix: string): Promise<string> {
  const base = path.resolve('.tmp/swarm-core-engine');
  await mkdir(base, { recursive: true });
  const dir = await mkdtemp(path.join(base, prefix));
  tempDirs.push(dir);
  return dir;
}

function makeVocab(size: number, eos: number): Uint8Array {
  const w = protobuf.Writer.create();
  for (let i = 0; i < size; i++) {
    w.uint32(10).fork().uint32(10).string(`t${i}`).uint32(24).int32(1).ldelim();
  }
  w.uint32(18).fork().uint32(336).int32(eos).ldelim();
  return w.finish();
}

test('core internal helpers handle gates, pools, whitespace, and int64 packing', async () => {
  expect(splitOuterWhitespace('')).toBeNull();
  expect(splitOuterWhitespace('   \t\n ')).toBeNull();
  expect(splitOuterWhitespace('hello')).toEqual({ before: '', content: 'hello', after: '' });
  expect(splitOuterWhitespace('  hello world\n')).toEqual({ before: '  ', content: 'hello world', after: '\n' });
  expect(splitOuterWhitespace('\u00A0hi\u00A0')).toEqual({ before: '\u00A0', content: 'hi', after: '\u00A0' });

  expect(Array.from(encodeInt64Ids([3, 7, 9]))).toEqual([3n, 7n, 9n]);
  expect(Array.from(encodeInt64Ids([3, 7], 0))).toEqual([3n, 7n, 0n]);

  const gate: GateState = { running: 0, waiters: [] };
  expect(acquireGate(gate, 1)).toBeUndefined();
  expect(gate.running).toBe(1);
  let woke = false;
  const waiting = acquireGate(gate, 1)!.then(() => { woke = true; });
  expect(gate.waiters.length).toBe(1);
  releaseGate(gate, 1);
  await waiting;
  expect(woke).toBe(true);
  expect(gate.running).toBe(1);
  releaseGate(gate, 1);
  expect(gate.running).toBe(0);

  const visited: number[] = [];
  await expect(runBoundedPool(5, 2, async idx => {
    visited.push(idx);
    if (idx === 1) throw new Error('pool-boom');
    return idx;
  })).rejects.toThrow('pool-boom');
  expect(visited.length).toBeLessThanOrEqual(3);

  const yielded = await runBoundedPool(4, 2, async idx => idx, workerIdx => workerIdx > 0);
  expect(yielded).toEqual([0, 1, 2, 3]);
});

test('Downloader validates HTTP status, SHA-256 hash, timeout abort, and zstd failure', async () => {
  const dir = await makeTempDir('downloader-');
  const payload = Buffer.from('mtran-payload-data');
  const sha256 = createHash('sha256').update(payload).digest('hex');
  const fetchMock = spyOn(globalThis, 'fetch').mockImplementation(async (input: any, init?: RequestInit) => {
    const url = String(input);
    if (url.endsWith('/ok')) return new Response(payload, { status: 200 });
    if (url.endsWith('/503')) return new Response('unavailable', { status: 503, statusText: 'Service Unavailable' });
    if (url.endsWith('/slow')) {
      return new Promise<Response>((_resolve, reject) => {
        init?.signal?.addEventListener('abort', () => reject(new Error('Aborted')));
      });
    }
    throw new Error(`unexpected url ${url}`);
  });

  const downloader = createDownloader();
  const okOut = path.join(dir, 'ok.bin');
  await downloader.download({ url: 'https://example.test/ok', outputPath: okOut, hash: sha256 });
  expect(await readFile(okOut)).toEqual(payload);
  expect(fetchMock).toHaveBeenCalled();

  await expect(downloader.download({ url: 'https://example.test/ok', outputPath: path.join(dir, 'bad.bin'), hash: 'deadbeef' }))
    .rejects.toThrow('Download hash mismatch');
  await expect(downloader.download({ url: 'https://example.test/503', outputPath: path.join(dir, '503.bin') }))
    .rejects.toThrow('HTTP 503');

  const shortTimeout = new Downloader(15);
  await expect(shortTimeout.download({ url: 'https://example.test/slow', outputPath: path.join(dir, 'slow.bin') }))
    .rejects.toThrow('Aborted');

  const invalidZst = path.join(dir, 'corrupt.zst');
  await writeFile(invalidZst, Buffer.from([1, 2, 3, 4]));
  await expect(downloader.decompress(invalidZst, path.join(dir, 'out.bin'))).rejects.toThrow();
});

test('Tokenizer rejects invalid EOS/vocab and throws if retained after close', async () => {
  const dir = await makeTempDir('tokenizer-');
  const badVocab = path.join(dir, 'bad-eos.spm');
  await writeFile(badVocab, makeVocab(4, 9));
  await expect(Tokenizer.load(badVocab)).rejects.toThrow('Invalid SentencePiece vocabulary or EOS token');

  const goodVocab = path.join(dir, 'good.spm');
  await writeFile(goodVocab, makeVocab(8, 2));
  let deletes = 0;
  spyOn(SentencePieceProcessor.prototype, 'loadFromB64StringModel').mockImplementation(async function (this: any) {
    this.processor = { status: () => ({ ToString: () => 'OK', delete() {} }), delete() { deletes++; } };
  });
  const tok = await Tokenizer.load(goodVocab);
  tok.close();
  expect(deletes).toBe(1);
  expect(() => tok.retain()).toThrow('Tokenizer already closed');
  tok.close();
  expect(deletes).toBe(1);
});

test('TranslationEngine rejects uninitialized, closed, and invalid max-concurrent-runs calls', async () => {
  const engine = new TranslationEngine();
  await expect(engine.translateAsync('hello')).rejects.toThrow('Engine not initialized or closing');
  await expect(engine.translateBatchAsync(['a', 'b'])).rejects.toThrow('Engine not initialized or closing');

  const dummyModel = { directory: '.', identity: 'id', model: 'm.onnx', sourceVocab: 's', targetVocab: 't' };
  await expect(engine.init(dummyModel, { 'max-concurrent-runs': 0 })).rejects.toThrow('positive integer');
  await expect(engine.init(dummyModel, { 'max-concurrent-runs': 1.5 })).rejects.toThrow('positive integer');

  const engine2 = new TranslationEngine();
  await engine2.destroy();
  await expect(engine2.init(dummyModel)).rejects.toThrow('Engine is closing');

  const engine3 = new TranslationEngine() as any;
  engine3.session = { release: async () => {} };
  engine3.backend = { provider: 'cpu', maxConcurrentRuns: 1 };
  expect(await engine3.translateBatchAsync([])).toEqual([]);
  engine3.tokenLimit = 1;
  engine3.src = { eos: 0, size: 10, encode: () => [2, 3], close() {} };
  await expect(engine3.translateAsync('x')).rejects.toThrow('Single character exceeds model input limit');
  await engine3.destroy();
});
