import { afterEach, expect, test } from 'bun:test';
import { createHash } from 'node:crypto';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { assertSafeFilename, fileHash, readSettledStat, replaceFile, sameStat } from '../src/converter/fs-utils';

const root = path.resolve(fileURLToPath(new URL('..', import.meta.url)));
const tempDirs: string[] = [];

afterEach(async () => {
  await Promise.all(tempDirs.splice(0).map(dir => rm(dir, { recursive: true, force: true })));
});

async function makeTempDir(prefix: string): Promise<string> {
  const base = path.join(root, '.tmp/swarm-core-engine');
  await mkdir(base, { recursive: true });
  const dir = await mkdtemp(path.join(base, prefix));
  tempDirs.push(dir);
  return dir;
}

async function runIsolated(script: string) {
  const child = Bun.spawn([process.execPath, '--eval', script], {
    cwd: root,
    stdout: 'pipe',
    stderr: 'pipe',
  });
  const [stdout, stderr, code] = await Promise.all([
    new Response(child.stdout).text(),
    new Response(child.stderr).text(),
    child.exited,
  ]);
  expect(code, stdout + stderr).toBe(0);
}

test('converter fs-utils handles safe filenames, streaming hash, stat tokens, and rollback', async () => {
  expect(assertSafeFilename('model.bin')).toBe('model.bin');
  expect(() => assertSafeFilename('')).toThrow('Invalid model filename');
  expect(() => assertSafeFilename('../escape.bin')).toThrow('Invalid model filename');
  expect(() => assertSafeFilename('dir/model.bin')).toThrow('Invalid model filename');

  const dir = await makeTempDir('fs-utils-');
  const file = path.join(dir, 'sample.bin');
  const content = Buffer.from('streaming-sha256-check');
  await writeFile(file, content);
  expect(await fileHash(file)).toBe(createHash('sha256').update(content).digest('hex'));

  const s1 = readSettledStat(file);
  expect(s1).not.toBeNull();
  expect(sameStat(s1!.token, s1!.token)).toBe(true);
  expect(sameStat(s1!.token, undefined)).toBe(false);
  expect(readSettledStat(path.join(dir, 'missing.bin'))).toBeNull();

  const dest = path.join(dir, 'target.txt');
  const staged = path.join(dir, 'staged.txt');
  await writeFile(dest, 'original');
  await writeFile(staged, 'updated');
  await replaceFile(staged, dest);
  expect(await readFile(dest, 'utf8')).toBe('updated');

  await expect(replaceFile(path.join(dir, 'does-not-exist.tmp'), dest)).rejects.toThrow();
  expect(await readFile(dest, 'utf8')).toBe('updated');
});

test('models registry handles offline loading, version selection, filename validation, and download repair', async () => {
  const dir = await makeTempDir('records-');
  const script = `
    import { mock } from 'bun:test';
    import assert from 'node:assert/strict';
    import { createHash } from 'node:crypto';
    import fs from 'node:fs/promises';
    import path from 'node:path';
    import { setConfig } from './src/config/index.ts';

    const root = ${JSON.stringify(dir)};
    const modelBytes = Buffer.from('marian-model-bytes');
    const vocabBytes = Buffer.from('vocab-bytes');
    const sha = buf => createHash('sha256').update(buf).digest('hex');

    const recordsPayload = {
      data: [
        {
          id: 'r-old', name: 'old', schema: 1, version: '1.0', fileType: 'model',
          sourceLanguage: 'en', targetLanguage: 'de', last_modified: 1,
          attachment: { filename: 'model.ende.v1.bin', location: 'loc/old', hash: 'unused', size: 1, mimetype: 'application/octet-stream' },
        },
        {
          id: 'r-new', name: 'new', schema: 1, version: '2.0', fileType: 'model',
          sourceLanguage: 'en', targetLanguage: 'de', last_modified: 2,
          decompressedHash: sha(modelBytes),
          attachment: { filename: 'model.ende.v2.bin', location: 'loc/model', hash: sha(modelBytes), size: modelBytes.length, mimetype: 'application/octet-stream' },
        },
        {
          id: 'r-vocab', name: 'vocab', schema: 1, version: '1.0', fileType: 'vocab',
          sourceLanguage: 'en', targetLanguage: 'de', last_modified: 2,
          decompressedHash: sha(vocabBytes),
          attachment: { filename: 'vocab.ende.spm', location: 'loc/vocab', hash: sha(vocabBytes), size: vocabBytes.length, mimetype: 'application/octet-stream' },
        },
        {
          id: 'r-bad', name: 'bad', schema: 1, version: '1.0', fileType: 'model',
          sourceLanguage: 'fr', targetLanguage: 'es', last_modified: 1,
          attachment: { filename: '../evil.bin', location: 'loc/bad', hash: '0', size: 1, mimetype: 'application/octet-stream' },
        },
      ],
    };

    // Like en_ko, the newer model replaces the shared vocabulary with two separate files.
    for (const fileType of ['srcvocab', 'trgvocab']) {
      recordsPayload.data.push({ ...recordsPayload.data[2], version: '2.0', fileType,
        attachment: { ...recordsPayload.data[2].attachment, filename: fileType + '.spm' } });
    }

    // 1. Offline mode fails on missing/corrupt cache, then succeeds on valid records.json.
    setConfig({ configDir: root, modelDir: root, enableOfflineMode: true });
    const models = await import('./src/models/records.ts');
    await assert.rejects(() => models.initRecords(), /offline mode/);
    await fs.writeFile(path.join(root, 'records.json'), JSON.stringify({ nope: true }));
    await assert.rejects(() => models.initRecords(), /Invalid cached model registry/);
    await fs.writeFile(path.join(root, 'records.json'), JSON.stringify(recordsPayload));
    await models.initRecords();

    assert.equal(models.hasLanguagePair('en', 'de'), true);
    assert.equal(models.hasLanguagePair('de', 'en'), false);
    assert.deepEqual(models.getLanguagePairs().sort(), ['en_de', 'fr_es']);
    assert.deepEqual(models.getSupportedLanguages().sort(), ['de', 'en', 'es', 'fr']);
    await assert.rejects(() => models.getModelFiles(root, 'ja', 'ko'), /No model found/);
    await assert.rejects(() => models.getModelFiles(root, 'fr', 'es'), /Invalid model filename/);

    // 2. Online mode coalesces initRecords and downloads/verifies latest version files.
    let fetches = 0;
    mock.module('./src/core/factory.ts', () => ({
      createDownloader: () => ({
        async download({ url, outputPath }) {
          fetches++;
          if (url.endsWith('/records')) await fs.writeFile(outputPath, JSON.stringify(recordsPayload));
          else if (url.endsWith('/loc/model')) await fs.writeFile(outputPath, modelBytes);
          else if (url.endsWith('/loc/vocab')) await fs.writeFile(outputPath, vocabBytes);
          else throw new Error('unexpected url ' + url);
        },
        async decompress() { throw new Error('unused'); },
      }),
    }));
    mock.module('./src/converter/cache.ts', () => ({
      ensureConverted: async (_dir, _pair, _src, repair) => {
        const repaired = await repair();
        return { directory: path.join(root, 'en_de'), identity: 'ok', model: path.join(root, 'en_de/model.onnx'), sourceVocab: repaired.vocab_src, targetVocab: repaired.vocab_trg, sourceModel: repaired.model };
      },
    }));

    setConfig({ configDir: root, modelDir: root, enableOfflineMode: false });
    await Promise.all([models.initRecords(), models.initRecords()]);
    assert.equal(fetches, 1);

    const prepared = await models.prepareModel('de', 'en');
    assert.equal(path.basename(prepared.sourceModel), 'model.ende.v2.bin');
    assert.equal(path.basename(prepared.sourceVocab), 'srcvocab.spm');
    assert.equal(path.basename(prepared.targetVocab), 'trgvocab.spm');
    assert.equal(fetches, 4);

    // Subsequent prepareModel sees up-to-date hashes and skips re-downloading.
    await models.prepareModel('de', 'en');
    assert.equal(fetches, 4);
  `;
  await runIsolated(script);
});
