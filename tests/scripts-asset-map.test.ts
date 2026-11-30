import { expect, test } from 'bun:test';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { generateAssetMap } from '../scripts/asset-map';

test('generateAssetMap sorts entries deterministically and normalizes paths', () => {
  mkdirSync('.tmp', { recursive: true });
  const root = mkdtempSync(path.resolve('.tmp/asset-map-'));
  try {
    const sourceDir = path.join(root, 'dist');
    const nestedDir = path.join(sourceDir, 'assets');
    const outputFile = path.join(root, 'src/assets/ui.ts');
    mkdirSync(nestedDir, { recursive: true });
    writeFileSync(path.join(sourceDir, 'z.html'), '<html/>');
    writeFileSync(path.join(nestedDir, 'b.js'), 'console.log(1)');
    writeFileSync(path.join(nestedDir, 'a.css'), 'body{}');
    writeFileSync(path.join(nestedDir, 'skip.map'), '{}');

    const files = generateAssetMap({
      sourceDir,
      outputFile,
      exportName: 'assets',
      recursive: true,
      filter: (name) => !name.endsWith('.map'),
      tsIgnoreComment: '// @ts-ignore',
    });

    expect(files.map((f) => path.relative(sourceDir, f).replace(/\\/g, '/'))).toEqual([
      'assets/a.css',
      'assets/b.js',
      'z.html',
    ]);

    const code = readFileSync(outputFile, 'utf8');
    expect(code).toBe(
      [
        '// @ts-ignore',
        'import _asset0 from "../../dist/assets/a.css" with { type: "file" };',
        '// @ts-ignore',
        'import _asset1 from "../../dist/assets/b.js" with { type: "file" };',
        '// @ts-ignore',
        'import _asset2 from "../../dist/z.html" with { type: "file" };',
        '',
        'export const assets: Record<string, string> = {',
        '  "/assets/a.css": _asset0,',
        '  "/assets/b.js": _asset1,',
        '  "/z.html": _asset2',
        '};',
        '',
      ].join('\n'),
    );
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
