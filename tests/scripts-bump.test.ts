import { expect, test } from 'bun:test';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { bumpVersion, parseVersion } from '../scripts/bump';

test('parseVersion normalizes v-prefix and rejects invalid semver', () => {
  expect(parseVersion('v5.6.0')).toBe('5.6.0');
  expect(parseVersion('5.6.0')).toBe('5.6.0');
  expect(() => parseVersion('5.6')).toThrow(/Invalid version format/);
  expect(() => parseVersion('5.6.0-beta.1')).toThrow(/Invalid version format/);
});

test('bumpVersion updates all targets and fails loudly if a target is missing', () => {
  mkdirSync('.tmp', { recursive: true });
  const root = mkdtempSync(path.resolve('.tmp/bump-test-'));
  try {
    mkdirSync(path.join(root, 'ui'), { recursive: true });
    mkdirSync(path.join(root, 'src/version'), { recursive: true });
    writeFileSync(path.join(root, 'package.json'), JSON.stringify({ name: 'x', version: '1.0.0' }, null, 2));
    writeFileSync(path.join(root, 'ui/package.json'), JSON.stringify({ name: 'ui', version: '1.0.0' }, null, 2));
    writeFileSync(
      path.join(root, 'tsoa.json'),
      JSON.stringify({ spec: { spec: { info: { version: '1.0.0' } } } }, null, 2),
    );
    writeFileSync(path.join(root, 'src/version/index.ts'), "export const VERSION = '1.0.0';\n");

    expect(bumpVersion('v2.3.4', root)).toBe('2.3.4');

    expect(JSON.parse(readFileSync(path.join(root, 'package.json'), 'utf8')).version).toBe('2.3.4');
    expect(JSON.parse(readFileSync(path.join(root, 'ui/package.json'), 'utf8')).version).toBe('2.3.4');
    expect(JSON.parse(readFileSync(path.join(root, 'tsoa.json'), 'utf8')).spec.spec.info.version).toBe('2.3.4');
    expect(readFileSync(path.join(root, 'src/version/index.ts'), 'utf8')).toBe("export const VERSION = '2.3.4';\n");

    writeFileSync(path.join(root, 'src/version/index.ts'), 'export const OTHER = 1;\n');
    expect(() => bumpVersion('2.3.5', root)).toThrow(/Could not find VERSION constant/);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
