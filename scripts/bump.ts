import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';

const VERSION_REGEX = /^\d+\.\d+\.\d+$/;

export function parseVersion(rawVersion: string): string {
  const normalized = rawVersion.startsWith('v') ? rawVersion.slice(1) : rawVersion;
  if (!VERSION_REGEX.test(normalized)) {
    throw new Error(`Invalid version format: ${normalized}. Expected x.y.z`);
  }
  return normalized;
}

function updateJsonVersion(filePath: string, versionPath: string[], newVersion: string): void {
  if (!existsSync(filePath)) {
    throw new Error(`File not found: ${filePath}`);
  }
  const content = JSON.parse(readFileSync(filePath, 'utf8')) as Record<string, unknown>;
  let current: Record<string, unknown> = content;
  for (let i = 0; i < versionPath.length - 1; i++) {
    const next = current[versionPath[i]];
    if (next === undefined || typeof next !== 'object' || next === null) {
      throw new Error(`Path not found in ${filePath}: ${versionPath.join('.')}`);
    }
    current = next as Record<string, unknown>;
  }
  const lastKey = versionPath[versionPath.length - 1];
  if (current[lastKey] === undefined) {
    throw new Error(`Key not found in ${filePath}: ${versionPath.join('.')}`);
  }
  current[lastKey] = newVersion;
  writeFileSync(filePath, `${JSON.stringify(content, null, 2)}\n`);
  console.log(`Updated ${filePath}`);
}

function updateTsVersion(filePath: string, newVersion: string): void {
  if (!existsSync(filePath)) {
    throw new Error(`File not found: ${filePath}`);
  }
  const content = readFileSync(filePath, 'utf8');
  const regex = /export const VERSION = '.*';/;
  if (!regex.test(content)) {
    throw new Error(`Could not find VERSION constant in ${filePath}`);
  }
  writeFileSync(filePath, content.replace(regex, `export const VERSION = '${newVersion}';`));
  console.log(`Updated ${filePath}`);
}

/** Bump version consistently across package manifests, TSOA spec, and version module. */
export function bumpVersion(rawVersion: string, rootDir = process.cwd()): string {
  const newVersion = parseVersion(rawVersion);
  console.log(`Bumping version to ${newVersion}...`);

  updateJsonVersion(path.join(rootDir, 'package.json'), ['version'], newVersion);
  updateJsonVersion(path.join(rootDir, 'ui/package.json'), ['version'], newVersion);
  updateJsonVersion(path.join(rootDir, 'tsoa.json'), ['spec', 'spec', 'info', 'version'], newVersion);
  updateTsVersion(path.join(rootDir, 'src/version/index.ts'), newVersion);

  console.log('Version bump complete!');
  return newVersion;
}

if (import.meta.main) {
  const newVersionArg = Bun.argv[2];
  if (!newVersionArg) {
    console.error('Usage: bun run bump <version>');
    process.exit(1);
  }
  try {
    bumpVersion(newVersionArg);
  } catch (error) {
    console.error(error instanceof Error ? error.message : String(error));
    process.exit(1);
  }
}
