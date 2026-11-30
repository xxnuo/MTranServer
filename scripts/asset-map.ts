import fs from 'node:fs';
import path from 'node:path';

export interface AssetMapOptions {
  sourceDir: string;
  outputFile: string;
  exportName: string;
  recursive?: boolean;
  filter?: (filename: string, fullPath: string) => boolean;
  tsIgnoreComment?: string;
}

function collectFiles(dir: string, recursive: boolean): string[] {
  const entries = fs.readdirSync(dir, { withFileTypes: true });
  const files: string[] = [];
  for (const entry of entries) {
    const fullPath = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (recursive) files.push(...collectFiles(fullPath, true));
    } else if (entry.isFile()) {
      files.push(fullPath);
    }
  }
  return files;
}

/** Generate a deterministic TypeScript asset import map for Bun bundling. */
export function generateAssetMap(options: AssetMapOptions): string[] {
  const {
    sourceDir,
    outputFile,
    exportName,
    recursive = false,
    filter,
    tsIgnoreComment,
  } = options;

  const files = collectFiles(sourceDir, recursive)
    .filter((fullPath) => (filter ? filter(path.basename(fullPath), fullPath) : true))
    .sort((a, b) => {
      const relA = path.relative(sourceDir, a).replace(/\\/g, '/');
      const relB = path.relative(sourceDir, b).replace(/\\/g, '/');
      return relA < relB ? -1 : relA > relB ? 1 : 0;
    });

  const outputDir = path.dirname(outputFile);
  const imports = files
    .map((file, i) => {
      const relativePath = path.relative(outputDir, file);
      const importPath = (relativePath.startsWith('.') ? relativePath : `./${relativePath}`).replace(/\\/g, '/');
      const line = `import _asset${i} from "${importPath}" with { type: "file" };`;
      return tsIgnoreComment ? `${tsIgnoreComment}\n${line}` : line;
    })
    .join('\n');

  const assetMap = files
    .map((file, i) => {
      const urlPath = '/' + path.relative(sourceDir, file).replace(/\\/g, '/');
      return `  "${urlPath}": _asset${i}`;
    })
    .join(',\n');

  const code = `${imports}\n\nexport const ${exportName}: Record<string, string> = {\n${assetMap}\n};\n`;
  fs.mkdirSync(outputDir, { recursive: true });
  fs.writeFileSync(outputFile, code);
  return files;
}
