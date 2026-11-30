import { generateAssetMap } from './asset-map';

const files = generateAssetMap({
  sourceDir: 'ui/dist',
  outputFile: 'src/assets/ui.ts',
  exportName: 'assets',
  recursive: true,
  tsIgnoreComment: '// @ts-ignore -- Bundler file asset, not a JavaScript module.',
});

console.log(`Generated src/assets/ui.ts with ${files.length} assets`);
