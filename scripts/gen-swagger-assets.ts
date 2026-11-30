import path from 'node:path';
import { generateAssetMap } from './asset-map';

const neededExtensions = new Set(['.css', '.js', '.png']);
const excludePatterns = [/\.map$/, /^index\./, /absolute-path/, /-es-bundle/];

const files = generateAssetMap({
  sourceDir: 'node_modules/swagger-ui-dist',
  outputFile: 'src/assets/swagger.ts',
  exportName: 'swaggerAssets',
  filter: (filename) =>
    neededExtensions.has(path.extname(filename)) &&
    !excludePatterns.some((pattern) => pattern.test(filename)),
});

console.log(`Generated src/assets/swagger.ts with ${files.length} assets`);
