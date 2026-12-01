# 恢复机器翻译（Firefox NMT）非 Fast 模式的说明

当前版本已移除机器翻译的非 Fast（传统全词表 K9）默认档位，并将 **Fast（Lexical Shortlist + 原生 SSRU 解码）** 设为传统机器翻译档位（公开代号 `fast` / 隐藏调试 ID `nmt/firefox`）的唯一默认实现。当某个 Mozilla 语向缺失 `.lex` 短名单文件时，系统会自动回退到标准 K9 模型。

底层非 Fast（K9）构建、转换与推理代码仍然保留在仓库中，未做删除。若后续因准确性对比或兼容性需要恢复非 Fast 模式，可按以下步骤还原。

## 保留的底层入口

1. **图转换与缓存层（`src/converter/cache.ts`、`src/converter/graph.ts`、`src/converter/worker.ts`）**
   - `ensureConverted(root, pair, source, repairSource, lexicalShortlist = true)`：第四个参数 `lexicalShortlist` 传入 `false` 时，仍走 `K9_CONVERSION` 路径构建标准全词表 `model.onnx`（`buildModel(weights, config, 'qall', false, nativeSsru)`）。
   - `SHORTLIST_CONVERSION` 与 `K9_CONVERSION` 的 `converterRevision` 哈希彼此独立，`compatible()` 会自动识别不同模式生成的 `manifest.json` 并在需要时重转模型。
2. **模型准备层（`src/models/records.ts`）**
   - `prepareModel(toLang, fromLang, version, lexicalShortlist = true, localOnly = false)`：传入 `lexicalShortlist = false` 即可准备非 Fast 的 K9 模型文件（不校验也不附带 `.lex`）。
3. **推理核心层（`src/core/engine.ts`）**
   - 当 `prepareModel` 返回的对象不含 `lex` 字段时，`TranslationEngine` 自动不启用 shortlist 裁剪，直接使用原生 `native-async` 或标准 ONNX Runtime 全词表解码。

## 恢复非 Fast 模式的两种方式

### 方式一：新增独立的非 Fast 模型档位（推荐，不影响现有多模型架构）

1. 在 `src/controllers/plugins/llm.controller.ts` 与 `src/services/engine.ts` 的模型解析中新增一个独立调试/档位 ID（例如 `nmt/firefox-standard`），映射 `TranslateServiceOptions` 中的模式标识。
2. 在 `src/services/engine.ts` 的 `getOrCreateSingleEngine` 中：
   - 按模型模式调用 `models.prepareModel(toLang, fromLang, undefined, useLexicalShortlist, localOnly)`。
   - 如需同一语向双模式共存而不互相覆盖 `<modelDir>/<from>_<to>/model.onnx`，请为标准模式使用独立子目录或扩展 `engines` Key（`${fromLang}-${toLang}-${useLexicalShortlist ? 'fast' : 'k9'}`）。
3. 在 `ui/src/lib/models.ts` 中视需要增补对应选项即可。

### 方式二：恢复配置项开关（`fast` / `--fast` / `MT_FAST`）

1. 在 `src/config/index.ts` 的 `Config` 接口、`getConfig()` 与 `mergeConfig()` 中恢复 `fast: boolean`（`getBool('--fast', 'MT_FAST', fileConfig.fast ?? false)`，若需保留 `false` 默认值）。
2. 在 `src/services/engine.ts` 的 `EngineInfo`、`loadingPromises` 与 `getOrCreateSingleEngine` 中，将写死的 `prepareModel(..., true, ...)` 改回读取 `getConfig().fast === true`，并在 `getOrCreateSingleEngine` 循环内保留配置变更校验与旧引擎销毁逻辑。
3. 在 `src/models/records.ts` 与 `src/converter/cache.ts` 将默认参数改回按需默认值，并在 `src/server/index.ts`、`src/main.ts`、`desktop/config.js`、`desktop/server.js` 中重新暴露 `fast` / `--fast` / `MT_FAST`。
