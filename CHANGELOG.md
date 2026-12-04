## v5.7.1

- 修复英语翻译到韩语（`en_ko`）时模型转换失败的问题。下载器按模型版本和架构匹配词表，已有下载可直接重试。
- Hy-MT3 CUDA 支持 Q3、Q2 和 Q2_G16 量化，更新投机解码检查，并修复权重上传和清零操作的 CUDA 流使用问题。

### English

- Fix English-to-Korean (`en_ko`) model conversion by selecting vocabularies from the same model version and architecture. Existing downloads can be retried in place.
- Add Q3, Q2 and Q2_G16 quantization support and speculative decoding checks to Hy-MT3 CUDA, and fix CUDA stream use for weight uploads and buffer clearing.

更早的更新见 [HISTORY.md](HISTORY.md)。
