## v5.7.0

- 全面升级 Hy-MT3 CPU 推理性能与跨机指令集智能自适应：x86_64 运行时通过 CPUID/OSXSAVE/XGETBV 自动按序启用 `AVX-512 VNNI/VBMI`、`AVX-VNNI`、`AVX2+FMA+F16C` 并保留 `SSE2/scalar` 回退；ARM64 自动检测并启用 `I8MM`、`DotProd+FP16`、`NEON` 与 `scalar` 回退，同步覆盖便携版 Linux / npm / 桌面端发布包与 Windows ARM64 构建。
- 优化 CPU 多核与缓存调度：引入大小核（P/E Core）物理核识别与动态任务偷取、多 CCD L3 缓存亲和分片、32 层持久化团队屏障、BLIS L2 权重重排及 Linux 2MB 大页分配，大幅提升 `1.8B` 与 `30B-A3B` 在 CPU 模式下的吞吐与稳定性。
- 新增 Hy-MT3 `Q2_G16` / `Q3` 紧凑混合量化导出、`1.8B -> 30B` 自动级联投机推理、中日韩草稿标点与分词对齐、前缀切分不变词表缓存与零质量损失校准；无 `.lex` 词表的语向（如韩语）自动回退完整词表。
- 兼容翻译接口（沉浸式翻译 `/imme`、Google、DeepL、Kiss Translator、OpenAI 等兼容路由）支持按请求选择翻译模型档位。

### English

- Upgrades Hy-MT3 CPU inference and automatic per-machine ISA dispatch: x86_64 selects `AVX-512 VNNI/VBMI`, `AVX-VNNI`, `AVX2+FMA+F16C`, or `SSE2/scalar` at runtime via CPUID/OSXSAVE/XGETBV; ARM64 selects `I8MM`, `DotProd+FP16`, `NEON`, or `scalar` across local and portable Linux/npm/desktop builds as well as Windows ARM64.
- Optimizes CPU core and cache scheduling with P/E-core topology awareness and dynamic tile stealing, multi-CCD L3 sharding, persistent 32-layer team barriers, BLIS L2 panel packing, and Linux 2MB hugepage allocation for higher `1.8B` and `30B-A3B` CPU throughput.
- Adds Hy-MT3 `Q2_G16`/`Q3` mixed compact quantization export, `1.8B -> 30B` automatic speculative cascade, CJK draft normalization, prefix-split invariant shortlist caching, zero-loss entropy-adaptive verification defaults, and automatic full-vocab fallback for pairs without `.lex` shortlists (such as Korean).
- Adds per-request model selection support on compatible translation routes (`/imme`, Google, DeepL, Kiss Translator, and OpenAI-compatible endpoints).

更早的更新见 [HISTORY.md](HISTORY.md)。
