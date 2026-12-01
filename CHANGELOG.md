## v5.6.2

- 新增 Hy-MT3（`1.8B` Dense 与 `30B-A3B` MoE）全硬件加速推理后端，完整覆盖 x86 CPU（AVX-VNNI）、NVIDIA CUDA（`sm_75/87/89/110/120`）、Apple Silicon（Metal 4 GPU + `IOSurface` 零拷贝 16 核 ANE NPU）与 Vulkan 1.4 核显（Intel UHD / AMD Radeon）。
- 引入 Bergamot 1-Shot 熵自适应投机草稿验证（`specJudgeMargin` / `specJudgeStrictMargin` / `specJudgeUncertainMargin` / `specFullPassAccept`）、长度分桶批调度、FP8/INT8 KV Cache 与 MoE 动态 Top-K / Q2-Q4 导出支持，实测在 Thor 上 `30B-A3B` 吞吐提升超过 `20x`。
- 优化 Docker 多阶段构建，支持 `cpu`、`webgpu` 与多架构 `cuda` 目标，并将 Hy-MT3 默认预导出模型（`1.8b` 与 `30b-a3b`）托管至 ModelScope（`Area4343/mtran-hy-mt3`）与 HuggingFace（`xxnuo/mtran-hy-mt3`），按 **ModelScope -> `hf-mirror.com` -> HuggingFace** 顺序自动拉取并校验 SHA-256。
- 修复 Windows ARM64 原生扩展编译和服务关闭时中断进行中的翻译请求的问题。跨平台发布验收覆盖模型按需加载与请求处理完成后关闭。

- 统一 Windows 和 Linux 的原生扩展源码校验，修复跨平台打包失败。

### English

- Introduces full-stack accelerated Hy-MT3 (`1.8B` Dense and `30B-A3B` MoE) inference backends across x86 CPU (AVX-VNNI), NVIDIA CUDA (`sm_75/87/89/110/120`), Apple Silicon (Metal 4 GPU + zero-copy `IOSurface` 16-core ANE NPU), and Vulkan 1.4 iGPUs (Intel UHD / AMD Radeon).
- Adds 1-shot entropy-adaptive Bergamot speculative verification (`specJudgeMargin` / `specJudgeStrictMargin` / `specJudgeUncertainMargin` / `specFullPassAccept`), length-bucketed batching, FP8/INT8 KV caching, and dynamic Top-K / Q2-Q4 MoE export, achieving `20x+` speedup on NVIDIA Thor for `30B-A3B`.
- Enhances multi-stage Docker builds (`cpu`, `webgpu`, and multi-arch `cuda` targets) and defaults pre-exported Hy-MT3 (`1.8b`, `30b-a3b`) auto-download with SHA-256 verification to **ModelScope (`Area4343/mtran-hy-mt3`) -> `hf-mirror.com` -> HuggingFace (`xxnuo/mtran-hy-mt3`)**.
- Fixes the Windows ARM64 native addon build and lets active translation requests finish during shutdown. Cross-platform release checks cover on-demand model loading and graceful shutdown.
- Fixes cross-platform packaging by using consistent source hashes for native addons on Windows and Linux.

更早的更新见 [HISTORY.md](HISTORY.md)。
