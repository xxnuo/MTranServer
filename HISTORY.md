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

## v5.6.3

- Docker Hub 和 GHCR 发布 Hy-MT3 CUDA 镜像，提供 `5.6.3-cuda` 和 `cuda` 标签，支持 Linux AMD64 和 ARM64。
- Windows 和 Linux 的默认桌面安装包内置 Hy-MT3 CUDA worker，支持 x64 和 ARM64，可在 Hy-MT3 设置中选择 `cuda`。

### English

- Publishes Hy-MT3 CUDA images on Docker Hub and GHCR under `5.6.3-cuda` and `cuda` for Linux AMD64 and ARM64.
- Bundles the Hy-MT3 CUDA worker in the standard Windows and Linux x64 and ARM64 desktop installers. Select `cuda` in Hy-MT3 settings to use it.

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

## v5.6.1

- 新增 Hy-MT3（`1.8B` Dense 与 `30B-A3B` MoE）全硬件加速推理后端，完整覆盖 x86 CPU（AVX-VNNI）、NVIDIA CUDA（`sm_75/87/89/110/120`）、Apple Silicon（Metal 4 GPU + `IOSurface` 零拷贝 16 核 ANE NPU）与 Vulkan 1.4 核显（Intel UHD / AMD Radeon）。
- 引入 Bergamot 1-Shot 熵自适应投机草稿验证（`specJudgeMargin` / `specJudgeStrictMargin` / `specJudgeUncertainMargin` / `specFullPassAccept`）、长度分桶批调度、FP8/INT8 KV Cache 与 MoE 动态 Top-K / Q2-Q4 导出支持，实测在 Thor 上 `30B-A3B` 吞吐提升超过 `20x`。
- 优化 Docker 多阶段构建，支持 `cpu`、`webgpu` 与多架构 `cuda` 目标，并将 Hy-MT3 默认预导出模型（`1.8b` 与 `30b-a3b`）托管至 ModelScope（`Area4343/mtran-hy-mt3`）与 HuggingFace（`xxnuo/mtran-hy-mt3`），按 **ModelScope -> `hf-mirror.com` -> HuggingFace** 顺序自动拉取并校验 SHA-256。

- 修复 Windows ARM64 原生扩展编译和服务关闭时中断进行中的翻译请求的问题。跨平台发布验收覆盖模型按需加载与请求处理完成后关闭。

### English

- Introduces full-stack accelerated Hy-MT3 (`1.8B` Dense and `30B-A3B` MoE) inference backends across x86 CPU (AVX-VNNI), NVIDIA CUDA (`sm_75/87/89/110/120`), Apple Silicon (Metal 4 GPU + zero-copy `IOSurface` 16-core ANE NPU), and Vulkan 1.4 iGPUs (Intel UHD / AMD Radeon).
- Adds 1-shot entropy-adaptive Bergamot speculative verification (`specJudgeMargin` / `specJudgeStrictMargin` / `specJudgeUncertainMargin` / `specFullPassAccept`), length-bucketed batching, FP8/INT8 KV caching, and dynamic Top-K / Q2-Q4 MoE export, achieving `20x+` speedup on NVIDIA Thor for `30B-A3B`.
- Enhances multi-stage Docker builds (`cpu`, `webgpu`, and multi-arch `cuda` targets) and defaults pre-exported Hy-MT3 (`1.8b`, `30b-a3b`) auto-download with SHA-256 verification to **ModelScope (`Area4343/mtran-hy-mt3`) -> `hf-mirror.com` -> HuggingFace (`xxnuo/mtran-hy-mt3`)**.
- Fixes the Windows ARM64 native addon build and lets active translation requests finish during shutdown. Cross-platform release checks cover on-demand model loading and graceful shutdown.

## v5.6.0

- 新增 Hy-MT3（`1.8B` Dense 与 `30B-A3B` MoE）全硬件加速推理后端，完整覆盖 x86 CPU（AVX-VNNI）、NVIDIA CUDA（`sm_75/87/89/110/120`）、Apple Silicon（Metal 4 GPU + `IOSurface` 零拷贝 16 核 ANE NPU）与 Vulkan 1.4 核显（Intel UHD / AMD Radeon）。
- 引入 Bergamot 1-Shot 熵自适应投机草稿验证（`specJudgeMargin` / `specJudgeStrictMargin` / `specJudgeUncertainMargin` / `specFullPassAccept`）、长度分桶批调度、FP8/INT8 KV Cache 与 MoE 动态 Top-K / Q2-Q4 导出支持，实测在 Thor 上 `30B-A3B` 吞吐提升超过 `20x`。
- 优化 Docker 多阶段构建，支持 `cpu`、`webgpu` 与多架构 `cuda` 目标，并将 Hy-MT3 默认预导出模型（`1.8b` 与 `30b-a3b`）托管至 ModelScope（`Area4343/mtran-hy-mt3`）与 HuggingFace（`xxnuo/mtran-hy-mt3`），按 **ModelScope -> `hf-mirror.com` -> HuggingFace** 顺序自动拉取并校验 SHA-256。

### English

- Introduces full-stack accelerated Hy-MT3 (`1.8B` Dense and `30B-A3B` MoE) inference backends across x86 CPU (AVX-VNNI), NVIDIA CUDA (`sm_75/87/89/110/120`), Apple Silicon (Metal 4 GPU + zero-copy `IOSurface` 16-core ANE NPU), and Vulkan 1.4 iGPUs (Intel UHD / AMD Radeon).
- Adds 1-shot entropy-adaptive Bergamot speculative verification (`specJudgeMargin` / `specJudgeStrictMargin` / `specJudgeUncertainMargin` / `specFullPassAccept`), length-bucketed batching, FP8/INT8 KV caching, and dynamic Top-K / Q2-Q4 MoE export, achieving `20x+` speedup on NVIDIA Thor for `30B-A3B`.
- Enhances multi-stage Docker builds (`cpu`, `webgpu`, and multi-arch `cuda` targets) and defaults pre-exported Hy-MT3 (`1.8b`, `30b-a3b`) auto-download with SHA-256 verification to **ModelScope (`Area4343/mtran-hy-mt3`) -> `hf-mirror.com` -> HuggingFace (`xxnuo/mtran-hy-mt3`)**.

## v5.5.0

- 全栈优化 ONNX 普通模式（`--no-fast`）与 Fast 模式（`--fast`）：引入紧凑 INT8 `SsruTranslate` 融合图（`-ssru-v3.onnx`）、ragged C++ 原生编码器与连续批解码器，同时保持标准 ONNX（含 WASM）与跨平台兼容。
- 新增 `N x K4` AVX-VNNI / AVX-512 VNNI 微内核、`PcorePool` + `TeamBarrier` 持久化团队并行与混合连续批调度，消除双重模型加载并显著降低内存占用（热态约 `442–506 MiB`）与热启动耗时（约 `0.78–0.98 s`）。
- 新增 Linux cgroup v2 `cpu.max` 与 cgroup v1 CPU 配额感知，防止受限容器内过度建线程与单核绑核竞争。
- 更新全部语言 README、i5-14400 ABBA 实测报告与 Ryzen 9 9950X（4 CPU 配额）同口径对比 LinguaSpark 报告。

### English

- Full-stack performance optimization for both ONNX Normal (`--no-fast`) and Fast (`--fast`) modes: introduces the compact INT8 `SsruTranslate` fused graph (`-ssru-v3.onnx`), a ragged C++ native encoder, and continuous batch decoding while preserving standard ONNX (including WASM) and cross-platform compatibility.
- Adds `N x K4` AVX-VNNI / AVX-512 VNNI microkernels, persistent `PcorePool` + `TeamBarrier` team parallelism, and hybrid continuous batch scheduling; eliminates duplicate model loading and substantially reduces memory footprint (~`442–506 MiB` warm RSS) and warm startup latency (~`0.78–0.98 s`).
- Adds Linux cgroup v2 `cpu.max` and cgroup v1 CPU quota awareness to prevent thread oversubscription and per-core pinning contention in CPU-limited containers.
- Updates all localized README benchmark tables, the i5-14400 ABBA optimization report, and the Ryzen 9 9950X (4 CPU quota) comparison against LinguaSpark.

## v5.4.6

- 使用 GitHub Actions 内置令牌创建 GitHub Release，修复发布时的凭据错误。
- 推送版本标签会自动发布 npm 包和 Docker 镜像。npm 使用 OIDC Trusted Publishing。
- Intel Mac 的 CI 在缓存未命中时，下载并校验项目中保存的 ONNX Runtime 1.30.0 构建。

### English

- Use the built-in GitHub Actions token to create GitHub releases and fix the credential error.
- Pushing a version tag automatically publishes the npm package and Docker images. npm uses OIDC trusted publishing.
- On an Intel Mac CI cache miss, download and verify the archived ONNX Runtime 1.30.0 build.

## v5.4.5

- 使用 GitHub Actions 内置令牌创建 GitHub Release，修复发布时的凭据错误。
- 推送版本标签会同时触发 npm 和 Docker 发布，npm 仍需通过环境审批。

### English

- Use the built-in GitHub Actions token to create GitHub releases and fix the credential error.
- Pushing a version tag triggers both npm and Docker publishing. npm publishing still requires environment approval.

## v5.4.4

- 默认 Docker 镜像改为纯 CPU，不再安装 Vulkan/Mesa。需要 WebGPU 时使用 `xxnuo/mtranserver:webgpu`；Intel、AMD、NVIDIA 的 Compose 已改用该镜像。
- Docker 镜像和默认 Compose 默认开启 Fast 模式，设置 `MT_FAST=false` 可关闭。
- Docker 构建可用 `DEBIAN_MIRROR` 更换 Debian 软件源，默认使用中科大镜像。
- 桌面打包前先安装 Electron 运行时，避免包管理器跳过 postinstall 后缺少运行时。
- 发布包和 npm 包的版本跟随当前 tag，不再沿用仓库中更旧的 tag。
- README 的 CPU 性能数据更新为 2026-11-17 的对比，同类项目中加入 LinguaSpark。

### English

- The default Docker image is now CPU-only and no longer installs Vulkan/Mesa. Use `xxnuo/mtranserver:webgpu` for WebGPU; the Intel, AMD and NVIDIA Compose files now use that image.
- The Docker image and default Compose file enable Fast mode by default. Set `MT_FAST=false` to turn it off.
- Docker builds can change the Debian package source with `DEBIAN_MIRROR`. The default is the USTC mirror.
- Desktop packaging installs the Electron runtime first, so a skipped package-manager postinstall does not leave the runtime missing.
- Release and npm package versions follow the current tag instead of an older tag in the repository.
- README CPU figures now use the 2026-11-17 comparison, and LinguaSpark is listed with similar projects.

## v5.1.1

- 修复自动调优因探测输入达到生成上限而误报“没有可用 ONNX 后端”的问题；使用真实输入片段测速，实际翻译仍严格检查输出是否完整。
- Docker 镜像补充 CA 证书和 Vulkan/Mesa 依赖，支持容器内 HTTPS 证书校验及 WebGPU 探测。
- 提供默认纯 CPU、Intel、AMD 和 NVIDIA 四份 Compose 配置；默认跳过 GPU 探测，GPU 配置继续按实测性能选择后端并保留 CPU 回退。
- Intel/AMD 配置映射 `/dev/dri`；NVIDIA 配置通过 NVIDIA Container Toolkit 使用宿主驱动，以 WebGPU/Vulkan 推理，不包含 CUDA/TensorRT 依赖。

### English

- Fix automatic tuning incorrectly reporting no usable ONNX backend when a timing probe reaches the generation limit. Benchmark real input fragments while still requiring complete output for actual translations.
- Include CA certificates and Vulkan/Mesa dependencies in Docker images for HTTPS certificate verification and WebGPU discovery.
- Provide separate CPU-only, Intel, AMD and NVIDIA Compose configurations. The default skips GPU discovery; GPU configurations retain measured backend selection and CPU fallback.
- Map `/dev/dri` for Intel/AMD. The NVIDIA configuration uses host drivers through NVIDIA Container Toolkit for WebGPU/Vulkan inference; CUDA/TensorRT dependencies are not included.

## v5.1.0

- 根据真实推理耗时自动选择可用的 CPU/GPU 后端和 CPU 线程配置，不再固定使用单线程。
- 启用完整图优化、内存复用和线程自旋，实测执行模式、负载均衡及有上限的 CPU 并发，保留更快的配置。
- 同一进程内复用模型的调优结果；加速后端运行失败时自动重试 CPU，并等待已接收的请求完成后释放引擎。
- 补充关闭缓存的 ONNX 性能汇总表和版本对比。

### English

- Automatically select available CPU/GPU backends and CPU thread counts using real inference measurements instead of a fixed single thread.
- Enable full graph optimization, memory reuse and thread spinning; measure execution modes, load balancing and bounded CPU concurrency to retain faster settings.
- Reuse model tuning within the process, retry failed accelerators on CPU, and drain accepted requests before releasing an engine.
- Include summary tables of uncached ONNX performance and version comparisons.

## v5.0.0

- 更换翻译引擎，首次使用或升级后可能需要重新准备翻译文件，请耐心等待。
- 下载翻译文件时会自动完成准备，之后可重复使用。
- 离线使用前，请先联网试译需要使用的每个翻译方向；迁移时保留配置和翻译模型两个文件夹。
- 服务端使用 Docker 或命令行安装，暂不提供单文件可执行程序。
- 更新使用说明和界面提示，修正设置说明，移除无效的每语言工作数设置和旧版性能数据。

### English

- Updated the translation engine. First use or an upgrade may require preparing translation files again; please wait for this to finish.
- Downloading translation files now also prepares them for reuse.
- Try each required translation direction online before going offline. Keep both configuration and translation model folders when moving files.
- Use Docker or a command-line installation for the server. Standalone server executables are not currently available.
- Updated guides and interface messages, corrected settings descriptions, and removed the ineffective workers-per-language setting and old performance figures.

## v4.0.31

- 添加中文输出标点全角化功能，默认开启

## v4.0.30

- 默认沉浸式翻译接口输入语言为 auto（因为它经常输入错误的语言代码，只能这样适配它了）
- 改进 auto 的混合语言处理逻辑

## v4.0.29

- UI：新增跟随系统主题功能
- UI：使用 IndexDB 存储历史记录，提升性能

## v4.0.28

- 桌面端：托盘菜单添加开机启动开关
- 桌面端：检测更新功能

## v4.0.27

- 添加 DeepLX 兼容接口
- 增大断句长度，提升了翻译质量，建议升级
- 修复译文标点符号格式错误的问题

## v4.0.20

- 发布到 npm，现在可以通过 `npm i -g mtranserver` 安装或者 `npx mtranserver` 来运行服务器啦！
- 修复语言检测的内存安全问题
- 修复混合语言检测的逻辑问题，现在能够正常翻译混合语言文本为目标语言了
- 新增 `--download` 命令，支持通过命令行批量下载语言对模型 (例如 `mtranserver --download en_zh zh_en`)
- 新增 `--languages` 命令，列出所有可下载的语言对
- UI：新增宽屏模式按钮
- UI：新增多面板并排翻译的功能
- UI：新增记忆语言、主题等功能开关的功能
- UI：新增副标题文档地址按钮
- UI：修复历史记录没有滚动条的问题

## v4.0.13

- 改进 Docker 镜像构建支持，现在任何旧设备都能运行 Docker 版本啦！
- 无论新旧设备，使用 Docker 版本性能更佳！推荐使用 Docker 版本！
- Release 构建的可执行文件暂未跟进该功能，敬请期待！

## v4.0.12

- 改进日志功能 (感谢 @ApliNi)
- 新增 LRU 缓存功能 (感谢 @ApliNi)

## v4.0.11

- 修复认证功能失效的问题
- Fix authentication issue

## v4.0.10

### 中文版本

#### 性能与引擎

- 引擎重构：完成 v4 引擎重构，显著提升运行速度与稳定性。
- 内存优化：内存占用回归至 1GB 以内水平。在 Linux x64 环境下翻译《福尔摩斯探案集》时，btop 显示内存占用低于 600MB。

#### 部署与兼容性

- Docker 修复与支持：修复了 Docker 构建问题，新增标准版（xxnuo/mtranserver:latest）与兼容版（xxnuo/mtranserver:legacy）镜像。
- 多环境支持：新增对旧款 CPU (non-AVX2) 以及 Linux musl 的构建支持。

#### 新功能

- 更新检查器：新增启动时自动检查更新功能。可通过 --check-update 参数或 MT_CHECK_UPDATE 环境变量启用或禁用。

#### 已知问题

- Android 兼容性：当前版本暂时无法在 Android 设备上运行。

---

### English Version

#### Performance & Engine

- Engine Rewrite: The v4 engine has been refactored for significantly faster performance and enhanced stability.
- Memory Efficiency: Memory usage has returned to sub-1GB levels. (Tested on Linux x64 during English-to-Chinese translation of "The Adventures of Sherlock Holmes", btop usage was under 600MB).

#### Deployment & Compatibility

- Docker Improvements: Fixed Docker build issues and added support for both standard (xxnuo/mtranserver:latest) and legacy-compatible (xxnuo/mtranserver:legacy) images.
- Platform Support: Added legacy build support for non-AVX2 CPUs and Linux musl build support.

#### New Features

- Update Checker: Added automatic update checks on startup. This can be toggled via the --check-update flag or the MT_CHECK_UPDATE environment variable.

#### Known Issues

- Android Support: Temporarily unavailable on Android devices.
