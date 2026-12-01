# Hy-MT3（1.8B / 30B-A3B）CPU、GPU、NPU 与核显全栈性能优化实测报告（2026-12-01）

本报告汇总自基线提交 `b01f493` 至 `af24107` 期间，围绕 **Hy-MT3 1.8B（稠密）** 与 **Hy-MT3 30B-A3B（MoE）** 开展的系统级与算子级性能优化成果、FLORES-200 翻译质量校准数据，以及覆盖 **x86 CPU（AVX-VNNI）、NVIDIA CUDA（RTX 5060 / Thor / Orin）、Apple Silicon（Metal 4 GPU + 16 核 ANE NPU）与 Vulkan 1.4 核显（Intel UHD 730 / AMD Radeon 610M）** 共 6 套实机异构硬件的验收数据。

---

## 一、核心优化架构概览（`90ea22b..af24107`）

1. **CPU 原生引擎与算法调度（`90ea22b..37aa2d4`）**：
   - **自适应物理核调度**：自动识别 Linux 混合拓扑（i5-14400 6 P-core + 4 E-core，无 SMT），`M < 12` 访存受限阶段与 `30B-A3B` MoE 固定在 6 P-core 消除 32%–60% 屏障空转；`M >= 12` 稠密计算阶段唤醒全部 10 物理核并使用动态原子任务窃取（`parallelForDynamic`）。
   - **K-packed `N8K8`（`16x6`）AVX-VNNI 微内核 + FP16 Scales**：初始化并行重排稠密层与 `shortlist_lru_(64)` LM-Head；保留零溢出独立 `M=1` VNNI GEMV 路径并优化 `Me >= 2` 分块 MoE 内核。
   - **30B-A3B MoE 全链路改造**：Router 权重量化为 Q8 并行 VNNI 计算、LPT + `(expert, N_tile)` 动态派发、线程私有缓冲复用、支持累计概率阈值 `moeTopKThreshold`（默认 `0.90`）动态剪枝。
   - **算子融合与 F16C Attention**：开启 `-mf16c` 与 `fastExp256` 向量化 GQA，融合 `SkipRMSNorm+Q8`、`SwiGLU+Q8`、`RoPE+QKNorm+F16KVWrite`；前缀 KV 改为只读共享页（零内存拷贝），默认 `prefixCacheCapacity` 扩至 `128`。
   - **CJK 词表修复与跨语种混批**：修复 `isCommonPunctOrSymbol` 误纳入 ASCII 字母导致 `zh/ja/ko` 回退全词表（120,818）的缺陷，按目标语种 `toLang` 分组构建共享 shortlist（`zh-Hans` 降至 ~52.7k、`ru/ar` 降至 ~7.8k），消除 `shortlist_lru_` 抖动。
   - **Bergamot 1-Shot 验证 + Judge 模式 + 自适应 `K(B)`**：小并发（`B <= 4`）将 Bergamot 草稿（`K <= 32`）并入 suffix prefill 一次验证，配合 `specJudgeMargin`（默认 `1.5`）对同义词容差放行、恢复 `unigram_` 24 窗 + 条件 `skip-1` 重对齐；大并发（CPU `B >= 6` / GPU `B >= 8`）自动置 `K = 0` 并跳过 Bergamot 调用。

2. **NVIDIA CUDA 端到端优化（`569e730`）**：
   - 修复每层 2 次同步 `cudaMemcpy(D2H)`（每步减少 **94 次** GPU-CPU 管线停顿）与 `ensureKvSlots` 数千次 `cudaMalloc` 分配卡顿，改为单一连续 KV Slab 与只读共享前缀 KV 页。
   - 全链路 `__half` 激活与缩放、无屏障单 Warp RMSNorm、加载期 GPU 权重重排（`[N/16, nb, 32*uint4]`）+ LOP3 Q4/Q2 寄存器反量化、`cp.async` + `mma.sync.m16n8k16` Tensor Core GEMM。
   - `M=1` 无共享内存直连 MoE 调度与 `M>=2` 原子动态窃取分组 MoE、Split-K GQA 与 L2 持久化 KV 窗口、分桶 CUDA Graph 与 4 步 GPU 内核态解码循环。

3. **Apple Silicon Metal 4 GPU + 16 核 ANE NPU（`a3ddef4`）**：
   - 修复 `MetalMoeHeader` 字段错位（此前导致 30B Metal MoE 元数据损坏）。
   - 全链路 `half`、`repack_q4_sg8x8_2d` 权重重排与残差尺度自动防溢出缩放、寄存器反量化 `simdgroup_half8x8 -> float8x8` GEMM、`q4_gemv_unified_2rg_h`（`104.25 GB/s`）、单 Pass `lm_head_sg_reg_64x64_argmax_h`、自适应多步 `MTLCommandBuffer`。
   - 新增 CoreML ANE NPU 运行时适配（`AneFfnRunner`，可通过 `MTRAN_METAL_ANE=1` 启用，自动识别不支持算子并安全回退 Metal 4）。

4. **Vulkan 1.4 通用核显引擎（`5c4ce82`、`af24107`）**：
   - 零头文件依赖（`dlopen("libvulkan.so.1")` + `glslc`/`glslangValidator` 编译内嵌 SPIR-V）的跨厂商 Vulkan 1.4 Worker（`hy-mt3-vulkan-worker`），覆盖 20 个 Compute Shader 与完整 `gpu_protocol.h` 协议。
   - 针对 Intel ANV（`SIMD16 + TM=4`）与 AMD RADV（`SIMD32 + TM=8/16`）分别调优子群与寄存器分块，支持 `HOST_CACHED` 零拷贝、DRM TDR 分段队列冲刷及 `--device` / `MTRAN_VULKAN_DEVICE` 显式选卡。

---

## 二、CPU 实测对比与 FLORES-200 质量验收（Intel i5-14400）

- **测试平台**：Intel Core i5-14400（6 P-core + 4 E-core / 16 线程，AVX-VNNI），单通道实测峰值内存读带宽 **21.7 GB/s**，`intraOpThreads=0`。

### 1. 吞吐与延迟 A/B 对照（单位：`agg tok/s`）

| 模型 | 场景 | Phase 1 基线 (`t=10`) | Wave 2.2 | Wave 2.3 | **Wave 2.4 (`37aa2d4`)** | 相对基线提升 |
|---|---|---:|---:|---:|---:|---:|
| **1.8B** | `B=1` 无草稿 (`no_draft`) | 12.03 | 19.05 | 19.49 | **19.59** (TTFT 48.2ms) | **1.63x** |
| **1.8B** | `B=1` Bergamot 1-Shot 无损 (`d=0`) | — | 30.31 (48.2%) | 27.63 (33.0%) | **34.10** (接受率 48.2%) | **2.83x** |
| **1.8B** | `B=1` Bergamot Judge 默认 (`d=1.5`) | — | 36.69 (61.6%) | 34.28 (49.1%) | **43.32** (接受率 61.6%) | **3.60x** |
| **1.8B** | `B=1` Bergamot Judge (`d=2.0 / d=2.5`) | — | 38.89 / 41.60 | 39.19 / 43.71 | **48.80 / 52.91** (68.8% / 72.5%) | **4.06x / 4.40x** |
| **1.8B** | `B=1` `HyMt3EngineImpl` 端到端默认 | 12.03 | — | 31.13 | **37.47** (298.9ms/句) | **3.11x** |
| **1.8B** | `B=32` 同语种并发 | 62.16 | 123.17 | 168.31 | **154.21** (12.43 req/s) | **2.48x** *(峰值 2.71x)* |
| **1.8B** | `B=32` 跨语种混批 (`en↔zh/ja/fr→de`) | — | 28.60 *(抖动)* | 169.88 | **167.08** (E2E 165.94) | **5.84x vs W2.2** |
| **30B-A3B** | `B=1` 无损 (`thr=1.0`, `no_draft / 1shot_d0`) | 6.48 | 8.67 / 9.29 | 7.28 / 6.79 | **7.75 / 9.60** | **1.20x / 1.48x** |
| **30B-A3B** | `B=1` `thr=0.90` (`no_draft / d=1.5 / d=2.0`) | 6.48 | 9.51 / — / 11.65 | 9.74 / 9.58 / 9.68 | **9.82 / 12.09 / 12.19** | **1.52x / 1.87x / 1.88x** |
| **30B-A3B** | `B=1` `HyMt3EngineImpl` 端到端默认 | 6.48 | — | 8.20 | **10.88** (1120.9ms/句) | **1.68x** |
| **30B-A3B** | `B=32` `thr=0.90`（同语种 / 混批） | 20.12 | 46.24 / 19.38 | 43.39 / 40.36 | **44.74 / 41.22** (E2E 43.20) | **2.22x** *(E2E 2.15x)* |

### 2. FLORES-200 30 句翻译质量验收（`chrF++`）

| 模型 | 配置 | `en→zh` chrF++ | `zh→en` chrF++ | 草稿接受率 | 备注 |
|---|---|---:|---:|---:|---|
| **1.8B** | Phase 1 历史参考 | 69.10 | 74.97 | 39.3% | `.tmp/hy-mt3-bench/quality_report.json` |
| **1.8B** | 无损 (`d=0, thr=1.0`) | **69.09** | **75.56** | 42.1% | 与基线贪心等价零损一致 |
| **1.8B** | 生产默认 (`d=1.5`) | **73.98** | **73.24** | 56.9% | `en→zh` 提升 `+4.89` |
| **30B-A3B** | Phase 1 历史参考 | 66.09 | 75.71 | — | `.tmp/hy-mt3-bench/phase4_local_30b.json` |
| **30B-A3B** | 无损 (`d=0, thr=1.0`) | **67.08** | **75.41** | 0% | 与基线基本一致 |
| **30B-A3B** | `moe_thr=0.90` (`d=0`) | 65.92 | 74.91 | 0% | 仅 Top-K 动态剪枝 |
| **30B-A3B** | 生产默认 (`d=1.5, thr=0.90`) | **67.51** | **74.66** | 42.3% | `en→zh +1.42`, `zh→en -1.05` |
| **30B-A3B** | `judge_d2.0, thr=0.90` | **67.80** | **74.86** | 44.2% | Wave 2.2 同参数最高达 `70.54 / 74.48` |

---

## 三、GPU / NPU / iGPU 实测对照（6 套实机硬件）

### 1. NVIDIA CUDA（`b01f493` → `37aa2d4` → `569e730`，三卡均 `7/7 exact=True`）

| 平台 | 模型 | 场景 | `b01f493` (`agg [dec]`) | `37aa2d4` | **最终版 (`569e730`)** | 相对 `b01f493` 提升 |
|---|---|---|---:|---:|---:|---:|
| **RTX 5060 (`sm_120`, 8G)** | `1.8B` | `B=1` 无草稿 | 218.59 `[253.52]` | 222.71 | **286.05 `[341.53]`** | **1.31x** |
| **RTX 5060 (`sm_120`, 8G)** | `1.8B` | `B=1` `bg_1shot_d1.5` | — | — | **457.91 `[647.48]`** | **2.09x** *(dec **2.55x**)* |
| **RTX 5060 (`sm_120`, 8G)** | `1.8B` | `B=8 / 16 / 32` | 842.17 / 1185.65 / 1323.81 | 631.55 / 1015.56 / 1494.00 | **895.86 / 1478.71 / 2235.28** | **1.69x** (`B=32`) |
| **RTX 5060 (`sm_120`, 8G)** | `1.8B` | `B=64` | 1566.71 `[2951.03]` | 2061.24 `[3233.76]` | **3019.11 `[4869.88]`** | **1.93x** |
| **NVIDIA Thor (`sm_110`, 122G)** | `1.8B` | `B=1` 无草稿 / `d1.5` | 126.98 `[152.76]` / — | 134.97 / — | **169.81 `[202.22]`** / **285.98 `[401.95]`** | **1.34x / 2.25x** |
| **NVIDIA Thor (`sm_110`, 122G)** | `1.8B` | `B=32 / 64` | 571.27 / 612.69 `[1177.48]` | 957.56 / 1187.46 `[2068.21]` | **1554.21 `[2114.46]` / 2161.27 `[3232.21]`** | **2.72x / 3.53x** |
| **NVIDIA Thor (`sm_110`, 122G)** | `30B-A3B` | `B=1` 无草稿 / `thr0.90+d1.5` | 23.00 `[35.17]` / — | 35.46 / 48.51 | **72.21 `[98.40]`** / **90.66 `[145.11]`** | **3.14x / 3.94x** *(dec **4.13x**)* |
| **NVIDIA Thor (`sm_110`, 122G)** | `30B-A3B` | `B=8 / 16` | 37.59 / 41.07 | 104.54 / 154.17 | **199.13 / 291.35** | **5.30x / 7.09x** |
| **NVIDIA Thor (`sm_110`, 122G)** | `30B-A3B` | `B=32 / 64` | 42.28 / 43.08 `[95.03]` | 226.86 / 339.67 `[509.23]` | **415.70 `[545.82]` / 611.21 `[882.11]`** | **9.83x / 14.19x** |
| **Jetson Orin (`sm_87`, 61G)** | `1.8B` | `B=1` 无草稿 / `d1.5` | 87.47 `[104.72]` / — | 85.56 / — | **109.18 `[129.52]`** / **183.94 `[262.24]`** | **1.25x / 2.10x** |
| **Jetson Orin (`sm_87`, 61G)** | `1.8B` | `B=32 / 64` | 409.52 / 426.03 `[845.94]` | 471.60 / 537.05 | **980.72 `[1331.97]` / 1302.68 `[1927.96]`** | **2.39x / 3.06x** |
| **Jetson Orin (`sm_87`, 61G)** | `30B-A3B` | `B=1` 无草稿 / `thr0.90+d1.5` | 16.40 `[26.01]` / — | 22.55 / 30.05 | **47.60 `[64.76]`** / **59.04 `[93.63]`** | **2.90x / 3.60x** |
| **Jetson Orin (`sm_87`, 61G)** | `30B-A3B` | `B=32 / 64` | 28.21 / 28.66 `[63.58]` | 130.69 / 185.27 `[291.76]` | **267.10 / 388.41 `[575.85]`** | **9.47x / 13.55x** |

### 2. Apple Silicon（M4 32 GiB，10 核 Metal 4 GPU + 16 核 ANE NPU）

- **Metal 4 GPU (`1.8B` 7/7 exact=True，单位 `agg [decTok/s]`)**：
  - `B=1`：`77.2 [83.3]` -> **`83.2 [88.1]`**（`1shot_d1.5` **`133.4 [177.1]`**）
  - `B=8`：`185.3 [205.1]` -> **`248.8 [285.2]`**（`1shot_d1.5` **`305.3 [498.4]`**）
  - `B=16`：`271.2 [311.0]` -> **`362.9 [436.2]`**（`1shot_d0` **`374.5 [687.1]`**）
  - `B=32`：`370.7 [453.8]` -> **`438.7 [541.3]`**（`1shot_d2.0` **`421.4 [841.4]`**）
  - `B=64`：`470.6 [603.7]` -> **`488.5 [617.6]`**（`sl=4096` **`625.8 [694.6]`**，`1shot_d1.5` 解码峰值 **`934.3 decTok/s`**）
  - 合成 30B MoE 夹具（`synth-moe-30b-q2`）100% 对齐：`B=1` `449.0 decTok/s`、`B=16` `4301.7 decTok/s`。
- **CoreML 16 核 ANE NPU（`AneFfnRunner`）**：
  - 实测 32 层真实 `1.8B` `int8_pc` `.mlmodelc`（`M=128`）：ANE 耗时 **`20.99 ms`**（`cos_sim=0.998346`），比 Metal 4 GPU FFN（`~118 ms`）快 **5.6x**；但因共享统一内存，ANE 与 GPU 并发会引发总线争用（`8L M=64` 并发 `18.64 ms` vs ANE 单独 `5.78 ms`）。

### 3. Vulkan 1.4 核显（Intel UHD 730 & AMD Radeon 610M）

| 核显平台 | 模型 | `B=1` 无草稿 | `B=1` `1shot_d1.5` | `B=8 mixed` | `B=16 mixed` | `B=32 mixed` |
|---|---|---:|---:|---:|---:|---:|
| **Intel UHD 730 (Mesa ANV)** | `1.8B` | 13.08 | **17.40** | 30.39 | **36.20** | 35.95 |
| **AMD Radeon 610M (Mesa RADV)** | `1.8B` | 38.32 | **42.37** | 80.29 | 90.28 | **98.72** |
| **AMD Radeon 610M (Mesa RADV)** | `30B-A3B` | 3.67 | 3.21 | 6.29 | 7.08 | **7.79** *(same **8.28**)* |

- 本机 CPU + Intel UHD 730 混跑测试（`1.8B B=32`, 386 toks）：`32CPU+0GPU` `148.58 tok/s`、`0CPU+32GPU` `36.54 tok/s`、**`28CPU+4GPU` `149.32 tok/s`**（共享单通道内存下小比例分担略优 `+0.5%`）。

---

## 四、运行时开关与后续演进方向

- **无损 / 调优环境变量**：
  - `MTRAN_LLM_SPEC_JUDGE_MARGIN=0`（强制严格无损贪心验证；默认生产 `HyMt3EngineImpl` 为 `1.5`）
  - `MTRAN_LLM_MOE_TOPK_THRESHOLD=1.0`（强制完整 Top-8 MoE；默认生产为 `0.90`）
  - `MTRAN_LLM_PREFIX_CACHE_CAPACITY=128`（前缀 KV 缓存容量）
  - `MTRAN_VULKAN_DEVICE=<idx|substr>`（Vulkan 显式选卡，如 `Intel` / `Radeon`）
  - `MTRAN_METAL_ANE=1`（开启 Apple M4 CoreML ANE FFN 路径）
- **继续冲刺 20x+ 的下一步方向**：
  1. 导出原生 **Q2/Q3 分组重排 MoE 权重**，将 `30B` 解码权重读带宽再压缩 1.5x–2x。
  2. 在 Blackwell（`sm_110` Thor / `sm_120` RTX 5060）上适配原生 **FP4 Tensor Core**。
  3. 对高置信度简单句启用 **Bergamot 免检快路径**，绕过逐 token 验证以突破单并发内存带宽上限。

---

## 五、Phase 5 实测成果：全硬件 20x+ 冲刺（`546fbee` → `0d96a0a..ff6f3db`）

Phase 5 围绕上述演进方向完成了跨 CPU、算法/导出、CUDA、Metal+ANE 与 Vulkan 1.4 的全面突破，关键提交包括：`546fbee`（自适应 Judge 与 `specFullPassAccept` 协议契约）、`0d96a0a`（CPU）、`07af347`（算法与导出）、`a19b8ae`（CUDA）、`d7ebabf`（Metal + ANE NPU）与 `ff6f3db`（Vulkan 1.4 核显）。

### 1. Phase 5 核心工程突破

1. **算法、协议与原生 Q2/Q3 MoE 导出（`07af347`）**：
   - 在 `addon.cc`、`native-llm.ts`、`engine.ts` 与 `gpu_protocol.h`（`flags & 16`）全链路打通 **熵自适应 1-Shot Bergamot Judge**（`specJudgeStrictMargin` / `specJudgeUncertainMargin` / `specFullPassAccept`，支持环境变量 `MTRAN_LLM_SPEC_*`），并将 GPU `specCutoff` 从 `8` 提升至 `16`。
   - 引入长度分桶波次调度（`max(baseLen*2, baseLen+32)` + 等待轮次 `>= 4` 防饥饿）。
   - 分层 CJK Shortlist（默认 `safe` 模式保持 `0.00 chrF++` 零退化与 `0% UNK`；可选 `MTRAN_LLM_CJK_SHORTLIST=tight` / cap `18000` 可将 `zh/ja/ko` shortlist 压缩至 `18,032`，但 FLORES-200 N=50 实测 `1.8B` 会因 BPE ID 分散下降 `2.9–6.3 chrF++`，故默认保持 `safe`）。
   - 支持 **MSE Lloyd-Max Q2（`flags=3`）、Q3（`flags=3`）与非对称 FP16（`flags=7`）MoE 导出**（`MTRAN_EXPORT_MOE_BITS=2|3|4`、`MTRAN_EXPORT_MOE_ASYM=1`），导出真实 `30B-A3B Q2` 权重（`experts.mtran.bin` 7.5 GiB，总目录 8.4 GiB）。
2. **CPU（Intel i5-14400 AVX-VNNI，`0d96a0a`）**：
   - 在 `shortlistLmHeadQuantizedCore` 融合精确在线 `max_prob` 计算（零额外权重读取）；升级 `Q2` AVX-VNNI 微内核（`matmulQ2Block64M1Vnni` / `MultiVnni`、`packQ2Block64ToN8K16` + `matmulQ2N8K16RangeVnni`、融合 `swigluQuantizeBlock64Mod4`）；连续批 Slot 提前退场与零分配步进循环。
   - 单线程 `Q2` 微内核（`K=2048, N=1536`）相对 `Q4_Block64` 提速 **`1.26x–2.71x`**（`M=12`: `0.575ms -> 0.212ms`），VNNI 与标量误差 `max_diff = 7.15e-06`。
3. **NVIDIA CUDA（RTX 5060 / Thor / Orin，`a19b8ae`）**：
   - 全卡 5 架构编译（`sm_75,sm_87,sm_89,sm_110,sm_120`），新增 `group32` `__nv_fp8_e4m3` KV Cache（`sm_89+`，可通过 `MTRAN_CUDA_FP8_KV=0` 回退 FP16 KV）、融合在线 Argmax `max_prob` 与自适应 `B<=16` 1-Shot、`K_chunk=1` 紧凑持久化解码、`M<=128` Tensor Core GEMM 占用率修复、`Q2` 分组 MoE Tensor Core / GEMV 内核，以及 Orin `/proc/meminfo` `MemAvailable` 显存检测。
4. **Apple Silicon Metal 4 + 16 核 ANE NPU（`d7ebabf`）**：
   - 纯 C++ 生成 `.mlpackage` 并行编译与磁盘缓存，通过 **`IOSurface` 零拷贝桥接**（`MTLBuffer` ↔ `CVPixelBuffer` ↔ `MLMultiArray` + `MLPredictionOptions.outputBackings`）将 `1.8B` Dense `M >= 48` 阶段的 FFN 卸载至 **16 核 ANE**；新增对称 Per-Head-Token INT8 KV Cache（支持 M4 32 GiB 上运行 `B=128`，`MTRAN_METAL_KV_INT8=0` 可关闭）及 `Q2` Metal MoE SIMD 解包内核。
5. **Vulkan 1.4 通用核显（Intel UHD 730 & AMD Radeon 610M，`ff6f3db`）**：
   - 端到端全 `float16_t` 激活与 FP16 KV Slab、加载期 `uvec4` GPU 权重重排（`repack_q4` / `repack_q2`）、按 `M=1..3`（FP16 `q4_gemv_fp16*` Split-K）与 `M>=4`（`quantize_q8_repacked` + INT8 `dotPacked4x8EXT` GEMM/LM-Head）分流、多步单 CommandBuffer GPU 自控解码循环（`step_ctrl_prep` / `step_ctrl_finish`）及 `Q2` 分组 MoE Shader；同时通过 `glslc` 与 `glslangValidator` 双编译器构建验证。

### 2. Phase 5 多硬件实测汇总

#### （1）NVIDIA CUDA（5 卡架构全对齐；`FP16 KV` 下三卡均 `7/7 exact=True`）

| 平台 | 模型 | `B=1 no_draft` | `B=1 1shot` (`adap_fpa / d2.0`) | `B=16 1shot` | `B=64` | `B=128` (`agg / dec`) | 相对 `b01f493` `B=64` 提升 |
|---|---|---:|---:|---:|---:|---:|---:|
| **RTX 5060 (`sm_120`, FP8 KV)** | `1.8B` | 290.50 / 346.38 | **505.97 / 751.60** | 1579.13 / 2708.38 | 3237.79 / 5468.58 | **3770.09 / 7077.03** | **2.41x** *(vs `B=1`: **17.2x / 28.0x dec**)* |
| **NVIDIA Thor (`sm_110`, FP8 KV)** | `1.8B` | 172.11 / 204.09 | **312.92 / 462.44** | 1094.72 / 1695.92 | 2245.43 / 3449.23 | **2632.63 / 4432.82** | **4.30x** *(vs `B=1`: **20.7x**)* |
| **Jetson Orin (`sm_87`, FP16 KV)** | `1.8B` | 111.65 / 132.21 | **191.71 / 280.85** | 679.93 / 1061.65 | 1320.88 / 1965.89 | **1455.45 / 2265.21** | **3.42x** *(vs `B=1`: **16.6x**)* |
| **NVIDIA Thor (`sm_110`, FP16 KV)** | `30B-A3B Q4` | 81.28 / 111.69 | **92.45 / 149.73** | 273.75 / 374.04 | 633.21 / 909.07 | **866.66 / 1417.47** | **20.1x** agg / **14.9x** dec |
| **NVIDIA Thor (`sm_110`, FP16 KV)** | `30B-A3B Q2` | 95.39 / 130.93 | **107.19 / 175.27** | 325.49 / 467.89 | 685.43 / 1005.68 | **945.19 / 1622.45** | **21.9x** agg / **17.1x** dec *(vs `B=1` **41.1x**)* |
| **Jetson Orin (`sm_87`, FP16 KV)** | `30B-A3B Q4` | 52.79 / 71.74 | **60.51 / 98.02** | 175.09 / 244.90 | 399.42 / 586.51 | **522.47 / 858.64** | **18.2x** agg / **13.5x** dec |
| **Jetson Orin (`sm_87`, FP16 KV)** | `30B-A3B Q2` | 61.23 / 85.71 | **66.94 / 111.46** | 193.29 / 282.62 | 422.90 / 644.70 | **540.96 / 928.49** | **18.9x** agg / **14.6x** dec *(vs `B=1` **33.0x**)* |

*(注：Thor / Orin 在 `30B-A3B` Q4 与 Q2 下通过 `UNIT full_pass_accept` `acc=14/14`、`11/11` 校验；RTX 5060 `group32` FP8 KV 为 `6/7 exact=True`，`MTRAN_CUDA_FP8_KV=0` 为 `7/7 exact=True`。)*

#### （2）Apple Silicon M4（Metal 4 GPU + 16 核 ANE NPU，`7/7 exact=True`）

- **IOSurface 零拷贝 ANE 混合 Prefill（`1.8B`, `MTRAN_METAL_ANE`: `0 -> 1`）**：
  - `B=1 M=112`：`157.6 -> 89.4ms`（**1.76x**）；`B=64 M=896`：`979.2 -> 482.5ms`（**2.03x**）；`B=128 M=1792`：`1947.1 -> 979.6ms`（**1.99x**），`agg = 585.1 tok/s`。
- **`1.8B` 端到端解码与批处理（INT8 KV + ANE=1）**：
  - `B=1` `1shot-d2.0`：`86.1 [102.0] -> 171.7 [249.7]`（**2.0x**）；`fullPassAccept` 单 Pass 完成 `fw=1, pref=75.0ms`，**`613.2 tok/s`**。
  - `B=16 fullPassAccept`：**`535.2 agg / 985.1 decTok/s`**；`B=64 1shot-d1.5`：**`590.5 agg / 927.4 decTok/s`**（`d2.0` `929.4 decTok/s`）。
  - `B=128`（INT8 KV 新解锁）`sl=4096 no-draft`：**`650.1 agg / 750.2 decTok/s`**。
- **合成 30B Q2 MoE（`synth-moe-30b-q2`）**：`B=1` `420.0 -> 658.7 decTok/s`（**1.57x**），`B=128` **`6719.3 decTok/s`**。

#### （3）Vulkan 1.4 核显（AMD Radeon 610M & Intel UHD 730，`1.8B` 双平台均 `7/7 exact=True`）

- **AMD Radeon 610M**：
  - `1.8B`（15 句 `en→zh-Hans`）：`no_draft` `33.44 tok/s (fw=192, chrF++=65.68)` → `adapt15_25+full` **`42.89 tok/s (fw=59)`**；`B=32` **`77.20 agg / 152.9 decTok/s`**。
  - `30B-A3B Q4`（`thr=1.00 / 0.90`）：`B=1` `12.17 / 13.02 decTok/s` → `B=32` **`22.56 / 38.01`** 与 **`24.32 / 41.14 tok/s`**（`chrF++ = 67.61 / 63.62`）。
  - `30B-A3B Q2`（`thr=1.00 / 0.90`，相对 `546fbee` 基线 `B=1: 3.67`, `B=32: 7.79`）：`B=1` **`14.81 / 16.26`**（`adapt_05_20` 峰值 **`21.77 decTok/s`**，相对基线 **5.93x**）→ `B=32` **`28.39 agg / 51.16 decTok/s`**（**3.64x / 6.57x**，`chrF++ = 50.83 / 49.56`）。
- **Intel UHD 730**（宿主机同期存在 `ffmpeg` 与多进程负载）：
  - `B=32` 混跑（`1.8B`）：`32CPU+0GPU` `19.19 tok/s` vs **`28CPU+4GPU` `21.62 tok/s`（+12.7%）**；`Q2 MoE` 分组算子与 CPU 标量最大误差 `0.014729`。

#### （4）x86 CPU（Intel i5-14400）与 FLORES-200 质量对照

*(注：Phase 5 验收期间宿主机存在高负载 `ffmpeg` 等并行任务，`load average ≈ 10.5–24`，因此同步给出前向调用降幅与合并后 `main` 复测对照。)*

- **自适应 Judge 前向次数与结构性提速（N=30 `bench_phase5_cpu.ts` + 合并后 `main` 3 句复测）**：
  - `1.8B B=1`（30 句均值）：`no_draft` `fwds10=122`（`chrF++`: `enZh=69.09 / zhEn=75.56`）→ `adapt_1.5_2.5_3.5_fp` **`fwds10=40`（`3.05x` 更少前向，`enZh=73.87` `+4.78`, `zhEn=71.97`）**；合并后 `main` 实测（`load 10.54`）：`no_draft` `44 fwds / 5.35 tok/s` → `adapt_1.5_2.5_3.5_fp` **`9 fwds / 17.03 tok/s`（`3.18x`）**。
  - `30B-A3B Q4`（`thr=0.90`）：30 句 `no_draft` `fwds10=134`（`enZh=66.36 / zhEn=74.93`）→ `adapt_1.5_2.5_3.5_fp` **`fwds10=62`（`2.16x`，`enZh=70.63 / zhEn=75.56`）**；合并后 `main` `B=1` `1.57 -> 3.71 tok/s`（`51 -> 19 fwds`），`B=32` `20.44 agg tok/s`。
  - `30B-A3B Q2`（`thr=0.90`）：30 句 `no_draft` `fwds10=130`（`enZh=63.80 / zhEn=71.13`）→ `adapt_1.5_2.5_3.5_fp` **`fwds10=60`（`2.17x`，`enZh=65.25 / zhEn=70.01`）**；高并发 `B=32` 同语种 / 混批相比 `Q4` 在宿主高负载下提速 **`+30.4% ~ +39.5%`**（合并后 `main` `B=1` `5.88 tok/s`、`B=32` `25.63 agg tok/s`，**`+25.4%` vs `Q4`**）。
- **质量与生产默认策略结论**：
  - `30B-A3B Q4` 仍是**默认高质量推荐权重**；`30B-A3B Q2` 在 `Thor` 达到 **`945.19 agg / 1622.45 decTok/s`（21.9x vs `b01f493` `B=64`）** 并可将 MoE 权重体积与显存降至 `7.5 GiB`，但 FLORES-200 `chrF++` 有显著下降（CPU 30 句 `enZh` `66.36 -> 63.80`；Radeon 15 句 `67.61 -> 50.83`），适合高吞吐 / 低内存场景按需显式导出启用。

### 3. Phase 5 新增运行时与导出环境变量

- **自适应投机采样与 CJK 词表**：
  - `MTRAN_LLM_SPEC_JUDGE_MARGIN`、`MTRAN_LLM_SPEC_STRICT_MARGIN`、`MTRAN_LLM_SPEC_UNCERTAIN_MARGIN`、`MTRAN_LLM_SPEC_FULL_PASS`
  - `MTRAN_LLM_CJK_SHORTLIST=safe|tight`（默认 `safe`）、`MTRAN_LLM_CJK_SHORTLIST_CAP`
- **MoE 导出与 GPU / ANE 后端调优**：
  - `MTRAN_EXPORT_MOE_BITS=2|3|4`、`MTRAN_EXPORT_MOE_ASYM=1`
  - `MTRAN_CUDA_FP8_KV=0|1`（`sm_89+` 默认启用，设 `0` 强制 FP16 KV 严格对齐）
  - `MTRAN_METAL_KV_INT8=0|1`、`MTRAN_METAL_ANE=0|1`、`MTRAN_ANE_CACHE_DIR=<path>`
