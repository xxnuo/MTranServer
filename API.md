# MTranServer 高级配置说明

[中文](API.md) | [English](docs/API_en.md) | [日本語](docs/API_ja.md) | [Français](docs/API_fr.md) | [Deutsch](docs/API_de.md)

### 环境变量配置

| 环境变量              | 说明                                     | 默认值 | 可选值                      |
| --------------------- | ---------------------------------------- | ------ | --------------------------- |
| MT_LOG_LEVEL          | 日志级别                                 | warn   | debug, info, warn, error    |
| MT_CONFIG_DIR         | 配置目录                                 | ~/.config/mtran/server | 任意路径                    |
| MT_MODEL_DIR          | 模型目录                                 | ~/.config/mtran/models | 任意路径                    |
| MT_HOST               | 服务器监听地址                           | 0.0.0.0| 任意 IP 地址                |
| MT_PORT               | 服务器端口                               | 8989   | 1-65535                     |
| MT_ENABLE_UI          | 启用 Web UI                              | true   | true, false                 |
| MT_OFFLINE | 离线使用已准备好的翻译文件 | false | true, false |
| MT_HY_MT3 | 服务默认使用的 Hy-MT3 变体或本地模型包目录 | false | `1.8b`, `30b-a3b`, `1.8b-compact`, `30b-q2g16`, … (变体名或目录) |
| MT_HY_MT3_DEVICE | Hy-MT3 推理设备 | auto | auto, cpu, gpu, cuda, metal, vulkan, webgpu, dml |
| MT_HY_MT3_MEM_LIMIT | 限制映射到内存的专家权重（MB），0 表示不限 | 0 | 0, 1, 2, … |
| MT_HY_MT3_URL | 预导出模型包的下载根地址 | 自动 | URL |
| MT_NATIVE_SSRU | Fast CPU 原生解码器；需配套原生插件，缺库时回退 ONNX | 开启 | 0 关闭，其他值开启 |
| MT_WORKER_IDLE_TIMEOUT | 翻译引擎空闲多久后释放内存（秒） | 60 | 1, 2, 3, ... |
| MT_API_TOKEN          | API 访问令牌                             | 空     | 任意字符串                  |
| MT_CACHE_SIZE | 保存最近多少条翻译结果；0 为关闭 | 1000 | 0, 1, 2, ... |
| MT_MAX_SENTENCE_LENGTH | 长文本分段长度 | 512 | 8, 9, 10, ... |
| MT_FULLWIDTH_ZH_PUNCTUATION | 中文输出逗号全角化 | true | true, false |
| MT_LOG_DIR | 日志目录 | ~/.config/mtran/logs | 任意路径 |
| MT_LOG_TO_FILE | 将日志写入文件 | false | true, false |
| MT_LOG_CONSOLE | 在控制台显示日志 | true | true, false |
| MT_LOG_REQUESTS | 记录请求日志 | false | true, false |
| MT_CHECK_UPDATE | 启动时检查更新 | true | true, false |

有本地 `models` 文件夹时会优先使用它。离线使用前，请先联网准备需要的翻译方向，并保留配置和模型两个文件夹。

示例：

```bash
# 设置日志级别为 debug
export MT_LOG_LEVEL=debug

# 设置端口为 9000
export MT_PORT=9000

# 启动服务
mtranserver
```

### 模型档位说明

传统机器翻译（`fast`）默认启用基于 Lexical Shortlist 的加速档位，不再区分标准与 Fast 配置开关；没有 `.lex` 文件的语向自动回退标准 K9。如后续需要恢复非 Fast 模式，详见 [docs/restore-non-fast-nmt.md](docs/restore-non-fast-nmt.md)。

OpenAI 兼容接口 `GET /v1/models` 返回以下三个档位（`owned_by` 均为 `mtran`）。

- `fast`：快速 - 机器翻译
- `balanced`：均衡 - HY-MT3 1.8B
- `accurate`：准确 - HY-MT3 30B-A3B


### API 接口说明

#### 系统接口

| 接口 | 方法 | 说明 | 认证 |
| ---- | ---- | ---- | ---- |
| `/version` | GET | 获取服务版本 | 否 |
| `/health` | GET | 健康检查 | 否 |
| `/__heartbeat__` | GET | 心跳检查 | 否 |
| `/__lbheartbeat__` | GET | 负载均衡心跳检查 | 否 |
| `/docs/*` | GET | Swagger API 文档 | 否 |

#### 翻译接口

| 接口 | 方法 | 说明 | 认证 |
| ---- | ---- | ---- | ---- |
| `/languages` | GET | 获取支持的语言列表 | 是 |
| `/detect` | POST | 检测文本语言 | 是 |
| `/translate` | POST | 单文本翻译 | 是 |
| `/translate/batch` | POST | 批量翻译 | 是 |

`/translate` 和 `/translate/batch` 可在 JSON 请求体中指定 `model`，例如 `"model": "balanced"`。省略时使用服务端默认模型。

**单文本翻译请求示例：**

```json
{
  "from": "en",
  "to": "zh-Hans",
  "text": "Hello, world!",
  "html": false
}
```

**批量翻译请求示例：**

```json
{
  "from": "en",
  "to": "zh-Hans",
  "texts": ["Hello, world!", "Good morning!"],
  "html": false
}
```

**认证方式：**

- Header: `Authorization: Bearer <token>`
- Query: `?token=<token>`

#### 兼容接口选模

DeepL、DeepLX（含所有别名）、Google Translate v2、Google 网页翻译、沉浸式翻译、简约翻译和划词翻译都支持 URL 查询参数 `mt_model`。可选值为 `fast`、`balanced`、`accurate`。省略时使用服务端默认模型。空值、未知值或重复的 `mt_model` 参数返回 HTTP 400。认证、请求体和成功响应沿用对应接口的格式。

下面的 DeepLX 请求使用 `balanced` 档位。

```bash
curl -fsS 'http://localhost:8989/deeplx?mt_model=balanced' \
  -H 'Content-Type: application/json' \
  -d '{"text":"The library is open today.","source_lang":"EN","target_lang":"ZH"}'
```

启用 `MT_API_TOKEN` 时，可给这个示例添加 `Authorization: Bearer <token>` 请求头，或把 URL 改成 `/deeplx?token=<token>&mt_model=balanced`。首次使用 HY-MT3 时需要加载模型。离线部署请先准备要用的模型权重。

详细内容请参考服务器启动后的 API 文档内容。
