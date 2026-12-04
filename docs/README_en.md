# MTranServer

[中文](../README.md) | [English](README_en.md) | [日本語](README_ja.md) | [Français](README_fr.md) | [Deutsch](README_de.md)

Ultra-fast, lightweight, self-hosted offline translation server supporting NMT & LLM architectures (tailored for Firefox NMT & Hy-MT3 models), driven by a blazing-fast C++ engine and native cross-platform, multi-hardware ONNX acceleration.

<img src="../images/preview.png" width="auto" height="460">

## Online demo

> The model may not be the latest version.

| Website | TOKEN | Other endpoint | Provider |
| --- | --- | --- | --- |
| [ipacel.cc](https://MTranServer.ipacel.cc/ui/?token=__IpacEL_MT_API_TOKEN__) | `__IpacEL_MT_API_TOKEN__` | Immersive Translate: `https://MTranServer.ipacel.cc/imme?token=__IpacEL_MT_API_TOKEN__` | [@ApliNi](https://github.com/ApliNi) |

Thanks to community contributors for providing a trial service.

## Usage

For everyday use, install the desktop app. On a server, use Docker or the command line. v5 does not provide a standalone server executable.

### Desktop

Download the installer for your platform from [Releases](https://github.com/xxnuo/MTranServer/releases), then install and start it. The tray menu manages the service. The app includes a simple interface and API documentation.

![UI](../images/ui.png)

![Documentation](../images/swagger.png)

### Command line

```bash
npx mtranserver@latest
```

`npx` can be replaced with `bunx`, `pnpx`, and similar tools. To keep it installed:

```bash
npm i -g mtranserver@latest
mtranserver
```

`npm` can be replaced with `bun`, `pnpm`, and similar tools. The first translation for a language direction downloads and prepares the files online, then reuses them. Try a short text first.

### Try a translation and choose a model

Once the server starts, open the [translation UI](http://localhost:8989/ui/) or [API docs](http://localhost:8989/docs/) on the same machine. To translate from English to Chinese with curl, run the following command.

```bash
curl -fsS http://localhost:8989/translate \
  -H 'Content-Type: application/json' \
  -d '{"from":"en","to":"zh-Hans","text":"Hello, world!","model":"fast"}'
```

The default `fast` mode downloads Firefox models per language direction. For a multilingual model, set `model` in the request to `balanced` (Hy-MT3 1.8B) or `accurate` (30B-A3B). The first download requires a connection. If you configured an API token, add the `Authorization: Bearer <token>` header.

To use 1.8B by default when a request omits `model`, download it first, then start the server offline using the same model directory.

```bash
mtranserver --download hy-mt3-1.8b
mtranserver --hy-mt3 1.8b --offline
```

For 30B-A3B, replace `1.8b` with `30b-a3b` in both commands. If a local 1.8B model is available and idle, 30B can use it to draft tokens and verify them itself.

Device selection is automatic. Use `--hy-mt3-device cpu` to select the CPU. Setting `MT_CPU_ONLY=true` forces CPU execution.

### Docker

The default image uses only the CPU. In an empty directory, create `compose.yml`:

```yml
services:
  mtranserver:
    image: xxnuo/mtranserver:latest
    container_name: mtranserver
    restart: unless-stopped
    ports:
      - "8989:8989"
    environment:
      - MT_HOST=0.0.0.0
      - MT_PORT=8989
      - MT_MODEL_DIR=/app/models
      - MT_CONFIG_DIR=/root/.config/mtran/server
      - MT_OFFLINE=false
      - MT_CPU_ONLY=true
      # - MT_API_TOKEN=your_secret_token_here
    volumes:
      - ./models:/app/models
      - ./config:/root/.config/mtran
```

```bash
docker pull xxnuo/mtranserver:latest
docker compose up -d
```

For a GPU, run the matching file from this repository. These configs use the host drivers and infer with WebGPU/Vulkan. They do not include CUDA or TensorRT:

```bash
docker compose -f compose.intel.yml up -d   # Intel, maps /dev/dri
docker compose -f compose.amd.yml up -d     # AMD, maps /dev/dri
docker compose -f compose.nvidia.yml up -d  # NVIDIA Container Toolkit
```

GPU configs choose a backend from measurements and keep a CPU fallback.

### Upgrades and offline use

1. Before upgrading, keep the existing config and model directories.
2. While online, try each Firefox translation direction you need or download the Hy-MT3 model you plan to use.
3. Once prepared, enable offline mode in settings or pass `--offline` / `MT_OFFLINE=true`.
4. When moving to another machine or migrating Docker, take both the config and model directories.

The Docker example stores them as `config` and `models` in the current directory. For an offline deployment, prepare the files online first, set `MT_OFFLINE` to `true`, and restart.

## Integration

### Browser plugins

Enter the addresses below in the plugin. If requests time out or the machine struggles, lower the concurrency and the length of each request.

| Endpoint | Method | Plugin | Address |
| --- | --- | --- | --- |
| `/imme` | POST | [Immersive Translate](https://immersivetranslate.com/) | `http://localhost:8989/imme` |
| `/kiss` | POST | [Kiss Translator](https://github.com/fishjar/kiss-translator) | `http://localhost:8989/kiss` |
| `/deepl` | POST | Clients that support DeepL API v2 | `http://localhost:8989/deepl` |
| `/deeplx` | POST | Clients that support DeepLX | `http://localhost:8989/deeplx` |
| `/hcfy` | POST | [hcfy](https://github.com/Selection-Translator/crx-selection-translate) | `http://localhost:8989/hcfy` |
| `/google/language/translate/v2` | POST | Clients that support Google Translate API v2 | `http://localhost:8989/google/language/translate/v2` |
| `/google/translate_a/single` | GET | Clients that support Google web translation | `http://localhost:8989/google/translate_a/single` |

When `MT_API_TOKEN` is set:

| Plugin | What to enter |
| --- | --- |
| Immersive Translate | Change the URL to `http://localhost:8989/imme?token=your_token` |
| Kiss Translator | Keep the `/kiss` URL and put the token in `KEY` |
| DeepL | `DeepL-Auth-Key` or `Bearer` |
| DeepLX, hcfy | `token` query parameter, or `Bearer` |
| Google Translate API | `token` query parameter or `Bearer` |

#### Choose a translation model

Add `mt_model` to any URL in the table or to any DeepLX alias. For example, use `http://localhost:8989/deeplx?mt_model=balanced`, or append `&mt_model=balanced` if the URL already has a query parameter. Choose `fast` (Firefox machine translation), `balanced` (HY-MT3 1.8B), or `accurate` (HY-MT3 30B-A3B). Omit the parameter to use the server default. The client must preserve the URL query parameters.

### Other projects

- [MTranCode](https://github.com/xxnuo/MTranCode): comment translation for VS Code, Cursor, and similar editors. Search the marketplace for `MTranCode`. It requests `http://localhost:8989` by default. Based on [vscode-comment-translate](https://github.com/intellism/vscode-comment-translate).
- [MTranBrowser](https://github.com/xxnuo/MTranBrowser): in development.
- The npm package `mtranserver` can also be used as a library. See the type declarations in the published package.

Pull requests that add related projects are welcome.

### Common options

```bash
mtranserver --help
mtranserver --host 127.0.0.1 --port 8080
mtranserver --download en_zh zh_en
mtranserver --languages
mtranserver --offline
```

| Option | Description |
| --- | --- |
| `--host` / `--port` | Listen address and port, default `0.0.0.0:8989` |
| `--ui` / `--no-ui` | Enable or disable the web UI, enabled by default |
| `--offline` | Use only translation files that are already prepared |
| `--download <directions...>` | Download and prepare, for example `en_zh zh_en` |
| `--languages [filter]` | List directions available for download |
| `--worker-idle-timeout <seconds>` | Release the engine after it is idle, default 60 |
| `--cache-size <count>` | Cache recent translations, default 1000; `0` disables it |
| `--hy-mt3 [variant]` | Use Hy-MT LLM as default backend (`1.8b`, `30b-a3b`) |
| `--api-token <token>` | API access token |

Environment variables and the remaining options are in [API_en.md](API_en.md), or run `mtranserver --help`.

## Performance

Traditional MT (`fast` tier) now uses the accelerated Lexical Shortlist + native SSRU tier by default (automatically falling back to K9 if a pair lacks a `.lex` file). See [restore-non-fast-nmt.md](restore-non-fast-nmt.md) if you ever need to restore non-fast K9 mode.

AMD Ryzen 9 9950X (4 CPU quota, 3 GiB RAM, CPU-only, cache disabled); medians of three rotated HTTP rounds, see the [CPU comparison](benchmarks/cpu-comparison-2026-11-23.md) and [optimization report](benchmarks/performance-optimization-2026-11-23.md). Lower ms and higher req/s are better.

| Direction | Input | Concurrency | K9 (Historical Reference) | Default (Fast / SSRU) |
| --- | --- | --- | --- | --- |
| English → Chinese | Short | 1 | 1.6 ms | **1.4 ms** |
| English → Chinese | Paragraph | 1 | 4.5 ms | **3.8 ms** |
| Chinese → English | Short | 1 | 1.9 ms | **1.4 ms** |
| Chinese → English | Paragraph | 1 | 5.4 ms | **4.2 ms** |
| English → Chinese | Long text (32 sentences) | 1 | 30.6 ms | **23.5 ms** |
| Chinese → English | Long text (32 sentences) | 1 | 50.8 ms | **30.8 ms** |
| English → Chinese | Short | 8 | 1212 req/s | **1974 req/s** |
| Chinese → English | Short | 8 | 1125 req/s | **2134 req/s** |

With both translation directions loaded, warm RSS is about 506 MiB (0.78 s startup). Long texts use sentence concurrency and continuous batch scheduling; see the [2026-11-23 CPU comparison](benchmarks/cpu-comparison-2026-11-23.md) and [optimization report](benchmarks/performance-optimization-2026-11-23.md). [Examples](../tests/fixtures/translation-quality-regressions.json).

## Similar projects

| Project | Memory | Speed | Notes |
| --- | --- | --- | --- |
| [NLLB](https://github.com/facebookresearch/fairseq/tree/nllb) | Very high | Slow | The Android port [RTranslator](https://github.com/niedev/RTranslator) still uses a lot of memory |
| [LibreTranslate](https://github.com/LibreTranslate/LibreTranslate) | Very high | Medium | [Community data](https://community.libretranslate.com/t/performance-benchmark-data/486): about 3 sentences/s on a mid-range CPU, about 15–20 on a high-end CPU |
| [OPUS-MT](https://github.com/Helsinki-NLP/Opus-MT) | High | Fast | [CTranslate2 benchmarks](https://github.com/OpenNMT/CTranslate2#benchmarks) |
| Other large models | Extremely high | Very slow | Good quality and high hardware requirements; vLLM is commonly used for high concurrency |
| [LinguaSpark](https://github.com/LinguaSpark/server) | Lower | Fast | [CPU comparison](benchmarks/cpu-comparison-2026-11-23.md) |
| This project | Depends on models and concurrency | Extremely fast | CPU translation, cache disabled |

## More

Advanced configuration is in [API_en.md](API_en.md) and in the API documentation after startup.

[![Star History Chart](https://api.star-history.com/svg?repos=xxnuo/MTranServer&type=Timeline)](https://www.star-history.com/#xxnuo/MTranServer&Timeline)

## Thanks

[Bergamot Project](https://browser.mt/) for the inspiration for local translation.

[ONNX Runtime](https://github.com/microsoft/onnxruntime) for the translation runtime.

[Mozilla](https://github.com/mozilla) for the [models](https://github.com/mozilla/firefox-translations-models).
