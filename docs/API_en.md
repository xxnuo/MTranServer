# MTranServer Advanced Configuration Guide

[中文](../API.md) | [English](API_en.md) | [日本語](API_ja.md) | [Français](API_fr.md) | [Deutsch](API_de.md)

### Environment Variables

| Environment Variable  | Description                              | Default | Options                     |
| --------------------- | ---------------------------------------- | ------- | --------------------------- |
| MT_LOG_LEVEL          | Log level                                | warn    | debug, info, warn, error    |
| MT_CONFIG_DIR         | Configuration directory                  | ~/.config/mtran/server | Any path                    |
| MT_MODEL_DIR          | Model directory                          | ~/.config/mtran/models | Any path                    |
| MT_HOST               | Server host address                      | 0.0.0.0 | Any IP address              |
| MT_PORT               | Server port                              | 8989    | 1-65535                     |
| MT_ENABLE_UI          | Enable Web UI                            | true    | true, false                 |
| MT_OFFLINE | Use previously prepared translation files offline | false | true, false |
| MT_HY_MT3 | Default Hy-MT3 variant or local model package directory | false | `1.8b`, `30b-a3b`, `1.8b-compact`, `30b-q2g16`, … (Variant or directory) |
| MT_HY_MT3_DEVICE | Hy-MT3 inference device | auto | auto, cpu, gpu, cuda, metal, vulkan, webgpu, dml |
| MT_HY_MT3_MEM_LIMIT | Memory limit for mapped expert weights in MB (0 for unlimited) | 0 | 0, 1, 2, … |
| MT_HY_MT3_URL | Download base URL for exported model packages | Automatic | URL |
| MT_WORKER_IDLE_TIMEOUT | Release an idle translation engine after this many seconds | 60 | 1, 2, 3, ... |
| MT_API_TOKEN          | API access token                         | empty   | Any string                  |
| MT_CACHE_SIZE | Recent translation results to keep; 0 disables caching | 1000 | 0, 1, 2, ... |
| MT_MAX_SENTENCE_LENGTH | Long-text splitting limit | 512 | 8, 9, 10, ... |
| MT_FULLWIDTH_ZH_PUNCTUATION | Use fullwidth commas in Chinese output | true | true, false |
| MT_LOG_DIR | Log directory | ~/.config/mtran/logs | Any path |
| MT_LOG_TO_FILE | Write logs to files | false | true, false |
| MT_LOG_CONSOLE | Show console logs | true | true, false |
| MT_LOG_REQUESTS | Log requests | false | true, false |
| MT_CHECK_UPDATE | Check for updates at startup | true | true, false |

An existing local `models` folder is used by default. Prepare the required translation directions online before going offline, and keep both the configuration and model folders.

Example:

```bash
# Set log level to debug
export MT_LOG_LEVEL=debug

# Set port to 9000
export MT_PORT=9000

# Start the server
mtranserver
```

### Model Tiers

Traditional MT (`fast` tier) uses the Lexical Shortlist engine by default (falling back to K9 only when a `.lex` file is absent). See [restore-non-fast-nmt.md](restore-non-fast-nmt.md) for instructions on restoring non-fast K9 mode if needed.

`GET /v1/models` returns standard OpenAI model objects (`owned_by: "mtran"`) for the three available tiers: `fast`, `balanced`, and `accurate`.


### API Documentation

#### System Endpoints

| Endpoint | Method | Description | Auth Required |
| -------- | ------ | ----------- | ------------- |
| `/version` | GET | Get service version | No |
| `/health` | GET | Health check | No |
| `/__heartbeat__` | GET | Heartbeat check | No |
| `/__lbheartbeat__` | GET | Load balancer heartbeat check | No |
| `/docs/*` | GET | Swagger API documentation | No |

#### Translation Endpoints

| Endpoint | Method | Description | Auth Required |
| -------- | ------ | ----------- | ------------- |
| `/languages` | GET | Get supported language list | Yes |
| `/detect` | POST | Detect text language | Yes |
| `/translate` | POST | Single text translation | Yes |
| `/translate/batch` | POST | Batch translation | Yes |

**Single Text Translation Request Example:**

```json
{
  "from": "en",
  "to": "zh-Hans",
  "text": "Hello, world!",
  "html": false
}
```

**Batch Translation Request Example:**

```json
{
  "from": "en",
  "to": "zh-Hans",
  "texts": ["Hello, world!", "Good morning!"],
  "html": false
}
```

**Authentication Methods:**

- Header: `Authorization: Bearer <token>`
- Query: `?token=<token>`


For details, please refer to the API documentation after the server starts.
