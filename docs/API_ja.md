# MTranServer 高度な設定説明

[中文](../API.md) | [English](API_en.md) | [日本語](API_ja.md) | [Français](API_fr.md) | [Deutsch](API_de.md)

### 環境変数設定

| 環境変数 | 説明 | デフォルト値 | 選択肢 |
| -------- | ---- | ------------ | ------ |
| MT_LOG_LEVEL | ログレベル | warn | debug, info, warn, error |
| MT_CONFIG_DIR | 設定ディレクトリ | ~/.config/mtran/server | 任意のパス |
| MT_MODEL_DIR | モデルディレクトリ | ~/.config/mtran/models | 任意のパス |
| MT_HOST | サーバーリッスンアドレス | 0.0.0.0 | 任意のIPアドレス |
| MT_PORT | サーバーポート | 8989 | 1-65535 |
| MT_ENABLE_UI | Web UI を有効にする | true | true, false |
| MT_OFFLINE | 準備済みの翻訳ファイルでオフライン利用 | false | true, false |
| MT_HY_MT3 | 既定の Hy-MT3 バリアントまたはローカルモデルのディレクトリ | false | `1.8b`, `30b-a3b`, `1.8b-compact`, `30b-q2g16`, … (バリアント名またはディレクトリ) |
| MT_HY_MT3_DEVICE | Hy-MT3 の推論デバイス | auto | auto, cpu, gpu, cuda, metal, vulkan, webgpu, dml |
| MT_HY_MT3_MEM_LIMIT | メモリにマップする専門家の重みの上限（MB、0 は無制限） | 0 | 0, 1, 2, … |
| MT_HY_MT3_URL | エクスポート済みモデルのダウンロード元 URL | 自動 | URL |
| MT_WORKER_IDLE_TIMEOUT | 待機中の翻訳エンジンを解放するまでの秒数 | 60 | 1, 2, 3, ... |
| MT_API_TOKEN | API アクセストークン | 空 | 任意の文字列 |
| MT_CACHE_SIZE | 保存する翻訳結果の件数；0 で無効 | 1000 | 0, 1, 2, ... |
| MT_MAX_SENTENCE_LENGTH | 長文の分割長 | 512 | 8, 9, 10, ... |
| MT_FULLWIDTH_ZH_PUNCTUATION | 中国語出力のカンマを全角にする | true | true, false |
| MT_LOG_DIR | ログフォルダー | ~/.config/mtran/logs | 任意のパス |
| MT_LOG_TO_FILE | ログをファイルに保存 | false | true, false |
| MT_LOG_CONSOLE | コンソールにログを表示 | true | true, false |
| MT_LOG_REQUESTS | リクエストを記録 | false | true, false |
| MT_CHECK_UPDATE | 起動時に更新を確認 | true | true, false |

ローカルに `models` フォルダーがあれば、初期設定ではそちらを使用します。オフラインにする前に、必要な翻訳方向をオンラインで準備し、設定とモデルの両方のフォルダーを保存してください。

例：

```bash
# ログレベルを debug に設定
export MT_LOG_LEVEL=debug

# ポートを 9000 に設定
export MT_PORT=9000

# サービスを起動
mtranserver
```

### モデル一覧と既定エンジン

従来の機械翻訳（`fast`）は既定で Lexical Shortlist エンジンを使用します（`.lex` 不在時のみ標準 K9 にフォールバック）。非 Fast モードの復元方法は [restore-non-fast-nmt.md](restore-non-fast-nmt.md) を参照してください。

`GET /v1/models` は標準 OpenAI 形式（`owned_by: "mtran"`）で `fast`、`balanced`、`accurate` の 3 モデルを返します。


### API インターフェース説明

#### システムインターフェース

| インターフェース | メソッド | 説明 | 認証 |
| ---------------- | -------- | ---- | ---- |
| `/version` | GET | サービスバージョンを取得 | いいえ |
| `/health` | GET | ヘルスチェック | いいえ |
| `/__heartbeat__` | GET | ハートビートチェック | いいえ |
| `/__lbheartbeat__` | GET | ロードバランサーハートビートチェック | いいえ |
| `/docs/*` | GET | Swagger API ドキュメント | いいえ |

#### 翻訳インターフェース

| インターフェース | メソッド | 説明 | 認証 |
| ---------------- | -------- | ---- | ---- |
| `/languages` | GET | サポートされている言語リストを取得 | はい |
| `/detect` | POST | 文章の言語を検出 | はい |
| `/translate` | POST | 単一テキスト翻訳 | はい |
| `/translate/batch` | POST | 一括翻訳 | はい |

**単一テキスト翻訳リクエスト例：**

```json
{
  "from": "en",
  "to": "zh-Hans",
  "text": "Hello, world!",
  "html": false
}
```

**一括翻訳リクエスト例：**

```json
{
  "from": "en",
  "to": "zh-Hans",
  "texts": ["Hello, world!", "Good morning!"],
  "html": false
}
```

**認証方式：**

- Header: `Authorization: Bearer <token>`
- Query: `?token=<token>`


詳細については、サーバー起動後の API ドキュメントを参照してください。
