# MTranServer

[中文](../README.md) | [English](README_en.md) | [日本語](README_ja.md) | [Français](README_fr.md) | [Deutsch](README_de.md)

超高速かつ軽量なセルフホスト型オフライン翻訳サーバーです。ニューラル機械翻訳（NMT）と大規模言語モデル（LLM）の両アーキテクチャに対応し、現在は Firefox の NMT モデルと Hy-MT3 モデルに特化しています。超高速な C++ エンジンを搭載し、複数のプラットフォームやハードウェアで ONNX によるネイティブアクセラレーションを利用できます。

<img src="../images/preview.png" width="auto" height="460">

## オンライン試用

> 最新版のモデルではない場合があります。

| サイト | TOKEN | その他のエンドポイント | 提供者 |
| --- | --- | --- | --- |
| [ipacel.cc](https://MTranServer.ipacel.cc/ui/?token=__IpacEL_MT_API_TOKEN__) | `__IpacEL_MT_API_TOKEN__` | 没入型翻訳: `https://MTranServer.ipacel.cc/imme?token=__IpacEL_MT_API_TOKEN__` | [@ApliNi](https://github.com/ApliNi) |

試用サービスを提供してくださったコミュニティの貢献者に感謝します。

## 使い方

日常利用にはデスクトップ版を推奨します。サーバーでは Docker またはコマンドラインを使います。v5 にはサーバー用の単一実行ファイルはありません。

### デスクトップ版

[Releases](https://github.com/xxnuo/MTranServer/releases) から各プラットフォームのインストーラーをダウンロードし、インストールして起動します。トレイメニューでサービスを管理できます。簡単な画面と API ドキュメントが付属します。

![UI](../images/ui.png)

![ドキュメント](../images/swagger.png)

### コマンドライン

```bash
npx mtranserver@latest
```

`npx` は `bunx` や `pnpx` などに置き換えられます。常駐させる場合:

```bash
npm i -g mtranserver@latest
mtranserver
```

`npm` は `bun` や `pnpm` などに置き換えられます。ある翻訳方向を初めて使うときは、必要なファイルをネット経由でダウンロードして準備し、その後は再利用します。最初は短い文章で動作を確認してください。

### 翻訳を試す・モデルを選ぶ

起動後、同じ端末で[翻訳画面](http://localhost:8989/ui/)または [API ドキュメント](http://localhost:8989/docs/)を開けます。次のコマンドは英語を中国語に翻訳します。

```bash
curl -fsS http://localhost:8989/translate \
  -H 'Content-Type: application/json' \
  -d '{"from":"en","to":"zh-Hans","text":"Hello, world!","model":"fast"}'
```

既定の `fast` は翻訳方向ごとに Firefox モデルをダウンロードします。多言語モデルを使うには、リクエストの `model` に `balanced`（Hy-MT3 1.8B）または `accurate`（30B-A3B）を指定します。初回のダウンロードにはネット接続が必要です。API トークンを設定した場合は `Authorization: Bearer <トークン>` ヘッダーを追加してください。

`model` を省略したときに 1.8B を使うには、モデルをダウンロードしてから、同じモデルディレクトリを使ってオフラインで起動します。

```bash
mtranserver --download hy-mt3-1.8b
mtranserver --hy-mt3 1.8b --offline
```

30B-A3B を使う場合は、両方のコマンドで `1.8b` を `30b-a3b` に置き換えます。ローカルの 1.8B モデルが空いている場合は、1.8B が候補を生成し、30B が検証できます。

デバイスは自動で選択されます。CPU を指定するには `--hy-mt3-device cpu` を使います。`MT_CPU_ONLY=true` を設定すると CPU で実行します。

### Docker

既定のイメージは CPU のみを使います。空のディレクトリに `compose.yml` を作成します。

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

GPU を使う場合は、このリポジトリのディレクトリで対応する設定を実行します。ホストのドライバーに依存し、WebGPU/Vulkan で推論します。CUDA/TensorRT は含みません。

```bash
docker compose -f compose.intel.yml up -d   # Intel、/dev/dri をマッピング
docker compose -f compose.amd.yml up -d     # AMD、/dev/dri をマッピング
docker compose -f compose.nvidia.yml up -d  # NVIDIA Container Toolkit
```

GPU 設定は実測に基づいてバックエンドを選び、CPU へのフォールバックを残します。

### アップグレードとオフライン

1. アップグレード前に、既存の設定ディレクトリとモデルディレクトリを残します。
2. オンラインで必要な Firefox の翻訳方向を一度ずつ試すか、使いたい Hy-MT3 モデルをダウンロードします。
3. 準備ができたら設定、または `--offline` / `MT_OFFLINE=true` でオフラインモードを有効にします。
4. 別のマシンへ移すときや Docker を移行するときは、設定とモデルの両方を持ち運びます。

上の Docker 例では、これらをカレントディレクトリの `config` と `models` に保存します。オフラインで配備する前に、まずオンラインで準備し、`MT_OFFLINE` を `true` にして再起動します。

## 連携

### ブラウザー拡張

次のアドレスを拡張機能に入力します。タイムアウトしたりマシンの負荷が高い場合は、同時実行数と 1 回の長さを下げてください。

| エンドポイント | メソッド | 拡張機能 | アドレス |
| --- | --- | --- | --- |
| `/imme` | POST | [没入型翻訳](https://immersivetranslate.com/) | `http://localhost:8989/imme` |
| `/kiss` | POST | [簡潔翻訳](https://github.com/fishjar/kiss-translator) | `http://localhost:8989/kiss` |
| `/deepl` | POST | DeepL API v2 対応クライアント | `http://localhost:8989/deepl` |
| `/deeplx` | POST | DeepLX 対応クライアント | `http://localhost:8989/deeplx` |
| `/hcfy` | POST | [划词翻訳](https://github.com/Selection-Translator/crx-selection-translate) | `http://localhost:8989/hcfy` |
| `/google/language/translate/v2` | POST | Google Translate API v2 対応クライアント | `http://localhost:8989/google/language/translate/v2` |
| `/google/translate_a/single` | GET | Google ウェブ翻訳対応クライアント | `http://localhost:8989/google/translate_a/single` |

`MT_API_TOKEN` を設定している場合:

| 拡張機能 | 入力内容 |
| --- | --- |
| 没入型翻訳 | URL を `http://localhost:8989/imme?token=あなたのトークン` に変更 |
| 簡潔翻訳 | URL は `/kiss` のまま、`KEY` にトークンを入力 |
| DeepL | `DeepL-Auth-Key` または `Bearer` |
| DeepLX、划词翻訳 | URL の `token` パラメーター、または `Bearer` |
| Google Translate API | URL の `token` パラメーター、または `Bearer` |

#### 翻訳モデルの切り替え

表の各 URL と DeepLX のすべての別名で `mt_model` を指定できます。たとえば `http://localhost:8989/deeplx?mt_model=balanced` を使用します。URL に既存のパラメーターがある場合は `&mt_model=balanced` を追加します。選択肢は `fast`（Firefox の機械翻訳）、`balanced`（HY-MT3 1.8B）、`accurate`（HY-MT3 30B-A3B）です。省略するとサーバーの既定モデルが使われます。クライアントが URL のクエリパラメーターを保持する必要があります。

### その他のプロジェクト

- [MTranCode](https://github.com/xxnuo/MTranCode): VS Code や Cursor などのコメント翻訳拡張機能。マーケットプレースで `MTranCode` を検索します。既定では `http://localhost:8989` にリクエストします。[vscode-comment-translate](https://github.com/intellism/vscode-comment-translate) を基にしています。
- [MTranBrowser](https://github.com/xxnuo/MTranBrowser): 開発中。
- npm パッケージ `mtranserver` はライブラリとしても呼び出せます。型は公開パッケージの宣言ファイルを参照してください。

派生プロジェクトがあれば PR を歓迎します。ここに追加します。

### 主なオプション

```bash
mtranserver --help
mtranserver --host 127.0.0.1 --port 8080
mtranserver --download en_zh zh_en
mtranserver --languages
mtranserver --offline
```

| オプション | 説明 |
| --- | --- |
| `--host` / `--port` | 待ち受けアドレスとポート。既定は `0.0.0.0:8989` |
| `--ui` / `--no-ui` | Web UI のオン/オフ。既定はオン |
| `--offline` | 準備済みの翻訳ファイルだけを使う |
| `--download <方向...>` | ダウンロードして準備する。例: `en_zh zh_en` |
| `--languages [絞り込み]` | ダウンロードできる方向を一覧表示 |
| `--worker-idle-timeout <秒>` | アイドル後にエンジンを解放。既定は 60 |
| `--cache-size <件数>` | 最近の訳文をキャッシュ。既定は 1000。`0` で無効 |
| `--hy-mt3 [variant]` | Hy-MT を既定バックエンドに設定（例: `1.8b`, `30b-a3b`） |
| `--api-token <トークン>` | API アクセストークン |

環境変数とその他のオプションは [API_ja.md](API_ja.md) を参照するか、`mtranserver --help` を実行してください。

## 性能

従来の機械翻訳（`fast`）は Lexical Shortlist とネイティブ SSRU を既定で有効化します（`.lex` が無い言語ペアは標準 K9 にフォールバック）。非 Fast モードの復元手順は [restore-non-fast-nmt.md](restore-non-fast-nmt.md) を参照してください。

AMD Ryzen 9 9950X（4 CPU クォータ、3 GiB メモリ、CPU のみ、キャッシュ無効）で HTTP を 3 回測定した中央値です。詳細は [CPU 比較テスト](benchmarks/cpu-comparison-2026-11-23.md)と[最適化レポート](benchmarks/performance-optimization-2026-11-23.md)を参照してください。ms は低いほど、回/秒は高いほど良好です。

| 方向 | 入力 | 同時実行 | 標準 K9（参考） | 既定（Fast / SSRU） |
| --- | --- | --- | --- | --- |
| 英 → 中 | 短文 | 1 | 1.6 ms | **1.4 ms** |
| 英 → 中 | 段落 | 1 | 4.5 ms | **3.8 ms** |
| 中 → 英 | 短文 | 1 | 1.9 ms | **1.4 ms** |
| 中 → 英 | 段落 | 1 | 5.4 ms | **4.2 ms** |
| 英 → 中 | 長文（32 文） | 1 | 30.6 ms | **23.5 ms** |
| 中 → 英 | 長文（32 文） | 1 | 50.8 ms | **30.8 ms** |
| 英 → 中 | 短文 | 8 | 1212 回/秒 | **1974 回/秒** |
| 中 → 英 | 短文 | 8 | 1125 回/秒 | **2134 回/秒** |

英中・中英の両モデルを読み込んだ状態の RSS メモリは約 506 MiB（起動 0.78 s）です。[訳文比較](../tests/fixtures/translation-quality-regressions.json)。

## 類似プロジェクト

| プロジェクト | メモリ | 速度 | 説明 |
| --- | --- | --- | --- |
| [NLLB](https://github.com/facebookresearch/fairseq/tree/nllb) | 非常に高い | 遅い | Android 移植の [RTranslator](https://github.com/niedev/RTranslator) もメモリを多く使います |
| [LibreTranslate](https://github.com/LibreTranslate/LibreTranslate) | 非常に高い | 中程度 | [コミュニティのデータ](https://community.libretranslate.com/t/performance-benchmark-data/486): 中位 CPU で約 3 文/秒、上位 CPU で約 15–20 文/秒 |
| [OPUS-MT](https://github.com/Helsinki-NLP/Opus-MT) | 高い | 速い | [CTranslate2 のベンチマーク](https://github.com/OpenNMT/CTranslate2#benchmarks) |
| その他の大規模モデル | 極めて高い | 非常に遅い | 品質は良いがハードウェア要件が高い。高同時実行には vLLM がよく使われます |
| [LinguaSpark](https://github.com/LinguaSpark/server) | 低め | 速い | [CPU 比較テスト](benchmarks/cpu-comparison-2026-11-23.md) |
| 本プロジェクト | モデルと同時実行数による | 非常に速い | CPU 翻訳、キャッシュ無効 |

## その他

詳細な設定は [API_ja.md](API_ja.md) と、起動後の API ドキュメントを参照してください。

[![Star History Chart](https://api.star-history.com/svg?repos=xxnuo/MTranServer&type=Timeline)](https://www.star-history.com/#xxnuo/MTranServer&Timeline)

## Thanks

[Bergamot Project](https://browser.mt/) for the inspiration for local translation.

[ONNX Runtime](https://github.com/microsoft/onnxruntime) for the translation runtime.

[Mozilla](https://github.com/mozilla) for the [models](https://github.com/mozilla/firefox-translations-models).
