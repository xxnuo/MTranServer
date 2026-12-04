# MTranServer

[中文](../README.md) | [English](README_en.md) | [日本語](README_ja.md) | [Français](README_fr.md) | [Deutsch](README_de.md)

Ein ultraschneller, ressourcenschonender Offline-Übersetzungsserver zum Selbsthosten. Er unterstützt neuronale maschinelle Übersetzung (NMT) und große Sprachmodelle (LLM) und ist derzeit auf die NMT-Modelle von Firefox und die Hy-MT3-Modelle zugeschnitten. Eine ultraschnelle C++-Engine treibt ihn an, und ONNX ermöglicht native Beschleunigung auf verschiedenen Plattformen und Hardwaretypen.

<img src="../images/preview.png" width="auto" height="460">

## Online ausprobieren

> Das Modell ist möglicherweise nicht die neueste Version.

| Website | TOKEN | Weitere Schnittstelle | Anbieter |
| --- | --- | --- | --- |
| [ipacel.cc](https://MTranServer.ipacel.cc/ui/?token=__IpacEL_MT_API_TOKEN__) | `__IpacEL_MT_API_TOKEN__` | Immersive Translate: `https://MTranServer.ipacel.cc/imme?token=__IpacEL_MT_API_TOKEN__` | [@ApliNi](https://github.com/ApliNi) |

Danke an die Mitwirkenden der Community für den Probedienst.

## Verwendung

Für den Alltag die Desktop-App installieren. Auf einem Server Docker oder die Kommandozeile verwenden. v5 bietet keine eigenständige Server-Programmdatei.

### Desktop

Das Installationspaket für die eigene Plattform unter [Releases](https://github.com/xxnuo/MTranServer/releases) herunterladen, installieren und starten. Das Tray-Menü verwaltet den Dienst. Die App enthält eine einfache Oberfläche und die API-Dokumentation.

![UI](../images/ui.png)

![Dokumentation](../images/swagger.png)

### Kommandozeile

```bash
npx mtranserver@latest
```

`npx` lässt sich durch `bunx`, `pnpx` und Ähnliches ersetzen. Für eine dauerhafte Installation:

```bash
npm i -g mtranserver@latest
mtranserver
```

`npm` lässt sich durch `bun`, `pnpm` und Ähnliches ersetzen. Die erste Übersetzung einer Sprachrichtung lädt die Dateien online herunter und bereitet sie vor; danach werden sie wiederverwendet. Zuerst einen kurzen Text prüfen.

### Übersetzung testen und Modell auswählen

Öffnen Sie nach dem Start auf demselben Rechner die [Übersetzungsoberfläche](http://localhost:8989/ui/) oder die [API-Dokumentation](http://localhost:8989/docs/). Dieser Aufruf übersetzt einen englischen Satz ins Chinesische.

```bash
curl -fsS http://localhost:8989/translate \
  -H 'Content-Type: application/json' \
  -d '{"from":"en","to":"zh-Hans","text":"Hello, world!","model":"fast"}'
```

Im Standardmodus `fast` wird für jede Übersetzungsrichtung ein Firefox-Modell heruntergeladen. Für ein mehrsprachiges Modell setzen Sie `model` in der Anfrage auf `balanced` (Hy-MT3 1.8B) oder `accurate` (30B-A3B). Der erste Download benötigt eine Internetverbindung. Bei eingerichtetem API-Token ergänzen Sie den Header `Authorization: Bearer <Token>`.

Soll 1.8B für Anfragen ohne `model` gelten, laden Sie das Modell herunter und starten Sie den Server mit demselben Modellverzeichnis offline.

```bash
mtranserver --download hy-mt3-1.8b
mtranserver --hy-mt3 1.8b --offline
```

Für 30B-A3B ersetzen Sie in beiden Befehlen `1.8b` durch `30b-a3b`. Ist ein lokales 1.8B-Modell verfügbar und frei, kann es Tokens vorschlagen, die das 30B-Modell prüft.

Die Gerätewahl erfolgt automatisch. Mit `--hy-mt3-device cpu` wählen Sie die CPU. `MT_CPU_ONLY=true` erzwingt den CPU-Betrieb.

### Docker

Das Standard-Image nutzt nur die CPU. In einem leeren Verzeichnis `compose.yml` anlegen:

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

Für eine GPU die passende Datei in diesem Repository verwenden. Sie nutzen die Treiber des Hosts und rechnen mit WebGPU/Vulkan. CUDA und TensorRT sind nicht enthalten:

```bash
docker compose -f compose.intel.yml up -d   # Intel, bindet /dev/dri ein
docker compose -f compose.amd.yml up -d     # AMD, bindet /dev/dri ein
docker compose -f compose.nvidia.yml up -d  # NVIDIA Container Toolkit
```

GPU-Konfigurationen wählen das Backend nach Messwerten und behalten einen CPU-Rückfall.

### Upgrade und Offline-Betrieb

1. Vor dem Upgrade die vorhandenen Konfigurations- und Modellverzeichnisse behalten.
2. Testen Sie online jede benötigte Firefox-Übersetzungsrichtung oder laden Sie das gewünschte Hy-MT3-Modell herunter.
3. Aktivieren Sie anschließend den Offline-Modus in den Einstellungen oder mit `--offline` / `MT_OFFLINE=true`.
4. Beim Wechsel des Rechners oder bei einer Docker-Migration beide Verzeichnisse mitnehmen.

Das Docker-Beispiel legt sie als `config` und `models` im aktuellen Verzeichnis ab. Für eine Offline-Bereitstellung zuerst online vorbereiten, dann `MT_OFFLINE` auf `true` setzen und neu starten.

## Anbindung

### Browser-Erweiterungen

Die folgenden Adressen in der Erweiterung eintragen. Bei Zeitüberschreitung oder hoher Last Parallelität und Länge je Anfrage senken.

| Schnittstelle | Methode | Erweiterung | Adresse |
| --- | --- | --- | --- |
| `/imme` | POST | [Immersive Translate](https://immersivetranslate.com/) | `http://localhost:8989/imme` |
| `/kiss` | POST | [Kiss Translator](https://github.com/fishjar/kiss-translator) | `http://localhost:8989/kiss` |
| `/deepl` | POST | Clients mit DeepL API v2 | `http://localhost:8989/deepl` |
| `/deeplx` | POST | Clients mit DeepLX | `http://localhost:8989/deeplx` |
| `/hcfy` | POST | [hcfy](https://github.com/Selection-Translator/crx-selection-translate) | `http://localhost:8989/hcfy` |
| `/google/language/translate/v2` | POST | Clients mit Google Translate API v2 | `http://localhost:8989/google/language/translate/v2` |
| `/google/translate_a/single` | GET | Clients mit Google-Webübersetzung | `http://localhost:8989/google/translate_a/single` |

Wenn `MT_API_TOKEN` gesetzt ist:

| Erweiterung | Eintrag |
| --- | --- |
| Immersive Translate | URL auf `http://localhost:8989/imme?token=Ihr_Token` ändern |
| Kiss Translator | URL bleibt `/kiss`, Token in `KEY` eintragen |
| DeepL | `DeepL-Auth-Key` oder `Bearer` |
| DeepLX, hcfy | URL-Parameter `token` oder `Bearer` |
| Google Translate API | URL-Parameter `token` oder `Bearer` |

#### Übersetzungsmodell auswählen

Ergänzen Sie bei einer URL aus der Tabelle oder einem DeepLX-Alias den Parameter `mt_model`. Verwenden Sie zum Beispiel `http://localhost:8989/deeplx?mt_model=balanced`. Enthält die URL bereits einen Parameter, hängen Sie `&mt_model=balanced` an. Zur Auswahl stehen `fast` (maschinelle Übersetzung von Firefox), `balanced` (HY-MT3 1.8B) und `accurate` (HY-MT3 30B-A3B). Ohne Parameter gilt das Standardmodell des Servers. Der Client muss die URL-Parameter beibehalten.

### Weitere Projekte

- [MTranCode](https://github.com/xxnuo/MTranCode): Kommentarübersetzung für VS Code, Cursor und ähnliche Editoren. Im Store nach `MTranCode` suchen. Standardmäßig wird `http://localhost:8989` aufgerufen. Basiert auf [vscode-comment-translate](https://github.com/intellism/vscode-comment-translate).
- [MTranBrowser](https://github.com/xxnuo/MTranBrowser): in Entwicklung.
- Das npm-Paket `mtranserver` lässt sich auch als Bibliothek verwenden. Die Typen stehen in den Deklarationen des veröffentlichten Pakets.

Pull Requests für abgeleitete Projekte sind willkommen.

### Häufige Optionen

```bash
mtranserver --help
mtranserver --host 127.0.0.1 --port 8080
mtranserver --download en_zh zh_en
mtranserver --languages
mtranserver --offline
```

| Option | Bedeutung |
| --- | --- |
| `--host` / `--port` | Adresse und Port, Standard `0.0.0.0:8989` |
| `--ui` / `--no-ui` | Weboberfläche ein- oder ausschalten, standardmäßig ein |
| `--offline` | Nur bereits vorbereitete Übersetzungsdateien verwenden |
| `--download <Richtungen...>` | Herunterladen und vorbereiten, zum Beispiel `en_zh zh_en` |
| `--languages [Filter]` | Herunterladbare Richtungen auflisten |
| `--worker-idle-timeout <Sekunden>` | Engine nach Leerlauf freigeben, Standard 60 |
| `--cache-size <Anzahl>` | Letzte Übersetzungen zwischenspeichern, Standard 1000; `0` schaltet aus |
| `--hy-mt3 [Variante]` | Hy-MT LLM als Standard verwenden (`1.8b`, `30b-a3b`) |
| `--api-token <Token>` | API-Zugangstoken |

Umgebungsvariablen und weitere Optionen stehen in [API_de.md](API_de.md), oder `mtranserver --help` ausführen.

## Leistung

Die klassische maschinelle Übersetzung (`fast`) nutzt standardmäßig Lexical Shortlist + natives SSRU (Fallback auf K9 nur ohne `.lex`-Datei). Siehe [restore-non-fast-nmt.md](restore-non-fast-nmt.md) zur Wiederherstellung des Standard-K9-Modus.

AMD Ryzen 9 9950X (4-CPU-Kontingent, 3 GiB RAM, nur CPU, Cache deaktiviert); Median aus drei rotierenden HTTP-Runden, Details im [CPU-Vergleich](benchmarks/cpu-comparison-2026-11-23.md) und im [Optimierungsbericht](benchmarks/performance-optimization-2026-11-23.md). Weniger ms und mehr Anfragen/s sind besser.

| Richtung | Eingabe | Parallelität | K9 (Referenz) | Standard (Fast / SSRU) |
| --- | --- | --- | --- | --- |
| Englisch → Chinesisch | Kurz | 1 | 1.6 ms | **1.4 ms** |
| Englisch → Chinesisch | Absatz | 1 | 4.5 ms | **3.8 ms** |
| Chinesisch → Englisch | Kurz | 1 | 1.9 ms | **1.4 ms** |
| Chinesisch → Englisch | Absatz | 1 | 5.4 ms | **4.2 ms** |
| Englisch → Chinesisch | Langtext (32 Sätze) | 1 | 30.6 ms | **23.5 ms** |
| Chinesisch → Englisch | Langtext (32 Sätze) | 1 | 50.8 ms | **30.8 ms** |
| Englisch → Chinesisch | Kurz | 8 | 1212 Anfragen/s | **1974 Anfragen/s** |
| Chinesisch → Englisch | Kurz | 8 | 1125 Anfragen/s | **2134 Anfragen/s** |

Mit beiden Übersetzungsrichtungen geladen beträgt der Warm-RSS etwa 506 MiB (Start 0.78 s). [Beispiele](../tests/fixtures/translation-quality-regressions.json).

## Ähnliche Projekte

| Projekt | Speicher | Geschwindigkeit | Hinweis |
| --- | --- | --- | --- |
| [NLLB](https://github.com/facebookresearch/fairseq/tree/nllb) | Sehr hoch | Langsam | Die Android-Portierung [RTranslator](https://github.com/niedev/RTranslator) braucht weiterhin viel Speicher |
| [LibreTranslate](https://github.com/LibreTranslate/LibreTranslate) | Sehr hoch | Mittel | [Community-Daten](https://community.libretranslate.com/t/performance-benchmark-data/486): etwa 3 Sätze/s auf einer Mittelklasse-CPU, etwa 15–20 auf einer High-End-CPU |
| [OPUS-MT](https://github.com/Helsinki-NLP/Opus-MT) | Hoch | Schnell | [CTranslate2-Benchmarks](https://github.com/OpenNMT/CTranslate2#benchmarks) |
| Andere große Modelle | Extrem hoch | Sehr langsam | Gute Qualität, hohe Hardware-Anforderungen; für hohe Parallelität wird oft vLLM verwendet |
| [LinguaSpark](https://github.com/LinguaSpark/server) | Niedriger | Schnell | [CPU-Vergleich](benchmarks/cpu-comparison-2026-11-23.md) |
| Dieses Projekt | Abhängig von Modellen und Parallelität | Extrem schnell | CPU-Übersetzung, Cache aus |

## Weiteres

Die erweiterte Konfiguration steht in [API_de.md](API_de.md) und in der API-Dokumentation nach dem Start.

[![Star History Chart](https://api.star-history.com/svg?repos=xxnuo/MTranServer&type=Timeline)](https://www.star-history.com/#xxnuo/MTranServer&Timeline)

## Thanks

[Bergamot Project](https://browser.mt/) for the inspiration for local translation.

[ONNX Runtime](https://github.com/microsoft/onnxruntime) for the translation runtime.

[Mozilla](https://github.com/mozilla) for the [models](https://github.com/mozilla/firefox-translations-models).
