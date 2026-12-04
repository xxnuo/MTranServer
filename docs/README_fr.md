# MTranServer

[中文](../README.md) | [English](README_en.md) | [日本語](README_ja.md) | [Français](README_fr.md) | [Deutsch](README_de.md)

Serveur de traduction hors ligne ultra-rapide, léger et auto-hébergé. Il prend en charge la traduction automatique neuronale (NMT) et les grands modèles de langage (LLM), avec une prise en charge actuellement dédiée aux modèles NMT de Firefox et aux modèles Hy-MT3. Il repose sur un moteur C++ ultra-rapide et bénéficie de l’accélération native d’ONNX sur plusieurs plateformes et types de matériel.

<img src="../images/preview.png" width="auto" height="460">

## Essai en ligne

> Le modèle n'est peut-être pas la dernière version.

| Site | TOKEN | Autre interface | Fournisseur |
| --- | --- | --- | --- |
| [ipacel.cc](https://MTranServer.ipacel.cc/ui/?token=__IpacEL_MT_API_TOKEN__) | `__IpacEL_MT_API_TOKEN__` | Immersive Translate : `https://MTranServer.ipacel.cc/imme?token=__IpacEL_MT_API_TOKEN__` | [@ApliNi](https://github.com/ApliNi) |

Merci aux contributeurs de la communauté pour ce service d'essai.

## Utilisation

Pour un usage quotidien, installez l'application de bureau. Sur un serveur, utilisez Docker ou la ligne de commande. La v5 ne fournit pas d'exécutable serveur autonome.

### Application de bureau

Téléchargez l'installateur de votre plateforme depuis [Releases](https://github.com/xxnuo/MTranServer/releases), installez-le et lancez-le. Le menu de la barre système permet de gérer le service. L'application inclut une interface simple et la documentation de l'API.

![UI](../images/ui.png)

![Documentation](../images/swagger.png)

### Ligne de commande

```bash
npx mtranserver@latest
```

`npx` peut être remplacé par `bunx`, `pnpx`, etc. Pour une installation permanente :

```bash
npm i -g mtranserver@latest
mtranserver
```

`npm` peut être remplacé par `bun`, `pnpm`, etc. La première traduction d'un sens de langue télécharge et prépare les fichiers en ligne, puis les réutilise. Essayez d'abord un court texte.

### Tester la traduction et choisir un modèle

Après le démarrage, ouvrez l’[interface de traduction](http://localhost:8989/ui/) ou la [documentation de l’API](http://localhost:8989/docs/) sur la même machine. Cette commande traduit une phrase de l’anglais vers le chinois.

```bash
curl -fsS http://localhost:8989/translate \
  -H 'Content-Type: application/json' \
  -d '{"from":"en","to":"zh-Hans","text":"Hello, world!","model":"fast"}'
```

Le mode `fast` télécharge un modèle Firefox par sens de traduction. Pour utiliser un modèle multilingue, indiquez `balanced` (Hy-MT3 1.8B) ou `accurate` (30B-A3B) dans le champ `model`. Le premier téléchargement nécessite une connexion. Si un jeton est configuré, ajoutez l’en-tête `Authorization: Bearer <jeton>`.

Pour utiliser 1.8B par défaut quand la requête omet `model`, téléchargez-le puis démarrez le serveur hors ligne avec le même répertoire de modèles.

```bash
mtranserver --download hy-mt3-1.8b
mtranserver --hy-mt3 1.8b --offline
```

Pour 30B-A3B, remplacez `1.8b` par `30b-a3b` dans les deux commandes. Si un modèle 1.8B local est disponible et libre, il peut proposer des jetons que le modèle 30B vérifie.

Le choix du périphérique est automatique. Utilisez `--hy-mt3-device cpu` pour choisir le processeur. `MT_CPU_ONLY=true` impose le processeur.

### Docker

L'image par défaut n'utilise que le CPU. Dans un répertoire vide, créez `compose.yml` :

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

Pour un GPU, exécutez le fichier correspondant dans ce dépôt. Ces configurations dépendent des pilotes de l'hôte et infèrent avec WebGPU/Vulkan. Elles n'incluent ni CUDA ni TensorRT :

```bash
docker compose -f compose.intel.yml up -d   # Intel, monte /dev/dri
docker compose -f compose.amd.yml up -d     # AMD, monte /dev/dri
docker compose -f compose.nvidia.yml up -d  # NVIDIA Container Toolkit
```

Les configurations GPU choisissent le moteur d'après des mesures et conservent un repli sur le CPU.

### Mise à niveau et mode hors ligne

1. Avant la mise à niveau, conservez les répertoires de configuration et de modèles existants.
2. En ligne, testez chaque sens de traduction Firefox nécessaire ou téléchargez le modèle Hy-MT3 voulu.
3. Activez ensuite le mode hors ligne dans les réglages ou avec `--offline` / `MT_OFFLINE=true`.
4. Pour changer de machine ou migrer Docker, emportez les deux répertoires, configuration et modèles.

L'exemple Docker les place dans `config` et `models` du répertoire courant. Pour un déploiement hors ligne, préparez d'abord les fichiers en ligne, passez `MT_OFFLINE` à `true`, puis redémarrez.

## Intégration

### Extensions de navigateur

Saisissez les adresses ci-dessous dans l'extension. En cas de délai dépassé ou si la machine est trop sollicitée, réduisez la concurrence et la longueur de chaque requête.

| Interface | Méthode | Extension | Adresse |
| --- | --- | --- | --- |
| `/imme` | POST | [Immersive Translate](https://immersivetranslate.com/) | `http://localhost:8989/imme` |
| `/kiss` | POST | [Kiss Translator](https://github.com/fishjar/kiss-translator) | `http://localhost:8989/kiss` |
| `/deepl` | POST | Clients compatibles avec l'API DeepL v2 | `http://localhost:8989/deepl` |
| `/deeplx` | POST | Clients compatibles DeepLX | `http://localhost:8989/deeplx` |
| `/hcfy` | POST | [hcfy](https://github.com/Selection-Translator/crx-selection-translate) | `http://localhost:8989/hcfy` |
| `/google/language/translate/v2` | POST | Clients compatibles avec l'API Google Translate v2 | `http://localhost:8989/google/language/translate/v2` |
| `/google/translate_a/single` | GET | Clients compatibles avec la traduction web Google | `http://localhost:8989/google/translate_a/single` |

Lorsque `MT_API_TOKEN` est défini :

| Extension | Valeur à saisir |
| --- | --- |
| Immersive Translate | Remplacez l'URL par `http://localhost:8989/imme?token=votre_jeton` |
| Kiss Translator | Gardez l'URL `/kiss` et mettez le jeton dans `KEY` |
| DeepL | `DeepL-Auth-Key` ou `Bearer` |
| DeepLX, hcfy | Paramètre `token` de l'URL, ou `Bearer` |
| API Google Translate | Paramètre `token` de l'URL ou `Bearer` |

#### Choisir un modèle de traduction

Ajoutez `mt_model` à une URL du tableau ou à un alias DeepLX, par exemple `http://localhost:8989/deeplx?mt_model=balanced`. Si l'URL contient déjà un paramètre, ajoutez `&mt_model=balanced`. Les valeurs possibles sont `fast` (traduction automatique de Firefox), `balanced` (HY-MT3 1.8B) et `accurate` (HY-MT3 30B-A3B). En l'absence de ce paramètre, le serveur utilise son modèle par défaut. Le client doit conserver les paramètres de l'URL.

### Autres projets

- [MTranCode](https://github.com/xxnuo/MTranCode) : extension de traduction des commentaires pour VS Code, Cursor et les éditeurs similaires. Cherchez `MTranCode` dans la boutique. Elle interroge `http://localhost:8989` par défaut. Basée sur [vscode-comment-translate](https://github.com/intellism/vscode-comment-translate).
- [MTranBrowser](https://github.com/xxnuo/MTranBrowser) : en cours de développement.
- Le paquet npm `mtranserver` peut aussi servir de bibliothèque. Les types se trouvent dans les déclarations du paquet publié.

Les PR qui ajoutent un projet dérivé sont les bienvenues.

### Options courantes

```bash
mtranserver --help
mtranserver --host 127.0.0.1 --port 8080
mtranserver --download en_zh zh_en
mtranserver --languages
mtranserver --offline
```

| Option | Description |
| --- | --- |
| `--host` / `--port` | Adresse et port d'écoute, par défaut `0.0.0.0:8989` |
| `--ui` / `--no-ui` | Active ou désactive l'interface web, activée par défaut |
| `--offline` | Utilise seulement les fichiers de traduction déjà préparés |
| `--download <sens...>` | Télécharge et prépare, par exemple `en_zh zh_en` |
| `--languages [filtre]` | Liste les sens téléchargeables |
| `--worker-idle-timeout <secondes>` | Libère le moteur après inactivité, 60 par défaut |
| `--cache-size <nombre>` | Met en cache les traductions récentes, 1000 par défaut ; `0` le désactive |
| `--hy-mt3 [variante]` | Utiliser Hy-MT LLM par défaut (`1.8b`, `30b-a3b`) |
| `--api-token <jeton>` | Jeton d'accès à l'API |

Les variables d'environnement et les autres options sont dans [API_fr.md](API_fr.md), ou exécutez `mtranserver --help`.

## Performances

La traduction automatique traditionnelle (`fast`) utilise désormais par défaut Lexical Shortlist + SSRU natif (avec repli sur K9 si un sens n'a pas de fichier `.lex`). Voir [restore-non-fast-nmt.md](restore-non-fast-nmt.md) pour restaurer le mode K9 standard.

AMD Ryzen 9 9950X (quota 4 CPU, 3 GiB RAM, CPU uniquement, cache désactivé) ; médianes de trois séries HTTP alternées, voir la [comparaison CPU](benchmarks/cpu-comparison-2026-11-23.md) et le [rapport d'optimisation](benchmarks/performance-optimization-2026-11-23.md). Moins de ms et plus de req/s sont préférables.

| Sens | Entrée | Concurrence | K9 (Référence) | Défaut (Fast / SSRU) |
| --- | --- | --- | --- | --- |
| Anglais → chinois | Courte | 1 | 1.6 ms | **1.4 ms** |
| Anglais → chinois | Paragraphe | 1 | 4.5 ms | **3.8 ms** |
| Chinois → anglais | Courte | 1 | 1.9 ms | **1.4 ms** |
| Chinois → anglais | Paragraphe | 1 | 5.4 ms | **4.2 ms** |
| Anglais → chinois | Texte long (32 phrases) | 1 | 30.6 ms | **23.5 ms** |
| Chinois → anglais | Texte long (32 phrases) | 1 | 50.8 ms | **30.8 ms** |
| Anglais → chinois | Courte | 8 | 1212 req/s | **1974 req/s** |
| Chinois → anglais | Courte | 8 | 1125 req/s | **2134 req/s** |

Avec les deux sens chargés, le RSS à chaud est d'environ 506 MiB (démarrage 0.78 s). [Exemples](../tests/fixtures/translation-quality-regressions.json).

## Projets similaires

| Projet | Mémoire | Vitesse | Remarque |
| --- | --- | --- | --- |
| [NLLB](https://github.com/facebookresearch/fairseq/tree/nllb) | Très élevée | Lente | Le portage Android [RTranslator](https://github.com/niedev/RTranslator) consomme encore beaucoup de mémoire |
| [LibreTranslate](https://github.com/LibreTranslate/LibreTranslate) | Très élevée | Moyenne | [Données de la communauté](https://community.libretranslate.com/t/performance-benchmark-data/486) : environ 3 phrases/s sur un CPU milieu de gamme, 15–20 sur un CPU haut de gamme |
| [OPUS-MT](https://github.com/Helsinki-NLP/Opus-MT) | Élevée | Rapide | [Mesures CTranslate2](https://github.com/OpenNMT/CTranslate2#benchmarks) |
| Autres grands modèles | Extrêmement élevée | Très lente | Bonne qualité, matériel exigeant ; vLLM est courant pour une forte concurrence |
| [LinguaSpark](https://github.com/LinguaSpark/server) | Plus faible | Rapide | [Comparaison CPU](benchmarks/cpu-comparison-2026-11-23.md) |
| Ce projet | Selon les modèles et la concurrence | Extrêmement rapide | Traduction sur CPU, cache désactivé |

## Pour aller plus loin

La configuration avancée se trouve dans [API_fr.md](API_fr.md) et dans la documentation de l'API après le démarrage.

[![Star History Chart](https://api.star-history.com/svg?repos=xxnuo/MTranServer&type=Timeline)](https://www.star-history.com/#xxnuo/MTranServer&Timeline)

## Thanks

[Bergamot Project](https://browser.mt/) for the inspiration for local translation.

[ONNX Runtime](https://github.com/microsoft/onnxruntime) for the translation runtime.

[Mozilla](https://github.com/mozilla) for the [models](https://github.com/mozilla/firefox-translations-models).
