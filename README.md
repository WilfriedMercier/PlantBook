# PlantBook

PlantBook is an Android-first React Native app for an offline French plant
reference with natural-language search. Browse Wikipedia plant articles
offline, search by description or name using an on-device embedding model, and
mark favorites — all without an internet connection once content is downloaded.

Target platform: Android (ARM64).

## Navigation

The app uses a book metaphor throughout:

- **Main screen** — central plant illustration. **Triple-tap** the illustration
  to open the plant list. **Swipe left/right** to turn to the settings page
  with a 3D page-turn animation (hinge follows touch position).
- **Settings page** — the "other side" of the book. Swipe back to return to
  the main screen. Theme selection (light/dark/automatic), article download
  and embedding controls, storage usage.
- **Plant list** — full page with sort (A→Z / Z→A) and 3-state filter
  (Toutes → Téléchargées → ★ Favoris). Downloaded plants show thumbnails;
  non-downloaded are greyed out. Tap to open the article reader.
- **Article reader** — paginated book view. Swipe left/right to turn pages
  with the same 3D page-turn animation. The adjacent page is revealed
  underneath during the drag. Page boundaries block dragging outward.
  Art Nouveau title font (Glass Antiqua). Tap the star to toggle favorite.

## Offline content

Two independent steps in **Paramètres**:

1. **Téléchargement** — download Wikipedia articles (text, sections, tables,
   thumbnail). Pausable/resumable. Shows speed, time remaining, and storage
   used. Downloads run in the background while the app is open.
2. **Embeddings** — compute on-device embeddings for downloaded articles
   using the ExecuTorch model. Requires at least one downloaded article.
   Pausable/resumable. Shows encoding speed and storage used.

Search is only available once at least one article has been embedded.
Downloads and embeddings cannot run simultaneously (SQLite locking) — pausing
one allows the other to proceed.

## Search

The searchable article text excludes reference, bibliography, related-article,
external-link and similar supplementary sections. Text is split into
overlapping chunks and embedded on-device. SQLite with sqlite-vec computes
cosine distances and returns the best chunk per article.

The model is a **fine-tuned** version of
[paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)
(Apache-2.0), exported to ExecuTorch with XNNPACK delegation and 8da4w
quantization (~73 MB). It runs on the CPU.

**On-device accuracy** (ARM64 Android device, 14,863 queries across 6,345 articles):

| Category | Top-1 | Top-5 | Top-10 |
|---|---|---|---|
| All | 74.75% | 88.12% | 91.94% |
| Description | 56.78% | 77.48% | 84.59% |
| Scientific name | 93.78% | 99.04% | 99.45% |
| Common name | 87.77% | 98.13% | 99.01% |

The displayed similarity is the best chunk's cosine similarity, clamped to
0–100%; it is not a calibrated probability. Inputs longer than the model's
126-token limit are truncated. GPU inference is not enabled: the tested
device's Vulkan driver lacks the 8-bit storage-buffer support required by
the available Vulkan model.

See [`fine-tuning/README.md`](fine-tuning/README.md) for the training pipeline,
dataset construction, and hyperparameter optimization details.

## Project structure

```
├── src/
│   ├── data/          # Article store, offline library, vector store, chunker
│   ├── ml/            # Embedding service, model config
│   └── ui/            # PlantBookScreen, ArticleCard, pagination, PhotoViewer
├── scripts/           # Catalogue builder, model/index preparation (Node + Python)
├── fine-tuning/       # Model fine-tuning pipeline (PyTorch, MLflow, Optuna)
│   ├── scripts/       # Training, evaluation, CV, ExecuTorch export, benchmark
│   └── README.md      # Step-by-step pipeline documentation
├── models/            # Gitignored — model weights, indexes, Python environments
├── assets/            # Gitignored — app images (required for build, not in repo)
├── android/           # Android app (single ABI: arm64-v8a)
├── ios/               # iOS project (not actively maintained)
└── __tests__/         # Jest + Python tests
```

## Build and run

### Prerequisites

- Node.js >= 22.11
- Java 17
- Android SDK
- Python 3.10+ (for catalogue building and index precomputation)

### Steps

> **Note:** The `assets/` directory (app images) is gitignored. You need to
> provide `assets/plant-illustration.png` and `assets/frame_overlay.png`
> before building — the app won't compile without them.

```sh
npm install

# Build the plant-species catalogue (~6,345 species from French Wikipedia)
python3 scripts/build-plant-catalog.py

# Download the base model and prepare assets
# (requires Hugging Face CLI: https://huggingface.co/docs/huggingface_hub/guides/cli)
hf download software-mansion/paraphrase-multilingual-MiniLM-L12-v2-ExecuTorch \
  --revision bd693dbbbeb99d2743d7ef9a81d4a149db9f30ff \
  --include 'xnnpack/paraphrase_multilingual_minilm_l12_v2_xnnpack_8da4w.pte' 'tokenizer.json' \
  --local-dir models/paraphrase-multilingual-minilm

node scripts/prepare-model-assets.cjs
node scripts/prepare-catalog-index.cjs
node scripts/extract-wikipedia-text.cjs

# Precompute embeddings (requires Python with executorch==1.4.1, tokenizers==0.22.2)
python scripts/precompute-index.py
node scripts/verify-model-assets.cjs

# Build and install
cd android && ./gradlew assembleRelease
adb install -r app/build/outputs/apk/release/app-release.apk
```

For the fine-tuned model, see [`fine-tuning/README.md`](fine-tuning/README.md)
— the exported `.pte` file replaces the baseline model in
`models/paraphrase-multilingual-minilm/` before running the preparation scripts.

### Build configuration

`android/gradle.properties` is configured for memory-constrained builds:

- `reactNativeArchitectures=arm64-v8a` — single ABI (avoids OOM during build)
- `org.gradle.jvmargs=-Xmx4096m -XX:MaxMetaspaceSize=512m`
- `org.gradle.workers.max=2`
- `newArchEnabled=true` (Fabric)
- `hermesEnabled=true`

## Tests

```sh
npm run lint
npx tsc --noEmit
npm test

# Catalogue builder tests
python3 -m unittest discover -s __tests__ -p test_plant_catalog.py

# Integration test with real model (requires prepared Python environment)
PLANTBOOK_REAL_MODEL_TESTS=1 PLANTBOOK_PYTHON=models/precompute-env/bin/python \
  npm test -- --runInBand __tests__/semanticSearch.integration.test.ts
```

## License

See [LICENSE](LICENSE). The app title uses Glass Antiqua by Denis Masharov,
distributed under the SIL Open Font License; the font and license are bundled
in the Android assets. Wikipedia content is CC BY-SA 4.0.
