# Fine-Tuning Pipeline

Domain adaptation of `paraphrase-multilingual-MiniLM-L12-v2` for French
plant description retrieval. The fine-tuned model is exported to ExecuTorch
and shipped in the Android app.

## Results

**On-device accuracy** (ARM64 Android, 14,863 queries across 6,345 articles,
ExecuTorch XNNPACK 8da4w quantization):

| Category | Top-1 | Top-5 | Top-10 |
|---|---|---|---|
| All | 74.75% | 88.12% | 91.94% |
| Description | 56.78% | 77.48% | 84.59% |
| Scientific name | 93.78% | 99.04% | 99.45% |
| Common name | 87.77% | 98.13% | 99.01% |

Quantization cost vs PyTorch fp32: −0.15 pp top-1 (8da4w), −0.05 pp (8da8w).

**Baseline (unfine-tuned) top-1:** ~38.6% → **Fine-tuned: 74.75%** (+36 pp).

## Pipeline Overview

```
1. Dataset construction     → articles.db, queries.db
2. Baseline evaluation      → establish reference accuracy
3. Hyperparameter search    → Optuna: lr, batch_size, scale, epochs
4. Dropout study            → Optuna: hidden_dropout, attention_dropout
5. 5-fold cross-validation  → validate hyperparameters generalize
6. Final training           → train on full dataset with early stopping
7. Final evaluation         → full-dataset metrics + aggregation comparison
8. ExecuTorch export        → quantize to .pte (8da4w)
9. On-device benchmark      → accuracy + latency on target device
```

## Step-by-Step

### 1. Dataset Construction

The dataset consists of two SQLite databases (gitignored, in `data/`):

- **`articles.db`** — 6,345 French Wikipedia plant articles with extracted
  text, sections, and classification tables. Built by downloading HTML pages
  and parsing them.
- **`queries.db`** — 14,863 queries mapped to plant IDs. Each plant has:
  - 1 query with the vernacular (common) name
  - 1 query with the scientific name
  - Up to 4 description-based queries crafted from the article content

Query types: description (7,481), scientific_name (6,368), common_name (1,014).

### 2. Baseline Evaluation

Evaluate the unfine-tuned model on the same train/test split used for all
experiments. This establishes the reference accuracy that fine-tuning must
beat. Result: ~38.6% top-1 overall.

### 3. Hyperparameter Search (`optuna_train.py`)

Optuna study to find optimal training hyperparameters. Explored:
- Learning rate, batch size, number of epochs
- Scale (temperature) for contrastive loss
- Max sequence length, warmup ratio, weight decay

**Best parameters found:**
```
lr=3.6e-5, batch_size=16, epochs=5, scale=20.2, max_length=128
warmup_ratio=0.1, weight_decay=0.01, max_grad_norm=1.0
```

### 4. Dropout Study (`optuna_dropout.py`)

Second Optuna study with hyperparameters fixed from step 3, exploring:
- `hidden_dropout` — dropout in feed-forward layers
- `attention_dropout` — dropout in attention weights

**Best values found:** `hidden_dropout=0.05`, `attention_dropout=0.37`

### 5. 5-Fold Cross-Validation (`cv_train.py`)

Validate that the chosen hyperparameters generalize across different data
splits. 5-fold CV on the entire dataset (each fold: train on 4/5 of articles,
test on 1/5).

**This script was run on Kaggle** (T4 GPU) due to local GPU unavailability.
The script reads from `/kaggle/input/<dataset>/` and writes metrics to
`/kaggle/working/`. Results were downloaded and imported into local MLflow.

To reproduce locally, adjust the input/output paths at the top of the script.

### 6. Final Training (`train_final.py`)

Train the final model on the **entire dataset** with the best hyperparameters
from steps 3-4. Includes early stopping:

- Hold out 10% as validation set
- Patience: 3 epochs without improvement
- Fall back to best epoch checkpoint
- Max 7 epochs

**Result:** Best epoch 5, val_loss=0.1707. Model saved to `models/final-full/`.

### 7. Final Evaluation (`evaluate_final.py`)

Evaluate the final model on the entire dataset (14,863 queries). Compares:
- **Single-passage**: each article = first 2 paragraphs, best match only
- **Alpha aggregation**: chunk-level scores combined with exponential decay

Also verifies ExecuTorch `.pte` parity against PyTorch fp32.

**Key finding:** Alpha aggregation **hurts** accuracy (−15.68 pp top-1).
Single-passage (best chunk only) is used in production.

Logs to MLflow experiment: `plant-retrieval-final`.

### 8. ExecuTorch Export (`export_executorch.py`)

Export the fine-tuned PyTorch model to ExecuTorch `.pte` format with XNNPACK
delegation. Two quantization variants:

| Variant | Size | Top-1 cost vs fp32 |
|---|---|---|
| 8da4w | 73.2 MB | −0.15 pp |
| 8da8w | 82.7 MB | −0.05 pp |

**8da4w is shipped** in the app (smaller size, negligible accuracy loss).

### 9. On-Device Benchmark (`benchmark_executorch.py`)

Benchmark the exported `.pte` models on the target Android device:
- Retrieval accuracy (top-1/5/10 per category)
- Inference latency (short/medium/long queries)
- Model load time
- Encoding throughput

**Latency (8da4w):** 4.1 ms short query, 28.8 ms long query, 1.7 s model load.

## Scripts

| Script | Purpose | When to run |
|---|---|---|
| `optuna_train.py` | Hyperparameter search | Only if re-tuning from scratch |
| `optuna_dropout.py` | Dropout optimization | Only if re-tuning dropout |
| `cv_train.py` | 5-fold cross-validation | Only if re-validating hyperparameters |
| `train_final.py` | Final model training | To reproduce the shipped model |
| `evaluate_final.py` | Full dataset evaluation | After training |
| `export_executorch.py` | Export to .pte | After training |
| `benchmark_executorch.py` | On-device benchmarking | After export, on device |

## Directory Structure

```
fine-tuning/
├── scripts/
│   ├── optuna_train.py         # Hyperparameter search (Optuna)
│   ├── optuna_dropout.py       # Dropout study (Optuna)
│   ├── cv_train.py             # 5-fold CV (Kaggle version)
│   ├── train_final.py          # Final training with early stopping
│   ├── evaluate_final.py       # Full dataset evaluation
│   ├── export_executorch.py    # Export to ExecuTorch .pte
│   └── benchmark_executorch.py # On-device benchmarking
├── data/                  # Gitignored — articles.db, queries.db, HTML
├── models/                # Gitignored — trained model checkpoints
├── results/               # Gitignored — evaluation outputs
├── mlruns/                # Gitignored — MLflow tracking
└── README.md
```

## Training Approach

- **Base model**: `paraphrase-multilingual-MiniLM-L12-v2` (118M params,
  12 layers, 384 hidden dim, mean pooling, L2 normalized)
- **Loss**: Multiple Negatives Ranking Loss (in-batch negatives) with
  scale=20.2
- **Positive pairs**: (query, article text) — article represented by first
  2 paragraphs (~80 words)
- **Optimizer**: AdamW, LR=3.6e-5, linear warmup 10%, weight_decay=0.01
- **Regularization**: hidden_dropout=0.05, attention_dropout=0.37,
  max_grad_norm=1.0
- **Precision**: fp32 training → 8da4w quantization for deployment

## MLflow Tracking

All experiments log to `mlruns/` (gitignored). Start the UI:

```sh
python -m mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
# Open http://localhost:5000
```

Experiments:
- `plant-retrieval-finetuning` — Optuna studies, initial training
- `plant-retrieval-final` — final training and evaluation
- `Default` — baseline and CV results
