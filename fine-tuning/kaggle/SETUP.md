# Kaggle CV Training — Setup Guide

## What you need
- Kaggle account (free)
- ~2-3 hours of GPU quota (T4)

## Step 1: Create a Kaggle Dataset

1. Go to [kaggle.com/datasets](https://www.kaggle.com/datasets)
2. Click **"New Dataset"**
3. Upload these two files:
   - `fine-tuning/data/articles.db`
   - `fine-tuning/data/queries.db`
4. Name it `plantbook-data`
5. Click **"Create"**

## Step 2: Create a Notebook

1. Go to [kaggle.com/code](https://www.kaggle.com/code)
2. Click **"New Notebook"**
3. Click **"Settings"** (right panel):
   - **Accelerator**: GPU T4 x2 (or T4)
   - **Internet**: On (needed to download model from HuggingFace)
4. Click **"Add Data"** → search for `plantbook-data` → **Add**

## Step 3: Run Training

In the notebook, add a code cell:

```python
# Install dependencies (if needed)
!pip install transformers sentencepiece -q

# Copy the training script (upload it as a file first, or paste inline)
# Then run:
!python /kaggle/working/kaggle_cv_train.py
```

Or upload `kaggle_cv_train.py` as a **Utility Script** and run:
```python
!python /kaggle/usr/lib/kaggle_cv_train.py
```

### Adjust the input path

In `kaggle_cv_train.py`, change this line to match your dataset name:
```python
KAGGLE_INPUT = Path("/kaggle/input/plantbook-data")  # ← your dataset name
```

## Step 4: Download Results

When the kernel finishes:
1. Go to the notebook's **"Output"** tab
2. Download:
   - `metrics.jsonl` — all metrics
   - `cv_summary.json` — aggregate results
   - `checkpoints/` — model checkpoints (optional, large)

Or use the Kaggle API:
```bash
kaggle kernels output <kernel-slug> -p /path/to/download/
```

## Step 5: Import to Local MLflow

```bash
cd /path/to/PlantBook/fine-tuning
python scripts/import_kaggle_results.py /path/to/downloaded/output/
```

View at: http://localhost:5000 — experiment `plant-retrieval-cv`

## Expected Output Files

| File | Description |
|------|-------------|
| `metrics.jsonl` | One JSON object per line — all params and metrics |
| `cv_summary.json` | Aggregate mean/std across folds |
| `checkpoints/fold_N/` | Fine-tuned model for each fold |
| `model/` | Downloaded base model from HF |

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `articles.db not found` | Check `KAGGLE_INPUT` path matches your dataset name |
| No GPU | Settings → Accelerator → GPU T4 |
| Can't download model | Settings → Internet → On |
| Kernel timeout | Kaggle has ~12h limit; 5-fold CV takes ~1-1.5h on T4 |
| Out of memory | Reduce `BATCH_SIZE` from 16 to 8 |
