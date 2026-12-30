#!/usr/bin/env python3
"""
5-fold CV training script for Kaggle.

Setup:
1. Create a Kaggle Dataset with: articles.db, queries.db
2. Attach it to your notebook (input will be at /kaggle/input/<dataset-name>/)
3. Enable Internet in notebook settings (for downloading model from HF)
4. Enable GPU (T4)
5. Run this script

Output (download after kernel completes):
- /kaggle/working/metrics.jsonl  — all metrics
- /kaggle/working/checkpoints/   — model checkpoints per fold
- /kaggle/working/cv_summary.json — aggregate results

Then run local import: python scripts/import_kaggle_results.py <downloaded_folder>
"""

import json
import os
import random
import sqlite3
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

# ============================================================
# CONFIGURATION — adjust paths for your Kaggle dataset
# ============================================================

# Kaggle input path — change to match your dataset name
KAGGLE_INPUT = Path("/kaggle/input/plantbook-data")
DATA_DIR = KAGGLE_INPUT
OUTPUT_DIR = Path("/kaggle/working")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Model — downloaded from HuggingFace (requires Internet enabled)
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LOCAL_MODEL_PATH = Path("/kaggle/working/model")

# Fixed hyperparameters
LR = 3.6e-5
BATCH_SIZE = 16
EPOCHS = 5
SCALE = 20.2
MAX_LENGTH = 128
HIDDEN_DROPOUT = 0.05
ATTENTION_DROPOUT = 0.37
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0

N_FOLDS = 5
SEED = 42

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

METRICS_FILE = OUTPUT_DIR / "metrics.jsonl"

# ============================================================
# METRICS LOGGING
# ============================================================

def log_entry(entry):
    """Append a metric entry to the JSONL output file."""
    entry["timestamp"] = time.time()
    with open(METRICS_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")

def log_metric(fold, key, value, step=None):
    entry = {"type": "metric", "fold": fold, "key": key, "value": value}
    if step is not None:
        entry["step"] = step
    log_entry(entry)

def log_param(fold, key, value):
    log_entry({"type": "param", "fold": fold, "key": key, "value": value})

# ============================================================
# MODEL & DATA
# ============================================================

def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(
        input_mask_expanded.sum(1), min=1e-9
    )


class PairDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs
    def __len__(self):
        return len(self.pairs)
    def __getitem__(self, idx):
        return self.pairs[idx]


def download_model():
    """Download model from HuggingFace and save locally."""
    if LOCAL_MODEL_PATH.exists():
        print(f"Model already at {LOCAL_MODEL_PATH}")
        return LOCAL_MODEL_PATH
    
    print(f"Downloading model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    LOCAL_MODEL_PATH.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(LOCAL_MODEL_PATH))
    tokenizer.save_pretrained(str(LOCAL_MODEL_PATH))
    print(f"Model saved to {LOCAL_MODEL_PATH}")
    return LOCAL_MODEL_PATH


def load_all_data(seed):
    """Load all articles and queries from SQLite databases."""
    random.seed(seed)
    np.random.seed(seed)
    
    conn_a = sqlite3.connect(DATA_DIR / "articles.db")
    conn_q = sqlite3.connect(DATA_DIR / "queries.db")
    
    articles = {}
    for row in conn_a.execute('''
        SELECT a.article_id, a.title, a.scientific_name, p.position, p.text
        FROM articles a JOIN paragraphs p ON a.article_id = p.article_id
        ORDER BY a.article_id, p.position
    '''):
        aid, title, sci, pos, text = row
        if aid not in articles:
            articles[aid] = {"articleId": aid, "title": title,
                            "scientificName": sci, "paragraphs": []}
        articles[aid]["paragraphs"].append(text)
    
    passages = {}
    for aid, article in articles.items():
        passage = " ".join(article["paragraphs"][:2])
        words = passage.split()
        if len(words) > 80:
            passage = " ".join(words[:80])
        passages[aid] = passage
    
    queries = []
    for row in conn_q.execute('SELECT article_id, article_title, query, query_type FROM queries'):
        aid, title, query, qtype = row
        queries.append({"articleId": aid, "articleTitle": title,
                       "query": query, "queryType": qtype})
    
    conn_a.close()
    conn_q.close()
    return articles, passages, queries


@torch.no_grad()
def evaluate(model, tokenizer, passages, pairs, article_ids, max_length=128):
    """Compute top-1/5/10 accuracy with per-category breakdown."""
    model.eval()
    aid_to_idx = {aid: i for i, aid in enumerate(article_ids)}
    passage_texts = [passages[aid] for aid in article_ids]
    
    passage_embs = []
    for i in range(0, len(passage_texts), 64):
        batch = passage_texts[i:i + 64]
        inputs = tokenizer(batch, padding=True, truncation=True,
                          max_length=max_length, return_tensors="pt").to(DEVICE)
        output = model(**inputs)
        emb = F.normalize(mean_pooling(output, inputs["attention_mask"]), p=2, dim=1)
        passage_embs.append(emb.cpu().numpy())
    passage_embs = np.concatenate(passage_embs, axis=0)
    
    query_texts = [p["query"] for p in pairs]
    query_embs = []
    for i in range(0, len(query_texts), 64):
        batch = query_texts[i:i + 64]
        inputs = tokenizer(batch, padding=True, truncation=True,
                          max_length=max_length, return_tensors="pt").to(DEVICE)
        output = model(**inputs)
        emb = F.normalize(mean_pooling(output, inputs["attention_mask"]), p=2, dim=1)
        query_embs.append(emb.cpu().numpy())
    query_embs = np.concatenate(query_embs, axis=0)
    
    similarities = query_embs @ passage_embs.T
    results = {"top1": 0, "top5": 0, "top10": 0, "total": 0}
    by_type = defaultdict(lambda: {"top1": 0, "top5": 0, "top10": 0, "total": 0})
    
    for i, p in enumerate(pairs):
        true_aid = p["articleId"]
        if true_aid not in aid_to_idx:
            continue
        true_idx = aid_to_idx[true_aid]
        top_indices = np.argsort(similarities[i])[::-1][:10]
        qtype = p["queryType"]
        
        results["total"] += 1
        by_type[qtype]["total"] += 1
        if true_idx in top_indices[:1]:
            results["top1"] += 1; by_type[qtype]["top1"] += 1
        if true_idx in top_indices[:5]:
            results["top5"] += 1; by_type[qtype]["top5"] += 1
        if true_idx in top_indices[:10]:
            results["top10"] += 1; by_type[qtype]["top10"] += 1
    
    model.train()
    return results, by_type


def train_fold(fold_idx, train_ids, test_ids, passages, queries, model_path):
    """Train and evaluate one fold."""
    print(f"\n{'='*60}", flush=True)
    print(f"FOLD {fold_idx + 1}/{N_FOLDS}", flush=True)
    
    train_pairs = []
    test_pairs = []
    for q in queries:
        aid = q["articleId"]
        if aid not in passages:
            continue
        pair = {"query": q["query"], "passage": passages[aid],
                "articleId": aid, "queryType": q["queryType"]}
        if aid in train_ids:
            train_pairs.append(pair)
        elif aid in test_ids:
            test_pairs.append(pair)
    
    print(f"  Train: {len(train_ids)} plants, {len(train_pairs)} pairs", flush=True)
    print(f"  Test: {len(test_ids)} plants, {len(test_pairs)} pairs", flush=True)
    
    log_param(fold_idx + 1, "n_train_plants", len(train_ids))
    log_param(fold_idx + 1, "n_test_plants", len(test_ids))
    log_param(fold_idx + 1, "n_train_pairs", len(train_pairs))
    log_param(fold_idx + 1, "n_test_pairs", len(test_pairs))
    
    # Load model
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModel.from_pretrained(str(model_path))
    model.config.hidden_dropout_prob = HIDDEN_DROPOUT
    model.config.attention_probs_dropout_prob = ATTENTION_DROPOUT
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = HIDDEN_DROPOUT
    model = model.to(DEVICE)
    model.train()
    
    # Training
    train_data = [(p["query"], p["passage"]) for p in train_pairs]
    dataset = PairDataset(train_data)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = len(dataloader) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, total_iters=max(warmup_steps, 1)
    )
    
    step = 0
    fold_start = time.time()
    
    for epoch in range(EPOCHS):
        total_loss = 0.0
        epoch_start = time.time()
        
        for queries_batch, passages_batch in dataloader:
            optimizer.zero_grad()
            
            q_inputs = tokenizer(queries_batch, padding=True, truncation=True,
                                max_length=MAX_LENGTH, return_tensors="pt").to(DEVICE)
            p_inputs = tokenizer(passages_batch, padding=True, truncation=True,
                                max_length=MAX_LENGTH, return_tensors="pt").to(DEVICE)
            
            q_output = model(**q_inputs)
            p_output = model(**p_inputs)
            
            q_emb = F.normalize(mean_pooling(q_output, q_inputs["attention_mask"]), p=2, dim=1)
            p_emb = F.normalize(mean_pooling(p_output, p_inputs["attention_mask"]), p=2, dim=1)
            
            scores = q_emb @ p_emb.T * SCALE
            labels = torch.arange(len(queries_batch), device=DEVICE)
            loss = F.cross_entropy(scores, labels)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()
            if step < warmup_steps:
                scheduler.step()
            
            total_loss += loss.item()
            step += 1
        
        avg_loss = total_loss / len(dataloader)
        epoch_time = time.time() - epoch_start
        
        log_metric(fold_idx + 1, "epoch_loss", avg_loss, step=epoch + 1)
        log_metric(fold_idx + 1, "epoch_time_seconds", epoch_time, step=epoch + 1)
        
        print(f"  Epoch {epoch+1}/{EPOCHS}: loss={avg_loss:.4f} ({epoch_time:.0f}s)", flush=True)
    
    fold_train_time = time.time() - fold_start
    log_metric(fold_idx + 1, "train_time_seconds", fold_train_time)
    
    # Evaluate
    print("  Evaluating train...", flush=True)
    train_results, train_by_type = evaluate(
        model, tokenizer, passages, train_pairs, list(train_ids), MAX_LENGTH
    )
    
    print("  Evaluating test...", flush=True)
    test_results, test_by_type = evaluate(
        model, tokenizer, passages, test_pairs, list(test_ids), MAX_LENGTH
    )
    
    # Log evaluation metrics
    for split_name, results, by_type in [
        ("train", train_results, train_by_type),
        ("test", test_results, test_by_type),
    ]:
        t = results["total"]
        if t > 0:
            log_metric(fold_idx + 1, f"{split_name}_top1", results["top1"] / t * 100)
            log_metric(fold_idx + 1, f"{split_name}_top5", results["top5"] / t * 100)
            log_metric(fold_idx + 1, f"{split_name}_top10", results["top10"] / t * 100)
            for qtype, acc in by_type.items():
                qt = acc["total"]
                if qt > 0:
                    log_metric(fold_idx + 1, f"{split_name}_{qtype}_top1", acc["top1"] / qt * 100)
                    log_metric(fold_idx + 1, f"{split_name}_{qtype}_top5", acc["top5"] / qt * 100)
                    log_metric(fold_idx + 1, f"{split_name}_{qtype}_top10", acc["top10"] / qt * 100)
    
    # Print summary
    tr_t = train_results["total"]
    te_t = test_results["total"]
    print(f"\n  Train: top1={train_results['top1']/tr_t*100:.1f}% "
          f"top5={train_results['top5']/tr_t*100:.1f}%", flush=True)
    print(f"  Test:  top1={test_results['top1']/te_t*100:.1f}% "
          f"top5={test_results['top5']/te_t*100:.1f}% "
          f"top10={test_results['top10']/te_t*100:.1f}%", flush=True)
    
    # Save checkpoint
    ckpt_dir = OUTPUT_DIR / "checkpoints" / f"fold_{fold_idx + 1}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    tokenizer.save_pretrained(str(ckpt_dir))
    
    return {
        "test_top1": test_results["top1"] / te_t * 100 if te_t > 0 else 0,
        "test_top5": test_results["top5"] / te_t * 100 if te_t > 0 else 0,
        "test_top10": test_results["top10"] / te_t * 100 if te_t > 0 else 0,
        "test_description_top1": test_by_type.get("description", {}).get("top1", 0) / max(test_by_type.get("description", {}).get("total", 1), 1) * 100,
        "test_scientific_name_top1": test_by_type.get("scientific_name", {}).get("top1", 0) / max(test_by_type.get("scientific_name", {}).get("total", 1), 1) * 100,
        "test_common_name_top1": test_by_type.get("common_name", {}).get("top1", 0) / max(test_by_type.get("common_name", {}).get("total", 1), 1) * 100,
    }


def main():
    print(f"Device: {DEVICE}", flush=True)
    if DEVICE == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB", flush=True)
    
    log_param(0, "device", DEVICE)
    log_param(0, "n_folds", N_FOLDS)
    log_param(0, "seed", SEED)
    log_param(0, "lr", LR)
    log_param(0, "batch_size", BATCH_SIZE)
    log_param(0, "epochs", EPOCHS)
    log_param(0, "hidden_dropout", HIDDEN_DROPOUT)
    log_param(0, "attention_dropout", ATTENTION_DROPOUT)
    
    # Download model from HF
    model_path = download_model()
    
    print("Loading dataset...", flush=True)
    articles, passages, queries = load_all_data(SEED)
    all_ids = list(articles.keys())
    print(f"  {len(all_ids)} articles, {len(queries)} queries", flush=True)
    
    log_param(0, "total_articles", len(all_ids))
    log_param(0, "total_queries", len(queries))
    
    # Shuffle and split into folds
    random.seed(SEED)
    random.shuffle(all_ids)
    fold_size = len(all_ids) // N_FOLDS
    
    folds = []
    for i in range(N_FOLDS):
        start = i * fold_size
        end = start + fold_size if i < N_FOLDS - 1 else len(all_ids)
        folds.append(set(all_ids[start:end]))
    
    print(f"  {N_FOLDS} folds of ~{fold_size} articles each", flush=True)
    
    all_metrics = []
    cv_start = time.time()
    
    for fold_idx in range(N_FOLDS):
        test_ids = folds[fold_idx]
        train_ids = set()
        for j in range(N_FOLDS):
            if j != fold_idx:
                train_ids |= folds[j]
        
        metrics = train_fold(fold_idx, train_ids, test_ids, passages, queries, model_path)
        all_metrics.append(metrics)
    
    cv_total_time = time.time() - cv_start
    
    # Aggregate and save summary
    summary = {"cv_total_time_seconds": cv_total_time, "folds": all_metrics}
    for key in ["test_top1", "test_top5", "test_top10", "test_description_top1",
                "test_scientific_name_top1", "test_common_name_top1"]:
        values = [m[key] for m in all_metrics]
        summary[f"cv_{key}_mean"] = float(np.mean(values))
        summary[f"cv_{key}_std"] = float(np.std(values))
        log_metric(0, f"cv_{key}_mean", np.mean(values))
        log_metric(0, f"cv_{key}_std", np.std(values))
    
    log_metric(0, "cv_total_time_seconds", cv_total_time)
    log_metric(0, "cv_status", "completed")
    
    with open(OUTPUT_DIR / "cv_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n{'='*60}", flush=True)
    print("CROSS-VALIDATION SUMMARY", flush=True)
    print(f"{'='*60}", flush=True)
    for key in ["test_top1", "test_top5", "test_top10", "test_description_top1"]:
        print(f"  {key:30s}: {summary[f'cv_{key}_mean']:.1f}% ± {summary[f'cv_{key}_std']:.1f}%", flush=True)
    print(f"\n  Total time: {cv_total_time/60:.1f} minutes", flush=True)
    print(f"  Results saved to {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
