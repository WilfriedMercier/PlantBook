#!/usr/bin/env python3
"""5-fold cross-validation on entire dataset with fixed hyperparameters.

Fixed hyperparameters (from Optuna studies):
    lr=3.6e-5, batch_size=16, epochs=5, scale=20.2, max_length=128
    hidden_dropout=0.05, attention_dropout=0.37
    warmup_ratio=0.1, weight_decay=0.01, max_grad_norm=1.0

Each fold: train on 4/5 of articles, test on 1/5.
Logs per-fold metrics + global mean/std to MLflow.

Usage:
    python cv_train.py --n-folds 5 --seed 42
"""

import argparse
import json
import random
import sqlite3
import time
from pathlib import Path
from collections import defaultdict

import mlflow
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
PR = ROOT.parent
MODEL_PATH = PR / "models/source-minilm"
DATA_DIR = ROOT / "data"
MLFLOW_DIR = ROOT / "mlruns"
RESULTS_DIR = ROOT / "results"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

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


def load_all_data(seed):
    """Load all articles and queries."""
    random.seed(seed)
    np.random.seed(seed)
    
    conn_a = sqlite3.connect(DATA_DIR / "articles.db")
    conn_q = sqlite3.connect(DATA_DIR / "queries.db")
    
    # Load all articles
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
    
    # Build passages
    passages = {}
    for aid, article in articles.items():
        passage = " ".join(article["paragraphs"][:2])
        words = passage.split()
        if len(words) > 80:
            passage = " ".join(words[:80])
        passages[aid] = passage
    
    # Load all queries
    queries = []
    for row in conn_q.execute('''
        SELECT article_id, article_title, query, query_type FROM queries
    '''):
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


def train_fold(fold_idx, train_ids, test_ids, passages, queries, args):
    """Train and evaluate one fold."""
    print(f"\n{'='*60}", flush=True)
    print(f"FOLD {fold_idx + 1}/{args.n_folds}", flush=True)
    print(f"  Train: {len(train_ids)} plants", flush=True)
    print(f"  Test: {len(test_ids)} plants", flush=True)
    
    # Build pairs for this fold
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
    
    print(f"  Train pairs: {len(train_pairs)}", flush=True)
    print(f"  Test pairs: {len(test_pairs)}", flush=True)
    
    with mlflow.start_run(run_name=f"fold-{fold_idx + 1}", nested=True):
        mlflow.log_params({
            "fold": fold_idx + 1,
            "n_train_plants": len(train_ids),
            "n_test_plants": len(test_ids),
            "n_train_pairs": len(train_pairs),
            "n_test_pairs": len(test_pairs),
            "lr": LR, "batch_size": BATCH_SIZE, "epochs": EPOCHS,
            "scale": SCALE, "max_length": MAX_LENGTH,
            "hidden_dropout": HIDDEN_DROPOUT,
            "attention_dropout": ATTENTION_DROPOUT,
            "warmup_ratio": WARMUP_RATIO,
            "weight_decay": WEIGHT_DECAY,
            "max_grad_norm": MAX_GRAD_NORM,
        })
        
        # Load model with custom dropout
        tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))
        model = AutoModel.from_pretrained(str(MODEL_PATH))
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
            mlflow.log_metric("epoch_loss", avg_loss, step=epoch + 1)
            print(f"  Epoch {epoch+1}/{EPOCHS}: loss={avg_loss:.4f} ({epoch_time:.0f}s)", flush=True)
        
        fold_train_time = time.time() - fold_start
        mlflow.log_metric("train_time_seconds", fold_train_time)
        
        # Evaluate train set
        print("  Evaluating train...", flush=True)
        train_results, train_by_type = evaluate(
            model, tokenizer, passages, train_pairs, list(train_ids), MAX_LENGTH
        )
        
        # Evaluate test set
        print("  Evaluating test...", flush=True)
        test_results, test_by_type = evaluate(
            model, tokenizer, passages, test_pairs, list(test_ids), MAX_LENGTH
        )
        
        # Log metrics
        for split_name, results, by_type in [
            ("train", train_results, train_by_type),
            ("test", test_results, test_by_type),
        ]:
            t = results["total"]
            if t > 0:
                mlflow.log_metric(f"{split_name}_top1", results["top1"] / t * 100)
                mlflow.log_metric(f"{split_name}_top5", results["top5"] / t * 100)
                mlflow.log_metric(f"{split_name}_top10", results["top10"] / t * 100)
                for qtype, acc in by_type.items():
                    qt = acc["total"]
                    if qt > 0:
                        mlflow.log_metric(f"{split_name}_{qtype}_top1", acc["top1"] / qt * 100)
                        mlflow.log_metric(f"{split_name}_{qtype}_top5", acc["top5"] / qt * 100)
                        mlflow.log_metric(f"{split_name}_{qtype}_top10", acc["top10"] / qt * 100)
        
        # Print summary
        tr_t = train_results["total"]
        te_t = test_results["total"]
        print(f"\n  Train: top1={train_results['top1']/tr_t*100:.1f}% "
              f"top5={train_results['top5']/tr_t*100:.1f}%", flush=True)
        print(f"  Test:  top1={test_results['top1']/te_t*100:.1f}% "
              f"top5={test_results['top5']/te_t*100:.1f}% "
              f"top10={test_results['top10']/te_t*100:.1f}%", flush=True)
        for qtype in sorted(test_by_type.keys()):
            acc = test_by_type[qtype]
            qt = acc["total"]
            if qt > 0:
                print(f"    {qtype}: top1={acc['top1']/qt*100:.1f}%", flush=True)
        
        # Return metrics for aggregation
        return {
            "train_top1": train_results["top1"] / tr_t * 100 if tr_t > 0 else 0,
            "train_top5": train_results["top5"] / tr_t * 100 if tr_t > 0 else 0,
            "train_top10": train_results["top10"] / tr_t * 100 if tr_t > 0 else 0,
            "test_top1": test_results["top1"] / te_t * 100 if te_t > 0 else 0,
            "test_top5": test_results["top5"] / te_t * 100 if te_t > 0 else 0,
            "test_top10": test_results["top10"] / te_t * 100 if te_t > 0 else 0,
            "test_description_top1": test_by_type.get("description", {}).get("top1", 0) / max(test_by_type.get("description", {}).get("total", 1), 1) * 100,
            "test_scientific_name_top1": test_by_type.get("scientific_name", {}).get("top1", 0) / max(test_by_type.get("scientific_name", {}).get("total", 1), 1) * 100,
            "test_common_name_top1": test_by_type.get("common_name", {}).get("top1", 0) / max(test_by_type.get("common_name", {}).get("total", 1), 1) * 100,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DIR}/mlflow.db")
    mlflow.set_experiment("plant-retrieval-cv")
    
    print(f"Device: {DEVICE}", flush=True)
    print(f"Loading entire dataset...", flush=True)
    
    articles, passages, queries = load_all_data(args.seed)
    all_ids = list(articles.keys())
    print(f"  {len(all_ids)} articles, {len(queries)} queries", flush=True)
    
    # Shuffle and split into folds
    random.seed(args.seed)
    random.shuffle(all_ids)
    fold_size = len(all_ids) // args.n_folds
    
    folds = []
    for i in range(args.n_folds):
        start = i * fold_size
        end = start + fold_size if i < args.n_folds - 1 else len(all_ids)
        folds.append(set(all_ids[start:end]))
    
    print(f"  {args.n_folds} folds of ~{fold_size} articles each", flush=True)
    
    # Save fold assignments
    fold_info = {
        "seed": args.seed,
        "n_folds": args.n_folds,
        "folds": [sorted(list(f)) for f in folds],
    }
    (RESULTS_DIR / "cv_folds.json").write_text(json.dumps(fold_info, indent=2))
    
    all_metrics = []
    
    with mlflow.start_run(run_name=f"cv-{args.n_folds}fold-seed{args.seed}") as parent_run:
        mlflow.log_params({
            "n_folds": args.n_folds,
            "seed": args.seed,
            "total_articles": len(all_ids),
            "total_queries": len(queries),
            "lr": LR, "batch_size": BATCH_SIZE, "epochs": EPOCHS,
            "scale": SCALE, "max_length": MAX_LENGTH,
            "hidden_dropout": HIDDEN_DROPOUT,
            "attention_dropout": ATTENTION_DROPOUT,
            "warmup_ratio": WARMUP_RATIO,
            "weight_decay": WEIGHT_DECAY,
            "max_grad_norm": MAX_GRAD_NORM,
        })
        mlflow.log_artifact(str(RESULTS_DIR / "cv_folds.json"))
        
        cv_start = time.time()
        
        for fold_idx in range(args.n_folds):
            test_ids = folds[fold_idx]
            train_ids = set()
            for j in range(args.n_folds):
                if j != fold_idx:
                    train_ids |= folds[j]
            
            metrics = train_fold(fold_idx, train_ids, test_ids, passages, queries, args)
            all_metrics.append(metrics)
        
        cv_total_time = time.time() - cv_start
        
        # Aggregate metrics
        print(f"\n{'='*60}", flush=True)
        print("CROSS-VALIDATION SUMMARY", flush=True)
        print(f"{'='*60}", flush=True)
        
        metric_keys = ["train_top1", "train_top5", "train_top10",
                      "test_top1", "test_top5", "test_top10",
                      "test_description_top1", "test_scientific_name_top1",
                      "test_common_name_top1"]
        
        for key in metric_keys:
            values = [m[key] for m in all_metrics]
            mean_val = np.mean(values)
            std_val = np.std(values)
            mlflow.log_metric(f"cv_{key}_mean", mean_val)
            mlflow.log_metric(f"cv_{key}_std", std_val)
            print(f"  {key:30s}: {mean_val:.1f}% ± {std_val:.1f}%", flush=True)
        
        mlflow.log_metric("cv_total_time_seconds", cv_total_time)
        print(f"\n  Total CV time: {cv_total_time/60:.1f} minutes", flush=True)
        print(f"  MLflow run: {parent_run.info.run_id}", flush=True)


if __name__ == "__main__":
    main()
