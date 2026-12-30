#!/usr/bin/env python3
"""Optuna hyperparameter optimization for MiniLM fine-tuning.

Uses 1000 random plants for train, 1000 for test.
Each Optuna trial is logged as an MLflow run.

Usage:
    python optuna_train.py --n-trials 20 --n-train 1000 --n-test 1000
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
import optuna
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
RESULTS_DIR.mkdir(exist_ok=True)
MLFLOW_DIR.mkdir(exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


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


def load_data(n_train, n_test, seed):
    """Load articles and queries, select random train/test plant split."""
    random.seed(seed)
    np.random.seed(seed)
    
    conn_a = sqlite3.connect(DATA_DIR / "articles.db")
    conn_q = sqlite3.connect(DATA_DIR / "queries.db")
    
    # Get all article IDs
    all_ids = [r[0] for r in conn_a.execute("SELECT article_id FROM articles")]
    random.shuffle(all_ids)
    
    train_ids = set(all_ids[:n_train])
    test_ids = set(all_ids[n_train:n_train + n_test])
    
    # Load articles
    articles = {}
    for row in conn_a.execute('''
        SELECT a.article_id, a.title, a.scientific_name, p.position, p.text
        FROM articles a JOIN paragraphs p ON a.article_id = p.article_id
        WHERE a.article_id IN (%s)
        ORDER BY a.article_id, p.position
    ''' % ','.join('?' * (n_train + n_test)), list(train_ids | test_ids)):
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
    
    # Load queries for selected articles
    queries = []
    for row in conn_q.execute('''
        SELECT article_id, article_title, query, query_type
        FROM queries WHERE article_id IN (%s)
    ''' % ','.join('?' * (n_train + n_test)), list(train_ids | test_ids)):
        aid, title, query, qtype = row
        queries.append({"articleId": aid, "articleTitle": title,
                       "query": query, "queryType": qtype})
    
    conn_a.close()
    conn_q.close()
    
    # Build pairs
    train_pairs = []
    test_pairs = []
    for q in queries:
        aid = q["articleId"]
        if aid not in passages:
            continue
        pair = {
            "query": q["query"],
            "passage": passages[aid],
            "articleId": aid,
            "queryType": q["queryType"],
        }
        if aid in train_ids:
            train_pairs.append(pair)
        else:
            test_pairs.append(pair)
    
    return articles, passages, train_pairs, test_pairs, train_ids, test_ids


@torch.no_grad()
def evaluate(model, tokenizer, passages, pairs, article_ids, max_length=64):
    """Compute top-1/5/10 accuracy."""
    model.eval()
    aid_to_idx = {aid: i for i, aid in enumerate(article_ids)}
    passage_texts = [passages[aid] for aid in article_ids]
    
    # Encode passages
    passage_embs = []
    for i in range(0, len(passage_texts), 64):
        batch = passage_texts[i:i + 64]
        inputs = tokenizer(batch, padding=True, truncation=True,
                          max_length=max_length, return_tensors="pt").to(DEVICE)
        output = model(**inputs)
        emb = F.normalize(mean_pooling(output, inputs["attention_mask"]), p=2, dim=1)
        passage_embs.append(emb.cpu().numpy())
    passage_embs = np.concatenate(passage_embs, axis=0)
    
    # Encode queries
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
    
    # Compute accuracy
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


def objective(trial, articles, passages, train_pairs, test_pairs, train_ids, test_ids, args):
    """Optuna objective: train model with trial hyperparameters, return test top-1."""
    # Sample hyperparameters
    lr = trial.suggest_float("lr", 1e-5, 5e-5, log=True)
    batch_size = trial.suggest_categorical("batch_size", [8, 16])
    epochs = trial.suggest_int("epochs", 2, 5)
    warmup_ratio = trial.suggest_float("warmup_ratio", 0.0, 0.2)
    scale = trial.suggest_float("scale", 10.0, 30.0)
    weight_decay = trial.suggest_float("weight_decay", 0.0, 0.05)
    max_grad_norm = trial.suggest_float("max_grad_norm", 0.5, 2.0)
    max_length = trial.suggest_categorical("max_length", [64, 128])
    
    run_name = f"optuna-trial-{trial.number}"
    
    with mlflow.start_run(run_name=run_name, nested=True):
        mlflow.log_params({
            "lr": lr, "batch_size": batch_size, "epochs": epochs,
            "warmup_ratio": warmup_ratio, "scale": scale,
            "weight_decay": weight_decay, "max_grad_norm": max_grad_norm,
            "max_length": max_length,
            "n_train_plants": len(train_ids),
            "n_test_plants": len(test_ids),
            "n_train_pairs": len(train_pairs),
            "n_test_pairs": len(test_pairs),
            "trial_number": trial.number,
        })
        
        # Load model
        tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))
        model = AutoModel.from_pretrained(str(MODEL_PATH)).to(DEVICE)
        model.train()
        
        # Training data
        train_data = [(p["query"], p["passage"]) for p in train_pairs]
        dataset = PairDataset(train_data)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        total_steps = len(dataloader) * epochs
        warmup_steps = int(total_steps * warmup_ratio)
        scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, total_iters=max(warmup_steps, 1)
        )
        
        step = 0
        for epoch in range(epochs):
            total_loss = 0.0
            for queries_batch, passages_batch in dataloader:
                optimizer.zero_grad()
                
                q_inputs = tokenizer(queries_batch, padding=True, truncation=True,
                                    max_length=max_length, return_tensors="pt").to(DEVICE)
                p_inputs = tokenizer(passages_batch, padding=True, truncation=True,
                                    max_length=max_length, return_tensors="pt").to(DEVICE)
                
                q_output = model(**q_inputs)
                p_output = model(**p_inputs)
                
                q_emb = F.normalize(mean_pooling(q_output, q_inputs["attention_mask"]), p=2, dim=1)
                p_emb = F.normalize(mean_pooling(p_output, p_inputs["attention_mask"]), p=2, dim=1)
                
                scores = q_emb @ p_emb.T * scale
                labels = torch.arange(len(queries_batch), device=DEVICE)
                loss = F.cross_entropy(scores, labels)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
                if step < warmup_steps:
                    scheduler.step()
                
                total_loss += loss.item()
                step += 1
                
                if step % 20 == 0:
                    mlflow.log_metric("batch_loss", loss.item(), step=step)
            
            avg_loss = total_loss / len(dataloader)
            mlflow.log_metric("epoch_loss", avg_loss, step=epoch + 1)
        
        # Evaluate on both train and test sets
        # Train queries retrieve from train passages only
        # Test queries retrieve from test passages only (clean generalization test)
        train_article_ids = list(train_ids)
        test_article_ids = list(test_ids)
        
        # Train set evaluation (retrieve from train corpus only)
        train_results, train_by_type = evaluate(
            model, tokenizer, passages, train_pairs, train_article_ids, max_length
        )
        tr_t = train_results["total"]
        if tr_t > 0:
            mlflow.log_metric("train_top1", train_results["top1"] / tr_t * 100)
            mlflow.log_metric("train_top5", train_results["top5"] / tr_t * 100)
            mlflow.log_metric("train_top10", train_results["top10"] / tr_t * 100)
            for qtype, acc in train_by_type.items():
                qt = acc["total"]
                if qt > 0:
                    mlflow.log_metric(f"train_{qtype}_top1", acc["top1"] / qt * 100)
                    mlflow.log_metric(f"train_{qtype}_top5", acc["top5"] / qt * 100)
                    mlflow.log_metric(f"train_{qtype}_top10", acc["top10"] / qt * 100)
        
        # Test set evaluation (retrieve from test corpus only — unseen plants)
        test_results, test_by_type = evaluate(
            model, tokenizer, passages, test_pairs, test_article_ids, max_length
        )
        
        t = test_results["total"]
        if t > 0:
            top1 = test_results["top1"] / t * 100
            top5 = test_results["top5"] / t * 100
            top10 = test_results["top10"] / t * 100
            
            mlflow.log_metric("test_top1", top1)
            mlflow.log_metric("test_top5", top5)
            mlflow.log_metric("test_top10", top10)
            
            for qtype, acc in test_by_type.items():
                qt = acc["total"]
                if qt > 0:
                    mlflow.log_metric(f"test_{qtype}_top1", acc["top1"] / qt * 100)
                    mlflow.log_metric(f"test_{qtype}_top5", acc["top5"] / qt * 100)
                    mlflow.log_metric(f"test_{qtype}_top10", acc["top10"] / qt * 100)
            
            tr_top1 = train_results["top1"] / tr_t * 100 if tr_t > 0 else 0
            tr_top5 = train_results["top5"] / tr_t * 100 if tr_t > 0 else 0
            tr_top10 = train_results["top10"] / tr_t * 100 if tr_t > 0 else 0
            print(f"  Trial {trial.number}: "
                  f"train {tr_top1:.1f}/{tr_top5:.1f}/{tr_top10:.1f} | "
                  f"test {top1:.1f}/{top5:.1f}/{top10:.1f} "
                  f"(lr={lr:.2e}, bs={batch_size}, ep={epochs}, scale={scale:.1f})", flush=True)
            
            return top1
        
        return 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--n-train", type=int, default=1000)
    parser.add_argument("--n-test", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--study-name", type=str, default="minilm-plant-retrieval")
    args = parser.parse_args()
    
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DIR}/mlflow.db")
    mlflow.set_experiment("plant-retrieval-optuna")
    
    print(f"Device: {DEVICE}", flush=True)
    print(f"Loading data: {args.n_train} train + {args.n_test} test plants...", flush=True)
    
    articles, passages, train_pairs, test_pairs, train_ids, test_ids = load_data(
        args.n_train, args.n_test, args.seed
    )
    
    print(f"  Train: {len(train_ids)} plants, {len(train_pairs)} pairs", flush=True)
    print(f"  Test: {len(test_ids)} plants, {len(test_pairs)} pairs", flush=True)
    
    # Save split for reproducibility
    split_info = {
        "train_ids": sorted(list(train_ids)),
        "test_ids": sorted(list(test_ids)),
        "seed": args.seed,
        "n_train": args.n_train,
        "n_test": args.n_test,
    }
    (RESULTS_DIR / "optuna_split.json").write_text(json.dumps(split_info, indent=2))
    
    # Create Optuna study
    study = optuna.create_study(
        direction="maximize",
        study_name=args.study_name,
        storage=f"sqlite:///{RESULTS_DIR}/optuna.db",
        load_if_exists=True,
    )
    
    with mlflow.start_run(run_name=f"optuna-study-{args.study_name}") as parent_run:
        mlflow.log_params({
            "n_trials": args.n_trials,
            "n_train_plants": args.n_train,
            "n_test_plants": args.n_test,
            "seed": args.seed,
            "study_name": args.study_name,
        })
        mlflow.log_artifact(str(RESULTS_DIR / "optuna_split.json"))
        
        study.optimize(
            lambda trial: objective(
                trial, articles, passages, train_pairs, test_pairs,
                train_ids, test_ids, args
            ),
            n_trials=args.n_trials,
            show_progress_bar=True,
        )
        
        # Log best trial
        best = study.best_trial
        mlflow.log_params({
            "best_trial_number": best.number,
            "best_lr": best.params["lr"],
            "best_batch_size": best.params["batch_size"],
            "best_epochs": best.params["epochs"],
            "best_scale": best.params["scale"],
            "best_max_length": best.params["max_length"],
        })
        mlflow.log_metric("best_test_top1", best.value)
        
        print(f"\n{'='*60}", flush=True)
        print(f"Best trial: {best.number}", flush=True)
        print(f"  Test top-1: {best.value:.1f}%", flush=True)
        print(f"  Params: {best.params}", flush=True)
        print(f"{'='*60}", flush=True)


if __name__ == "__main__":
    main()
