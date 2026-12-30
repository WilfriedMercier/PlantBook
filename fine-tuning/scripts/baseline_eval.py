#!/usr/bin/env python3
"""Baseline evaluation: unfine-tuned model on the same 1000/1000 split as Optuna.

Usage:
    python baseline_eval.py --seed 42 --n-train 1000 --n-test 1000
"""

import argparse
import json
import random
import sqlite3
from pathlib import Path
from collections import defaultdict

import mlflow
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
PR = ROOT.parent
MODEL_PATH = PR / "models/source-minilm"
DATA_DIR = ROOT / "data"
MLFLOW_DIR = ROOT / "mlruns"
RESULTS_DIR = ROOT / "results"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(
        input_mask_expanded.sum(1), min=1e-9
    )


@torch.no_grad()
def encode_texts(model, tokenizer, texts, batch_size=64, max_length=128):
    all_embs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        inputs = tokenizer(batch, padding=True, truncation=True,
                          max_length=max_length, return_tensors="pt").to(DEVICE)
        output = model(**inputs)
        emb = mean_pooling(output, inputs["attention_mask"])
        emb = F.normalize(emb, p=2, dim=1)
        all_embs.append(emb.cpu().numpy())
    return np.concatenate(all_embs, axis=0)


def load_split_data(n_train, n_test, seed):
    """Load the exact same split as Optuna (same seed = same plants)."""
    random.seed(seed)
    np.random.seed(seed)
    
    conn_a = sqlite3.connect(DATA_DIR / "articles.db")
    conn_q = sqlite3.connect(DATA_DIR / "queries.db")
    
    all_ids = [r[0] for r in conn_a.execute("SELECT article_id FROM articles")]
    random.shuffle(all_ids)
    
    train_ids = set(all_ids[:n_train])
    test_ids = set(all_ids[n_train:n_train + n_test])
    
    # Load articles
    articles = {}
    all_selected = list(train_ids | test_ids)
    for row in conn_a.execute('''
        SELECT a.article_id, a.title, a.scientific_name, p.position, p.text
        FROM articles a JOIN paragraphs p ON a.article_id = p.article_id
        WHERE a.article_id IN (%s)
        ORDER BY a.article_id, p.position
    ''' % ','.join('?' * len(all_selected)), all_selected):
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
    
    # Load queries
    queries = []
    for row in conn_q.execute('''
        SELECT article_id, article_title, query, query_type
        FROM queries WHERE article_id IN (%s)
    ''' % ','.join('?' * len(all_selected)), all_selected):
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
        pair = {"query": q["query"], "passage": passages[aid],
                "articleId": aid, "queryType": q["queryType"]}
        if aid in train_ids:
            train_pairs.append(pair)
        else:
            test_pairs.append(pair)
    
    return passages, train_pairs, test_pairs, train_ids, test_ids


@torch.no_grad()
def evaluate(model, tokenizer, passages, pairs, article_ids, max_length=128):
    """Compute top-1/5/10 accuracy with per-category breakdown."""
    model.eval()
    aid_to_idx = {aid: i for i, aid in enumerate(article_ids)}
    passage_texts = [passages[aid] for aid in article_ids]
    
    passage_embs = encode_texts(model, tokenizer, passage_texts, max_length=max_length)
    query_texts = [p["query"] for p in pairs]
    query_embs = encode_texts(model, tokenizer, query_texts, max_length=max_length)
    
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
    
    return results, by_type


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-train", type=int, default=1000)
    parser.add_argument("--n-test", type=int, default=1000)
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args()
    
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DIR}/mlflow.db")
    mlflow.set_experiment("plant-retrieval-baseline")
    
    print(f"Device: {DEVICE}", flush=True)
    print(f"Loading data (seed={args.seed})...", flush=True)
    
    passages, train_pairs, test_pairs, train_ids, test_ids = load_split_data(
        args.n_train, args.n_test, args.seed
    )
    print(f"  Train: {len(train_ids)} plants, {len(train_pairs)} pairs", flush=True)
    print(f"  Test: {len(test_ids)} plants, {len(test_pairs)} pairs", flush=True)
    
    print(f"Loading baseline model: {MODEL_PATH}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))
    model = AutoModel.from_pretrained(str(MODEL_PATH)).to(DEVICE)
    model.eval()
    
    with mlflow.start_run(run_name=f"baseline-seed{args.seed}") as run:
        mlflow.log_params({
            "model": "paraphrase-multilingual-MiniLM-L12-v2",
            "fine_tuned": False,
            "seed": args.seed,
            "n_train_plants": len(train_ids),
            "n_test_plants": len(test_ids),
            "n_train_pairs": len(train_pairs),
            "n_test_pairs": len(test_pairs),
            "max_length": args.max_length,
        })
        
        # Evaluate train set (retrieve from train corpus only)
        print("Evaluating train set...", flush=True)
        train_results, train_by_type = evaluate(
            model, tokenizer, passages, train_pairs, list(train_ids), args.max_length
        )
        
        # Evaluate test set (retrieve from test corpus only)
        print("Evaluating test set...", flush=True)
        test_results, test_by_type = evaluate(
            model, tokenizer, passages, test_pairs, list(test_ids), args.max_length
        )
        
        # Log overall metrics
        for split_name, results in [("train", train_results), ("test", test_results)]:
            t = results["total"]
            if t > 0:
                mlflow.log_metric(f"{split_name}_top1", results["top1"] / t * 100)
                mlflow.log_metric(f"{split_name}_top5", results["top5"] / t * 100)
                mlflow.log_metric(f"{split_name}_top10", results["top10"] / t * 100)
        
        # Log per-category metrics
        for split_name, by_type in [("train", train_by_type), ("test", test_by_type)]:
            for qtype, acc in by_type.items():
                qt = acc["total"]
                if qt > 0:
                    mlflow.log_metric(f"{split_name}_{qtype}_top1", acc["top1"] / qt * 100)
                    mlflow.log_metric(f"{split_name}_{qtype}_top5", acc["top5"] / qt * 100)
                    mlflow.log_metric(f"{split_name}_{qtype}_top10", acc["top10"] / qt * 100)
        
        # Print results
        print("\n" + "=" * 70, flush=True)
        print("BASELINE RESULTS (unfine-tuned model)", flush=True)
        print("=" * 70, flush=True)
        
        for split_name, results, by_type in [
            ("TRAIN", train_results, train_by_type),
            ("TEST", test_results, test_by_type),
        ]:
            t = results["total"]
            print(f"\n{split_name} ({t} pairs):", flush=True)
            print(f"  Overall: top1={results['top1']/t*100:.1f}% "
                  f"top5={results['top5']/t*100:.1f}% "
                  f"top10={results['top10']/t*100:.1f}%", flush=True)
            for qtype in sorted(by_type.keys()):
                acc = by_type[qtype]
                qt = acc["total"]
                if qt > 0:
                    print(f"  {qtype:20s} ({qt:5d}): top1={acc['top1']/qt*100:.1f}% "
                          f"top5={acc['top5']/qt*100:.1f}% "
                          f"top10={acc['top10']/qt*100:.1f}%", flush=True)
        
        print(f"\nMLflow run: {run.info.run_id}", flush=True)


if __name__ == "__main__":
    main()
