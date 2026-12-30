#!/usr/bin/env python3
"""Evaluate fine-tuned model: compute retrieval accuracy on train/test splits."""

import argparse
import json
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
DATA_DIR = ROOT / "data"
MLFLOW_DIR = ROOT / "mlruns"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)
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


def load_articles(db_path):
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    articles = {}
    for row in c.execute('''
        SELECT a.article_id, a.title, a.scientific_name, p.position, p.text
        FROM articles a JOIN paragraphs p ON a.article_id = p.article_id
        ORDER BY a.article_id, p.position
    '''):
        aid, title, sci, pos, text = row
        if aid not in articles:
            articles[aid] = {"articleId": aid, "title": title,
                            "scientificName": sci, "paragraphs": []}
        articles[aid]["paragraphs"].append(text)
    conn.close()
    passages = {}
    for aid, article in articles.items():
        passage = " ".join(article["paragraphs"][:2])
        words = passage.split()
        if len(words) > 80:
            passage = " ".join(words[:80])
        passages[aid] = passage
    return articles, passages


def load_split(split_path):
    with open(split_path) as f:
        return json.load(f)


def compute_accuracy(query_embs, passage_embs, query_meta, article_ids, top_k=10):
    similarities = query_embs @ passage_embs.T
    aid_to_idx = {aid: i for i, aid in enumerate(article_ids)}
    
    results = {"top1": 0, "top5": 0, "top10": 0, "total": 0}
    by_type = defaultdict(lambda: {"top1": 0, "top5": 0, "top10": 0, "total": 0})
    k = min(top_k, len(article_ids))
    
    for i, (true_aid, qtype) in enumerate(query_meta):
        if true_aid not in aid_to_idx:
            continue
        true_idx = aid_to_idx[true_aid]
        top_indices = np.argsort(similarities[i])[::-1][:k]
        
        results["total"] += 1
        by_type[qtype]["total"] += 1
        
        if true_idx in top_indices[:1]:
            results["top1"] += 1; by_type[qtype]["top1"] += 1
        if true_idx in top_indices[:5]:
            results["top5"] += 1; by_type[qtype]["top5"] += 1
        if true_idx in top_indices[:10]:
            results["top10"] += 1; by_type[qtype]["top10"] += 1
    
    def to_pct(d):
        t = d["total"]
        if t == 0:
            return {"top1": 0.0, "top5": 0.0, "top10": 0.0, "total": 0}
        return {"top1": d["top1"]/t*100, "top5": d["top5"]/t*100,
                "top10": d["top10"]/t*100, "total": t}
    
    return to_pct(results), {k: to_pct(v) for k, v in by_type.items()}


def evaluate(model_path, run_name, baseline=False):
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DIR}/mlflow.db")
    mlflow.set_experiment("plant-retrieval-finetuning")
    
    print(f"Device: {DEVICE}", flush=True)
    print(f"Model: {model_path}", flush=True)
    
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModel.from_pretrained(str(model_path)).to(DEVICE)
    model.eval()
    
    print("Loading articles...", flush=True)
    articles, passages = load_articles(DATA_DIR / "articles.db")
    article_ids = list(passages.keys())
    passage_texts = [passages[aid] for aid in article_ids]
    print(f"  {len(article_ids)} articles", flush=True)
    
    print("Encoding passages...", flush=True)
    passage_embs = encode_texts(model, tokenizer, passage_texts)
    print(f"  Shape: {passage_embs.shape}", flush=True)
    
    train_pairs = load_split(DATA_DIR / "train_split.json")
    test_pairs = load_split(DATA_DIR / "test_split.json")
    print(f"  Train: {len(train_pairs)}, Test: {len(test_pairs)}", flush=True)
    
    all_metrics = {}
    
    for split_name, pairs in [("train", train_pairs), ("test", test_pairs)]:
        print(f"\nEvaluating {split_name} set...", flush=True)
        query_texts = [p["query"] for p in pairs]
        query_meta = [(p["articleId"], p["queryType"]) for p in pairs]
        
        query_embs = encode_texts(model, tokenizer, query_texts)
        overall, by_type = compute_accuracy(query_embs, passage_embs, query_meta, article_ids)
        
        print(f"  Overall ({overall['total']}): top1={overall['top1']:.1f}% "
              f"top5={overall['top5']:.1f}% top10={overall['top10']:.1f}%", flush=True)
        for qtype, acc in sorted(by_type.items()):
            print(f"    {qtype} ({acc['total']}): top1={acc['top1']:.1f}% "
                  f"top5={acc['top5']:.1f}% top10={acc['top10']:.1f}%", flush=True)
        
        all_metrics[split_name] = {"overall": overall, "by_type": by_type}
    
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({
            "model_path": str(model_path),
            "baseline": baseline,
            "num_articles": len(article_ids),
            "num_train": len(train_pairs),
            "num_test": len(test_pairs),
            "device": DEVICE,
        })
        
        for split_name in ["train", "test"]:
            overall = all_metrics[split_name]["overall"]
            by_type = all_metrics[split_name]["by_type"]
            
            mlflow.log_metrics({
                f"{split_name}_top1": overall["top1"],
                f"{split_name}_top5": overall["top5"],
                f"{split_name}_top10": overall["top10"],
            })
            
            for qtype, acc in by_type.items():
                mlflow.log_metrics({
                    f"{split_name}_{qtype}_top1": acc["top1"],
                    f"{split_name}_{qtype}_top5": acc["top5"],
                    f"{split_name}_{qtype}_top10": acc["top10"],
                })
        
        results_file = RESULTS_DIR / f"eval_{run_name}.json"
        results_file.write_text(json.dumps(all_metrics, indent=2))
        mlflow.log_artifact(str(results_file))
        print(f"\nMLflow run: {run.info.run_id}", flush=True)
    
    return all_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    evaluate(args.model_path, args.run_name, args.baseline)
