#!/usr/bin/env python3
"""Fine-tune paraphrase-multilingual-MiniLM-L12-v2 for plant retrieval.

Manual training loop with Multiple Negatives Ranking Loss.
Run with conda Python (has CUDA support).

Usage:
    python train.py --epochs 5 --batch-size 32 --lr 2e-5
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
OUTPUT_DIR = ROOT / "models"
MLFLOW_DIR = ROOT / "mlruns"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(
        input_mask_expanded.sum(1), min=1e-9
    )


class QueryPassageDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]


def load_articles_from_db(db_path):
    """Load articles with paragraphs from SQLite."""
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    articles = {}
    for row in c.execute('''
        SELECT a.article_id, a.title, a.scientific_name, p.position, p.text
        FROM articles a
        JOIN paragraphs p ON a.article_id = p.article_id
        ORDER BY a.article_id, p.position
    '''):
        aid, title, sci, pos, text = row
        if aid not in articles:
            articles[aid] = {
                "articleId": aid,
                "title": title,
                "scientificName": sci,
                "paragraphs": [],
            }
        articles[aid]["paragraphs"].append(text)
    conn.close()
    return articles


def load_queries_from_db(db_path):
    """Load queries from SQLite."""
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    queries = []
    for row in c.execute('''
        SELECT article_id, article_title, query, query_type
        FROM queries
    '''):
        aid, title, query, qtype = row
        queries.append({
            "articleId": aid,
            "articleTitle": title,
            "query": query,
            "queryType": qtype,
        })
    conn.close()
    return queries


def build_training_pairs(articles, queries, max_passage_words=80):
    """Build (query, passage) pairs from queries and articles."""
    pairs = []
    for q in queries:
        aid = q["articleId"]
        if aid not in articles:
            continue
        article = articles[aid]
        passage = " ".join(article["paragraphs"][:2])
        words = passage.split()
        if len(words) > max_passage_words:
            passage = " ".join(words[:max_passage_words])
        pairs.append({
            "query": q["query"],
            "passage": passage,
            "articleId": aid,
            "queryType": q["queryType"],
        })
    return pairs


@torch.no_grad()
def quick_evaluate(model, tokenizer, articles, passages, train_pairs, test_pairs, epoch):
    """Compute retrieval accuracy on train/test splits and log to MLflow."""
    model.eval()
    article_ids = list(passages.keys())
    aid_to_idx = {aid: i for i, aid in enumerate(article_ids)}
    passage_texts = [passages[aid] for aid in article_ids]

    # Encode passages
    passage_embs = []
    for i in range(0, len(passage_texts), 64):
        batch = passage_texts[i:i + 64]
        inputs = tokenizer(batch, padding=True, truncation=True,
                          max_length=64, return_tensors="pt").to(DEVICE)
        output = model(**inputs)
        emb = F.normalize(mean_pooling(output, inputs["attention_mask"]), p=2, dim=1)
        passage_embs.append(emb.cpu().numpy())
    passage_embs = np.concatenate(passage_embs, axis=0)

    for split_name, pairs in [("train", train_pairs), ("test", test_pairs)]:
        query_texts = [p["query"] for p in pairs]
        query_meta = [(p["articleId"], p["queryType"]) for p in pairs]

        query_embs = []
        for i in range(0, len(query_texts), 64):
            batch = query_texts[i:i + 64]
            inputs = tokenizer(batch, padding=True, truncation=True,
                              max_length=64, return_tensors="pt").to(DEVICE)
            output = model(**inputs)
            emb = F.normalize(mean_pooling(output, inputs["attention_mask"]), p=2, dim=1)
            query_embs.append(emb.cpu().numpy())
        query_embs = np.concatenate(query_embs, axis=0)

        similarities = query_embs @ passage_embs.T
        results = {"top1": 0, "top5": 0, "top10": 0, "total": 0}
        by_type = defaultdict(lambda: {"top1": 0, "top5": 0, "top10": 0, "total": 0})

        for i, (true_aid, qtype) in enumerate(query_meta):
            if true_aid not in aid_to_idx:
                continue
            true_idx = aid_to_idx[true_aid]
            top_indices = np.argsort(similarities[i])[::-1][:10]
            results["total"] += 1
            by_type[qtype]["total"] += 1
            if true_idx in top_indices[:1]:
                results["top1"] += 1; by_type[qtype]["top1"] += 1
            if true_idx in top_indices[:5]:
                results["top5"] += 1; by_type[qtype]["top5"] += 1
            if true_idx in top_indices[:10]:
                results["top10"] += 1; by_type[qtype]["top10"] += 1

        t = results["total"]
        if t > 0:
            mlflow.log_metric(f"{split_name}_top1", results["top1"]/t*100, step=epoch)
            mlflow.log_metric(f"{split_name}_top5", results["top5"]/t*100, step=epoch)
            mlflow.log_metric(f"{split_name}_top10", results["top10"]/t*100, step=epoch)
            for qtype, acc in by_type.items():
                qt = acc["total"]
                if qt > 0:
                    mlflow.log_metric(f"{split_name}_{qtype}_top1", acc["top1"]/qt*100, step=epoch)
                    mlflow.log_metric(f"{split_name}_{qtype}_top5", acc["top5"]/qt*100, step=epoch)
                    mlflow.log_metric(f"{split_name}_{qtype}_top10", acc["top10"]/qt*100, step=epoch)

        print(f"    {split_name}: top1={results['top1']/t*100:.1f}% "
              f"top5={results['top5']/t*100:.1f}% top10={results['top10']/t*100:.1f}%", flush=True)

    model.train()


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Setup MLflow (SQLite backend)
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DIR}/mlflow.db")
    mlflow.set_experiment("plant-retrieval-finetuning")

    print(f"Device: {DEVICE}", flush=True)
    if DEVICE == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    # Load data from SQLite
    print("Loading data...", flush=True)
    articles = load_articles_from_db(DATA_DIR / "articles.db")
    queries = load_queries_from_db(DATA_DIR / "queries.db")
    print(f"  {len(articles)} articles, {len(queries)} queries", flush=True)

    # Build pairs
    all_pairs = build_training_pairs(articles, queries, args.max_passage_words)
    print(f"  {len(all_pairs)} training pairs", flush=True)

    # Split
    random.shuffle(all_pairs)
    test_size = int(len(all_pairs) * args.test_ratio)
    test_pairs = all_pairs[:test_size]
    train_pairs = all_pairs[test_size:]
    print(f"  Train: {len(train_pairs)}, Test: {len(test_pairs)}", flush=True)

    # Save split for evaluation
    (DATA_DIR / "train_split.json").write_text(json.dumps(train_pairs, ensure_ascii=False, indent=2))
    (DATA_DIR / "test_split.json").write_text(json.dumps(test_pairs, ensure_ascii=False, indent=2))

    # Start MLflow run
    with mlflow.start_run(run_name=args.run_name) as run:
        # Log parameters
        mlflow.log_params({
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "max_length": args.max_length,
            "max_passage_words": args.max_passage_words,
            "scale": args.scale,
            "max_grad_norm": args.max_grad_norm,
            "test_ratio": args.test_ratio,
            "seed": args.seed,
            "device": DEVICE,
            "base_model": "paraphrase-multilingual-MiniLM-L12-v2",
        })

        # Log dataset info
        mlflow.log_params({
            "num_articles": len(articles),
            "num_queries": len(queries),
            "num_train_pairs": len(train_pairs),
            "num_test_pairs": len(test_pairs),
        })

        # Log dataset files as artifacts
        mlflow.log_artifact(str(DATA_DIR / "train_split.json"), artifact_path="dataset")
        mlflow.log_artifact(str(DATA_DIR / "test_split.json"), artifact_path="dataset")
        mlflow.log_artifact(str(DATA_DIR / "queries.db"), artifact_path="dataset")
        mlflow.log_artifact(str(DATA_DIR / "articles.db"), artifact_path="dataset")

        # Log query type distribution
        from collections import Counter
        type_counts = Counter(p["queryType"] for p in all_pairs)
        for qtype, count in type_counts.items():
            mlflow.log_metric(f"dataset_{qtype}_count", count)

        # Load model
        print("Loading model...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))
        model = AutoModel.from_pretrained(str(MODEL_PATH)).to(DEVICE)
        model.train()

        # Training setup
        train_data = [(p["query"], p["passage"]) for p in train_pairs]
        dataset = QueryPassageDataset(train_data)
        dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        total_steps = len(dataloader) * args.epochs
        warmup_steps = int(total_steps * args.warmup_ratio)
        scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, total_iters=warmup_steps
        )

        print(f"\nTraining: {args.epochs} epochs, {len(dataloader)} batches/epoch", flush=True)
        print(f"  LR={args.lr}, batch_size={args.batch_size}, warmup={warmup_steps} steps", flush=True)
        print(f"  MLflow run: {run.info.run_id}", flush=True)

        best_loss = float("inf")
        step = 0
        start_time = time.time()

        for epoch in range(args.epochs):
            total_loss = 0.0
            epoch_start = time.time()

            for queries_batch, passages_batch in dataloader:
                optimizer.zero_grad()

                q_inputs = tokenizer(
                    queries_batch, padding=True, truncation=True,
                    max_length=args.max_length, return_tensors="pt"
                ).to(DEVICE)
                p_inputs = tokenizer(
                    passages_batch, padding=True, truncation=True,
                    max_length=args.max_length, return_tensors="pt"
                ).to(DEVICE)

                q_output = model(**q_inputs)
                p_output = model(**p_inputs)

                q_emb = F.normalize(mean_pooling(q_output, q_inputs["attention_mask"]), p=2, dim=1)
                p_emb = F.normalize(mean_pooling(p_output, p_inputs["attention_mask"]), p=2, dim=1)

                scores = q_emb @ p_emb.T * args.scale
                labels = torch.arange(len(queries_batch), device=DEVICE)
                loss = F.cross_entropy(scores, labels)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                if step < warmup_steps:
                    scheduler.step()

                total_loss += loss.item()
                step += 1

                # Log batch loss
                if step % 10 == 0:
                    mlflow.log_metric("batch_loss", loss.item(), step=step)

            avg_loss = total_loss / len(dataloader)
            epoch_time = time.time() - epoch_start
            print(f"  Epoch {epoch+1}/{args.epochs}: loss={avg_loss:.4f} ({epoch_time:.1f}s)", flush=True)

            # Log epoch metrics
            mlflow.log_metric("epoch_loss", avg_loss, step=epoch + 1)
            mlflow.log_metric("epoch_time_seconds", epoch_time, step=epoch + 1)

            # Save checkpoint
            if avg_loss < best_loss:
                best_loss = avg_loss
                ckpt_dir = OUTPUT_DIR / "checkpoints" / f"epoch-{epoch+1}"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(ckpt_dir))
                tokenizer.save_pretrained(str(ckpt_dir))
                print(f"    Checkpoint saved (best loss: {best_loss:.4f})", flush=True)
                mlflow.log_metric("best_loss", best_loss, step=epoch + 1)

            # Evaluate on train/test splits
            passages = {}
            for aid, article in articles.items():
                passage = " ".join(article["paragraphs"][:2])
                words = passage.split()
                if len(words) > 80:
                    passage = " ".join(words[:80])
                passages[aid] = passage
            quick_evaluate(model, tokenizer, articles, passages, train_pairs, test_pairs, epoch + 1)

        # Save final model
        final_dir = OUTPUT_DIR / "final"
        final_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))

        total_time = time.time() - start_time
        print(f"\nDone! Total time: {total_time:.1f}s", flush=True)
        print(f"Model saved to: {final_dir}", flush=True)

        # Log final metrics and model
        mlflow.log_metric("final_loss", avg_loss)
        mlflow.log_metric("best_loss", best_loss)
        mlflow.log_metric("total_time_seconds", total_time)

        # Log model as artifact
        mlflow.log_artifacts(str(final_dir), artifact_path="model")

        # Log training config
        config = {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "best_loss": best_loss,
            "total_time_seconds": total_time,
        }
        (RESULTS_DIR / "training_config.json").write_text(json.dumps(config, indent=2))
        mlflow.log_artifact(str(RESULTS_DIR / "training_config.json"))


RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)
MLFLOW_DIR.mkdir(exist_ok=True)


RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune MiniLM for plant retrieval")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--max-passage-words", type=int, default=80)
    parser.add_argument("--scale", type=float, default=20.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", type=str, default=None, help="MLflow run name")
    args = parser.parse_args()
    train(args)
