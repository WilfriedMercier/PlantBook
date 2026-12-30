#!/usr/bin/env python3
"""
Evaluate the final fine-tuned model on the entire dataset.

Compares two aggregation methods:
  (a) single-passage: each article = first 2 paragraphs (80 words max), best match only
  (b) alpha aggregation: each article split into overlapping chunks, scores combined
      with exponential decay: plant_score = sum(score_i * alpha^i), sorted desc

Also verifies ExecuTorch .pte parity against PyTorch.

Logs to MLflow experiment: plant-retrieval-final
"""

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
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "final-full"
DATA_DIR = ROOT / "data"
MLFLOW_DIR = ROOT / "mlruns"
RESULTS_DIR = ROOT / "results"
EXECUTORCH_DIR = ROOT / "models" / "executorch"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_LENGTH = 128
BATCH_SIZE = 32
ALPHA = 0.30
CHUNK_WORDS = 80
CHUNK_OVERLAP = 20


def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]
    mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)


def load_data(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    conn_a = sqlite3.connect(DATA_DIR / "articles.db")
    conn_q = sqlite3.connect(DATA_DIR / "queries.db")

    articles = {}
    for row in conn_a.execute("""
        SELECT a.article_id, a.title, a.scientific_name, p.position, p.text
        FROM articles a JOIN paragraphs p ON a.article_id = p.article_id
        ORDER BY a.article_id, p.position
    """):
        aid, title, sci, pos, text = row
        if aid not in articles:
            articles[aid] = {"articleId": aid, "title": title,
                            "scientificName": sci, "paragraphs": []}
        articles[aid]["paragraphs"].append(text)

    queries = []
    for row in conn_q.execute("SELECT article_id, article_title, query, query_type FROM queries"):
        aid, title, query, qtype = row
        queries.append({"articleId": aid, "articleTitle": title,
                       "query": query, "queryType": qtype})

    conn_a.close()
    conn_q.close()
    return articles, queries


def chunk_article(paragraphs, chunk_words=CHUNK_WORDS, overlap=CHUNK_OVERLAP):
    """Split article paragraphs into overlapping word-based chunks."""
    full_text = " ".join(paragraphs)
    words = full_text.split()
    if len(words) <= chunk_words:
        return [full_text]

    chunks = []
    step = chunk_words - overlap
    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + chunk_words])
        if chunk:
            chunks.append(chunk)
        if i + chunk_words >= len(words):
            break
    return chunks


@torch.no_grad()
def encode_texts(model, tokenizer, texts, device, batch_size=BATCH_SIZE):
    """Encode texts to L2-normalized embeddings."""
    model.eval()
    all_embs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        inputs = tokenizer(batch, padding=True, truncation=True,
                          max_length=MAX_LENGTH, return_tensors="pt").to(device)
        output = model(**inputs)
        emb = F.normalize(mean_pooling(output, inputs["attention_mask"]), p=2, dim=1)
        all_embs.append(emb.cpu())
    return torch.cat(all_embs, dim=0)


def compute_metrics_from_scores(sims, queries, corpus_ids):
    """Compute top-k metrics from a similarity score matrix (n_queries, n_corpus)."""
    results = defaultdict(lambda: {"top1": 0, "top5": 0, "top10": 0, "total": 0})

    for i, q in enumerate(queries):
        true_id = q["articleId"]
        qtype = q["queryType"]

        top_indices = sims[i].argsort(descending=True)[:10].tolist()
        top_ids = [corpus_ids[idx] for idx in top_indices]

        results[qtype]["total"] += 1
        results["all"]["total"] += 1

        if true_id in top_ids[:1]:
            results[qtype]["top1"] += 1
            results["all"]["top1"] += 1
        if true_id in top_ids[:5]:
            results[qtype]["top5"] += 1
            results["all"]["top5"] += 1
        if true_id in top_ids[:10]:
            results[qtype]["top10"] += 1
            results["all"]["top10"] += 1

    metrics = {}
    for qtype, counts in results.items():
        total = counts["total"]
        if total > 0:
            metrics[qtype] = {
                "top1": counts["top1"] / total,
                "top5": counts["top5"] / total,
                "top10": counts["top10"] / total,
                "n": total,
            }
    return metrics


def evaluate_single_passage(model, tokenizer, articles, queries, device):
    """Evaluate with single passage per article (first 2 paragraphs, 80 words)."""
    print("\n=== Single-passage evaluation (no alpha) ===", flush=True)

    corpus_ids = []
    corpus_passages = []
    for aid, article in sorted(articles.items()):
        passage = " ".join(article["paragraphs"][:2])
        words = passage.split()
        if len(words) > 80:
            passage = " ".join(words[:80])
        corpus_ids.append(aid)
        corpus_passages.append(passage)

    print(f"  Encoding {len(corpus_passages)} corpus passages...", flush=True)
    t0 = time.time()
    corpus_embs = encode_texts(model, tokenizer, corpus_passages, device)
    print(f"  Corpus encoded in {time.time()-t0:.1f}s", flush=True)

    print(f"  Encoding {len(queries)} queries...", flush=True)
    t0 = time.time()
    query_embs = encode_texts(model, tokenizer, [q["query"] for q in queries], device)
    print(f"  Queries encoded in {time.time()-t0:.1f}s", flush=True)

    sims = query_embs @ corpus_embs.T
    return compute_metrics_from_scores(sims, queries, corpus_ids)


def evaluate_alpha_aggregation(model, tokenizer, articles, queries, device, alpha=ALPHA):
    """Evaluate with multi-chunk articles and alpha-weighted score aggregation."""
    print(f"\n=== Alpha aggregation evaluation (alpha={alpha}) ===", flush=True)

    corpus_chunk_article = []  # article index for each chunk
    corpus_chunks = []
    article_ids = sorted(articles.keys())
    article_idx = {aid: i for i, aid in enumerate(article_ids)}
    article_chunk_ranges = {}

    for aid in article_ids:
        chunks = chunk_article(articles[aid]["paragraphs"])
        start = len(corpus_chunks)
        for chunk in chunks:
            corpus_chunks.append(chunk)
            corpus_chunk_article.append(article_idx[aid])
        article_chunk_ranges[aid] = (start, len(corpus_chunks))

    n_per_article = [e - s for s, e in article_chunk_ranges.values()]
    print(f"  Total chunks: {len(corpus_chunks)} (avg {np.mean(n_per_article):.1f}/article, max {max(n_per_article)})", flush=True)

    print(f"  Encoding {len(corpus_chunks)} chunks...", flush=True)
    t0 = time.time()
    chunk_embs = encode_texts(model, tokenizer, corpus_chunks, device)
    print(f"  Chunks encoded in {time.time()-t0:.1f}s", flush=True)

    print(f"  Encoding {len(queries)} queries...", flush=True)
    t0 = time.time()
    query_embs = encode_texts(model, tokenizer, [q["query"] for q in queries], device)
    print(f"  Queries encoded in {time.time()-t0:.1f}s", flush=True)

    # sims: (n_queries, n_chunks)
    print("  Computing similarities...", flush=True)
    sims = query_embs @ chunk_embs.T

    # Aggregate per article with alpha-weighted sum of sorted chunk scores
    print("  Aggregating scores with alpha weighting...", flush=True)
    n_queries = len(queries)
    n_articles = len(article_ids)
    aggregated = torch.zeros(n_queries, n_articles)

    for art_idx, aid in enumerate(article_ids):
        start, end = article_chunk_ranges[aid]
        chunk_sims = sims[:, start:end]  # (n_queries, n_chunks)
        sorted_sims, _ = chunk_sims.sort(dim=1, descending=True)
        n_chunks = end - start
        weights = torch.tensor([alpha ** i for i in range(n_chunks)], dtype=torch.float32)
        aggregated[:, art_idx] = (sorted_sims * weights.unsqueeze(0)).sum(dim=1)

    return compute_metrics_from_scores(aggregated, queries, article_ids)


def verify_executorch_parity(tokenizer, device):
    """Verify .pte files produce same embeddings as PyTorch model."""
    print("\n=== ExecuTorch parity check ===", flush=True)

    try:
        from executorch.runtime import Runtime
    except ImportError:
        print("  ExecuTorch runtime not available, skipping parity check", flush=True)
        return {}

    model = AutoModel.from_pretrained(str(MODEL_PATH)).to(device).eval()

    test_texts = [
        "a plant with red flowers",
        "arbre avec des feuilles persistantes",
        "plante de la famille des ROSACEAE",
    ]

    inputs = tokenizer(test_texts, padding=True, truncation=True,
                      max_length=MAX_LENGTH, return_tensors="pt").to(device)
    with torch.no_grad():
        output = model(**inputs)
        pt_embs = F.normalize(mean_pooling(output, inputs["attention_mask"]), p=2, dim=1).cpu()

    parity_results = {}
    for precision in ["fp32", "8da8w", "8da4w"]:
        pte_path = EXECUTORCH_DIR / f"finetuned_{precision}.pte"
        if not pte_path.exists():
            print(f"  {precision}: not found, skipping", flush=True)
            continue

        print(f"  Checking {precision} ({pte_path.stat().st_size / 1e6:.1f} MB)...", flush=True)
        try:
            runtime = Runtime.get()
            program = runtime.load_program(str(pte_path))
            method = program.load_method("forward")

            et_embs = []
            for i in range(len(test_texts)):
                ids = inputs["input_ids"][i:i+1].cpu()
                mask = inputs["attention_mask"][i:i+1].cpu()
                outputs = method.execute(ids, mask)
                et_embs.append(outputs[0])
            et_embs = torch.cat(et_embs, dim=0)

            cosines = F.cosine_similarity(pt_embs, et_embs, dim=1)
            parity_results[precision] = {
                "avg_cosine": cosines.mean().item(),
                "min_cosine": cosines.min().item(),
            }
            print(f"    avg cosine: {cosines.mean():.6f}, min: {cosines.min():.6f}", flush=True)
        except Exception as e:
            print(f"    Error: {e}", flush=True)
            parity_results[precision] = {"error": str(e)}

    return parity_results


def main():
    print(f"Device: {DEVICE}", flush=True)

    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DIR}/mlflow.db")
    mlflow.set_experiment("plant-retrieval-final")

    print("Loading data...", flush=True)
    articles, queries = load_data()
    print(f"  {len(articles)} articles, {len(queries)} queries", flush=True)

    print("Loading model...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))
    model = AutoModel.from_pretrained(str(MODEL_PATH)).to(DEVICE).eval()

    with mlflow.start_run(run_name="final-evaluation") as run:
        mlflow.log_params({
            "n_articles": len(articles),
            "n_queries": len(queries),
            "alpha": ALPHA,
            "chunk_words": CHUNK_WORDS,
            "chunk_overlap": CHUNK_OVERLAP,
            "max_length": MAX_LENGTH,
        })

        # 1. Single-passage (no alpha)
        single = evaluate_single_passage(model, tokenizer, articles, queries, DEVICE)
        print("\nSingle-passage results:", flush=True)
        for qtype, m in single.items():
            print(f"  {qtype}: top1={m['top1']:.4f} top5={m['top5']:.4f} top10={m['top10']:.4f} (n={m['n']})", flush=True)
            for k in ["top1", "top5", "top10"]:
                mlflow.log_metric(f"single_{qtype}_{k}", m[k])

        # 2. Alpha aggregation
        alpha_res = evaluate_alpha_aggregation(model, tokenizer, articles, queries, DEVICE, alpha=ALPHA)
        print(f"\nAlpha aggregation results (alpha={ALPHA}):", flush=True)
        for qtype, m in alpha_res.items():
            print(f"  {qtype}: top1={m['top1']:.4f} top5={m['top5']:.4f} top10={m['top10']:.4f} (n={m['n']})", flush=True)
            for k in ["top1", "top5", "top10"]:
                mlflow.log_metric(f"alpha_{qtype}_{k}", m[k])

        # 3. Improvement
        print("\n=== Improvement (alpha - single) ===", flush=True)
        for qtype in single:
            if qtype in alpha_res:
                d1 = alpha_res[qtype]["top1"] - single[qtype]["top1"]
                d5 = alpha_res[qtype]["top5"] - single[qtype]["top5"]
                d10 = alpha_res[qtype]["top10"] - single[qtype]["top10"]
                print(f"  {qtype}: top1 {d1:+.4f}, top5 {d5:+.4f}, top10 {d10:+.4f}", flush=True)
                mlflow.log_metric(f"diff_{qtype}_top1", d1)
                mlflow.log_metric(f"diff_{qtype}_top5", d5)
                mlflow.log_metric(f"diff_{qtype}_top10", d10)

        # 4. ExecuTorch parity
        parity = verify_executorch_parity(tokenizer, DEVICE)
        for prec, r in parity.items():
            if "avg_cosine" in r:
                mlflow.log_metric(f"parity_{prec}_avg_cosine", r["avg_cosine"])
                mlflow.log_metric(f"parity_{prec}_min_cosine", r["min_cosine"])

        # Save
        results = {
            "single_passage": single,
            "alpha_aggregation": alpha_res,
            "alpha": ALPHA,
            "parity": parity,
        }
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = RESULTS_DIR / "final_evaluation.json"
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        mlflow.log_artifact(str(out_path))

        print(f"\nResults saved to: {out_path}", flush=True)
        print(f"MLflow run: {run.info.run_id}", flush=True)


if __name__ == "__main__":
    main()
