#!/usr/bin/env python3
"""Benchmark ExecuTorch .pte models: inference speed, size, retrieval accuracy.

Compares .pte variants (fp32 / 8da4w / 8da8w) against PyTorch eager and
ONNX Runtime references on the same eval split (seed=42, same as training
experiments: 1000 train / 1000 test plants).

Run with the precompute-env python:
  models/precompute-env/bin/python fine-tuning/scripts/benchmark_executorch.py

Outputs a JSON file with all measurements to fine-tuning/results/executorch_bench.json
"""

import json
import resource
import sqlite3
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
PR = ROOT.parent
DATA_DIR = ROOT / "data"
EXEC_DIR = ROOT / "models/executorch"
RESULTS_DIR = ROOT / "results"
MODEL_PATH = PR / "models/source-minilm"

MAX_LENGTH = 128
SPEED_N = 100          # queries and passages for the speed benchmark
EVAL_BATCH = 32        # batch size for accuracy eval (throughput mode)
SEED = 42
N_TRAIN = 1000
N_TEST = 1000


# ---------------------------------------------------------------- data ------
def load_data(n_train, n_test, seed):
    """Same split logic as optuna_dropout.py (seed=42)."""
    import random
    random.seed(seed)
    np.random.seed(seed)

    conn_a = sqlite3.connect(DATA_DIR / "articles.db")
    conn_q = sqlite3.connect(DATA_DIR / "queries.db")

    all_ids = [r[0] for r in conn_a.execute("SELECT article_id FROM articles")]
    random.shuffle(all_ids)
    train_ids = set(all_ids[:n_train])
    test_ids = set(all_ids[n_train:n_train + n_test])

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

    passages = {}
    for aid, article in articles.items():
        passage = " ".join(article["paragraphs"][:2])
        words = passage.split()
        if len(words) > 80:
            passage = " ".join(words[:80])
        passages[aid] = passage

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

    test_pairs = [q for q in queries if q["articleId"] in test_ids and q["articleId"] in passages]
    return passages, test_pairs, sorted(test_ids)


# ------------------------------------------------------------- backends ------
class PtBackend:
    """PyTorch eager reference (fp32)."""
    name = "pytorch_fp32"

    def __init__(self):
        import torch.nn.functional as F
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(str(MODEL_PATH))
        self.model = AutoModel.from_pretrained(str(MODEL_PATH)).eval()
        self.F = F

    def encode(self, texts, batch_size):
        embs = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                inputs = self.tok(batch, padding=True, truncation=True,
                                  max_length=MAX_LENGTH, return_tensors="pt")
                out = self.model(**inputs)
                tok = out.last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1).expand(tok.size()).float()
                emb = torch.sum(tok * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)
                embs.append(self.F.normalize(emb, p=2, dim=1).numpy())
        return np.concatenate(embs, axis=0)


class OnnxBackend:
    """ONNX Runtime reference (fp32 ONNX export)."""
    name = "onnxruntime_fp32"

    def __init__(self, onnx_path):
        import onnxruntime as ort
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(str(MODEL_PATH))
        self.sess = ort.InferenceSession(str(onnx_path),
                                         providers=["CPUExecutionProvider"])

    def encode(self, texts, batch_size):
        embs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            inputs = self.tok(batch, padding=True, truncation=True,
                              max_length=MAX_LENGTH, return_tensors="np")
            out = self.sess.run(["embedding"], {
                "input_ids": inputs["input_ids"].astype(np.int64),
                "attention_mask": inputs["attention_mask"].astype(np.int64),
            })[0]
            embs.append(out)
        return np.concatenate(embs, axis=0)


class PteBackend:
    """ExecuTorch .pte runtime (XNNPACK delegate). Static batch=1: encodes one
    text at a time regardless of the requested batch_size."""

    def __init__(self, pte_path, name):
        from executorch.extension.pybindings import portable_lib
        from transformers import AutoTokenizer
        self.name = name
        self.tok = AutoTokenizer.from_pretrained(str(MODEL_PATH))
        program = portable_lib._load_program(str(pte_path))
        self.method = program.load_method("forward")

    def encode(self, texts, batch_size):
        embs = []
        for text in texts:
            inputs = self.tok([text], padding=True, truncation=True,
                              max_length=MAX_LENGTH, return_tensors="pt")
            ids = inputs["input_ids"].to(torch.int64)
            mask = inputs["attention_mask"].to(torch.int64)
            out = self.method.call([ids, mask])[0]
            embs.append(out.numpy())
        return np.concatenate(embs, axis=0)


# ------------------------------------------------------------ evaluation -----
def topk_accuracy(query_embs, passage_embs, pairs, passage_ids, ks=(1, 5, 10)):
    aid_to_idx = {aid: i for i, aid in enumerate(passage_ids)}
    sims = query_embs @ passage_embs.T
    res = {f"top{k}": 0 for k in ks}
    total = 0
    for i, p in enumerate(pairs):
        true_idx = aid_to_idx.get(p["articleId"])
        if true_idx is None:
            continue
        total += 1
        top = np.argsort(sims[i])[::-1][:max(ks)]
        for k in ks:
            if true_idx in top[:k]:
                res[f"top{k}"] += 1
    return {k: (v / total * 100 if total else 0.0) for k, v in res.items()}, total


def speed_benchmark(backend, texts, n, batch_size=1, warmup=3):
    """Time encoding `n` texts (batch_size=1 = on-device mode)."""
    sample = texts[:n]
    for i in range(min(warmup, len(sample))):
        backend.encode([sample[i]], 1)
    t0 = time.perf_counter()
    for i in range(0, len(sample), batch_size):
        backend.encode(sample[i:i + batch_size], batch_size)
    dt = time.perf_counter() - t0
    per = dt / len(sample) * 1000
    return {"total_s": round(dt, 3), "ms_per_text": round(per, 2),
            "batch_size": batch_size, "n": len(sample)}


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def main():
    print("Loading eval data (seed=42 split) ...", flush=True)
    passages, test_pairs, test_ids = load_data(N_TRAIN, N_TEST, SEED)
    passage_texts = [passages[aid] for aid in test_ids]
    query_texts = [p["query"] for p in test_pairs]
    print(f"  {len(test_ids)} test passages, {len(test_pairs)} test queries", flush=True)

    results = {"split": {"n_test_passages": len(test_ids), "n_test_queries": len(test_pairs),
                          "seed": SEED},
               "models": {}}

    backends = []
    print("\n=== PyTorch eager fp32 (reference) ===", flush=True)
    backends.append(PtBackend())
    onnx_path = EXEC_DIR / "baseline_fp32.onnx"
    if onnx_path.exists():
        print("\n=== ONNX Runtime fp32 (reference) ===", flush=True)
        try:
            backends.append(OnnxBackend(onnx_path))
        except Exception as e:
            print(f"  ONNX backend failed to load: {e}", flush=True)
    for fname, label in [
        ("baseline_fp32.pte", "executorch_fp32"),
        ("baseline.pte", "executorch_8da4w"),
        ("baseline_8da8w.pte", "executorch_8da8w"),
        ("finetuned.pte", "executorch_8da4w_finetuned_slot"),
    ]:
        p = EXEC_DIR / fname
        if not p.exists():
            print(f"  (skip {fname}: not found)", flush=True)
            continue
        print(f"\n=== {label} ({fname}, {p.stat().st_size/1e6:.1f} MB) ===", flush=True)
        try:
            backends.append(PteBackend(p, label))
        except Exception as e:
            print(f"  FAILED to load: {type(e).__name__}: {e}", flush=True)

    ref_embs = None
    pte_files = {"executorch_fp32": "baseline_fp32.pte",
                 "executorch_8da4w": "baseline.pte",
                 "executorch_8da8w": "baseline_8da8w.pte",
                 "executorch_8da4w_finetuned_slot": "finetuned.pte"}
    for b in backends:
        print(f"\n--- {b.name} ---", flush=True)
        entry = {"file_mb": None}
        pte = EXEC_DIR / pte_files.get(b.name, "")
        if pte.name and pte.exists():
            entry["file_mb"] = round(pte.stat().st_size / 1e6, 2)

        print("  speed benchmark (batch=1, 100 queries + 100 passages) ...", flush=True)
        q_speed = speed_benchmark(b, query_texts, SPEED_N, batch_size=1)
        p_speed = speed_benchmark(b, passage_texts, SPEED_N, batch_size=1)
        entry["speed_batch1"] = {"queries": q_speed, "passages": p_speed}
        print(f"    query: {q_speed['ms_per_text']:.1f} ms/text | "
              f"passage: {p_speed['ms_per_text']:.1f} ms/text", flush=True)

        q_speed_b = None
        if not isinstance(b, PteBackend):
            q_speed_b = speed_benchmark(b, query_texts, SPEED_N, batch_size=EVAL_BATCH, warmup=1)
            entry["speed_batch32"] = {"queries": q_speed_b}
            print(f"    batched(32): {q_speed_b['ms_per_text']:.1f} ms/text", flush=True)
        else:
            entry["speed_batch32"] = "n/a (static batch=1 .pte)"

        print(f"  accuracy eval ({len(query_texts)} queries x {len(passage_texts)} passages) ...",
              flush=True)
        t0 = time.time()
        q_embs = b.encode(query_texts, EVAL_BATCH)
        p_embs = b.encode(passage_texts, EVAL_BATCH)
        acc, total = topk_accuracy(q_embs, p_embs, test_pairs, test_ids)
        entry["accuracy"] = {k: round(v, 2) for k, v in acc.items()}
        entry["accuracy"]["n_queries"] = total
        entry["eval_time_s"] = round(time.time() - t0, 1)
        print(f"    top-1 {acc['top1']:.2f}% | top-5 {acc['top5']:.2f}% | "
              f"top-10 {acc['top10']:.2f}% (n={total})", flush=True)

        if ref_embs is None:
            ref_embs = (q_embs, p_embs, b.name)
            entry["vs_reference"] = "self (reference)"
        else:
            rq, rp, rname = ref_embs
            n = min(len(q_embs), len(rq))
            cos = np.sum(q_embs[:n] * rq[:n], axis=1)
            entry["vs_reference"] = {
                "reference": rname,
                "mean_query_cosine": round(float(np.mean(cos)), 5),
                "min_query_cosine": round(float(np.min(cos)), 5),
            }
            print(f"    vs {rname}: mean cos {np.mean(cos):.5f}, min {np.min(cos):.5f}",
                  flush=True)

        entry["peak_rss_mb"] = round(peak_rss_mb(), 0)
        results["models"][b.name] = entry

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "executorch_bench.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {out}", flush=True)


if __name__ == "__main__":
    main()
