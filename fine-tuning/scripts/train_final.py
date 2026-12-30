#!/usr/bin/env python3
"""
Train the final model on the ENTIRE dataset with best hyperparameters + early stopping.

Fixed hyperparameters (from Optuna + dropout studies):
    lr=3.6e-5, batch_size=16, epochs=7 (max), scale=20.2, max_length=128
    hidden_dropout=0.05, attention_dropout=0.37
    warmup_ratio=0.1, weight_decay=0.01, max_grad_norm=1.0

Early stopping:
    - Hold out 10% of data as validation set
    - Patience: 3 epochs without improvement
    - Fall back to best epoch checkpoint

Saves model to: models/final-full/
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
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
PR = ROOT.parent
MODEL_PATH = PR / "models/source-minilm"
DATA_DIR = ROOT / "data"
MLFLOW_DIR = ROOT / "mlruns"
OUTPUT_DIR = ROOT / "models" / "final-full"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Fixed hyperparameters
LR = 3.6e-5
BATCH_SIZE = 16
MAX_EPOCHS = 7
SCALE = 20.2
MAX_LENGTH = 128
HIDDEN_DROPOUT = 0.05
ATTENTION_DROPOUT = 0.37
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0
SEED = 42

# Early stopping
VAL_SPLIT = 0.10
PATIENCE = 3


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
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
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
def evaluate_loss(model, tokenizer, pairs, device, batch_size=32):
    """Compute average MNRL loss on given pairs."""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    
    for i in range(0, len(pairs), batch_size):
        batch = pairs[i:i + batch_size]
        queries = [p[0] for p in batch]
        passages = [p[1] for p in batch]
        
        q_inputs = tokenizer(queries, padding=True, truncation=True,
                            max_length=MAX_LENGTH, return_tensors="pt").to(device)
        p_inputs = tokenizer(passages, padding=True, truncation=True,
                            max_length=MAX_LENGTH, return_tensors="pt").to(device)
        
        q_output = model(**q_inputs)
        p_output = model(**p_inputs)
        
        q_emb = F.normalize(mean_pooling(q_output, q_inputs["attention_mask"]), p=2, dim=1)
        p_emb = F.normalize(mean_pooling(p_output, p_inputs["attention_mask"]), p=2, dim=1)
        
        scores = q_emb @ p_emb.T * SCALE
        labels = torch.arange(len(batch), device=device)
        loss = F.cross_entropy(scores, labels)
        
        total_loss += loss.item()
        n_batches += 1
    
    model.train()
    return total_loss / max(n_batches, 1)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DIR}/mlflow.db")
    mlflow.set_experiment("plant-retrieval-final")
    
    print(f"Device: {DEVICE}", flush=True)
    if DEVICE == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    
    print("Loading entire dataset...", flush=True)
    articles, passages, queries = load_all_data(SEED)
    print(f"  {len(articles)} articles, {len(queries)} queries", flush=True)
    
    # Build all pairs
    all_pairs = []
    for q in queries:
        aid = q["articleId"]
        if aid not in passages:
            continue
        all_pairs.append((q["query"], passages[aid]))
    
    # Shuffle and split into train/val for early stopping
    random.shuffle(all_pairs)
    val_size = int(len(all_pairs) * VAL_SPLIT)
    val_pairs = all_pairs[:val_size]
    train_pairs = all_pairs[val_size:]
    
    print(f"  Train: {len(train_pairs)} pairs, Val: {len(val_pairs)} pairs (for early stopping)", flush=True)
    
    with mlflow.start_run(run_name="final-full-dataset-es") as run:
        mlflow.log_params({
            "lr": LR, "batch_size": BATCH_SIZE, "max_epochs": MAX_EPOCHS,
            "scale": SCALE, "max_length": MAX_LENGTH,
            "hidden_dropout": HIDDEN_DROPOUT,
            "attention_dropout": ATTENTION_DROPOUT,
            "warmup_ratio": WARMUP_RATIO,
            "weight_decay": WEIGHT_DECAY,
            "max_grad_norm": MAX_GRAD_NORM,
            "seed": SEED,
            "n_articles": len(articles),
            "n_queries": len(queries),
            "n_train_pairs": len(train_pairs),
            "n_val_pairs": len(val_pairs),
            "val_split": VAL_SPLIT,
            "patience": PATIENCE,
            "device": DEVICE,
        })
        
        # Load model
        print("Loading model...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))
        model = AutoModel.from_pretrained(str(MODEL_PATH))
        model.config.hidden_dropout_prob = HIDDEN_DROPOUT
        model.config.attention_probs_dropout_prob = ATTENTION_DROPOUT
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = HIDDEN_DROPOUT
        model = model.to(DEVICE)
        model.train()
        
        # Training setup
        dataset = PairDataset(train_pairs)
        dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        total_steps = len(dataloader) * MAX_EPOCHS
        warmup_steps = int(total_steps * WARMUP_RATIO)
        scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, total_iters=max(warmup_steps, 1)
        )
        
        print(f"\nTraining: max {MAX_EPOCHS} epochs, {len(dataloader)} batches/epoch", flush=True)
        print(f"  Early stopping patience: {PATIENCE} epochs", flush=True)
        
        step = 0
        train_start = time.time()
        best_val_loss = float("inf")
        best_epoch = 0
        epochs_without_improvement = 0
        
        for epoch in range(MAX_EPOCHS):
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
                
                if step % 100 == 0:
                    mlflow.log_metric("batch_loss", loss.item(), step=step)
            
            avg_train_loss = total_loss / len(dataloader)
            epoch_time = time.time() - epoch_start
            
            # Evaluate on validation set
            val_loss = evaluate_loss(model, tokenizer, val_pairs, DEVICE)
            
            mlflow.log_metric("epoch_train_loss", avg_train_loss, step=epoch + 1)
            mlflow.log_metric("epoch_val_loss", val_loss, step=epoch + 1)
            mlflow.log_metric("epoch_time_seconds", epoch_time, step=epoch + 1)
            
            print(f"  Epoch {epoch+1}/{MAX_EPOCHS}: train_loss={avg_train_loss:.4f} val_loss={val_loss:.4f} ({epoch_time:.0f}s)", flush=True)
            
            # Early stopping check
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch + 1
                epochs_without_improvement = 0
                
                # Save best checkpoint
                ckpt_dir = OUTPUT_DIR / "best"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(ckpt_dir))
                tokenizer.save_pretrained(str(ckpt_dir))
                mlflow.log_metric("best_val_loss", best_val_loss, step=epoch + 1)
                print(f"    -> New best! Saved checkpoint.", flush=True)
            else:
                epochs_without_improvement += 1
                print(f"    -> No improvement for {epochs_without_improvement}/{PATIENCE} epochs", flush=True)
                
                if epochs_without_improvement >= PATIENCE:
                    print(f"\nEarly stopping triggered at epoch {epoch+1}. Best epoch was {best_epoch}.", flush=True)
                    break
        
        total_time = time.time() - train_start
        mlflow.log_metric("total_train_time_seconds", total_time)
        mlflow.log_metric("best_epoch", best_epoch)
        mlflow.log_metric("best_val_loss", best_val_loss)
        mlflow.log_metric("epochs_completed", epoch + 1)
        
        # Load best model as final
        print(f"\nLoading best model from epoch {best_epoch}...", flush=True)
        best_model = AutoModel.from_pretrained(str(OUTPUT_DIR / "best"))
        best_model = best_model.to(DEVICE)
        
        # Save final model
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        best_model.save_pretrained(str(OUTPUT_DIR))
        tokenizer.save_pretrained(str(OUTPUT_DIR))
        print(f"Final model saved to: {OUTPUT_DIR}", flush=True)
        print(f"Total training time: {total_time/60:.1f} minutes", flush=True)
        print(f"MLflow run: {run.info.run_id}", flush=True)
        
        # Log model as artifact
        mlflow.log_artifacts(str(OUTPUT_DIR), artifact_path="model")


if __name__ == "__main__":
    main()
