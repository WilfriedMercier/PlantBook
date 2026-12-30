#!/usr/bin/env python3
"""
Import Kaggle CV results into local MLflow.

Usage:
    python import_kaggle_results.py /path/to/downloaded/kaggle/output/

Expects the downloaded folder to contain:
    metrics.jsonl      — all metric entries
    cv_summary.json    — aggregate results
"""

import argparse
import json
import sys
from pathlib import Path

import mlflow

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MLFLOW_DIR = PROJECT_ROOT / "mlruns"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", type=str, help="Path to downloaded Kaggle output folder")
    parser.add_argument("--experiment", type=str, default="plant-retrieval-cv")
    args = parser.parse_args()
    
    input_dir = Path(args.input_dir)
    metrics_file = input_dir / "metrics.jsonl"
    
    if not metrics_file.exists():
        print(f"ERROR: {metrics_file} not found")
        sys.exit(1)
    
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DIR}/mlflow.db")
    mlflow.set_experiment(args.experiment)
    
    # Read all entries
    entries = []
    with open(metrics_file) as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    
    print(f"Read {len(entries)} entries from {metrics_file}")
    
    # Group by fold
    folds = {}
    for entry in entries:
        fold = entry.get("fold", 0)
        if fold not in folds:
            folds[fold] = []
        folds[fold].append(entry)
    
    # Import each fold as a separate run
    for fold, fold_entries in sorted(folds.items()):
        run_name = f"kaggle-cv-fold{fold}" if fold > 0 else "kaggle-cv-summary"
        
        with mlflow.start_run(run_name=run_name):
            for entry in fold_entries:
                entry_type = entry.get("type", "metric")
                key = entry.get("key")
                value = entry.get("value")
                step = entry.get("step")
                
                if entry_type == "param":
                    try:
                        mlflow.log_param(key, str(value))
                    except Exception:
                        pass
                elif entry_type == "metric":
                    try:
                        if step is not None:
                            mlflow.log_metric(key, float(value), step=int(step))
                        else:
                            mlflow.log_metric(key, float(value))
                    except Exception as e:
                        print(f"  Error: {key}: {e}")
        
        print(f"  Imported fold {fold}: {len(fold_entries)} entries → run '{run_name}'")
    
    # Also import cv_summary.json if present
    summary_file = input_dir / "cv_summary.json"
    if summary_file.exists():
        summary = json.loads(summary_file.read_text())
        with mlflow.start_run(run_name="kaggle-cv-aggregate"):
            for key, value in summary.items():
                if key == "folds":
                    continue
                if isinstance(value, (int, float)):
                    mlflow.log_metric(key, float(value))
                else:
                    mlflow.log_param(key, str(value))
        print(f"  Imported aggregate summary → run 'kaggle-cv-aggregate'")
    
    print(f"\nDone! View results at: mlflow ui --backend-store-uri sqlite:///{MLFLOW_DIR}/mlflow.db")


if __name__ == "__main__":
    main()
