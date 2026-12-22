#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
import torch

from data.loader import load_config
from data.experiment_paths import resolve_experiment_paths
from data.understanding import DOCUMENTED_FAILURE_REPORTS
from data.window_dataset import WindowDataset
from features.sequence_generator import compute_default_window_size
from models.lstm_autoencoder import LSTMAutoencoder


def parse_args():
    p = argparse.ArgumentParser(description="Train LSTM autoencoder")
    p.add_argument("--resume", type=str, default=None, help="Path to resume checkpoint")
    p.add_argument("--epochs", type=int, default=None, help="Number of training epochs to run")
    p.add_argument("--stride", type=int, default=None, help="Window stride in timesteps (default: config or 1)")
    p.add_argument("--batch-size", type=int, default=None, help="Training batch size")
    p.add_argument("--patience", type=int, default=None, help="Early stopping patience")
    p.add_argument("--save-all-checkpoints", action="store_true", help="Save all epoch checkpoints")
    p.add_argument("--num-workers", type=int, default=None, help="DataLoader worker count")
    p.add_argument("--logdir", type=str, default=None, help="TensorBoard logdir override")
    p.add_argument("--run-name", type=str, default="baseline", help="Isolated experiment artifact name")
    return p.parse_args()

args = parse_args()
root = Path(__file__).resolve().parents[1]
cfg = load_config(root / "configs" / "config.yaml")
paths = resolve_experiment_paths(
    root,
    args.run_name,
    baseline_processed_dir=cfg.get("data", {}).get("processed_dir", "data/processed"),
)

with open(paths.metrics_dir / "preprocessing_summary.json", encoding="utf-8") as summary_file:
    summary = json.load(summary_file)
features = summary["selected_numeric_features"]
preprocessing_settings = summary.get("preprocessing", {})
exclude_documented_failures = bool(
    (cfg.get("preprocessing") or {}).get(
        "exclude_documented_failures_from_training", True
    )
)

train_df = pd.read_csv(paths.processed_dir / "train.csv", parse_dates=["timestamp"])
val_df = pd.read_csv(paths.processed_dir / "validation.csv", parse_dates=["timestamp"])

lstm_settings = cfg.get("lstm") or {}
preprocessing_config = cfg.get("preprocessing") or {}
reproducibility_settings = cfg.get("reproducibility") or {}
window_size = int(
    lstm_settings.get(
        "window_size",
        lstm_settings.get("sequence_length", compute_default_window_size()),
    )
)
stride = args.stride if args.stride is not None else int(lstm_settings.get("stride", 1))
if preprocessing_settings.get("mode") == "causal":
    matched_policy = (cfg.get("alarm_policy") or {}).get("matched_comparison") or {}
    configured_window_size = int(matched_policy.get("window_size", window_size))
    configured_stride = int(matched_policy.get("stride", stride))
    if window_size != configured_window_size:
        window_size = configured_window_size
    if args.stride is not None and args.stride != configured_stride:
        raise ValueError(
            "Causal training stride must match alarm_policy.matched_comparison.stride."
        )
    stride = configured_stride
max_gap_seconds = preprocessing_config.get("max_contiguous_gap_seconds", 60)
batch_size = args.batch_size if args.batch_size is not None else int(lstm_settings.get("batch_size", 64))
patience = args.patience if args.patience is not None else int(lstm_settings.get("patience", 8))
num_workers = args.num_workers if args.num_workers is not None else int(lstm_settings.get("num_workers", 0))
random_state = int(reproducibility_settings.get("seed", 42))

train_dataset = WindowDataset(
    train_df,
    feature_columns=features,
    timestamp_column="timestamp",
    window_size=window_size,
    stride=stride,
    failure_windows=DOCUMENTED_FAILURE_REPORTS if exclude_documented_failures else None,
    max_gap_seconds=max_gap_seconds,
)
normal_val_dataset = WindowDataset(
    val_df,
    feature_columns=features,
    timestamp_column="timestamp",
    window_size=window_size,
    stride=stride,
    failure_windows=DOCUMENTED_FAILURE_REPORTS,
    max_gap_seconds=max_gap_seconds,
)
val_dataset = WindowDataset(
    val_df,
    feature_columns=features,
    timestamp_column="timestamp",
    window_size=window_size,
    stride=stride,
    max_gap_seconds=max_gap_seconds,
)

if not len(train_dataset):
    raise ValueError("No valid training windows remain after failure and gap filtering.")
if not len(normal_val_dataset):
    raise ValueError("No normal validation windows remain after failure and gap filtering.")
if not len(val_dataset):
    raise ValueError("No valid validation windows remain after gap filtering.")

train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=num_workers,
    pin_memory=torch.cuda.is_available(),
)
normal_val_loader = torch.utils.data.DataLoader(
    normal_val_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=num_workers,
    pin_memory=torch.cuda.is_available(),
)
val_loader = torch.utils.data.DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=num_workers,
    pin_memory=torch.cuda.is_available(),
)

config = {
    "input_dim": train_dataset.n_features,
    "hidden_dim": int(lstm_settings.get("hidden_size", 64)),
    "latent_dim": int(lstm_settings.get("latent_size", 16)),
    "num_layers": int(lstm_settings.get("num_layers", 1)),
    "dropout": float(lstm_settings.get("dropout", 0.0)),
    "batch_size": batch_size,
    "learning_rate": float(lstm_settings.get("learning_rate", 1e-3)),
    "epochs": int(lstm_settings.get("epochs", 20)),
    "patience": patience,
    "random_state": random_state,
    "window_size": window_size,
    "stride": stride,
    "max_gap_seconds": max_gap_seconds,
    "preprocessing_settings": preprocessing_settings,
    "run_name": args.run_name,
    "feature_columns": features,
    "scaling_method": preprocessing_settings.get(
        "scaling_method", preprocessing_config.get("scaling_method", "unknown")
    ),
    "exclude_documented_failures": exclude_documented_failures,
    "validation_excludes_documented_failures": True,
    "validation_score_windows_include_documented_failures": True,
    "save_all_checkpoints": bool(
        args.save_all_checkpoints or lstm_settings.get("save_all_checkpoints", False)
    ),
    "checkpoint_every": 1,
    "checkpoint_path": str(paths.model_dir),
    "tensorboard_logdir": str(paths.tensorboard_dir),
    "tensorboard_log_graph": False,
}

if args.epochs is not None:
    config["epochs"] = args.epochs
if args.logdir is not None:
    config["tensorboard_logdir"] = args.logdir
if args.resume is not None:
    config["resume_checkpoint"] = args.resume

model = LSTMAutoencoder(config=config)
training_started = time.perf_counter()
model.fit(train_loader, validation_sequences=normal_val_loader, early_stopping=True)
training_seconds = time.perf_counter() - training_started

model.config.update({
    "best_epoch": model.best_epoch,
    "best_validation_loss": (
        float(min(model.history["validation_loss"]))
        if model.history["validation_loss"]
        else None
    ),
    "final_training_loss": (
        float(model.history["train_loss"][-1]) if model.history["train_loss"] else None
    ),
    "training_seconds": float(training_seconds),
    "compute_resources": {
        "device": str(model.device),
        "cuda_available": bool(torch.cuda.is_available()),
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
    },
})

paths.figures_dir.mkdir(parents=True, exist_ok=True)
paths.metrics_dir.mkdir(parents=True, exist_ok=True)
model.save(paths.model_dir)
model.save_training_plot(paths.figures_dir / "training_loss.png")

val_scores_list = []
model.model.eval()
with torch.no_grad():
    for batch in val_loader:
        if isinstance(batch, (list, tuple)):
            batch = batch[0]
        batch = batch.to(model.device)
        error = model.compute_reconstruction_error(batch)
        val_scores_list.append(error)
    val_scores = np.concatenate(val_scores_list, axis=0)

window_timestamps = val_dataset.get_window_timestamps()
if len(window_timestamps) != len(val_scores):
    raise RuntimeError("Validation scores and window timestamps are misaligned.")
window_timestamps["reconstruction_error"] = val_scores
window_timestamps.to_csv(paths.metrics_dir / "lstm_validation_scores.csv", index=False)
print("Saved LSTM validation scores and model.")