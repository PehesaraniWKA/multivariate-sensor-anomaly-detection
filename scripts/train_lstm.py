#!/usr/bin/env python3
# scripts/train_lstm.py
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data.loader import load_config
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
    p.add_argument("--num-workers", type=int, default=0, help="DataLoader worker count")
    p.add_argument("--logdir", type=str, default=None, help="TensorBoard logdir override")
    return p.parse_args()


args = parse_args()
root = Path(__file__).resolve().parents[1]
cfg = load_config(root / "configs" / "config.yaml")

summary = json.load(open(root / "results" / "metrics" / "preprocessing_summary.json"))
features = summary["selected_numeric_features"]

train_df = pd.read_csv(root / "data" / "processed" / "train.csv", parse_dates=["timestamp"])
val_df = pd.read_csv(root / "data" / "processed" / "validation.csv", parse_dates=["timestamp"])

window_size = compute_default_window_size()
stride = args.stride if args.stride is not None else int((cfg.get("lstm") or {}).get("stride", 1))
batch_size = args.batch_size if args.batch_size is not None else int((cfg.get("lstm") or {}).get("batch_size", 64))
patience = args.patience if args.patience is not None else int((cfg.get("lstm") or {}).get("patience", 8))
num_workers = args.num_workers if args.num_workers is not None else int((cfg.get("lstm") or {}).get("num_workers", 0))

train_dataset = WindowDataset(
    train_df,
    feature_columns=features,
    timestamp_column="timestamp",
    window_size=window_size,
    stride=stride,
    failure_windows=DOCUMENTED_FAILURE_REPORTS,
)
val_dataset = WindowDataset(
    val_df,
    feature_columns=features,
    timestamp_column="timestamp",
    window_size=window_size,
    stride=stride,
)

train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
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
    "hidden_dim": 64,
    "latent_dim": 16,
    "num_layers": 1,
    "dropout": 0.0,
    "batch_size": batch_size,
    "learning_rate": 1e-3,
    "epochs": int((cfg.get("lstm") or {}).get("epochs", 20)),
    "patience": patience,
    "random_state": 42,
    "window_size": window_size,
    "save_all_checkpoints": bool(args.save_all_checkpoints or (cfg.get("lstm") or {}).get("save_all_checkpoints", False)),
    "checkpoint_every": 1,
    "checkpoint_path": str(root / "models" / "lstm_autoencoder"),
    "tensorboard_logdir": str(root / "results" / "tensorboard"),
    "tensorboard_log_graph": False,
}

if args.epochs is not None:
    config["epochs"] = args.epochs
if args.logdir is not None:
    config["tensorboard_logdir"] = args.logdir
if args.resume is not None:
    config["resume_checkpoint"] = args.resume

model = LSTMAutoencoder(config=config)
model.fit(train_loader, validation_sequences=val_loader, early_stopping=True)

out_model_dir = root / "models" / "lstm_autoencoder"
model.save(out_model_dir)
model.save_training_plot(root / "results" / "figures" / "lstm" / "training_loss.png")

val_scores_list = []
model.model.eval()
with torch.no_grad():
    for batch in val_loader:
        if isinstance(batch, (list, tuple)):
            batch = batch[0]
        batch = batch.to(model.device)
        recon = model.model(batch)
        error = ((batch - recon) ** 2).mean(dim=(1, 2)).detach().cpu().numpy()
        val_scores_list.append(error)
    if val_scores_list:
        val_scores = np.concatenate(val_scores_list, axis=0)
    else:
        val_scores = np.empty((0,))
np.savetxt(root / "results" / "metrics" / "lstm_validation_scores.csv", val_scores, delimiter=",")
print("Saved LSTM validation scores and model.")