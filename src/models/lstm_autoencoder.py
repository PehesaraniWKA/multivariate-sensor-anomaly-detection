"""LSTM autoencoder baseline for multivariate sensor anomaly detection."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from torch import nn
import os
from pathlib import Path
try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover - optional dependency
    SummaryWriter = None
try:
    from tqdm import tqdm
except Exception:  # pragma: no cover - optional dependency
    tqdm = None


def set_seed(seed: int) -> None:
    """Set Python, NumPy and PyTorch seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class LSTMEncoderDecoder(nn.Module):
    """Simple sequence-to-sequence LSTM autoencoder."""

    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dim: int,
        latent_dim: int,
        num_layers: int = 1,
        dropout: float = 0.0,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.num_layers = num_layers
        self.dropout = dropout

        self.encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.latent_projection = nn.Linear(hidden_dim, latent_dim)
        self.decoder_projection = nn.Linear(latent_dim, hidden_dim)
        self.decoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.output_layer = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded, _ = self.encoder(x)
        latent = self.latent_projection(encoded[:, -1, :])
        latent_rep = latent.unsqueeze(1).repeat(1, x.size(1), 1)
        decoded, _ = self.decoder(self.decoder_projection(latent_rep))
        return self.output_layer(decoded)


class LSTMAutoencoder:
    """Thin training wrapper around a simple LSTM autoencoder."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        defaults = {
            "input_dim": 1,
            "hidden_dim": 32,
            "latent_dim": 16,
            "num_layers": 1,
            "dropout": 0.0,
            "window_size": 60,
            "learning_rate": 1e-3,
            "batch_size": 32,
            "epochs": 20,
            "patience": 5,
            "random_state": 42,
            "optimizer": "adam",
            "loss": "mse",
            "checkpoint_path": "models/lstm_autoencoder",
            "device": str(self.device),
        }
        defaults.update(self.config)
        self.config = defaults

        set_seed(int(self.config.get("random_state", 42)))

        self.model = LSTMEncoderDecoder(
            input_dim=int(self.config["input_dim"]),
            hidden_dim=int(self.config["hidden_dim"]),
            latent_dim=int(self.config["latent_dim"]),
            num_layers=int(self.config["num_layers"]),
            dropout=float(self.config["dropout"]),
            device=self.device,
        ).to(self.device)

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=float(self.config["learning_rate"]),
        )
        self.criterion = nn.MSELoss()
        configured_weights = self.config.get("feature_weights")
        self.feature_weights: torch.Tensor | None = None
        if configured_weights is not None:
            weights = np.asarray(configured_weights, dtype=np.float32)
            if (
                weights.ndim != 1
                or len(weights) != int(self.config["input_dim"])
                or not np.isfinite(weights).all()
                or np.any(weights <= 0)
            ):
                raise ValueError(
                    "feature_weights must contain one finite positive weight "
                    "for each input feature."
                )
            self.feature_weights = torch.as_tensor(weights, device=self.device)
        self.history: dict[str, list[float]] = {"train_loss": [], "validation_loss": []}
        self.best_state_dict: dict[str, Any] | None = None
        self.best_epoch: int | None = None
        self.is_trained = False

    def _reconstruction_loss(
        self,
        reconstructed: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        if self.feature_weights is None:
            return self.criterion(reconstructed, target)
        squared_error = (reconstructed - target) ** 2
        return (squared_error * self.feature_weights.view(1, 1, -1)).mean()

    def forward(self, x: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Run a forward pass and return reconstructed sequences."""
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x.astype(np.float32))
        if not isinstance(x, torch.Tensor):
            raise TypeError("x must be a numpy array or torch.Tensor")
        x = x.to(self.device)
        return self.model(x)

    def compute_reconstruction_error(
        self,
        X: np.ndarray | torch.Tensor,
        *,
        reduction: str = "mean",
    ) -> np.ndarray | float:
        """Compute MSE per sequence or per-sample from reconstruction error.

        For a batch of shape (n_sequences, window_size, input_dim), we compute the
        per-sequence MSE as the mean over all timesteps and features. This gives a
        single scalar anomaly score per sequence, which is the most stable
        default for unsupervised anomaly detection. If feature weights are
        configured, they are applied before averaging to match the training loss.
        """
        x = X if isinstance(X, torch.Tensor) else torch.from_numpy(np.asarray(X, dtype=np.float32))
        x = x.to(self.device)
        recon = self.model(x)
        error = (x - recon) ** 2
        if self.feature_weights is not None:
            error = error * self.feature_weights.view(1, 1, -1)
        if reduction == "mean":
            return error.mean(dim=(1, 2)).detach().cpu().numpy()
        if reduction == "sum":
            return error.sum(dim=(1, 2)).detach().cpu().numpy()
        if reduction == "per_timestep":
            return error.mean(dim=2).detach().cpu().numpy()
        raise ValueError("reduction must be one of {'mean', 'sum', 'per_timestep'}")

    def fit(
        self,
        train_sequences: np.ndarray,
        validation_sequences: np.ndarray | None = None,
        *,
        early_stopping: bool = True,
    ) -> "LSTMAutoencoder":
        """Train the model on normal sequences while monitoring validation loss.

        Normal-data rule:
        - train only on sequences that belong to the normal operating periods
        - exclude windows overlapping known failure intervals or labeled anomalies
        - validation/test sequences are kept separate and never used to define
          the normal training set
        """
        # Accept either pre-built DataLoader objects or numpy arrays of shape
        # (n_sequences, window_size, input_dim). When a DataLoader is provided
        # we can avoid materializing all sequences in memory.
        from torch.utils.data import DataLoader

        if isinstance(train_sequences, DataLoader):
            train_loader = train_sequences
        else:
            train_sequences = np.asarray(train_sequences, dtype=np.float32)
            if train_sequences.ndim != 3:
                raise ValueError("train_sequences must have shape (n_sequences, window_size, input_dim)")
            train_loader = self._make_loader(train_sequences, shuffle=True)

        if isinstance(validation_sequences, DataLoader):
            val_loader = validation_sequences
        else:
            validation_sequences = (
                np.asarray(validation_sequences, dtype=np.float32)
                if validation_sequences is not None else None
            )
            if validation_sequences is not None and validation_sequences.ndim != 3:
                raise ValueError("validation_sequences must have shape (n_sequences, window_size, input_dim)")
            val_loader = (
                self._make_loader(validation_sequences, shuffle=False)
                if validation_sequences is not None else None
            )

        best_val_loss = np.inf
        patience_counter = 0
        n_epochs = int(self.config["epochs"])

        # Use automatic mixed precision when a CUDA device is available
        use_amp = torch.cuda.is_available()
        try:
            from torch import amp
        except Exception:  # pragma: no cover - fallback
            amp = None

        # prefer torch.amp API when available to avoid deprecation warnings
        if use_amp and amp is not None:
            scaler = amp.GradScaler("cuda")
        elif use_amp:
            scaler = torch.cuda.amp.GradScaler()
        else:
            scaler = None

        # Checkpoint & TensorBoard settings from config
        save_all_checkpoints = bool(self.config.get("save_all_checkpoints", False))
        checkpoint_every = int(self.config.get("checkpoint_every", 1))
        checkpoint_dir = Path(self.config.get("checkpoint_path", "models/lstm_autoencoder"))
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Resume from checkpoint if provided
        resume_checkpoint = self.config.get("resume_checkpoint")
        start_epoch = 1
        if resume_checkpoint:
            resume_path = Path(resume_checkpoint)
            if resume_path.exists():
                ckpt = torch.load(resume_path, map_location=self.device)
                try:
                    self.model.load_state_dict(ckpt.get("model_state_dict", ckpt))
                except Exception:
                    pass
                opt_state = ckpt.get("optimizer_state_dict")
                if opt_state is not None:
                    try:
                        self.optimizer.load_state_dict(opt_state)
                    except Exception:
                        pass
                start_epoch = int(ckpt.get("epoch", 1)) + 1

        tb_logdir = self.config.get("tensorboard_logdir")
        tb_log_graph = bool(self.config.get("tensorboard_log_graph", False))
        writer = None
        if tb_logdir and SummaryWriter is not None:
            writer = SummaryWriter(log_dir=tb_logdir)
            # optionally log the graph once
            if tb_log_graph:
                try:
                    sample = torch.zeros((1, int(self.config.get("window_size", 1)), int(self.config.get("input_dim", 1))))
                    sample = sample.to(self.device)
                    writer.add_graph(self.model, sample)
                except Exception:
                    pass

        for epoch in range(start_epoch, n_epochs + 1):
            self.model.train()
            train_loss = 0.0
            n_batches = 0
            # iterate with progress bar when available
            if tqdm is not None:
                train_iter = tqdm(train_loader, desc=f"Epoch {epoch} [train]", leave=True)
            else:
                train_iter = train_loader

            for batch in train_iter:
                # DataLoader may return a tuple (e.g., TensorDataset) or a tensor directly
                if isinstance(batch, (list, tuple)):
                    batch = batch[0]
                batch = batch.to(self.device)
                self.optimizer.zero_grad()
                if use_amp and amp is not None:
                    with amp.autocast("cuda"):
                        recon = self.model(batch)
                        loss = self._reconstruction_loss(recon, batch)
                    # scale gradients, step optimizer via scaler
                    scaler.scale(loss).backward()
                    scaler.step(self.optimizer)
                    scaler.update()
                elif use_amp:
                    # fallback to legacy API
                    with torch.cuda.amp.autocast():
                        recon = self.model(batch)
                        loss = self._reconstruction_loss(recon, batch)
                    scaler.scale(loss).backward()
                    scaler.step(self.optimizer)
                    scaler.update()
                else:
                    recon = self.model(batch)
                    loss = self._reconstruction_loss(recon, batch)
                    loss.backward()
                    self.optimizer.step()
                train_loss += loss.item()
                n_batches += 1

                # per-batch logging
                if writer is not None:
                    global_step = (epoch - 1) * max(1, n_batches) + n_batches
                    writer.add_scalar("loss/train_batch", float(loss.item()), global_step)
                    # log LR
                    try:
                        lr = self.optimizer.param_groups[0].get("lr")
                        writer.add_scalar("lr", lr, global_step)
                    except Exception:
                        pass
                    # log GPU memory if available
                    if torch.cuda.is_available():
                        try:
                            writer.add_scalar("gpu/memory_allocated_mb", torch.cuda.memory_allocated(0)/1024**2, global_step)
                            writer.add_scalar("gpu/memory_reserved_mb", torch.cuda.memory_reserved(0)/1024**2, global_step)
                        except Exception:
                            pass

            avg_train_loss = train_loss / max(1, n_batches)
            self.history["train_loss"].append(float(avg_train_loss))
            if writer is not None:
                writer.add_scalar("loss/train", float(avg_train_loss), epoch)

            if val_loader is not None:
                self.model.eval()
                val_loss = 0.0
                n_val_batches = 0
                # validation loop with progress bar when available
                if tqdm is not None:
                    val_iter = tqdm(val_loader, desc=f"Epoch {epoch} [val]", leave=True)
                else:
                    val_iter = val_loader

                with torch.no_grad():
                    for batch in val_iter:
                        if isinstance(batch, (list, tuple)):
                            batch = batch[0]
                        batch = batch.to(self.device)
                        if use_amp and amp is not None:
                            with amp.autocast("cuda"):
                                recon = self.model(batch)
                                loss = self._reconstruction_loss(recon, batch)
                        elif use_amp:
                            with torch.cuda.amp.autocast():
                                recon = self.model(batch)
                                loss = self._reconstruction_loss(recon, batch)
                        else:
                            recon = self.model(batch)
                            loss = self._reconstruction_loss(recon, batch)
                        val_loss += loss.item()
                        n_val_batches += 1
                avg_val_loss = val_loss / max(1, n_val_batches)
                self.history["validation_loss"].append(float(avg_val_loss))

                if writer is not None:
                    writer.add_scalar("loss/validation", float(avg_val_loss), epoch)

            # per-epoch checkpoint saving
            if save_all_checkpoints and (epoch % checkpoint_every == 0):
                ckpt_path = checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "history": self.history,
                }, ckpt_path)

            # Print per-epoch summary (train/validation loss)
            print(f"Epoch {epoch}/{n_epochs} - train_loss={avg_train_loss:.6f}", end="")
            if val_loader is not None:
                print(f" val_loss={avg_val_loss:.6f}")
                # update best/early stopping using validation loss
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    self.best_state_dict = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                    self.best_epoch = epoch
                    patience_counter = 0
                    # save checkpoint for this epoch
                    if save_all_checkpoints and (epoch % checkpoint_every == 0):
                        ckpt_path = checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
                        torch.save({
                            "epoch": epoch,
                            "model_state_dict": self.model.state_dict(),
                            "optimizer_state_dict": self.optimizer.state_dict(),
                            "history": self.history,
                        }, ckpt_path)
                elif early_stopping:
                    patience_counter += 1
                    if patience_counter >= int(self.config.get("patience", 5)):
                        break
            else:
                print("")
                # no validation loader: mirror train loss into validation history
                self.history["validation_loss"].append(float(avg_train_loss))

        if self.best_state_dict is not None:
            self.model.load_state_dict(self.best_state_dict)
        self.is_trained = True

        # Save final checkpoint if requested (epoch-number None indicates final)
        if save_all_checkpoints:
            final_path = checkpoint_dir / f"checkpoint_epoch_final.pt"
            torch.save({
                "epoch": self.best_epoch or n_epochs,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "history": self.history,
            }, final_path)

        if writer is not None:
            writer.flush()
            writer.close()
        return self

    def _make_loader(self, sequences: np.ndarray, *, shuffle: bool) -> torch.utils.data.DataLoader:
        dataset = torch.utils.data.TensorDataset(torch.from_numpy(sequences.astype(np.float32)))
        return torch.utils.data.DataLoader(
            dataset,
            batch_size=int(self.config["batch_size"]),
            shuffle=shuffle,
        )

    def save(self, path: str | Path) -> Path:
        """Persist model weights and metadata needed for later reload."""
        dir_path = Path(path)
        dir_path.mkdir(parents=True, exist_ok=True)

        torch.save(self.model.state_dict(), dir_path / "model_state_dict.pt")
        with open(dir_path / "config.json", "w", encoding="utf-8") as f:
            json.dump(self.config, f, indent=2, sort_keys=True)

        history_path = dir_path / "training_history.json"
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)

        return dir_path

    @classmethod
    def load(cls, path: str | Path) -> "LSTMAutoencoder":
        """Reload a saved model and config from disk."""
        dir_path = Path(path)
        with open(dir_path / "config.json", "r", encoding="utf-8") as f:
            config = json.load(f)

        model = cls(config=config)
        model.model.load_state_dict(torch.load(dir_path / "model_state_dict.pt", map_location=model.device))
        model.model.eval()
        model.is_trained = True

        history_path = dir_path / "training_history.json"
        if history_path.exists():
            with open(history_path, "r", encoding="utf-8") as f:
                model.history = json.load(f)
        return model

    def save_training_plot(self, path: str | Path) -> Path:
        """Plot training and validation loss curves as a PNG."""
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("matplotlib is required to save training-loss plots") from exc

        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        plt.figure(figsize=(8, 5))
        epochs = list(range(1, len(self.history["train_loss"]) + 1))
        plt.plot(epochs, self.history["train_loss"], label="train loss")
        plt.plot(epochs, self.history["validation_loss"], label="validation loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("LSTM Autoencoder training history")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_path, dpi=200)
        plt.close()
        return output_path


__all__ = ["LSTMAutoencoder", "LSTMEncoderDecoder", "set_seed"]
