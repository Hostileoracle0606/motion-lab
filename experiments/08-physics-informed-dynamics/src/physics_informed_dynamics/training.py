"""Config-driven training with early stopping, diagnostics and checkpoints.

Loss for every family is the mean squared error of the *physical* predicted
state, divided per component by the train-split one-step delta std, so the
objective is identical across families and only the parameterization differs.
With ``train_horizon > 1`` the model is rolled out autoregressively over
recorded actions (backpropagation through the rollout); targets are observed
(noisy) states, never fed back as inputs.

Checkpoint selection uses only validation data: the epoch with the lowest
validation 10-step rollout loss (earliest on ties).
"""

from dataclasses import asdict, dataclass, replace
import copy
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from physics_informed_dynamics.models import DynamicsModel, ModelConfig, Normalizer, fit_normalizer
from physics_informed_dynamics.windows import WindowSet, transitions


HISTORY_MAX = 16       # matched start membership for all families
SELECTION_HORIZON = 10


@dataclass(frozen=True)
class TrainConfig:
    learning_rate: float = 2e-3
    weight_decay: float = 1e-5
    batch_size: int = 256
    max_epochs: int = 40
    patience: int = 8
    train_horizon: int = 1
    grad_clip: float = 10.0
    seed: int = 0
    device: str = "cpu"
    updates_per_epoch: int | None = None   # fixed update budget (None = one pass)

    def to_dict(self) -> dict:
        return asdict(self)


def loss_scale(normalizer: Normalizer) -> torch.Tensor:
    return torch.as_tensor(normalizer.delta_std, dtype=torch.float32)


def rollout_loss(model, windows: WindowSet, idx, horizon: int, scale, target="obs", device="cpu"):
    obs_h, act_h, fut, tgt = windows.batch(idx, model.config.history, horizon, target)
    pred = model.rollout(obs_h.to(device), act_h.to(device), fut.to(device))
    return (((pred - tgt.to(device)) / scale.to(device)) ** 2).mean()


@torch.no_grad()
def evaluate_loss(model, windows: WindowSet, horizon: int, scale, device="cpu", batch=4096) -> float:
    model.eval()
    total, count = 0.0, 0
    for start in range(0, len(windows), batch):
        idx = torch.arange(start, min(start + batch, len(windows)))
        total += float(rollout_loss(model, windows, idx, horizon, scale, device=device)) * len(idx)
        count += len(idx)
    return total / count


def train_model(model_config: ModelConfig, train_config: TrainConfig, train_windows: WindowSet,
                val_windows: WindowSet, normalizer: Normalizer, *, log=None,
                prune_callback=None) -> tuple[DynamicsModel, dict]:
    """Train one model; return the validation-selected model and its history."""
    torch.manual_seed(train_config.seed)
    torch.use_deterministic_algorithms(True)
    device = train_config.device
    model = DynamicsModel(model_config, normalizer).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_config.learning_rate,
                                  weight_decay=train_config.weight_decay)
    n = len(train_windows)
    per_epoch = train_config.updates_per_epoch or math.ceil(n / train_config.batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=train_config.max_epochs * per_epoch)
    scale = loss_scale(normalizer)
    generator = torch.Generator().manual_seed(100_000 + train_config.seed)
    history = []
    best, best_state, best_epoch, stale = math.inf, None, -1, 0
    started = time.perf_counter()
    for epoch in range(1, train_config.max_epochs + 1):
        model.train()
        order = torch.randperm(n, generator=generator)
        if per_epoch * train_config.batch_size > n:  # small subsets: resample with new perms
            order = torch.cat([order] + [torch.randperm(n, generator=generator)
                                         for _ in range(math.ceil(per_epoch * train_config.batch_size / n))])
        losses, grads = [], []
        for b in range(per_epoch):
            idx = order[b * train_config.batch_size:(b + 1) * train_config.batch_size]
            loss = rollout_loss(model, train_windows, idx, train_config.train_horizon, scale, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip))
            if not math.isfinite(grad):
                raise FloatingPointError(f"non-finite gradient at epoch {epoch}")
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
            grads.append(grad)
        val_one = evaluate_loss(model, val_windows, 1, scale, device)
        val_sel = evaluate_loss(model, val_windows, SELECTION_HORIZON, scale, device)
        record = {
            "epoch": epoch, "train_loss": float(np.mean(losses)), "val_one_step": val_one,
            "val_rollout10": val_sel, "grad_norm_mean": float(np.mean(grads)),
            "grad_norm_max": float(np.max(grads)),
            "clipped_fraction": float(np.mean(np.array(grads) > train_config.grad_clip)),
            "lr": scheduler.get_last_lr()[0], "elapsed_s": time.perf_counter() - started,
        }
        history.append(record)
        if log:
            log(record)
        if val_sel < best:
            best, best_epoch, stale = val_sel, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if prune_callback and prune_callback(epoch, val_sel):
            break
        if stale >= train_config.patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    summary = {
        "selected_epoch": best_epoch, "selected_val_rollout10": best,
        "epochs_run": len(history), "parameters": model.parameter_count(),
        "train_windows": n, "updates": len(history) * per_epoch,
        "train_seconds": time.perf_counter() - started,
    }
    return model, {"history": history, "summary": summary}


def fit_train_normalizer(train_episodes) -> Normalizer:
    return fit_normalizer(*transitions(train_episodes))


def save_checkpoint(path: Path, model: DynamicsModel, train_config: TrainConfig, result: dict,
                    extra: dict) -> None:
    path.mkdir(parents=True, exist_ok=False)
    torch.save(model.state_dict(), path / "weights.pt")
    (path / "config.json").write_text(json.dumps({
        "model": model.config.to_dict(), "train": train_config.to_dict(),
        "normalizer": model.normalizer.to_dict() if model.config.normalize else None,
        "fitted_normalizer": extra.pop("fitted_normalizer"), **extra,
    }, indent=1, sort_keys=True))
    (path / "history.json").write_text(json.dumps(result, indent=1))


def load_checkpoint(path: Path, device: str = "cpu") -> tuple[DynamicsModel, dict]:
    meta = json.loads((path / "config.json").read_text())
    normalizer = Normalizer.from_dict(meta["fitted_normalizer"])
    model = DynamicsModel(ModelConfig(**meta["model"]), normalizer)
    model.load_state_dict(torch.load(path / "weights.pt", map_location=device, weights_only=True))
    return model.to(device).eval(), meta
