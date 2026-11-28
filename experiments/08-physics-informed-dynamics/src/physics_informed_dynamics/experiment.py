"""Shared paths and data loading for Experiment 08 scripts."""

import os
from pathlib import Path

import torch

from physics_informed_dynamics.dataset import load_split
from physics_informed_dynamics.training import HISTORY_MAX, SELECTION_HORIZON, fit_train_normalizer
from physics_informed_dynamics.windows import make_windows


EXPERIMENT = Path(__file__).resolve().parents[2]
DATASET = EXPERIMENT / "data/dataset-v1"
# EXP08_RESULTS redirects all outputs (used for end-to-end dry runs).
RESULTS = Path(os.environ.get("EXP08_RESULTS", EXPERIMENT / "results"))
FINAL_SPLITS = ("test_id", "ood_mass_interp", "ood_params_extrap", "ood_initial_state",
                "ood_actions", "ood_noise", "ood_disturbance")
TRAIN_HORIZON_MAX = SELECTION_HORIZON


def training_data(train_episodes=None, dataset=DATASET):
    """Train/validation windows and the train-only normalizer (never touches test)."""
    train = train_episodes if train_episodes is not None else load_split(dataset, "train")
    validation = load_split(dataset, "validation")
    normalizer = fit_train_normalizer(train)
    return (make_windows(train, HISTORY_MAX, TRAIN_HORIZON_MAX),
            make_windows(validation, HISTORY_MAX, TRAIN_HORIZON_MAX), normalizer, train)


def set_threads(n: int) -> None:
    torch.set_num_threads(n)
    # Inter-op threads can be set once per process; pool workers are reused.
    if torch.get_num_interop_threads() != 1:
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
