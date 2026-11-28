"""Freeze per-family hyperparameters and loss design from validation only.

1. Hyperparameters: the successive-halving winner of each family.
2. Loss design: retrain each winner with one-step and 10-step rollout loss
   (seed 0, final schedule) and keep the lower validation 10-step loss.

Writes results/selection.json with ``frozen: true``. Only after this file
exists may scripts/evaluate.py read test or OOD splits.
"""
import argparse
import json
import math

from physics_informed_dynamics.experiment import RESULTS, set_threads, training_data
from physics_informed_dynamics.models import ModelConfig
from physics_informed_dynamics.provenance import provenance
from physics_informed_dynamics.training import TrainConfig, train_model

TRAIN_COMMON = {"max_epochs": 40, "patience": 40,  # amended 2026-11-28 (was 8)
                "grad_clip": 10.0, "device": "cpu"}

parser = argparse.ArgumentParser()
parser.add_argument("--threads", type=int, default=8)
args = parser.parse_args()
out = RESULTS / "selection.json"
if out.exists():
    raise SystemExit("selection already frozen")
set_threads(args.threads)
tw, vw, norm, _ = training_data()
families, decisions = {}, {}
for fam in ("direct", "delta", "physics", "history"):
    best = json.loads((RESULTS / "hpo-v1" / f"{fam}.json").read_text())["best"]
    scores = {}
    for horizon in (1, 10):
        tc = TrainConfig(**best["train"], **TRAIN_COMMON, train_horizon=horizon, seed=0)
        _, result = train_model(ModelConfig(**best["model"]), tc, tw, vw, norm)
        scores[horizon] = result["summary"]["selected_val_rollout10"]
        print(fam, horizon, scores[horizon], result["summary"]["selected_epoch"], flush=True)
    chosen = min(scores, key=lambda h: (scores[h], h))
    families[fam] = {
        "model": best["model"], "train": {**best["train"], "train_horizon": chosen},
        "full_data_updates_per_epoch": math.ceil(len(tw) / best["train"]["batch_size"]),
        "hpo_val_rollout10": best["val_rollout10"],
    }
    decisions[fam] = {"val_rollout10_by_train_horizon": scores, "chosen_train_horizon": chosen}
out.write_text(json.dumps({
    "frozen": True, "families": families, "train_common": TRAIN_COMMON,
    "loss_design_decisions": decisions,
    "rule": "lowest validation 10-step rollout loss; test/OOD splits unread",
    "provenance": provenance(),
}, indent=1) + "\n")
print(json.dumps(decisions, indent=1))
