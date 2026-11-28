"""Seeded random search with successive halving, using validation data only.

Every trial at every rung is retained (including failures) so the search
is auditable. Survivors are retrained from scratch at the next rung's epoch
budget, so each reported score comes from a complete learning-rate schedule.
"""

import json
import math
import traceback

import numpy as np

from physics_informed_dynamics.models import ModelConfig
from physics_informed_dynamics.training import TrainConfig, train_model


def sample_trial(family: str, rng: np.random.Generator) -> tuple[dict, dict]:
    model = {
        "family": family,
        "hidden": int(rng.choice([32, 64, 128, 256])),
        "depth": int(rng.choice([2, 3, 4])),
    }
    if family == "history":
        model["history"] = int(rng.choice([4, 8, 16]))
        model["context"] = int(rng.choice([8, 16, 32]))
    train = {
        "learning_rate": float(10 ** rng.uniform(math.log10(3e-4), math.log10(5e-3))),
        "weight_decay": float(10 ** rng.uniform(-7, -3)),
        "batch_size": int(rng.choice([128, 256, 512])),
    }
    return model, train


def successive_halving(family: str, train_windows, val_windows, normalizer, *, trials: int = 16,
                       rungs=(8, 16, 32), keep: float = 0.5, seed: int = 0, device: str = "cpu",
                       log=print, journal=None) -> dict:
    """``journal``: optional JSONL path; completed (trial, rung) records are reused.

    Trials are deterministic given (config, seed), so reusing a journaled
    record is equivalent to recomputing it; partial trials are never resumed.
    """
    done = {}
    if journal is not None and journal.exists():
        for line in journal.read_text().splitlines():
            if line.endswith("}"):
                r = json.loads(line)
                done[(r["trial"], r["rung"])] = r
    rng = np.random.default_rng([seed, sum(map(ord, family))])
    candidates = [dict(trial=i, model=m, train=t) for i, (m, t) in
                  enumerate(sample_trial(family, rng) for _ in range(trials))]
    records = []
    alive = candidates
    for rung, epochs in enumerate(rungs):
        scored = []
        for c in alive:
            if (c["trial"], rung) in done:
                record = done[(c["trial"], rung)]
                records.append(record)
                scored.append(record)
                continue
            try:
                mc = ModelConfig(**c["model"])
                tc = TrainConfig(**c["train"], max_epochs=epochs, patience=epochs, seed=seed, device=device)
                _, result = train_model(mc, tc, train_windows, val_windows, normalizer)
                score = result["summary"]["selected_val_rollout10"]
                status = "ok" if math.isfinite(score) else "nonfinite"
                summary = result["summary"]
            except Exception as error:  # keep failures as evidence
                score, status, summary = math.inf, f"failed: {error!r}", None
                traceback.print_exc()
            record = {**c, "rung": rung, "epochs": epochs, "val_rollout10": score,
                      "status": status, "summary": summary}
            records.append(record)
            scored.append(record)
            if journal is not None:
                with journal.open("a") as fh:
                    fh.write(json.dumps(record) + "\n")
            log(f"[{family}] rung {rung} trial {c['trial']:2d} val={score:.4f} {c['model']} {c['train']}")
        scored.sort(key=lambda r: (r["val_rollout10"], r["trial"]))
        survivors = max(1, int(len(scored) * keep)) if rung < len(rungs) - 1 else 1
        alive = [{k: r[k] for k in ("trial", "model", "train")} for r in scored[:survivors]]
    best = alive[0]
    best_record = min((r for r in records if r["rung"] == len(rungs) - 1), key=lambda r: r["val_rollout10"])
    return {"family": family, "trials": trials, "rungs": list(rungs), "seed": seed,
            "selection_metric": "validation 10-step rollout loss (normalized by train delta std)",
            "best": {**best, "val_rollout10": best_record["val_rollout10"]}, "records": records}
