"""Train every declared run of the frozen roster (train/validation data only).

uv run python experiments/08-physics-informed-dynamics/scripts/run_study.py --workers 4

A run directory holds either ``checkpoint/`` (success) or ``failure.json``.
Completed runs are skipped on restart; an interrupted run leaves neither
file and is retrained from scratch (training is deterministic per seed).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import shutil
import traceback

import numpy as np

from physics_informed_dynamics.experiment import RESULTS, set_threads
from physics_informed_dynamics.study import load_selection, roster

STUDY = RESULTS / "study-v1"
_DATA = {}


def _init(threads):
    from physics_informed_dynamics.dataset import load_split
    from physics_informed_dynamics.experiment import DATASET
    set_threads(threads)
    _DATA["train"] = load_split(DATASET, "train")
    _DATA["validation"] = load_split(DATASET, "validation")


def select_episodes(train, data: dict, seed: int):
    from physics_informed_dynamics.dataset import nested_scenario_subset
    kind = data["subset"]
    if kind == "all":
        return train
    if kind == "fraction":
        return nested_scenario_subset(train, data["fraction"], seed=seed)
    family = [e for e in train if e.meta["policy_family"] == data["family"]]
    if kind == "family":
        return family
    if kind == "matched_to_family":
        n = len({e.scenario_id for e in family})
        total = len({e.scenario_id for e in train})
        return nested_scenario_subset(train, n / total, seed=seed)
    raise ValueError(kind)


def _train(spec: dict):
    from physics_informed_dynamics.models import ModelConfig
    from physics_informed_dynamics.provenance import provenance
    from physics_informed_dynamics.training import (
        HISTORY_MAX, SELECTION_HORIZON, TrainConfig, fit_train_normalizer, save_checkpoint, train_model,
    )
    from physics_informed_dynamics.windows import make_windows

    out = STUDY / "runs" / spec["run_id"]
    if (out / "checkpoint").exists() or (out / "failure.json").exists():
        return spec["run_id"], "skipped"
    if out.exists():
        shutil.rmtree(out)  # interrupted run without a result: restart cleanly
    out.mkdir(parents=True)
    episodes = select_episodes(_DATA["train"], spec["data"], spec["train"]["seed"])
    try:
        norm = fit_train_normalizer(episodes)
        tw = make_windows(episodes, HISTORY_MAX, SELECTION_HORIZON)
        vw = make_windows(_DATA["validation"], HISTORY_MAX, SELECTION_HORIZON)
        tc = TrainConfig(**spec["train"])
        model, result = train_model(ModelConfig(**spec["model"]), tc, tw, vw, norm)
        result["summary"].update(train_episodes=len(episodes),
                                 train_scenarios=len({e.scenario_id for e in episodes}),
                                 train_transitions=int(sum(e.length for e in episodes)))
        save_checkpoint(out / "checkpoint", model, tc, result, {
            "fitted_normalizer": norm.to_dict(), "run": spec,
            "train_scenarios": sorted({e.scenario_id for e in episodes}),
            "provenance": provenance()})
        return spec["run_id"], f"ok epoch={result['summary']['selected_epoch']} " \
                               f"val={result['summary']['selected_val_rollout10']:.4f}"
    except Exception as error:
        (out / "failure.json").write_text(json.dumps(
            {"run": spec, "error": repr(error), "traceback": traceback.format_exc()}, indent=1))
        return spec["run_id"], f"FAILED {error!r}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--group", default=None)
    args = parser.parse_args()
    selection = load_selection(RESULTS / "selection.json")
    specs = [r.to_dict() for r in roster(selection) if args.group in (None, r.group)]
    STUDY.mkdir(parents=True, exist_ok=True)
    (STUDY / "roster.json").write_text(json.dumps(
        [r.to_dict() for r in roster(selection)], indent=1) + "\n")
    # Longest runs first improves packing across workers.
    specs.sort(key=lambda s: (-s["train"].get("train_horizon", 1), -(s["model"].get("history", 0))))
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.threads,)) as pool:
        futures = [pool.submit(_train, s) for s in specs]
        for i, f in enumerate(as_completed(futures), 1):
            run_id, status = f.result()
            print(f"[{i}/{len(specs)}] {run_id}: {status}", flush=True)
