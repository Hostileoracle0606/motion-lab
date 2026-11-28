"""Final evaluation of baselines and every trained run on validation, test and OOD.

Requires the frozen results/selection.json. Writes results/eval-v1/:
  <split>/windows.npz         scenario cluster ids + region masks (+ shared truths)
  <split>/<predictor>.npz     per-window errors (baselines and `main` runs only)
  summary.json                per-predictor, per-split metrics for every run

One-step membership: every start t in [16, T-1] (stride 1).
Rollout membership:  starts t in [16, T-100] (stride 5) -- episodes shorter
than 116 steps contribute no rollout windows. Both memberships are shared
by every predictor, so comparisons are paired.

uv run python experiments/08-physics-informed-dynamics/scripts/evaluate.py --final
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from physics_informed_dynamics.dataset import load_split
from physics_informed_dynamics.evaluation import (
    BASELINES, REFERENCES, baseline_rollout, saturate, model_rollout, region_masks, summarize, true_future,
)
from physics_informed_dynamics.experiment import DATASET, FINAL_SPLITS, RESULTS, set_threads
from physics_informed_dynamics.provenance import provenance
from physics_informed_dynamics.study import load_selection
from physics_informed_dynamics.training import HISTORY_MAX, load_checkpoint
from physics_informed_dynamics.windows import make_windows

ROLLOUT_H, ROLLOUT_STRIDE = 100, 5
OUT = RESULTS / "eval-v1"


def errors_record(one_pred, one_true, roll_pred, roll_true):
    one_err = saturate(one_pred)[:, 0] - one_true[:, 0]
    roll_err = saturate(roll_pred) - roll_true
    step_rmse = np.sqrt(np.nanmean(roll_err ** 2, axis=0))  # [H,2] compounding curve
    summary = {"one_step": summarize(saturate(one_pred) - one_true, one_pred, horizons=(1,))["1"],
               "rollout": summarize(roll_err, roll_pred),
               "rollout_step_rmse": step_rmse.tolist()}
    arrays = {"one_step_sq": (one_err ** 2).astype(np.float32),
              "rollout_sq": (roll_err[:, [0, 4, 9, 24, 49, 99]] ** 2).astype(np.float32),
              "rollout_diverged": (~np.isfinite(roll_pred).all(2) |
                                   (np.abs(roll_err[..., 0]) > 0.5)).any(1)}
    return summary, arrays


def region_summary(one_sq, masks):
    return {name: {"n": int(m.sum()),
                   "position_rmse": float(np.sqrt(np.nanmean(one_sq[m, 0]))) if m.any() else None,
                   "velocity_rmse": float(np.sqrt(np.nanmean(one_sq[m, 1]))) if m.any() else None}
            for name, m in masks.items()}


def evaluate_split(split: str, threads: int, baselines_only: bool) -> dict:
    """Evaluate one split; baseline results are cached in <split>/baselines.json.

    Baselines do not depend on any trained model, so they can be computed
    while training is still running (``--baselines-only``) and reused.
    """
    set_threads(threads)
    episodes = load_split(DATASET, split)
    one = make_windows(episodes, HISTORY_MAX, 1)
    roll = make_windows(episodes, HISTORY_MAX, ROLLOUT_H, stride=ROLLOUT_STRIDE)
    d = OUT / split
    d.mkdir(parents=True, exist_ok=True)
    scen = {s: i for i, s in enumerate(sorted({e.scenario_id for e in episodes}))}
    masks = region_masks(one)
    np.savez(d / "windows.npz",
             one_cluster=np.array([scen[episodes[i].scenario_id] for i in one.episode_index]),
             roll_cluster=np.array([scen[episodes[i].scenario_id] for i in roll.episode_index]),
             **{f"region:{k}": v for k, v in masks.items()})
    one_true, roll_true = true_future(one, 1), true_future(roll, ROLLOUT_H)
    entry = {"one_step_windows": len(one), "rollout_windows": len(roll),
             "scenarios": len(scen), "episodes": len(episodes), "predictors": {}}
    cache = d / "baselines.json"
    if cache.exists():
        entry["predictors"].update(json.loads(cache.read_text()))
    else:
        cached = {}
        for name in BASELINES + REFERENCES:
            s, arrays = errors_record(baseline_rollout(name, one, 1), one_true,
                                      baseline_rollout(name, roll, ROLLOUT_H), roll_true)
            s["regions"] = region_summary(arrays["one_step_sq"], masks)
            cached[name] = {"kind": "reference" if name in REFERENCES else "baseline", **s}
            np.savez(d / f"{name}.npz", **arrays)
        cache.write_text(json.dumps(cached) + "\n")
        entry["predictors"].update(cached)
    if baselines_only:
        return entry
    runs = sorted(p.parent for p in (RESULTS / "study-v1/runs").glob("**/checkpoint/config.json"))
    for run in runs:
        run_id = str(run.parent.relative_to(RESULTS / "study-v1/runs"))
        model, meta = load_checkpoint(run)
        s, arrays = errors_record(model_rollout(model, one, 1), one_true,
                                  model_rollout(model, roll, ROLLOUT_H), roll_true)
        s["regions"] = region_summary(arrays["one_step_sq"], masks)
        entry["predictors"][run_id] = {"kind": "learned", "group": meta["run"]["group"],
                                       "parameters": model.parameter_count(), **s}
        if run_id.startswith("main/"):
            np.savez(d / f"{run_id.replace('/', '__')}.npz", **arrays)
    print(f"{split}: {len(one)} one-step, {len(roll)} rollout windows, {len(runs)} runs", flush=True)
    return entry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true", help="permit reading test/OOD splits")
    parser.add_argument("--workers", type=int, default=4, help="splits evaluated in parallel")
    parser.add_argument("--threads", type=int, default=2, help="torch threads per worker")
    parser.add_argument("--baselines-only", action="store_true",
                        help="compute and cache model-independent baselines only")
    parser.add_argument("--splits", nargs="*", default=None)
    args = parser.parse_args()
    if not args.final:
        raise SystemExit("final evaluation reads test/OOD data: pass --final after freezing selection")
    selection = load_selection(RESULTS / "selection.json")
    splits = args.splits or ["validation", *FINAL_SPLITS]
    with ProcessPoolExecutor(args.workers) as pool:
        entries = dict(zip(splits, pool.map(evaluate_split, splits, [args.threads] * len(splits),
                                            [args.baselines_only] * len(splits))))
    if args.baselines_only:
        print("baselines cached for", ", ".join(splits))
        return
    roster = json.loads((RESULTS / "study-v1/roster.json").read_text())
    runs = list((RESULTS / "study-v1/runs").glob("**/checkpoint/config.json"))
    failures = sorted(str(p.parent.relative_to(RESULTS / "study-v1/runs"))
                      for p in (RESULTS / "study-v1/runs").glob("**/failure.json"))
    summary = {"selection_sha": selection["provenance"]["git_commit"],
               "declared_runs": len(roster), "trained_runs": len(runs),
               "failed_runs": failures, "provenance": provenance(), "splits": entries}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
