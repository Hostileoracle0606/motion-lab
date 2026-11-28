"""Paired comparisons used by RESUME_EVIDENCE.md that the main report omits.

Reloads saved checkpoints, predicts on the same test windows as evaluate.py
(scoring with the same envelope saturation), averages squared errors over
the declared seeds, and runs the paired scenario-cluster bootstrap.

uv run python experiments/08-physics-informed-dynamics/scripts/supplementary.py --final
"""
import argparse
import json

import numpy as np

from physics_informed_dynamics.dataset import load_split
from physics_informed_dynamics.evaluation import model_rollout, saturate, true_future
from physics_informed_dynamics.experiment import DATASET, FINAL_SPLITS, RESULTS, set_threads
from physics_informed_dynamics.provenance import provenance
from physics_informed_dynamics.stats import paired_relative_reduction
from physics_informed_dynamics.study import AUX_SEEDS, MAIN_SEEDS, load_selection
from physics_informed_dynamics.training import HISTORY_MAX, load_checkpoint
from physics_informed_dynamics.windows import make_windows

RUNS = RESULTS / "study-v1/runs"


def sq_errors(prefix, seeds, windows, truth, horizon_index, component):
    """Seed-averaged squared error per window for one horizon/component."""
    out = []
    for s in seeds:
        model, _ = load_checkpoint(RUNS / f"{prefix}/s{s}/checkpoint")
        pred = model_rollout(model, windows, truth.shape[1])
        out.append((saturate(pred)[:, horizon_index, component] - truth[:, horizon_index, component]) ** 2)
    return np.mean(out, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    if not args.final:
        raise SystemExit("reads test/OOD splits: pass --final")
    load_selection(RESULTS / "selection.json")
    set_threads(8)
    results = {}
    comparisons = [
        # (name, model prefix, model seeds, baseline prefix, baseline seeds)
        ("history_vs_delta", "main/history", MAIN_SEEDS, "main/delta", MAIN_SEEDS),
        ("history_vs_physics", "main/history", MAIN_SEEDS, "main/physics", MAIN_SEEDS),
        ("history_10pct_vs_delta_full", "sample/history/f010", AUX_SEEDS, "main/delta", AUX_SEEDS),
        ("physics_h10_vs_physics_h1", "ablation/physics-train-horizon-10", AUX_SEEDS, "main/physics", AUX_SEEDS),
        ("physics_h10_vs_delta_h10", "ablation/physics-train-horizon-10", AUX_SEEDS, "main/delta", AUX_SEEDS),
        ("mixed_vs_single_policy", "ablation/physics-mixed-matched", AUX_SEEDS,
         "ablation/physics-single-policy", AUX_SEEDS),
    ]
    for split in FINAL_SPLITS:
        episodes = load_split(DATASET, split)
        # Same membership as evaluate.py's rollout windows (starts t <= T-100, stride 5).
        windows = make_windows(episodes, HISTORY_MAX, 100, stride=5)
        truth = true_future(windows, 10)
        scen = {s: i for i, s in enumerate(sorted({e.scenario_id for e in episodes}))}
        clusters = np.array([scen[episodes[i].scenario_id] for i in windows.episode_index])
        split_out = {"windows": len(windows), "scenarios": len(scen)}
        for name, a, sa, b, sb in comparisons:
            if split != "test_id" and name not in ("history_vs_delta", "history_vs_physics"):
                continue
            ea = sq_errors(a, sa, windows, truth, 9, 0)
            eb = sq_errors(b, sb, windows, truth, 9, 0)
            r = paired_relative_reduction(ea, eb, clusters)
            r.update(model=a, model_seeds=list(sa), baseline=b, baseline_seeds=list(sb),
                     model_rmse=float(np.sqrt(ea.mean())), baseline_rmse=float(np.sqrt(eb.mean())),
                     metric="10-step position RMSE (rad), seed-averaged squared error")
            split_out[name] = r
            print(f"{split:18s} {name:30s} {100 * r['estimate']:6.1f}% "
                  f"[{100 * r['ci_low']:.1f}, {100 * r['ci_high']:.1f}]", flush=True)
        results[split] = split_out
    out = RESULTS / "report-v1/supplementary.json"
    out.write_text(json.dumps({"comparisons": results, "provenance": provenance(),
                               "windows": "evaluate.py rollout membership: starts t in [16, T-100], stride 5; horizon 10"}, indent=1) + "\n")


if __name__ == "__main__":
    main()
