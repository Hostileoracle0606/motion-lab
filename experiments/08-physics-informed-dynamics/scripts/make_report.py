"""Aggregate saved evaluation, control and benchmark artifacts into the report.

Reads only saved files (no training, inference or simulation). Writes
results/report-v1/{results.json, tables.md, *.png}.

Statistics: learned metrics are reported as mean +/- sample std over the
declared seeds. Confidence intervals are 95% scenario-cluster bootstraps
(2000 draws) on the per-window squared error averaged over seeds, paired
against the same windows of the baseline.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from physics_informed_dynamics.experiment import DATASET, FINAL_SPLITS, RESULTS
from physics_informed_dynamics.stats import bootstrap_rmse, paired_relative_reduction, seed_summary
from physics_informed_dynamics.study import AUX_SEEDS, FRACTIONS, MAIN_SEEDS, WIDTHS

EVAL = RESULTS / "eval-v1"
OUT = RESULTS / "report-v1"
FAMILIES = ("direct", "delta", "physics", "history")
LABEL = {"direct": "Direct MLP", "delta": "Delta MLP", "physics": "Physics residual",
         "history": "History residual (GRU)", "no_change": "No change",
         "constant_velocity": "Constant velocity", "rk4_nominal": "RK4 (nominal)",
         "mujoco_nominal": "MuJoCo (nominal)", "mujoco_oracle": "MuJoCo oracle (true params)"}
HORIZON_INDEX = {1: 0, 5: 1, 10: 2, 25: 3, 50: 4, 100: 5}
COLORS = {"direct": "#8c6bb1", "delta": "#41ab5d", "physics": "#2171b5", "history": "#d94801",
          "rk4_nominal": "#555555", "mujoco_nominal": "#999999", "mujoco_oracle": "#cccccc",
          "no_change": "#bbbbbb", "constant_velocity": "#dddddd"}


def load(split, name):
    return np.load(EVAL / split / f"{name.replace('/', '__')}.npz")


def seed_mean_sq(split, family, key, index=None):
    arrs = [load(split, f"main/{family}/s{s}")[key] for s in MAIN_SEEDS]
    arrs = [a if index is None else a[:, index] for a in arrs]
    return np.mean(arrs, axis=0)


def metric(summary, split, pid, path):
    node = summary["splits"][split]["predictors"].get(pid)
    for key in path:
        if node is None:
            return None
        node = node[key]
    return node


def seeds_metric(summary, split, prefix, seeds, path):
    vals = [metric(summary, split, f"{prefix}/s{s}", path) for s in seeds]
    vals = [v for v in vals if v is not None]
    return seed_summary(vals) if vals else None


def fmt(s, digits=4):
    if s is None:
        return "n/a"
    if isinstance(s, dict):
        return f"{s['mean']:.{digits}f} ± {s['std']:.{digits}f}"
    return f"{s:.{digits}f}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = json.loads((EVAL / "summary.json").read_text())
    selection = json.loads((RESULTS / "selection.json").read_text())
    results = {"selection": selection["families"], "loss_design": selection["loss_design_decisions"],
               "declared_runs": summary["declared_runs"], "trained_runs": summary["trained_runs"],
               "failed_runs": summary["failed_runs"]}
    md = []
    baselines = ["no_change", "constant_velocity", "rk4_nominal", "mujoco_nominal", "mujoco_oracle"]

    # ---------------- Experiment A: predictive accuracy (test_id) -------------
    split = "test_id"
    clusters_one = np.load(EVAL / split / "windows.npz")["one_cluster"]
    clusters_roll = np.load(EVAL / split / "windows.npz")["roll_cluster"]
    exp_a = {}
    md += ["## Experiment A — one-step accuracy on held-out in-distribution scenarios (`test_id`)", "",
           f"{summary['splits'][split]['scenarios']} scenarios, {summary['splits'][split]['episodes']} episodes, "
           f"{summary['splits'][split]['one_step_windows']} one-step windows (correlated within episodes).", "",
           "| Predictor | Pos RMSE (rad) | Vel RMSE (rad/s) | Pos MAE | Vel MAE | Pos max | Vel max |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for b in baselines:
        o = metric(summary, split, b, ["one_step"])
        exp_a[b] = o
        md.append(f"| {LABEL[b]} | {o['position_rmse']:.2e} | {o['velocity_rmse']:.4f} | {o['position_mae']:.2e} | "
                  f"{o['velocity_mae']:.4f} | {o['position_max']:.3f} | {o['velocity_max']:.3f} |")
    for fam in FAMILIES:
        g = {k: seeds_metric(summary, split, f"main/{fam}", MAIN_SEEDS, ["one_step", k]) for k in
             ("position_rmse", "velocity_rmse", "position_mae", "velocity_mae", "position_max", "velocity_max")}
        exp_a[fam] = g
        md.append(f"| {LABEL[fam]} (5 seeds) | {g['position_rmse']['mean']:.2e} | {fmt(g['velocity_rmse'])} | "
                  f"{g['position_mae']['mean']:.2e} | {fmt(g['velocity_mae'])} | {g['position_max']['mean']:.3f} | "
                  f"{g['velocity_max']['mean']:.3f} |")
    md += ["", "Relative one-step **velocity** RMSE reduction (seed-averaged squared error, paired "
           "scenario-cluster bootstrap 95% CI):", "", "| Model | vs RK4 nominal | vs MuJoCo nominal |",
           "| --- | ---: | ---: |"]
    rel_a = {}
    for fam in FAMILIES:
        sq = seed_mean_sq(split, fam, "one_step_sq")[:, 1]
        row = {}
        for b in ("rk4_nominal", "mujoco_nominal"):
            row[b] = paired_relative_reduction(sq, load(split, b)["one_step_sq"][:, 1], clusters_one)
        rel_a[fam] = row
        md.append(f"| {LABEL[fam]} | " + " | ".join(
            f"{100 * r['estimate']:.1f}% [{100 * r['ci_low']:.1f}, {100 * r['ci_high']:.1f}]"
            for r in row.values()) + " |")
    results["experiment_a"] = {"metrics": exp_a, "velocity_rmse_reduction": rel_a}

    # Region breakdown
    regions = ["all", "interior", "near_limit", "high_speed", "low_speed", "frictional", "frictionless",
               "disturbed_episode"]
    md += ["", "One-step velocity RMSE by state-action region (rad/s; learned = mean over 5 seeds):", "",
           "| Region | n | RK4 | MuJoCo nominal | " + " | ".join(LABEL[f] for f in FAMILIES) + " |",
           "| --- | ---: | ---: | ---: | " + " | ".join("---:" for _ in FAMILIES) + " |"]
    region_table = {}
    for r in regions:
        rk = metric(summary, split, "rk4_nominal", ["regions", r])
        mj = metric(summary, split, "mujoco_nominal", ["regions", r])
        vals = {f: np.mean([metric(summary, split, f"main/{f}/s{s}", ["regions", r, "velocity_rmse"])
                            for s in MAIN_SEEDS]) for f in FAMILIES}
        region_table[r] = {"n": rk["n"], "rk4_nominal": rk["velocity_rmse"],
                           "mujoco_nominal": mj["velocity_rmse"], **vals}
        md.append(f"| {r} | {rk['n']} | {rk['velocity_rmse']:.4f} | {mj['velocity_rmse']:.4f} | " +
                  " | ".join(f"{vals[f]:.4f}" for f in FAMILIES) + " |")
    results["experiment_a"]["regions"] = region_table

    # ---------------- Experiment B: long-horizon rollouts ---------------------
    md += ["", "## Experiment B — open-loop rollouts on `test_id`", "",
           f"{summary['splits'][split]['rollout_windows']} windows of 100 steps (stride 5; overlapping).", "",
           "| Predictor | h=1 | h=10 | h=25 | h=50 | h=100 | Divergence@100 | Invalid@100 |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    exp_b = {}
    for b in baselines:
        r = metric(summary, split, b, ["rollout"])
        exp_b[b] = r
        md.append(f"| {LABEL[b]} | " + " | ".join(f"{r[str(h)]['position_rmse']:.4f}" for h in (1, 10, 25, 50, 100))
                  + f" | {r['100']['divergence_rate']:.3f} | {r['100']['invalid_state_rate']:.3f} |")
    for fam in FAMILIES:
        g = {h: seeds_metric(summary, split, f"main/{fam}", MAIN_SEEDS, ["rollout", str(h), "position_rmse"])
             for h in (1, 10, 25, 50, 100)}
        div = seeds_metric(summary, split, f"main/{fam}", MAIN_SEEDS, ["rollout", "100", "divergence_rate"])
        inv = seeds_metric(summary, split, f"main/{fam}", MAIN_SEEDS, ["rollout", "100", "invalid_state_rate"])
        exp_b[fam] = {"position_rmse": g, "divergence_rate": div, "invalid_state_rate": inv}
        md.append(f"| {LABEL[fam]} | " + " | ".join(fmt(g[h]) for h in (1, 10, 25, 50, 100)) +
                  f" | {fmt(div, 3)} | {fmt(inv, 3)} |")
    md += ["", "Position RMSE reduction vs RK4 nominal at each horizon (paired cluster bootstrap):", "",
           "| Model | h=10 | h=25 | h=50 | h=100 |", "| --- | ---: | ---: | ---: | ---: |"]
    rel_b = {}
    for fam in FAMILIES:
        row = {}
        for h in (10, 25, 50, 100):
            sq = seed_mean_sq(split, fam, "rollout_sq", HORIZON_INDEX[h])[:, 0]
            row[h] = paired_relative_reduction(sq, load(split, "rk4_nominal")["rollout_sq"][:, HORIZON_INDEX[h], 0],
                                               clusters_roll)
        rel_b[fam] = row
        md.append(f"| {LABEL[fam]} | " + " | ".join(
            f"{100 * r['estimate']:.1f}% [{100 * r['ci_low']:.1f}, {100 * r['ci_high']:.1f}]" for r in row.values()) + " |")
    results["experiment_b"] = {"metrics": exp_b, "position_rmse_reduction_vs_rk4": rel_b}

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    steps = np.arange(1, 101)
    for name in ["rk4_nominal", "mujoco_nominal", "mujoco_oracle", "constant_velocity"]:
        c = np.array(metric(summary, split, name, ["rollout_step_rmse"]))
        for k in (0, 1):
            ax[k].plot(steps, c[:, k], color=COLORS[name], ls="--", label=LABEL[name])
    for fam in FAMILIES:
        curves = np.array([metric(summary, split, f"main/{fam}/s{s}", ["rollout_step_rmse"]) for s in MAIN_SEEDS])
        for k in (0, 1):
            m, sd = curves[..., k].mean(0), curves[..., k].std(0, ddof=1)
            ax[k].plot(steps, m, color=COLORS[fam], label=LABEL[fam])
            ax[k].fill_between(steps, m - sd, m + sd, color=COLORS[fam], alpha=0.2)
    for k, unit in enumerate(("position RMSE (rad)", "velocity RMSE (rad/s)")):
        ax[k].set(xlabel="rollout step (10 ms)", ylabel=unit, yscale="log")
        ax[k].grid(alpha=0.3)
    ax[0].legend(fontsize=7)
    fig.suptitle("Compounding open-loop error on test_id (learned: mean ± std over 5 seeds)")
    fig.tight_layout()
    fig.savefig(OUT / "multi_horizon_error.png", dpi=150)
    plt.close(fig)

    # ---------------- Experiment C: OOD generalization ------------------------
    md += ["", "## Experiment C — out-of-distribution generalization (10-step position RMSE, rad)", "",
           "Gap = OOD / test_id error ratio (>1 means degradation). Interpolation: held-out mass band "
           "inside the training range. Extrapolation: everything else.", "",
           "| Split | kind | RK4 | MuJoCo nominal | " + " | ".join(LABEL[f] for f in FAMILIES) +
           " | Physics vs RK4 | History vs Physics |",
           "| --- | --- | ---: | ---: | " + " | ".join("---:" for _ in FAMILIES) + " | ---: | ---: |"]
    exp_c = {}
    manifest = json.loads((DATASET / "manifest.json").read_text())
    for sp in FINAL_SPLITS:
        cl = np.load(EVAL / sp / "windows.npz")["roll_cluster"]
        row = {"kind": manifest["splits"][sp]["kind"]}
        for b in ("rk4_nominal", "mujoco_nominal", "mujoco_oracle"):
            row[b] = metric(summary, sp, b, ["rollout", "10", "position_rmse"])
        for fam in FAMILIES:
            row[fam] = seeds_metric(summary, sp, f"main/{fam}", MAIN_SEEDS, ["rollout", "10", "position_rmse"])
        sq = {f: seed_mean_sq(sp, f, "rollout_sq", 2)[:, 0] for f in ("physics", "history")}
        row["physics_vs_rk4"] = paired_relative_reduction(sq["physics"], load(sp, "rk4_nominal")["rollout_sq"][:, 2, 0], cl)
        row["history_vs_physics"] = paired_relative_reduction(sq["history"], sq["physics"], cl)
        exp_c[sp] = row
        md.append(f"| {sp} | {row['kind']} | {row['rk4_nominal']:.4f} | {row['mujoco_nominal']:.4f} | " +
                  " | ".join(fmt(row[f]) for f in FAMILIES) +
                  f" | {100 * row['physics_vs_rk4']['estimate']:.1f}% [{100 * row['physics_vs_rk4']['ci_low']:.1f}, "
                  f"{100 * row['physics_vs_rk4']['ci_high']:.1f}] | {100 * row['history_vs_physics']['estimate']:.1f}% "
                  f"[{100 * row['history_vs_physics']['ci_low']:.1f}, {100 * row['history_vs_physics']['ci_high']:.1f}] |")
    md += ["", "Generalization gap (OOD / test_id ratio of 10-step position RMSE, seed means):", "",
           "| Split | RK4 | " + " | ".join(LABEL[f] for f in FAMILIES) + " |",
           "| --- | ---: | " + " | ".join("---:" for _ in FAMILIES) + " |"]
    gaps = {}
    for sp in FINAL_SPLITS[1:]:
        g = {"rk4_nominal": exp_c[sp]["rk4_nominal"] / exp_c["test_id"]["rk4_nominal"]}
        g.update({f: exp_c[sp][f]["mean"] / exp_c["test_id"][f]["mean"] for f in FAMILIES})
        gaps[sp] = g
        md.append(f"| {sp} | {g['rk4_nominal']:.2f} | " + " | ".join(f"{g[f]:.2f}" for f in FAMILIES) + " |")
    results["experiment_c"] = {"rollout10": exp_c, "gap_ratio": gaps}

    fig, ax = plt.subplots(figsize=(11, 4))
    xs = np.arange(len(FINAL_SPLITS))
    names = ["rk4_nominal", "mujoco_nominal", *FAMILIES]
    w = 0.8 / len(names)
    for i, n in enumerate(names):
        vals = [exp_c[s][n]["mean"] if isinstance(exp_c[s][n], dict) else exp_c[s][n] for s in FINAL_SPLITS]
        errs = [exp_c[s][n]["std"] if isinstance(exp_c[s][n], dict) else 0 for s in FINAL_SPLITS]
        ax.bar(xs + i * w, vals, w, yerr=errs, color=COLORS[n], label=LABEL[n])
    ax.set_xticks(xs + 0.4 - w / 2, FINAL_SPLITS, rotation=20)
    ax.set(ylabel="10-step position RMSE (rad)", yscale="log", title="In-distribution vs OOD splits")
    ax.legend(fontsize=7, ncol=3)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT / "generalization.png", dpi=150)
    plt.close(fig)

    # ---------------- Experiment D: sample efficiency -------------------------
    md += ["", "## Experiment D — sample efficiency (test_id, 10-step position RMSE, mean ± std over 3 seeds)", "",
           "Nested whole-scenario subsets with the same number of optimizer updates as full data.", "",
           "| Fraction | " + " | ".join(LABEL[f] for f in FAMILIES) + " |",
           "| ---: | " + " | ".join("---:" for _ in FAMILIES) + " |"]
    exp_d = {f: {} for f in FAMILIES}
    for frac in (*FRACTIONS, 1.0):
        for fam in FAMILIES:
            prefix = f"main/{fam}" if frac == 1.0 else f"sample/{fam}/f{int(frac * 100):03d}"
            exp_d[fam][frac] = seeds_metric(summary, split, prefix, AUX_SEEDS, ["rollout", "10", "position_rmse"])
        md.append(f"| {int(frac * 100)}% | " + " | ".join(fmt(exp_d[f][frac]) for f in FAMILIES) + " |")
    efficiency = {}
    for ref in ("direct", "delta"):
        target = exp_d[ref][1.0]["mean"]
        hit = [fr for fr in (*FRACTIONS, 1.0) if exp_d["physics"][fr]["mean"] <= target]
        efficiency[f"physics_matches_full_{ref}"] = {
            "target_rmse": target, "smallest_fraction": min(hit) if hit else None,
            "data_reduction": (1 - min(hit)) if hit else None,
            "physics_rmse_at_fraction": exp_d["physics"][min(hit)] if hit else None}
    md += ["", "Smallest physics-residual training fraction whose mean error is at or below the full-data "
           "baseline mean:", ""]
    for k, v in efficiency.items():
        md.append(f"- {k}: fraction={v['smallest_fraction']}, data reduction="
                  f"{'n/a' if v['data_reduction'] is None else f'{100 * v['data_reduction']:.0f}%'}")
    results["experiment_d"] = {"rollout10": {f: {str(k): v for k, v in d.items()} for f, d in exp_d.items()},
                               "efficiency": efficiency}
    fig, ax = plt.subplots(figsize=(6, 4))
    fr = np.array([*FRACTIONS, 1.0])
    for fam in FAMILIES:
        m = np.array([exp_d[fam][f]["mean"] for f in fr])
        sd = np.array([exp_d[fam][f]["std"] for f in fr])
        ax.errorbar(fr * 100, m, sd, marker="o", capsize=3, color=COLORS[fam], label=LABEL[fam])
    ax.axhline(metric(summary, split, "rk4_nominal", ["rollout", "10", "position_rmse"]), ls="--",
               color=COLORS["rk4_nominal"], label="RK4 nominal")
    ax.axhline(metric(summary, split, "mujoco_nominal", ["rollout", "10", "position_rmse"]), ls=":",
               color=COLORS["mujoco_nominal"], label="MuJoCo nominal")
    ax.set(xscale="log", yscale="log", xlabel="% of training scenarios", ylabel="10-step position RMSE (rad)",
           title="Sample efficiency (test_id)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "sample_efficiency.png", dpi=150)
    plt.close(fig)

    # ---------------- Experiment E: ablations ---------------------------------
    md += ["", "## Experiment E — ablations (seeds 0–2, paired with `main` seeds 0–2)", "",
           "| Change | Control | test_id 10-step pos RMSE | control | Δ% | ood_params_extrap 10-step | control | Δ% |",
           "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    pairs = [("delta (no physics prior)", "main/delta", "main/physics"),
             ("no normalization", "ablation/physics-no-normalization", "main/physics"),
             ("history encoder added", "main/history", "main/physics"),
             ("history w/o physics prior", "ablation/history-no-physics-prior", "main/history"),
             ("no weight decay", "ablation/physics-no-weight-decay", "main/physics"),
             ("dropout 0.1", "ablation/physics-dropout-0.1", "main/physics"),
             ("single policy family (pd_tracking)", "ablation/physics-single-policy", "ablation/physics-mixed-matched")]
    other_h = [k for k in summary["splits"]["test_id"]["predictors"] if "physics-train-horizon" in k]
    if other_h:
        h = other_h[0].split("/")[1]
        pairs.insert(2, (h.replace("physics-", ""), f"ablation/{h}", "main/physics"))
    exp_e = {}
    for name, a, c in pairs:
        row = {}
        cells = []
        for sp in ("test_id", "ood_params_extrap"):
            va = seeds_metric(summary, sp, a, AUX_SEEDS, ["rollout", "10", "position_rmse"])
            vc = seeds_metric(summary, sp, c, AUX_SEEDS, ["rollout", "10", "position_rmse"])
            if va is None or vc is None:
                cells += ["n/a"] * 3
                continue
            delta = 100 * (va["mean"] / vc["mean"] - 1)
            row[sp] = {"ablation": va, "control": vc, "relative_change": delta / 100}
            cells += [fmt(va), fmt(vc), f"{delta:+.1f}%"]
        exp_e[name] = {"ablation_run": a, "control_run": c, **row}
        md.append(f"| {name} | {c.split('/')[-1]} | " + " | ".join(cells) + " |")
    results["experiment_e"] = exp_e
    md += ["", "Δ% > 0 means the change made error worse than its control. Single-policy and mixed "
           "control use the same scenario count and update budget."]

    # ---------------- Learning curves -----------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for fam in FAMILIES:
        for s in MAIN_SEEDS:
            h = json.loads((RESULTS / f"study-v1/runs/main/{fam}/s{s}/checkpoint/history.json").read_text())["history"]
            ep = [r["epoch"] for r in h]
            ax[0].plot(ep, [r["val_rollout10"] for r in h], color=COLORS[fam], alpha=0.6,
                       label=LABEL[fam] if s == 0 else None)
            ax[1].plot(ep, [r["grad_norm_mean"] for r in h], color=COLORS[fam], alpha=0.6)
    ax[0].set(xlabel="epoch", ylabel="validation 10-step loss (normalized)", yscale="log", title="Learning curves")
    ax[1].set(xlabel="epoch", ylabel="mean gradient norm", yscale="log", title="Gradient diagnostics")
    ax[0].legend(fontsize=7)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "learning_curves.png", dpi=150)
    plt.close(fig)

    # ---------------- Phase 5: inference / Pareto -----------------------------
    bench_path = RESULTS / "benchmark-v1.json"
    if bench_path.exists():
        bench = json.loads(bench_path.read_text())
        failed = [r for r in bench["rows"] if "failed" in r]
        rows = [r for r in bench["rows"] if "failed" not in r]
        md += ["", "## Inference benchmark", "",
               f"Hardware: {bench['provenance']['chip']}, {bench['provenance']['platform']}, torch "
               f"{bench['provenance']['torch']}. {bench['warmup']} warm-up + {bench['repeats']} timed calls per cell.", "",
               "| Variant | Device | Threads | Params | Size (KB) | b=1 median / p95 (µs) | b=4096 rows/s | MPC 32×30 median (µs) | 10-step RMSE |",
               "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for r in rows:
            t = r["timings"]
            acc = r.get("accuracy_test_id", {}).get("rollout10_position_rmse")
            params = "packed int8" if "int8" in r["variant"] else r["parameters"]
            md.append(f"| {r['variant']} | {r['device']} | {r['threads']} | {params} | "
                      f"{r['size_bytes'] / 1024:.1f} | {t['step_b1']['median_us']:.1f} / {t['step_b1']['p95_us']:.1f} | "
                      f"{t['step_b4096']['throughput_rows_per_s']:.3g} | {t['mpc_preview_32x30']['median_us']:.0f} | "
                      f"{'n/a' if acc is None else f'{acc:.4f}'} |")
        md += [f"| {r['variant']} | {r['device']} | — | — | — | failed: {r['failed'][:60]} | — | — | — |" for r in failed]
        cpu1 = [r for r in rows if r["device"] == "cpu" and r["threads"] == 1 and "accuracy_test_id" in r]
        pts = sorted((r["timings"]["mpc_preview_32x30"]["median_us"], r["accuracy_test_id"]["rollout10_position_rmse"],
                      r["variant"]) for r in cpu1)
        frontier, best = [], np.inf
        for lat, err, name in pts:
            if err < best:
                frontier.append((lat, err, name))
                best = err
        results["benchmark"] = {"rows": rows, "pareto_frontier": frontier}
        fig, ax = plt.subplots(figsize=(7, 4.5))
        labelled = {n for _, _, n in frontier} | {"rk4_prior", "physics/eager", "history/eager",
                                                  "direct/int8-dynamic"}
        for lat, err, name in pts:
            ax.scatter(lat, err, color=COLORS.get(name.split("/")[0], "k"), s=25,
                       edgecolor="k" if name in labelled else "none")
            if name in labelled:
                ax.annotate(name, (lat, err), fontsize=7, xytext=(4, 4), textcoords="offset points")
        f = np.array([(a, b) for a, b, _ in frontier])
        ax.step(f[:, 0], f[:, 1], where="post", color="k", lw=1, label="Pareto frontier")
        ax.set(xscale="log", yscale="log", xlabel="MPC preview latency, 32 candidates × 30 steps (µs, median, 1 CPU thread)",
               ylabel="test_id 10-step position RMSE (rad)", title="Accuracy–latency trade-off")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / "pareto.png", dpi=150)
        plt.close(fig)

    # ---------------- Phase 7: closed loop ------------------------------------
    ctrl_path = RESULTS / "control-v1/episodes.jsonl"
    if ctrl_path.exists():
        eps = [json.loads(l) for l in ctrl_path.read_text().splitlines()]
        arms = list(dict.fromkeys(e["arm"] for e in eps))
        group = lambda a: a.rsplit("/s", 1)[0] if a.startswith("mpc_learned") else a
        groups = list(dict.fromkeys(group(a) for a in arms))
        conds = list(dict.fromkeys(e["condition"] for e in eps))
        md += ["", "## Closed-loop control (30 cases per condition; learned arms pooled over 3 model seeds)", "",
               "| Condition | Controller | Success | Median tracking RMSE (rad) | Median settling (s) | Median effort | Limit violations | p99 decision (ms) |",
               "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        ctrl = {}
        for c in conds:
            for g in groups:
                sel = [e for e in eps if e["condition"] == c and group(e["arm"]) == g]
                med = lambda k: float(np.median([e[k] for e in sel if e[k] is not None])) if any(
                    e[k] is not None for e in sel) else None
                row = {"episodes": len(sel), "success_rate": float(np.mean([e["success"] for e in sel])),
                       "tracking_rmse_median": med("tracking_rmse_rad"), "settling_median": med("settling_time_s"),
                       "effort_median": med("effort_nm2_s"),
                       "violations": int(sum(e["constraint_violation"] for e in sel)),
                       "decision_p99_ms_median": med("decision_p99_ms")}
                ctrl.setdefault(c, {})[g] = row
                md.append(f"| {c} | {g.replace('mpc_learned:main/', 'MPC-')} | {100 * row['success_rate']:.0f}% | "
                          f"{fmt(row['tracking_rmse_median'])} | {fmt(row['settling_median'], 2)} | "
                          f"{fmt(row['effort_median'], 3)} | {row['violations']} | {fmt(row['decision_p99_ms_median'], 2)} |")
        # Paired success difference vs MPC-RK4 with a case-level bootstrap.
        diffs = {}
        rng = np.random.default_rng(0)
        for g in groups:
            if g == "mpc_rk4":
                continue
            a = {(e["condition"], e["case"]): [] for e in eps}
            for e in eps:
                if group(e["arm"]) == g:
                    a[(e["condition"], e["case"])].append(e["success"])
            b = {(e["condition"], e["case"]): e["success"] for e in eps if e["arm"] == "mpc_rk4"}
            keys = sorted(b)
            d = np.array([np.mean(a[k]) - b[k] for k in keys])
            boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            diffs[g] = {"success_pp_vs_mpc_rk4": float(100 * d.mean()),
                        "ci95_pp": [float(100 * np.quantile(boot, .025)), float(100 * np.quantile(boot, .975))]}
        md += ["", "Success-rate difference vs MPC-RK4 over all conditions (paired by case, 95% bootstrap CI, pp):", ""]
        md += [f"- {g}: {v['success_pp_vs_mpc_rk4']:+.1f} pp [{v['ci95_pp'][0]:+.1f}, {v['ci95_pp'][1]:+.1f}]"
               for g, v in diffs.items()]
        results["control"] = {"by_condition": ctrl, "success_difference_vs_mpc_rk4": diffs}

    (OUT / "tables.md").write_text("\n".join(md) + "\n")
    (OUT / "results.json").write_text(json.dumps(results, indent=1, default=float) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
