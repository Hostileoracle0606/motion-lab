"""Declared training roster for the final study (derived from frozen selection).

The roster is a pure function of ``selection.json`` so it can be regenerated
and audited. Run ids encode the experiment group. Every declared run is
reported, including failures; no seed is dropped after seeing results.

Groups
------
main        4 families x 5 seeds, full data, selected HPs and loss
sample      4 families x {5,10,25,50}% nested scenario subsets x 3 seeds,
            same update budget as full data (100% reuses `main` seeds 0-2)
compute     physics-residual width sweep x 3 seeds (Pareto frontier)
ablation    one factor changed from the selected physics/history models,
            3 seeds each (seeds 0-2 of `main` are the paired controls)
"""

from dataclasses import dataclass, field
import json
from pathlib import Path


MAIN_SEEDS = (0, 1, 2, 3, 4)
AUX_SEEDS = (0, 1, 2)
FRACTIONS = (0.05, 0.10, 0.25, 0.50)
FAMILIES = ("direct", "delta", "physics", "history")
WIDTHS = (8, 16, 32, 64, 128, 256)


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    group: str
    model: dict
    train: dict
    data: dict = field(default_factory=lambda: {"subset": "all"})

    def to_dict(self) -> dict:
        return {"run_id": self.run_id, "group": self.group, "model": self.model,
                "train": self.train, "data": self.data}


def roster(selection: dict) -> list[RunSpec]:
    sel = selection["families"]
    common = selection["train_common"]
    runs = []

    def add(run_id, group, family_cfg, seed, *, model=None, train=None, data=None):
        m = {**family_cfg["model"], **(model or {})}
        t = {**common, **family_cfg["train"], **(train or {}), "seed": seed}
        runs.append(RunSpec(run_id, group, m, t, data or {"subset": "all"}))

    for fam in FAMILIES:
        for seed in MAIN_SEEDS:
            add(f"main/{fam}/s{seed}", "main", sel[fam], seed)
    for fam in FAMILIES:
        for frac in FRACTIONS:
            for seed in AUX_SEEDS:
                add(f"sample/{fam}/f{int(frac * 100):03d}/s{seed}", "sample", sel[fam], seed,
                    train={"updates_per_epoch": sel[fam]["full_data_updates_per_epoch"]},
                    data={"subset": "fraction", "fraction": frac})
    phys, hist = sel["physics"], sel["history"]
    budget = phys["full_data_updates_per_epoch"]
    other_h = 1 if phys["train"].get("train_horizon", 1) > 1 else 10
    for seed in AUX_SEEDS:
        add(f"ablation/physics-no-normalization/s{seed}", "ablation", phys, seed, model={"normalize": False})
        add(f"ablation/physics-train-horizon-{other_h}/s{seed}", "ablation", phys, seed,
            train={"train_horizon": other_h})
        add(f"ablation/physics-no-weight-decay/s{seed}", "ablation", phys, seed, train={"weight_decay": 0.0})
        add(f"ablation/physics-dropout-0.1/s{seed}", "ablation", phys, seed, model={"dropout": 0.1})
        add(f"ablation/history-no-physics-prior/s{seed}", "ablation", hist, seed,
            model={"physics_prior": False})
        # Diversity at matched size: one policy family vs. a random mix of the same scenario count.
        add(f"ablation/physics-single-policy/s{seed}", "ablation", phys, seed,
            train={"updates_per_epoch": budget}, data={"subset": "family", "family": "pd_tracking"})
        add(f"ablation/physics-mixed-matched/s{seed}", "ablation", phys, seed,
            train={"updates_per_epoch": budget}, data={"subset": "matched_to_family", "family": "pd_tracking"})
    # Accuracy-compute trade-off: width sweep of the selected physics model.
    for width in WIDTHS:
        if width == phys["model"]["hidden"]:
            continue  # identical to `main/physics`
        for seed in AUX_SEEDS:
            add(f"compute/physics-w{width}/s{seed}", "compute", phys, seed, model={"hidden": width})
    return runs


def load_selection(path: Path) -> dict:
    selection = json.loads(path.read_text())
    if not selection.get("frozen"):
        raise ValueError("selection is not frozen; final evaluation is not permitted")
    return selection
