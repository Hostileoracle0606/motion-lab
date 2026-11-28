"""Successive-halving search for one family on train/validation only.

uv run python experiments/08-physics-informed-dynamics/scripts/run_hpo.py --family physics
"""
import argparse
import json

from physics_informed_dynamics.experiment import RESULTS, set_threads, training_data
from physics_informed_dynamics.hpo import successive_halving
from physics_informed_dynamics.provenance import provenance

parser = argparse.ArgumentParser()
parser.add_argument("--family", required=True, choices=["direct", "delta", "physics", "history"])
parser.add_argument("--trials", type=int, default=16)
parser.add_argument("--threads", type=int, default=2)
args = parser.parse_args()
set_threads(args.threads)
out = RESULTS / "hpo-v1" / f"{args.family}.json"
out.parent.mkdir(parents=True, exist_ok=True)
if out.exists():
    raise SystemExit(f"refusing to overwrite {out}")
tw, vw, norm, _ = training_data()
result = successive_halving(args.family, tw, vw, norm, trials=args.trials,
                            journal=out.with_suffix('.journal.jsonl'))
result["provenance"] = provenance()
out.write_text(json.dumps(result, indent=1) + "\n")
print("best", result["best"])
