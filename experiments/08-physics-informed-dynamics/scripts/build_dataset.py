"""Generate dataset v1 and its coverage diagnostics.

uv run python experiments/08-physics-informed-dynamics/scripts/build_dataset.py \
  --config experiments/08-physics-informed-dynamics/configs/dataset-v1.toml \
  --output experiments/08-physics-informed-dynamics/data/dataset-v1
"""
import argparse
import json
from pathlib import Path

from physics_informed_dynamics.dataset import build_dataset, coverage_report, load_split

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
manifest = build_dataset(args.config, args.output)
splits = {name: load_split(args.output, name) for name in manifest["splits"]}
coverage = coverage_report(splits)
(args.output / "coverage.json").write_text(json.dumps(coverage, indent=1) + "\n")
for name, entry in manifest["splits"].items():
    print(f"{name:20s} scenarios={entry['scenarios']:4d} episodes={len(entry['episodes']):4d} "
          f"transitions={entry['transitions']:7d} sha256={entry['sha256'][:12]}")
