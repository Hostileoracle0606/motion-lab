#!/bin/sh
# Full post-search chain, sequential so the benchmark runs on an otherwise idle machine.
set -e
X=experiments/08-physics-informed-dynamics/scripts
step() { echo "=== $(date '+%H:%M:%S') $*"; }
[ -f experiments/08-physics-informed-dynamics/results/selection.json ] || { step freeze; uv run python -u $X/freeze_selection.py; }
[ -f experiments/08-physics-informed-dynamics/results/amendment-check.json ] || { step amendment-check; uv run python -u $X/check_amendment.py; }
step study;    uv run python -u $X/run_study.py --workers ${STUDY_WORKERS:-4} --threads 2
step evaluate; uv run python -u $X/evaluate.py --final --workers 4 --threads 2
step bench;    uv run python -u $X/benchmark.py --final
step control;  uv run python -u $X/run_control.py --final --workers 8
step report;   uv run python -u $X/make_report.py
step done
