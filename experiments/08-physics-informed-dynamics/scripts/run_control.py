"""Closed-loop comparison: PD, integral PD and MPC with RK4 / learned predictors.

All MPC arms share Stage 5's locked cost weights, horizon 30, the same
candidate count, the same PD feedback candidate and PD fallback; only the
predictor differs. Truth plants vary mass, damping, friction and an
unobserved disturbance. Predictors receive only the nominal context and
(for the history model) the observed closed-loop history.

uv run python experiments/08-physics-informed-dynamics/scripts/run_control.py --final
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
import json
import time

import numpy as np

from forward_dynamics.types import DynamicsState
from model_predictive_control.closed_loop import IntegralFeedbackController, PDController, run_episode
from model_predictive_control.contracts import Scenario
from model_predictive_control.metrics import summarize_episode
from model_predictive_control.planner import CostWeights
from physics_informed_dynamics.control import BatchedPredictor, MPCController, RandomizedPlant
from physics_informed_dynamics.experiment import RESULTS, set_threads
from physics_informed_dynamics.provenance import provenance
from physics_informed_dynamics.simulation import PhysicalParameters
from physics_informed_dynamics.study import load_selection

CONDITIONS = {
    "nominal": dict(mass=1.0, damping=0.05, friction=0.0, disturbance=False),
    "heavy": dict(mass=1.8, damping=0.05, friction=0.0, disturbance=False),
    "friction": dict(mass=1.0, damping=0.05, friction=0.10, disturbance=False),
    "heavy_friction_extrap": dict(mass=2.4, damping=0.15, friction=0.15, disturbance=False),
    "disturbance": dict(mass=1.0, damping=0.05, friction=0.0, disturbance=True),
}
WEIGHTS = dict(position=1.0, velocity=0.10, effort=0.002, terminal_position=20.0)  # Stage 5 locked
PD_GAINS = dict(kp=2.0, kd=1.3)                                                    # Stage 1 locked
INTEGRAL = dict(integral_gain=0.1, integral_limit_nm=0.12)                         # Stage 5 locked
HORIZON, CANDIDATES, STEPS, LEARNED_SEEDS = 30, 32, 300, (0, 1, 2)
CASES = int(os.environ.get("EXP08_CONTROL_CASES", 30))  # override only for dry runs
TOL = dict(position_tolerance_rad=0.05, velocity_tolerance_rad_s=0.10, hold_steps=25)


def cases(condition: str):
    rng = np.random.default_rng([20261128, sum(map(ord, condition))])
    out = []
    for i in range(CASES):
        q0 = float(rng.uniform(-0.9, 0.9))
        while True:
            target = float(rng.uniform(-1.0, 1.0))
            if abs(target - q0) >= 0.3:
                break
        disturbance = np.zeros(STEPS)
        if CONDITIONS[condition]["disturbance"]:
            t = int(rng.integers(60, 120))
            while t < STEPS:
                n = int(rng.integers(10, 30))
                disturbance[t:t + n] = rng.choice([-1, 1]) * rng.uniform(0.5, 1.0)
                t += n + int(rng.integers(60, 120))
        out.append((f"{condition}/c{i:02d}", q0, float(rng.uniform(-0.3, 0.3)), target, disturbance))
    return out


_MODELS = {}


def _init():
    set_threads(1)


def _model(run_id):
    if run_id not in _MODELS:
        from physics_informed_dynamics.training import load_checkpoint
        model = load_checkpoint(RESULTS / "study-v1/runs" / run_id / "checkpoint")[0]
        model.fused_prior = True  # exact affine RK4 prior (see benchmark); same predictions
        _MODELS[run_id] = model
    return _MODELS[run_id]


def run_case(args):
    condition, (case_id, q0, v0, target, disturbance), arm = args
    c = CONDITIONS[condition]
    plant = RandomizedPlant(PhysicalParameters(c["mass"], c["damping"], c["friction"]), disturbance)
    pd = PDController(**PD_GAINS)
    seed = int(case_id[-2:]) + 1000 * list(CONDITIONS).index(condition)
    if arm == "pd":
        controller = pd
    elif arm == "integral_pd":
        controller = IntegralFeedbackController(pd, **INTEGRAL)
    else:
        model = None if arm == "mpc_rk4" else _model(arm.split(":", 1)[1])
        controller = MPCController(BatchedPredictor(arm, model), CostWeights(**WEIGHTS),
                                   horizon=HORIZON, candidates=CANDIDATES, seed=seed,
                                   feedback=pd, plant=plant)
    scenario = Scenario(case_id, DynamicsState(q0, v0), target, STEPS)
    started = time.perf_counter()
    episode = run_episode(plant, scenario, controller, controller_id=arm, seed=seed, fallback=pd)
    m = summarize_episode(episode, **TOL)
    return {"condition": condition, "case": case_id, "arm": arm, "success": m.success,
            "tracking_rmse_rad": m.tracking_rmse_rad, "settling_time_s": m.settling_time_s,
            "effort_nm2_s": m.effort_nm2_s, "final_error_rad": m.final_error_rad,
            "termination": m.termination, "constraint_violation": m.termination == "joint_limit",
            "fallbacks": m.fallback_count, "decision_p50_ms": m.decision_time_p50_ms,
            "decision_p99_ms": m.decision_time_p99_ms, "wall_s": time.perf_counter() - started}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not args.final:
        raise SystemExit("pass --final: uses selected checkpoints after freezing")
    load_selection(RESULTS / "selection.json")
    arms = ["pd", "integral_pd", "mpc_rk4"] + [f"mpc_learned:main/{fam}/s{s}"
                                              for fam in ("physics", "history") for s in LEARNED_SEEDS]
    jobs = [(cond, case, arm) for cond in CONDITIONS for case in cases(cond) for arm in arms]
    out = RESULTS / "control-v1"
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, initializer=_init) as pool:
        records = list(pool.map(run_case, jobs, chunksize=4))
    (out / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (out / "manifest.json").write_text(json.dumps({
        "conditions": CONDITIONS, "weights": WEIGHTS, "pd": PD_GAINS, "integral": INTEGRAL,
        "horizon": HORIZON, "candidates": CANDIDATES, "steps": STEPS, "cases_per_condition": CASES,
        "tolerances": TOL, "arms": arms, "episodes": len(records), "provenance": provenance(),
    }, indent=1) + "\n")
    print(f"{len(records)} episodes written")


if __name__ == "__main__":
    main()
