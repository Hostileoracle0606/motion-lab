"""Action-generation policies used to cover the state-action space.

Open-loop families (piecewise-uniform, Ornstein-Uhlenbeck, chirp, bang-bang)
decouple actions from state; the feedback family (noisy PD tracking toward
random targets) visits the state-action regions a controller would. Every
policy draws its own hyperparameters from the episode generator, so the
policy configuration is part of the recorded episode metadata.
"""

from collections.abc import Callable
import math

import numpy as np

from physics_informed_dynamics.simulation import (
    CONTROL_DT_S, POSITION_LIMIT_RAD, TORQUE_LIMIT_NM,
)


Policy = Callable[[int, np.ndarray], float]
TRAIN_FAMILIES = ("piecewise_uniform", "ornstein_uhlenbeck", "pd_tracking")
HELD_OUT_FAMILIES = ("chirp", "bang_bang")
ALL_FAMILIES = TRAIN_FAMILIES + HELD_OUT_FAMILIES


def _clip(value: float) -> float:
    return float(min(TORQUE_LIMIT_NM, max(-TORQUE_LIMIT_NM, value)))


def make_policy(family: str, rng: np.random.Generator) -> tuple[Policy, dict]:
    """Return (policy(t, observation) -> torque, recorded hyperparameters)."""
    if family == "piecewise_uniform":
        amplitude = float(rng.uniform(0.5, TORQUE_LIMIT_NM))
        min_hold, max_hold = 1, int(rng.integers(2, 25))
        state = {"left": 0, "value": 0.0}

        def policy(t, obs):
            if state["left"] == 0:
                state["value"] = float(rng.uniform(-amplitude, amplitude))
                state["left"] = int(rng.integers(min_hold, max_hold + 1))
            state["left"] -= 1
            return _clip(state["value"])

        return policy, {"amplitude_nm": amplitude, "max_hold_steps": max_hold}

    if family == "ornstein_uhlenbeck":
        theta = float(rng.uniform(0.5, 5.0))   # 1/s mean reversion
        sigma = float(rng.uniform(1.0, 6.0))   # N m / sqrt(s)
        state = {"u": float(rng.uniform(-1, 1))}

        def policy(t, obs):
            u = state["u"]
            u += -theta * u * CONTROL_DT_S + sigma * math.sqrt(CONTROL_DT_S) * float(rng.normal())
            state["u"] = _clip(u)
            return state["u"]

        return policy, {"theta_per_s": theta, "sigma": sigma}

    if family == "pd_tracking":
        kp = float(rng.uniform(2.0, 20.0))
        kd = float(rng.uniform(0.1, 2.5))
        explore = float(rng.uniform(0.0, 0.8))
        retarget = int(rng.integers(40, 150))
        state = {"target": 0.0}

        def policy(t, obs):
            if t % retarget == 0:
                state["target"] = float(rng.uniform(-0.95, 0.95) * POSITION_LIMIT_RAD)
            u = kp * (state["target"] - obs[0]) - kd * obs[1] + explore * float(rng.normal())
            return _clip(u)

        return policy, {"kp": kp, "kd": kd, "exploration_nm": explore, "retarget_steps": retarget}

    if family == "chirp":
        amplitude = float(rng.uniform(0.8, TORQUE_LIMIT_NM))
        f0, f1 = float(rng.uniform(0.2, 1.0)), float(rng.uniform(2.0, 6.0))
        phase = float(rng.uniform(0, 2 * math.pi))
        horizon_s = 3.0

        def policy(t, obs):
            time_s = t * CONTROL_DT_S
            k = (f1 - f0) / horizon_s
            return _clip(amplitude * math.sin(phase + 2 * math.pi * (f0 * time_s + 0.5 * k * time_s ** 2)))

        return policy, {"amplitude_nm": amplitude, "f0_hz": f0, "f1_hz": f1}

    if family == "bang_bang":
        amplitude = float(rng.uniform(1.5, TORQUE_LIMIT_NM))
        period = int(rng.integers(10, 60))

        def policy(t, obs):
            return _clip(amplitude if (t // period) % 2 == 0 else -amplitude)

        return policy, {"amplitude_nm": amplitude, "half_period_steps": period}

    raise ValueError(f"unknown policy family {family!r}")
