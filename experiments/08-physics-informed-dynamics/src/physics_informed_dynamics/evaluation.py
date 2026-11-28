"""Batched open-loop evaluation of baselines and learned models.

Every predictor receives the same observed (noisy) history and current
observation and the recorded future actions; errors are scored against the
*true* simulator states. Nothing downstream of the current step is visible
to a predictor. Two references are included and labelled as such:

* ``mujoco_nominal`` — the simulator with nominal parameters (a physics model
  that knows contact/limits but not this episode's mass/damping/friction);
* ``mujoco_oracle`` — the simulator with this episode's *true* parameters
  started from the noisy observation. It still cannot see the unobserved
  disturbance or the true initial state, so it is a fidelity ceiling, not a
  competitor.
"""

import numpy as np
import torch

from physics_informed_dynamics.physics import rk4_numpy
from physics_informed_dynamics.simulation import (
    CONTROL_DT_S, EpisodeSimulator, NOMINAL_PARAMETERS, PhysicalParameters,
)
from physics_informed_dynamics.windows import WindowSet


BASELINES = ("no_change", "constant_velocity", "rk4_nominal", "mujoco_nominal")
REFERENCES = ("mujoco_oracle",)
NON_ORACLE_REFERENCE = "rk4_nominal"
INVALID_POSITION_RAD = 1.65      # beyond any observed soft-limit penetration (max 1.62)
INVALID_VELOCITY_RAD_S = 30.0
DIVERGENCE_POSITION_RAD = 0.5
ENVELOPE = np.array([np.pi, 50.0])  # physically reachable |q| (rad), |v| (rad/s) bound


def saturate(pred: np.ndarray) -> np.ndarray:
    """Map non-finite / out-of-range predictions onto the physical envelope.

    Errors are computed from saturated predictions so a diverged rollout
    counts as a large, finite error instead of being dropped from RMSE.
    Divergence and invalid-state rates are computed from raw predictions.
    """
    out = np.nan_to_num(pred, nan=np.inf, posinf=np.inf, neginf=-np.inf)
    return np.clip(out, -ENVELOPE, ENVELOPE)


def _inputs(windows: WindowSet, horizon: int):
    idx = torch.arange(len(windows))
    obs_h, act_h, fut, true = windows.batch(idx, windows.history, horizon, target="true")
    return obs_h, act_h, fut, true


def baseline_rollout(name: str, windows: WindowSet, horizon: int) -> np.ndarray:
    obs_h, _, fut, _ = _inputs(windows, horizon)
    s0 = obs_h[:, -1].double().numpy()
    actions = fut.double().numpy()
    out = np.empty((len(s0), horizon, 2))
    if name == "no_change":
        out[:] = s0[:, None]
    elif name == "constant_velocity":
        steps = np.arange(1, horizon + 1) * CONTROL_DT_S
        out[..., 0] = s0[:, :1] + s0[:, 1:] * steps
        out[..., 1] = s0[:, 1:]
    elif name == "rk4_nominal":
        s = s0
        for h in range(horizon):
            s = rk4_numpy(s, actions[:, h])
            out[:, h] = s
    elif name in ("mujoco_nominal", "mujoco_oracle"):
        cache: dict = {}
        for i in range(len(s0)):
            if name == "mujoco_nominal":
                params = NOMINAL_PARAMETERS
            else:
                m = windows.episodes[windows.episode_index[i]].meta
                params = PhysicalParameters(m["link_mass_kg"], m["damping_nm_s_per_rad"],
                                            m["frictionloss_nm"])
            sim = cache.get(params) or cache.setdefault(params, EpisodeSimulator(params))
            sim.set_state(s0[i])
            for h in range(horizon):
                nxt = sim.step(float(actions[i, h]))
                if nxt is None:
                    out[i, h:] = np.nan
                    break
                out[i, h] = nxt
    else:
        raise ValueError(name)
    return out


@torch.no_grad()
def model_rollout(model, windows: WindowSet, horizon: int, batch: int = 8192) -> np.ndarray:
    model.eval()
    outs = []
    k = model.config.history
    for start in range(0, len(windows), batch):
        idx = torch.arange(start, min(start + batch, len(windows)))
        obs_h, act_h, fut, _ = windows.batch(idx, k, horizon)
        outs.append(model.rollout(obs_h, act_h, fut).double().numpy())
    return np.concatenate(outs)


def true_future(windows: WindowSet, horizon: int) -> np.ndarray:
    return _inputs(windows, horizon)[3].double().numpy()


def window_errors(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Signed error [N,H,2]; non-finite predictions are kept as NaN."""
    return pred - true


def summarize(err: np.ndarray, pred: np.ndarray, horizons=(1, 5, 10, 25, 50, 100)) -> dict:
    """Per-horizon endpoint metrics plus rollout validity diagnostics."""
    out = {}
    H = err.shape[1]
    finite = np.isfinite(pred).all(axis=2)                       # [N,H]
    invalid = (~finite) | (np.abs(np.nan_to_num(pred[..., 0], nan=9e9)) > INVALID_POSITION_RAD) \
        | (np.abs(np.nan_to_num(pred[..., 1], nan=9e9)) > INVALID_VELOCITY_RAD_S)
    diverged = np.maximum.accumulate(
        (~finite) | (np.abs(np.nan_to_num(err[..., 0], nan=9e9)) > DIVERGENCE_POSITION_RAD), axis=1)
    for h in horizons:
        if h > H:
            continue
        e = err[:, h - 1]
        ok = np.isfinite(e).all(axis=1)
        a = np.abs(e[ok])
        out[str(h)] = {
            "n": int(len(e)), "finite": int(ok.sum()),
            "position_mae": float(a[:, 0].mean()), "velocity_mae": float(a[:, 1].mean()),
            "position_rmse": float(np.sqrt((e[ok, 0] ** 2).mean())),
            "velocity_rmse": float(np.sqrt((e[ok, 1] ** 2).mean())),
            "position_max": float(a[:, 0].max()), "velocity_max": float(a[:, 1].max()),
            "invalid_state_rate": float(invalid[:, :h].any(axis=1).mean()),
            "divergence_rate": float(diverged[:, h - 1].mean()),
        }
    return out


def region_masks(windows: WindowSet) -> dict[str, np.ndarray]:
    """State-action and scenario regions, from the *current observed* state."""
    s = windows.obs[windows.state_base + windows.history].numpy()
    u = windows.actions[windows.action_base + windows.history].numpy()
    meta = [windows.episodes[i].meta for i in windows.episode_index]
    friction = np.array([m["frictionloss_nm"] for m in meta])
    return {
        "all": np.ones(len(s), bool),
        "near_limit": np.abs(s[:, 0]) > 1.4,
        "interior": np.abs(s[:, 0]) <= 1.4,
        "high_speed": np.abs(s[:, 1]) > 3.0,
        "low_speed": np.abs(s[:, 1]) < 0.2,
        "high_torque": np.abs(u) > 2.0,
        "frictional": friction > 0,
        "frictionless": friction == 0,
        "disturbed_episode": np.array([m["disturbed"] for m in meta]),
        **{f"policy:{f}": np.array([m["policy_family"] == f for m in meta])
           for f in sorted({m["policy_family"] for m in meta})},
    }
