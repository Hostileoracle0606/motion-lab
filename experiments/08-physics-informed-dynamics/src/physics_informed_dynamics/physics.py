"""Batched nominal physics prior: fixed-step RK4 of J*vdot = u - b*v.

Identical ODE and step to ``forward_dynamics.analytical.AnalyticalRK4Predictor``
(5 x 2 ms substeps of a 10 ms held torque); a test checks agreement. The
prior uses *nominal* coefficients only. It omits soft joint limits, dry
friction, disturbances and per-episode mass/damping changes; those are what a
residual model may learn.
"""

import numpy as np
import torch

from forward_dynamics.plant import expected_plant_parameters
from forward_dynamics.mujoco_predictor import MODEL_SHA256
from physics_informed_dynamics.simulation import PHYSICS_DT_S, SUBSTEPS


_NOMINAL = expected_plant_parameters(MODEL_SHA256)
NOMINAL_INERTIA = _NOMINAL.inertia_kg_m2
NOMINAL_DAMPING = _NOMINAL.damping_nm_s_per_rad


def rk4_numpy(states: np.ndarray, actions: np.ndarray, inertia: float | np.ndarray = NOMINAL_INERTIA,
              damping: float | np.ndarray = NOMINAL_DAMPING) -> np.ndarray:
    q, v = states[..., 0].astype(float), states[..., 1].astype(float)
    u = np.asarray(actions, dtype=float)
    h = PHYSICS_DT_S

    def acc(vel):
        return (u - damping * vel) / inertia

    for _ in range(SUBSTEPS):
        k1q, k1v = v, acc(v)
        k2q = v + h * k1v / 2
        k2v = acc(k2q)
        k3q = v + h * k2v / 2
        k3v = acc(k3q)
        k4q = v + h * k3v
        k4v = acc(k4q)
        q = q + h * (k1q + 2 * k2q + 2 * k3q + k4q) / 6
        v = v + h * (k1v + 2 * k2v + 2 * k3v + k4v) / 6
    return np.stack([q, v], axis=-1)


def rk4_torch(states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Differentiable float32 version for physics-residual models ([...,2], [...])."""
    q, v = states[..., 0], states[..., 1]
    h, J, b = PHYSICS_DT_S, NOMINAL_INERTIA, NOMINAL_DAMPING
    for _ in range(SUBSTEPS):
        k1v = (actions - b * v) / J
        k2q = v + h * k1v / 2
        k2v = (actions - b * k2q) / J
        k3q = v + h * k2v / 2
        k3v = (actions - b * k3q) / J
        k4q = v + h * k3v
        k4v = (actions - b * k4q) / J
        q = q + h * (v + 2 * k2q + 2 * k3q + k4q) / 6
        v = v + h * (k1v + 2 * k2v + 2 * k3v + k4v) / 6
    return torch.stack([q, v], dim=-1)


def rk4_affine() -> tuple[np.ndarray, np.ndarray]:
    """Exact affine form of the nominal RK4 step: s' = A s + B u.

    RK4 applied to a linear ODE with held input is linear in (s, u), so the
    five substeps collapse into one 2x2 matrix and one input vector. Built
    by pushing the basis states and a unit torque through ``rk4_numpy``.
    """
    zero = np.zeros(2)
    A = np.stack([rk4_numpy(np.eye(2)[i][None], np.zeros(1))[0] for i in range(2)], axis=1)
    B = rk4_numpy(zero[None], np.ones(1))[0]
    return A, B


_A, _B = rk4_affine()


def rk4_torch_fused(states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Same map as ``rk4_torch`` as a single affine op (inference optimization)."""
    A = torch.as_tensor(_A, dtype=states.dtype, device=states.device)
    B = torch.as_tensor(_B, dtype=states.dtype, device=states.device)
    return states @ A.T + actions[..., None] * B
