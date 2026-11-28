"""Closed-loop integration of learned models with the Experiment 05 planner.

The planner, cost, PD/integral controllers, episode runner and metrics are
imported unchanged from ``model_predictive_control``. This module adds:

* ``RandomizedPlant`` — the truth plant with this experiment's mass/damping/
  friction and an unobserved disturbance, behind the Stage 5 plant interface
  (including joint-limit termination, counted as a constraint violation);
* ``BatchedPredictor`` — exposes any rollout model (RK4 or learned) through
  ``predict`` / ``predict_batch`` at the nominal Stage 5 context;
* ``HistoryMPC`` — a receding-horizon controller that feeds the *observed*
  closed-loop history into a history model's context encoder before planning.
  Predictors never see the truth plant's parameters or disturbance.
"""

from collections import deque

import numpy as np
import torch

from forward_dynamics.types import DynamicsState
from model_predictive_control.contracts import (
    ControlDecision, NOMINAL_CONTEXT, PlantStep, POSITION_LIMIT_RAD, TORQUE_LIMIT_NM,
)
from model_predictive_control.planner import plan
from physics_informed_dynamics.physics import rk4_numpy
from physics_informed_dynamics.simulation import EpisodeSimulator, PhysicalParameters, SUBSTEPS


class RandomizedPlant:
    def __init__(self, parameters: PhysicalParameters, disturbance_nm: np.ndarray | None = None):
        self.sim = EpisodeSimulator(parameters)
        self.disturbance = disturbance_nm
        self.t = 0
        self.applied: list[float] = []   # torques actually applied (after fallback/saturation)

    def reset(self, state: DynamicsState) -> DynamicsState:
        self.t = 0
        self.applied = []
        s = self.sim.reset(float(state.position_rad), float(state.velocity_rad_s))
        return DynamicsState(float(s[0]), float(s[1]))

    def advance(self, applied_torque_nm: float) -> PlantStep:
        d = 0.0 if self.disturbance is None or self.t >= len(self.disturbance) else float(self.disturbance[self.t])
        self.t += 1
        self.applied.append(float(applied_torque_nm))
        s = self.sim.step(float(applied_torque_nm), d)
        if s is None:
            return PlantStep(None, SUBSTEPS, "invalid_state")
        state = DynamicsState(float(s[0]), float(s[1]))
        if abs(state.position_rad) > POSITION_LIMIT_RAD:
            return PlantStep(state, SUBSTEPS, "joint_limit")
        return PlantStep(state, SUBSTEPS)


class BatchedPredictor:
    """Stateless (or fixed-context) predictor at the Stage 5 seam."""

    def __init__(self, predictor_id: str, model=None):
        self.predictor_id = predictor_id
        self.model = model
        self.context_vector = None

    def predict_batch(self, states, actions, context) -> np.ndarray:
        if context != NOMINAL_CONTEXT:
            raise ValueError("unsupported context")
        if self.model is None:
            return rk4_numpy(np.asarray(states, float), np.asarray(actions, float))
        with torch.inference_mode():
            s = torch.as_tensor(states, dtype=torch.float32)
            u = torch.as_tensor(actions, dtype=torch.float32)
            c = None if self.context_vector is None else self.context_vector.expand(len(s), -1)
            return self.model.step(s, u, c).double().numpy()

    def predict(self, state, applied_torque_nm, context) -> DynamicsState:
        out = self.predict_batch(np.array([[state.position_rad, state.velocity_rad_s]]),
                                 np.array([applied_torque_nm]), context)[0]
        return DynamicsState(float(out[0]), float(out[1]))


class MPCController:
    """Random-shooting MPC with an optional feedback candidate (Stage 5 planner)."""

    def __init__(self, predictor: BatchedPredictor, weights, *, horizon: int, candidates: int,
                 seed: int, feedback=None, plant: RandomizedPlant | None = None):
        self.predictor, self.weights = predictor, weights
        self.horizon, self.candidates, self.feedback = horizon, candidates, feedback
        self.rng = np.random.default_rng(seed)
        history = getattr(predictor.model, "config", None)
        self.k = history.history if history is not None else 0
        self.obs = deque(maxlen=self.k + 1)
        self.acts = deque(maxlen=self.k)
        self.plant = plant
        if self.k and plant is None:
            raise ValueError("history MPC needs the plant's applied-torque record")

    def __call__(self, state: DynamicsState, target_position_rad: float) -> ControlDecision:
        if self.k:
            if self.plant.applied:
                self.acts.append(self.plant.applied[-1])
            self.obs.append((state.position_rad, state.velocity_rad_s))
            if len(self.obs) == self.k + 1:   # until then: plan with a zero (nominal) context
                with torch.inference_mode():
                    o = torch.tensor([list(self.obs)], dtype=torch.float32)
                    a = torch.tensor([list(self.acts)], dtype=torch.float32)
                    self.predictor.context_vector = self.predictor.model.context(o, a)
            else:
                self.predictor.context_vector = torch.zeros(1, self.predictor.model.config.context)
        result = plan(self.predictor, NOMINAL_CONTEXT, state, target_position_rad, self.weights,
                      horizon=self.horizon, candidate_count=self.candidates, rng=self.rng,
                      feedback=self.feedback, batched=True)
        torque = None if result.actions_nm is None else float(result.actions_nm[0])
        if torque is not None:
            torque = max(-TORQUE_LIMIT_NM, min(TORQUE_LIMIT_NM, torque))
        return ControlDecision(torque, result.predictor_calls, result.candidates,
                               result.candidates - result.feasible_candidates)
