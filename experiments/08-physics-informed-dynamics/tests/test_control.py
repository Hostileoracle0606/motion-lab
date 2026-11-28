import numpy as np
import torch

from forward_dynamics.types import DynamicsState
from model_predictive_control.closed_loop import PDController, run_episode
from model_predictive_control.contracts import NOMINAL_CONTEXT, Scenario
from model_predictive_control.planner import CostWeights
from physics_informed_dynamics.control import BatchedPredictor, MPCController, RandomizedPlant
from physics_informed_dynamics.models import DynamicsModel, ModelConfig, Normalizer
from physics_informed_dynamics.physics import rk4_numpy
from physics_informed_dynamics.simulation import NOMINAL_PARAMETERS, PhysicalParameters

WEIGHTS = CostWeights(position=1.0, velocity=0.1, effort=0.002, terminal_position=20.0)


def test_plant_terminates_at_joint_limit_and_records_torque():
    plant = RandomizedPlant(NOMINAL_PARAMETERS)
    plant.reset(DynamicsState(1.4, 4.0))
    steps = [plant.advance(3.0) for _ in range(20)]
    assert any(s.termination == "joint_limit" for s in steps)
    assert plant.applied[:3] == [3.0, 3.0, 3.0]


def test_rk4_predictor_matches_prior_and_mpc_reaches_target():
    p = BatchedPredictor("rk4")
    s, u = np.array([[0.1, 0.5]]), np.array([1.0])
    np.testing.assert_allclose(p.predict_batch(s, u, NOMINAL_CONTEXT), rk4_numpy(s, u))
    plant = RandomizedPlant(NOMINAL_PARAMETERS)
    controller = MPCController(p, WEIGHTS, horizon=30, candidates=32, seed=0,
                               feedback=PDController(2.0, 1.3), plant=plant)
    episode = run_episode(plant, Scenario("t", DynamicsState(-0.5, 0.0), 0.5, 200), controller,
                          controller_id="mpc", seed=0, fallback=PDController(2.0, 1.3))
    assert abs(episode.steps[-1].next_state.position_rad - 0.5) < 0.1


def test_history_mpc_feeds_aligned_observed_history():
    torch.manual_seed(0)
    model = DynamicsModel(ModelConfig("history", history=4, hidden=8, context=4), Normalizer.identity())
    seen = []
    original = model.context

    def spy(o, a):
        seen.append((o.clone(), a.clone()))
        return original(o, a)

    model.context = spy
    plant = RandomizedPlant(PhysicalParameters(1.5, 0.05, 0.05))
    controller = MPCController(BatchedPredictor("h", model), WEIGHTS, horizon=5, candidates=4,
                               seed=0, feedback=PDController(2.0, 1.3), plant=plant)
    episode = run_episode(plant, Scenario("t", DynamicsState(0.0, 0.0), 0.4, 8), controller,
                          controller_id="h", seed=0, fallback=PDController(2.0, 1.3))
    o, a = seen[-1]           # decision at step 7: obs s3..s7, actions a3..a6
    states = [episode.steps[0].state] + [st.next_state for st in episode.steps]
    assert o.shape == (1, 5, 2) and a.shape == (1, 4)
    np.testing.assert_allclose(o[0, -1].numpy(), [states[7].position_rad, states[7].velocity_rad_s], atol=1e-6)
    np.testing.assert_allclose(a[0].numpy(), [st.applied_torque_nm for st in episode.steps[3:7]], atol=1e-6)
