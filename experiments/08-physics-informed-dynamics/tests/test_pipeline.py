"""Partitioning, physics, windows, models, training and statistics checks."""

import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from forward_dynamics.analytical import AnalyticalRK4Predictor
from forward_dynamics.plant import expected_plant_parameters
from forward_dynamics.mujoco_predictor import MODEL_SHA256
from forward_dynamics.types import DynamicsContext, DynamicsState
from physics_informed_dynamics import dataset as ds
from physics_informed_dynamics.evaluation import baseline_rollout, summarize, true_future
from physics_informed_dynamics.models import DynamicsModel, ModelConfig
from physics_informed_dynamics.physics import rk4_numpy, rk4_torch
from physics_informed_dynamics.stats import bootstrap_rmse, paired_relative_reduction
from physics_informed_dynamics.training import (
    TrainConfig, fit_train_normalizer, load_checkpoint, save_checkpoint, train_model,
)
from physics_informed_dynamics.windows import make_windows


CONFIG = Path(__file__).resolve().parents[1] / "configs/dataset-v1.toml"


@pytest.fixture(scope="module")
def small_config():
    config = ds.load_config(CONFIG)
    config = copy.deepcopy(config)
    for split in config["splits"].values():
        split["scenarios"] = 3
    config["episode_steps"] = [40, 60]
    return config


@pytest.fixture(scope="module")
def small_splits(small_config):
    return {name: ds.generate_split(small_config, name) for name in ("train", "validation", "ood_noise")}


def test_generation_is_deterministic(small_config, small_splits):
    again = ds.generate_split(small_config, "train")
    for a, b in zip(small_splits["train"], again):
        assert a.episode_id == b.episode_id
        np.testing.assert_array_equal(a.states, b.states)
        np.testing.assert_array_equal(a.obs, b.obs)
        np.testing.assert_array_equal(a.actions, b.actions)


def test_validation_accepts_clean_splits_and_rejects_scenario_leak(small_config, small_splits):
    ds.validate_splits(small_splits, small_config)
    leaked = dict(small_splits)
    e = small_splits["train"][0]
    leaked["validation"] = small_splits["validation"] + [
        ds.Episode(e.episode_id + "-copy", e.scenario_id, "validation", e.states, e.obs,
                   e.actions, e.disturbances, e.meta)]
    with pytest.raises(ValueError, match="leaks"):
        ds.validate_splits(leaked, small_config)


def test_validation_rejects_temporal_discontinuity(small_config, small_splits):
    e = small_splits["train"][0]
    states = e.states.copy()
    states[10, 0] += 0.5
    broken = {"train": [ds.Episode(e.episode_id, e.scenario_id, "train", states, e.obs,
                                   e.actions, e.disturbances, e.meta)]}
    with pytest.raises(ValueError, match="temporal"):
        ds.validate_splits(broken, small_config)


def test_interpolation_band_is_excluded_from_id_splits():
    config = ds.load_config(CONFIG)
    spec = ds.split_distribution(config, "train")
    rng = np.random.default_rng(0)
    masses = [ds._sample_mass(rng, spec) for _ in range(2000)]
    lo, hi = spec["mass_exclude_kg"]
    assert not any(lo <= m <= hi for m in masses)
    interp = ds.split_distribution(config, "ood_mass_interp")
    assert all(lo <= ds._sample_mass(rng, interp) <= hi for _ in range(200))


def test_noise_changes_observations_but_not_true_states(small_splits):
    for e in small_splits["ood_noise"]:
        assert e.meta["noise_position_rad"] >= 0.004
        assert np.std(e.obs[:, 0] - e.states[:, 0]) > 0.002


def test_nested_subsets_are_nested_and_scenario_whole(small_splits):
    eps = small_splits["train"]
    a = ds.nested_scenario_subset(eps, 0.34)
    b = ds.nested_scenario_subset(eps, 0.67)
    sa, sb = {e.scenario_id for e in a}, {e.scenario_id for e in b}
    assert sa <= sb and len(sa) < len(sb)
    for subset in (a, b):
        kept = {e.scenario_id for e in subset}
        assert sum(e.scenario_id in kept for e in eps) == len(subset)


def test_rk4_matches_stage3_analytical_predictor():
    params = expected_plant_parameters(MODEL_SHA256)
    reference = AnalyticalRK4Predictor(params, 0.002)
    context = DynamicsContext(params.environment_id, params.environment_version, 0.010, 3.0)
    rng = np.random.default_rng(1)
    states = rng.uniform([-1.5, -5], [1.5, 5], size=(20, 2))
    actions = rng.uniform(-3, 3, size=20)
    batch = rk4_numpy(states, actions)
    for s, u, b in zip(states, actions, batch):
        r = reference.predict(DynamicsState(*s), float(u), context)
        np.testing.assert_allclose(b, [r.position_rad, r.velocity_rad_s], rtol=0, atol=1e-12)
    t = rk4_torch(torch.tensor(states, dtype=torch.float64), torch.tensor(actions))
    np.testing.assert_allclose(t.numpy(), batch, atol=1e-12)


def test_windows_stay_inside_episodes_and_align_targets(small_splits):
    eps = small_splits["train"]
    w = make_windows(eps, history=4, horizon=3)
    obs_h, act_h, fut, tgt = w.batch(torch.arange(len(w)), 4, 3)
    for i in range(len(w)):
        e = eps[w.episode_index[i]]
        t = w.start_step[i]
        assert 4 <= t <= e.length - 3
        np.testing.assert_allclose(obs_h[i, -1].numpy(), e.obs[t], atol=1e-6)
        np.testing.assert_allclose(tgt[i, 0].numpy(), e.obs[t + 1], atol=1e-6)
        np.testing.assert_allclose(fut[i].numpy(), e.actions[t:t + 3], atol=1e-6)
        np.testing.assert_allclose(act_h[i].numpy(), e.actions[t - 4:t], atol=1e-6)


def test_physics_model_starts_at_rk4_prior(small_splits):
    norm = fit_train_normalizer(small_splits["train"])
    assert norm.fit_rows == sum(e.length for e in small_splits["train"])
    model = DynamicsModel(ModelConfig("physics"), norm)
    s = torch.tensor([[0.3, 1.0], [-1.0, -2.0]])
    u = torch.tensor([1.0, -0.5])
    expected = rk4_torch(s, u) + torch.tensor(norm.residual_mean, dtype=torch.float32)
    torch.testing.assert_close(model.step(s, u), expected)


def test_history_context_ignores_the_future(small_splits):
    norm = fit_train_normalizer(small_splits["train"])
    torch.manual_seed(0)
    model = DynamicsModel(ModelConfig("history", history=4), norm)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.1)
    w = make_windows(small_splits["train"], history=4, horizon=5)
    obs_h, act_h, fut, _ = w.batch(torch.arange(8), 4, 5)
    a = model.rollout(obs_h, act_h, fut)
    obs_mod = obs_h.clone()
    obs_mod[:, 0] += 0.3  # changing history must change the prediction
    assert not torch.allclose(model.rollout(obs_mod, act_h, fut), a)
    fut_mod = fut.clone()
    fut_mod[:, 3:] = 0.0  # later actions cannot affect earlier predictions
    torch.testing.assert_close(model.rollout(obs_h, act_h, fut_mod)[:, :3], a[:, :3])


def test_training_is_deterministic_and_checkpoint_roundtrips(small_splits, tmp_path):
    norm = fit_train_normalizer(small_splits["train"])
    tw = make_windows(small_splits["train"], 16, 10)
    vw = make_windows(small_splits["validation"], 16, 10)
    cfg = TrainConfig(max_epochs=3, batch_size=64)
    m1, r1 = train_model(ModelConfig("physics", hidden=16), cfg, tw, vw, norm)
    m2, r2 = train_model(ModelConfig("physics", hidden=16), cfg, tw, vw, norm)
    for a, b in zip(m1.parameters(), m2.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert r1["history"][-1]["train_loss"] < r1["history"][0]["train_loss"]
    save_checkpoint(tmp_path / "ckpt", m1, cfg, r1, {"fitted_normalizer": norm.to_dict()})
    loaded, _ = load_checkpoint(tmp_path / "ckpt")
    obs_h, act_h, fut, _ = vw.batch(torch.arange(5), 0, 4)
    torch.testing.assert_close(loaded.rollout(obs_h, act_h, fut), m1.rollout(obs_h, act_h, fut))


def test_oracle_simulator_is_exact_without_noise_or_disturbance():
    config = ds.load_config(CONFIG)
    config["splits"] = {"train": {"scenarios": 2}}
    config["distributions"]["id"].update(noise_level_rad=[0.0, 0.0], disturbance_probability=0.0)
    config["episode_steps"] = [40, 40]
    eps = ds.generate_split(config, "train")
    w = make_windows(eps, 0, 20, stride=5)
    pred = baseline_rollout("mujoco_oracle", w, 20)
    # Windows hold float32 states: the comparison floor is ~1e-7, far below reported errors.
    np.testing.assert_allclose(pred, true_future(w, 20), atol=1e-6)
    s = summarize(pred - true_future(w, 20), pred, horizons=(1, 20))
    assert s["20"]["divergence_rate"] == 0.0


def test_cluster_bootstrap_and_paired_reduction():
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(30), 20)
    sq = rng.exponential(size=600)
    boot = bootstrap_rmse(sq, clusters, draws=500)
    assert boot["ci_low"] <= boot["estimate"] <= boot["ci_high"]
    same = paired_relative_reduction(sq, sq, clusters, draws=200)
    assert same["estimate"] == 0.0 and same["ci_low"] == same["ci_high"] == 0.0
    better = paired_relative_reduction(sq * 0.25, sq, clusters, draws=200)
    assert better["estimate"] == pytest.approx(0.5)


def test_fused_rk4_prior_is_the_same_map():
    from physics_informed_dynamics.physics import rk4_torch_fused
    rng = np.random.default_rng(3)
    s = torch.tensor(rng.uniform([-1.5, -6], [1.5, 6], size=(500, 2)))
    u = torch.tensor(rng.uniform(-3, 3, size=500))
    torch.testing.assert_close(rk4_torch_fused(s, u), rk4_torch(s, u), rtol=0, atol=1e-12)
    s32, u32 = s.float(), u.float()
    torch.testing.assert_close(rk4_torch_fused(s32, u32), rk4_torch(s32, u32), rtol=0, atol=2e-6)


def test_saturation_keeps_diverged_rollouts_in_the_error():
    from physics_informed_dynamics.evaluation import saturate
    pred = np.array([[[0.1, 1.0], [np.nan, np.inf], [1e30, -1e30]]])
    true = np.zeros_like(pred)
    err = saturate(pred) - true
    assert np.isfinite(err).all()
    np.testing.assert_allclose(err[0, 2], [np.pi, -50.0])
    s = summarize(err, pred, horizons=(1, 3))
    assert s["3"]["finite"] == 1 and s["3"]["divergence_rate"] == 1.0
    assert s["3"]["position_rmse"] == pytest.approx(np.pi)
