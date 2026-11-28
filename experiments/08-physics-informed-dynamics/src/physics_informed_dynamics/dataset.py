"""Deterministic generation, storage, validation and loading of dataset v1.

Layout of ``<out>/<split>.npz`` (concatenated ragged episodes):

* ``states``  [S,2] float64 true (q rad, v rad/s), S = sum(T_e + 1)
* ``obs``     [S,2] float64 observed = true + Gaussian noise (per-episode sigma)
* ``actions`` [A]   float64 applied torque (N m), A = sum(T_e)
* ``disturbances`` [A] float64 unobserved external torque (diagnostic only)
* ``state_offsets`` / ``action_offsets`` [E+1] int64 episode boundaries

``manifest.json`` holds the config snapshot and hash, per-episode metadata
(scenario, physics, noise, policy), array SHA-256s and provenance.
"""

from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import tomllib
import zlib

import numpy as np

from physics_informed_dynamics.policies import make_policy
from physics_informed_dynamics.provenance import provenance
from physics_informed_dynamics.simulation import (
    CONTROL_DT_S, EpisodeSimulator, PhysicalParameters, TORQUE_LIMIT_NM,
)


SCHEMA_VERSION = 1
ID_SPLITS = ("train", "validation", "test_id")


@dataclass(frozen=True)
class Episode:
    episode_id: str
    scenario_id: str
    split: str
    states: np.ndarray        # [T+1,2] true
    obs: np.ndarray           # [T+1,2] observed
    actions: np.ndarray       # [T]
    disturbances: np.ndarray  # [T]
    meta: dict

    @property
    def length(self) -> int:
        return int(self.actions.shape[0])


def load_config(path: Path) -> dict:
    raw = path.read_bytes()
    config = tomllib.loads(raw.decode("utf-8"))
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported dataset config schema")
    config["_sha256"] = hashlib.sha256(raw).hexdigest()
    return config


def split_distribution(config: dict, split: str) -> dict:
    spec = dict(config["distributions"]["id"])
    spec.update(config["splits"][split].get("overrides", {}))
    return spec


def _uniform(rng, bounds) -> float:
    lo, hi = bounds
    return float(rng.uniform(lo, hi))


def _sample_mass(rng, spec) -> float:
    exclude = spec.get("mass_exclude_kg") or []
    for _ in range(10000):
        mass = _uniform(rng, spec["mass_kg"])
        if not exclude or not (exclude[0] <= mass <= exclude[1]):
            return mass
    raise ValueError("mass range is entirely excluded")


def _sample_initial(rng, spec) -> tuple[float, float]:
    q, v = _uniform(rng, spec["position0_rad"]), _uniform(rng, spec["velocity0_rad_s"])
    if spec.get("initial_state_symmetric_abs"):
        # Ranges are magnitudes; draw independent signs for position and velocity.
        q *= float(rng.choice([-1.0, 1.0]))
        v *= float(rng.choice([-1.0, 1.0]))
    return q, v


def _disturbance_profile(rng, spec, steps: int) -> np.ndarray:
    profile = np.zeros(steps)
    if rng.uniform() >= spec["disturbance_probability"]:
        return profile
    t = int(rng.integers(0, 50))
    while t < steps:
        duration = int(rng.integers(5, 31))
        profile[t:t + duration] = rng.choice([-1.0, 1.0]) * _uniform(rng, spec["disturbance_amplitude_nm"])
        t += duration + int(rng.integers(30, 120))
    return profile


def _stable_index(name: str) -> int:
    return zlib.crc32(name.encode("utf-8"))


def generate_split(config: dict, split: str) -> list[Episode]:
    """Generate every episode of one split from (seed, split name, scenario index)."""
    spec = split_distribution(config, split)
    count = int(config["splits"][split]["scenarios"])
    lo_steps, hi_steps = config["episode_steps"]
    episodes = []
    for scenario_index in range(count):
        scenario_rng = np.random.default_rng(
            np.random.SeedSequence([config["seed"], _stable_index(split), scenario_index]))
        friction = (0.0 if scenario_rng.uniform() < spec["friction_zero_probability"]
                    else _uniform(scenario_rng, spec["friction_nm"]))
        parameters = PhysicalParameters(
            _sample_mass(scenario_rng, spec), _uniform(scenario_rng, spec["damping"]), friction)
        family = str(scenario_rng.choice(spec["families"]))
        noise_level = _uniform(scenario_rng, spec["noise_level_rad"])
        simulator = EpisodeSimulator(parameters)
        scenario_id = f"{split}/s{scenario_index:04d}"
        for episode_index in range(int(config["episodes_per_scenario"])):
            rng = np.random.default_rng(np.random.SeedSequence(
                [config["seed"], _stable_index(split), scenario_index, episode_index + 1]))
            policy, policy_meta = make_policy(family, rng)
            steps = int(rng.integers(lo_steps, hi_steps + 1))
            disturbance = _disturbance_profile(rng, spec, steps)
            state = simulator.reset(*_sample_initial(rng, spec))
            sigma = np.array([noise_level, 10.0 * noise_level])
            states, obs, actions = [state], [state + sigma * rng.normal(size=2)], []
            termination = "time_limit"
            for t in range(steps):
                torque = policy(t, obs[-1])
                nxt = simulator.step(torque, float(disturbance[t]))
                if nxt is None:
                    termination = "invalid_state"
                    break
                actions.append(torque)
                states.append(nxt)
                obs.append(nxt + sigma * rng.normal(size=2))
            length = len(actions)
            episodes.append(Episode(
                episode_id=f"{scenario_id}/e{episode_index}", scenario_id=scenario_id, split=split,
                states=np.asarray(states), obs=np.asarray(obs), actions=np.asarray(actions),
                disturbances=disturbance[:length].copy(),
                meta={
                    "link_mass_kg": parameters.link_mass_kg,
                    "damping_nm_s_per_rad": parameters.damping_nm_s_per_rad,
                    "frictionloss_nm": parameters.frictionloss_nm,
                    "inertia_kg_m2": simulator.inertia_kg_m2,
                    "noise_position_rad": float(sigma[0]), "noise_velocity_rad_s": float(sigma[1]),
                    "policy_family": family, "policy": policy_meta,
                    "disturbed": bool(np.any(disturbance[:length] != 0)),
                    "steps": length, "termination": termination,
                },
            ))
    return episodes


def _arrays(episodes: list[Episode]) -> dict[str, np.ndarray]:
    state_offsets = np.cumsum([0] + [e.length + 1 for e in episodes]).astype(np.int64)
    action_offsets = np.cumsum([0] + [e.length for e in episodes]).astype(np.int64)
    return {
        "states": np.concatenate([e.states for e in episodes]),
        "obs": np.concatenate([e.obs for e in episodes]),
        "actions": np.concatenate([e.actions for e in episodes]),
        "disturbances": np.concatenate([e.disturbances for e in episodes]),
        "state_offsets": state_offsets, "action_offsets": action_offsets,
    }


def _npz_bytes(arrays: dict[str, np.ndarray]) -> bytes:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)  # uncompressed: byte-stable across runs
    return buffer.getvalue()


def build_dataset(config_path: Path, output_dir: Path) -> dict:
    """Generate all splits, validate them, and write arrays plus a manifest."""
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir}")
    config = load_config(config_path)
    splits = {name: generate_split(config, name) for name in config["splits"]}
    report = validate_splits(splits, config)
    output_dir.mkdir(parents=True)
    manifest = {
        "schema_version": SCHEMA_VERSION, "dataset_version": config["dataset_version"],
        "config_sha256": config["_sha256"],
        "config": {k: v for k, v in config.items() if not k.startswith("_")},
        "control_interval_s": CONTROL_DT_S, "torque_limit_nm": TORQUE_LIMIT_NM,
        "splits": {}, "validation": report, "provenance": provenance(),
    }
    for name, episodes in splits.items():
        blob = _npz_bytes(_arrays(episodes))
        (output_dir / f"{name}.npz").write_bytes(blob)
        manifest["splits"][name] = {
            "kind": config["splits"][name].get("kind", "in_distribution"),
            "sha256": hashlib.sha256(blob).hexdigest(),
            "scenarios": len({e.scenario_id for e in episodes}),
            "episodes": [{"episode_id": e.episode_id, "scenario_id": e.scenario_id, **e.meta}
                         for e in episodes],
            "transitions": int(sum(e.length for e in episodes)),
        }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


def validate_splits(splits: dict[str, list[Episode]], config: dict) -> dict:
    """Schema, temporal and leakage checks. Raises on any violation."""
    seen_scenarios: dict[str, str] = {}
    seen_episodes: set[str] = set()
    exclude = config["distributions"]["id"].get("mass_exclude_kg") or []
    for split, episodes in splits.items():
        for e in episodes:
            if e.episode_id in seen_episodes:
                raise ValueError(f"duplicate episode {e.episode_id}")
            seen_episodes.add(e.episode_id)
            owner = seen_scenarios.setdefault(e.scenario_id, split)
            if owner != split:
                raise ValueError(f"scenario {e.scenario_id} leaks across {owner} and {split}")
            T = e.length
            if (e.states.shape != (T + 1, 2) or e.obs.shape != (T + 1, 2)
                    or e.actions.shape != (T,) or e.disturbances.shape != (T,) or T < 2):
                raise ValueError(f"bad shapes in {e.episode_id}")
            for array in (e.states, e.obs, e.actions, e.disturbances):
                if not np.isfinite(array).all():
                    raise ValueError(f"non-finite values in {e.episode_id}")
            if np.any(np.abs(e.actions) > TORQUE_LIMIT_NM + 1e-12):
                raise ValueError(f"action exceeds limit in {e.episode_id}")
            # Temporal consistency: position increments must be explained by
            # velocities within the interval (|dq| <= max|v| * dt * 1.5 + tol).
            dq = np.abs(np.diff(e.states[:, 0]))
            vmax = np.maximum(np.abs(e.states[:-1, 1]), np.abs(e.states[1:, 1]))
            if np.any(dq > vmax * CONTROL_DT_S * 1.5 + 1e-6):
                raise ValueError(f"temporal discontinuity in {e.episode_id}")
            if split in ID_SPLITS and exclude and exclude[0] <= e.meta["link_mass_kg"] <= exclude[1]:
                raise ValueError(f"held-out mass band leaked into {split}")
    return {
        "episodes": len(seen_episodes), "scenarios": len(seen_scenarios),
        "checks": ["unique_episode_ids", "scenario_disjoint_splits", "shapes", "finite",
                   "action_limit", "temporal_continuity", "interp_mass_band_excluded_from_id"],
    }


def load_split(dataset_dir: Path, split: str, *, verify: bool = True) -> list[Episode]:
    manifest = json.loads((dataset_dir / "manifest.json").read_text())
    blob = (dataset_dir / f"{split}.npz").read_bytes()
    entry = manifest["splits"][split]
    if verify and hashlib.sha256(blob).hexdigest() != entry["sha256"]:
        raise ValueError(f"{split}.npz does not match manifest hash")
    arrays = np.load(io.BytesIO(blob))
    so, ao = arrays["state_offsets"], arrays["action_offsets"]
    episodes = []
    for i, meta in enumerate(entry["episodes"]):
        meta = dict(meta)
        episode_id, scenario_id = meta.pop("episode_id"), meta.pop("scenario_id")
        episodes.append(Episode(
            episode_id, scenario_id, split,
            arrays["states"][so[i]:so[i + 1]], arrays["obs"][so[i]:so[i + 1]],
            arrays["actions"][ao[i]:ao[i + 1]], arrays["disturbances"][ao[i]:ao[i + 1]], meta))
    return episodes


def nested_scenario_subset(episodes: list[Episode], fraction: float, seed: int = 0) -> list[Episode]:
    """Nested subsets: a fixed scenario permutation, truncated to `fraction`.

    Because the permutation is fixed, the 5% subset is contained in the 10%
    subset, and so on. Whole scenarios are kept together.
    """
    if not 0 < fraction <= 1:
        raise ValueError("fraction must lie in (0, 1]")
    scenarios = sorted({e.scenario_id for e in episodes})
    order = np.random.default_rng(seed).permutation(len(scenarios))
    keep = {scenarios[i] for i in order[:max(1, round(fraction * len(scenarios)))]}
    return [e for e in episodes if e.scenario_id in keep]


def coverage_report(splits: dict[str, list[Episode]]) -> dict:
    """Distribution diagnostics: ranges, quantiles, limit contact, (q,v,u) occupancy."""
    q_edges = np.linspace(-1.6, 1.6, 17)
    v_edges = np.linspace(-12, 12, 25)
    u_edges = np.linspace(-3, 3, 7)
    def occupancy(episodes):
        s = np.concatenate([e.states[:-1] for e in episodes])
        u = np.concatenate([e.actions for e in episodes])
        hist, _ = np.histogramdd(np.column_stack([s, u]), bins=(q_edges, v_edges, u_edges))
        return s, u, hist > 0

    _, _, reference = occupancy(splits["train"])
    report = {}
    for split, episodes in splits.items():
        s, u, occupied = occupancy(episodes)
        report[split] = {
            "transitions": int(len(u)),
            "position_quantiles_rad": np.quantile(s[:, 0], [0, .05, .5, .95, 1]).round(4).tolist(),
            "velocity_quantiles_rad_s": np.quantile(s[:, 1], [0, .05, .5, .95, 1]).round(4).tolist(),
            "action_quantiles_nm": np.quantile(u, [0, .05, .5, .95, 1]).round(4).tolist(),
            "near_limit_fraction": float(np.mean(np.abs(s[:, 0]) > 1.5)),
            "occupied_qvu_cells": int(occupied.sum()),
            "cells_outside_train_support": int((occupied & ~reference).sum()),
            "mass_range_kg": [min(e.meta["link_mass_kg"] for e in episodes),
                              max(e.meta["link_mass_kg"] for e in episodes)],
            "policy_families": sorted({e.meta["policy_family"] for e in episodes}),
        }
    return report
