"""Parameter-randomized MuJoCo episodes for the checksummed one-link plant.

The base XML is the Experiment 01 model (verified by SHA-256). Each episode
mutates only link mass, joint damping and dry friction (``frictionloss``);
geometry, armature, limits, actuator and timestep are unchanged. An optional
external torque (``qfrc_applied``) models an unobserved disturbance: it is
recorded for diagnostics but never offered to a predictor as an input.
"""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from forward_dynamics.mujoco_predictor import MODEL_SHA256, MUJOCO_VERSION


REPO_ROOT = Path(__file__).resolve().parents[4]
BASE_MODEL_PATH = REPO_ROOT / "experiments/01-feedback-control/models/one_link.xml"
PHYSICS_DT_S = 0.002
SUBSTEPS = 5
CONTROL_DT_S = PHYSICS_DT_S * SUBSTEPS
TORQUE_LIMIT_NM = 3.0
POSITION_LIMIT_RAD = 1.570796
NOMINAL_MASS_KG = 1.0
NOMINAL_DAMPING = 0.05
NOMINAL_FRICTION_NM = 0.0


@dataclass(frozen=True)
class PhysicalParameters:
    link_mass_kg: float
    damping_nm_s_per_rad: float
    frictionloss_nm: float

    def __post_init__(self) -> None:
        if not (self.link_mass_kg > 0 and self.damping_nm_s_per_rad >= 0
                and self.frictionloss_nm >= 0):
            raise ValueError("mass must be positive; damping and friction nonnegative")


NOMINAL_PARAMETERS = PhysicalParameters(NOMINAL_MASS_KG, NOMINAL_DAMPING, NOMINAL_FRICTION_NM)


def _base_xml() -> bytes:
    content = BASE_MODEL_PATH.read_bytes()
    if hashlib.sha256(content).hexdigest() != MODEL_SHA256:
        raise ValueError("base model checksum mismatch")
    if mujoco.__version__ != MUJOCO_VERSION:
        raise ValueError("unsupported MuJoCo version")
    return content


def build_model(parameters: PhysicalParameters) -> mujoco.MjModel:
    """Compile the base plant with the given mass, damping and friction."""
    root = ET.fromstring(_base_xml())
    root.find(".//geom[@name='arm_link']").set("mass", repr(float(parameters.link_mass_kg)))
    joint = root.find(".//joint[@name='hinge']")
    joint.set("damping", repr(float(parameters.damping_nm_s_per_rad)))
    joint.set("frictionloss", repr(float(parameters.frictionloss_nm)))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_AUTORESET)
    if model.opt.timestep != PHYSICS_DT_S or (model.nq, model.nv, model.nu) != (1, 1, 1):
        raise ValueError("unexpected compiled model")
    return model


def effective_inertia(model: mujoco.MjModel) -> float:
    """Generalized inertia (incl. armature) from the compiled mass matrix."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    matrix = np.empty((1, 1))
    mujoco.mj_fullM(model, data, matrix)
    return float(matrix[0, 0])


class EpisodeSimulator:
    """Hold one compiled model; step with a held torque and optional disturbance."""

    def __init__(self, parameters: PhysicalParameters) -> None:
        self.parameters = parameters
        self.model = build_model(parameters)
        self.data = mujoco.MjData(self.model)
        self.inertia_kg_m2 = effective_inertia(self.model)

    def reset(self, position_rad: float, velocity_rad_s: float) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0] = position_rad
        self.data.qvel[0] = velocity_rad_s
        mujoco.mj_forward(self.model, self.data)
        return np.array([self.data.qpos[0], self.data.qvel[0]])

    def set_state(self, state: np.ndarray) -> None:
        self.reset(float(state[0]), float(state[1]))

    def step(self, torque_nm: float, disturbance_nm: float = 0.0) -> np.ndarray | None:
        """Advance one 10 ms control interval; None if MuJoCo reports instability."""
        if abs(torque_nm) > TORQUE_LIMIT_NM + 1e-12:
            raise ValueError("torque exceeds actuator limit")
        self.data.ctrl[0] = torque_nm
        self.data.qfrc_applied[0] = disturbance_nm
        warnings = (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL,
                    mujoco.mjtWarning.mjWARN_BADQACC)
        before = [self.data.warning[w].number for w in warnings]
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
        state = np.array([self.data.qpos[0], self.data.qvel[0]])
        if (not np.isfinite(state).all()
                or [self.data.warning[w].number for w in warnings] != before):
            return None
        return state


def simulate_one_step_batch(parameters: PhysicalParameters, states: np.ndarray,
                            actions: np.ndarray) -> np.ndarray:
    """Stateless simulator query for many (state, action) rows (reference predictor)."""
    simulator = EpisodeSimulator(parameters)
    out = np.empty_like(states, dtype=float)
    for index, (state, action) in enumerate(zip(states, actions)):
        simulator.set_state(state)
        result = simulator.step(float(action))
        out[index] = np.nan if result is None else result
    return out
