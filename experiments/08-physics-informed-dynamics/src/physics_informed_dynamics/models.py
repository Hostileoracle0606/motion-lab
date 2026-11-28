"""Learned one-link dynamics families sharing one rollout interface.

All families map an observed state s_t = (q, v), applied torque u_t and
(optionally) a K-step history to a physical next-state estimate:

* ``direct``   : s_{t+1} = D_s( f([n(s), n(u)]) )                      (absolute)
* ``delta``    : s_{t+1} = s + D_d( f([n(s), n(u)]) )                  (increment)
* ``physics``  : s_{t+1} = RK4_nom(s,u) + D_r( f([n(s), n(u)]) )       (residual on prior)
* ``history``  : s_{t+1} = P(s,u) + D( g([n(s), n(u), c]) ),
                 c = GRU({n(s_k), n(u_k), n(e_k)}_{k=t-K}^{t-1}),
                 e_k = s_{k+1} - P(s_k, u_k) the observed one-step innovation,
                 P = RK4_nom when ``physics_prior`` else identity (delta form).

n(.) / D(.) are train-fitted affine (de)normalizations. The history context
c is computed once from *observed* history and held fixed during a rollout:
plant parameters are constant within an episode, so c acts as an implicit
system-identification estimate. Future observations never enter a rollout.
"""

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from physics_informed_dynamics.physics import rk4_torch, rk4_torch_fused


FAMILIES = ("direct", "delta", "physics", "history")


@dataclass(frozen=True)
class ModelConfig:
    family: str
    hidden: int = 64
    depth: int = 2
    history: int = 0              # K observed steps for the context encoder
    context: int = 16             # GRU hidden / context width
    physics_prior: bool = True    # only meaningful for `history`
    normalize: bool = True
    activation: str = "silu"
    dropout: float = 0.0

    def __post_init__(self):
        if self.family not in FAMILIES:
            raise ValueError(f"unknown family {self.family}")
        if (self.family == "history") != (self.history > 0):
            raise ValueError("history > 0 exactly for the history family")
        if self.hidden < 1 or self.depth < 1:
            raise ValueError("hidden and depth must be positive")

    @property
    def uses_physics(self) -> bool:
        return self.family == "physics" or (self.family == "history" and self.physics_prior)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Normalizer:
    """Train-only statistics (float64), stored with each checkpoint."""
    state_mean: np.ndarray
    state_std: np.ndarray
    action_mean: float
    action_std: float
    delta_mean: np.ndarray
    delta_std: np.ndarray
    residual_mean: np.ndarray
    residual_std: np.ndarray
    fit_rows: int

    def to_dict(self) -> dict:
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, d: dict) -> "Normalizer":
        return cls(**{k: (np.asarray(v) if isinstance(v, list) else v) for k, v in d.items()})

    @classmethod
    def identity(cls, fit_rows: int = 0) -> "Normalizer":
        z, o = np.zeros(2), np.ones(2)
        return cls(z, o, 0.0, 1.0, z, o, z, o, fit_rows)


def _act(name: str) -> nn.Module:
    return {"silu": nn.SiLU, "tanh": nn.Tanh, "relu": nn.ReLU}[name]()


def _mlp(inputs: int, hidden: int, depth: int, outputs: int, activation: str, dropout: float):
    layers, width = [], inputs
    for _ in range(depth):
        layers += [nn.Linear(width, hidden), _act(activation)]
        if dropout:
            layers.append(nn.Dropout(dropout))
        width = hidden
    layers.append(nn.Linear(width, outputs))
    net = nn.Sequential(*layers)
    nn.init.zeros_(net[-1].weight)  # start at the prior / zero increment
    nn.init.zeros_(net[-1].bias)
    return net


class DynamicsModel(nn.Module):
    def __init__(self, config: ModelConfig, normalizer: Normalizer):
        super().__init__()
        self.config = config
        if not config.normalize:
            normalizer = Normalizer.identity(normalizer.fit_rows)
        self.normalizer = normalizer
        f32 = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), dtype=torch.float32)
        self.register_buffer("s_mean", f32(normalizer.state_mean))
        self.register_buffer("s_std", f32(normalizer.state_std))
        self.register_buffer("u_mean", f32(normalizer.action_mean))
        self.register_buffer("u_std", f32(normalizer.action_std))
        if config.family == "direct":
            out_mean, out_std = normalizer.state_mean, normalizer.state_std
        elif config.uses_physics:
            out_mean, out_std = normalizer.residual_mean, normalizer.residual_std
        else:
            out_mean, out_std = normalizer.delta_mean, normalizer.delta_std
        self.register_buffer("o_mean", f32(out_mean))
        self.register_buffer("o_std", f32(out_std))
        # Inference-only switch: evaluate the RK4 prior as its exact affine form.
        self.fused_prior = False
        extra = config.context if config.family == "history" else 0
        self.head = _mlp(3 + extra, config.hidden, config.depth, 2, config.activation, config.dropout)
        if config.family == "history":
            self.encoder = nn.GRU(5, config.context, batch_first=True)

    # -- helpers -----------------------------------------------------------
    def _features(self, s, u):
        return torch.cat([(s - self.s_mean) / self.s_std, ((u - self.u_mean) / self.u_std)[..., None]], -1)

    def _prior(self, s, u):
        if self.config.family == "direct":
            return torch.zeros_like(s)
        if self.config.uses_physics:
            return rk4_torch_fused(s, u) if self.fused_prior else rk4_torch(s, u)
        return s

    def context(self, obs_hist: torch.Tensor, act_hist: torch.Tensor) -> torch.Tensor | None:
        """obs_hist [B,K+1,2] (ends at current obs), act_hist [B,K] -> [B,C]."""
        if self.config.family != "history":
            return None
        s_k, s_next, u_k = obs_hist[:, :-1], obs_hist[:, 1:], act_hist
        innovation = (s_next - self._prior(s_k, u_k) - self.o_mean) / self.o_std
        seq = torch.cat([self._features(s_k, u_k), innovation], -1)
        _, h = self.encoder(seq)
        return h[-1]

    def step(self, s: torch.Tensor, u: torch.Tensor, c: torch.Tensor | None = None) -> torch.Tensor:
        x = self._features(s, u)
        if c is not None:
            x = torch.cat([x, c], -1)
        return self._prior(s, u) + self.head(x) * self.o_std + self.o_mean

    def rollout(self, obs_hist: torch.Tensor, act_hist: torch.Tensor,
                future_actions: torch.Tensor) -> torch.Tensor:
        """Autoregressive H-step prediction [B,H,2] from the last observed state."""
        c = self.context(obs_hist, act_hist)
        s = obs_hist[:, -1]
        outs = []
        for h in range(future_actions.shape[1]):
            s = self.step(s, future_actions[:, h], c)
            outs.append(s)
        return torch.stack(outs, 1)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def fit_normalizer(obs: np.ndarray, actions: np.ndarray, next_obs: np.ndarray) -> Normalizer:
    """Fit on training transitions only (callers pass the train split)."""
    from physics_informed_dynamics.physics import rk4_numpy

    def stats(x):
        std = x.std(0)
        return x.mean(0), np.where(std < 1e-12, 1.0, std)

    delta = next_obs - obs
    residual = next_obs - rk4_numpy(obs, actions)
    sm, ss = stats(obs)
    dm, ds = stats(delta)
    rm, rs = stats(residual)
    return Normalizer(sm, ss, float(actions.mean()), float(max(actions.std(), 1e-12)),
                      dm, ds, rm, rs, int(len(actions)))
