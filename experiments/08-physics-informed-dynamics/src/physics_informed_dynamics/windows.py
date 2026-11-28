"""Episode-local windows: K observed history steps plus H future steps.

A window never crosses an episode boundary, so splits (already disjoint by
scenario) stay disjoint at the window level. Every model family uses the
same start set for a given (K_max, H) so memberships are matched: a
memoryless model is not credited with starts that a history model cannot use.
"""

from dataclasses import dataclass

import numpy as np
import torch

from physics_informed_dynamics.dataset import Episode


@dataclass
class WindowSet:
    obs: torch.Tensor          # [S,2] observed (noisy) states, concatenated
    true: torch.Tensor         # [S,2] true states
    actions: torch.Tensor      # [A]
    state_base: torch.Tensor   # [N] index of window's first state (t - K)
    action_base: torch.Tensor  # [N]
    episode_index: np.ndarray  # [N] index into `episodes`
    start_step: np.ndarray     # [N] t (current step)
    history: int
    horizon: int
    episodes: list

    def __len__(self) -> int:
        return int(self.state_base.shape[0])

    def batch(self, idx: torch.Tensor, history: int, horizon: int, target: str = "obs"):
        """Return obs_hist [B,k+1,2], act_hist [B,k], future_actions [B,h], targets [B,h,2].

        `history`/`horizon` may be smaller than the window's; windows are
        right-aligned at the current step t so every caller predicts from t.
        """
        if history > self.history or horizon > self.horizon:
            raise ValueError("requested slice exceeds window")
        off = self.history - history
        sb, ab = self.state_base[idx] + off, self.action_base[idx] + off
        s_idx = sb[:, None] + torch.arange(history + horizon + 1)
        a_idx = ab[:, None] + torch.arange(history + horizon)
        obs = self.obs[s_idx]
        acts = self.actions[a_idx]
        tgt = (self.obs if target == "obs" else self.true)[s_idx[:, history + 1:]]
        return obs[:, :history + 1], acts[:, :history], acts[:, history:], tgt


def make_windows(episodes: list[Episode], history: int, horizon: int, stride: int = 1) -> WindowSet:
    obs, true, acts, sb, ab, ei, st = [], [], [], [], [], [], []
    s_off = a_off = 0
    for index, e in enumerate(episodes):
        T = e.length
        starts = np.arange(history, T - horizon + 1, stride)
        obs.append(e.obs)
        true.append(e.states)
        acts.append(e.actions)
        sb.append(s_off + starts - history)
        ab.append(a_off + starts - history)
        ei.append(np.full(len(starts), index))
        st.append(starts)
        s_off += T + 1
        a_off += T
    f32 = lambda a: torch.as_tensor(np.concatenate(a), dtype=torch.float32)
    return WindowSet(
        f32(obs), f32(true), f32(acts),
        torch.as_tensor(np.concatenate(sb), dtype=torch.long),
        torch.as_tensor(np.concatenate(ab), dtype=torch.long),
        np.concatenate(ei), np.concatenate(st), history, horizon, episodes,
    )


def transitions(episodes: list[Episode]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(obs_t, u_t, obs_{t+1}) rows for normalizer fitting."""
    return (np.concatenate([e.obs[:-1] for e in episodes]),
            np.concatenate([e.actions for e in episodes]),
            np.concatenate([e.obs[1:] for e in episodes]))
