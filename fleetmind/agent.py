"""CTDE Multi-Agent PPO (MAPPO) agent in pure PyTorch (CPU-friendly).

Centralized Training with Decentralized Execution (CTDE):
- Decentralized Actor takes local per-robot observation (46-D).
- Centralized Critic takes permutation-invariant global fleet state:
  [own_obs, mean(fleet_obs), max(fleet_obs)] (138-D).
Because the global state uses mean/max pooling, the trained model works for
any configurable fleet size (e.g., 2 to 6 robots) at execution time.
"""

from __future__ import annotations

import os
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from fleetmind.config import N_ACTIONS
from fleetmind.env import WarehouseEnv


def _ortho_init(module: nn.Module, gain: float = 1.0) -> nn.Module:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        nn.init.constant_(module.bias, 0.0)
    return module


class CTDEActorCritic(nn.Module):
    """Separate decentralized Actor MLP and centralized Critic MLP."""

    def __init__(
        self,
        obs_dim: int = WarehouseEnv.OBS_DIM,
        global_state_dim: int = WarehouseEnv.GLOBAL_STATE_DIM,
        n_actions: int = N_ACTIONS,
        actor_hidden: int = 192,
        critic_hidden: int = 256,
    ) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            _ortho_init(nn.Linear(obs_dim, actor_hidden), gain=np.sqrt(2.0)),
            nn.LayerNorm(actor_hidden),
            nn.Tanh(),
            _ortho_init(nn.Linear(actor_hidden, actor_hidden), gain=np.sqrt(2.0)),
            nn.LayerNorm(actor_hidden),
            nn.Tanh(),
            _ortho_init(nn.Linear(actor_hidden, n_actions), gain=0.01),
        )
        self.critic = nn.Sequential(
            _ortho_init(nn.Linear(global_state_dim, critic_hidden), gain=np.sqrt(2.0)),
            nn.LayerNorm(critic_hidden),
            nn.Tanh(),
            _ortho_init(nn.Linear(critic_hidden, critic_hidden), gain=np.sqrt(2.0)),
            nn.LayerNorm(critic_hidden),
            nn.Tanh(),
            _ortho_init(nn.Linear(critic_hidden, 1), gain=1.0),
        )

    def act_logits(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(obs)

    def value(self, global_state: torch.Tensor) -> torch.Tensor:
        return self.critic(global_state).squeeze(-1)

    def forward(
        self, obs: torch.Tensor, global_state: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.act_logits(obs), self.value(global_state)


class MAPPOAgent:
    """Wrapper around CTDEActorCritic providing action selection, saving, and loading."""

    def __init__(
        self,
        obs_dim: int = WarehouseEnv.OBS_DIM,
        global_state_dim: int = WarehouseEnv.GLOBAL_STATE_DIM,
        n_actions: int = N_ACTIONS,
        actor_hidden: int = 192,
        critic_hidden: int = 256,
        device: str = "cpu",
    ) -> None:
        self.obs_dim = obs_dim
        self.global_state_dim = global_state_dim
        self.n_actions = n_actions
        self.actor_hidden = actor_hidden
        self.critic_hidden = critic_hidden
        self.device = torch.device(device)
        self.network = CTDEActorCritic(
            obs_dim=obs_dim,
            global_state_dim=global_state_dim,
            n_actions=n_actions,
            actor_hidden=actor_hidden,
            critic_hidden=critic_hidden,
        ).to(self.device)

    @torch.no_grad()
    def act_stochastic(
        self, obs: np.ndarray, global_state: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample actions for all robots during training and evaluate centralized critic."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        gs_t = torch.as_tensor(global_state, dtype=torch.float32, device=self.device)
        logits, values = self.network(obs_t, gs_t)
        dist = Categorical(logits=logits)
        actions = dist.sample()
        log_probs = dist.log_prob(actions)
        return (
            actions.cpu().numpy().astype(np.int64),
            log_probs.cpu().numpy().astype(np.float32),
            values.cpu().numpy().astype(np.float32),
        )

    @torch.no_grad()
    def get_logits(self, obs: np.ndarray) -> np.ndarray:
        """Return raw actor logits (N, n_actions) for greedy or safety-shielded execution."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        logits = self.network.act_logits(obs_t)
        return logits.cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def act_greedy(self, obs: np.ndarray) -> np.ndarray:
        """Deterministic decentralized argmax action selection."""
        logits = self.get_logits(obs)
        return np.argmax(logits, axis=-1).astype(np.int64)

    @torch.no_grad()
    def estimate_values(self, global_state: np.ndarray) -> np.ndarray:
        gs_t = torch.as_tensor(global_state, dtype=torch.float32, device=self.device)
        values = self.network.value(gs_t)
        return values.cpu().numpy().astype(np.float32)

    def save(self, path: str, metadata: Dict[str, object] | None = None) -> None:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        payload = {
            "algorithm": "CTDE-MAPPO",
            "obs_dim": self.obs_dim,
            "global_state_dim": self.global_state_dim,
            "n_actions": self.n_actions,
            "actor_hidden": self.actor_hidden,
            "critic_hidden": self.critic_hidden,
            "state_dict": self.network.state_dict(),
            "metadata": metadata or {},
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "MAPPOAgent":
        payload = torch.load(path, map_location=device, weights_only=True)
        agent = cls(
            obs_dim=int(payload["obs_dim"]),
            global_state_dim=int(payload["global_state_dim"]),
            n_actions=int(payload["n_actions"]),
            actor_hidden=int(payload["actor_hidden"]),
            critic_hidden=int(payload["critic_hidden"]),
            device=device,
        )
        agent.network.load_state_dict(payload["state_dict"])
        agent.network.eval()
        return agent
