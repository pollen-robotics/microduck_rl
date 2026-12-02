"""FastTD3 networks: tanh actor with per-env exploration std, twin C51 critic, ONNX policy wrapper.

Architectures follow the reference (fast_td3/fast_td3.py, non-SimNorm path):
  actor : obs -> H -> H/2 -> H/4 -> act, ReLU, tanh head, head init N(0, init_scale)
  critic: [obs, act] -> H -> H/2 -> H/4 -> num_atoms logits, ReLU, two independent Q nets.

Actions live in the NORMALIZED space [-1, 1] everywhere inside the algorithm (buffer, critic,
target smoothing). The env receives `action_bound * clamp(a, -1, 1)` (env-native units, rad
offsets from HOME for the microduck joint_pos term at scale 1.0), and the exported ONNX emits
`action_bound * tanh(...)` — the same quantity, so deployment code is unchanged.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from rsl_rl.modules import EmpiricalNormalization


def project_distribution(
    next_probs: torch.Tensor,
    rewards: torch.Tensor,
    bootstrap: torch.Tensor,
    discount: torch.Tensor,
    support: torch.Tensor,
) -> torch.Tensor:
    """C51 categorical projection of `r + bootstrap * discount * Z'` onto the fixed `support`.

    Mirrors DistributionalQNetwork.projection in the reference, including its fix for atoms that
    land exactly on a support point (l == u would otherwise drop that atom's mass).

    Args:
        next_probs: [B, A] target distribution (softmax) at the bootstrap state.
        rewards:    [B] (n-step) discounted reward sums.
        bootstrap:  [B] 1.0 to bootstrap, 0.0 at a true termination.
        discount:   [B] gamma ** effective_n_steps.
        support:    [A] atom values, linspace(v_min, v_max, A).
    Returns:
        [B, A] projected probabilities (rows sum to 1 when next_probs rows do).
    """
    batch, num_atoms = next_probs.shape
    v_min, v_max = support[0], support[-1]
    delta_z = (v_max - v_min) / (num_atoms - 1)

    target_z = rewards.unsqueeze(1) + bootstrap.unsqueeze(1) * discount.unsqueeze(1) * support
    target_z = target_z.clamp(v_min, v_max)
    b = (target_z - v_min) / delta_z
    lower = torch.floor(b).long()
    upper = torch.ceil(b).long()

    is_int = lower == upper
    l_mask = is_int & (lower > 0)
    u_mask = is_int & (lower == 0)
    lower = torch.where(l_mask, lower - 1, lower)
    upper = torch.where(u_mask, upper + 1, upper)

    proj = torch.zeros_like(next_probs)
    offset = (torch.arange(batch, device=next_probs.device) * num_atoms).unsqueeze(1)
    proj.view(-1).index_add_(0, (lower + offset).view(-1), (next_probs * (upper.to(b.dtype) - b)).view(-1))
    proj.view(-1).index_add_(0, (upper + offset).view(-1), (next_probs * (b - lower.to(b.dtype))).view(-1))
    return proj


class Actor(nn.Module):
    """Deterministic tanh policy in normalized action space + per-env Gaussian exploration std."""

    def __init__(
        self,
        n_obs: int,
        n_act: int,
        num_envs: int,
        hidden_dim: int = 512,
        init_scale: float = 0.01,
        std_min: float = 0.001,
        std_max: float = 0.4,
        device: torch.device | str | None = None,
    ):
        super().__init__()
        self.n_obs, self.n_act = n_obs, n_act
        self.net = nn.Sequential(
            nn.Linear(n_obs, hidden_dim, device=device),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2, device=device),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 4, device=device),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(hidden_dim // 4, n_act, device=device)
        nn.init.normal_(self.fc_mu.weight, 0.0, init_scale)
        nn.init.constant_(self.fc_mu.bias, 0.0)

        self.std_min, self.std_max = float(std_min), float(std_max)
        self.register_buffer("noise_scales", self._sample_scales(num_envs, device))

    def _sample_scales(self, n: int, device) -> torch.Tensor:
        return torch.rand(n, 1, device=device) * (self.std_max - self.std_min) + self.std_min

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.fc_mu(self.net(obs)))

    @torch.no_grad()
    def explore(self, obs: torch.Tensor, dones: torch.Tensor | None = None) -> torch.Tensor:
        """Noisy action in [-1+, 1+] (clamped by the env adapter). Resamples std for finished envs."""
        if dones is not None:
            done = dones.view(-1, 1).bool()
            self.noise_scales.copy_(
                torch.where(done, self._sample_scales(self.noise_scales.shape[0], obs.device), self.noise_scales)
            )
        act = self(obs)
        return act + torch.randn_like(act) * self.noise_scales


class DistributionalQNetwork(nn.Module):
    def __init__(self, n_obs: int, n_act: int, num_atoms: int, hidden_dim: int, device=None):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_obs + n_act, hidden_dim, device=device),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2, device=device),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 4, device=device),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, num_atoms, device=device),
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, act], dim=-1))


class Critic(nn.Module):
    """Twin distributional critic (logits over a fixed support)."""

    def __init__(
        self,
        n_obs: int,
        n_act: int,
        num_atoms: int = 251,
        v_min: float = -10.0,
        v_max: float = 10.0,
        hidden_dim: int = 1024,
        device=None,
    ):
        super().__init__()
        self.qnet1 = DistributionalQNetwork(n_obs, n_act, num_atoms, hidden_dim, device)
        self.qnet2 = DistributionalQNetwork(n_obs, n_act, num_atoms, hidden_dim, device)
        self.register_buffer("q_support", torch.linspace(v_min, v_max, num_atoms, device=device))

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.qnet1(obs, act), self.qnet2(obs, act)

    def get_value(self, probs: torch.Tensor) -> torch.Tensor:
        return torch.sum(probs * self.q_support, dim=-1)

    @torch.no_grad()
    def target_distribution(
        self,
        next_obs: torch.Tensor,
        next_act: torch.Tensor,
        rewards: torch.Tensor,
        bootstrap: torch.Tensor,
        discount: torch.Tensor,
        use_cdq: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Projected target distribution(s); with CDQ both heads regress to the lower-mean one."""
        l1, l2 = self(next_obs, next_act)
        p1 = project_distribution(F.softmax(l1.float(), dim=-1), rewards, bootstrap, discount, self.q_support)
        p2 = project_distribution(F.softmax(l2.float(), dim=-1), rewards, bootstrap, discount, self.q_support)
        v1, v2 = self.get_value(p1), self.get_value(p2)
        if use_cdq:
            p = torch.where((v1 < v2).unsqueeze(1), p1, p2)
            return p, p, torch.minimum(v1, v2)
        return p1, p2, 0.5 * (v1 + v2)


class OnnxPolicy(nn.Module):
    """Deployable graph: obs(61) -> normalizer -> actor -> tanh * action_bound (env units)."""

    def __init__(self, actor: Actor, obs_normalizer: EmpiricalNormalization, action_bound: float):
        super().__init__()
        import copy

        self.obs_normalizer = copy.deepcopy(obs_normalizer).cpu().eval()
        self.actor_net = copy.deepcopy(actor.net).cpu().eval()
        self.fc_mu = copy.deepcopy(actor.fc_mu).cpu().eval()
        self.register_buffer("action_bound", torch.tensor(float(action_bound)))
        self.input_size = actor.n_obs

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = self.obs_normalizer(obs)
        return torch.tanh(self.fc_mu(self.actor_net(x))) * self.action_bound
