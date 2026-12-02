"""Per-env circular replay buffer with n-step returns (FastTD3 SimpleReplayBuffer semantics).

Differences from the reference buffer (fast_td3_utils.SimpleReplayBuffer), all deliberate:

* **No dense next_obs copy.** The reference stores obs AND next_obs (2x memory). Here the next
  observation of slot t is the obs of slot t+1 (same env, continuing episode), except at episode
  ends. For a TIME-OUT the true terminal observation is kept in a small per-env ring (at most
  `capacity // max_episode_length + 2` time-outs can be live per env), so truncated transitions
  bootstrap from the real terminal state, not from the post-reset state the reference has to use
  under IsaacLab. A true TERMINATION never bootstraps, so its next obs is irrelevant.
* **Termination vs truncation are separate flags.** `bootstrap = not terminated` at the last step
  of the n-step window. The reference uses `truncated | ~done`, which bootstraps a transition that
  is both terminated and timed out in the same step; here termination wins.
* **Validity mask.** A transition whose obs/action/reward was non-finite is stored sanitized
  (nan_to_num) with `valid=False`; any sample that touches it gets weight 0 in the losses. This is
  "skip" without breaking the per-env time contiguity the n-step return needs.
* Sampling never crosses the write head: start indices are drawn so that the whole n-step window
  AND the following obs are already written (the reference patches a temporary truncation flag at
  the head instead).
"""

from __future__ import annotations

import torch


def nstep_return(
    rewards: torch.Tensor, ended: torch.Tensor, terminated: torch.Tensor, gamma: float
) -> dict[str, torch.Tensor]:
    """n-step discounted return over windows [..., n] that stop at the first episode end.

    Args:
        rewards:    [..., n] float rewards r_t .. r_{t+n-1}.
        ended:      [..., n] bool, episode ended after this step (terminated OR truncated).
        terminated: [..., n] bool, true termination after this step (no bootstrap).
        gamma:      discount.
    Returns dict with:
        returns   [...]    sum_k gamma^k r_k over the steps up to and including the first end.
        n_eff     [...]    number of steps used (1..n).
        final_idx [...]    index of the last used step (n_eff - 1).
        bootstrap [...]    1.0 unless the last used step is a true termination.
        discount  [...]    gamma ** n_eff (multiplies the bootstrapped value).
        truncated [...]    bool, the window ended on a time-out (needs the terminal obs).
        alive     [..., n] 1.0 for the steps that were used.
    """
    n = rewards.shape[-1]
    ended_f = ended.to(rewards.dtype)
    prev_ended = torch.cat([torch.zeros_like(ended_f[..., :1]), ended_f[..., :-1]], dim=-1)
    alive = torch.cumprod(1.0 - prev_ended, dim=-1)
    discounts = gamma ** torch.arange(n, device=rewards.device, dtype=rewards.dtype)
    returns = (rewards * alive * discounts).sum(-1)
    n_eff = alive.sum(-1).long()
    final_idx = n_eff - 1
    term_final = torch.gather(terminated, -1, final_idx.unsqueeze(-1)).squeeze(-1)
    ended_final = torch.gather(ended, -1, final_idx.unsqueeze(-1)).squeeze(-1)
    return {
        "returns": returns,
        "n_eff": n_eff,
        "final_idx": final_idx,
        "bootstrap": (~term_final).to(rewards.dtype),
        "discount": gamma ** n_eff.to(rewards.dtype),
        "truncated": ended_final & ~term_final,
        "alive": alive,
    }


class NStepReplayBuffer:
    def __init__(
        self,
        n_env: int,
        capacity: int,
        n_obs: int,
        n_critic_obs: int,
        n_act: int,
        n_steps: int,
        gamma: float,
        device: torch.device | str,
        store_terminal_obs: bool = True,
        max_episode_length: int = 1000,
        obs_dtype: torch.dtype = torch.float32,
    ):
        if capacity < n_steps + 2:
            raise ValueError(f"capacity {capacity} too small for n_steps={n_steps}")
        self.n_env, self.L, self.n_steps, self.gamma = n_env, capacity, n_steps, gamma
        self.n_obs, self.n_critic_obs, self.n_act = n_obs, n_critic_obs, n_act
        self.device = torch.device(device)
        self.store_terminal_obs = store_terminal_obs
        dev = self.device
        self.obs = torch.zeros(n_env, capacity, n_obs, device=dev, dtype=obs_dtype)
        self.critic_obs = torch.zeros(n_env, capacity, n_critic_obs, device=dev, dtype=obs_dtype)
        self.actions = torch.zeros(n_env, capacity, n_act, device=dev, dtype=obs_dtype)
        self.rewards = torch.zeros(n_env, capacity, device=dev, dtype=torch.float32)
        self.ended = torch.zeros(n_env, capacity, device=dev, dtype=torch.bool)
        self.terminated = torch.zeros(n_env, capacity, device=dev, dtype=torch.bool)
        self.valid = torch.zeros(n_env, capacity, device=dev, dtype=torch.bool)
        self.ptr = 0  # absolute number of vector steps written

        # Sparse store of true terminal observations for time-outs.
        self.K = capacity // max(1, max_episode_length) + 2
        if store_terminal_obs:
            self.trunc_slot = torch.full((n_env, capacity), -1, device=dev, dtype=torch.int32)
            self.trunc_obs = torch.zeros(n_env, self.K, n_obs, device=dev, dtype=obs_dtype)
            self.trunc_critic_obs = torch.zeros(n_env, self.K, n_critic_obs, device=dev, dtype=obs_dtype)
            self.trunc_time = torch.full((n_env, self.K), -(2**62), device=dev, dtype=torch.int64)
            self.trunc_count = torch.zeros(n_env, device=dev, dtype=torch.int64)
        self._env_ar = torch.arange(n_env, device=dev)

    @staticmethod
    def bytes_per_step(n_env: int, n_obs: int, n_critic_obs: int, n_act: int, obs_dtype=torch.float32) -> int:
        """Approximate bytes added per unit of capacity (for sizing against a memory budget)."""
        el = torch.tensor([], dtype=obs_dtype).element_size()
        return n_env * ((n_obs + n_critic_obs + n_act) * el + 4 + 3 + 4)

    def __len__(self) -> int:
        return min(self.ptr, self.L)

    @torch.no_grad()
    def add(
        self,
        obs: torch.Tensor,
        critic_obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        terminated: torch.Tensor,
        ended: torch.Tensor,
        valid: torch.Tensor,
        terminal_obs: torch.Tensor | None = None,
        terminal_critic_obs: torch.Tensor | None = None,
    ) -> None:
        """Write one vector step. Inputs must already be finite (sanitized by the caller)."""
        t = self.ptr
        s = t % self.L
        self.obs[:, s] = obs
        self.critic_obs[:, s] = critic_obs
        self.actions[:, s] = actions
        self.rewards[:, s] = rewards
        self.terminated[:, s] = terminated
        self.ended[:, s] = ended
        self.valid[:, s] = valid
        if self.store_terminal_obs:
            self.trunc_slot[:, s] = -1
            trunc = ended & ~terminated
            if terminal_obs is not None and bool(trunc.any()):
                e = trunc.nonzero(as_tuple=False).squeeze(-1)
                k = self.trunc_count[e] % self.K
                old_t = self.trunc_time[e, k]
                # Ring overflow (more live time-outs than K): the transition that still points at
                # this ring entry would read the wrong obs -> invalidate it instead.
                live = old_t > (t - self.L)
                if bool(live.any()):
                    self.valid[e[live], (old_t[live] % self.L)] = False
                self.trunc_obs[e, k] = terminal_obs[e].to(self.trunc_obs.dtype)
                self.trunc_critic_obs[e, k] = terminal_critic_obs[e].to(self.trunc_critic_obs.dtype)
                self.trunc_time[e, k] = t
                self.trunc_slot[e, s] = k.to(torch.int32)
                self.trunc_count[e] += 1
        self.ptr += 1

    def can_sample(self) -> bool:
        return self.ptr >= self.n_steps + 1

    @torch.no_grad()
    def sample(self, batch_per_env: int) -> dict[str, torch.Tensor]:
        n, L = self.n_steps, self.L
        lo = max(0, self.ptr - L)
        hi = self.ptr - n - 1  # inclusive; window [s, s+n-1] and obs[s+n] are all written
        if hi < lo:
            raise RuntimeError("not enough data to sample")
        start = torch.randint(lo, hi + 1, (self.n_env, batch_per_env), device=self.device)
        seq = start.unsqueeze(-1) + torch.arange(n, device=self.device)  # [E, B, n] absolute
        env_idx = self._env_ar.view(-1, 1)
        seq_slot = seq % L
        env3 = env_idx.unsqueeze(-1)

        rew = self.rewards[env3, seq_slot]
        ended = self.ended[env3, seq_slot]
        term = self.terminated[env3, seq_slot]
        val = self.valid[env3, seq_slot]
        out = nstep_return(rew, ended, term, self.gamma)

        s0 = start % L
        obs = self.obs[env_idx, s0].float()
        cobs = self.critic_obs[env_idx, s0].float()
        act = self.actions[env_idx, s0].float()

        final_abs = start + out["final_idx"]
        next_slot = (final_abs + 1) % L
        next_obs = self.obs[env_idx, next_slot].float()
        next_cobs = self.critic_obs[env_idx, next_slot].float()
        weight = (val | (out["alive"] == 0)).all(-1)
        use_main_next = out["bootstrap"] > 0
        if self.store_terminal_obs:
            trunc = out["truncated"]
            k = self.trunc_slot[env_idx, final_abs % L].long()
            has = trunc & (k >= 0)
            kk = k.clamp(min=0)
            t_obs = self.trunc_obs[env_idx, kk].float()
            t_cobs = self.trunc_critic_obs[env_idx, kk].float()
            next_obs = torch.where(has.unsqueeze(-1), t_obs, next_obs)
            next_cobs = torch.where(has.unsqueeze(-1), t_cobs, next_cobs)
            weight = weight & ~(trunc & (k < 0))
            use_main_next = use_main_next & ~trunc
        weight = weight & (self.valid[env_idx, next_slot] | ~use_main_next)

        flat = lambda x: x.reshape(self.n_env * batch_per_env, *x.shape[2:])  # noqa: E731
        return {
            "obs": flat(obs),
            "critic_obs": flat(cobs),
            "actions": flat(act),
            "rewards": flat(out["returns"]),
            "bootstrap": flat(out["bootstrap"]),
            "discount": flat(out["discount"]),
            "next_obs": flat(next_obs),
            "next_critic_obs": flat(next_cobs),
            "weight": flat(weight.float()),
            "n_eff": flat(out["n_eff"]),
        }
