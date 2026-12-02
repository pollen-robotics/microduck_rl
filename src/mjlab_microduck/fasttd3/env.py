"""mjlab env adapter for FastTD3.

Builds the env exactly like `uv run train` (mjlab.scripts.train.run_train): task registry ->
`load_env_cfg(task_id)` -> `ManagerBasedRlEnv(cfg, device)`. The env is stepped normally, so
`common_step_counter` advances one per vector step and every step-based curriculum keeps working
exactly as under PPO (curriculum steps are env steps, AGENTS.md "Curricula").

Truncation handling: mjlab's `step()` returns `(obs, rew, terminated, time_outs, extras)`
(RslRlVecEnvWrapper only folds them into `dones` + `extras["time_outs"]`). We keep both flags.
With `truncation_obs="terminal"` the env is built with `auto_reset=False` (documented mjlab
mode for custom loops): `step()` returns the TRUE terminal observation for done envs, then we
call `reset(env_ids=done)` ourselves (mjlab documents auto-reset parity with this flow). The
episode logs (`extras["log"]`, Episode_Reward/*, Episode_Termination/*, Curriculum/*) are
produced by `_reset_idx`, so in this mode they come from the `reset()` extras and are merged.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class StepResult:
    obs: torch.Tensor  # [N, n_obs] obs for the NEXT action (post-reset rows for done envs)
    critic_obs: torch.Tensor  # [N, n_critic_obs]
    rewards: torch.Tensor  # [N]
    terminated: torch.Tensor  # [N] bool, true terminations (no bootstrap)
    time_outs: torch.Tensor  # [N] bool
    ended: torch.Tensor  # [N] bool, terminated | time_outs
    terminal_obs: torch.Tensor | None  # [N, n_obs] true last obs of the episode (rows where ended)
    terminal_critic_obs: torch.Tensor | None
    log: dict


class MjlabTD3Env:
    ACTOR_GROUP = "actor"
    CRITIC_GROUP = "critic"

    def __init__(
        self,
        task_id: str,
        num_envs: int,
        device: str,
        seed: int,
        action_bound: float,
        truncation_obs: str = "terminal",
        play: bool = False,
    ):
        import mjlab.tasks  # noqa: F401  (populates the registry, incl. the mjlab_microduck plugin)
        from mjlab.envs import ManagerBasedRlEnv
        from mjlab.tasks.registry import load_env_cfg
        from mjlab.utils.torch import configure_torch_backends

        if truncation_obs not in ("terminal", "reset"):
            raise ValueError(f"truncation_obs must be 'terminal' or 'reset', got {truncation_obs!r}")
        configure_torch_backends()
        self.task_id = task_id
        self.exact_terminal = truncation_obs == "terminal"
        env_cfg = load_env_cfg(task_id, play=play)
        env_cfg.scene.num_envs = num_envs
        env_cfg.seed = seed
        env_cfg.auto_reset = not self.exact_terminal
        self.env_cfg = env_cfg
        self.env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
        self.device = torch.device(self.env.device)
        self.num_envs = self.env.num_envs
        self.max_episode_length = int(self.env.max_episode_length)
        self.is_finite_horizon = bool(env_cfg.is_finite_horizon)
        self.action_bound = float(action_bound)
        self.num_actions = int(self.env.action_manager.total_action_dim)

        obs_dict, _ = self.env.reset()
        self._check_groups(obs_dict)
        self.num_obs = int(obs_dict[self.ACTOR_GROUP].shape[-1])
        self.num_critic_obs = int(obs_dict[self.CRITIC_GROUP].shape[-1])
        self._obs = obs_dict[self.ACTOR_GROUP].clone()
        self._critic_obs = obs_dict[self.CRITIC_GROUP].clone()

    def _check_groups(self, obs_dict) -> None:
        for g in (self.ACTOR_GROUP, self.CRITIC_GROUP):
            if g not in obs_dict or not isinstance(obs_dict[g], torch.Tensor) or obs_dict[g].dim() != 2:
                raise RuntimeError(
                    f"task {self.task_id}: expected a concatenated 2D obs group '{g}', got "
                    f"{ {k: getattr(v, 'shape', type(v)) for k, v in obs_dict.items()} }"
                )

    @property
    def unwrapped(self):
        return self.env

    @property
    def common_step_counter(self) -> int:
        return int(self.env.common_step_counter)

    @common_step_counter.setter
    def common_step_counter(self, value: int) -> None:
        self.env.common_step_counter = int(value)

    def randomize_episode_lengths(self) -> None:
        """Decorrelate episode horizons (rsl_rl init_at_random_ep_len / reference random_start_init)."""
        buf = self.env.episode_length_buf
        self.env.episode_length_buf = torch.randint_like(buf, high=self.max_episode_length)

    def observations(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self._obs, self._critic_obs

    @torch.no_grad()
    def step(self, actions_normalized: torch.Tensor) -> StepResult:
        """actions_normalized in (approximately) [-1, 1]; clamped and scaled by action_bound."""
        env_actions = actions_normalized.clamp(-1.0, 1.0) * self.action_bound
        obs_dict, rew, terminated, time_outs, extras = self.env.step(env_actions)
        log = dict(extras.get("log", {}) or {})
        terminated = terminated.bool()
        time_outs = time_outs.bool()
        if self.is_finite_horizon:  # the time limit is the task boundary: no bootstrap
            terminated = terminated | time_outs
        ended = terminated | time_outs

        obs = obs_dict[self.ACTOR_GROUP]
        cobs = obs_dict[self.CRITIC_GROUP]
        terminal_obs = terminal_cobs = None
        if self.exact_terminal:
            terminal_obs, terminal_cobs = obs.clone(), cobs.clone()
            if bool(ended.any()):
                ids = ended.nonzero(as_tuple=False).squeeze(-1)
                reset_obs, reset_extras = self.env.reset(env_ids=ids)
                log.update(reset_extras.get("log", {}) or {})
                m = ended.unsqueeze(-1)
                obs = torch.where(m, reset_obs[self.ACTOR_GROUP], terminal_obs)
                cobs = torch.where(m, reset_obs[self.CRITIC_GROUP], terminal_cobs)
        self._obs, self._critic_obs = obs.clone(), cobs.clone()
        return StepResult(
            obs=self._obs,
            critic_obs=self._critic_obs,
            rewards=rew.float(),
            terminated=terminated,
            time_outs=time_outs,
            ended=ended,
            terminal_obs=terminal_obs,
            terminal_critic_obs=terminal_cobs,
            log=log,
        )

    def base_metadata(self, run_path: str) -> dict:
        """ONNX metadata via mjlab's exporter (patched by mjlab_microduck mdp Patch 4 for passive_*)."""
        from mjlab.rl import exporter_utils

        return exporter_utils.get_base_metadata(self.env, run_path=run_path)

    def close(self) -> None:
        self.env.close()
