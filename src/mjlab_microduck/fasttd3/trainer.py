"""FastTD3 training loop for mjlab tasks (follows fast_td3/train.py of the reference).

Per vector env step:
  1. act: a = actor(norm(obs)) + N(0, sigma_env), sigma_env ~ U(std_min, std_max) per env,
     resampled when that env's episode ends; env gets action_bound * clamp(a, -1, 1).
  2. store (obs, critic_obs, a, r, terminated, ended, terminal obs on time-outs) in the buffer.
  3. num_updates x: critic C51 + clipped double-Q on n-step targets (target action = current
     actor + clipped smoothing noise), actor on updates i % policy_frequency == 1,
     soft target update (tau) after every critic update.

Logging mirrors rsl_rl's keys so the tfevents overlay with PPO runs:
  Train/mean_reward, Train/mean_episode_length (last 100 finished episodes, raw env reward sums),
  their /time variants (step = wall seconds), Episode_Reward/*, Episode_Termination/*, Curriculum/*
  ... (every key of the env's extras["log"], averaged over the logging window), Perf/total_fps.
  The main x-axis step is the PPO-iteration equivalent: vector_steps // 24 (NUM_STEPS_PER_ENV), so
  at equal num_envs the same step means the same number of env transitions.
"""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from rsl_rl.modules import EmpiricalNormalization

from mjlab_microduck.fasttd3.config import FastTD3Config
from mjlab_microduck.fasttd3.env import MjlabTD3Env
from mjlab_microduck.fasttd3.networks import Actor, Critic
from mjlab_microduck.fasttd3.replay import NStepReplayBuffer

PPO_STEPS_PER_ITER = 24  # NUM_STEPS_PER_ENV of the PPO runner cfgs


def task_short_name(task_id: str) -> str:
    s = task_id
    for pre in ("Mjlab-",):
        if s.startswith(pre):
            s = s[len(pre):]
    for suf in ("-MicroDuck",):
        s = s.replace(suf, "")
    return s.lower()


def _amp_setup(amp: str, device: torch.device):
    if amp == "none" or device.type != "cuda":
        return False, torch.float32
    if amp == "fp16":
        return True, torch.float16
    if amp == "bf16":
        major, _ = torch.cuda.get_device_capability(device)
        if major < 8:
            raise RuntimeError(
                f"--amp bf16 refused: {torch.cuda.get_device_name(device)} is sm_{major}x (<8.0, no bf16). "
                "Use --amp fp16 or none."
            )
        return True, torch.bfloat16
    raise ValueError(f"unknown amp mode {amp!r}")


@torch.no_grad()
def soft_update(src: torch.nn.Module, tgt: torch.nn.Module, tau: float) -> None:
    src_ps = [p.data for p in src.parameters()]
    tgt_ps = [p.data for p in tgt.parameters()]
    torch._foreach_mul_(tgt_ps, 1.0 - tau)
    torch._foreach_add_(tgt_ps, src_ps, alpha=tau)


class FastTD3Trainer:
    def __init__(self, task_id: str, cfg: FastTD3Config):
        self.task_id, self.cfg = task_id, cfg
        torch.manual_seed(cfg.seed)
        self.device = torch.device(cfg.device if torch.cuda.is_available() or not cfg.device.startswith("cuda") else "cpu")
        if cfg.batch_size % cfg.num_envs != 0 and cfg.batch_size >= cfg.num_envs:
            print(f"[fasttd3] batch_size {cfg.batch_size} not a multiple of num_envs; using floor per env")

        # ---- log dir --------------------------------------------------------------------------
        if cfg.resume:
            self.log_dir = Path(cfg.resume).resolve().parent
        else:
            name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_" + task_short_name(task_id)
            if cfg.run_name:
                name += "_" + cfg.run_name
            self.log_dir = (Path(cfg.log_root) / name).resolve()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        print(f"[fasttd3] log dir: {self.log_dir}")

        # ---- env -------------------------------------------------------------------------------
        self.env = MjlabTD3Env(
            task_id, cfg.num_envs, str(self.device), cfg.seed, cfg.action_bound, cfg.truncation_obs
        )
        self.device = self.env.device
        E, n_obs, n_cobs, n_act = self.env.num_envs, self.env.num_obs, self.env.num_critic_obs, self.env.num_actions
        self.dims = {"n_obs": n_obs, "n_critic_obs": n_cobs, "n_act": n_act}
        print(f"[fasttd3] envs={E} actor_obs={n_obs} critic_obs={n_cobs} actions={n_act} "
              f"max_ep_len={self.env.max_episode_length} truncation_obs={cfg.truncation_obs}")
        try:
            self.onnx_metadata = self.env.base_metadata(run_path=str(self.log_dir))
        except Exception as e:  # metadata is a convenience, never fatal
            print(f"[fasttd3] WARN: could not build ONNX base metadata: {e!r}")
            self.onnx_metadata = {}
        self._dump_params()

        # ---- networks ------------------------------------------------------------------------
        dev = self.device
        self.actor = Actor(n_obs, n_act, E, cfg.actor_hidden_dim, cfg.init_scale, cfg.std_min, cfg.std_max, dev)
        self.critic = Critic(n_cobs, n_act, cfg.num_atoms, cfg.v_min, cfg.v_max, cfg.critic_hidden_dim, dev)
        self.critic_target = Critic(n_cobs, n_act, cfg.num_atoms, cfg.v_min, cfg.v_max, cfg.critic_hidden_dim, dev)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_target.requires_grad_(False)
        self.obs_norm = EmpiricalNormalization(n_obs).to(dev).train()
        self.critic_obs_norm = EmpiricalNormalization(n_cobs).to(dev).train()
        self.actor_opt = torch.optim.AdamW(self.actor.parameters(), lr=cfg.actor_learning_rate, weight_decay=cfg.weight_decay)
        self.critic_opt = torch.optim.AdamW(self.critic.parameters(), lr=cfg.critic_learning_rate, weight_decay=cfg.weight_decay)
        self.amp_enabled, self.amp_dtype = _amp_setup(cfg.amp, dev)
        use_scaler = self.amp_enabled and self.amp_dtype == torch.float16
        self.actor_scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        self.critic_scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        # ---- replay ----------------------------------------------------------------------------
        obs_dtype = {"float32": torch.float32, "float16": torch.float16}[cfg.buffer_obs_dtype]
        capacity = cfg.buffer_size
        if cfg.buffer_max_gb is not None:
            per = NStepReplayBuffer.bytes_per_step(E, n_obs, n_cobs, n_act, obs_dtype)
            cap_fit = int(cfg.buffer_max_gb * 1024**3 // per)
            if cap_fit < capacity:
                print(f"[fasttd3] buffer_size {capacity} -> {cap_fit} per env to fit {cfg.buffer_max_gb} GB")
                capacity = cap_fit
        self.buffer = NStepReplayBuffer(
            E, capacity, n_obs, n_cobs, n_act, cfg.num_steps, cfg.gamma, dev,
            store_terminal_obs=self.env.exact_terminal,
            max_episode_length=self.env.max_episode_length, obs_dtype=obs_dtype,
        )
        gb = NStepReplayBuffer.bytes_per_step(E, n_obs, n_cobs, n_act, obs_dtype) * capacity / 1024**3
        print(f"[fasttd3] replay: {capacity} per env x {E} envs = {capacity * E:,} transitions (~{gb:.2f} GB)")
        self.batch_per_env = max(1, cfg.batch_size // E)

        # ---- state -----------------------------------------------------------------------------
        self.global_step = 0  # vector env steps
        self.wall_offset = 0.0  # wall seconds from previous (resumed) segments
        self.nan_transitions_total = 0
        self.learn_start_step = cfg.learning_starts
        self.actor_start_step = cfg.learning_starts
        if cfg.resume:
            self._load(cfg.resume)

        self.update_critic = self._update_critic
        self.update_actor = self._update_actor
        if cfg.compile:
            try:
                self.update_critic = torch.compile(self._update_critic)
                self.update_actor = torch.compile(self._update_actor)
                print("[fasttd3] torch.compile enabled for update functions")
            except Exception as e:
                print(f"[fasttd3] WARN torch.compile unavailable ({e!r}); running eager")

        from torch.utils.tensorboard import SummaryWriter

        self.writer = SummaryWriter(log_dir=str(self.log_dir), flush_secs=10)

    # ------------------------------------------------------------------------------------------
    def _dump_params(self) -> None:
        pdir = self.log_dir / "params"
        pdir.mkdir(exist_ok=True)
        (pdir / "fasttd3.json").write_text(json.dumps({"task_id": self.task_id, **asdict(self.cfg)}, indent=2))
        try:
            from mjlab.utils.os import dump_yaml

            dump_yaml(pdir / "env.yaml", asdict(self.env.env_cfg))
        except Exception as e:
            print(f"[fasttd3] WARN: env.yaml not written ({e!r})")

    def _autocast(self):
        return torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled)

    # ------------------------------------------------------------------------------------------
    def _update_critic(self, b: dict) -> dict:
        cfg = self.cfg
        with self._autocast():
            with torch.no_grad():
                noise = (torch.randn_like(b["actions"]) * cfg.policy_noise).clamp(-cfg.noise_clip, cfg.noise_clip)
                next_act = (self.actor(b["next_obs"]) + noise).clamp(-1.0, 1.0)
                t1, t2, t_val = self.critic_target.target_distribution(
                    b["next_critic_obs"], next_act, b["rewards"], b["bootstrap"], b["discount"], cfg.use_cdq
                )
            q1, q2 = self.critic(b["critic_obs"], b["actions"])
            w = b["weight"]
            wsum = w.sum().clamp(min=1.0)
            l1 = -(t1 * F.log_softmax(q1.float(), dim=-1)).sum(-1)
            l2 = -(t2 * F.log_softmax(q2.float(), dim=-1)).sum(-1)
            loss = ((l1 + l2) * w).sum() / wsum
        self.critic_opt.zero_grad(set_to_none=True)
        self.critic_scaler.scale(loss).backward()
        self.critic_scaler.unscale_(self.critic_opt)
        if cfg.use_grad_norm_clipping and cfg.max_grad_norm > 0:
            gn = torch.nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.max_grad_norm)
        else:
            gn = torch.zeros((), device=self.device)
        self.critic_scaler.step(self.critic_opt)
        self.critic_scaler.update()
        return {"qf_loss": loss.detach(), "target_max": t_val.max(), "target_min": t_val.min(),
                "target_mean": t_val.mean(), "critic_grad_norm": gn.detach()}

    def _update_actor(self, b: dict) -> dict:
        cfg = self.cfg
        with self._autocast():
            q1, q2 = self.critic(b["critic_obs"], self.actor(b["obs"]))
            v1 = self.critic.get_value(F.softmax(q1.float(), dim=-1))
            v2 = self.critic.get_value(F.softmax(q2.float(), dim=-1))
            v = torch.minimum(v1, v2) if cfg.use_cdq else 0.5 * (v1 + v2)
            w = b["weight"]
            loss = -(v * w).sum() / w.sum().clamp(min=1.0)
        self.actor_opt.zero_grad(set_to_none=True)
        self.actor_scaler.scale(loss).backward()
        self.actor_scaler.unscale_(self.actor_opt)
        if cfg.use_grad_norm_clipping and cfg.max_grad_norm > 0:
            gn = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.max_grad_norm)
        else:
            gn = torch.zeros((), device=self.device)
        self.actor_scaler.step(self.actor_opt)
        self.actor_scaler.update()
        return {"actor_loss": loss.detach(), "q_value_mean": v.mean().detach(), "actor_grad_norm": gn.detach()}

    def _normalize_batch(self, b: dict) -> dict:
        b["obs"] = self.obs_norm(b["obs"])
        b["next_obs"] = self.obs_norm(b["next_obs"])
        b["critic_obs"] = self.critic_obs_norm(b["critic_obs"])
        b["next_critic_obs"] = self.critic_obs_norm(b["next_critic_obs"])
        return b

    # ------------------------------------------------------------------------------------------
    def train(self) -> Path:
        cfg, env, E = self.cfg, self.env, self.env.num_envs
        if cfg.random_start_init and not cfg.resume:
            env.randomize_episode_lengths()
        obs, cobs = env.observations()
        obs_finite = torch.isfinite(obs).all(-1) & torch.isfinite(cobs).all(-1)
        obs, cobs = torch.nan_to_num(obs), torch.nan_to_num(cobs)
        dones = None

        ep_ret = torch.zeros(E, device=self.device)
        ep_len = torch.zeros(E, device=self.device)
        rewbuf: deque = deque(maxlen=100)
        lenbuf: deque = deque(maxlen=100)
        log_sums: dict[str, list] = {}
        upd_sums: dict[str, torch.Tensor] = {}
        upd_count = 0
        nan_window = 0
        rew_window = torch.zeros((), device=self.device)
        stop_reason = None

        t_start = time.time()
        t_window = t_start
        steps_window = 0
        last_save = self.global_step
        print(f"[fasttd3] training from vector step {self.global_step} "
              f"(common_step_counter={env.common_step_counter})")
        while True:
            # ---------------- stopping ----------------
            wall = self.wall_offset + (time.time() - t_start)
            if cfg.total_env_steps is not None and self.global_step * E >= cfg.total_env_steps:
                stop_reason = f"total_env_steps {cfg.total_env_steps:,} reached"
            elif cfg.max_iterations is not None and self.global_step >= cfg.max_iterations:
                stop_reason = f"max_iterations {cfg.max_iterations} reached"
            elif cfg.max_wall_hours is not None and wall >= cfg.max_wall_hours * 3600:
                stop_reason = f"max_wall_hours {cfg.max_wall_hours} reached"
            if stop_reason:
                break

            # ---------------- act ----------------
            with torch.no_grad():
                if cfg.obs_normalization:
                    fin = obs_finite
                    if bool(fin.any()):
                        self.obs_norm.update(obs[fin])
                        self.critic_obs_norm.update(cobs[fin])
                with self._autocast():
                    actions = self.actor.explore(self.obs_norm(obs), dones).float()
                actions = actions.clamp(-1.0, 1.0)  # what the env executes (normalized space)

            res = env.step(actions)

            # ---------------- NaN guard + store ----------------
            rew_fin = torch.isfinite(res.rewards)
            next_obs, next_cobs = res.obs, res.critic_obs
            next_finite = torch.isfinite(next_obs).all(-1) & torch.isfinite(next_cobs).all(-1)
            if res.terminal_obs is not None:
                term_fin = torch.isfinite(res.terminal_obs).all(-1) & torch.isfinite(res.terminal_critic_obs).all(-1)
                term_obs = torch.nan_to_num(res.terminal_obs, nan=0.0, posinf=0.0, neginf=0.0)
                term_cobs = torch.nan_to_num(res.terminal_critic_obs, nan=0.0, posinf=0.0, neginf=0.0)
            else:
                term_fin = torch.ones_like(rew_fin)
                term_obs = term_cobs = None
            valid = obs_finite & rew_fin & (term_fin | ~res.ended)
            rewards = torch.nan_to_num(res.rewards, nan=0.0, posinf=0.0, neginf=0.0)
            self.buffer.add(obs, cobs, actions, rewards, res.terminated, res.ended, valid, term_obs, term_cobs)
            n_bad = (~valid).sum()

            # ---------------- episode bookkeeping ----------------
            ep_ret += rewards
            ep_len += 1
            if bool(res.ended.any()):
                ids = res.ended.nonzero(as_tuple=False).squeeze(-1)
                rewbuf.extend(ep_ret[ids].cpu().tolist())
                lenbuf.extend(ep_len[ids].cpu().tolist())
                ep_ret[ids] = 0.0
                ep_len[ids] = 0.0
            for k, v in res.log.items():
                val = v.float().mean().item() if isinstance(v, torch.Tensor) else float(v)
                log_sums.setdefault(k, []).append(val)

            obs = torch.nan_to_num(next_obs, nan=0.0, posinf=0.0, neginf=0.0)
            cobs = torch.nan_to_num(next_cobs, nan=0.0, posinf=0.0, neginf=0.0)
            obs_finite = next_finite
            dones = res.ended
            rew_window += rewards.mean()
            nan_window += int(n_bad)  # one sync per step, like rsl_rl's episode bookkeeping

            # ---------------- learn ----------------
            if self.global_step > self.learn_start_step and self.buffer.can_sample():
                for i in range(cfg.num_updates):
                    batch = self._normalize_batch(self.buffer.sample(self.batch_per_env))
                    out = self.update_critic(batch)
                    if self.global_step > self.actor_start_step and (
                        (cfg.num_updates > 1 and i % cfg.policy_frequency == 1)
                        or (cfg.num_updates == 1 and self.global_step % cfg.policy_frequency == 0)
                    ):
                        out.update(self.update_actor(batch))
                    soft_update(self.critic, self.critic_target, cfg.tau)
                    for k, v in out.items():
                        upd_sums[k] = upd_sums.get(k, 0.0) + v.float()
                    upd_count += 1

            self.global_step += 1
            steps_window += 1

            # ---------------- log ----------------
            if self.global_step % cfg.log_interval == 0:
                now = time.time()
                wall = self.wall_offset + (now - t_start)
                fps = steps_window * E / max(now - t_window, 1e-9)
                self.nan_transitions_total += nan_window
                self._log(wall, fps, rewbuf, lenbuf, log_sums, upd_sums, upd_count, nan_window,
                          float(rew_window) / steps_window)
                log_sums, upd_sums, upd_count, nan_window = {}, {}, 0, 0
                rew_window = torch.zeros((), device=self.device)
                t_window, steps_window = now, 0

            if cfg.save_interval > 0 and self.global_step - last_save >= cfg.save_interval:
                self.save(self.wall_offset + (time.time() - t_start))
                last_save = self.global_step

        wall = self.wall_offset + (time.time() - t_start)
        print(f"[fasttd3] stop: {stop_reason} (vector steps {self.global_step}, "
              f"transitions {self.global_step * E:,}, wall {wall / 3600:.3f} h)")
        path = self.log_dir / f"model_{self.global_step}.pt"
        if last_save != self.global_step or not path.exists():
            path = self.save(wall)
        self.writer.flush()
        return path

    def _log(self, wall, fps, rewbuf, lenbuf, log_sums, upd_sums, upd_count, nan_window, mean_step_rew):
        w, it = self.writer, self.global_step // PPO_STEPS_PER_ITER
        E = self.env.num_envs
        if rewbuf:
            mr, ml = sum(rewbuf) / len(rewbuf), sum(lenbuf) / len(lenbuf)
            w.add_scalar("Train/mean_reward", mr, it)
            w.add_scalar("Train/mean_episode_length", ml, it)
            w.add_scalar("Train/mean_reward/time", mr, int(wall))
            w.add_scalar("Train/mean_episode_length/time", ml, int(wall))
        else:
            mr = ml = float("nan")
        w.add_scalar("Train/mean_step_reward", mean_step_rew, it)
        w.add_scalar("Train/nan_transitions", nan_window, it)
        w.add_scalar("Train/nan_transitions_total", self.nan_transitions_total, it)
        for k, vals in log_sums.items():
            w.add_scalar(k if "/" in k else "Episode/" + k, sum(vals) / len(vals), it)
        if upd_count:
            for k, v in upd_sums.items():
                w.add_scalar(f"Loss/{k}" if "loss" in k or "grad" in k else f"Q/{k}", float(v) / upd_count, it)
        w.add_scalar("Policy/mean_noise_std", float(self.actor.noise_scales.mean()), it)
        w.add_scalar("Perf/total_fps", fps, it)
        w.add_scalar("Perf/wall_seconds", wall, it)
        w.add_scalar("Perf/env_steps_total", self.global_step * E, it)
        w.add_scalar("Perf/vector_steps", self.global_step, it)
        w.add_scalar("Perf/common_step_counter", self.env.common_step_counter, it)
        w.add_scalar("Perf/buffer_fill", len(self.buffer), it)
        ql = float(upd_sums["qf_loss"]) / upd_count if upd_count and "qf_loss" in upd_sums else float("nan")
        tmax = float(upd_sums["target_max"]) / upd_count if upd_count and "target_max" in upd_sums else float("nan")
        print(f"[fasttd3] it~{it:6d} step {self.global_step:7d} | {fps:9.0f} env-steps/s | wall {wall:8.1f}s | "
              f"mean_rew {mr:8.3f} ep_len {ml:7.1f} | step_rew {mean_step_rew:+.4f} | qf_loss {ql:.4f} "
              f"Qtgt_max {tmax:.2f} | nan {nan_window}", flush=True)

    # ------------------------------------------------------------------------------------------
    def checkpoint_dict(self, wall: float) -> dict:
        return {
            "task_id": self.task_id,
            "algorithm": "fasttd3",
            "cfg": asdict(self.cfg),
            "dims": self.dims,
            "global_step": self.global_step,
            "env_steps": self.global_step * self.env.num_envs,
            "wall_seconds": wall,
            "common_step_counter": self.env.common_step_counter,
            "nan_transitions_total": self.nan_transitions_total,
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "obs_normalizer": self.obs_norm.state_dict(),
            "critic_obs_normalizer": self.critic_obs_norm.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "actor_scaler": self.actor_scaler.state_dict(),
            "critic_scaler": self.critic_scaler.state_dict(),
            "onnx_metadata": self.onnx_metadata,
        }

    def save(self, wall: float) -> Path:
        path = self.log_dir / f"model_{self.global_step}.pt"
        torch.save(self.checkpoint_dict(wall), path)
        print(f"[fasttd3] saved {path}")
        if self.cfg.export_onnx_on_save:
            try:
                from mjlab_microduck.fasttd3.export import export_checkpoint

                onnx_path, err = export_checkpoint(path, self.log_dir / f"{self.log_dir.name}.onnx", verify=True)
                print(f"[fasttd3] exported {onnx_path} (onnxruntime vs torch max |diff| = {err:.2e})")
            except Exception as e:
                print(f"[fasttd3] WARN: ONNX export failed (training continues): {e!r}")
        return path

    def _load(self, path: str) -> None:
        ck = torch.load(path, map_location=self.device, weights_only=False)
        if ck["dims"] != self.dims:
            raise RuntimeError(f"checkpoint dims {ck['dims']} != env dims {self.dims}")
        actor_sd = ck["actor"]
        if actor_sd["noise_scales"].shape != self.actor.noise_scales.shape:
            actor_sd = {k: v for k, v in actor_sd.items() if k != "noise_scales"}
        self.actor.load_state_dict(actor_sd, strict=False)
        self.critic.load_state_dict(ck["critic"])
        self.critic_target.load_state_dict(ck["critic_target"])
        self.obs_norm.load_state_dict(ck["obs_normalizer"])
        self.critic_obs_norm.load_state_dict(ck["critic_obs_normalizer"])
        self.actor_opt.load_state_dict(ck["actor_opt"])
        self.critic_opt.load_state_dict(ck["critic_opt"])
        # A disabled GradScaler (fp32 / bf16 run) saves {}; loading {} into an enabled one raises.
        if ck.get("actor_scaler") and self.actor_scaler.is_enabled():
            self.actor_scaler.load_state_dict(ck["actor_scaler"])
        if ck.get("critic_scaler") and self.critic_scaler.is_enabled():
            self.critic_scaler.load_state_dict(ck["critic_scaler"])
        self.global_step = int(ck["global_step"])
        self.wall_offset = float(ck.get("wall_seconds", 0.0))
        self.nan_transitions_total = int(ck.get("nan_transitions_total", 0))
        # Like MjlabOnPolicyRunner.load: restore the curriculum clock.
        self.env.common_step_counter = int(ck["common_step_counter"])
        print(f"[fasttd3] resumed {path}: vector step {self.global_step}, "
              f"common_step_counter {self.env.common_step_counter}, wall {self.wall_offset:.0f}s "
              "(replay buffer starts EMPTY: it is not checkpointed)")
        # The replay buffer is not saved; the learning_starts gate is relative to the buffer.
        self.learn_start_step = self.global_step + max(self.cfg.learning_starts, self.cfg.resume_refill_steps)
        self.actor_start_step = self.learn_start_step + self.cfg.resume_critic_warmup_steps
        print(f"[fasttd3] resume: updates start at vector step {self.learn_start_step}, "
              f"actor updates at {self.actor_start_step}")

    def close(self) -> None:
        self.writer.close()
        self.env.close()

