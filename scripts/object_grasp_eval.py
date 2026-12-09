#!/usr/bin/env python3
"""Object grasp: headless evaluation of a training checkpoint (model_N.pt), and a video.

One episode per env from the env's own resets (training DR, pushes off). Reports what the rollouts show: object held
at the end of the episode, standing while holding, falls, how far the bite got (pinched / lifted), object pushed.

  uv run python scripts/object_grasp_eval.py logs/rsl_rl/object_grasp/<run>/model_1000.pt --num-envs 256
  MUJOCO_GL=egl uv run python scripts/object_grasp_eval.py <ckpt> --video out.mp4 --episodes 4   # env 0, side view
  ... --stage 2     # object placement range of curriculum stage N (default: the widest, the play range)
"""

import argparse
import math

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab_microduck import layout
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks import microduck_object_grasp_env_cfg as og

TASK = "Mjlab-ObjectGrasp-Flat-MicroDuck"


class CheckpointActor(torch.nn.Module):
    """The actor of an rsl_rl checkpoint as plain torch: obs normalizer + ELU MLP (what export.py bakes)."""

    def __init__(self, path, device):
        super().__init__()
        ckpt = torch.load(path, map_location=device, weights_only=False)
        sd = next(v for k, v in ckpt.items() if isinstance(v, dict) and "mlp.0.weight" in v
                  and v["mlp.0.weight"].shape[1] == layout.OBS_LEN)
        self.mean, self.std = sd["obs_normalizer._mean"], sd["obs_normalizer._std"]
        n = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight")})
        self.layers = [(sd[f"mlp.{i}.weight"], sd[f"mlp.{i}.bias"]) for i in n]
        self.iteration = ckpt.get("iter")

    @torch.no_grad()
    def forward(self, x):
        x = (x - self.mean) / (self.std + 1e-2)
        for i, (w, b) in enumerate(self.layers):
            x = x @ w.T + b
            if i < len(self.layers) - 1:
                x = torch.nn.functional.elu(x)
        return x


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--stage", type=int, default=len(og.OBJECT_RANGE_STAGES) - 1)
    p.add_argument("--video", default=None, help="write an MP4 of env 0 (sets --num-envs 1)")
    p.add_argument("--episodes", type=int, default=3, help="episodes in the video")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    cfg = load_env_cfg(TASK)
    cfg.seed = args.seed
    cfg.scene.num_envs = 1 if args.video else args.num_envs
    cfg.events.pop("push_robot", None)
    cfg.curriculum.pop("object_range", None)
    st = og.OBJECT_RANGE_STAGES[args.stage]
    cfg.events["reset_object"].params.update(x_range=st["x_range"], y_range=st["y_range"])
    if args.video:
        cfg.viewer.height, cfg.viewer.width = 720, 960
        cfg.viewer.distance, cfg.viewer.elevation = 0.55, -12.0
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device, render_mode="rgb_array" if args.video else None)
    env.common_step_counter = 10**9      # DR curricula at their final stage
    policy = CheckpointActor(args.checkpoint, env.device)
    robot = env.scene["robot"]
    N = env.num_envs
    steps = int(cfg.episode_length_s / env.step_dt) - 1

    def aim(offset_deg=100.0):
        w, x, y, z = robot.data.root_link_quat_w[0].tolist()
        env._offline_renderer._cfg.azimuth = math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))) + offset_deg

    frames = []
    tot = dict(n=0, held_end=0, standing_end=0, fell=0, pinched=0, lifted=0, pushed=0)
    for ep in range(args.episodes if args.video else 1):
        obs, _ = env.reset()
        if args.video:
            aim()
        alive = torch.ones(N, dtype=torch.bool, device=env.device)
        pinched = torch.zeros_like(alive)
        lifted = torch.zeros_like(alive)
        pushed = torch.zeros(N, device=env.device)
        held = torch.zeros_like(alive)
        stand_err = torch.zeros(N, device=env.device)
        for _ in range(steps):
            obs, _, term, trunc, _ = env.step(policy(obs["actor"]))
            s = microduck_mdp.grasp_state(env)
            alive &= ~term
            pinched |= alive & s["pinched"]
            lifted |= alive & s["held"]
            pushed = torch.where(alive & s["floor"], torch.maximum(pushed, s["push"]), pushed)
            held = alive & s["held"]
            idx = list(layout.LEGS + layout.NECK)
            err = (microduck_mdp._servo_joint_pos(env, robot) - microduck_mdp._servo_default_joint_pos(env, robot))[:, idx]
            stand_err = err.abs().max(-1).values
            if args.video:
                frames.append(env.render())
        if held.any():   # how far from the standing pose the holders end, and on which joint
            e = err[held].abs()
            q = torch.quantile(e.max(-1).values, torch.tensor([0.1, 0.5, 0.9], device=e.device)).tolist()
            names = [layout.JOINT_NAMES[i] for i in idx]
            worst = sorted(zip(e.mean(0).tolist(), names), reverse=True)[:4]
            print(f"  end pose of holders, largest joint error [rad]: p10 {q[0]:.2f} median {q[1]:.2f} p90 {q[2]:.2f}; "
                  + ", ".join(f"{n} {v:.2f}" for v, n in worst))
        tot["n"] += N
        tot["held_end"] += int(held.sum())
        tot["standing_end"] += int((held & (stand_err < 0.25)).sum())
        tot["fell"] += int((~alive).sum())
        tot["pinched"] += int(pinched.sum())
        tot["lifted"] += int(lifted.sum())
        tot["pushed"] += int((pushed > 0.02).sum())

    n = tot["n"]
    print(f"\ncheckpoint {args.checkpoint} (iteration {policy.iteration}), {n} episodes, object range stage {args.stage} "
          f"x {st['x_range']} y {st['y_range']}")
    print(f"  object held at the end              {tot['held_end']}/{n}")
    print(f"  held AND back to standing (<0.25 rad) {tot['standing_end']}/{n}")
    print(f"  held at some point                  {tot['lifted']}/{n}")
    print(f"  both pads touched it at some point  {tot['pinched']}/{n}")
    print(f"  object pushed > 2 cm on the floor   {tot['pushed']}/{n}")
    print(f"  fell                                {tot['fell']}/{n}")
    if args.video:
        import mediapy

        mediapy.write_video(args.video, frames, fps=round(1.0 / env.step_dt))
        print(f"  video -> {args.video} ({len(frames)} frames)")
    env.close()


if __name__ == "__main__":
    main()
