#!/usr/bin/env python3
"""Object grasp, physics check BEFORE training: is the start state of an episode a stable stand?

Zero actions (targets = HOME) for a whole episode from the env's own resets (joint noise, random head pose, pushes
off). Reports falls, trunk tilt, how far the object moved (nothing should touch it), the grasp-point-to-object
distance, and any contact the reward stack prices at rest.

  uv run python scripts/object_grasp_idle_check.py --num-envs 32
"""

import argparse
import math

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab_microduck.tasks import mdp as microduck_mdp

p = argparse.ArgumentParser()
p.add_argument("--num-envs", type=int, default=32)
p.add_argument("--device", default="cpu")
p.add_argument("--no-head-noise", action="store_true", help="head starts at HOME")
p.add_argument("--no-joint-noise", action="store_true", help="joints start exactly at HOME")
p.add_argument("--pyramidal", action="store_true", help="MuJoCo's default friction cone (the family's other envs)")
args = p.parse_args()

cfg = load_env_cfg("Mjlab-ObjectGrasp-Flat-MicroDuck")
cfg.scene.num_envs = args.num_envs
cfg.events.pop("push_robot", None)
if args.no_head_noise:
    cfg.events.pop("reset_head_pose")
if args.no_joint_noise:
    cfg.events["reset_robot_joints"].params["position_range"] = (0.0, 0.0)
if args.pyramidal:
    cfg.sim.mujoco.cone, cfg.sim.mujoco.impratio = "pyramidal", 1.0
env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
obs, _ = env.reset()
N = env.num_envs
robot, obj = env.scene["robot"], env.scene["object"]
act = torch.zeros(N, env.action_manager.total_action_dim, device=env.device)
print("actor obs", obs["actor"].shape, "| twist slot (object x, y, 0) of env 0:",
      [round(v, 3) for v in env.command_manager.get_command("twist")[0].tolist()])

st0 = microduck_mdp.grasp_state(env)
print(f"at reset: grasp point -> object {st0['dist'].mean()*100:.1f} cm (min {st0['dist'].min()*100:.1f}, "
      f"max {st0['dist'].max()*100:.1f}), trunk z {robot.data.root_link_pos_w[:, 2].mean()*100:.1f} cm")

alive = torch.ones(N, dtype=torch.bool, device=env.device)
max_tilt = torch.zeros(N, device=env.device)
max_push = torch.zeros(N, device=env.device)
touched = torch.zeros(N, dtype=torch.bool, device=env.device)
head_floor = torch.zeros(N, dtype=torch.bool, device=env.device)
self_col = torch.zeros(N, device=env.device)
steps = int(cfg.episode_length_s / env.step_dt) - 2
for i in range(steps):
    obs, rew, term, trunc, info = env.step(act)
    alive &= ~term
    tilt = torch.acos(torch.clamp(-robot.data.projected_gravity_b[:, 2], -1, 1))
    st = microduck_mdp.grasp_state(env)
    max_tilt = torch.where(alive, torch.maximum(max_tilt, tilt), max_tilt)
    max_push = torch.where(alive, torch.maximum(max_push, st["push"]), max_push)
    touched |= alive & (st["jaw"] | st["upper"])
    head_floor |= alive & (env.scene.sensors["head_floor_contact"].data.found.reshape(N, -1).sum(-1) > 0)
    self_col = torch.maximum(self_col, env.scene.sensors["self_collision"].data.found.reshape(N, -1).sum(-1).float())

print(f"\nzero-action episode ({steps} steps, {N} envs, head noise {'off' if args.no_head_noise else 'on'}):")
print(f"  still up at the end        {int(alive.sum())}/{N}")
print(f"  max trunk tilt (survivors) mean {math.degrees(max_tilt[alive].mean()):.1f} deg, "
      f"worst {math.degrees(max_tilt[alive].max()):.1f} deg" if alive.any() else "  no survivor")
print(f"  object displaced > 2 mm    {int((max_push > 0.002).sum())}/{N} (worst {max_push.max()*1000:.1f} mm)")
print(f"  beak touched the object    {int(touched.sum())}/{N}")
print(f"  head touched the floor     {int(head_floor.sum())}/{N}")
print(f"  self-collision sensor max  {self_col.max():.0f}")
env.close()
