"""Per-joint torque and speed, falls and velocity tracking of a velocity policy.

    uv run scripts/joint_load_bench.py <TASK_ID> [--checkpoint-file model.pt]

Without a checkpoint every action is 0 (the robot just holds HOME).
Torque is the motor torque before gearbox friction.
"""

import argparse
from dataclasses import asdict

import mjlab.tasks  # noqa: F401
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from mjlab_microduck import layout

p = argparse.ArgumentParser()
p.add_argument("task")
p.add_argument("--checkpoint-file")
p.add_argument("--num-envs", type=int, default=32)
p.add_argument("--steps", type=int, default=600)
p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
a = p.parse_args()

WARMUP = 50
torch.manual_seed(0)
cfg, agent = load_env_cfg(a.task, play=True), load_rl_cfg(a.task)
cfg.scene.num_envs = a.num_envs
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=a.device), clip_actions=agent.clip_actions)
sim = env.unwrapped
robot = sim.scene["robot"]
if a.checkpoint_file:
    runner = load_runner_cls(a.task)(env, asdict(agent), device=a.device)
    runner.load(a.checkpoint_file, load_cfg={"actor": True}, strict=True, map_location=a.device)
    policy = runner.get_inference_policy(device=a.device)
else:
    zeros = torch.zeros(a.num_envs, layout.ACTION_LEN, device=a.device)
    policy = lambda obs: zeros  # noqa: E731

joint_ids, names = robot.find_joints(r"^(?!passive_).*")
assert tuple(names) == layout.JOINT_NAMES
torque, speed, err, falls = [], [], [], 0
obs = env.get_observations()
with torch.no_grad():
    for i in range(a.steps):
        obs, _, done, extras = env.step(policy(obs))
        falls += int((done.bool() & ~extras["time_outs"].bool()).sum())
        if i >= WARMUP:
            torque.append(robot.data.actuator_force.abs().cpu())
            speed.append(robot.data.joint_vel[:, joint_ids].abs().cpu())
            vel = torch.cat([robot.data.root_link_lin_vel_b[:, :2], robot.data.root_link_ang_vel_b[:, 2:]], 1)
            err.append((vel - sim.command_manager.get_command("twist")).abs().cpu())
torque, speed, err = (torch.stack(x).flatten(0, 1) for x in (torque, speed, err))

print(f"\n{a.task}  checkpoint={a.checkpoint_file}")
print(f"{'joint':16s} {'rms':>6s} {'p95':>6s} {'p99':>6s} N.m | {'p95':>5s} {'p99':>5s} rad/s")
for j, name in enumerate(layout.JOINT_NAMES):
    t, v = torque[:, j], speed[:, j]
    print(f"{name:16s} {t.pow(2).mean().sqrt():6.3f} {t.quantile(.95):6.3f} {t.quantile(.99):6.3f}     |"
          f" {v.quantile(.95):5.1f} {v.quantile(.99):5.1f}")
minutes = a.num_envs * a.steps * sim.step_dt / 60
print(f"falls: {falls} in {minutes:.1f} robot-minutes ({falls / minutes:.2f}/min)")
print("mean velocity error: vx %.3f m/s, vy %.3f m/s, yaw %.3f rad/s" % tuple(err.mean(0).tolist()))
