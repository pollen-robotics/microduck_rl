#!/usr/bin/env python3
"""Headless bench for ball-kick ONNX policies: how well, and how HARSHLY, they kick.

One batched mjlab env per kicking foot, training DR at its final stage, no pushes, no
terminations (one clean 5 s episode per env from the standing start). Each env:

  result     ball peak speed along the kick direction, distance rolled along it, heading
             error of the roll, hit (peak > 0.1 m/s)
  harshness  peak kicking-foot speed, peak kicking-leg joint speed, peak per-step action
             change on the legs, peak actuator torque (any servo)
  stability  max trunk tilt, peak trunk angular speed, support foot off the ground (s),
             fell (tilt > 60 deg), time until the legs are still (last |qdot| > 1 rad/s)

Policies are run through the batched torch replica of the exported graph used by
velstand_bench (normalizer baked in); a legacy 61 -> 14 ONNX is fed the observation
without the mouth columns and its 14 actions get mouth action 0, as the daemon runs it.
The mouth command is held CLOSED (the daemon's idle).

`--head random` starts every kick with the neck/head joints away from HOME (uniform per
joint within HEAD_START_RANGE), as when a kick is triggered from a walk with the head
turned; `--head home` (default) is the training start.

Usage:
  uv run scripts/kick_bench.py --foot right logs/bench_onnx/ball_kick_right.onnx [more.onnx ...]
"""

import argparse
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from velstand_bench import OnnxMLP  # noqa: E402  (same exported-graph replica)

import mjlab_microduck.tasks  # noqa: F401,E402  (registers tasks)
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab_microduck import layout  # noqa: E402
from mjlab_microduck.tasks import mdp as m  # noqa: E402
from mjlab_microduck.tasks.microduck_ball_kick_env_cfg import make_microduck_ball_kick_env_cfg  # noqa: E402


def build_env(foot, num_envs, device, seed, render_mode=None, viewer=None):
    cfg = make_microduck_ball_kick_env_cfg(play=False, kick_foot=foot)
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    cfg.episode_length_s = 1e5
    for k in [k for k in cfg.terminations if k != "nan_state"]:
        cfg.terminations.pop(k)
    cfg.events.pop("push_robot", None)
    cfg.events.pop("head_start", None)  # the head start is set by --head (set_head_start)
    for k in [k for k, c in cfg.curriculum.items() if (c.params or {}).get("event_name") == "push_robot"]:
        cfg.curriculum.pop(k)
    for c in cfg.commands.values():
        c.resampling_time_range = (1e6, 1e6)
    for k, v in (viewer or {}).items():  # offscreen camera (scripts/render_policy.py)
        setattr(cfg.viewer, k, v)
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=render_mode)
    env.common_step_counter = 10**9  # every DR-range curriculum at its final stage
    return env


# Head start offsets from HOME for --head random [rad]: neck_pitch, head_pitch, head_yaw,
# head_roll. Inside velstand's commanded ranges, where a walk can leave the head.
HEAD_START_RANGE = (0.6, 0.6, 1.5, 0.25)


def set_head_start(env, robot, mode):
    if mode == "home":
        return
    N, dev = env.num_envs, env.device
    servo = m._servo_joint_ids(env, robot)
    ids = [servo[i] for i in layout.NECK]
    lim = torch.tensor(HEAD_START_RANGE, device=dev)
    off = (torch.rand(N, len(ids), device=dev) * 2 - 1) * lim
    pos = robot.data.joint_pos.clone()
    pos[:, ids] = robot.data.default_joint_pos[:, ids] + off
    robot.write_joint_position_to_sim(pos, env_ids=torch.arange(N, device=dev))
    env.sim.forward()


def run(env, policy, foot, seconds, head="home"):
    dev, N, dt = env.device, env.num_envs, env.step_dt
    robot, ball = env.scene["robot"], env.scene["ball"]
    obs, _ = env.reset()
    set_head_start(env, robot, head)
    mouth = env.command_manager.get_term("mouth")

    def hold_mouth_closed():
        mouth._command[:] = layout.MOUTH_CLOSED - layout.MOUTH_HOME

    hold_mouth_closed()
    obs = env.observation_manager.compute(update_history=True)
    servo = m._servo_joint_ids(env, robot)
    side = layout.LEFT_LEG if foot == "left" else layout.RIGHT_LEG
    kick_leg = torch.as_tensor([servo[i] for i in side], device=dev)
    legs = torch.as_tensor(list(layout.LEGS), device=dev)
    site = robot.find_sites([f"{foot}_foot"])[0][0]
    kick_dir = m._ball_kick_dir(env).clone()
    ball0 = ball.data.root_link_pos_w[:, :2].clone()
    sensor = env.scene.sensors["support_foot_ground_contact"]

    z = lambda: torch.zeros(N, device=dev)
    peak_ball, peak_foot, peak_qd, peak_da, peak_tau, max_tilt, peak_w, air = z(), z(), z(), z(), z(), z(), z(), z()
    still_after = z()
    prev_site = robot.data.site_pos_w[:, site].clone()
    prev_a = None
    T = int(seconds / dt)
    for step in range(T):
        a = policy(obs["actor"])
        obs, *_ = env.step(a)
        hold_mouth_closed()
        bv = (ball.data.root_link_lin_vel_w[:, :2] * kick_dir).sum(-1)
        peak_ball = torch.maximum(peak_ball, bv)
        sp = robot.data.site_pos_w[:, site]
        peak_foot = torch.maximum(peak_foot, (sp - prev_site).norm(dim=-1) / dt)
        prev_site = sp.clone()
        qd = robot.data.joint_vel[:, kick_leg].abs().amax(-1)
        peak_qd = torch.maximum(peak_qd, qd)
        if prev_a is not None:
            peak_da = torch.maximum(peak_da, (a[:, legs] - prev_a[:, legs]).abs().amax(-1))
        prev_a = a.clone()
        peak_tau = torch.maximum(peak_tau, robot.data.actuator_force.abs().amax(-1))
        g = robot.data.projected_gravity_b
        tilt = torch.rad2deg(torch.acos((-g[:, 2]).clamp(-1, 1)))
        max_tilt = torch.maximum(max_tilt, tilt)
        peak_w = torch.maximum(peak_w, robot.data.root_link_ang_vel_b.norm(dim=-1))
        found = sensor.data.found.view(N, -1).amax(-1) > 0
        air += (~found).float() * dt
        moving = robot.data.joint_vel[:, [servo[i] for i in layout.LEGS]].abs().amax(-1) > 1.0
        still_after = torch.where(moving, torch.full_like(still_after, (step + 1) * dt), still_after)
    disp = ball.data.root_link_pos_w[:, :2] - ball0
    along = (disp * kick_dir).sum(-1)
    cross = kick_dir[:, 0] * disp[:, 1] - kick_dir[:, 1] * disp[:, 0]
    heading = torch.rad2deg(torch.atan2(cross.abs(), along.clamp(min=1e-6)))
    hit = peak_ball > 0.1
    fell = max_tilt > 60

    def q(x, p):
        return torch.quantile(x.float(), p).item() if x.numel() else float("nan")

    hm = lambda x: q(x[hit], 0.5)
    return {
        "hit %": 100 * hit.float().mean().item(),
        "fell %": 100 * fell.float().mean().item(),
        "ball peak m/s p50 / p90": f"{hm(peak_ball):.2f} / {q(peak_ball[hit], 0.9):.2f}",
        "ball distance m p50": f"{hm(along):.2f}",
        "roll heading err deg p50": f"{hm(heading):.0f}",
        "kick foot peak m/s p50 / p90": f"{q(peak_foot, 0.5):.2f} / {q(peak_foot, 0.9):.2f}",
        "kick leg peak |qdot| rad/s p50 / p90": f"{q(peak_qd, 0.5):.1f} / {q(peak_qd, 0.9):.1f}",
        "leg peak |da| per step p50 / p90": f"{q(peak_da, 0.5):.2f} / {q(peak_da, 0.9):.2f}",
        "peak torque Nm p50 / p90": f"{q(peak_tau, 0.5):.2f} / {q(peak_tau, 0.9):.2f}",
        "max trunk tilt deg p50 / p90": f"{q(max_tilt, 0.5):.1f} / {q(max_tilt, 0.9):.1f}",
        "peak trunk |w| rad/s p50 / p90": f"{q(peak_w, 0.5):.2f} / {q(peak_w, 0.9):.2f}",
        "support foot airborne s p50 / p90": f"{q(air, 0.5):.2f} / {q(air, 0.9):.2f}",
        "legs still after s p50 / p90": f"{q(still_after, 0.5):.2f} / {q(still_after, 0.9):.2f}",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx", nargs="+")
    ap.add_argument("--foot", choices=("left", "right"), required=True)
    ap.add_argument("--envs", type=int, default=512)
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--head", choices=("home", "random"), default="home")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    env = build_env(args.foot, args.envs, args.device, args.seed)
    names = [os.path.splitext(os.path.basename(p))[0] for p in args.onnx]
    res = {}
    for p, name in zip(args.onnx, names):
        t0 = time.time()
        torch.manual_seed(args.seed)  # same DR draws / ball placements for every policy
        res[name] = run(env, OnnxMLP(p, args.device), args.foot, args.seconds, args.head)
        print(f"[kick_bench] {name} done in {time.time() - t0:.0f}s", flush=True)
    rows = list(next(iter(res.values())).keys())
    print(f"\n## kick ({args.foot} foot, head start {args.head}, {args.envs} envs, {args.seconds:g} s; ball stats over hits)")
    print("| metric | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for r in rows:
        cells = [f"{res[n][r]:.0f}" if isinstance(res[n][r], float) else res[n][r] for n in names]
        print(f"| {r} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
