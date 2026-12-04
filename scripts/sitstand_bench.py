#!/usr/bin/env python3
"""Headless bench for sitstand ONNX policies: sitting down, getting up, and holding the sit.

One batched mjlab sitstand env, training DR at its final stage, no pushes, no terminations, no
training perturbation events (the bench applies its own). Cases (one clean run per env):

  sit        spawn standing, posture flag SIT from t = 0.5 s, 8 s: seated at the end (trunk z <
             0.075 m and tilt < 20 deg), time to seated, peak descent speed, max tilt, fell (> 60).
             Training slews the target over POSTURE_RAMP_S (2 s, 55 mm: ~0.03 m/s); a much faster
             descent is a drop, not a tracked sit
  rise       spawn seated, flag STAND from t = 0.5 s, 8 s: standing at the end (z > 0.10 m and
             tilt < 15 deg), time to standing, peak rise speed, max tilt, fell
  head_sit   spawn seated, flag SIT, head command jumping to a uniform point of the trained head
             range every 0.5 s for 10 s: time leaned back > 20 deg, leaned at the end, neck |tau|
  head_stand spawn standing, flag STAND, the same head jumps: fell, max tilt
  tip        spawn seated, flag SIT, a backward pitch kick (|w| uniform 1.5..3.25 rad/s, the
             deployed policy's last training stage) at t = 1 s: recovered (tilt < 20 at the end)
  sit_com    the sit case with the trunk CoM x offset FORCED per env, swept over the training
             DR range (+-15 mm): refused (trunk never below 0.10 m) per 10 mm bin. SS-1 learned
             to ignore the sit command on forward-CoM robots (86 % refused at +10..+15 mm);
             a good policy refuses ~0 % in every bin

Head ranges are the training curriculum's final stage. The mouth command is held CLOSED (the
daemon's idle). Policies run through the batched torch replica of the exported graph
(velstand_bench.OnnxMLP); a legacy 61 -> 14 ONNX is fed the obs without the mouth columns.

  uv run scripts/sitstand_bench.py logs/bench_onnx/alpha_sitstand.onnx [more.onnx ...]
"""

import argparse
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from velstand_bench import OnnxMLP  # noqa: E402

import mjlab_microduck.tasks  # noqa: F401,E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab_microduck import layout  # noqa: E402
from mjlab_microduck.tasks import mdp as m  # noqa: E402
from mjlab_microduck.tasks import microduck_sitstand_env_cfg as ss  # noqa: E402

SEATED_Z, STANDING_Z = 0.075, 0.10
TIP_RANGE = (1.5, 3.25)
COM_SWEEP = 0.015  # = the sitstand com_range curriculum's final stage


def build_env(num_envs, device, seed, render_mode=None, viewer=None):
    cfg = ss.make_microduck_sitstand_env_cfg(play=False)
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    cfg.episode_length_s = 1e5
    for k in [k for k in cfg.terminations if k != "nan_state"]:
        cfg.terminations.pop(k)
    drop = [k for k in cfg.events if "push" in k or k.startswith("seated_")]
    for k in drop:
        cfg.events.pop(k)
    for k in [k for k, c in cfg.curriculum.items() if (c.params or {}).get("event_name") in drop]:
        cfg.curriculum.pop(k)
    for c in cfg.commands.values():
        c.resampling_time_range = (1e6, 1e6)
    for k, v in (viewer or {}).items():  # offscreen camera (scripts/render_policy.py)
        setattr(cfg.viewer, k, v)
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=render_mode)
    env.common_step_counter = 10**9  # DR / head-range curricula at their final stage
    return env


def head_range(env):
    stages = env.curriculum_manager.get_term_cfg("head_pose_range").params["range_stages"]
    return torch.tensor(stages[-1]["ranges"], device=env.device)  # (4, 2)


def run(env, policy, case, seconds):
    dev, N, dt = env.device, env.num_envs, env.step_dt
    robot = env.scene["robot"]
    cm = env.command_manager
    twist, head, mouth = cm.get_term("twist"), cm.get_term("head_pose"), cm.get_term("mouth")
    gs = env.event_manager.get_term_cfg("set_ground_state").params
    seated_start = case in ("rise", "head_sit", "tip")
    sweep = case == "sit_com"
    if sweep:
        case = "sit"
    gs["sitting_prob"], gs["standing_prob"] = (1.0, 0.0) if seated_start else (0.0, 1.0)

    def flag(t):
        if case == "sit":
            return 1.0 if t >= 0.5 else 0.0
        if case == "rise":
            return 0.0 if t >= 0.5 else 1.0
        return 1.0 if case in ("head_sit", "tip") else 0.0

    env.reset()
    if sweep:  # after the reset DR draw; the other axes keep theirs
        ids = robot.indexing.body_ids[robot.body_names.index("trunk_base")]
        com_off = torch.linspace(-COM_SWEEP, COM_SWEEP, N, device=dev)
        env.sim.model.body_ipos[:, ids, 0] = float(env.sim.mj_model.body_ipos[int(ids), 0]) + com_off
    hr = head_range(env)
    zmin = torch.full((N,), 9.0, device=dev)
    head_cmd = torch.zeros(N, 4, device=dev)
    servo = m._servo_joint_ids(env, robot)
    neck = [servo[i] for i in layout.NECK]
    z0 = lambda: torch.zeros(N, device=dev)
    max_tilt, peak_down, peak_up, peak_w, leaned_s, neck_tau = z0(), z0(), z0(), z0(), z0(), z0()
    t_done = torch.full((N,), float("nan"), device=dev)
    obs = None
    for step in range(int(seconds / dt)):
        t = step * dt
        twist.vel_command_b[:] = 0.0
        twist.vel_command_b[:, 0] = flag(t)
        if case in ("head_sit", "head_stand") and step % int(0.5 / dt) == 0:
            u = torch.rand(N, 4, device=dev)
            head_cmd = hr[:, 0] + u * (hr[:, 1] - hr[:, 0])
        head._command[:] = head_cmd
        mouth._command[:] = layout.MOUTH_CLOSED - layout.MOUTH_HOME
        if case == "tip" and step == int(1.0 / dt):
            mag = torch.empty(N, device=dev).uniform_(*TIP_RANGE)
            vel = robot.data.root_link_vel_w.clone()
            # nose-up (backward) pitch about the trunk's lateral axis, in the world frame
            q = robot.data.root_link_quat_w
            w_, x_, y_, z_ = q.unbind(-1)
            lat = torch.stack([2 * (x_ * y_ - w_ * z_), 1 - 2 * (x_ * x_ + z_ * z_), 2 * (y_ * z_ + w_ * x_)], -1)
            vel[:, 3:6] += -mag[:, None] * lat
            robot.write_root_link_velocity_to_sim(vel)
        if obs is None or step == 0:
            env.scene.write_data_to_sim()
            env.sim.forward()
            obs = env.observation_manager.compute(update_history=True)
        obs, *_ = env.step(policy(obs["actor"]))
        g = robot.data.projected_gravity_b
        tilt = torch.rad2deg(torch.acos((-g[:, 2]).clamp(-1, 1)))
        pitch_back = g[:, 0] < 0  # gravity toward -x in the body frame: leaning back
        z = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
        vz = robot.data.root_link_lin_vel_w[:, 2]
        max_tilt = torch.maximum(max_tilt, tilt)
        if t >= 0.5:
            zmin = torch.minimum(zmin, z)
        if t >= 0.5:  # after the posture command changes (not the spawn settling)
            peak_down = torch.maximum(peak_down, -vz)
            peak_up = torch.maximum(peak_up, vz)
        peak_w = torch.maximum(peak_w, robot.data.root_link_ang_vel_b.norm(dim=-1))
        leaned_s += ((tilt > 20) & pitch_back).float() * dt
        neck_tau = torch.maximum(neck_tau, robot.data.actuator_force[:, neck].abs().amax(-1))
        if case == "sit":
            done = (z < SEATED_Z) & (tilt < 20)
        elif case == "rise":
            done = (z > STANDING_Z) & (tilt < 15)
        else:
            done = torch.zeros_like(z, dtype=torch.bool)
        t_done = torch.where(torch.isnan(t_done) & done & (t >= 0.5), torch.full_like(t_done, t - 0.5), t_done)

    end_seated = (z < SEATED_Z) & (tilt < 20)
    end_standing = (z > STANDING_Z) & (tilt < 15)
    fell = max_tilt > 60
    q = lambda x, p: torch.quantile(x.float(), p).item() if x.numel() else float("nan")
    pct = lambda b: 100 * b.float().mean().item()
    out = {}
    if sweep:
        edges = torch.linspace(-COM_SWEEP, COM_SWEEP, 4, device=dev)
        for i in range(3):
            mk = (com_off >= edges[i]) & (com_off <= edges[i + 1])
            lab = f"refused %, CoM x {1000 * edges[i]:+.0f}..{1000 * edges[i + 1]:+.0f} mm"
            out[lab] = pct(zmin[mk] > 0.10)
        out["refused % (all)"] = pct(zmin > 0.10)
        out["fell %"] = pct(fell)
        return out
    if case == "sit":
        ok = ~torch.isnan(t_done)
        out = {"seated at end %": pct(end_seated), "fell %": pct(fell),
               "time to seated s p50 / p90": f"{q(t_done[ok], .5):.2f} / {q(t_done[ok], .9):.2f}",
               "peak descent m/s p50 / p90": f"{q(peak_down, .5):.3f} / {q(peak_down, .9):.3f}"}
    elif case == "rise":
        ok = ~torch.isnan(t_done)
        out = {"standing at end %": pct(end_standing), "fell %": pct(fell),
               "time to standing s p50 / p90": f"{q(t_done[ok], .5):.2f} / {q(t_done[ok], .9):.2f}",
               "peak rise m/s p50 / p90": f"{q(peak_up, .5):.3f} / {q(peak_up, .9):.3f}"}
    elif case == "head_sit":
        out = {"time leaned back > 20 deg %": 100 * leaned_s.mean().item() / seconds,
               "leaned at end %": pct((tilt > 20) & pitch_back), "still seated %": pct(end_seated),
               "neck peak |tau| Nm p50 / p90": f"{q(neck_tau, .5):.3f} / {q(neck_tau, .9):.3f}"}
    elif case == "head_stand":
        out = {"fell %": pct(fell), "still standing %": pct(end_standing)}
    elif case == "tip":
        out = {"recovered (tilt < 20 at end) %": pct(tilt < 20), "still seated %": pct(end_seated),
               "flopped (> 60 deg) %": pct(fell)}
    out["max tilt deg p50 / p90"] = f"{q(max_tilt, .5):.1f} / {q(max_tilt, .9):.1f}"
    out["peak trunk |w| rad/s p50 / p90"] = f"{q(peak_w, .5):.2f} / {q(peak_w, .9):.2f}"
    return out


CASES = {"sit": 8.0, "sit_com": 8.0, "rise": 8.0, "head_sit": 10.0, "head_stand": 10.0, "tip": 6.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx", nargs="+")
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--only", default=",".join(CASES))
    args = ap.parse_args()
    env = build_env(args.envs, args.device, args.seed)
    names = [os.path.splitext(os.path.basename(p))[0] for p in args.onnx]
    for case in args.only.split(","):
        res = {}
        for p, name in zip(args.onnx, names):
            t0 = time.time()
            torch.manual_seed(args.seed)
            res[name] = run(env, OnnxMLP(p, args.device), case, CASES[case])
            print(f"[sitstand_bench] {case} {name} done in {time.time() - t0:.0f}s", flush=True)
        rows = list(next(iter(res.values())).keys())
        print(f"\n## {case} ({args.envs} envs, {CASES[case]:g} s)")
        print("| metric | " + " | ".join(names) + " |")
        print("|---|" + "---|" * len(names))
        for r in rows:
            cells = [f"{res[n][r]:.0f}" if isinstance(res[n][r], float) else res[n][r] for n in names]
            print(f"| {r} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
