#!/usr/bin/env python3
"""Render an exported ONNX policy to MP4, headless, with scripted commands, for the Hub card
(`uv run publish --video out.mp4`, uploaded as replay.mp4).

The policy runs in the training env (the benches' builders: final DR stage, no pushes, no
terminations) through the same torch replica of the exported graph the benches use, so what
the video shows is what the ONNX does. The env's offscreen renderer follows the trunk.

  velstand    stand, walk forward, turn in place both ways, walk back, look around (head
              yaw sweep + nod), stand. Mouth closed (the daemon's idle).
  kick-right  two kicks of the right foot: head at HOME, then head turned (HEAD_TURNED) —
  kick-left   as when the daemon triggers a kick from a walk with the head turned.
  sitstand    stand, sit down (posture flag 1 in twist vx), look around seated (head yaw sweep
              + nod), stand up, look around standing.

Headless on Linux needs `MUJOCO_GL=egl`.

  MUJOCO_GL=egl uv run scripts/render_policy.py velstand logs/bench_onnx/vs3_3998.onnx out.mp4
"""

import argparse
import math
import os
import sys

import mediapy
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kick_bench  # noqa: E402
import sitstand_bench  # noqa: E402
import velstand_bench  # noqa: E402
from velstand_bench import Bench, OnnxMLP  # noqa: E402

from mjlab_microduck import layout  # noqa: E402

# (seconds, vx, vy, wz, head yaw amplitude [rad], head pitch amplitude [rad])
VELSTAND_SCRIPT = (
    (2.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (4.0, 0.15, 0.0, 0.0, 0.0, 0.0),
    (3.0, 0.0, 0.0, 0.8, 0.0, 0.0),
    (3.0, 0.0, 0.0, -0.8, 0.0, 0.0),
    (3.0, -0.1, 0.0, 0.0, 0.0, 0.0),
    (4.0, 0.0, 0.0, 0.0, 1.2, 0.3),
    (2.0, 0.0, 0.0, 0.0, 0.0, 0.0),
)


# Offscreen camera: tracks the trunk. Its azimuth is set relative to the robot's heading at each
# reset (_aim), since resets randomize the yaw: a fixed world azimuth would show a different side
# every episode.
VIEWER = dict(height=720, width=960, distance=0.9, elevation=-15.0)
KICK_DISTANCE = 1.3
# Second kick's head start, offsets from HOME [rad]: neck_pitch, head_pitch, head_yaw, head_roll.
HEAD_TURNED = (0.3, -0.3, 1.2, 0.15)  # back off so the ball's roll stays in frame for a while
# (seconds, posture flag (1 = sit), head yaw amplitude [rad], head pitch amplitude [rad])
SITSTAND_SCRIPT = (
    (1.5, 0.0, 0.0, 0.0),
    (3.5, 1.0, 0.0, 0.0),
    (5.0, 1.0, 1.5, 0.3),
    (3.0, 0.0, 0.0, 0.0),
    (4.0, 0.0, 1.5, 0.3),
)
FRONT_QUARTER = 135.0  # deg from behind: front-left three-quarter view


def _aim(env, offset_deg=FRONT_QUARTER):
    w, x, y, z = env.scene["robot"].data.root_link_quat_w[0].tolist()
    yaw = math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    env._offline_renderer._cfg.azimuth = yaw + offset_deg


def _frame(env):
    return env.render()


def render_velstand(onnx, device):
    env = velstand_bench.build_env(1, device, seed=0, render_mode="rgb_array", viewer=VIEWER)
    policy = OnnxMLP(onnx, device)
    b = Bench(env)
    env.reset()
    _aim(env)
    body = torch.zeros(1, 6, device=device)
    frames = []
    for seconds, vx, vy, wz, yaw_amp, pitch_amp in VELSTAND_SCRIPT:
        n = int(seconds / b.dt)
        for k in range(n):
            b.set_commands(torch.tensor([[vx, vy, wz]], device=device), body)
            ph = 2 * math.pi * k / n
            b.head._command[:, 2] = yaw_amp * math.sin(ph)
            b.head._command[:, 1] = pitch_amp * math.sin(2 * ph)
            b.mouth._command[:] = layout.MOUTH_CLOSED - layout.MOUTH_HOME
            obs = b.refresh_obs()
            env.step(policy(obs["actor"]))
            frames.append(_frame(env))
    return frames, 1.0 / b.dt


def render_sitstand(onnx, device):
    env = sitstand_bench.build_env(1, device, seed=0, render_mode="rgb_array", viewer=VIEWER)
    gs = env.event_manager.get_term_cfg("set_ground_state").params
    gs["sitting_prob"], gs["standing_prob"] = 0.0, 1.0
    policy = OnnxMLP(onnx, device)
    cm = env.command_manager
    twist, head, mouth = cm.get_term("twist"), cm.get_term("head_pose"), cm.get_term("mouth")
    torch.manual_seed(0)
    env.reset()
    _aim(env, 100.0)  # mostly from the side: the sit is a sagittal motion
    obs = env.observation_manager.compute(update_history=True)
    frames = []
    for seconds, flag, yaw_amp, pitch_amp in SITSTAND_SCRIPT:
        n = int(seconds / env.step_dt)
        for k in range(n):
            ph = 2 * math.pi * k / n
            twist.vel_command_b[:] = 0.0
            twist.vel_command_b[:, 0] = flag
            head._command[:] = 0.0
            head._command[:, 2] = yaw_amp * math.sin(ph)
            head._command[:, 1] = pitch_amp * math.sin(2 * ph)
            mouth._command[:] = layout.MOUTH_CLOSED - layout.MOUTH_HOME
            obs, *_ = env.step(policy(obs["actor"]))
            frames.append(_frame(env))
    return frames, 1.0 / env.step_dt


def render_kick(foot, onnx, device, seconds=4.0):
    env = kick_bench.build_env(foot, 1, device, seed=0, render_mode="rgb_array",
                                 viewer={**VIEWER, "distance": KICK_DISTANCE})
    policy = OnnxMLP(onnx, device)
    robot = env.scene["robot"]
    mouth = env.command_manager.get_term("mouth")
    frames = []
    from mjlab_microduck.tasks import mdp as m

    servo = m._servo_joint_ids(env, robot)
    neck = [servo[i] for i in layout.NECK]
    for head in (None, HEAD_TURNED):
        torch.manual_seed(3)
        env.reset()
        if head is not None:  # neck/head away from HOME, as when kicked from a walk
            pos = robot.data.joint_pos.clone()
            pos[:, neck] = robot.data.default_joint_pos[:, neck] + torch.tensor(head, device=device)
            robot.write_joint_position_to_sim(pos, env_ids=torch.arange(1, device=device))
            env.sim.forward()
            print(f"[render_policy] head start {robot.data.joint_pos[0, neck].tolist()}")
        _aim(env, 110.0)  # more from the side: the ball rolls forward
        mouth._command[:] = layout.MOUTH_CLOSED - layout.MOUTH_HOME
        obs = env.observation_manager.compute(update_history=True)
        for _ in range(int(seconds / env.step_dt)):
            obs, *_ = env.step(policy(obs["actor"]))
            mouth._command[:] = layout.MOUTH_CLOSED - layout.MOUTH_HOME
            frames.append(_frame(env))
    return frames, 1.0 / env.step_dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("velstand", "sitstand", "kick-right", "kick-left"))
    ap.add_argument("onnx")
    ap.add_argument("out")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    if args.mode == "velstand":
        frames, fps = render_velstand(args.onnx, args.device)
    elif args.mode == "sitstand":
        frames, fps = render_sitstand(args.onnx, args.device)
    else:
        frames, fps = render_kick(args.mode.split("-")[1], args.onnx, args.device)
    mediapy.write_video(args.out, frames, fps=fps)
    print(f"[render_policy] {len(frames)} frames at {fps:.0f} fps -> {args.out}")


if __name__ == "__main__":
    main()
