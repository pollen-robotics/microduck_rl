#!/usr/bin/env python3
"""Head stability of velstand ONNX policies while walking (branch velstand-head-stable).

Per command: 1 s settle, 4 s measured, velstand_bench env (final DR, no pushes). Per env, over
the window: oscillatory WORLD angular velocity (minus its window mean, so steady turning is
excluded), RMS per axis, for the head (bottom_head_shell) and the trunk; their ratio (> 1: the
neck amplifies the trunk's wobble, < 1: it cancels it); world roll / pitch std; head height std.
Mouth held closed. velstand_prod (2026-12): head/trunk 1.5-1.9 while walking.

  uv run scripts/head_wobble_bench.py logs/bench_onnx/vs3_3998.onnx,other.onnx [--envs 256]
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import velstand_bench as vb  # noqa: E402
from velstand_bench import Bench, OnnxMLP  # noqa: E402

from mjlab_microduck import layout  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("onnx", help="comma-separated ONNX paths")
ap.add_argument("--envs", type=int, default=256)
ap.add_argument("--device", default="cuda:0")
args = ap.parse_args()
N, dev = args.envs, args.device
env = vb.build_env(N, dev, seed=0)
b = Bench(env); r = b.robot
hb = r.body_names.index("bottom_head_shell"); tb = r.body_names.index("trunk_base")
def rp(q):
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)), torch.asin((2 * (w * y - z * x)).clamp(-1, 1))
CMDS = [("stand", (0, 0, 0)), ("vx 0.15", (0.15, 0, 0)), ("vx 0.30", (0.30, 0, 0)), ("vx -0.10", (-0.10, 0, 0)),
        ("turn 0.8", (0, 0, 0.8)), ("vx0.2 wz0.5", (0.2, 0, 0.5))]
for onnx in args.onnx.split(","):
    pol = OnnxMLP(onnx, dev)
    print(f"\n## {onnx.split('/')[-1]} ({N} envs) — RMS oscillatory ang vel [rad/s] roll/pitch/yaw (world), roll/pitch std [deg], head z std [mm]")
    print("| cmd | head w r/p/y | trunk w r/p/y | head/trunk |w| | head roll/pitch std | trunk roll/pitch std | head z std | vx |")
    print("|---|---|---|---|---|---|---|---|")
    for name, tw in CMDS:
        torch.manual_seed(0); env.reset()
        twist = torch.tensor([tw], device=dev, dtype=torch.float).expand(N, 3)
        body = torch.zeros(N, 6, device=dev)
        H, T, HR, TR, HZ, VX = [], [], [], [], [], []
        obs = None
        for s in range(int(5.0 / b.dt)):
            b.set_commands(twist, body)
            b.mouth._command[:] = layout.MOUTH_CLOSED - layout.MOUTH_HOME
            obs = b.refresh_obs() if obs is None else obs
            obs, *_ = env.step(pol(obs["actor"]))
            if s * b.dt >= 1.0:
                d = r.data
                H.append(d.body_link_ang_vel_w[:, hb].clone()); T.append(d.body_link_ang_vel_w[:, tb].clone())
                HR.append(torch.stack(rp(d.body_link_quat_w[:, hb]), -1)); TR.append(torch.stack(rp(d.body_link_quat_w[:, tb]), -1))
                HZ.append(d.body_link_pos_w[:, hb, 2].clone()); VX.append(d.root_link_lin_vel_b[:, 0].clone())
        H, T, HR, TR, HZ = map(lambda x: torch.stack(x, 1), (H, T, HR, TR, HZ))  # (N, S, ...)
        osc = lambda x: ((x - x.mean(1, keepdim=True)) ** 2).mean(1).sqrt()  # (N, 3)
        hw, tw_ = osc(H).median(0).values, osc(T).median(0).values
        ratio = (osc(H).norm(dim=-1) / osc(T).norm(dim=-1).clamp_min(1e-6)).median().item()
        hs = torch.rad2deg(HR.std(1)).median(0).values; ts = torch.rad2deg(TR.std(1)).median(0).values
        hz = (1000 * HZ.std(1)).median().item(); vx = torch.stack(VX, 1).mean().item()
        f3 = lambda v: "/".join(f"{x:.2f}" for x in v.tolist())
        print(f"| {name} | {f3(hw)} | {f3(tw_)} | {ratio:.2f} | {hs[0]:.1f}/{hs[1]:.1f} | {ts[0]:.1f}/{ts[1]:.1f} | {hz:.1f} | {vx:.2f} |")
