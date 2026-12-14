"""Placement accuracy of a footstep-tracking ONNX in the training sim, split by target region.

  uv run scripts/footsteps_eval.py --onnx logs/onnx/footsteps.onnx [--num-envs 1024] [--T 20] [--pushes]

Builds the play cfg of --task (full target range, the training sampler: 40 % repeat, 10 % neutral, rest uniform),
runs the ONNX in all envs and records every REAL step (FootstepCommand.valid): the target it was given (FootstepNet
neutral convention: dx forward, dy outward from the 95 mm neutral, dθ toe-out) and where the foot landed
(pos_err, yaw_err of the command term). Reports mean / median / p90 by dx, dy and dθ bins, falls (fell_over
terminations per minute of robot time), steps/s vs support switches/s. Pushes are off unless --pushes; the rest of
the play cfg (DR, noise, delays, backlash) is untouched.
"""

import argparse

import numpy as np
import onnx
import onnxruntime as ort
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import mjlab_microduck.tasks  # noqa: F401
from mjlab_microduck import footsteps as fs
from mjlab_microduck import layout
from mjlab_microduck.tasks.microduck_footsteps_env_cfg import COMMAND_NAME

TW0 = layout.OBS["twist"][0]
SPACING = fs.FEET_SPACING

ap = argparse.ArgumentParser()
ap.add_argument("--onnx", required=True)
ap.add_argument("--task", default="Mjlab-Footsteps-Flat-Backlash-MicroDuck")
ap.add_argument("--num-envs", type=int, default=1024)
ap.add_argument("--T", type=float, default=20.0, help="robot time per env [s]")
ap.add_argument("--warmup", type=float, default=1.0, help="steps before this time are dropped [s]")
ap.add_argument("--pushes", action="store_true", help="keep the push events of the play cfg")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=None, help="save the raw records (.npz)")
ap.add_argument("--as-twist", type=float, default=None, metavar="T",
                help="run a TWIST walker (velstand) on the footstep targets: the twist slot gets the body twist that lands "
                     "the target in one step of T seconds, (dx, dy -+ spacing, dθ) / T, clipped to --twist-max")
ap.add_argument("--twist-max", type=float, nargs=3, default=(0.15, 0.08, 0.6))
A = ap.parse_args()
DEV = "cuda:0"
torch.manual_seed(A.seed)
np.random.seed(A.seed)

model = onnx.load(A.onnx)
for v in list(model.graph.input) + list(model.graph.output):
    v.type.tensor_type.shape.dim[0].dim_param = "N"  # fixed batch of 1 → any batch (bit-exact)
sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])

cfg = load_env_cfg(A.task, play=True)
cfg.scene.num_envs = A.num_envs
if not A.pushes:
    for k in [k for k in cfg.events if "push" in k]:
        cfg.events.pop(k)
    for k in [k for k, c in cfg.curriculum.items() if "push" in k]:
        cfg.curriculum.pop(k)
cfg.episode_length_s = A.T + 100.0
env = ManagerBasedRlEnv(cfg=cfg, device=DEV)
term = env.command_manager.get_term(COMMAND_NAME)
dt = env.step_dt
print(f"task {A.task}, {A.num_envs} envs x {A.T:.0f} s, pushes {'on' if A.pushes else 'off'}, "
      f"range scale {term.range_scale():.2f}, ranges {term._ranges().tolist()}")

obs, _ = env.reset()
rec = {k: [] for k in ("step", "pos", "yaw", "credit")}
n_switch = n_valid = n_fell = 0
with torch.no_grad():
    for i in range(int(A.T / dt)):
        prev = term.last_step.clone()  # the step being executed (overwritten when the next one is sampled)
        a_obs = obs["actor"]
        if A.as_twist:
            a_obs = a_obs.clone()
            tw = a_obs[:, TW0:TW0 + 3]
            side = torch.sign(tw[:, 1]).where(tw[:, 1] != 0, torch.ones_like(tw[:, 1]))
            mx = torch.tensor(A.twist_max, device=DEV)
            v = torch.stack([tw[:, 0], tw[:, 1] - side * SPACING, tw[:, 2]], 1) / A.as_twist
            a_obs[:, TW0:TW0 + 3] = torch.maximum(torch.minimum(v, mx), -mx)
        act = torch.as_tensor(sess.run(None, {"obs": a_obs.cpu().numpy().astype(np.float32)})[0], device=DEV)
        obs, _, terminated, truncated, _ = env.step(act)
        n_fell += int(terminated.sum())
        if (i + 1) * dt < A.warmup:
            continue
        n_switch += int(term.event.sum())
        ids = term.valid.nonzero().squeeze(-1)
        n_valid += len(ids)
        if len(ids):
            rec["step"].append(prev[ids].cpu().numpy())
            rec["pos"].append(term.pos_err[ids].cpu().numpy())
            rec["yaw"].append(term.yaw_err[ids].cpu().numpy())
            rec["credit"].append(term.step_credit[ids].cpu().numpy())
R = {k: np.concatenate(v) for k, v in rec.items()}
if A.out:
    np.savez(A.out, **R)
robot_s = A.num_envs * (A.T - A.warmup)
step, pos, yaw = R["step"], R["pos"] * 1000, np.degrees(R["yaw"])
print(f"\n{len(pos)} real steps; {n_valid / robot_s:.2f} steps/s vs {n_switch / robot_s:.2f} support switches/s; "
      f"falls {n_fell} in {A.num_envs * A.T / 60:.0f} robot-minutes = {n_fell / (A.num_envs * A.T / 60):.2f} per minute")


def line(label, m):
    if m.sum() < 20:
        print(f"  {label:26s} n={int(m.sum()):6d}")
        return
    p, y = pos[m], yaw[m]
    print(f"  {label:26s} n={int(m.sum()):6d}  pos mm: mean {p.mean():5.1f} median {np.median(p):5.1f} p90 "
          f"{np.percentile(p, 90):5.1f} | ≤10 mm {100 * (p <= 10).mean():4.0f} %  ≤20 mm {100 * (p <= 20).mean():4.0f} % "
          f"| yaw deg: mean {y.mean():4.1f} p90 {np.percentile(y, 90):4.1f}")


print("\nplacement error (landed sole centre vs its target)")
line("all", np.ones(len(pos), bool))
neutral = np.all(step == 0, axis=1)
line("exact neutral step", neutral)
planner = (np.abs(step[:, 0]) <= 0.05) & (np.abs(step[:, 1]) <= 0.02) & (np.abs(step[:, 2]) <= np.radians(30))
line("inside planner limits", planner)
for name, col, scale, edges in (("dx mm", 0, 1000, (-60, -40, -20, -5, 5, 20, 40, 60)),
                                ("dy mm (+ outward)", 1, 1000, (-15, -5, 5, 15, 22, 30)),
                                ("dθ deg (+ toe-out)", 2, np.degrees(1), (-30, -15, -5, 5, 15, 30))):
    print(f" by target {name}")
    v = step[:, col] * scale
    for lo, hi in zip(edges[:-1], edges[1:]):
        line(f"{lo:+4.0f} … {hi:+4.0f}", (v >= lo) & (v < hi) & ~neutral)
print(" wide end, by dx (dy +15 … +30 mm)")
wide = (step[:, 1] * 1000 >= 15) & ~neutral
for lo, hi in ((-60, -20), (-20, 20), (20, 60)):
    line(f"dx {lo:+4.0f} … {hi:+4.0f}", wide & (step[:, 0] * 1000 >= lo) & (step[:, 0] * 1000 < hi))
