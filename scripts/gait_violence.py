"""How violent is a walking policy? The same physical measures for any walker ONNX, in the training sim.
  uv run scripts/gait_violence.py --onnx logs/onnx/footsteps.onnx                            # footstep policy
  uv run scripts/gait_violence.py --onnx velstand.onnx --task Mjlab-VelStand-Flat-MicroDuck  # velstand, made to walk
Builds the play cfg of --task (DR, noise, delays as trained; pushes only with --pushes). A twist task is made to walk
all the time (no standing envs) with |vx| <= --vx, |vy| <= --vy, |wz| <= --wz, the speeds a footstep walk reaches, so
both kinds are compared while walking. Per control step, on upright robots only (tilt < 40 deg): action rate
(sum da^2), joint torque rate (sum dtau^2, the velstand cost), trunk |a_z|, trunk angular speed, servo acceleration
above 300 rad/s^2, foot touchdown force (peak contact force in the first 60 ms of a contact); plus touchdowns/s and
falls per minute.
"""
import argparse

import numpy as np
import onnx
import onnxruntime as ort
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import mjlab_microduck.tasks  # noqa: F401
from mjlab_microduck.tasks import mdp as M

ap = argparse.ArgumentParser()
ap.add_argument("--onnx", required=True)
ap.add_argument("--task", default="Mjlab-Footsteps-Flat-Backlash-MicroDuck")
ap.add_argument("--num-envs", type=int, default=512)
ap.add_argument("--T", type=float, default=20.0)
ap.add_argument("--warmup", type=float, default=1.0)
ap.add_argument("--pushes", action="store_true")
ap.add_argument("--vx", type=float, default=0.15)
ap.add_argument("--vy", type=float, default=0.08)
ap.add_argument("--wz", type=float, default=0.6)
ap.add_argument("--seed", type=int, default=0)
A = ap.parse_args()
DEV = "cuda:0"
torch.manual_seed(A.seed)
np.random.seed(A.seed)

model = onnx.load(A.onnx)
for v in list(model.graph.input) + list(model.graph.output):
    v.type.tensor_type.shape.dim[0].dim_param = "N"
sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
in_name = sess.get_inputs()[0].name

cfg = load_env_cfg(A.task, play=True)
cfg.scene.num_envs = A.num_envs
cfg.episode_length_s = A.T + 100.0
if not A.pushes:
    for k in [k for k in cfg.events if "push" in k]:
        cfg.events.pop(k)
    for k in [k for k in cfg.curriculum if "push" in k]:
        cfg.curriculum.pop(k)
twist = cfg.commands.get("twist")
if twist is not None:
    twist.rel_standing_envs = 0.0
    for attr in ("rel_forward_envs", "rel_turn_in_place_envs"):
        if hasattr(twist, attr):
            setattr(twist, attr, 0.0)
    twist.ranges.lin_vel_x = (-A.vx, A.vx)
    twist.ranges.lin_vel_y = (-A.vy, A.vy)
    twist.ranges.ang_vel_z = (-A.wz, A.wz)
    for k in [k for k in cfg.curriculum if "standing" in k or "command" in k or "vel" in k]:
        cfg.curriculum.pop(k)
env = ManagerBasedRlEnv(cfg=cfg, device=DEV)
dt = env.step_dt
robot = env.scene["robot"]
feet = env.scene.sensors["feet_ground_contact"]
print(f"task {A.task}, {A.num_envs} envs x {A.T:.0f} s, pushes {'on' if A.pushes else 'off'}"
      + (f", twist |vx|<={A.vx} |vy|<={A.vy} |wz|<={A.wz}" if twist is not None else ""))

names = ("action_rate", "torque_rate", "trunk_az", "trunk_angspeed", "servo_acc_spike")
rec = {k: [] for k in names}
touch_f = []
n_touch = n_fell = 0
upright_s = 0.0
obs, _ = env.reset()
prev_contact = None
since = torch.zeros(A.num_envs, 2, device=DEV)
peak = torch.zeros(A.num_envs, 2, device=DEV)
with torch.no_grad():
    for i in range(int(A.T / dt)):
        act = torch.as_tensor(sess.run(None, {in_name: obs["actor"].cpu().numpy().astype(np.float32)})[0], device=DEV)
        obs, _, terminated, _, _ = env.step(act)
        vals = {
            "action_rate": torch.sum(torch.square(env.action_manager.action - env.action_manager.prev_action), dim=1),
            "torque_rate": M.joint_torque_rate_l2(env),
            "trunk_az": -M.trunk_vertical_accel_penalty(env),
            "trunk_angspeed": torch.linalg.norm(robot.data.root_link_ang_vel_b, dim=1),
            "servo_acc_spike": M.servo_acc_spike_penalty(env),
        }
        f = feet.data.force
        force = (torch.linalg.norm(f, dim=-1) if f.dim() == 3 else f).reshape(A.num_envs, -1)[:, :2]
        contact = force > 0.5
        if prev_contact is None:
            prev_contact = contact.clone()
        new = contact & ~prev_contact
        since = torch.where(new, torch.zeros_like(since), since + dt)
        peak = torch.where(new, force, torch.where(contact & (since <= 0.06), torch.maximum(peak, force), peak))
        done = contact & (since > 0.06 - 1e-6) & (since <= 0.06 + dt - 1e-6)
        prev_contact = contact
        n_fell += int(terminated.sum())
        if (i + 1) * dt < A.warmup:
            continue
        g = robot.data.projected_gravity_b
        upright = (-g[:, 2]) > np.cos(np.radians(40.0))
        upright_s += float(upright.sum()) * dt
        for k in names:
            rec[k].append(vals[k][upright].cpu().numpy())
        n_touch += int((new & upright.unsqueeze(1)).sum())
        if done.any():
            touch_f.append(peak[done].cpu().numpy())

R = {k: np.concatenate(v) for k, v in rec.items()}
tf = np.concatenate(touch_f) if touch_f else np.zeros(1)
print(f"\nupright robot time {upright_s / 60:.0f} min; touchdowns {n_touch / upright_s:.2f}/s; "
      f"falls {n_fell} = {n_fell / (A.num_envs * A.T / 60):.3f} per minute")
for k, unit in zip(names, ("rad^2", "(N.m)^2", "m/s^2", "rad/s", "rad/s^2")):
    v = R[k]
    print(f"  {k:16s} mean {v.mean():9.3f}  p95 {np.percentile(v, 95):9.3f}  p99 {np.percentile(v, 99):9.3f}  {unit}")
print(f"  {'touchdown_force':16s} mean {tf.mean():9.3f}  p95 {np.percentile(tf, 95):9.3f}  p99 {np.percentile(tf, 99):9.3f}  N")
