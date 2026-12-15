#!/usr/bin/env python3
"""Object grasp: where does the object land in the beak, and how much does the trunk turn during the move?

Robot question (2026-12-15): objects end up at the far left corner of the beak; the standing trunk is ~8 deg left of
its feet. Per episode (box object, y ~ 0 unless --y-range): trunk yaw change from the start to the first step both
pads touch the object, the object's lateral offset in the head frame at that step (+ = robot's left), and the
trunk-vs-feet yaw at the start. ``--hip-yaw`` adds the same offset to both hip_yaw joints after the reset (turns the
trunk relative to the feet; the sign convention is printed).

  uv run python scripts/object_grasp_yaw_probe.py <model.pt> --num-envs 1024 --hip-yaw 0.14
"""

import argparse
import math

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab_microduck.robot import grasp
from mjlab_microduck.tasks import mdp as microduck_mdp
from object_grasp_eval import TASK, CheckpointActor


def yaw_of(q):
    return torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))


def wrap(a):
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--hip-yaw", type=float, default=0.0, help="rad added to both hip_yaw joints after the reset")
    p.add_argument("--y-range", default="-0.005,0.005")
    p.add_argument("--shape", default="object")
    p.add_argument("--grid-y", default=None, help="comma list of true y [m]: envs split over (y, --grid-d) pairs, "
                   "no detection noise; the policy is told y + d")
    p.add_argument("--grid-d", default="0", help="comma list of told-minus-true y offsets [m]")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    cfg = load_env_cfg(TASK)
    cfg.seed = 0
    cfg.scene.num_envs = args.num_envs
    cfg.events.pop("push_robot", None)
    cfg.curriculum.pop("object_range", None)
    rp = cfg.events["reset_object"].params
    rp.update(x_range=(0.07, 0.13), y_range=tuple(float(v) for v in args.y_range.split(",")), miss_prob=0.0,
              angle_override=0.0)
    if args.grid_y:
        rp["obs_noise"] = 0.0
    for name, o in rp["objects"].items():
        o["prob"] = 1.0 if name == args.shape else 0.0
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    env.common_step_counter = 10**9
    policy = CheckpointActor(args.checkpoint, env.device)
    robot = env.scene["robot"]
    N = env.num_envs
    obs, _ = env.reset()
    if args.hip_yaw:
        ids, _ = robot.find_joints(["^left_hip_yaw$", "^right_hip_yaw$"], preserve_order=True)
        q = robot.data.joint_pos[:, ids] + args.hip_yaw
        robot.write_joint_position_to_sim(q, joint_ids=ids)
        env.sim.forward()
        obs = env.observation_manager.compute()
    combo = None
    if args.grid_y:   # move each env's object to its true y, tell y + d (heading frame, x kept)
        ys = [float(v) for v in args.grid_y.split(",")]
        ds = [float(v) for v in args.grid_d.split(",")]
        pairs = torch.tensor([(y, d) for y in ys for d in ds], device=env.device)
        combo = torch.arange(N, device=env.device) % len(pairs)
        y_t, d_t = pairs[combo, 0], pairs[combo, 1]
        obj = env.scene[args.shape]
        root = robot.data.root_link_pos_w
        ry = yaw_of(robot.data.root_link_quat_w)
        cmd = env.command_manager.get_term("twist")
        x_t = cmd.command[:, 0].clone()
        pose = torch.cat([obj.data.root_link_pos_w, obj.data.root_link_quat_w], -1).clone()
        pose[:, 0] = root[:, 0] + torch.cos(ry) * x_t - torch.sin(ry) * y_t
        pose[:, 1] = root[:, 1] + torch.sin(ry) * x_t + torch.cos(ry) * y_t
        obj.write_root_link_pose_to_sim(pose)
        microduck_mdp._og_buffer(env, "object_spawn", 3)[:] = pose[:, :3]
        ids_all = torch.arange(N, device=env.device)
        cmd.set_target(ids_all, torch.stack([x_t, y_t + d_t], -1), torch.zeros(N, device=env.device))
        env.sim.forward()
        obs = env.observation_manager.compute()
    head_id = robot.find_bodies([f"^{grasp.HEAD_BODY}$"])[0][0]
    foot_ids = robot.find_bodies(["^ankle_left$", "^ankle_right$"], preserve_order=True)[0]

    def feet_yaw():
        return torch.atan2(torch.stack([torch.sin(yaw_of(robot.data.body_link_quat_w[:, i])) for i in foot_ids]).mean(0),
                           torch.stack([torch.cos(yaw_of(robot.data.body_link_quat_w[:, i])) for i in foot_ids]).mean(0))

    yaw0 = yaw_of(robot.data.root_link_quat_w).clone()
    rel0 = wrap(yaw0 - feet_yaw() + math.pi)    # the ankle bodies' frames face backwards at HOME
    told_y = env.command_manager.get_command("twist")[:, 1].clone()
    done = torch.zeros(N, dtype=torch.bool, device=env.device)
    alive = torch.ones_like(done)
    dyaw = torch.full((N,), float("nan"), device=env.device)
    lat = torch.full((N,), float("nan"), device=env.device)
    t_close = torch.full((N,), float("nan"), device=env.device)
    steps = int(cfg.episode_length_s / env.step_dt) - 1
    for k in range(steps):
        obs, _, term, _, _ = env.step(policy(obs["actor"]))
        alive &= ~term
        s = microduck_mdp.grasp_state(env)
        new = alive & s["pinched"] & ~done
        if new.any():
            dyaw[new] = wrap(yaw_of(robot.data.root_link_quat_w) - yaw0)[new]
            R = microduck_mdp.matrix_from_quat(robot.data.body_link_quat_w[:, head_id])
            rel = microduck_mdp._og_object_pos(env) - microduck_mdp._og_grasp_point(env)
            loc = torch.bmm(R.transpose(1, 2), rel.unsqueeze(-1)).squeeze(-1)
            lat[new] = loc[new, 0]
            t_close[new] = k * env.step_dt
            done |= new
    held = microduck_mdp.grasp_state(env)["held"] & alive
    m = done
    d, l_ = torch.rad2deg(dyaw[m]), lat[m] * 1000
    q = lambda x: [round(v, 1) for v in torch.quantile(x, torch.tensor([0.1, 0.5, 0.9], device=x.device)).tolist()]
    print(f"\n{args.checkpoint}  hip_yaw offset {args.hip_yaw:+.3f} rad, {args.shape}, y {args.y_range}")
    print(f"  start trunk-vs-feet yaw [deg] (+ = trunk left of feet): mean {torch.rad2deg(rel0).mean():+.1f} "
          f"p10/50/90 {q(torch.rad2deg(rel0))}")
    print(f"  closed on it: {int(m.sum())}/{N} (median t {t_close[m].median():.2f} s), held at end {int(held.sum())}/{N}")
    print(f"  trunk yaw change start -> closing [deg] (+ = left): mean {d.mean():+.1f} p10/50/90 {q(d)}")
    print(f"  object lateral offset in the head frame at closing [mm]: mean {l_.mean():+.1f} std {l_.std():.1f} "
          f"p10/50/90 {q(l_)}  (head frame x = robot left at HOME: + = left)")
    print(f"  corr(told y, lateral offset) = {torch.corrcoef(torch.stack([told_y[m], lat[m]]))[0, 1]:.2f}")
    if combo is not None:
        print("  grid: true y [mm], told - true [mm] -> offset in the beak at closing (+ = left) mean [p10, p90], "
              "held, fell")
        for i, (y, dd) in enumerate(pairs.tolist()):
            g = combo == i
            gm = g & done
            o = lat[gm] * 1000
            qq = torch.quantile(o, torch.tensor([0.1, 0.9], device=o.device)).tolist() if gm.sum() > 1 else [0, 0]
            print(f"    y {y * 1000:+5.0f}  d {dd * 1000:+4.0f}:  {o.mean():+5.1f} [{qq[0]:+5.1f}, {qq[1]:+5.1f}]  "
                  f"held {int((held & g).sum())}/{int(g.sum())}  fell {int((~alive & g).sum())}")
    env.close()


if __name__ == "__main__":
    main()
