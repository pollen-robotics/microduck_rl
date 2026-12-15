#!/usr/bin/env python3
"""Object grasp: headless evaluation of a training checkpoint (model_N.pt), and a video.

One episode per env from the env's own resets (training DR, pushes off). Reports what the rollouts show: object held
at the end of the episode, standing while holding, falls, how far the bite got (pinched / lifted), object pushed.

  uv run python scripts/object_grasp_eval.py logs/rsl_rl/object_grasp/<run>/model_1000.pt --num-envs 256
  MUJOCO_GL=egl uv run python scripts/object_grasp_eval.py <ckpt> --video out.mp4 --episodes 4   # env 0, side view
  ... --stage 2     # object placement range of curriculum stage N (default: the widest, the play range)
  ... --angle-uniform --angle-override 0   # v3: long objects at any angle, policy told 0 (= what og7 knew)

Prints held / fell per shape and, for long shapes, per bin of the TRUE axis angle (|a| from the robot's lateral
axis: 0 = across the beak).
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
    p.add_argument("--miss", action="store_true", help="every episode is told a position up to 5 cm off")
    p.add_argument("--shape", default=None, help="only this object (comma list ok): an entity of robot/grasp.py GRASP_OBJECTS")
    p.add_argument("--angle-override", type=float, default=None, help="tell every episode this angle [rad] (og7: 0)")
    p.add_argument("--angle-uniform", action="store_true", help="long objects at a uniform angle over the half turn")
    p.add_argument("--no-hip-bias", action="store_true", help="v3c: start with the trunk square to the feet (as og7 / v3a / v3b were evaluated)")
    p.add_argument("--angle-noise", type=float, default=None, help="std of the error on the told angle [deg]")
    p.add_argument("--x-range", default=None, help="a,b [m]: where the object lies, instead of the stage's range")
    p.add_argument("--y-range", default=None, help="a,b [m]")
    p.add_argument("--obs-noise", type=float, default=None, help="error on the position the policy is told [m]")
    p.add_argument("--dump", default=None, help=".npz: per episode, where the object lay, what the policy was told, "
                   "the shape, and how it ended (reach map)")
    p.add_argument("--standup-test", action="store_true",
                   help="once the object is held, script legs + neck back to HOME (mouth action frozen)")
    p.add_argument("--standup-s", type=float, default=1.5)
    p.add_argument("--verbose", action="store_true", help="per-joint targets, positions and torques of the holders")
    args = p.parse_args()

    cfg = load_env_cfg(TASK)
    cfg.seed = args.seed
    cfg.scene.num_envs = 1 if args.video else args.num_envs
    cfg.events.pop("push_robot", None)
    if args.no_hip_bias:
        cfg.events.pop("reset_hip_yaw_bias", None)
    cfg.curriculum.pop("object_range", None)
    st = og.OBJECT_RANGE_STAGES[args.stage]
    cfg.events["reset_object"].params.update(x_range=st["x_range"], y_range=st["y_range"])
    cfg.events["reset_object"].params.update(miss_prob=1.0 if args.miss else 0.0)
    for key, val in (("x_range", args.x_range), ("y_range", args.y_range)):
        if val:
            cfg.events["reset_object"].params[key] = tuple(float(v) for v in val.split(","))
    if args.obs_noise is not None:
        cfg.events["reset_object"].params["obs_noise"] = args.obs_noise
    if args.shape:   # these shapes only (entity names, see robot/grasp.py GRASP_OBJECTS), equal shares
        objs = cfg.events["reset_object"].params["objects"]
        keep = args.shape.split(",")
        assert set(keep) <= set(objs), list(objs)
        for name, o in objs.items():
            o["prob"] = 1.0 if name in keep else 0.0
    rp = cfg.events["reset_object"].params
    if args.angle_override is not None:
        rp["angle_override"] = args.angle_override
    if args.angle_uniform:
        rp["angle_near_prob"] = 0.0
    if args.angle_noise is not None:
        rp["angle_noise_std"] = math.radians(args.angle_noise)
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
    bite = {}
    tot = dict(n=0, held_end=0, standing_end=0, fell=0, pinched=0, lifted=0, pushed=0)
    for ep in range(args.episodes if args.video else 1):
        obs, _ = env.reset()
        if args.video:
            aim()
        # where the object lies (robot heading frame) and what the policy is told, for --dump
        quat = robot.data.root_link_quat_w
        yaw0 = torch.atan2(2 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]),
                           1 - 2 * (quat[:, 2] ** 2 + quat[:, 3] ** 2))
        d0 = (microduck_mdp._og_buffer(env, "object_spawn", 3) - robot.data.root_link_pos_w)[:, :2]
        true0 = torch.stack([torch.cos(yaw0) * d0[:, 0] + torch.sin(yaw0) * d0[:, 1],
                             -torch.sin(yaw0) * d0[:, 0] + torch.cos(yaw0) * d0[:, 1]], dim=-1).clone()
        told0 = env.command_manager.get_command("twist")[:, :2].clone()
        shape0 = microduck_mdp._og_active(env).clone()
        angle0 = microduck_mdp._og_buffer(env, "object_axis_angle", 0).clone()
        told_angle0 = env.command_manager.get_command("twist")[:, 2].clone()
        alive = torch.ones(N, dtype=torch.bool, device=env.device)
        pinched = torch.zeros_like(alive)
        lifted = torch.zeros_like(alive)
        pushed = torch.zeros(N, device=env.device)
        held = torch.zeros_like(alive)
        stand_err = torch.zeros(N, device=env.device)
        hold_steps = torch.zeros(N, device=env.device)
        z = torch.zeros(N, device=env.device)
        wob = dict(n=0, jv=z.clone(), w=z.clone(), da=z.clone(), prev=None)
        t_up = torch.full((N,), -1.0, device=env.device)        # steps since the scripted stand-up started
        a_latch = torch.zeros(N, layout.ACTION_LEN, device=env.device)
        body = list(layout.LEGS + layout.NECK)
        for _ in range(steps):
            act = policy(obs["actor"])
            if args.standup_test:
                # Diagnostic: once held for 0.3 s, legs + neck go back to HOME (action 0) over --standup-s, the mouth
                # keeps the action it had. Does the bite survive a stand-up at all?
                start = (hold_steps * env.step_dt >= 0.3) & (t_up < 0)
                a_latch[start] = act[start]
                t_up[start] = 0.0
                on = t_up >= 0
                k = torch.clamp(t_up * env.step_dt / args.standup_s, 0.0, 1.0).unsqueeze(-1)
                scripted = a_latch.clone()
                scripted[:, body] = a_latch[:, body] * (1.0 - k)
                act = torch.where(on.unsqueeze(-1), scripted, act)
                t_up[on] += 1.0
            obs, _, term, trunc, _ = env.step(act)
            hold_steps = torch.where(microduck_mdp.grasp_state(env)["held"], hold_steps + 1, torch.zeros_like(hold_steps))
            s = microduck_mdp.grasp_state(env)
            alive &= ~term
            pinched |= alive & s["pinched"]
            pin = alive & s["pinched"]
            sens = env.scene.sensors
            hf = sens["head_floor_contact"].data.found.reshape(N, -1).sum(-1) > 0
            jf = sens["jaw_floor_contact"].data.found.reshape(N, -1).sum(-1) > 0
            for k, v in (("pin", pin), ("pin_head", pin & hf), ("pin_jaw", pin & jf), ("pin_objfloor", pin & s["floor"]),
                         ("pin_free", pin & ~hf & ~jf & ~s["floor"])):
                bite[k] = bite.get(k, 0) + int(v.sum())
            bite["lift_max"] = max(bite.get("lift_max", 0.0), float((s["lift"] * pin).max()))
            lifted |= alive & s["held"]
            pushed = torch.where(alive & s["floor"], torch.maximum(pushed, s["push"]), pushed)
            held = alive & s["held"]
            idx = list(layout.LEGS + layout.NECK)
            err = (microduck_mdp._servo_joint_pos(env, robot) - microduck_mdp._servo_default_joint_pos(env, robot))[:, idx]
            stand_err = err.abs().max(-1).values
            if env.episode_length_buf[0] >= steps - int(2.0 / env.step_dt):   # last 2 s: how still is the stand?
                jv = robot.data.joint_vel[:, microduck_mdp._servo_joint_ids(env, robot)][:, body]
                wob["n"] += 1
                wob["jv"] += jv.abs().mean(-1)
                wob["w"] += robot.data.root_link_ang_vel_b.norm(dim=-1)
                wob["da"] += (act - wob["prev"]).abs().mean(-1) if wob["n"] > 1 else 0.0
                wob["prev"] = act.clone()
            if args.video:
                frames.append(env.render())
        if held.any():   # how far from the standing pose the holders end, and on which joint
            e = err[held].abs()
            q = torch.quantile(e.max(-1).values, torch.tensor([0.1, 0.5, 0.9], device=e.device)).tolist()
            names = [layout.JOINT_NAMES[i] for i in idx]
            worst = sorted(zip(e.mean(0).tolist(), names), reverse=True)[:4]
            print(f"  end pose of holders, largest joint error [rad]: p10 {q[0]:.2f} median {q[1]:.2f} p90 {q[2]:.2f}; "
                  + ", ".join(f"{n} {v:.2f}" for v, n in worst))
        if held.any() and args.verbose:   # per joint: last target offset, actual offset from HOME, actuator torque
            a = act[held].mean(0).tolist()
            q = (microduck_mdp._servo_joint_pos(env, robot) - microduck_mdp._servo_default_joint_pos(env, robot))[held].mean(0).tolist()
            tq = robot.data.actuator_force[held].mean(0).tolist()
            tilt = torch.rad2deg(torch.acos((-robot.data.projected_gravity_b[held, 2]).clamp(-1, 1))).mean().item()
            print(f"  holders: trunk tilt {tilt:.0f} deg, trunk z {robot.data.root_link_pos_w[held, 2].mean().item():.3f} m")
            for sn in ("head_floor_contact", "jaw_floor_contact", "feet_ground_contact"):
                d = env.scene.sensors[sn].data
                f = d.force.reshape(N, -1, 3)[held].norm(dim=-1).sum(-1)
                print(f"    {sn:20s} touching {int((d.found.reshape(N, -1)[held].sum(-1) > 0).sum())}/{int(held.sum())}"
                      f"  mean force {f.mean().item():.2f} N")
            for i, n in enumerate(layout.JOINT_NAMES):
                print(f"    {n:18s} target {a[i]:+.2f}  actual {q[i]:+.2f}  torque {tq[i]:+.3f} N.m")
        if held.any() and wob["n"]:
            k = wob["n"]
            print(f"  last 2 s of holders: mean |joint speed| {(wob['jv'][held] / k).mean().item():.2f} rad/s, trunk angular "
                  f"speed {(wob['w'][held] / k).mean().item():.2f} rad/s, mean |action change| per step "
                  f"{(wob['da'][held] / k).mean().item():.3f} rad")
        tot["n"] += N
        tot["held_end"] += int(held.sum())
        tot["standing_end"] += int((held & (stand_err < 0.25)).sum())
        tot["fell"] += int((~alive).sum())
        if args.dump:
            import numpy as np

            np.savez(args.dump, true=true0.cpu().numpy(), told=told0.cpu().numpy(), shape=shape0.cpu().numpy(),
                     shapes=np.array(microduck_mdp._og_objects(env)), held=held.cpu().numpy(),
                     angle=angle0.cpu().numpy(), told_angle=told_angle0.cpu().numpy(),
                     standing=(held & (stand_err < 0.25)).cpu().numpy(), fell=(~alive).cpu().numpy(),
                     pushed=pushed.cpu().numpy())
            print(f"  dump -> {args.dump}")
        names = microduck_mdp._og_objects(env)
        from mjlab_microduck.robot.grasp import GRASP_OBJECTS
        bins = [0, 15, 35, 60, 91]
        a_deg = angle0.abs().rad2deg()
        for k, nm in enumerate(names):
            m = shape0 == k
            if not m.any():
                continue
            row = tot.setdefault("shape", {}).setdefault(nm, {"n": 0, "held": 0, "fell": 0, "bins": {}})
            row["n"] += int(m.sum())
            row["held"] += int((held & m).sum())
            row["fell"] += int((~alive & m).sum())
            if GRASP_OBJECTS[nm]["long"]:
                for lo_, hi_ in zip(bins[:-1], bins[1:]):
                    mb = m & (a_deg >= lo_) & (a_deg < hi_)
                    b = row["bins"].setdefault(f"{lo_}-{min(hi_, 90)}", [0, 0])
                    b[0] += int((held & mb).sum())
                    b[1] += int(mb.sum())
        tot["missed"] = tot.get("missed", 0) + int((~held & alive).sum())
        tot["missed_standing"] = tot.get("missed_standing", 0) + int((~held & alive & (stand_err < 0.25)).sum())
        tot["pinched"] += int(pinched.sum())
        tot["lifted"] += int(lifted.sum())
        tot["pushed"] += int((pushed > 0.02).sum())

    n = tot["n"]
    if bite.get("pin"):
        p_ = bite["pin"]
        print(f"  while both pads touch it ({p_} steps): head on floor {bite['pin_head']/p_:.0%}, jaw on floor "
              f"{bite['pin_jaw']/p_:.0%}, block on floor {bite['pin_objfloor']/p_:.0%}, nothing but feet + block in the air "
              f"{bite['pin_free']/p_:.0%}; highest lift while pinched {bite['lift_max']*1000:.0f} mm")
    print(f"\ncheckpoint {args.checkpoint} (iteration {policy.iteration}), {n} episodes, object range stage {args.stage} "
          f"x {st['x_range']} y {st['y_range']}")
    print(f"  object held at the end              {tot['held_end']}/{n}")
    print(f"  held AND back to standing (<0.25 rad) {tot['standing_end']}/{n}")
    print(f"  not held, back to standing          {tot['missed_standing']}/{tot['missed']} that ended without it")
    print(f"  held at some point                  {tot['lifted']}/{n}")
    print(f"  both pads touched it at some point  {tot['pinched']}/{n}")
    print(f"  object pushed > 2 cm on the floor   {tot['pushed']}/{n}")
    print(f"  fell                                {tot['fell']}/{n}")
    if "shape" in tot:
        bins = None
        print("\n  per shape: held / episodes (fell); long shapes per |true angle| bin [deg], held/episodes")
        for nm, row in tot["shape"].items():
            line = f"    {nm:20s} {row['held']:4d}/{row['n']:<4d} {row['held'] / max(row['n'], 1):4.0%} (fell {row['fell']})"
            if row["bins"]:
                line += "   " + "  ".join(f"{b}: {h}/{e}" for b, (h, e) in row["bins"].items())
            print(line)
        if args.dump:
            import json

            with open(args.dump.replace(".npz", "") + "_table.json", "w") as f:
                json.dump(tot["shape"], f)
    if args.video:
        import mediapy

        mediapy.write_video(args.video, frames, fps=round(1.0 / env.step_dt))
        print(f"  video -> {args.video} ({len(frames)} frames)")
    env.close()


if __name__ == "__main__":
    main()
