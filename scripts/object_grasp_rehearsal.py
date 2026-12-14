#!/usr/bin/env python3
"""Object grasp: CPU MuJoCo rehearsal of an exported ONNX, as the daemon would run it.

Not the training env: plain MuJoCo, infer_policy.py's observation / action code, BAM actuators (metal / plastic gear
mix) and the BAM command delay, no domain randomisation, no observation noise. The scene is built in code: the grasp
robot (box beak), a floor, the block. Each trial starts standing with a random head pose, the block somewhere in the
training range, and its offset (plus detection noise) in the twist command slot; the mouth command is the daemon's
idle (closed) and the policy owns the mouth (ONNX metadata `mouth=policy`).

  uv run python scripts/object_grasp_rehearsal.py logs/onnx/object_grasp_og5_2250.onnx --trials 50
  uv run python scripts/object_grasp_rehearsal.py <onnx> --trials 3 --video out.mp4      # offscreen, MUJOCO_GL=egl on Linux
  ... --shape object_pen --angle-deg 20       # v3: a long shape (robot/grasp.py), axis 20 deg off across-the-beak
  ... --shape object_pen --told-angle-deg 0   # what og7 knew (angle slot 0)

The told angle (third twist slot) follows the v3 contract (mdp.GraspTargetCommand): the object's long axis from the
robot's lateral axis, counter-clockwise, wrapped to [-90, 90) deg, 0 for compact shapes; default = the true angle +
10 deg Gaussian noise. Without --angle-deg the true angle follows the training mix.
"""

import argparse
import importlib.util
import math
import os
import re

import mujoco
import numpy as np

from mjlab_microduck import layout
from mjlab_microduck.robot import grasp
from mjlab_microduck.tasks import microduck_object_grasp_env_cfg as og

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("infer_policy", os.path.join(_HERE, "infer_policy.py"))
ip = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ip)

DT, DECIMATION = 0.005, 4


def build_spec(shape: str = "object") -> mujoco.MjSpec:
    """The env's scene on CPU: grasp robot + its collision settings (grasp.GRASP_COLLISION), floor, block."""
    spec = grasp.get_grasp_spec()
    c = grasp.GRASP_COLLISION
    for g in spec.geoms:
        for table, attr in ((c.condim, "condim"), (c.priority, "priority")):
            for pat, v in table.items():
                if g.name and re.match(pat, g.name):
                    setattr(g, attr, v)
                    break
        for pat, v in c.friction.items():
            if g.name and re.match(pat, g.name):
                f = list(g.friction)
                f[:len(v)] = v
                g.friction = f
                break
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05],
                            rgba=[0.25, 0.32, 0.42, 1.0])
    spec.worldbody.add_light(pos=[0, 0, 1.5], dir=[0, 0, -1])
    spec.attach(grasp.get_grasp_shape_spec(shape), prefix="", frame=spec.worldbody.add_frame())
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 960, 720      # --video
    return spec


def touching(model, data, body_a, body_b_or_geom, geom=False):
    for c in data.contact[:data.ncon]:
        b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
        k1, k2 = (c.geom1, c.geom2) if geom else (b1, b2)
        if (b1 == body_a and k2 == body_b_or_geom) or (b2 == body_a and k1 == body_b_or_geom):
            return True
    return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("onnx")
    p.add_argument("--trials", type=int, default=50)
    p.add_argument("--seconds", type=float, default=6.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stage", type=int, default=len(og.OBJECT_RANGE_STAGES) - 1, help="object placement range")
    p.add_argument("--obs-noise", type=float, default=0.005, help="detection noise on the block's offset [m]")
    p.add_argument("--no-head-noise", action="store_true")
    p.add_argument("--plastic-gears", action="store_true")
    p.add_argument("--vin", type=float, default=7.4)
    p.add_argument("--video", default=None)
    p.add_argument("--command", default=None, help="x,y,z fed to the policy instead of the block's position "
                   "(what a wrong or absurd position does)")
    p.add_argument("--shape", default="object", help="entity of robot/grasp.py GRASP_OBJECTS")
    p.add_argument("--angle-deg", type=float, default=None, help="true axis angle (long shapes)")
    p.add_argument("--told-angle-deg", type=float, default=None, help="angle fed to the policy (default: true + noise)")
    p.add_argument("--angle-noise-deg", type=float, default=10.0)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)

    bam_model = ip.load_bam_model(ip.BAM_KP_FW, args.vin, 0.0)
    model, data, bam_ctrl, _ = ip.load_mujoco_with_bam(
        None, bam_model, DT, 0.1, ip.BAM_VIN_MIN,
        per_joint_motors=() if args.plastic_gears else ip.BAM_PER_JOINT_MOTORS, spec=build_spec(args.shape))
    policy = ip.PolicyInference(model, data, walking_onnx_path=args.onnx, action_scale=1.0, bam_ctrl=bam_ctrl,
                                use_projected_gravity=True, new_cmd_obs=True)
    assert policy.mouth_owner(policy.ort_session) == "policy", "export with --mouth policy"

    def bid(n): return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)
    def gid(n): return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n)
    shape = grasp.GRASP_OBJECTS[args.shape]
    obj, head, jaw, floor = bid(args.shape), bid(grasp.HEAD_BODY), bid(grasp.JAW_BODY), gid("floor")
    pad_up, pad_low = gid("upper_beak_collision"), gid("jaw_plate_collision")
    obj_adr = model.jnt_qposadr[model.body_jntadr[obj]]
    trunk_adr = policy._trunk_qpos_adr
    size0 = model.geom_size[gid(f"{args.shape}_geom")]
    half_z = float(size0[shape["rest"]])
    half_len, half_w = grasp.object_footprint(args.shape, size0)
    res_bins = {}
    st = og.OBJECT_RANGE_STAGES[args.stage]
    steps = int(args.seconds / (DT * DECIMATION))
    body = list(layout.LEGS + layout.NECK)
    renderer = mujoco.Renderer(model, 720, 960) if args.video else None
    cam = mujoco.MjvCamera()
    frames = []

    res = dict(held=0, standing=0, fell=0, pinched=0, still=[], pose=[], t_up=[])
    for trial in range(args.trials):
        mujoco.mj_resetData(model, data)
        data.qpos[trunk_adr:trunk_adr + 7] = [0, 0, 0.125, 1, 0, 0, 0]
        q = policy.default_pose.copy()
        if not args.no_head_noise:
            for j, n in zip(layout.NECK, ("neck_pitch", "head_pitch", "head_yaw", "head_roll")):
                q[j] += rng.uniform(*og.HEAD_RESET_RANGES[n])
        for i, adr in enumerate(policy.joint_qpos_indices):
            data.qpos[adr] = q[i]
        ox, oy = rng.uniform(*st["x_range"]), rng.uniform(*st["y_range"])
        if shape["long"]:
            if args.angle_deg is not None:
                theta = math.radians(args.angle_deg)
            elif rng.random() < og.ANGLE_NEAR_PROB:
                theta = rng.uniform(-og.ANGLE_NEAR, og.ANGLE_NEAR)
            else:
                theta = rng.uniform(-math.pi / 2, math.pi / 2)
            yaw = theta + math.pi * (rng.random() < 0.5)
            # off the feet, like reset_grasp_object
            sp = np.linspace(-1, 1, 9)
            px, py = ox - sp * half_len * math.sin(theta), oy + sp * half_len * math.cos(theta)
            need = np.where(np.abs(py) < 0.075, og.FEET_CLEAR_X + half_w - px, 0.0).max()
            ox += max(0.0, need)
            told = theta + float(np.clip(rng.normal() * math.radians(args.angle_noise_deg), -og.ANGLE_NOISE_MAX,
                                         og.ANGLE_NOISE_MAX))
            told = (told + math.pi / 2) % math.pi - math.pi / 2
        else:
            theta, yaw, told = 0.0, rng.uniform(-math.pi, math.pi), 0.0
        if args.told_angle_deg is not None:
            told = math.radians(args.told_angle_deg)
        ch, sh = math.cos(yaw / 2), math.sin(yaw / 2)
        quat = [ch * math.sqrt(0.5), ch * math.sqrt(0.5), sh * math.sqrt(0.5), sh * math.sqrt(0.5)] if shape["lying"] \
            else [ch, 0, 0, sh]
        data.qpos[obj_adr:obj_adr + 7] = [ox, oy, half_z + 0.0005, *quat]
        policy.last_action[:] = 0.0
        policy.set_mouth(layout.MOUTH_CLOSED)          # the daemon's idle mouth command
        policy.set_vel_cmd(ox + rng.uniform(-1, 1) * args.obs_noise, oy + rng.uniform(-1, 1) * args.obs_noise, told)
        if args.command:
            policy.set_vel_cmd(*[float(v) for v in args.command.split(",")])
        policy._update_command()
        bam_ctrl.reset(data.qpos)
        policy.bam_delay = ip.BamCommandDelay(ip.BAM_DELAY_MIN_LAG, ip.BAM_DELAY_MAX_LAG, seed=args.seed + trial)
        policy.bam_delay.reset(policy.full_targets(q))
        mujoco.mj_forward(model, data)

        fell, pinched_ever, t_up, speeds = False, False, None, []
        held = False
        for k in range(steps):
            policy.apply_action(policy.infer())
            for _ in range(DECIMATION):
                policy.bam_delay.apply(bam_ctrl)
                bam_ctrl.update()
                mujoco.mj_step(model, data)
            up_z = 1 - 2 * (data.qpos[trunk_adr + 4] ** 2 + data.qpos[trunk_adr + 5] ** 2)   # world z of trunk z
            if up_z < math.cos(math.radians(70)):
                fell = True
                break
            pinched = touching(model, data, obj, pad_up, geom=True) and touching(model, data, obj, pad_low, geom=True)
            on_floor = touching(model, data, obj, floor, geom=True)
            propped = touching(model, data, head, floor, geom=True) or touching(model, data, jaw, floor, geom=True)
            lift = data.qpos[obj_adr + 2] - half_z
            held = pinched and not on_floor and not propped and lift > 0.01
            pinched_ever |= pinched
            err = np.abs(policy.get_joint_pos_relative()[body])
            if held and t_up is None and err.max() < 0.25:
                t_up = k * DT * DECIMATION
            if k >= steps - int(2.0 / (DT * DECIMATION)):
                speeds.append(np.abs(policy.get_joint_vel()[body]).mean())
            if renderer is not None:
                cam.lookat[:] = [data.qpos[trunk_adr], data.qpos[trunk_adr + 1], 0.10]
                cam.distance, cam.elevation, cam.azimuth = 0.55, -12.0, 100.0
                renderer.update_scene(data, cam)
                frames.append(renderer.render())
        b = min(int(abs(math.degrees(theta)) // 15), 5) * 15
        bb = res_bins.setdefault(b, [0, 0])
        bb[0] += bool(held and not fell)
        bb[1] += 1
        res["fell"] += fell
        res["pinched"] += pinched_ever
        if held and not fell:
            res["held"] += 1
            res["standing"] += bool(err.max() < 0.25)
            res["still"].append(float(np.mean(speeds)))
            res["pose"].append(float(err.max()))
            if t_up is not None:
                res["t_up"].append(t_up)

    n = args.trials
    print(f"\n{args.onnx}: {n} trials, {args.shape}, CPU MuJoCo + BAM, x {st['x_range']} y {st['y_range']}")
    print(f"  block held at the end, on the feet only   {res['held']}/{n}")
    print(f"  held and within 0.25 rad of standing      {res['standing']}/{n}")
    print(f"  both pads touched it at some point        {res['pinched']}/{n}")
    print(f"  fell                                      {res['fell']}/{n}")
    if res["still"]:
        print(f"  holders, last 2 s: mean |joint speed| {np.mean(res['still']):.2f} rad/s; largest joint error "
              f"median {np.median(res['pose']):.2f} rad")
    if res["t_up"]:
        print(f"  time to standing with the block: median {np.median(res['t_up']):.2f} s (n={len(res['t_up'])})")
    if shape["long"]:
        print("  held per |true angle| bin [deg]: " + "  ".join(f"{b}-{b + 15}: {h}/{e}" for b, (h, e) in sorted(res_bins.items())))
    if args.video:
        import mediapy

        mediapy.write_video(args.video, frames, fps=round(1.0 / (DT * DECIMATION)))
        print(f"  video -> {args.video}")


if __name__ == "__main__":
    main()
