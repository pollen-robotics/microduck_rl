#!/usr/bin/env python3
"""Physics bench for the ice-skate model — run BEFORE training (AGENTS.md rule 2).

Two things it answers, both of which silently ruin a run if wrong:

1. **Does the blade actually skate?** Launches the standing robot at 0.5 m/s
   along its blades and across them, and reports the distance ratio. The whole
   point of the capsule blade + anisotropic contact pair is that these differ by
   several times; if they don't, the pairs are missing and the robot is training
   on slippery narrow feet instead of skates.
2. **Does Warp agree with CPU?** Training runs on MuJoCo Warp, the viewer and
   scripts/infer_policy.py on MuJoCo CPU. The blade pairs are ~500x anisotropic
   and that ratio is hostile to the solver: with the default pyramidal cone Warp
   diverges to NaN in one step while CPU runs happily, which is exactly the
   "works in the viewer, dies on the cluster" failure this repo keeps paying
   for. Both engines are measured and compared.
3. **How tall is it standing?** Measures trunk and CoM height so the env cfg's
   `reset_base` z range and `com_height_target` come off THIS model rather than
   being carried over from the roller model.

The robot cannot stand open-loop, so both measurements use a rig: the trunk's
freejoint is replaced by slide joints (and optionally a yaw hinge), locking
orientation while leaving it free to translate. That isolates the blade contact
from the fall.

    uv run scripts/ice_skate_bench.py
    uv run scripts/ice_skate_bench.py --model .../robot_groundcontact_rollers.xml
"""

from __future__ import annotations

import argparse
import os
import re
import tempfile
from pathlib import Path

import mujoco
import numpy as np

ROBOT_DIR = Path(__file__).resolve().parent.parent / "src/mjlab_microduck/robot/microduck"

# The STAND keyframe of scene.xml / scene_ice_skate.xml, by joint name so it
# applies to any model regardless of passive-joint interleaving.
STAND_POSE = {
    "left_hip_yaw": 0.0, "right_hip_yaw": 0.0,
    "left_hip_roll": -0.08726646259971647, "right_hip_roll": 0.08726646259971647,
    "left_hip_pitch": -0.457924, "right_hip_pitch": 0.457924,
    "left_knee": -0.004940, "right_knee": 0.004940,
    "left_ankle": 0.452984, "right_ankle": -0.452984,
    "neck_pitch": 0.3490658503988659, "head_pitch": 0.3490658503988659,
    "head_yaw": 0.0, "head_roll": 0.0,
}

RIG_JOINTS = (
    '<joint name="rig_x" type="slide" axis="1 0 0"/>'
    '<joint name="rig_y" type="slide" axis="0 1 0"/>'
    '<joint name="rig_z" type="slide" axis="0 0 1"/>'
    '<joint name="rig_yaw" type="hinge" axis="0 0 1"/>'
)


def build_rig(model_xml: Path, scene_xml: Path, tmpdir: str) -> str:
    """Write a rig scene next to a symlinked assets/ dir; return its path."""
    robot = model_xml.read_text()
    robot, n = re.subn(r"<freejoint\b[^>]*/>", RIG_JOINTS, robot, count=1)
    if n != 1:
        raise SystemExit(f"expected exactly one freejoint in {model_xml}")

    scene = scene_xml.read_text().replace(model_xml.name, "rig_robot.xml")
    # The scene keyframes assume a freejoint; the rig's qpos layout differs.
    scene = re.sub(r"<keyframe>.*?</keyframe>", "", scene, flags=re.DOTALL)

    os.symlink(ROBOT_DIR / "assets", os.path.join(tmpdir, "assets"))
    (Path(tmpdir) / "rig_robot.xml").write_text(robot)
    path = os.path.join(tmpdir, "rig_scene.xml")
    Path(path).write_text(scene)
    return path


def settle(path: str, seconds: float = 3.0):
    model = mujoco.MjModel.from_xml_path(path)
    data = mujoco.MjData(model)
    for name, value in STAND_POSE.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            continue
        data.qpos[model.jnt_qposadr[jid]] = value
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if aid >= 0:
            data.ctrl[aid] = value
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
    return model, data


def blade_axes(model, data):
    """(along, across) unit vectors of the left blade, projected on the ground."""
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ankle_l_v1")
    along = data.xmat[bid].reshape(3, 3)[:, 0].copy()
    along[2] = 0.0
    along /= np.linalg.norm(along)
    return along, np.array([-along[1], along[0], 0.0])


def dof(model, name: str) -> int:
    return model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]


def glide_distance(path: str, direction: str, speed: float, seconds: float,
                   engine: str = "cpu") -> float:
    """Distance travelled after a launch along / across the blade. NaN if the
    engine diverges, which is itself the answer for the Warp comparison."""
    model, data = settle(path)
    along, across = blade_axes(model, data)
    vel = (along if direction == "along" else across) * speed
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "rig_x")
    adr, qadr = model.jnt_dofadr[jid], model.jnt_qposadr[jid]
    data.qvel[adr : adr + 2] = vel[:2]
    start = data.qpos[qadr : qadr + 2].copy()
    steps = int(seconds / model.opt.timestep)

    if engine == "cpu":
        for _ in range(steps):
            mujoco.mj_step(model, data)
        end = data.qpos[qadr : qadr + 2]
    else:
        import mujoco_warp as mjwarp

        wm, wd = mjwarp.put_model(model), mjwarp.put_data(model, data, nworld=1)
        for _ in range(steps):
            mjwarp.step(wm, wd)
        qpos = wd.qpos.numpy()[0]
        if np.isnan(qpos).any():
            return float("nan")
        end = qpos[qadr : qadr + 2]
    return float(np.linalg.norm(end - start))


def yaw_decay(path: str, rate: float, seconds: float) -> float:
    model, data = settle(path)
    adr = dof(model, "rig_yaw")
    qadr = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "rig_yaw")]
    start = data.qpos[qadr]
    data.qvel[adr] = rate
    t0 = data.time
    while data.time - t0 < seconds:
        mujoco.mj_step(model, data)
    return float(np.degrees(data.qpos[qadr] - start))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=ROBOT_DIR / "robot_groundcontact_ice_skate.xml")
    ap.add_argument("--scene", type=Path, default=None)
    ap.add_argument("--speed", type=float, default=0.5)
    ap.add_argument("--seconds", type=float, default=1.0)
    ap.add_argument("--cpu-only", action="store_true",
                    help="skip the MuJoCo Warp comparison (no GPU)")
    ap.add_argument("--min-ratio", type=float, default=2.0,
                    help="fail if glide/lateral distance ratio falls below this")
    args = ap.parse_args()
    scene = args.scene or args.model.parent / f"scene_{args.model.stem.split('groundcontact_')[-1]}.xml"

    with tempfile.TemporaryDirectory() as tmp:
        path = build_rig(args.model, scene, tmp)

        model = mujoco.MjModel.from_xml_path(path)
        print(f"model  {args.model.name}")
        print(f"scene  {scene.name}   contact pairs: {model.npair}")
        for i in range(model.npair):
            g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, model.pair_geom1[i])
            g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, model.pair_geom2[i])
            print(f"       {g1} <-> {g2}  condim={model.pair_dim[i]} "
                  f"friction={np.round(model.pair_friction[i], 5)}")

        _, data = settle(path)
        mujoco.mj_forward(*(_, data))
        trunk = mujoco.mj_name2id(_, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
        com_z = float((_.body_mass[1:, None] * data.xipos[1:]).sum(0)[2] / _.body_mass[1:].sum())
        print("\n-- standing heights (rig, orientation locked) --")
        print(f"  trunk_base z : {data.xpos[trunk][2]:.4f} m")
        print(f"  CoM z        : {com_z:.4f} m")

        print(f"\n-- glide anisotropy ({args.speed} m/s for {args.seconds} s) --")
        ratios = {}
        engines = ["cpu"] if args.cpu_only else ["cpu", "warp"]
        for engine in engines:
            along = glide_distance(path, "along", args.speed, args.seconds, engine)
            across = glide_distance(path, "across", args.speed, args.seconds, engine)
            ratios[engine] = along / max(across, 1e-9)
            print(f"  {engine:4s}  along {along * 100:6.1f} cm | across {across * 100:6.2f} cm"
                  f" | ratio {ratios[engine]:6.2f}x")
        print(f"\n-- yaw resistance (3 rad/s) --\n  turned {yaw_decay(path, 3.0, 1.0):.1f} deg")

        failures = []
        for engine, ratio in ratios.items():
            if not np.isfinite(ratio):
                failures.append(f"{engine} diverged to NaN — check the friction cone")
            elif ratio < args.min_ratio:
                failures.append(
                    f"{engine} ratio {ratio:.2f}x below {args.min_ratio} — are the pairs declared?"
                )
        if len(ratios) > 1 and all(np.isfinite(r) for r in ratios.values()):
            spread = abs(ratios["cpu"] - ratios["warp"]) / max(ratios["cpu"], 1e-9)
            if spread > 0.25:
                failures.append(
                    f"CPU and Warp disagree by {spread * 100:.0f}% — training and the "
                    "viewer would run different physics"
                )
        if failures:
            print("\nFAIL:")
            for f in failures:
                print(f"  - {f}")
            return 1
        print("\nOK")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
