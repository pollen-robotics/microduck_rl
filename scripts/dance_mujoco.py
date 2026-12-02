"""Run an exported Microduck policy in plain CPU MuJoCo — works on Windows.

    uv run scripts/dance_mujoco.py                                  # breakdance, viewer
    uv run scripts/dance_mujoco.py --mode crazy --policy exports/crazy.onnx
    uv run scripts/dance_mujoco.py --mode athlete --policy exports/athlete.onnx
    uv run scripts/dance_mujoco.py --headless 20                    # no window, print stats

No mjlab / GPU: the ONNX (normalizer baked in by scripts/export.py) runs in
onnxruntime, the robot runs on the same BAM M6 XL330 actuators as training
(reused from scripts/infer_policy.py), at 50 Hz with 4 x 5 ms physics substeps.

The policy only ever sees the 61D obs, so the "dance" is whatever we write into
the 13D command block. --mode dance ports DanceDirectorCommand (mdp.py) to numpy
at full amplitude; --mode crazy re-creates the Crazy task's random commands.

Viewer keys (focus the MuJoCo window): R = reset robot; dance/crazy: N = next
move now; athlete: arrows = speed/turn (manual), J = hop, 0 = stop, A = auto demo.
The robot auto-resets after lying tilted > 60 deg for 1 s.
"""

import argparse
import math
import os
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from infer_policy import (  # noqa: E402
    BAM_VIN_MIN,
    DEFAULT_POSE,
    load_bam_model,
    load_mujoco_with_bam,
)

# The model every one of these policies trained on (feet-only collisions).
SCENE_XML = "src/mjlab_microduck/robot/microduck/scene_walk.xml"

CONTROL_DT = 0.02
DECIMATION = 4
SPAWN_Z = 0.125

# --- DanceDirectorCommand (mdp.py) in numpy, at the final amp_scale = 1.0 ---
DANCE_MOVES = ("bounce", "sway", "rock", "headbang", "spin", "shuffle", "wiggle", "freeze")
MOVE_WEIGHTS = np.array((1.0, 1.0, 1.0, 1.2, 1.6, 1.0, 1.0, 0.8))  # breakdance cfg
MOVE_FREQ_HZ = ((0.8, 1.6), (0.5, 1.2), (0.5, 1.2), (1.5, 2.5),
                (0.5, 1.0), (0.4, 0.8), (0.5, 1.0), (0.0, 0.0))
MOVE_SWITCH_S = (1.5, 3.5)
HEAD_CAPS = np.array((1.10, 1.10, 1.40, 0.31))
BOUNCE_DEPTH, SWAY_ROLL, ROCK_PITCH, HEADBANG = 0.025, 0.15, 0.12, 0.8
SPIN_RATE, SHUFFLE_VY, WIGGLE_WZ = 1.5, 0.25, 1.2
FREEZE_Z, FREEZE_TILT, FREEZE_HEAD_FRAC = 0.025, 0.12, 0.6


class DanceDirector:
    def __init__(self, rng, amp_scale=1.0):
        self.rng = rng
        self.scale = amp_scale
        self.resample()

    def resample(self, move=None):
        r = self.rng
        self.move = move if move is not None else int(r.choice(len(DANCE_MOVES), p=MOVE_WEIGHTS / MOVE_WEIGHTS.sum()))
        lo, hi = MOVE_FREQ_HZ[self.move]
        self.freq = lo + (hi - lo) * r.random()
        self.amp = r.uniform(0.5, 1.0)
        self.sign = -1.0 if r.random() < 0.5 else 1.0
        fb = r.random(3)
        self.freeze_body = np.array([-FREEZE_Z * fb[0], *(FREEZE_TILT * (2 * fb[1:] - 1))])
        self.freeze_head = (2 * r.random(4) - 1) * HEAD_CAPS * FREEZE_HEAD_FRAC
        ab = 2 * r.random(3) - 1
        self.alive = ab * np.array([0.005, 0.005, 0.05])
        self.t = 0.0
        self.time_left = r.uniform(*MOVE_SWITCH_S)

    @property
    def label(self):
        return DANCE_MOVES[self.move]

    def step(self, dt):
        """Advance time, maybe switch move; return the 13D command."""
        self.time_left -= dt
        if self.time_left <= 0:
            self.resample()
            print(f"  move -> {self.label}")
        else:
            self.t += dt
        return self.command()

    def command(self):
        name = self.label
        A = self.amp * self.scale
        ph = 2 * math.pi * self.freq * self.t
        s, dip = math.sin(ph), 0.5 * (1 - math.cos(ph))
        m = lambda k: 1.0 if name == k else 0.0  # noqa: E731
        out = np.zeros(13)
        out[1] = m("shuffle") * SHUFFLE_VY * A * s
        out[2] = m("spin") * self.sign * SPIN_RATE * A + m("wiggle") * WIGGLE_WZ * A * s
        out[3] = m("bounce") * 0.25 * A * s + m("headbang") * HEADBANG * A * s
        out[4] = m("headbang") * 0.7 * HEADBANG * A * s - m("rock") * 0.3 * A * s
        out[5] = m("spin") * 0.4 * A * s - m("wiggle") * 0.5 * A * s
        out[6] = -m("sway") * 0.2 * A * s
        out[3:7] += m("freeze") * self.freeze_head * self.scale
        out[9] = -(m("bounce") * BOUNCE_DEPTH + m("headbang") * 0.3 * BOUNCE_DEPTH) * A * dip
        out[10] = m("sway") * SWAY_ROLL * A * s
        out[11] = m("rock") * ROCK_PITCH * A * s
        out[9:12] += m("freeze") * self.freeze_body * self.scale
        out[7], out[8], out[12] = self.alive
        out[3:7] = np.clip(out[3:7], -HEAD_CAPS, HEAD_CAPS)
        return out.astype(np.float32)


class CrazyDirector:
    """Crazy task commands: random twist every 0.8-2 s, random head every 0.3-0.8 s."""

    def __init__(self, rng):
        self.rng = rng
        self.cmd = np.zeros(13, dtype=np.float32)
        self.twist_left = self.head_left = 0.0
        self.label = "crazy"

    def resample(self, move=None):
        self.twist_left = self.head_left = 0.0

    def step(self, dt):
        r = self.rng
        self.twist_left -= dt
        self.head_left -= dt
        if self.twist_left <= 0:
            if r.random() < 0.3:  # turn-in-place bucket
                self.cmd[0:3] = (0.0, 0.0, r.uniform(-2.0, 2.0))
            else:
                self.cmd[0:3] = (r.uniform(-0.5, 0.5), r.uniform(-0.4, 0.4), r.uniform(-2.0, 2.0))
            self.twist_left = r.uniform(0.8, 2.0)
            print(f"  twist -> vx={self.cmd[0]:+.2f} vy={self.cmd[1]:+.2f} wz={self.cmd[2]:+.2f}")
        if self.head_left <= 0:
            self.cmd[3:7] = (2 * r.random(4) - 1) * HEAD_CAPS
            self.head_left = r.uniform(0.3, 0.8)
        return self.cmd.copy()


HOP_FLAG, HOP_WINDOW_S = 0.03, 0.8  # body_pose z slot (cmd index 9), as in HopCommand
# Auto demo: (seconds, vx, wz, label); "hop" rows press the hop button.
ATHLETE_SHOW = (
    (3.0, 0.2, 0.0, "walk"), (3.0, 0.45, 0.0, "jog"), (4.0, 0.7, 0.0, "RUN"),
    (1.5, 0.0, 0.0, "stop"), (HOP_WINDOW_S, 0.0, 0.0, "hop"), (1.5, 0.0, 0.0, "stop"),
    (HOP_WINDOW_S, 0.0, 0.0, "hop"), (1.5, 0.0, 0.0, "stop"),
    (3.0, 0.3, 0.8, "walk + turn"), (2.0, -0.2, 0.0, "back up"),
)


class AthleteDirector:
    """Walk / run / hop. Auto demo by default; arrow keys take over (manual),
    J = hop, 0 = stop, A = back to the auto demo."""

    def __init__(self, rng):
        self.vx = self.wz = 0.0
        self.hop_left = 0.0
        self.manual = False
        self.i, self.left = -1, 0.0
        self.label = "athlete"

    def resample(self, move=None):
        self.hop_left, self.i, self.left = 0.0, -1, 0.0

    def key(self, k):
        if k in ("up", "down", "left", "right", "0"):
            self.manual = True
        if k == "up":
            self.vx = min(self.vx + 0.1, 0.7)
        elif k == "down":
            self.vx = max(self.vx - 0.1, -0.2)
        elif k == "left":
            self.wz = min(self.wz + 0.25, 1.0)
        elif k == "right":
            self.wz = max(self.wz - 0.25, -1.0)
        elif k == "0":
            self.vx = self.wz = 0.0
        elif k == "J":
            self.hop()
        elif k == "A":
            self.manual = False
            self.resample()
        print(f"  {'manual' if self.manual else 'auto'}: vx={self.vx:+.1f} m/s  wz={self.wz:+.2f} rad/s")

    def hop(self):
        self.hop_left = HOP_WINDOW_S
        print("  HOP!")

    def step(self, dt):
        if not self.manual:
            self.left -= dt
            if self.left <= 0:
                self.i = (self.i + 1) % len(ATHLETE_SHOW)
                self.left, self.vx, self.wz, name = ATHLETE_SHOW[self.i]
                if name == "hop":
                    self.hop()
                else:
                    print(f"  {name}: vx={self.vx:+.2f} wz={self.wz:+.2f}")
        self.hop_left = max(0.0, self.hop_left - dt)
        cmd = np.zeros(13, dtype=np.float32)
        if self.hop_left > 0:
            cmd[9] = HOP_FLAG          # twist stays zero while hopping
        else:
            cmd[0], cmd[2] = self.vx, self.wz
        return cmd


def quat_rotate_inverse(q, v):
    w, xyz = q[0], q[1:4]
    t = 2 * np.cross(xyz, v)
    return v - w * t + np.cross(xyz, t)


class Runner:
    def __init__(self, args):
        bam_model = load_bam_model(200.0, args.vin, 0.0)
        self.model, self.data, self.bam, _ = load_mujoco_with_bam(
            SCENE_XML, bam_model, 0.005, args.vin_drop_gain or None, BAM_VIN_MIN)
        m = self.model
        assert m.nu == 14, f"expected 14 actuators, got {m.nu}"
        self.qpos_idx = [int(m.jnt_qposadr[m.actuator_trnid[i, 0]]) for i in range(m.nu)]
        self.qvel_idx = [int(m.jnt_dofadr[m.actuator_trnid[i, 0]]) for i in range(m.nu)]
        fj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")
        self.root_q = int(m.jnt_qposadr[fj])
        self.root_v = int(m.jnt_dofadr[fj])

        self.sess = ort.InferenceSession(args.policy, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.in_name, self.out_name = inp.name, self.sess.get_outputs()[0].name
        assert inp.shape[-1] == 61, f"policy expects {inp.shape[-1]}D obs, this runner builds 61D"

        rng = np.random.default_rng(args.seed)
        self.director = {"dance": DanceDirector, "crazy": CrazyDirector,
                         "athlete": AthleteDirector}[args.mode](rng)
        self.reset()

    def reset(self):
        d = self.data
        mujoco.mj_resetData(self.model, d)
        d.qpos[self.root_q:self.root_q + 3] = (0.0, 0.0, SPAWN_Z)
        d.qpos[self.root_q + 3:self.root_q + 7] = (1, 0, 0, 0)
        d.qpos[self.qpos_idx] = DEFAULT_POSE
        self.bam.reset(d.qpos)
        self.bam.q_target[:] = DEFAULT_POSE
        mujoco.mj_forward(self.model, d)
        self.last_action = np.zeros(14, dtype=np.float32)
        self.prev_joint_vel = np.zeros(14, dtype=np.float32)
        self.cmd = np.zeros(13, dtype=np.float32)
        self.fallen_s = 0.0
        self.director.resample()
        print(f"[reset] first move: {self.director.label}")

    def gravity_b(self):
        q = self.data.qpos[self.root_q + 3:self.root_q + 7]
        return quat_rotate_inverse(q, np.array([0.0, 0.0, -1.0])).astype(np.float32)

    def obs(self):
        d = self.data
        joint_vel = d.qvel[self.qvel_idx].astype(np.float32)
        o = np.concatenate([
            d.qvel[self.root_v + 3:self.root_v + 6],      # trunk ang vel, body frame
            self.gravity_b(),
            d.qpos[self.qpos_idx] - DEFAULT_POSE,
            self.prev_joint_vel,                          # 1-step lag, as in training
            self.last_action,
            self.cmd,
        ]).astype(np.float32)
        self.prev_joint_vel = joint_vel
        return o

    def control_step(self):
        self.cmd = self.director.step(CONTROL_DT)
        action = self.sess.run([self.out_name], {self.in_name: self.obs()[None]})[0][0]
        self.last_action = action.astype(np.float32)
        self.bam.q_target[:] = DEFAULT_POSE + self.last_action
        for _ in range(DECIMATION):
            self.bam.update()
            mujoco.mj_step(self.model, self.data)
        # auto-reset when lying down
        if self.gravity_b()[2] > -0.5:
            self.fallen_s += CONTROL_DT
            if self.fallen_s > 1.0:
                print("[fell] resetting")
                self.reset()
                return True
        else:
            self.fallen_s = 0.0
        return False

    def trunk(self):
        q = self.data.qpos
        return q[self.root_q + 2], self.data.qvel[self.root_v + 5]


def run_headless(r, seconds):
    steps = int(seconds / CONTROL_DT)
    falls, zs, yaw_err = 0, [], []
    speed = {}  # commanded vx -> achieved body-frame vx samples
    hop_vz = []
    for _ in range(steps):
        falls += r.control_step()
        z, wz = r.trunk()
        zs.append(z)
        yaw_err.append(abs(wz - r.cmd[2]))
        q = r.data.qpos[r.root_q + 3:r.root_q + 7]
        v_b = quat_rotate_inverse(q, r.data.qvel[r.root_v:r.root_v + 3])
        if r.cmd[9] > 0.02:
            hop_vz.append(r.data.qvel[r.root_v + 2])
        elif abs(r.cmd[0]) > 0.05:
            speed.setdefault(round(float(r.cmd[0]), 2), []).append(v_b[0])
    print(f"\n{seconds:.0f} s simulated: falls={falls}  trunk z mean={np.mean(zs):.3f} m "
          f"min={np.min(zs):.3f} max={np.max(zs):.3f}  |yaw-rate err| mean={np.mean(yaw_err):.2f} rad/s")
    for cmd_vx in sorted(speed):
        if len(speed[cmd_vx]) > 50:  # skip the first second of each segment
            print(f"  vx cmd {cmd_vx:+.2f} -> achieved {np.mean(speed[cmd_vx][50:]):+.2f} m/s")
    if hop_vz:
        print(f"  hop: peak upward trunk speed {max(hop_vz):.2f} m/s")


_ARROWS = {265: "up", 264: "down", 263: "left", 262: "right"}


def run_viewer(r):
    keys = []

    def on_key(code):
        keys.append(_ARROWS.get(code) or (chr(code) if 32 <= code < 127 else ""))

    with mujoco.viewer.launch_passive(r.model, r.data, key_callback=on_key) as v:
        v.cam.distance, v.cam.elevation = 0.8, -15
        while v.is_running():
            t0 = time.time()
            for k in keys:
                if k == "R":
                    r.reset()
                elif hasattr(r.director, "key"):
                    r.director.key(k)
                elif k == "N":
                    r.director.resample()
                    print(f"  move -> {r.director.label}")
            keys.clear()
            r.control_step()
            v.cam.lookat[:] = r.data.qpos[r.root_q:r.root_q + 3]
            v.sync()
            time.sleep(max(0.0, CONTROL_DT - (time.time() - t0)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", default="exports/breakdance.onnx")
    p.add_argument("--mode", choices=("dance", "crazy", "athlete"), default="dance")
    p.add_argument("--headless", type=float, default=0.0, metavar="SECONDS",
                   help="simulate without a window and print stats")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--vin", type=float, default=7.4, help="battery voltage (training DR 6.5-8.2)")
    p.add_argument("--vin-drop-gain", type=float, default=0.1)
    args = p.parse_args()
    r = Runner(args)
    if args.headless > 0:
        run_headless(r, args.headless)
    else:
        run_viewer(r)


if __name__ == "__main__":
    main()
