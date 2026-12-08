"""Joint and observation layout of the microduck policy family — the one place
that knows indices.

Since the 2026-12 model (final production CAD) the mouth is a real actuated
joint and part of the policies:

    servo joints (15, actuator order = policy action order):
        0-4   left leg   (hip_yaw, hip_roll, hip_pitch, knee, ankle)
        5-8   neck/head  (neck_pitch, head_pitch, head_yaw, head_roll)
        9     mouth
        10-14 right leg  (hip_yaw, hip_roll, hip_pitch, knee, ankle)

    actor observation (65):
        [0:3]   base angular velocity        [3:6]   projected gravity
        [6:21]  joint pos rel. HOME (15)      [21:36] joint velocity (15)
        [36:51] last action (15)
        [51:54] twist command                 [54:58] head pose command (4)
        [58:64] body pose command (6)         [64]    mouth command (1)

    i.e. the legacy 61-D layout with the mouth inserted at index 9 of every
    joint block and the mouth command appended. Legacy (pre-2026-12) policies
    are 61-D obs -> 14 actions (no mouth); LEGACY_* below describe them, and
    legacy_ckpt.py extends their checkpoints to this layout.

Never write a raw joint or obs index anywhere else: import it from here. The
envs check at startup that the model's servo joints are JOINT_NAMES in this
order (mdp._servo_joint_ids), so a layout change fails loudly.
"""

from __future__ import annotations

LEFT_LEG_NAMES = ("left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle")
NECK_NAMES = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")
MOUTH_NAME = "mouth"
RIGHT_LEG_NAMES = ("right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle")

JOINT_NAMES: tuple[str, ...] = LEFT_LEG_NAMES + NECK_NAMES + (MOUTH_NAME,) + RIGHT_LEG_NAMES
N_JOINTS = len(JOINT_NAMES)  # 15
_IDX = {n: i for i, n in enumerate(JOINT_NAMES)}

LEFT_LEG = tuple(_IDX[n] for n in LEFT_LEG_NAMES)    # (0..4)
NECK = tuple(_IDX[n] for n in NECK_NAMES)            # (5..8)
MOUTH = _IDX[MOUTH_NAME]                             # 9
RIGHT_LEG = tuple(_IDX[n] for n in RIGHT_LEG_NAMES)  # (10..14)
LEGS = LEFT_LEG + RIGHT_LEG
NON_MOUTH = tuple(i for i in range(N_JOINTS) if i != MOUTH)

# Mouth travel [rad], as the daemon drives it (duck-control model.rs): closed
# -5 deg, fully open +30 deg; HOME (the joint's reference position) 0. The
# daemon's IDLE mouth command is CLOSED, not HOME: -5 deg squeezes what it holds.
MOUTH_CLOSED = -0.0872664626
MOUTH_OPEN = 0.5235987756
MOUTH_HOME = 0.0

# The layout's name, written into every exported ONNX (metadata `layout`). The daemon refuses a
# network whose name is not the one it knows for that shape (and judges an untagged one by its
# width). Give the layout a NEW name whenever the meaning of an input or output changes at the
# same width (joint order, mouth range or home, a zero-padded slot put to use).
LAYOUT_NAME = "mouth-v1"

# Who writes the mouth servo on the robot, written into every exported ONNX (metadata `mouth`) and
# mirrored in the manifest. The layout above says the network OBSERVES the mouth and has an action
# for it; this says whether the robot USES that action. "robot" (the daemon's default, and every
# export before 2026-12-08): the daemon writes the mouth target to the servo itself, on the sound,
# and discards action 9 — the network still sees the command, and its last action for the mouth
# is fed back as that target. "policy": action 9 drives the servo. Opt in only for a policy
# trained and checked to own the beak; tracking it ourselves lagged the quacks and flapped while
# walking. The daemon (duck_control `MouthOwner`) refuses any other value, and "policy" on a
# legacy 61 -> 14 network, which has no mouth action.
MOUTH_OWNER_KEY = "mouth"
MOUTH_OWNERS = ("robot", "policy")
DEFAULT_MOUTH_OWNER = "robot"

def by_name(table: dict[str, float]) -> dict[int, float]:
    """A per-joint table keyed by joint NAME -> keyed by servo index. Write joint tables by name:
    raw indices silently shifted the right leg when the mouth joined the layout (2026-12)."""
    return {_IDX[name]: value for name, value in table.items()}


# Command block, in obs order.
COMMAND_DIMS = (("twist", 3), ("head_pose", 4), ("body_pose", 6), ("mouth", 1))


def _obs_slices(n_joints: int, commands: tuple[tuple[str, int], ...]) -> dict[str, tuple[int, int]]:
    out, i = {}, 0
    for name, dim in (("ang_vel", 3), ("gravity", 3), ("joint_pos", n_joints), ("joint_vel", n_joints),
                      ("last_action", n_joints)) + commands:
        out[name] = (i, i + dim)
        i += dim
    out["_len"] = (0, i)
    return out


OBS = _obs_slices(N_JOINTS, COMMAND_DIMS)
OBS_LEN = OBS["_len"][1]  # 65
ACTION_LEN = N_JOINTS     # 15
JOINT_BLOCKS = (OBS["joint_pos"][0], OBS["last_action"][1])  # (6, 51): joint pos / vel / last action

# Legacy family (61 -> 14, no mouth joint, no mouth command).
LEGACY_JOINT_NAMES = LEFT_LEG_NAMES + NECK_NAMES + RIGHT_LEG_NAMES
LEGACY_OBS = _obs_slices(len(LEGACY_JOINT_NAMES), COMMAND_DIMS[:3])
LEGACY_OBS_LEN = LEGACY_OBS["_len"][1]  # 61
LEGACY_ACTION_LEN = len(LEGACY_JOINT_NAMES)  # 14


def legacy_action_index() -> list[int]:
    """New action index of each legacy action (legacy action k -> new index)."""
    return [_IDX[n] for n in LEGACY_JOINT_NAMES]


def legacy_obs_index() -> list[int]:
    """New actor-obs index of each legacy actor-obs column (61 entries)."""
    out: list[int] = []
    for name, (lo, hi) in LEGACY_OBS.items():
        if name == "_len":
            continue
        new_lo = OBS[name][0]
        if name in ("joint_pos", "joint_vel", "last_action"):
            out += [new_lo + j for j in legacy_action_index()]
        else:
            out += list(range(new_lo, new_lo + (hi - lo)))
    assert len(out) == LEGACY_OBS_LEN and len(set(out)) == LEGACY_OBS_LEN
    return out


assert JOINT_NAMES[MOUTH] == "mouth" and OBS_LEN == 65 and LEGACY_OBS_LEN == 61
