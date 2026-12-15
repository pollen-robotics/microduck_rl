"""Grasp robot: the ground-contact Microduck with a beak an object can enter, plus the graspable object.

MuJoCo collides meshes by their CONVEX HULLS. On the 2026-12 model the head underside is three hulls
(``bottom_head_shell``, ``top_head_shell`` on the head body; the U-shaped ``jaw`` plate + side arms on the jaw body):
the jaw hull and the bottom-shell hull fill the whole mouth cavity, so nothing can get between the lips.
``add_beak_boxes`` replaces the two underside hulls by boxes measured on the meshes (head frame: x = lateral,
y = down, z = back; f = -z = forward, mouth at 0):

- ``head_rear_collision``   f -38.5..42 mm, y -3.2..16.9 mm: the shell under the back of the head;
- ``upper_beak_collision``  f  42..78 mm,   y  1.3..9.2 mm: the upper soft pad and the shell's front rim;
- ``jaw_plate_collision``   f  42..77.7 mm, y  9.4..17.4 mm at mouth 0, on the jaw body: the plate and its soft pad
  (0.2 mm under the upper box at 0 deg, so the daemon's CLOSED = -5 deg squeezes; the lips part ~3 cm at +30 deg).

The real pads are soft TPU with interleaving ridges; the boxes get high friction and condim 4 instead (see
``GRASP_COLLISION`` and the env's elliptic cone: a wedge gripper leaks with MuJoCo's default soft friction).
Sites: ``lip_up`` / ``pad_up`` (head) and ``lip_low`` / ``pad_low`` / ``jaw_tip_bottom`` (jaw); the pad sites sit
0.9 cm inside the lips and the GRASP POINT is their midpoint.

The mouth stays the model's own ``mouth`` servo (policy joint 9, BAM XL330): nothing is added to the articulation.
This is a runtime spec edit, like ``name_servo_collision_geoms``: the generated MJCF files are untouched.
"""

import mujoco
import numpy as np
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from mjlab_microduck.robot.microduck_constants import HOME_FRAME, actuators, get_ground_pick_spec

HEAD_BODY = "bottom_head_shell"
JAW_BODY = "jaw"
_REPLACED_HULLS = ("bottom_head_shell", "jaw")  # collision meshes replaced by the boxes below

# (centre, half-size) in the head frame [m], mouth at 0.
HEAD_REAR_BOX = ((0.0, 0.00685, -0.00175), (0.0459, 0.01005, 0.04025))
UPPER_BEAK_BOX = ((0.0, 0.00525, -0.0600), (0.0459, 0.00395, 0.0180))
JAW_PLATE_BOX = ((0.0, 0.0134, -0.05985), (0.0440, 0.0040, 0.01785))
# Sites in the head frame, mouth at 0 (the jaw ones are attached to the jaw).
HEAD_SITES = {"lip_up": (0.0, 0.0092, -0.0770), "pad_up": (0.0, 0.0092, -0.0680)}
JAW_SITES = {"lip_low": (0.0, 0.0134, -0.0777), "pad_low": (0.0, 0.0094, -0.0680),
             "jaw_tip_bottom": (0.0, 0.0174, -0.0777)}
BEAK_GEOMS = ("head_rear_collision", "upper_beak_collision", "jaw_plate_collision")


def _quat_to_mat(q) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, dtype=float))
    return m.reshape(3, 3)


def add_beak_boxes(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """Replace the head-underside collision hulls by boxes that leave the mouth open (module docstring)."""
    head, jaw = spec.body(HEAD_BODY), spec.body(JAW_BODY)
    for body in (head, jaw):
        for g in list(body.geoms):
            if g.meshname in _REPLACED_HULLS and (g.contype or g.conaffinity):
                spec.delete(g)
    # jaw frame <- head frame (the jaw body is expressed in the head; mouth = 0 is the reference pose)
    R = _quat_to_mat(jaw.quat)
    jaw_pos = np.asarray(jaw.pos, dtype=float)

    def to_jaw(p):
        return R.T @ (np.asarray(p, dtype=float) - jaw_pos)

    box = mujoco.mjtGeom.mjGEOM_BOX
    head.add_geom(name="head_rear_collision", type=box, pos=HEAD_REAR_BOX[0], size=HEAD_REAR_BOX[1], group=3)
    head.add_geom(name="upper_beak_collision", type=box, pos=UPPER_BEAK_BOX[0], size=UPPER_BEAK_BOX[1], group=3)
    jaw_half = np.abs(R.T @ np.asarray(JAW_PLATE_BOX[1]))  # R is a signed axis permutation here
    assert np.allclose(np.sort(jaw_half), np.sort(JAW_PLATE_BOX[1]), atol=1e-6), "jaw frame is not axis-aligned"
    jaw.add_geom(name="jaw_plate_collision", type=box, pos=to_jaw(JAW_PLATE_BOX[0]), size=jaw_half, group=3)
    for name, p in HEAD_SITES.items():
        head.add_site(name=name, pos=p, group=4)
    for name, p in JAW_SITES.items():
        jaw.add_site(name=name, pos=to_jaw(p), group=4)
    return spec


def get_grasp_spec() -> mujoco.MjSpec:
    return add_beak_boxes(get_ground_pick_spec())


# FULL_COLLISION + friction on the beak pads. condim 4: torsional friction keeps a pinched object from spinning
# between two flat pads. Friction 1.5: soft TPU pads (the object's own friction is randomised below it, and MuJoCo
# takes the max of the pair).
GRASP_COLLISION = CollisionCfg(
    geom_names_expr=[".*_collision"],
    condim={
        r"^(left|right)_foot_collision$": 3,
        r"^(upper_beak|jaw_plate)_collision$": 4,
        ".*_collision": 1,
    },
    priority={r"^(left|right)_foot_collision$": 1},
    friction={
        r"^(left|right)_foot_collision$": (1.0,),
        r"^(upper_beak|jaw_plate)_collision$": (1.5, 0.02, 0.0001),
    },
)

MICRODUCK_GRASP_ROBOT_CFG = EntityCfg(
    spec_fn=get_grasp_spec,
    init_state=HOME_FRAME,
    collisions=(GRASP_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=(actuators,),
        soft_joint_pos_limit_factor=0.9,
    ),
)


# ── Graspable object ───────────────────────────────────────────────────────────
# One free box per env; size, mass and friction are randomised per reset by the env (dr.geom_size /
# dr.pseudo_inertia / dr.geom_friction). Nominal: 2.0 x 2.0 x 1.6 cm, 12 g (a die is 1.6 cm, a 2x2 Lego brick
# 1.6 x 1.6 x 1.1 cm, a lying AA battery 1.45 cm high).
OBJECT_HALF = (0.010, 0.010, 0.008)
OBJECT_MASS = 0.012


def get_grasp_object_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="object", pos=[0.15, 0.0, OBJECT_HALF[2]])
    body.add_freejoint(name="object_free")
    body.add_geom(name="object_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(OBJECT_HALF),
                  mass=OBJECT_MASS, rgba=[0.15, 0.45, 0.95, 1.0], condim=4, friction=[1.2, 0.02, 0.0001])
    return spec


GRASP_OBJECT_CFG = EntityCfg(
    spec_fn=get_grasp_object_spec,
    init_state=EntityCfg.InitialStateCfg(pos=(0.15, 0.0, OBJECT_HALF[2])),
)

# ── More shapes (og6, 2026-12-10; long objects v3, 2026-12-14) ───────────────
# One entity per shape; each env grasps ONE of them per episode and the others are parked out of reach
# (mdp.reset_grasp_object). "rest" = index of the geom size that is the resting half-height, "lying" = cylinder /
# capsule on its side, "scale" = per-axis dr.geom_size ranges (of the FIRST geom), "prob" = share of episodes.
# "long" = the object has a long axis the runtime reports as the command's angle (v3 contract, mdp.GraspTargetCommand):
# every long shape is built with that axis along its local y (box) or local z (cylinder / capsule, laid along y by
# the lying rotation), so the angle in the robot heading frame is the object's yaw relative to the robot, wrapped to
# [-pi/2, pi/2). Compact shapes are told 0. "flip" = probability the runtime gets the axis 90 deg wrong
# (near-square footprints). "extra" = extra geoms {name suffix: (type, size, pos (local), mass)}.
#   object       box 2.0 x 2.0 x 1.6 cm, 12 g (the og1-og5 object)                                   compact
#   object_cyl   upright cylinder, 2.2 cm across, 1.8 cm tall, 10 g (bottle cap, stack of coins)      compact
#   object_ball  sphere, 2.2 cm, 8 g                                                                  compact
#   object_roll  cylinder on its side, 1.6 cm across, 4.4 cm long, 18 g (AA battery, marker)          long
#   object_bar   bar 1.2 x 6.0 x 1.2 cm, 10 g (pen piece, stick)                                     long
#   object_pen   capsule on its side, 0.8-1.2 cm across, 11-16 cm long, 8 g (criterium / ballpoint pen)  long
#   object_marker cylinder on its side, 1.2-1.8 cm across, 10-15 cm long, 14 g (whiteboard pen)       long
#   object_screwdriver  handle cylinder 2.0-3.0 cm across x 9 cm + coaxial shaft 0.6 cm x 8 cm, 37 g:
#                the body origin is the CENTRE OF THE BOUNDING BOX (what the detector reports), which lies on the
#                handle 0.5 cm from its shaft end; the shaft rests ~1 cm above the floor (real ones tilt)  long
#   object_servo box 3.4 x 2.6 x 2.0 cm (an XL330 lying on its largest face), 18 g                  long, flip 0.25
#   object_wheel cylinder on its side, 2.4 cm across, 2.2 cm long, 15 g (roller wheel)              long, flip 0.5
# Shares: compact 25%, long 75%. (og_v3b raised compact to 38%: the warp sim's compact dip closed, but the CPU rehearsal
# of the box went from 40/40 held to 19/40 with 21 falls, so v3c went back to this mix.)
_B, _C, _S, _K = (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_SPHERE,
                  mujoco.mjtGeom.mjGEOM_CAPSULE)
SCREWDRIVER_HANDLE = (0.0125, 0.045)       # radius, half-length [m]
SCREWDRIVER_SHAFT = (0.003, 0.040)
GRASP_OBJECTS = {
    "object": dict(type=_B, size=OBJECT_HALF, mass=OBJECT_MASS, rest=2, lying=False, prob=0.12, long=False,
                   scale={0: (0.7, 1.3), 1: (0.7, 1.3), 2: (0.6, 1.3)}),
    "object_cyl": dict(type=_C, size=(0.011, 0.009, 0.0), mass=0.010, rest=1, lying=False, prob=0.08, long=False,
                       scale={0: (0.7, 1.3), 1: (0.6, 1.3)}),
    "object_ball": dict(type=_S, size=(0.011, 0.0, 0.0), mass=0.008, rest=0, lying=False, prob=0.05, long=False,
                        scale={0: (0.7, 1.3)}),
    "object_roll": dict(type=_C, size=(0.008, 0.022, 0.0), mass=0.018, rest=0, lying=True, prob=0.08, long=True,
                        flip=0.05, scale={0: (0.7, 1.3), 1: (0.6, 1.3)}),
    "object_bar": dict(type=_B, size=(0.006, 0.030, 0.006), mass=0.010, rest=2, lying=False, prob=0.07, long=True,
                       flip=0.02, scale={0: (0.7, 1.4), 1: (0.6, 1.2), 2: (0.7, 1.4)}),
    "object_pen": dict(type=_K, size=(0.005, 0.0625, 0.0), mass=0.008, rest=0, lying=True, prob=0.13, long=True,
                       flip=0.02, scale={0: (0.8, 1.2), 1: (0.8, 1.2)}),
    "object_marker": dict(type=_C, size=(0.0075, 0.0625, 0.0), mass=0.014, rest=0, lying=True, prob=0.13, long=True,
                          flip=0.02, scale={0: (0.8, 1.2), 1: (0.8, 1.2)}),
    "object_screwdriver": dict(type=_C, size=(SCREWDRIVER_HANDLE[0], SCREWDRIVER_HANDLE[1], 0.0), mass=0.022,
                               rest=0, lying=True, prob=0.12, long=True, flip=0.02, scale={0: (0.8, 1.2)},
                               pos=(0.0, 0.0, -SCREWDRIVER_SHAFT[1]),
                               extra={"shaft": (_C, SCREWDRIVER_SHAFT, (0.0, 0.0, SCREWDRIVER_HANDLE[1]), 0.015)}),
    "object_servo": dict(type=_B, size=(0.013, 0.017, 0.010), mass=0.018, rest=2, lying=False, prob=0.11, long=True,
                         flip=0.25, scale={0: (0.95, 1.05), 1: (0.95, 1.05), 2: (0.95, 1.05)}),
    "object_wheel": dict(type=_C, size=(0.012, 0.011, 0.0), mass=0.015, rest=0, lying=True, prob=0.11, long=True,
                         flip=0.5, scale={0: (0.8, 1.2), 1: (0.8, 1.2)}),
}
_OBJECT_RGBA = {"object": [0.15, 0.45, 0.95, 1.0], "object_cyl": [0.95, 0.55, 0.15, 1.0],
                "object_roll": [0.2, 0.75, 0.35, 1.0], "object_ball": [0.9, 0.25, 0.3, 1.0],
                "object_bar": [0.65, 0.4, 0.9, 1.0], "object_pen": [0.1, 0.1, 0.1, 1.0],
                "object_marker": [0.95, 0.95, 0.95, 1.0], "object_screwdriver": [0.85, 0.15, 0.1, 1.0],
                "object_servo": [0.12, 0.12, 0.14, 1.0], "object_wheel": [0.95, 0.8, 0.1, 1.0]}
# Where the shapes an env does not use are parked (heading frame [m]): HIGH IN THE AIR, spread out. They free-fall
# 177 m over a 6 s episode and never touch anything: with ten shapes resting on the floor the contacts made the
# collection 4x slower (v3 smoke test, 2026-12-14).
PARK_X0, PARK_DX, PARK_Y, PARK_Z = 0.6, 0.2, 0.6, 250.0


def _geom_size(gtype, size) -> list:
    return list(size) if gtype == _B else [v for v in size if v > 0]


def object_footprint(name: str, size) -> tuple:
    """(half-length along the long axis, half-width) on the floor of shape ``name`` given its first geom's MuJoCo
    size (per env after DR). Compact shapes: their largest horizontal half-extent both ways."""
    o = GRASP_OBJECTS[name]
    t = o["type"]
    if t == _B:
        hl, hw = size[1], size[0]
    elif t == _S:
        return size[0], size[0]
    elif o["lying"]:
        hl, hw = size[1] + (size[0] if t == _K else 0.0), size[0]
        if "extra" in o:   # screwdriver: the bounding box runs from the handle end to the shaft tip
            hl = size[1] + o["extra"]["shaft"][1][1]
    else:
        hl = hw = size[0]
    return hl, hw


def get_grasp_shape_spec(name: str) -> mujoco.MjSpec:
    """The free body ``name`` with its geom ``<name>_geom`` (for "object": the og1-og5 box, same names) and its
    extra geoms ``<name>_<suffix>``."""
    o = GRASP_OBJECTS[name]
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name=name, pos=[PARK_X0 + PARK_DX * list(GRASP_OBJECTS).index(name), PARK_Y, PARK_Z])
    body.add_freejoint(name=f"{name}_free")
    body.add_geom(name=f"{name}_geom", type=o["type"], size=_geom_size(o["type"], o["size"]), mass=o["mass"],
                  pos=list(o.get("pos", (0.0, 0.0, 0.0))), rgba=_OBJECT_RGBA[name],
                  condim=4, friction=[1.2, 0.02, 0.0001])
    for suffix, (gtype, size, pos, mass) in o.get("extra", {}).items():
        body.add_geom(name=f"{name}_{suffix}", type=gtype, size=_geom_size(gtype, size), mass=mass, pos=list(pos),
                      rgba=[0.75, 0.75, 0.78, 1.0], condim=4, friction=[1.2, 0.02, 0.0001])
    return spec


def grasp_object_cfgs() -> dict:
    """{entity name: EntityCfg} for every shape."""
    import functools

    return {n: EntityCfg(spec_fn=functools.partial(get_grasp_shape_spec, n),
                         init_state=EntityCfg.InitialStateCfg(pos=(PARK_X0 + PARK_DX * k, PARK_Y, PARK_Z)))
            for k, n in enumerate(GRASP_OBJECTS)}
