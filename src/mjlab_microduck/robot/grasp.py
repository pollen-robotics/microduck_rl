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

# ── More shapes (og6, 2026-12-10) ──────────────────────────────────────────────
# One entity per shape; each env grasps ONE of them per episode and the others are parked out of reach
# (mdp.reset_grasp_object). "rest" = index of the geom size that is the resting half-height, "lying" = cylinder on
# its side, "scale" = per-axis dr.geom_size ranges, "prob" = share of episodes.
#   object       box 2.0 x 2.0 x 1.6 cm, 12 g (the og1-og5 object)
#   object_cyl   upright cylinder, 2.2 cm across, 1.8 cm tall, 10 g (bottle cap, stack of coins)
#   object_roll  cylinder on its side, 1.6 cm across, 4.4 cm long, 18 g (AA battery, marker): it rolls
#   object_ball  sphere, 2.2 cm, 8 g
#   object_bar   bar 1.2 x 6.0 x 1.2 cm, 10 g (pen piece, stick): random yaw puts it along or across the beak
_B, _C, _S = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_SPHERE
GRASP_OBJECTS = {
    "object": dict(type=_B, size=OBJECT_HALF, mass=OBJECT_MASS, rest=2, lying=False, prob=0.3,
                   scale={0: (0.7, 1.3), 1: (0.7, 1.3), 2: (0.6, 1.3)}),
    "object_cyl": dict(type=_C, size=(0.011, 0.009, 0.0), mass=0.010, rest=1, lying=False, prob=0.2,
                       scale={0: (0.7, 1.3), 1: (0.6, 1.3)}),
    "object_roll": dict(type=_C, size=(0.008, 0.022, 0.0), mass=0.018, rest=0, lying=True, prob=0.2,
                        scale={0: (0.7, 1.3), 1: (0.6, 1.3)}),
    "object_ball": dict(type=_S, size=(0.011, 0.0, 0.0), mass=0.008, rest=0, lying=False, prob=0.15,
                        scale={0: (0.7, 1.3)}),
    "object_bar": dict(type=_B, size=(0.006, 0.030, 0.006), mass=0.010, rest=2, lying=False, prob=0.15,
                       scale={0: (0.7, 1.4), 1: (0.6, 1.2), 2: (0.7, 1.4)}),
}
_OBJECT_RGBA = {"object": [0.15, 0.45, 0.95, 1.0], "object_cyl": [0.95, 0.55, 0.15, 1.0],
                "object_roll": [0.2, 0.75, 0.35, 1.0], "object_ball": [0.9, 0.25, 0.3, 1.0],
                "object_bar": [0.65, 0.4, 0.9, 1.0]}


def get_grasp_shape_spec(name: str) -> mujoco.MjSpec:
    """The free body ``name`` with one geom ``<name>_geom`` (for "object": the og1-og5 box, same names)."""
    o = GRASP_OBJECTS[name]
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name=name, pos=[0.6, 0.6, 0.02])
    body.add_freejoint(name=f"{name}_free")
    size = [v for v in o["size"] if v > 0] if o["type"] != _B else list(o["size"])
    body.add_geom(name=f"{name}_geom", type=o["type"], size=size, mass=o["mass"], rgba=_OBJECT_RGBA[name],
                  condim=4, friction=[1.2, 0.02, 0.0001])
    return spec


def grasp_object_cfgs() -> dict:
    """{entity name: EntityCfg} for every shape."""
    import functools

    return {n: EntityCfg(spec_fn=functools.partial(get_grasp_shape_spec, n),
                         init_state=EntityCfg.InitialStateCfg(pos=(0.6 + 0.12 * k, 0.6, 0.02)))
            for k, n in enumerate(GRASP_OBJECTS)}
