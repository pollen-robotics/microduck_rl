"""Object grasp: the box beak model and the env cfg invariants. CPU only, no simulation."""

import mujoco
import numpy as np
import pytest

import mjlab_microduck.tasks  # noqa: F401  (registers tasks)
from mjlab.tasks.registry import load_env_cfg
from mjlab_microduck import layout
from mjlab_microduck.robot import grasp
from mjlab_microduck.robot.microduck_constants import get_ground_pick_spec
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks import microduck_object_grasp_env_cfg as og

TASK = "Mjlab-ObjectGrasp-Flat-MicroDuck"


@pytest.fixture(scope="module")
def model():
    return grasp.get_grasp_spec().compile()


def _site(m, d, name):
    return d.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, name)]


def _set_mouth(m, d, q):
    mujoco.mj_resetData(m, d)
    d.qpos[3] = 1.0
    d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "mouth")]] = q
    mujoco.mj_forward(m, d)


def test_servo_joints_and_physics_are_the_ground_pick_model(model):
    base = get_ground_pick_spec().compile()
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(model.njnt)]
    assert tuple(n for n in names if n != "trunk_base_freejoint") == layout.JOINT_NAMES
    # only collision geoms changed: masses, inertias and joints are untouched
    assert np.allclose(model.body_mass, base.body_mass) and np.allclose(model.body_inertia, base.body_inertia)
    assert np.allclose(model.jnt_range, base.jnt_range) and np.allclose(model.jnt_axis, base.jnt_axis)


def test_underside_hulls_are_replaced_by_boxes(model):
    head = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, grasp.HEAD_BODY)
    jaw = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, grasp.JAW_BODY)
    for g in range(model.ngeom):
        if model.geom_bodyid[g] in (head, jaw) and (model.geom_contype[g] or model.geom_conaffinity[g]):
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                assert model.mesh(model.geom_dataid[g]).name not in ("bottom_head_shell", "jaw")
    for name in grasp.BEAK_GEOMS:
        g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        assert g >= 0 and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
        assert model.geom_contype[g] or model.geom_conaffinity[g]
    assert model.geom_bodyid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "jaw_plate_collision")] == jaw


def test_the_mouth_opens_and_closes_on_the_pads(model):
    d = mujoco.MjData(model)
    _set_mouth(model, d, layout.MOUTH_OPEN)
    gap_open = np.linalg.norm(_site(model, d, "lip_up") - _site(model, d, "lip_low"))
    pad_open = np.linalg.norm(_site(model, d, "pad_up") - _site(model, d, "pad_low"))
    assert gap_open > 0.028 and pad_open > 0.022          # a 2 cm object fits between the pads
    _set_mouth(model, d, 0.0)
    assert np.linalg.norm(_site(model, d, "pad_up") - _site(model, d, "pad_low")) < 0.001   # pads meet at 0
    # the two beak boxes are 0.2 mm apart at 0, so CLOSED (-5 deg) squeezes
    up = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "upper_beak_collision")
    lo = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "jaw_plate_collision")
    dist = mujoco.mj_geomDistance(model, d, up, lo, 0.01, None)
    assert 0.0 < dist < 0.0005
    _set_mouth(model, d, layout.MOUTH_CLOSED)
    assert mujoco.mj_geomDistance(model, d, up, lo, 0.01, None) < 0.0


def test_a_block_between_the_open_pads_touches_nothing(model):
    """The reason for the boxes: with the mesh hulls a block between the lips is inside the jaw's hull."""
    spec = grasp.get_grasp_spec()
    spec.attach(grasp.get_grasp_object_spec(), prefix="", frame=spec.worldbody.add_frame())
    m = spec.compile()
    d = mujoco.MjData(m)
    _set_mouth(m, d, layout.MOUTH_OPEN)
    ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "object")
    adr = m.jnt_qposadr[m.body_jntadr[ob]]
    head = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, grasp.HEAD_BODY)
    R = d.xmat[head].reshape(3, 3)
    d.qpos[adr:adr + 3] = 0.5 * (_site(m, d, "pad_up") + _site(m, d, "pad_low"))
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, (R @ np.array([[0, 0, 1.0], [1, 0, 0], [0, 1, 0]]).T).flatten())  # object z = head down
    d.qpos[adr + 3:adr + 7] = q
    mujoco.mj_forward(m, d)
    touching = [c for c in d.contact[:d.ncon] if ob in (m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2])]
    assert not touching


def test_task_cfg():
    cfg = load_env_cfg(TASK)
    assert list(cfg.scene.entities)[0] == "robot" and "object" in cfg.scene.entities
    assert cfg.sim.mujoco.cone == "elliptic" and cfg.sim.mujoco.impratio == 10.0
    # layout: 65-D actor, twist slot = object offset, mouth slot kept but not tracked
    actor = list(cfg.observations["actor"].terms)
    assert actor[-4:] == ["command", "head_command", "body_command", "mouth_command"]
    assert isinstance(cfg.commands["twist"], microduck_mdp.GraspTargetCommandCfg)
    assert "mouth_tracking" not in cfg.rewards
    # the critic sees the object, the actor does not get more than the command
    assert {"object_pos", "object_size", "grasp_contacts"} <= set(cfg.observations["critic"].terms)
    assert not {"object_pos", "object_size", "grasp_contacts"} & set(actor)
    # no phase-clock term left
    for name, term in cfg.rewards.items():
        assert "hold_end" not in term.params and "descent_end" not in term.params, name


def test_reward_signs():
    r = load_env_cfg(TASK).rewards
    for name in ("grasp_held_standing", "grasp_lift", "grasp_pinch", "grasp_reach", "grasp_mouth_ready"):
        assert r[name].weight > 0, name
    for name in ("object_pushed", "joint_overspeed"):          # self-negating (<= 0): positive weight
        assert r[name].weight > 0, name
    for name in ("head_floor_impact", "jaw_floor_impact", "action_overrun", "action_rate_l2", "fall"):   # costs >= 0
        assert r[name].weight < 0, name
    # the outcome outweighs every stepping stone
    assert r["grasp_held_standing"].weight > r["grasp_lift"].weight > r["grasp_pinch"].weight > r["grasp_mouth_ready"].weight


def test_targets_are_clamped_around_every_servo_range():
    cfg = load_env_cfg(TASK)
    clip = cfg.actions["joint_pos"].clip
    limits = og.grasp_joint_limits()
    assert tuple(limits) == layout.JOINT_NAMES and len(clip) == layout.N_JOINTS
    for n, (lo, hi) in limits.items():
        assert clip[f"^{n}$"] == pytest.approx((lo - og.TARGET_CLIP_MARGIN, hi + og.TARGET_CLIP_MARGIN))
    assert cfg.rewards["action_overrun"].params["limits"] == [list(limits[n]) for n in layout.JOINT_NAMES]


def test_object_range_widens_and_play_uses_the_final_one():
    xs = [s["x_range"][1] - s["x_range"][0] for s in og.OBJECT_RANGE_STAGES]
    assert xs == sorted(xs) and og.OBJECT_RANGE_STAGES[0]["step"] == 0
    train, play = load_env_cfg(TASK), load_env_cfg(TASK, play=True)
    assert train.events["reset_object"].params["x_range"] == og.OBJECT_RANGE_STAGES[0]["x_range"]
    assert play.events["reset_object"].params["x_range"] == og.OBJECT_RANGE_STAGES[-1]["x_range"]
    # events run in insertion order: the object is placed after the robot reset and its own size DR
    order = list(train.events)
    assert order.index("reset_base") < order.index("object_size") < order.index("reset_object")
    assert order.index("reset_robot_joints") < order.index("reset_head_pose")


def test_held_needs_feet_only_support():
    """og3 held the block in a head-tripod: the gate's sensors must exist, or it is silently open."""
    import inspect

    cfg = load_env_cfg(TASK)
    sensors = {s.name for s in cfg.scene.sensors}
    gate = inspect.signature(microduck_mdp.grasp_state).parameters["support_sensors"].default
    assert gate and set(gate) <= sensors
    assert cfg.rewards["grasp_lift"].params["max_lift"] == og.LIFT_FULL_M > 0.10
