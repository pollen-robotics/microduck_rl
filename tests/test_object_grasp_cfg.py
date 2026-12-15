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
    first = -1 if og.WARM_START_FINAL_STAGES else 0       # v3 warm-starts from og7 at its final stage
    assert train.events["reset_object"].params["x_range"] == og.OBJECT_RANGE_STAGES[first]["x_range"]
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


# ── v3: orientation in the third command slot, long objects ──────────────────

def _quat_lying(yaw):
    r = np.sqrt(0.5)
    ch, sh = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.array([ch * r, ch * r, sh * r, sh * r])


def _wrap(a):
    return (a + np.pi / 2) % np.pi - np.pi / 2


@pytest.mark.parametrize("yaw", [-2.5, -1.2, -0.3, 0.0, 0.4, 1.4, 2.9])
def test_axis_angle_convention(yaw):
    """The told angle is the object's yaw relative to the robot, wrapped: a lying cylinder's axis (local z, after the
    lying rotation) and a long box's (local y) both point along (-sin a, cos a) in the heading frame."""
    for q, local in ((_quat_lying(yaw), [0, 0, 1.0]), (np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]), [0, 1.0, 0])):
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, q)
        d = R.reshape(3, 3) @ np.array(local)
        assert abs(d[2]) < 1e-9                                  # lying flat
        assert np.isclose(_wrap(np.arctan2(-d[0], d[1])), _wrap(yaw))
    # 0 = across the beak (axis along the robot's y), +-pi/2 = pointing ahead
    import torch

    w = microduck_mdp.wrap_axis_angle(torch.tensor([0.0, np.pi / 2, -np.pi / 2, np.pi, 3.0]))
    assert torch.allclose(w, torch.tensor([0.0, -np.pi / 2, -np.pi / 2, 0.0, 3.0 - np.pi]), atol=1e-6)


def test_long_objects_exist_and_compile():
    objs = grasp.GRASP_OBJECTS
    longs = [n for n, o in objs.items() if o["long"]]
    assert {"object_pen", "object_marker", "object_screwdriver", "object_servo", "object_wheel"} <= set(longs)
    assert not objs["object"]["long"] and not objs["object_ball"]["long"] and not objs["object_cyl"]["long"]
    assert sum(objs[n]["prob"] for n in longs) > 0.6
    for n in objs:
        m = grasp.get_grasp_shape_spec(n).compile()
        assert m.body_mass[1] > 0.005
    # pens: 0.8-1.8 cm across, 10-16 cm long over their size DR
    for n in ("object_pen", "object_marker"):
        o = objs[n]
        r, h = o["size"][0], o["size"][1]
        cap = r if o["type"] == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0
        lo = 2 * (h * o["scale"][1][0] + cap * o["scale"][0][0])
        hi = 2 * (h * o["scale"][1][1] + cap * o["scale"][0][1])
        assert 0.095 <= lo and hi <= 0.165, (n, lo, hi)
        assert 0.008 <= 2 * r * o["scale"][0][0] and 2 * r * o["scale"][0][1] <= 0.0185


def test_screwdriver_origin_is_the_bounding_box_centre():
    m = grasp.get_grasp_shape_spec("object_screwdriver").compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    lo, hi = [], []
    for g in range(m.ngeom):
        z, h = m.geom_pos[g][2], m.geom_size[g][1]
        lo.append(z - h)
        hi.append(z + h)
    assert np.isclose(min(lo), -max(hi), atol=1e-9)              # symmetric about the body origin
    hl, _ = grasp.object_footprint("object_screwdriver", m.geom_size[0])
    assert np.isclose(hl, max(hi))
    # the origin lies on the handle (the thick part)
    handle = 0
    assert m.geom_pos[handle][2] - m.geom_size[handle][1] < 0.0 < m.geom_pos[handle][2] + m.geom_size[handle][1]


def test_v3_cfg():
    cfg = load_env_cfg(TASK)
    p = cfg.events["reset_object"].params
    assert p["angle_near"] == og.ANGLE_NEAR and 0.5 < p["angle_near_prob"] < 1.0 and p["angle_noise_std"] > 0
    assert all("long" in o and "flip" in o for o in p["objects"].values())
    assert list(cfg.observations["critic"].terms)[-1] == "object_axis"     # the seed script appends it last
    # extra geoms (screwdriver shaft) get the friction DR too
    fr = cfg.events["object_screwdriver_friction"].params["asset_cfg"].geom_names
    assert "object_screwdriver_shaft" in fr
    # the actor obs is untouched (65-D family layout)
    assert list(cfg.observations["actor"].terms)[-4:] == ["command", "head_command", "body_command", "mouth_command"]


def test_v3c_centring_and_hip_yaw_bias():
    import torch

    cfg = load_env_cfg(TASK)
    r = cfg.rewards["grasp_centred"]
    assert r.weight > 0 and r.func is microduck_mdp.grasp_centred_at_closing and 0.004 <= r.params["std"] <= 0.012
    # it matters next to holding: at least 1 s of the held reward, less than a whole held episode
    assert og.HELD_STANDING_WEIGHT <= r.weight < og.HELD_STANDING_WEIGHT * og.EPISODE_LENGTH_S
    order = list(cfg.events)
    assert order.index("reset_robot_joints") < order.index("reset_hip_yaw_bias") < order.index("reset_object")
    assert cfg.events["reset_hip_yaw_bias"].params["max_bias"] == pytest.approx(0.14)

    # the term on a fake env: paid once, at the first pinched step, more when centred, >= 0
    class Fake:
        num_envs, device, step_dt, common_step_counter = 3, "cpu", 0.02, 0
        episode_length_buf = torch.tensor([5, 5, 5])

    env = Fake()
    st = {"pinched": torch.tensor([True, True, False])}
    lat = torch.tensor([0.0, 0.012, 0.0])
    orig_state, orig_lat = microduck_mdp.grasp_state, microduck_mdp.grasp_object_lateral_offset
    try:
        microduck_mdp.grasp_state = lambda e, *a, **k: st
        microduck_mdp.grasp_object_lateral_offset = lambda e: lat
        r1 = microduck_mdp.grasp_centred_at_closing(env, std=0.008)
        r2 = microduck_mdp.grasp_centred_at_closing(env, std=0.008)
    finally:
        microduck_mdp.grasp_state, microduck_mdp.grasp_object_lateral_offset = orig_state, orig_lat
    assert (r1 >= 0).all() and r1[0] > r1[1] > 0 and r1[2] == 0
    assert r1[0] * env.step_dt == pytest.approx(1.0)       # episode total = weight x Gaussian
    assert (r2 == 0).all()                                 # latched
