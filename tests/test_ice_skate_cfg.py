"""Invariants of the ice-skate velocity env and its model.

The ice-skate variant hinges on a construction that is easy to break silently:
a CAPSULE blade collision geom plus a ``<contact><pair>`` carrying anisotropic
friction. Break either half and the robot still trains — on slippery narrow
feet instead of skates — so these tests pin both, plus the physics they are
supposed to produce.
"""

import mujoco
import numpy as np
import pytest

from mjlab_microduck.robot import microduck_constants as C
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_ice_skate_env_cfg import (
    ICE_FRICTION_STAGES,
    make_microduck_velocity_ice_skate_env_cfg,
)

FOOT_GEOMS = ("left_foot_collision", "right_foot_collision")


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(C.MICRODUCK_GROUNDCONTACT_ICE_SKATE_XML))


@pytest.fixture(scope="module")
def cfg():
    return make_microduck_velocity_ice_skate_env_cfg()


# ── model ────────────────────────────────────────────────────────────────────


def test_blades_are_capsules(model):
    # A mesh/box/cylinder blade would give a WORLD-LOCKED contact frame, which
    # silently turns the anisotropic friction into nonsense. Only the
    # plane/capsule routine builds the frame from the geom's own axis.
    for name in FOOT_GEOMS:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        assert gid >= 0, f"{name} missing — did add_blade_capsules.py run?"
        assert model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_CAPSULE, name


def test_capsule_axis_follows_the_blade(model):
    # The capsule's long axis must lie along the blade, not across it: that axis
    # IS the glide direction the friction pair keys off.
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for name in FOOT_GEOMS:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        radius, half_len = model.geom_size[gid][:2]
        assert half_len > 10 * radius, f"{name} is not slender ({half_len=}, {radius=})"
        # capsule local +z, in the parent ankle body frame
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, model.geom_quat[gid])
        axis = rot.reshape(3, 3)[:, 2]
        assert abs(axis[0]) > 0.99, f"{name} capsule axis is not the blade axis: {axis}"


def test_model_has_no_passive_joints(model):
    # Rigid blades: unlike the roller model, nothing interleaves in the joint
    # order, so ctrl idx == joint idx and _servo_joint_ids is the identity.
    names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)
    ]
    assert [n for n in names if n and n.startswith("passive_")] == []
    assert model.nu == 14
    assert model.njnt == 15  # 14 servos + the trunk freejoint


STAND_POSE = {
    "left_hip_roll": -0.0873, "right_hip_roll": 0.0873,
    "left_hip_pitch": -0.457924, "right_hip_pitch": 0.457924,
    "left_knee": -0.004940, "right_knee": 0.004940,
    "left_ankle": 0.452984, "right_ankle": -0.452984,
    "neck_pitch": 0.3491, "head_pitch": 0.3491,
}


def _stance_height(m: mujoco.MjModel) -> float:
    """Trunk height above the foot sites in the STAND pose.

    The ``left_foot`` / ``right_foot`` sites sit on the contact plane in both
    models (blade edge on the skates, wheel bottom on the rollers), so this is
    the geometric standing height without needing to simulate a settle.
    """
    d = mujoco.MjData(m)
    for name, value in STAND_POSE.items():
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        d.qpos[m.jnt_qposadr[jid]] = value
    mujoco.mj_forward(m, d)
    trunk = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")][2]
    feet = [
        d.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s)][2]
        for s in ("left_foot", "right_foot")
    ]
    return float(trunk - min(feet))


def test_standing_height_matches_the_roller_model():
    # AGENTS.md rule 2: heights are measured, not carried. The env reuses the
    # roller reset_base band and com_height_target, which is only legitimate
    # while the two models stand at the same height. Measured on the rig by
    # scripts/ice_skate_bench.py: trunk z 0.1389 (ice) vs 0.1378 (rollers).
    ice = mujoco.MjModel.from_xml_path(str(C.MICRODUCK_GROUNDCONTACT_ICE_SKATE_XML))
    rollers = mujoco.MjModel.from_xml_path(str(C.MICRODUCK_GROUNDCONTACT_ROLLERS_XML))
    assert _stance_height(ice) == pytest.approx(_stance_height(rollers), abs=2e-3)


def test_capsule_bottom_sits_on_the_blade_edge():
    # The capsule must be tangent to the contact edge, not floating above it or
    # sunk into it: a few mm here moves the whole standing height.
    m = mujoco.MjModel.from_xml_path(str(C.MICRODUCK_GROUNDCONTACT_ICE_SKATE_XML))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    for geom, site in zip(FOOT_GEOMS, ("left_foot", "right_foot")):
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, geom)
        sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, site)
        bottom = d.geom_xpos[gid][2] - m.geom_size[gid][0]
        assert bottom == pytest.approx(d.site_xpos[sid][2], abs=5e-4), geom


# ── contact pairs ────────────────────────────────────────────────────────────


def test_standalone_scene_declares_the_pairs():
    # scripts/infer_policy.py and the viewer load this scene directly; if it
    # lacks the pairs they run different physics from training.
    scene = C.MICRODUCK_GROUNDCONTACT_ICE_SKATE_XML.parent / "scene_ice_skate.xml"
    m = mujoco.MjModel.from_xml_path(str(scene))
    assert m.npair == 2
    for i in range(m.npair):
        # condim=3, not 4: it carries both tangential directions (all the
        # anisotropy needs) and condim=4 diverges under MuJoCo Warp.
        assert m.pair_dim[i] == 3
        friction = m.pair_friction[i]
        assert friction[0] == pytest.approx(C.ICE_GLIDE_FRICTION)
        assert friction[1] == pytest.approx(C.ICE_EDGE_FRICTION)
        assert friction[2] == pytest.approx(C.ICE_SPIN_FRICTION)


def test_elliptic_cone_everywhere():
    """The ~500x friction ratio needs the elliptic cone in BOTH places.

    With the default pyramidal cone MuJoCo Warp diverges to NaN within one or
    two steps (contact forces reaching 1e6 N on a 0.7 kg robot) while MuJoCo CPU
    runs the same model fine — so a mismatch between the training cfg and the
    standalone scene means the viewer and infer_policy.py run other physics than
    training, silently.
    """
    cfg = make_microduck_velocity_ice_skate_env_cfg()
    assert cfg.sim.mujoco.cone == "elliptic"
    # impratio must stay 1.0: raising it re-breaks the solve in both cones.
    assert cfg.sim.mujoco.impratio == 1.0

    scene = C.MICRODUCK_GROUNDCONTACT_ICE_SKATE_XML.parent / "scene_ice_skate.xml"
    m = mujoco.MjModel.from_xml_path(str(scene))
    assert m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC


def test_torsional_friction_stays_inert():
    # condim=4 would activate the spin term, and it makes Warp diverge on this
    # robot even with the elliptic cone. It is also a measured dead lever, so
    # the constant must stay at MuJoCo's harmless default.
    assert C.ICE_SPIN_FRICTION == 0.005
    foot_condim = C.ICE_SKATE_COLLISION.condim[r"^(left|right)_foot_collision$"]
    assert foot_condim == 3


def test_glide_is_much_slipperier_than_the_edge():
    # The whole point: slide1 (along) must be far below slide2 (across).
    assert C.ICE_GLIDE_FRICTION < C.ICE_EDGE_FRICTION / 100.0


def test_add_ice_contact_pairs_is_idempotent_and_strict():
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="terrain")
    body.add_geom(name=C.TERRAIN_GEOM_NAME, type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1])

    # Missing feet must raise, not silently produce an isotropic robot.
    with pytest.raises(RuntimeError, match="left_foot_collision"):
        C.add_ice_contact_pairs(spec)

    robot = spec.worldbody.add_body(name="robot")
    for side in ("left", "right"):
        robot.add_geom(
            name=f"robot/{side}_foot_collision",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            size=[0.0015, 0.0336, 0],
        )
    C.add_ice_contact_pairs(spec)
    C.add_ice_contact_pairs(spec)  # second call must not duplicate
    assert len(spec.pairs) == 2


def test_missing_terrain_geom_raises():
    spec = mujoco.MjSpec()
    with pytest.raises(RuntimeError, match=C.TERRAIN_GEOM_NAME):
        C.add_ice_contact_pairs(spec)


# ── env cfg ──────────────────────────────────────────────────────────────────


def test_cfg_wires_the_ice_robot_and_pairs(cfg):
    assert cfg.scene.entities["robot"] is C.MICRODUCK_ICE_SKATE_ROBOT_CFG
    assert cfg.scene.spec_fn is C.add_ice_contact_pairs
    assert cfg.scene.terrain.terrain_type == "plane"


def test_wheel_machinery_is_gone(cfg):
    # Every wheel-shaped leftover would either crash (no such joints) or be a
    # silent no-op that looks like working DR.
    assert "wheel_speed" not in cfg.rewards
    assert "randomize_wheel_friction" not in cfg.events
    assert "wheel_friction" not in cfg.curriculum
    assert "wheel_vel" not in cfg.observations["critic"].terms


def test_pose_std_has_no_unmatched_passive_pattern(cfg):
    # resolve_matching_names_values raises when a std-dict key matches nothing,
    # and this model has no passive joints at all.
    for key in ("std_standing", "std_walking", "std_running"):
        keys = cfg.rewards["pose"].params[key]
        assert not [k for k in keys if "passive" in k]


def test_glide_speed_is_the_task_reward(cfg):
    term = cfg.rewards["glide_speed"]
    assert term.func is microduck_mdp.blade_glide_speed_reward
    assert term.weight > 0.0
    assert term.params["command_name"] == "twist"


def test_penalty_weight_signs(cfg):
    # AGENTS.md sign convention: mjlab-style cost functions (>=0) take a
    # negative weight; microduck self-negating *_penalty functions (<=0) take a
    # POSITIVE one. A flipped sign pays the policy for the violation.
    self_negating = ("feet_flat", "gait_symmetry", "action_over_limit")
    for name, term in cfg.rewards.items():
        if name in self_negating:
            continue
        if name.endswith(("_l2", "_cost", "_collisions")):
            assert term.weight <= 0.0, f"{name} should have a negative weight"


def test_ice_friction_dr_is_wired_and_ramps(cfg):
    event = cfg.events["randomize_ice_friction"]
    assert event.func is microduck_mdp.randomize_ice_friction
    assert event.mode == "reset"
    # starts degenerate at nominal, then widens — never narrows
    assert event.params["ranges"] == ICE_FRICTION_STAGES[0]["ranges"]
    assert ICE_FRICTION_STAGES[0]["ranges"] == (C.ICE_GLIDE_FRICTION, C.ICE_GLIDE_FRICTION)
    widths = [hi - lo for (lo, hi) in (s["ranges"] for s in ICE_FRICTION_STAGES)]
    assert widths == sorted(widths)
    steps = [s["step"] for s in ICE_FRICTION_STAGES]
    assert steps == sorted(steps)
    curriculum = cfg.curriculum["ice_friction"]
    assert curriculum.params["event_name"] == "randomize_ice_friction"


def test_nan_guard_covers_the_contact_sensor(cfg):
    """The blade contact is stiff enough that this guard is load-bearing.

    MuJoCo can resolve a degenerate contact into a non-finite impulse while the
    integrated state is still clean. That force feeds the critic-only
    foot_contact_forces obs, which the joint/root checks do NOT cover, so
    without sensor_names the env never resets and the NaN reaches rsl_rl's
    check_nan and kills the run — observed at iteration 12 of a 4096-env run,
    and the same 2026-08-21 crash the velocity recipe already fixed. The roller
    recipe this env builds on does not pass sensor_names, so it must be re-added
    here every time the delegation is touched.
    """
    term = cfg.terminations["nan_state"]
    assert term.func is microduck_mdp.robot_state_is_nan
    assert "feet_ground_contact" in term.params["sensor_names"]


def test_critic_sensor_obs_are_nan_safe(cfg):
    # Second half of the same guard: nan_state resets on the step AFTER a
    # non-finite force appears, so the obs computed on that step must be finite.
    safe = {
        "foot_contact_forces": microduck_mdp.foot_contact_forces_safe,
        "foot_height": microduck_mdp.foot_height_safe,
        "foot_air_time": microduck_mdp.foot_air_time_safe,
    }
    terms = cfg.observations["critic"].terms
    present = [name for name in safe if name in terms]
    assert present, "expected at least one sensor-derived critic obs term"
    for name in present:
        assert terms[name].func is safe[name], name


def test_obs_layout_is_the_family_61d(cfg):
    # Policies are hot-swapped in the runtime against a shared 61D contract.
    for group in ("actor", "critic"):
        terms = cfg.observations[group].terms
        assert "head_command" in terms and terms["head_command"].params["dim"] == 4
        assert "body_command" in terms and terms["body_command"].params["dim"] == 6
    assert "base_lin_vel" not in cfg.observations["actor"].terms


def test_bam_friction_fields_registered(cfg):
    # Standalone-or-not, any env on the BAM actuator needs this startup event or
    # the per-env friction writes land nowhere.
    assert "expand_bam_friction_fields" in cfg.events
