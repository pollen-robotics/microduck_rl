from mjlab_microduck.tasks.microduck_roller_crouch_env_cfg import (
    make_microduck_roller_crouch_env_cfg,
)
from mjlab_microduck.tasks import mdp as microduck_mdp


def test_cfg_uses_phase_command():
    cfg = make_microduck_roller_crouch_env_cfg()
    cmd = cfg.commands["twist"]
    assert isinstance(cmd, microduck_mdp.GroundPickPhaseCommandCfg)
    # period must match --ground-pick-period at deploy
    # (0.5s down + 2s low + 0.5s up + 2s standing = 5s)
    assert cmd.period == 5.0
    # each episode starts standing (phase 0), matching the runtime trigger
    assert cmd.randomize_phase is False


def test_cfg_has_crouch_and_forward_rewards():
    cfg = make_microduck_roller_crouch_env_cfg()
    # pose-based objective (standing<->crouch) + L1 bootstrap
    assert "crouch_glide_pose" in cfg.rewards
    assert "crouch_glide_pose_l1" in cfg.rewards
    assert "forward_speed" in cfg.rewards
    # léger penché avant pendant l'accroupi (cible positive = vers l'avant)
    assert "crouch_forward_lean" in cfg.rewards
    assert cfg.rewards["crouch_forward_lean"].params["target_pitch"] > 0.0
    # the crouch pose is carried by-name and includes the leg fold
    cp = cfg.rewards["crouch_glide_pose"].params["crouch_pose"]
    assert "left_knee" in cp and "right_knee" in cp
    # rewards de patinage actif retirées (pas de stride pendant le trick)
    for gone in ("braking", "skating_air_time", "single_support", "glide", "wheel_speed"):
        assert gone not in cfg.rewards


def test_entry_velocity_applied_safely_via_reset_base():
    # Regression: entry momentum must be injected through reset_base's
    # velocity_range (reset_root_state_uniform sets it from the clean default
    # state), NOT via a mode="reset" push_by_setting_velocity event, which adds
    # to the current (possibly divergent) root velocity and blows the base
    # free-joint up to NaN. See the env cfg comment on ENTRY_VELOCITY_X.
    cfg = make_microduck_roller_crouch_env_cfg()
    # the buggy reset-push event must NOT exist
    assert "entry_velocity" not in cfg.events
    # forward entry velocity must be carried by reset_base, with a positive range
    vr = cfg.events["reset_base"].params.get("velocity_range")
    assert vr and "x" in vr
    lo, hi = vr["x"]
    assert lo > 0.0 and hi >= lo


def _settled_trunk_z(pose: dict) -> tuple[float, float]:
    """(median trunk_base world z, max tilt deg) holding `pose` on scene_rollers.xml.

    Same window as tests/test_com_height_band.py: four free wheels under a PD
    are not a stable equilibrium, so measure while upright and report the tilt.
    """
    import mujoco
    import numpy as np

    from mjlab_microduck.robot import microduck_constants as C

    scene = C.MICRODUCK_GROUNDCONTACT_ROLLERS_XML.parent / "scene_rollers.xml"
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    trunk = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
    for jnt in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jnt)
        if name in pose:
            data.qpos[model.jnt_qposadr[jnt]] = pose[name]
    for act in range(model.nu):
        joint = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, model.actuator_trnid[act, 0])
        if joint in pose:
            data.ctrl[act] = pose[joint]
    heights, tilts = [], []
    for step in range(100):
        mujoco.mj_step(model, data)
        if step + 1 >= 25:
            heights.append(data.xpos[trunk][2])
            z_axis = data.xmat[trunk].reshape(3, 3)[:, 2]
            tilts.append(np.degrees(np.arccos(np.clip(z_axis[2], -1.0, 1.0))))
    return float(np.median(heights)), float(max(tilts))


def test_stand_pose_is_the_roller_stance():
    # The crouch must rise back to the stance the roller/swizzle policy holds:
    # the ground-pick slot hands control back to it at the end of the trick.
    # A flexed real-robot read (z ~0.108) made the crouch stand up 3 cm too low.
    from mjlab_microduck.robot.microduck_constants import HOME_FRAME
    from mjlab_microduck.tasks.microduck_roller_crouch_env_cfg import STAND_POSE
    from mjlab_microduck.tasks.microduck_velocity_rollers_env_cfg import (
        make_microduck_velocity_rollers_env_cfg,
    )
    import re

    for joint, value in STAND_POSE.items():
        home = [v for p, v in HOME_FRAME.joint_pos.items() if re.fullmatch(p, joint)]
        assert home == [value], f"{joint}: STAND_POSE {value} != HOME {home}"

    cfg = make_microduck_roller_crouch_env_cfg()
    assert cfg.rewards["crouch_glide_pose"].params["stand_pose"] == STAND_POSE

    band = make_microduck_velocity_rollers_env_cfg().rewards["com_height_target"].params
    z, tilt = _settled_trunk_z(STAND_POSE)
    assert tilt < 5.0, f"robot tilted {tilt:.1f} deg: z={z:.4f} is not a standing height"
    assert band["target_height_min"] < z < band["target_height_max"], (
        f"crouch STAND_POSE settles at z={z:.4f}, outside the roller stance band "
        f"[{band['target_height_min']}, {band['target_height_max']}]"
    )
