"""Velocity-Rollers: the pose reward only covers joints its std tables name.

mjlab's variable_posture builds one std per joint from the std tables, but
averages over every joint its asset_cfg selects. A selected joint with no std
entry makes the two lengths differ, and the reward crashes on the first step.
"""

from mjlab.utils.lab_api.string import (
    resolve_matching_names,
    resolve_matching_names_values,
)

from mjlab_microduck.robot.microduck_constants import MICRODUCK_WALK_ROLLERS_ROBOT_CFG
from mjlab_microduck.tasks.microduck_velocity_rollers_env_cfg import (
    make_microduck_velocity_rollers_env_cfg,
)


def _robot_joint_names():
    model = MICRODUCK_WALK_ROLLERS_ROBOT_CFG.spec_fn().compile()
    return [model.joint(i).name for i in range(model.njnt) if model.jnt_type[i] != 0]


def test_pose_reward_has_a_std_for_every_joint_it_covers():
    for play in (False, True):
        pose = make_microduck_velocity_rollers_env_cfg(play=play).rewards["pose"]
        _, joints = resolve_matching_names(
            pose.params["asset_cfg"].joint_names, _robot_joint_names()
        )
        for table in ("std_standing", "std_walking", "std_running"):
            _, _, stds = resolve_matching_names_values(pose.params[table], joints)
            assert len(stds) == len(joints), (table, joints)


def test_pose_reward_leaves_the_mouth_to_mouth_tracking():
    cfg = make_microduck_velocity_rollers_env_cfg()
    _, joints = resolve_matching_names(
        cfg.rewards["pose"].params["asset_cfg"].joint_names, _robot_joint_names()
    )
    assert "mouth" not in joints
    assert "mouth_tracking" in cfg.rewards
