"""Sitstand "refuse to sit" basin (SS-1, 2026-12): a robot that ignored the sit command kept
~2/3 of the reward. Two positive terms paid for staying tall under a SIT command; these tests
lock that they no longer do.
"""

import torch

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_sitstand_env_cfg import (
    SITTING_TARGET_OVERRIDES,
    STAND_UPRIGHT_Z,
    _LEG_JOINTS,
    make_microduck_sitstand_env_cfg,
)


class _Ns:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _Scene(dict):
    pass


def _fake(alpha, z=0.115):
    """Minimal env: one robot at height z, upright; a posture command with blend ``alpha``."""
    n = len(alpha)
    data = _Ns(root_link_quat_w=torch.tensor([[1.0, 0, 0, 0]]).repeat(n, 1),
               root_link_pos_w=torch.tensor([[0.0, 0.0, z]]).repeat(n, 1))
    scene = _Scene(robot=_Ns(data=data))
    scene.terrain = _Ns(env_origins=torch.zeros(n, 3))
    twist = _Ns(alpha=torch.tensor(alpha))
    return _Ns(scene=scene, command_manager=_Ns(get_term=lambda _: twist))


def test_cfg_wires_both_fixes():
    r = make_microduck_sitstand_env_cfg().rewards
    assert r["upright_while_tall"].params["command_name"] == "twist"
    assert r["upright_while_tall"].weight > 0
    assert r["posture_pose_legs"].params["reduce"] == "rms"


def test_tall_upright_pays_only_while_stand_is_commanded():
    env = _fake([0.0, 0.5, 1.0], z=STAND_UPRIGHT_Z + 0.01)
    cfg = make_microduck_sitstand_env_cfg().rewards["upright_while_tall"].params
    r = microduck_mdp.upright_while_tall(env, cfg["height_low"], cfg["height_high"],
                                         command_name="twist")
    assert torch.allclose(r, torch.tensor([1.0, 0.5, 0.0]))
    # Without a command (legacy call): height-only gating, unchanged.
    r0 = microduck_mdp.upright_while_tall(env, cfg["height_low"], cfg["height_high"])
    assert torch.allclose(r0, torch.ones(3))


def test_standing_legs_score_little_against_the_sit_target(monkeypatch):
    env = _fake([1.0, 1.0])
    home = torch.zeros(2, 15)
    from mjlab_microduck import layout

    for name, v in (("left_hip_roll", -0.0873), ("left_hip_pitch", -0.4579), ("left_ankle", 0.4530),
                    ("right_hip_roll", 0.0873), ("right_hip_pitch", 0.4579), ("right_ankle", -0.4530)):
        home[:, layout.JOINT_NAMES.index(name)] = v
    pos = home.clone()  # env 0: standing at HOME; env 1: exactly at the SIT target
    for i, v in SITTING_TARGET_OVERRIDES.items():
        pos[1, i] = v
    monkeypatch.setattr(microduck_mdp, "_servo_default_joint_pos", lambda e, a: home)
    monkeypatch.setattr(microduck_mdp, "_servo_joint_pos", lambda e, a: pos)
    kw = dict(command_name="twist", sit_overrides=SITTING_TARGET_OVERRIDES,
              joint_indices=_LEG_JOINTS, std=0.5)
    mean = microduck_mdp.posture_pose_match(env, **kw)
    rms = microduck_mdp.posture_pose_match(env, reduce="rms", **kw)
    assert torch.isclose(mean[1], torch.tensor(1.0)) and torch.isclose(rms[1], torch.tensor(1.0))
    assert mean[0] > 0.5     # the old per-joint mean paid standing legs most of the sit score
    assert rms[0] < 0.2      # the MSE form does not
