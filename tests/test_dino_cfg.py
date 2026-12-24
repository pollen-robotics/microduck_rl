"""DINO feasibility tasks: mass scaling, servo estimate and joint mask."""

import json

import pytest

from mjlab_microduck import layout
from mjlab_microduck.tasks import dino_velocity_env_cfg as dino
from mjlab_microduck.tasks.microduck_velocity_env_cfg import MicroduckRlCfg


@pytest.mark.parametrize("mass_g", dino.DINO_MASSES_G)
def test_mass_and_inertia_scale_together(mass_g):
    base = dino.get_walk_spec().compile()
    model = dino.get_dino_spec(mass_g / 1000).compile()
    assert model.body_mass.sum() == pytest.approx(mass_g / 1000, rel=1e-6)
    scale = model.body_mass.sum() / base.body_mass.sum()
    assert model.body_inertia[1:] == pytest.approx(base.body_inertia[1:] * scale, rel=1e-4)
    assert model.body_ipos == pytest.approx(base.body_ipos)


def test_servo_estimate_matches_listed_specs():
    p = json.loads(dino.SCS0009_JSON.read_text())
    stall = p["kt"] * 6 / p["R"] - p["friction_base"]
    assert stall == pytest.approx(dino.SCS0009_STALL_NM, rel=0.01)
    no_load = (p["kt"] * 6 / p["R"] - p["friction_base"]) / (p["kt"] ** 2 / p["R"] + p["friction_viscous"])
    assert no_load == pytest.approx(10.47, rel=0.01)  # 100 rpm


def test_mask_drives_eight_leg_joints_and_leaves_microduck_alone():
    cfg = dino.make_dino_rl_cfg(350)
    active = [n for i, n in enumerate(layout.JOINT_NAMES) if i not in cfg.actor.distribution_cfg["frozen"]]
    assert len(active) == 8 and set(active) == set(dino.ACTIVE_JOINTS)
    assert cfg.experiment_name != MicroduckRlCfg.experiment_name
    assert cfg.actor.distribution_cfg is not MicroduckRlCfg.actor.distribution_cfg


def test_frozen_joints_have_no_tracking_reward():
    cfg = dino.make_dino_velocity_env_cfg(350)
    for name in ("head_pose_tracking", "head_pose_bias", "mouth_tracking"):
        assert cfg.rewards[name].weight == 0.0
    assert "head_pose_bias_weight" not in cfg.curriculum and "head_pose_range" not in cfg.curriculum
