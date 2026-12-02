"""Turning fix (2026-11-24): breakdance never spun, crazy turned at ~25%,
athlete had a dead zone below 0.6 rad/s. Lock in the terms that fix it."""

from types import SimpleNamespace

import pytest
import torch

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_athlete_env_cfg import make_microduck_athlete_env_cfg
from mjlab_microduck.tasks.microduck_breakdance_env_cfg import (
    make_microduck_breakdance_env_cfg,
)
from mjlab_microduck.tasks.microduck_crazy_env_cfg import make_microduck_crazy_env_cfg
from mjlab_microduck.tasks.microduck_velocity_env_cfg import make_microduck_velocity_env_cfg


class _Scene(dict):
    def __init__(self, n, robot):
        super().__init__(robot=robot)
        self.terrain = SimpleNamespace(env_origins=torch.zeros(n, 3))


def _env(n, commands, **data):
    robot = SimpleNamespace(data=SimpleNamespace(**data))
    return SimpleNamespace(
        scene=_Scene(n, robot),
        command_manager=SimpleNamespace(get_command=lambda name: commands[name]),
    )


def test_yaw_l1_is_self_negating_linear_and_capped():
    wz = torch.tensor([0.0, 0.5, 1.5, 1.5])
    cmd = torch.zeros(4, 3)
    cmd[:, 2] = torch.tensor([1.5, 1.5, 1.5, -1.5])
    ang = torch.zeros(4, 3)
    ang[:, 2] = wz
    r = microduck_mdp.yaw_rate_tracking_l1(
        _env(4, {"twist": cmd}, root_link_ang_vel_b=ang), cap=1.5
    )
    assert (r <= 0).all()
    assert torch.allclose(r[:3], torch.tensor([-1.5, -1.0, 0.0]))
    assert r[3] == -1.5  # 3 rad/s miss is capped
    # Same slope near zero and near the target: the gradient never vanishes.
    assert torch.isclose((r[1] - r[0]) / 0.5, (r[2] - r[1]) / 1.0)


def test_dance_body_tracking_loosens_while_stepping():
    n = 2
    tw = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.5]])
    env = _env(
        n,
        {"body_pose": torch.zeros(n, 6), "twist": tw},
        root_link_pos_w=torch.tensor([[0.0, 0.0, 0.130]] * n),  # 1.5 cm bob
        root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * n),
    )
    r = microduck_mdp.dance_body_tracking(
        env, twist_command_name="twist", stepping_std_scale=3.0
    )
    assert r[1] > r[0]  # the spinning env is not taxed for the gait's bob
    # Default call (no twist name) is unchanged.
    r0 = microduck_mdp.dance_body_tracking(env)
    assert torch.isclose(r0[0], r0[1])


@pytest.mark.parametrize(
    "make", [make_microduck_breakdance_env_cfg, make_microduck_crazy_env_cfg,
             make_microduck_athlete_env_cfg],
)
def test_new_tasks_carry_positive_yaw_l1(make):
    cfg = make()
    term = cfg.rewards["yaw_rate_l1"]
    assert term.func is microduck_mdp.yaw_rate_tracking_l1
    assert term.weight > 0  # self-negating penalty -> positive weight


@pytest.mark.parametrize("make", [make_microduck_crazy_env_cfg, make_microduck_athlete_env_cfg])
def test_slow_turn_in_place_is_sampled(make):
    assert make().commands["twist"].turn_in_place_min_frac <= 0.15


def test_breakdance_body_tracking_is_stepping_aware():
    p = make_microduck_breakdance_env_cfg().rewards["dance_body_tracking"].params
    assert p["twist_command_name"] == "twist" and p["stepping_std_scale"] > 1.0


def test_walk_recipe_untouched():
    cfg = make_microduck_velocity_env_cfg()
    assert "yaw_rate_l1" not in cfg.rewards
    assert cfg.commands["twist"].turn_in_place_min_frac == 0.4
