"""Velstand head stabilization (branch velstand-head-stable): cfg wiring and the semantics of
head_angular_wobble (a >= 0 cost under a negative weight, high-passed, tilt-gated)."""

import math

import torch

from mjlab_microduck import layout
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks import microduck_velstand_env_cfg as vs


class _Ns:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _Scene(dict):
    pass


def _env(n=3, dt=0.02):
    data = _Ns(body_link_ang_vel_w=torch.zeros(n, 2, 3),
               root_link_quat_w=torch.tensor([[1.0, 0, 0, 0]]).repeat(n, 1),
               root_link_pos_w=torch.tensor([[0.0, 0.0, 0.12]]).repeat(n, 1))
    robot = _Ns(data=data, body_names=["trunk_base", "bottom_head_shell"])
    scene = _Scene(robot=robot)
    scene.terrain = _Ns(env_origins=torch.zeros(n, 3))
    return _Ns(scene=scene, step_dt=dt, episode_length_buf=torch.full((n,), 10))


def test_cfg_wires_the_cost_its_ramp_and_the_anchor_exclusion():
    assert vs.ENABLE_HEAD_STABILITY
    for rough in (False, True):
        cfg = vs.make_microduck_velstand_env_cfg(rough=rough)
        expected = (microduck_mdp.head_wobble_excess if vs.HEAD_WOBBLE_MODE == "excess"
                    else microduck_mdp.head_angular_wobble)
        assert cfg.rewards["head_wobble"].func is expected
        stages = cfg.curriculum["head_wobble_weight"].params["weight_stages"]
        assert stages[0]["weight"] == 0.0
        assert all(s["weight"] <= 0 for s in stages)   # cost >= 0 -> negative weight
        # Off until after the velstand_prod resume point (3998): the walk exists first.
        assert stages[1]["step"] >= 3998 * vs.NUM_STEPS_PER_ENV
    assert all(w < 0 for _, w in vs.HEAD_WOBBLE_STAGES)
    assert vs.MicroduckVelStandRlCfg.algorithm.bc_cfg["anchor_exclude_cols"] == tuple(layout.NECK)


def test_wobble_passes_oscillation_not_steady_turning():
    env = _env(2)
    data = env.scene["robot"].data
    costs = []
    for k in range(200):
        data.body_link_ang_vel_w[0, 1] = torch.tensor([0.0, 0.0, 0.8])               # steady turn
        data.body_link_ang_vel_w[1, 1] = torch.tensor([0.6 * math.sin(2 * math.pi * 2.5 * k * env.step_dt), 0, 0])
        costs.append(microduck_mdp.head_angular_wobble(env))
    c = torch.stack(costs[100:]).mean(0)
    assert c[0] < 1e-6        # steady yaw rate: filtered out
    assert c[1] > 0.1         # 2.5 Hz wobble of 0.6 rad/s amplitude: priced (~0.18)
    assert (torch.stack(costs) >= 0).all()


def test_wobble_is_gated_off_when_fallen():
    env = _env(2)
    data = env.scene["robot"].data
    a = math.radians(60) / 2
    data.root_link_quat_w[1] = torch.tensor([math.cos(a), math.sin(a), 0.0, 0.0])  # 60 deg tilt
    for k in range(60):
        data.body_link_ang_vel_w[:, 1, 0] = 1.0 if k % 2 else -1.0
        c = microduck_mdp.head_angular_wobble(env, gate_tilt_zero_deg=40.0)
    assert c[0] > 0 and c[1] == 0


def test_hs2_prices_roll_pitch_only_and_only_when_up():
    env = _env(3)
    data = env.scene["robot"].data
    data.root_link_pos_w[2, 2] = 0.07          # env 2: low (getting up)
    p = {"axes": vs.HEAD_WOBBLE_AXES, **vs.HEAD_WOBBLE_GATE}
    for k in range(100):
        s = 1.0 if k % 2 else -1.0
        data.body_link_ang_vel_w[0, 1] = torch.tensor([0.0, 0.0, s])   # yaw wobble only
        data.body_link_ang_vel_w[1, 1] = torch.tensor([s, 0.0, 0.0])   # roll wobble
        data.body_link_ang_vel_w[2, 1] = torch.tensor([s, 0.0, 0.0])   # roll wobble, but low
        c = microduck_mdp.head_angular_wobble(env, **p)
    assert c[0] == 0 and c[1] > 0.5 and c[2] == 0
    # tilted 12 deg (between the 10 and 15 deg gate edges): partially priced
    a = math.radians(12) / 2
    data.root_link_quat_w[1] = torch.tensor([math.cos(a), math.sin(a), 0.0, 0.0])
    c2 = microduck_mdp.head_angular_wobble(env, **p)
    assert 0 < c2[1] < c[1]


def test_hs3_yaw_shake_is_relative_to_the_trunk():
    env = _env(2)
    data = env.scene["robot"].data
    p = {"axes": (2,), "relative_to_trunk": True, **vs.HEAD_WOBBLE_GATE}
    for k in range(100):
        s = 1.0 if k % 2 else -1.0
        data.body_link_ang_vel_w[:, 0] = torch.tensor([0.0, 0.0, s])          # trunk yaw wobble
        data.body_link_ang_vel_w[0, 1] = torch.tensor([0.0, 0.0, s])          # head follows the trunk
        data.body_link_ang_vel_w[1, 1] = torch.tensor([0.0, 0.0, 2 * s])      # neck adds its own shake
        c = microduck_mdp.head_angular_wobble(env, **p)
    assert c[0] < 1e-6 and c[1] > 0.5


def test_wobble_terms_keep_separate_filter_state():
    env = _env(1)
    data = env.scene["robot"].data
    for k in range(50):
        data.body_link_ang_vel_w[0, 1] = torch.tensor([1.0 if k % 2 else -1.0, 0.0, 0.0])
        a = microduck_mdp.head_angular_wobble(env, axes=(0, 1))
        b = microduck_mdp.head_angular_wobble(env, axes=(2,), relative_to_trunk=True)
    assert a[0] > 0.5 and b[0] == 0


def test_hs4_prices_only_the_wobble_above_the_trunks():
    env = _env(3)
    data = env.scene["robot"].data
    data.root_link_pos_w[2, 2] = 0.07                      # env 2: low, gated off
    for k in range(150):
        s = 1.0 if k % 2 else -1.0
        data.body_link_ang_vel_w[:, 0] = torch.tensor([s, 0.0, 0.0])           # trunk wobbles
        data.body_link_ang_vel_w[0, 1] = torch.tensor([0.5 * s, 0.0, 0.0])     # head quieter
        data.body_link_ang_vel_w[1, 1] = torch.tensor([2.0 * s, 0.0, 2.0 * s])  # head amplifies
        data.body_link_ang_vel_w[2, 1] = torch.tensor([2.0 * s, 0.0, 0.0])
        c = microduck_mdp.head_wobble_excess(env, **vs.HEAD_WOBBLE_GATE)
    assert c[0] == 0 and c[1] > 1.0 and c[2] == 0
    # Standing still (no wobble anywhere) costs nothing either: the same as a quiet neck.
    still = _env(1)
    for _ in range(50):
        c = microduck_mdp.head_wobble_excess(still, **vs.HEAD_WOBBLE_GATE)
    assert c[0] == 0
    cfg = vs.make_microduck_velstand_env_cfg()
    assert "head_yaw_shake" not in cfg.rewards
