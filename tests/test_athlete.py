from types import SimpleNamespace

import torch

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.mdp import HopCommandCfg
from mjlab_microduck.tasks.microduck_athlete_env_cfg import (
    HOP_WINDOW_S,
    SPEED_STAGES,
    MicroduckAthleteRlCfg,
    make_microduck_athlete_env_cfg,
)
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    make_microduck_velocity_env_cfg,
)


class _Scene(dict):
    def __init__(self, n, robot):
        super().__init__(robot=robot)
        self.terrain = SimpleNamespace(env_origins=torch.zeros(n, 3))


def _hop_env(n=512):
    twist = SimpleNamespace(
        vel_command_b=torch.ones(n, 3),
        vel_command_w=torch.ones(n, 3),
        time_left=torch.full((n,), 5.0),
    )
    body = SimpleNamespace(_command=torch.zeros(n, 6))
    robot = SimpleNamespace(data=SimpleNamespace(
        root_link_pos_w=torch.tensor([[0.0, 0.0, 0.115]]).repeat(n, 1),
        root_link_lin_vel_w=torch.zeros(n, 3),
    ))
    terms = {"twist": twist, "body_pose": body}
    env = SimpleNamespace(
        num_envs=n, device="cpu", step_dt=0.02, common_step_counter=0,
        scene=_Scene(n, robot),
        command_manager=SimpleNamespace(get_term=lambda k: terms[k]),
    )
    hop = HopCommandCfg(resampling_time_range=(3.0, 3.0), hop_prob=1.0).build(env)
    terms["hop"] = hop
    return env, hop, terms, robot


def test_no_hop_on_reset_then_hop_window_zeroes_twist_and_sets_flag():
    env, hop, terms, _ = _hop_env()
    ids = torch.arange(env.num_envs)
    hop._resample(ids)  # command_counter == 0 -> reset path, never hops
    assert not hop.active.any()
    hop._resample(ids)  # second sample, hop_prob=1
    assert hop.active.all()
    assert torch.all(terms["twist"].vel_command_b == 0)
    assert torch.allclose(terms["twist"].time_left, torch.full_like(terms["twist"].time_left, HOP_WINDOW_S + 0.02))
    hop._update_command(None)
    assert torch.allclose(terms["body_pose"]._command[:, 2], torch.tensor(0.03))
    for _ in range(int(HOP_WINDOW_S / 0.02) + 1):
        hop._update_command(None)
    assert not hop.active.any()
    assert terms["body_pose"]._command[:, 2].abs().max() <= 0.005 + 1e-6


def test_hop_pop_is_potential_based_and_bounded():
    env, hop, terms, robot = _hop_env(n=4)
    ids = torch.arange(4)
    hop._resample(ids)
    hop._resample(ids)
    total = torch.zeros(4)
    for vz in (0.1, 0.3, 0.3, 0.2, 2.0, 2.0):  # rise, hold, dip, way past the cap
        robot.data.root_link_lin_vel_w[:, 2] = vz
        total += microduck_mdp.hop_pop(env)
    assert torch.allclose(total, torch.full((4,), 0.6))  # vz share fully paid once
    # Holding the peak pays nothing more.
    assert torch.all(microduck_mdp.hop_pop(env) == 0)
    # Outside a window nothing pays.
    hop.hop_left[:] = 0
    hop.vz_max[:] = 0
    robot.data.root_link_lin_vel_w[:, 2] = 1.0
    assert torch.all(microduck_mdp.hop_pop(env) == 0)


def test_hop_gated_zeroes_inner_reward_during_hop():
    env, hop, _, _ = _hop_env(n=4)
    cfg = SimpleNamespace(params={"inner_func": lambda e, k=1.0: torch.full((4,), k), "hop_command_name": "hop", "k": 2.0})
    term = microduck_mdp.hop_gated(cfg, env)
    hop.hop_left[:2] = 0.5
    r = term(env, **cfg.params)
    assert r.tolist() == [0.0, 0.0, 2.0, 2.0]


def test_athlete_cfg_keeps_obs_contract_and_wiring():
    cfg = make_microduck_athlete_env_cfg()
    walk = make_microduck_velocity_env_cfg()
    for grp in ("actor", "critic"):
        assert list(cfg.observations[grp].terms) == list(walk.observations[grp].terms)
    assert list(cfg.commands)[-1] == "hop"
    assert cfg.rewards["hop_pop"].weight > 0
    for name in ("pose", "action_rate_l2"):
        assert cfg.rewards[name].func is microduck_mdp.hop_gated
        assert cfg.rewards[name].params["inner_func"] is walk.rewards[name].func
    assert cfg.rewards["action_rate_l2"].weight < 0
    stages = cfg.curriculum["forward_speed"].params["stages"]
    assert [s["lin_vel_x"] for s in stages] == [r for _, r in SPEED_STAGES]
    assert cfg.commands["twist"].ranges.lin_vel_x == SPEED_STAGES[0][1]
    assert MicroduckAthleteRlCfg.experiment_name == "athlete"


def test_forward_speed_curriculum_steps():
    term = SimpleNamespace(cfg=SimpleNamespace(ranges=SimpleNamespace(lin_vel_x=(0, 0))))
    env = SimpleNamespace(common_step_counter=0, command_manager=SimpleNamespace(get_term=lambda _: term))
    stages = [{"step": it * 24, "lin_vel_x": r} for it, r in SPEED_STAGES]
    microduck_mdp.forward_speed_curriculum(env, None, "twist", stages)
    assert term.cfg.ranges.lin_vel_x == SPEED_STAGES[0][1]
    env.common_step_counter = 10_000 * 24
    microduck_mdp.forward_speed_curriculum(env, None, "twist", stages)
    assert term.cfg.ranges.lin_vel_x == SPEED_STAGES[-1][1]
