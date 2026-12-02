from types import SimpleNamespace

import torch

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.mdp import (
    DANCE_MOVES,
    DanceDirectorCommandCfg,
    _DANCE_HEAD_CAPS,
)
from mjlab_microduck.tasks.microduck_breakdance_env_cfg import (
    MicroduckBreakdanceRlCfg,
    make_microduck_breakdance_env_cfg,
)
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    make_microduck_velocity_env_cfg,
)


class _Scene(dict):
    """dict for scene["robot"] plus a .terrain attribute, like mjlab's Scene."""

    def __init__(self, n: int, robot):
        super().__init__(robot=robot)
        self.terrain = SimpleNamespace(env_origins=torch.zeros(n, 3))


def _director(n=256, **kw):
    """Just enough env for DanceDirectorCommand: slots + robot root state."""
    twist = SimpleNamespace(
        vel_command_b=torch.zeros(n, 3),
        vel_command_w=torch.zeros(n, 3),
        is_standing_env=torch.ones(n, dtype=torch.bool),
        is_world_env=torch.ones(n, dtype=torch.bool),
    )
    head = SimpleNamespace(_command=torch.zeros(n, 4))
    body = SimpleNamespace(_command=torch.zeros(n, 6))
    terms = {"twist": twist, "head_pose": head, "body_pose": body}
    robot = SimpleNamespace(data=SimpleNamespace(root_link_pos_w=torch.zeros(n, 3)))
    env = SimpleNamespace(
        num_envs=n,
        device="cpu",
        step_dt=0.02,
        common_step_counter=10_000_000,
        scene=_Scene(n, robot),
        command_manager=SimpleNamespace(get_term=terms.__getitem__),
    )
    cfg = DanceDirectorCommandCfg(resampling_time_range=(2.0, 2.0), **kw)
    return cfg.build(env), terms


def _force_move(d, name):
    ids = torch.arange(d.num_envs)
    d._resample(ids)
    d.move[:] = DANCE_MOVES.index(name)
    d.amp[:] = 1.0
    d.freq[:] = 1.0
    d.t[:] = 0.25  # quarter period of 1 Hz -> sin = 1
    d._write(None)


def test_director_writes_all_three_slots_and_unflags_standing():
    d, terms = _director()
    _force_move(d, "headbang")
    assert terms["head_pose"]._command[:, 0].abs().min() > 0.5
    assert not terms["twist"].is_standing_env.any()
    assert not terms["twist"].is_world_env.any()
    assert d.command.shape == (d.num_envs, 13)


def test_each_move_drives_its_slot():
    d, terms = _director()
    _force_move(d, "spin")
    assert terms["twist"].vel_command_b[:, 2].abs().min() > 1.0
    _force_move(d, "shuffle")
    assert terms["twist"].vel_command_b[:, 1].abs().min() > 0.2
    _force_move(d, "sway")
    assert terms["body_pose"]._command[:, 3].abs().min() > 0.1
    _force_move(d, "rock")
    assert terms["body_pose"]._command[:, 4].abs().min() > 0.1
    d.t[:] = 0.5  # half period: bounce at the bottom of its dip
    d.move[:] = DANCE_MOVES.index("bounce")
    d._write(None)
    assert (terms["body_pose"]._command[:, 2] < -0.02).all()


def test_head_commands_respect_mechanical_caps():
    d, terms = _director(headbang=5.0, freeze_head_frac=3.0)
    caps = torch.tensor(_DANCE_HEAD_CAPS)
    for name in DANCE_MOVES:
        _force_move(d, name)
        assert (terms["head_pose"]._command.abs() <= caps + 1e-6).all(), name


def test_time_advances_and_moves_are_mixed():
    d, _ = _director(n=4096)
    d._resample(torch.arange(4096))
    counts = torch.bincount(d.move, minlength=len(DANCE_MOVES))
    assert (counts > 0).all()
    t0 = d.t.clone()
    d._update_command(None)
    assert torch.allclose(d.t, t0 + 0.02)


def test_amp_curriculum_steps():
    d, _ = _director(amp_stages=((0, 0.3), (300, 0.6), (600, 1.0)))
    d._env.common_step_counter = 0
    assert d.amp_scale() == 0.3
    d._env.common_step_counter = 300 * 24
    assert d.amp_scale() == 0.6
    d._env.common_step_counter = 10_000 * 24
    assert d.amp_scale() == 1.0


def test_breakdance_cfg_keeps_obs_contract_and_director_last():
    cfg = make_microduck_breakdance_env_cfg()
    walk = make_microduck_velocity_env_cfg()
    for grp in ("actor", "critic"):
        assert list(cfg.observations[grp].terms) == list(walk.observations[grp].terms)
    assert list(cfg.commands)[-1] == "dance"
    assert cfg.rewards["dance_body_tracking"].weight > 0
    assert cfg.rewards["upright"].weight > 0
    for name in ("body_ang_vel", "angular_momentum", "action_rate_l2"):
        assert cfg.rewards[name].weight < 0
    for name in ("standing_envs", "head_pose_range", "body_pose_range"):
        assert name not in cfg.curriculum
    assert MicroduckBreakdanceRlCfg.experiment_name == "breakdance"


def test_dance_body_tracking_peaks_on_target():
    n = 2
    robot = SimpleNamespace(
        data=SimpleNamespace(
            root_link_pos_w=torch.tensor([[0.0, 0.0, 0.115], [0.0, 0.0, 0.06]]),
            root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * n),
        )
    )
    env = SimpleNamespace(
        scene=_Scene(n, robot),
        command_manager=SimpleNamespace(get_command=lambda _: torch.zeros(n, 6)),
    )
    r = microduck_mdp.dance_body_tracking(env)
    assert torch.isclose(r[0], torch.tensor(1.0))
    assert r[1] < r[0]


def _pose_env(n, z, quat, body_cmd, vy=None, twist_cmd=None):
    robot = SimpleNamespace(
        data=SimpleNamespace(
            root_link_pos_w=torch.tensor([[0.0, 0.0, zi] for zi in z]),
            root_link_quat_w=torch.tensor(quat),
            root_link_lin_vel_b=torch.tensor([[0.0, v, 0.0] for v in (vy or [0.0] * n)]),
        )
    )
    cmds = {"body_pose": torch.tensor(body_cmd), "twist": torch.tensor(twist_cmd or [[0.0] * 3] * n)}
    return SimpleNamespace(
        scene=_Scene(n, robot),
        command_manager=SimpleNamespace(get_command=cmds.__getitem__),
    )


def test_dance_body_l1_is_self_negating_and_zero_on_target():
    # env 0 on target (crouched 2 cm as commanded); env 1 stands still under the crouch
    cmd = [[0.0, 0.0, -0.02, 0.0, 0.0, 0.0]] * 2
    env = _pose_env(2, [0.095, 0.115], [[1.0, 0.0, 0.0, 0.0]] * 2, cmd)
    r = microduck_mdp.dance_body_tracking_l1(env)
    assert torch.isclose(r[0], torch.tensor(0.0), atol=1e-5)
    assert r[1] < -0.5  # 2 cm / 1 cm scale / 3 components
    assert (r <= 0).all()


def test_vy_l1_is_self_negating_and_zero_on_target():
    env = _pose_env(
        2, [0.115] * 2, [[1.0, 0.0, 0.0, 0.0]] * 2, [[0.0] * 6] * 2,
        vy=[0.2, 0.0], twist_cmd=[[0.0, 0.2, 0.0]] * 2,
    )
    r = microduck_mdp.lin_vel_y_tracking_l1(env)
    assert torch.isclose(r[0], torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(r[1], torch.tensor(-0.8))
    assert (r <= 0).all()


def test_v2_l1_terms_have_positive_weights():
    # Self-negating terms: a NEGATIVE weight would pay the policy for not dancing.
    cfg = make_microduck_breakdance_env_cfg()
    for name in ("yaw_rate_l1", "dance_body_l1", "vy_l1"):
        assert cfg.rewards[name].weight > 0, name


def test_play_cfg_shows_full_amplitude_without_shoves_or_resets():
    cfg = make_microduck_breakdance_env_cfg(play=True)
    assert cfg.commands["dance"].amp_stages == ((0, 1.0),)
    assert "push_robot" not in cfg.events
    assert cfg.episode_length_s >= 600
    train = make_microduck_breakdance_env_cfg(play=False)
    assert train.commands["dance"].amp_stages[0][1] < 1.0  # curriculum kept for training
    assert "push_robot" in train.events
