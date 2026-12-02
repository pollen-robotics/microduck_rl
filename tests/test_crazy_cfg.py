from mjlab_microduck.tasks.microduck_crazy_env_cfg import (
    HEAD_FULL_RANGE,
    MicroduckCrazyRlCfg,
    make_microduck_crazy_env_cfg,
)
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    make_microduck_velocity_env_cfg,
)


def test_crazy_keeps_61d_command_layout():
    """Obs contract: same command terms, in the same order, as the walk env."""
    crazy = make_microduck_crazy_env_cfg()
    walk = make_microduck_velocity_env_cfg()
    for grp in ("actor", "critic"):
        assert list(crazy.observations[grp].terms) == list(walk.observations[grp].terms)
    assert len(crazy.commands["head_pose"].ranges) == 4
    assert len(crazy.commands["body_pose"].ranges) == 6


def test_crazy_commands_are_faster_and_wider():
    cfg = make_microduck_crazy_env_cfg()
    twist = cfg.commands["twist"]
    assert twist.resampling_time_range[1] <= 2.0
    assert twist.ranges.ang_vel_z == (-2.0, 2.0)
    assert twist.rel_standing_envs == 0.0
    assert "standing_envs" not in cfg.curriculum
    head = cfg.commands["head_pose"]
    assert head.resampling_time_range[1] < 1.0
    # Head range curriculum ends at the full mechanical range, never beyond it.
    final = cfg.curriculum["head_pose_range"].params["range_stages"][-1]["ranges"]
    assert final == HEAD_FULL_RANGE


def test_crazy_penalty_signs():
    """mjlab-base cost terms must keep negative weights (see AGENTS.md)."""
    cfg = make_microduck_crazy_env_cfg()
    for name in ("body_ang_vel", "angular_momentum", "action_rate_l2"):
        assert cfg.rewards[name].weight < 0
    stages = cfg.curriculum["action_rate_weight"].params["weight_stages"]
    assert all(s["weight"] < 0 for s in stages)
    assert "head_pose_bias" not in cfg.rewards


def test_crazy_does_not_mutate_walk_env():
    make_microduck_crazy_env_cfg()
    walk = make_microduck_velocity_env_cfg()
    assert walk.commands["twist"].ranges.ang_vel_z == (-1.0, 1.0)
    assert "standing_envs" in walk.curriculum
    assert MicroduckCrazyRlCfg.experiment_name == "crazy"
