"""Ball-kick cfg invariants (K-1, 2026-12: gentler, smoother, head-robust kicks). CPU only."""

import pytest

import mjlab_microduck.tasks  # noqa: F401  (registers tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab_microduck.tasks import mdp as m
from mjlab_microduck.tasks import microduck_ball_kick_env_cfg as k


@pytest.mark.parametrize("task,foot", [("Mjlab-BallKick-Flat-MicroDuck", "right"),
                                       ("Mjlab-BallKickLeft-Flat-MicroDuck", "left")])
def test_both_feet_are_registered(task, foot):
    cfg = load_env_cfg(task)
    assert cfg.scene.sensors[1].primary.pattern.startswith("^" + ("left" if foot == "right" else "right"))
    y = cfg.events["reset_ball"].params["offset"][1]
    assert (y < 0) == (foot == "right")
    assert load_rl_cfg(task).experiment_name == f"ball_kick_{foot}"


def test_kick_target_and_overshoot_ratio():
    r = load_env_cfg("Mjlab-BallKick-Flat-MicroDuck").rewards
    kick, over = r["ball_forward_velocity"], r["ball_speed_overshoot"]
    assert kick.params["max_speed"] == over.params["target_speed"] == k.BALL_TARGET_SPEED
    assert kick.weight * k.BALL_TARGET_SPEED == pytest.approx(12.0)   # at-target payoff kept
    # time above / below target at the optimum = kick_w / |overshoot_w| — keep it ≤ 0.5
    assert over.weight < 0 and kick.weight / -over.weight <= 0.5


def test_smoothness_penalties_have_the_cost_sign():
    r = load_env_cfg("Mjlab-BallKick-Flat-MicroDuck").rewards
    # leg/neck_joint_vel_l2 and body_ang_vel return >= 0 → negative weights
    for name in ("leg_joint_vel_l2", "neck_joint_vel_l2", "body_ang_vel", "action_rate_l2"):
        assert r[name].weight < 0, name
    stages = load_env_cfg("Mjlab-BallKick-Flat-MicroDuck").curriculum["action_rate_weight"].params["weight_stages"]
    assert stages[-1]["weight"] == k.ACTION_RATE_FINAL < -1.0


def test_head_start_event_runs_after_the_joint_reset():
    ev = load_env_cfg("Mjlab-BallKick-Flat-MicroDuck").events
    names = list(ev)
    assert ev["head_start"].func is m.randomize_neck_start
    assert names.index("reset_robot_joints") < names.index("head_start")
    assert 0 < ev["head_start"].params["prob"] < 1   # HOME starts stay in the mix
