"""Footstep contract + Mjlab-Footsteps cfg invariants (CPU, no env build)."""

import math

import pytest

from mjlab_microduck import footsteps as F
from mjlab_microduck import layout
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_footsteps_env_cfg import COMMAND_NAME, make_microduck_footsteps_env_cfg


@pytest.mark.parametrize("left", [False, True])
def test_neutral_support_roundtrip(left):
    step = (0.03, -0.01, 0.2)
    back = F.to_neutral_frame(F.to_support_frame(step, left), left)
    assert all(math.isclose(a, b, abs_tol=1e-12) for a, b in zip(step, back))


def test_neutral_step_is_parallel_feet_at_spacing():
    assert F.to_support_frame((0, 0, 0), support_is_left=False) == (0, F.FEET_SPACING, 0)  # left lands at +y
    assert F.to_support_frame((0, 0, 0), support_is_left=True) == (0, -F.FEET_SPACING, 0)


def test_planner_limits_unset_until_measured():
    # FootstepNet limits come from the TRAINED footstep policy's envelope, never from another policy.
    with pytest.raises(RuntimeError):
        F.footstepnet_options()


def test_production_anchor_set():
    left, right = F.odom_anchor_points()
    assert F.ODOM_ANCHOR_SET == "alpha16" and len(left) == len(right) == 16


@pytest.fixture(scope="module")
def cfg():
    return make_microduck_footsteps_env_cfg()


def test_command_replaces_twist_in_obs_order(cfg):
    # mouth-v1 layout (layout.COMMAND_DIMS): the footstep target takes the twist slot, the mouth command stays last
    assert [n for n, _ in layout.COMMAND_DIMS] == ["twist", "head_pose", "body_pose", "mouth"]
    assert list(cfg.commands) == [COMMAND_NAME, "head_pose", "body_pose", "mouth"] and "twist" not in cfg.commands
    for group in ("actor", "critic"):
        terms = cfg.observations[group].terms
        cmd_terms = [(k, t.params["command_name"]) for k, t in terms.items() if "command_name" in t.params]
        assert cmd_terms == [("command", COMMAND_NAME), ("head_command", "head_pose"), ("body_command", "body_pose"),
                             ("mouth_command", "mouth")], group
    assert list(cfg.observations["actor"].terms)[-4:] == ["command", "head_command", "body_command", "mouth_command"]


def test_mouth_is_a_live_command_and_tracked(cfg):
    # every env trains with a live mouth command (AGENTS.md); inherited from the velocity recipe's add_mouth_command
    assert cfg.rewards["mouth_tracking"].weight > 0
    lo, hi = cfg.commands["mouth"].ranges[0]
    assert lo < 0 < hi


def test_anchor_points_lie_on_the_sole_mesh():
    # the odometry anchors are in the foot-site frame: a re-export that moves the site or the sole (2026-12: the site
    # lost its 5° roll) needs scripts/odom_anchor_points.py rerun, or the support rule reads points off the sole
    import mujoco
    import numpy as np

    from mjlab_microduck.robot.microduck_constants import MICRODUCK_WALK_ROBOT_CFG

    m = MICRODUCK_WALK_ROBOT_CFG.spec_fn().compile()
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    for side, pts in zip(("left", "right"), F.odom_anchor_points()):
        sid, gid = m.site(f"{side}_foot").id, m.geom(f"{side}_foot_collision").id
        mid = m.geom_dataid[gid]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        v = ((v @ d.geom_xmat[gid].reshape(3, 3).T + d.geom_xpos[gid]) - d.site_xpos[sid]) @ d.site_xmat[sid].reshape(3, 3)
        f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
        ok = np.abs(den) > 1e-15
        a, b, c, den = a[ok], b[ok], c[ok], den[ok]
        for x, y, z in pts:  # the vertical (site z) line through the point meets the sole's bottom AT the point
            l1 = ((b[:, 1] - c[:, 1]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (y - c[:, 1])) / den
            l2 = ((c[:, 1] - a[:, 1]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (y - c[:, 1])) / den
            hit = (l1 >= -1e-9) & (l2 >= -1e-9) & (l1 + l2 <= 1 + 1e-9)
            assert hit.any(), (side, x, y)
            bottom = (l1 * a[:, 2] + l2 * b[:, 2] + (1 - l1 - l2) * c[:, 2])[hit].min()
            assert abs(bottom - z) < 1e-4, (side, x, y, z, bottom)
        # sole centre + size of the contract
        centre = (v.min(0) + v.max(0)) / 2
        assert np.allclose(centre[:2], F.SOLE_CENTER_IN_SITE, atol=5e-4)
        assert np.allclose((v.max(0) - v.min(0))[:2], (F.SOLE_LENGTH, F.SOLE_WIDTH), atol=5e-4)


def test_no_twist_readers_left(cfg):
    for terms in (cfg.rewards, *(g.terms for g in cfg.observations.values()), cfg.curriculum, cfg.events):
        for name, term in terms.items():
            assert term.params.get("command_name") != "twist", name


def test_velocity_tracking_removed_and_footstep_rewards_positive(cfg):
    assert "track_linear_velocity" not in cfg.rewards and "track_angular_velocity" not in cfg.rewards
    # both return >= 0 (reward / potential shaping) → positive weights
    assert cfg.rewards["footstep_placement"].func is mdp.footstep_placement
    assert cfg.rewards["footstep_placement"].weight > 0
    assert cfg.rewards["footstep_swing_progress"].weight > 0


def test_target_range_widens_and_contains_neutral(cfg):
    c = cfg.commands[COMMAND_NAME]
    for (lo0, hi0), (lo1, hi1) in zip(c.range_start, c.range_end):
        assert lo1 <= lo0 < 0 < hi0 <= hi1
    assert c.ramp_steps[0] < c.ramp_steps[1]


def test_play_uses_full_range():
    c = make_microduck_footsteps_env_cfg(play=True).commands[COMMAND_NAME]
    assert c.ramp_steps == (0, 1)


def test_paid_steps_need_a_real_swing(cfg):
    # run 1 farmed odometry switches from rocking (13/s, feet never left the ground): placement pays only when the
    # landing foot was airborne (contact sensor in the scene) and the step was not faster than the nominal cadence
    c = cfg.commands[COMMAND_NAME]
    assert c.contact_sensor_name in [s.name for s in cfg.scene.sensors]
    assert 0 < c.min_air < c.nominal_step_time and 0 < c.min_step_time < c.nominal_step_time


def test_run4_smooth():
    """Run 4: velstand cadence with linear credit, no anti-bounce, smoothness ramped in after the target ramp."""
    from mjlab_microduck.tasks import microduck_footsteps_env_cfg as F

    cfg = F.make_microduck_footsteps_env_cfg()
    c = cfg.commands[F.COMMAND_NAME]
    assert c.nominal_step_time == 0.38 and c.credit_power == 1.0
    assert "gentle_rise" not in cfg.rewards
    assert cfg.rewards["joint_torque_rate_l2"].weight < 0
    assert cfg.rewards["footstep_placement"].weight == F.FOOTSTEP_PLACEMENT_WEIGHT > 0
    ramp_end = F.FOOTSTEP_RAMP_ITERS[1]
    for reward in ("action_rate_l2", "body_ang_vel"):
        stages = cfg.curriculum[f"smooth_{reward}"].params["weight_stages"]
        ws = [st["weight"] for st in stages]
        assert all(w < 0 for w in ws) and ws == sorted(ws, reverse=True)  # cost terms, only tightening
        assert stages[0]["step"] == 0 and cfg.rewards[reward].weight == ws[0]
        assert all(st["step"] >= ramp_end * 24 for st in stages[1:])  # never before the skill exists
    assert cfg.rewards["action_rate_l2"].weight == -1.0  # velstand's, at start
    drivers = [k for k, t in cfg.curriculum.items() if t.params.get("reward_name") in ("action_rate_l2", "body_ang_vel")]
    assert sorted(drivers) == ["smooth_action_rate_l2", "smooth_body_ang_vel"]  # one schedule per weight
    play = F.make_microduck_footsteps_env_cfg(play=True)
    assert play.rewards["action_rate_l2"].weight == F.SMOOTHNESS_STAGES[-1][1]
