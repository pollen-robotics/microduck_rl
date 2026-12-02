"""StandUp head-tripod fix (2026-11-28): support gate + tripod reverse-curriculum spawns.

04b_getbackup_fix parked in a feet+jaw tripod from both lying poses while the
goal-state terms kept paying 40-71% of the standing rate. The fix is OFF by
default since 2026-11-29 (we fine-tune Pollen's alpha_stand checkpoint, which
recovers under the original recipe; the gate made 04c dive onto its face from
sitting). These tests lock in both the default and the code path itself.
"""

import re

import mujoco

from mjlab_microduck.robot import microduck_constants as mc
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks import microduck_standup_env_cfg as su


def _cfg_fix_on(monkeypatch):
    monkeypatch.setattr(su, "ENABLE_SUPPORT_GATE", True)
    monkeypatch.setattr(su, "ENABLE_TRIPOD_SPAWNS", True)
    return su.make_microduck_standup_env_cfg()


def test_fix_is_off_by_default_for_pollen_finetune():
    cfg = su.make_microduck_standup_env_cfg()
    assert "set_tripod_state" not in cfg.events
    assert "tripod_mix" not in cfg.curriculum
    assert "nonfoot_ground_contact" not in {s.name for s in cfg.scene.sensors}
    for name in su.SUPPORT_GATED_TERMS:
        if name in cfg.rewards:
            assert cfg.rewards[name].func is not microduck_mdp.ground_support_gated


def test_gated_terms_are_wrapped_and_positive(monkeypatch):
    cfg = _cfg_fix_on(monkeypatch)
    for name in su.SUPPORT_GATED_TERMS:
        term = cfg.rewards.get(name)
        if term is None:
            continue
        assert term.func is microduck_mdp.ground_support_gated, name
        assert term.params["sensor_name"] == "nonfoot_ground_contact"
        # Gating a penalty would reward touching the floor: positive terms only.
        assert term.weight >= 0.0, name
        for cur in cfg.curriculum.values():
            p = cur.params or {}
            if p.get("reward_name") == name:
                assert all(s["weight"] >= 0.0 for s in p["weight_stages"]), name


def test_nonfoot_sensor_covers_every_colliding_body_but_the_feet(monkeypatch):
    spec = mc.get_standup_spec()
    mc.FLOOR_CONTACT_COLLISION.edit_spec(spec)
    model = spec.compile()
    bodies = {
        model.body(model.geom_bodyid[g]).name
        for g in range(model.ngeom)
        if model.geom_contype[g] or model.geom_conaffinity[g]
    }
    bodies.discard("world")
    feet = {"ankle_left", "ankle_right"}
    pat = re.compile(su.NONFOOT_BODIES)
    assert feet <= bodies
    for b in bodies - feet:
        assert pat.match(b), f"colliding body {b} not in NONFOOT_BODIES"
    for b in feet:
        assert not pat.match(b)
    cfg = _cfg_fix_on(monkeypatch)
    assert "nonfoot_ground_contact" in {s.name for s in cfg.scene.sensors}


def test_tripod_spawn_runs_right_after_ground_state(monkeypatch):
    cfg = _cfg_fix_on(monkeypatch)
    names = list(cfg.events)
    i = names.index("set_ground_state")
    assert names[i + 1] == "set_tripod_state"
    assert cfg.events["set_tripod_state"].func is microduck_mdp.set_random_tripod_state
    stages = cfg.curriculum["tripod_mix"].params["param_stages"]
    assert stages[0]["params"]["prob"] == 0.0
    assert [s["step"] for s in stages] == sorted(s["step"] for s in stages)
    assert max(s["params"]["prob"] for s in stages) <= 0.25


def test_tripod_anchor_joints_exist_and_within_limits():
    model = mujoco.MjModel.from_xml_path(str(mc.MICRODUCK_GROUNDCONTACT_XML))
    for _pitch, z, overrides in microduck_mdp._TRIPOD_ANCHORS:
        assert 0.03 < z < 0.13
        for name, val in overrides.items():
            j = model.joint(name)
            lo, hi = model.jnt_range[j.id]
            assert lo - 1e-3 <= val <= hi + 1e-3, name


def test_left_kick_task_is_left_footed():
    import mjlab_microduck.tasks  # noqa: F401  (registers the tasks)
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

    left, right = load_env_cfg("Mjlab-BallKick-Left-Flat-MicroDuck"), load_env_cfg("Mjlab-BallKick-Flat-MicroDuck")
    assert load_rl_cfg("Mjlab-BallKick-Left-Flat-MicroDuck").experiment_name == "ball_kick_left"
    assert load_rl_cfg("Mjlab-BallKick-Flat-MicroDuck").experiment_name == "ball_kick_right"
    assert set(left.rewards) == set(right.rewards)
    assert repr(left.events) != repr(right.events) or repr(left.rewards) != repr(right.rewards)
