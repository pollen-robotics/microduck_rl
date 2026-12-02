"""Floor-contact models must keep their curated (unnamed) collision geoms.

Regression for the mjlab 1.6 migration (2026-11-27): CollisionCfg's
disable_other_geoms switched off every geom not matching `.*_collision`. On the
groundcontact model only the feet are named, so the body fell through the floor
and StandUp could never recover from face-down / face-up (0% in eval).
"""

import mujoco

from mjlab_microduck.robot import microduck_constants as mc


def _colliding_geoms(spec_fn, collision_cfg):
    spec = spec_fn()
    collision_cfg.edit_spec(spec)
    model = spec.compile()
    return [g for g in range(model.ngeom) if model.geom_contype[g] or model.geom_conaffinity[g]]


def test_groundcontact_body_parts_collide():
    # 2 named feet + the curated unnamed class="collision" set (trunk, hips, legs, head, jaw).
    assert len(_colliding_geoms(mc.get_standup_spec, mc.FLOOR_CONTACT_COLLISION)) > 2


def test_floor_contact_robot_cfgs_use_floor_contact_collision():
    for cfg in (
        mc.MICRODUCK_STANDUP_ROBOT_CFG,
        mc.MICRODUCK_GROUND_PICK_ROBOT_CFG,
        mc.MICRODUCK_ALLCOLLISIONS_ROBOT_CFG,
        mc.MICRODUCK_BACKLASH_ROBOT_CFG,
        mc.MICRODUCK_ALLCOLLISIONS_BACKLASH_ROBOT_CFG,
    ):
        assert cfg.collisions == (mc.FLOOR_CONTACT_COLLISION,)
        assert cfg.collisions[0].disable_other_geoms is False


def test_walk_model_stays_feet_only():
    ids = _colliding_geoms(mc.get_walk_spec, mc.FULL_COLLISION)
    spec = mc.get_walk_spec()
    mc.FULL_COLLISION.edit_spec(spec)
    model = spec.compile()
    names = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) for g in ids}
    assert names == {"left_foot_collision", "right_foot_collision"}
