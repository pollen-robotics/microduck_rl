"""Microduck velocity environment — ICE SKATE variant.

Built as a thin delta on the roller recipe
(:func:`make_microduck_velocity_rollers_env_cfg`), which is the closest
template: same "cmd_x = 0 coast / >0 push / <0 brake" semantics, same
single-support-vs-swizzle reward shaping, same DR / 61D obs / noise / delay
stack — all of which stay in sync for free by delegating instead of copying.

How the blade is modelled
-------------------------
A skate glides along its blade and bites across it. That is ANISOTROPIC
friction, and it took a specific construction to get it out of MuJoCo:

  * a geom carries only 3 friction numbers (slide, spin, roll) — a SINGLE
    sliding coefficient — so anisotropy needs a ``<contact><pair>``, which
    carries 5: ``[slide1, slide2, spin, roll1, roll2]``;
  * but which way ``slide1`` points is decided by the collision routine, and
    against a plane it is world-locked for boxes / meshes / cylinders /
    ellipsoids: tan1 stays [0 1 0] however the blade is yawed, so the
    anisotropy would freeze in world axes and become nonsense the moment the
    robot turns. The plane/CAPSULE routine is the exception — it builds the
    contact frame from the capsule axis.

So the blade's collision geom is a capsule laid along its contact edge
(``add_blade_capsules.py``, run as a post_import_command of
``config_mjcf_groundcontact_ice_skate.json``), and the anisotropic friction is
declared as a pair against the terrain by ``add_ice_contact_pairs``, wired here
as ``SceneCfg.spec_fn`` — the only hook that runs after both the robot and the
terrain are attached. Verified |blade_axis . tan1| = 1.0000 across yaw/roll/
pitch on MuJoCo CPU *and* on MuJoCo Warp.

Measured on the standing robot (``scripts/ice_skate_bench.py``, launched at
0.5 m/s): 40 cm of glide along the blade vs 2.0 cm across — a 20x ratio, well
past the 6x the roller model reaches through its wheels, and with NO passive
joints at all. CPU and Warp agree to the centimetre. Blades are rigid, so this model keeps the plain 14-joint layout:
ctrl idx == joint idx, and the ``_servo_joint_ids`` helpers are the identity.

Deltas vs the roller recipe
---------------------------
  * robot / scene: ice-skate robot + the contact pairs;
  * ``wheel_speed`` -> ``glide_speed``: no wheels to spin, so the sole positive
    task reward becomes trunk forward speed (see the docstring of
    :func:`mdp.blade_glide_speed_reward` for why not per-foot glide speed);
  * wheel-bearing friction DR / curriculum -> ICE friction DR on the pairs;
  * ``wheel_vel`` privileged critic obs dropped (no wheel joints);
  * the ``passive_*`` entries in the pose-std dicts dropped — an unmatched
    pattern makes ``resolve_matching_names_values`` raise.

Standing heights were re-measured on THIS model rather than carried over
(AGENTS.md rule 2): settled trunk_base world z at HOME ctrl is 0.1386 m here
against the roller model's 0.1385 m — the same height to within 0.1 mm — so the
roller ``reset_base`` z range and ``com_height_target`` band transfer as-is.
That equality is what makes the inheritance legitimate; it is NOT a blanket
endorsement of the inherited values. The band itself was wrong for BOTH models
until it was re-measured (its ceiling sat 15 mm below the stance, paying only
for a crouch); see the comment on ``com_height_target`` in the roller cfg, and
``tests/test_com_height_band.py``, which checks the rule on both envs.
"""

# Symmetry — OFF, like every other v1.5+ env: SYMMETRY_CFG's obs permutation is
# hardcoded for the old 51D layout and breaks on the 61D obs.
ENABLE_SYMMETRY = False

# ── Toggles ──────────────────────────────────────────────────────────────────
ENABLE_ICE_FRICTION_RANDOMIZATION = True   # glide coefficient of the blade/ice pairs

# ── Ranges ───────────────────────────────────────────────────────────────────
# Ice glide DR band, ramped in by the curriculum below. Nominal is
# ICE_GLIDE_FRICTION (0.006); the band spans hard-cold to soft-wet ice. Starts
# as a degenerate band at nominal so the policy learns to skate on ONE ice
# before it has to generalise — same staging lesson as the roller env's
# bearing-drag ramp, which destabilised skating when introduced too early.
ICE_FRICTION_STAGES = [
    {"step": 0 * 24, "ranges": (0.006, 0.006)},
    {"step": 1500 * 24, "ranges": (0.005, 0.009)},
    {"step": 3000 * 24, "ranges": (0.004, 0.012)},
    {"step": 4500 * 24, "ranges": (0.003, 0.016)},
]

# Sole positive task reward. tanh target speed: the ice model glides much
# further per push than the rollers (40 cm vs 13 cm on the bench), so this is
# left at the roller value for the first run and should be re-fitted to the
# speed a trained checkpoint actually reaches — a target above the achievable
# speed keeps the policy over-driving (the lesson behind the roller env's
# 0.5 -> 0.3 change).
GLIDE_VEL_SCALE = 0.3

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg

from mjlab_microduck.robot.microduck_constants import (
    MICRODUCK_ICE_SKATE_ROBOT_CFG,
    add_ice_contact_pairs,
)
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_rollers_env_cfg import (
    make_microduck_velocity_rollers_env_cfg,
)
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg, SYMMETRY_CFG


def make_microduck_velocity_ice_skate_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Create the Microduck ice-skate velocity environment configuration."""
    cfg = make_microduck_velocity_rollers_env_cfg(play=play)

    # === ROBOT & CONTACT ===
    cfg.scene.entities = {"robot": MICRODUCK_ICE_SKATE_ROBOT_CFG}
    # Declares the anisotropic blade/ice pairs once the terrain and robot are
    # attached. It raises rather than skipping if a geom is missing: silently
    # losing the pairs would train a robot on slippery narrow feet instead.
    cfg.scene.spec_fn = add_ice_contact_pairs

    # ELLIPTIC friction cone — required, not a preference. The default pyramidal
    # cone approximates the friction ellipse with a box, and that approximation
    # is badly conditioned when the two tangential coefficients differ by ~500x
    # (0.006 along the blade vs 3.0 across): under MuJoCo Warp the solver
    # diverges to NaN within 1-2 steps, with contact forces reaching 1e6 N on a
    # 0.7 kg robot. The elliptic cone represents the ellipse exactly and runs
    # clean at ~7 N. MuJoCo's own docs recommend it for anisotropic friction.
    # Leave impratio at 1.0: raising it re-breaks the solve, in both cones.
    cfg.sim.mujoco.cone = "elliptic"

    # The blades are rigid — this model has no passive joints at all. Leaving
    # the roller recipe's `.*passive_.*` std entries in place would make
    # resolve_matching_names_values raise on an unmatched pattern.
    for key in ("std_standing", "std_walking", "std_running"):
        cfg.rewards["pose"].params[key].pop(r".*passive_.*", None)

    # === REWARDS ===
    # Sole positive task reward, replacing wheel_speed: the robot has to
    # actually travel, not just move its legs.
    del cfg.rewards["wheel_speed"]
    cfg.rewards["glide_speed"] = RewardTermCfg(
        func=microduck_mdp.blade_glide_speed_reward,
        weight=10.0,
        params={"command_name": "twist", "vel_scale": GLIDE_VEL_SCALE},
    )

    # === EVENTS ===
    # Wheel-bearing drag has no meaning here; ice friction takes its place.
    cfg.events.pop("randomize_wheel_friction", None)
    if ENABLE_ICE_FRICTION_RANDOMIZATION:
        cfg.events["randomize_ice_friction"] = EventTermCfg(
            func=microduck_mdp.randomize_ice_friction,
            mode="reset",
            params={"ranges": ICE_FRICTION_STAGES[0]["ranges"]},
        )

    # === TERMINATIONS ===
    # The roller recipe's nan_state watches only joint + root state. MuJoCo can
    # resolve a degenerate contact into a non-finite IMPULSE while the
    # integrated state is still clean, and that force feeds the critic-only
    # foot_contact_forces obs — so the env never resets and the NaN reaches
    # rsl_rl's check_nan, which kills the whole run. That is the 2026-08-21
    # Velocity-Rough-Backlash crash; the velocity recipe already passes
    # sensor_names, the roller recipe never picked it up, and the blade makes it
    # far likelier: measured under random actions at 1024 envs, contact forces
    # run at a 115 N median / 470 N peak against the roller model's 25 N / 39 N,
    # because a 1.5 mm capsule edge is a much stiffer, smaller contact than a
    # 15 mm wheel. Observed live at iteration 12 of a 4096-env run.
    cfg.terminations["nan_state"] = TerminationTermCfg(
        func=microduck_mdp.robot_state_is_nan,
        time_out=False,
        params={"sensor_names": ("feet_ground_contact",)},
    )

    # === OBSERVATIONS ===
    # Privileged wheel speeds: no wheels to observe.
    del cfg.observations["critic"].terms["wheel_vel"]

    # Second half of the same guard: nan_state resets the env on the step AFTER
    # a non-finite force appears, so the obs computed on THAT step must still be
    # finite. These are critic-only, so sanitizing costs the policy nothing.
    for _term, _safe in (
        ("foot_contact_forces", microduck_mdp.foot_contact_forces_safe),
        ("foot_height", microduck_mdp.foot_height_safe),
        ("foot_air_time", microduck_mdp.foot_air_time_safe),
    ):
        if _term in cfg.observations["critic"].terms:
            cfg.observations["critic"].terms[_term].func = _safe

    # === CURRICULUM ===
    cfg.curriculum.pop("wheel_friction", None)
    if ENABLE_ICE_FRICTION_RANDOMIZATION:
        # wheel_friction_curriculum is generic — it writes params["ranges"] on a
        # named event, which is exactly this event's parameter.
        cfg.curriculum["ice_friction"] = CurriculumTermCfg(
            func=microduck_mdp.wheel_friction_curriculum,
            params={
                "event_name": "randomize_ice_friction",
                "ranges_stages": ICE_FRICTION_STAGES,
            },
        )

    return cfg


MicroduckIceSkateRlCfg = RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,  # matches the family; normalizer baked into ONNX by export.py
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 1.0,
            "std_type": "scalar",
        },
    ),
    critic=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
    ),
    algorithm=PpoWithSymmetryCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.03,  # skating explores like the roller env, not like walking
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=SYMMETRY_CFG if ENABLE_SYMMETRY else None,
    ),
    wandb_project="mjlab_microduck",
    experiment_name="velocity_ice_skate",
    run_name="velocity_ice_skate",
    save_interval=250,
    num_steps_per_env=24,
    max_iterations=50_000,
)
