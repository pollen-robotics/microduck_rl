"""Crazy Duck — the fun task: zoomies + headbanging + chaos pushes.

Built on the proven velocity (walking) recipe so it stays trainable and keeps
the shared 61D obs contract (exports and runs on the real robot's runtime like
any walk policy). What changes vs. Mjlab-Velocity-Flat-MicroDuck:

  - ZOOMIES: twist commands resample every 0.8-2.0 s (vs 3-8 s) with wider
    ranges (ang_z ±2.0 rad/s) and 30% turn-in-place "spin" envs.
  - NEVER STANDS STILL: no standing envs, no standing curriculum.
  - HEADBANGING: head-pose commands resample every 0.3-0.8 s and the range
    curriculum reaches the full mechanical range by iter 800 (vs 2000).
    The EMA head-bias penalty is dropped — it prices DC droop, which is
    meaningless when the target jumps around several times a second.
  - CHAOS PUSHES: bigger, more frequent velocity kicks.
  - LOOSE REGULARIZERS: motion-blockers (body_ang_vel, angular_momentum)
    halved, action_rate ramp capped at -0.3 (vs -1.0) so motion stays snappy.

Sim2real note: this is a party trick, tuned for fun in sim. Before putting it
on hardware, rehearse with scripts/infer_policy.py, and expect the fast head
whips + rapid turns to be harder on the XL330 gears than the stock walk.
"""

from copy import deepcopy

from mjlab.managers import CurriculumTermCfg, RewardTermCfg
from mjlab.envs import ManagerBasedRlEnvCfg

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    MicroduckRlCfg,
    make_microduck_velocity_env_cfg,
)

NUM_STEPS_PER_ENV = 24

# --- Crazy knobs (tune these) ---
TWIST_RESAMPLE_S = (0.8, 2.0)
LIN_VEL_X = (-0.5, 0.5)
LIN_VEL_Y = (-0.4, 0.4)
ANG_VEL_Z = (-2.0, 2.0)
TURN_IN_PLACE_FRACTION = 0.30
# Turn-in-place |wz| is sampled in [min_frac, 1] x max. The stock 0.4 left a
# dead zone of untrained slow spins (athlete: 0 rad/s achieved below 0.6).
TURN_IN_PLACE_MIN_FRAC = 0.1
# yaw_rate_tracking_l1 is self-negating -> POSITIVE weight. Crazy tracked only
# ~25% of commanded turn-in-place rate (2026-11-24).
YAW_L1_WEIGHT = 1.0

HEAD_RESAMPLE_S = (0.3, 0.8)
# Full reachable delta from HOME per head joint (same caps as velocity env).
HEAD_FULL_RANGE = ((-1.10, 1.10), (-1.10, 1.10), (-1.40, 1.40), (-0.31, 0.31))
HEAD_RANGE_STAGE_ITERS = (0, 200, 400, 600, 800)
HEAD_RANGE_STAGE_FRACS = (0.05, 0.25, 0.5, 0.75, 1.0)

PUSH_INTERVAL_S = (1.5, 3.0)
PUSH_RANGE = (-0.4, 0.4)

MOTION_BLOCKER_SCALE = 0.5
ACTION_RATE_STAGES = ((0, -0.05), (800, -0.1), (1600, -0.2), (2500, -0.3))


def _scaled_ranges(frac: float) -> tuple[tuple[float, float], ...]:
    return tuple((lo * frac, hi * frac) for lo, hi in HEAD_FULL_RANGE)


def make_microduck_crazy_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_velocity_env_cfg(play=play, rough=False)

    # --- Zoomies ---
    twist = cfg.commands["twist"]
    twist.resampling_time_range = TWIST_RESAMPLE_S
    twist.ranges.lin_vel_x = LIN_VEL_X
    twist.ranges.lin_vel_y = LIN_VEL_Y
    twist.ranges.ang_vel_z = ANG_VEL_Z
    twist.rel_turn_in_place_envs = TURN_IN_PLACE_FRACTION
    twist.turn_in_place_min_frac = TURN_IN_PLACE_MIN_FRAC
    cfg.rewards["yaw_rate_l1"] = RewardTermCfg(
        func=microduck_mdp.yaw_rate_tracking_l1,
        weight=YAW_L1_WEIGHT,
        params={"command_name": "twist", "cap": 1.5},
    )
    twist.rel_standing_envs = 0.0
    cfg.curriculum.pop("standing_envs", None)

    # --- Headbanging ---
    head = cfg.commands["head_pose"]
    head.resampling_time_range = HEAD_RESAMPLE_S
    head.ranges = _scaled_ranges(HEAD_RANGE_STAGE_FRACS[0])
    cfg.curriculum["head_pose_range"] = CurriculumTermCfg(
        func=microduck_mdp.pose_command_range_curriculum,
        params={
            "command_name": "head_pose",
            "range_stages": [
                {"step": it * NUM_STEPS_PER_ENV, "ranges": _scaled_ranges(f)}
                for it, f in zip(HEAD_RANGE_STAGE_ITERS, HEAD_RANGE_STAGE_FRACS)
            ],
        },
    )
    cfg.rewards.pop("head_pose_bias", None)
    cfg.curriculum.pop("head_pose_bias_weight", None)

    # --- Chaos pushes ---
    if "push_robot" in cfg.events:
        push = cfg.events["push_robot"]
        push.interval_range_s = (0.5, 1.0) if play else PUSH_INTERVAL_S
        push.params["velocity_range"] = {"x": PUSH_RANGE, "y": PUSH_RANGE}

    # --- Loose regularizers ---
    for name in ("body_ang_vel", "angular_momentum"):
        cfg.rewards[name].weight *= MOTION_BLOCKER_SCALE
    cfg.rewards["action_rate_l2"].weight = ACTION_RATE_STAGES[0][1]
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "action_rate_l2",
            "weight_stages": [
                {"step": it * NUM_STEPS_PER_ENV, "weight": w}
                for it, w in ACTION_RATE_STAGES
            ],
        },
    )

    return cfg


MicroduckCrazyRlCfg = deepcopy(MicroduckRlCfg)
MicroduckCrazyRlCfg.experiment_name = "crazy"
MicroduckCrazyRlCfg.run_name = "crazy"
MicroduckCrazyRlCfg.max_iterations = 5000
MicroduckCrazyRlCfg.save_interval = 500
