"""Breakdance (toprock) — the duck busts random dance moves.

Every 1.5-3.5 s a hidden DanceDirectorCommand (mdp.py) picks a random move per
env and drives the three OBSERVED command slots with time-varying targets:

  bounce    rhythmic crouch (body z) + head nod
  sway      side-to-side trunk roll, head counter-rolls
  rock      forward/back trunk pitch
  headbang  fast neck + head pitch (1.5-2.5 Hz) with a small bounce
  spin      spin on the spot (up to 2 rad/s), head looking around
  shuffle   side-step back and forth (twist vy sinusoid)
  wiggle    twist left-right in place (twist wz sinusoid)
  freeze    hold a random crouched/tilted pose + head pose (b-boy freeze)

Built on the velocity recipe (walk model, full DR/obs-noise/NaN-guard stack)
and keeps the shared 61D obs contract, so it exports like any other policy.
The policy has no phase input: it sees the command move and follows it, like
tracking a reference.

Reward changes vs walking:
  - dance_body_tracking (z/roll/pitch vs command; world x/y/yaw ignored so
    spins and shuffles are free) is the main body objective.
  - upright lowered 2.0 -> 0.5 and leg pose loosened, otherwise they fight
    the commanded tilts and crouches.
  - head tracking std 0.5 -> 0.4 (moves are big; still a live gradient).
  - dance amplitude curriculum 30% -> 100% over the first 600 iters.
  - L1 companions (self-negating, positive weight): yaw_rate_l1 (spin),
    dance_body_l1 (z/roll/pitch) and vy_l1 (shuffle). The Gaussians alone pay a
    standing duck ~90%, so only the head danced (v2, 2026-11-26).
  - play: final amplitude, no pushes, no 20 s reset (the viewer otherwise shows
    30% moves, shoves and a snap back to spawn).

Scope: this is toprock (standing moves). Floor power moves (windmill,
headspin) need the groundcontact model and a roulade-style reward stack.
"""

import math
from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg, RewardTermCfg

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    MicroduckRlCfg,
    make_microduck_velocity_env_cfg,
)

NUM_STEPS_PER_ENV = 24

MOVE_SWITCH_S = (1.5, 3.5)
# Relative pick weight, in microduck_mdp.DANCE_MOVES order:
# bounce, sway, rock, headbang, spin, shuffle, wiggle, freeze
MOVE_WEIGHTS = (1.0, 1.0, 1.0, 1.2, 1.6, 1.0, 1.0, 0.8)
AMP_STAGES = ((0, 0.3), (600, 0.6), (1200, 1.0))

STAND_Z = 0.115  # measured standing trunk z (see standup/sitstand cfgs)
DANCE_BODY_WEIGHT = 3.0
# During spin/shuffle the body stds are multiplied by this (stepping bobs the
# trunk ~1-2 cm and sways it ~0.1-0.2 rad).
STEPPING_STD_SCALE = 3.0
# yaw_rate_tracking_l1 is self-negating -> POSITIVE weight. At a 1.5 rad/s
# miss it costs 1.5/step, comparable to the 2.0 Gaussian yaw term's full pay.
YAW_L1_WEIGHT = 1.0
# v2 (2026-11-26): the same L1 cure for the body and the shuffle. At iter 5500
# the policy tracked only the head: bounce 0.1/1.4 cm, sway 0.02/0.13 rad, rock
# 0.04/0.12 rad, shuffle vy gain 0.00, because dance_body_tracking's Gaussians
# pay ~90% to a duck that stands still. Self-negating -> POSITIVE weights.
# Standing still under bounce costs ~0.4/step x 2.0; under shuffle ~0.5/step.
BODY_L1_WEIGHT = 2.0
VY_L1_WEIGHT = 1.0
HEAD_TRACK_STD = 0.4
UPRIGHT_WEIGHT = 0.5
LEG_POSE_WEIGHT = 0.5
ACTION_RATE_STAGES = ((0, -0.1), (1500, -0.2), (2500, -0.3), (3500, -0.4))


def make_microduck_breakdance_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_velocity_env_cfg(play=play, rough=False)

    # The director owns all command values: switch off the slot terms' own
    # sampling tricks and their range curricula.
    twist = cfg.commands["twist"]
    twist.rel_standing_envs = 0.0
    twist.rel_turn_in_place_envs = 0.0
    for name in ("standing_envs", "head_pose_range", "body_pose_range"):
        cfg.curriculum.pop(name, None)
    cfg.rewards.pop("head_pose_bias", None)
    cfg.curriculum.pop("head_pose_bias_weight", None)

    # Must be inserted LAST so it overwrites the slots after they compute.
    cfg.commands["dance"] = microduck_mdp.DanceDirectorCommandCfg(
        resampling_time_range=MOVE_SWITCH_S,
        move_weights=MOVE_WEIGHTS,
        amp_stages=AMP_STAGES,
        steps_per_iter=NUM_STEPS_PER_ENV,
    )

    # --- Rewards ---
    cfg.rewards["dance_body_tracking"] = RewardTermCfg(
        func=microduck_mdp.dance_body_tracking,
        weight=DANCE_BODY_WEIGHT,
        params={
            "command_name": "body_pose",
            "nominal_height": STAND_Z,
            "z_std": 0.01,
            "angle_std": 0.1,
            # Spin/shuffle need a stepping gait; see dance_body_tracking.
            "twist_command_name": "twist",
            "stepping_std_scale": STEPPING_STD_SCALE,
        },
    )
    # Linear yaw-rate pull: the Gaussian alone gave ~0 gradient at the
    # "never spins" optimum (spin tracked at 8% of command, 2026-11-24).
    cfg.rewards["yaw_rate_l1"] = RewardTermCfg(
        func=microduck_mdp.yaw_rate_tracking_l1,
        weight=YAW_L1_WEIGHT,
        params={"command_name": "twist", "cap": 1.5},
    )
    cfg.rewards["dance_body_l1"] = RewardTermCfg(
        func=microduck_mdp.dance_body_tracking_l1,
        weight=BODY_L1_WEIGHT,
        params={
            "command_name": "body_pose",
            "nominal_height": STAND_Z,
            "z_scale": 0.01,
            "angle_scale": 0.1,
            "cap": 3.0,
        },
    )
    cfg.rewards["vy_l1"] = RewardTermCfg(
        func=microduck_mdp.lin_vel_y_tracking_l1,
        weight=VY_L1_WEIGHT,
        params={"command_name": "twist", "scale": 0.25, "cap": 2.0},
    )
    cfg.rewards["head_pose_tracking"].params["std"] = HEAD_TRACK_STD
    cfg.rewards["upright"].weight = UPRIGHT_WEIGHT
    cfg.rewards["upright"].params["std"] = math.sqrt(0.1)
    pose = cfg.rewards["pose"]
    pose.weight = LEG_POSE_WEIGHT
    pose.params["std_standing"] = dict(pose.params["std_walking"])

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

    if play:
        # The viewer starts at common_step_counter 0, so the amplitude curriculum
        # showed every move at 30% (spin 0.33 rad/s, looked like "doesn't spin";
        # measured 2026-11-26). Play at the trained (final) amplitude.
        cfg.commands["dance"].amp_stages = ((0, AMP_STAGES[-1][1]),)
        # No shoves (looked like teleports) and no 20 s reset-to-spawn jump.
        cfg.events.pop("push_robot", None)
        cfg.episode_length_s = 3600.0

    return cfg


MicroduckBreakdanceRlCfg = deepcopy(MicroduckRlCfg)
MicroduckBreakdanceRlCfg.experiment_name = "breakdance"
MicroduckBreakdanceRlCfg.run_name = "breakdance"
MicroduckBreakdanceRlCfg.max_iterations = 6000
MicroduckBreakdanceRlCfg.save_interval = 500
