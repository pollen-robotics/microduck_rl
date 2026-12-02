"""Athlete — walk forward, "run" (top-speed gait) and hop on a button.

Built on the velocity recipe (groundcontact model since 2026-11-24, full DR/obs-noise/NaN-guard stack,
61D obs contract), with three changes:

1. Forward-biased speed + curriculum: lin_vel_x widens (-0.2, 0.4) -> 0.55 ->
   0.7 m/s. The vel env notes that a symmetric ramp to 0.4 already strained the
   robot, so 0.7 is a probe: the logs show where the gait actually saturates.
2. Hop button (HopCommand, mdp.py): a random 0.8 s window puts +0.03 in the
   body_pose z slot ("go up") and zeroes the twist. hop_pop pays the rise of
   the window's running max of upward trunk speed / height above stance
   (potential-based, <= 1 per hop, nothing for holding or re-bouncing).
3. During a hop the leg-pose prior and action_rate are switched off
   (hop_gated): both would tax the crouch-and-pop before it exists.

Jump (2026-11-24): a CEM search over crouch -> push -> leg-tuck trajectories on
the FREE robot (CPU MuJoCo, BAM M6 XL330s) got ~130 ms of flight at 7.4 V, so
hop_flight now pays REAL flight (no robot part on the floor, upright), on top
of hop_pop shaping. That needs the groundcontact model (hips, upper legs,
trunk, head collide): on the feet-only walk model a tipping trunk sinks through
the floor and reads as flight. nonfoot_ground_contact stops the knee landings
the open-loop optimum made. "Running" is still the fastest walk the servos allow.

Deploy: twist as usual; to hop, write +0.03 to body_pose z (obs index 57) for
~0.8 s with the twist at zero.
"""

from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg, RewardTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from mjlab_microduck.robot.microduck_constants import MICRODUCK_STANDUP_ROBOT_CFG
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    MicroduckRlCfg,
    make_microduck_velocity_env_cfg,
)

NUM_STEPS_PER_ENV = 24

# Forward speed curriculum: (iteration, (min vx, max vx)).
SPEED_STAGES = ((0, (-0.2, 0.4)), (1500, (-0.2, 0.55)), (3000, (-0.2, 0.7)))
LIN_VEL_Y = (-0.2, 0.2)
ANG_VEL_Z = (-1.5, 1.5)
# Turn-in-place |wz| is sampled in [min_frac, 1] x max; the stock 0.4 left
# slow spins untrained (0 rad/s achieved below a 0.6 cmd, 2026-11-24).
TURN_IN_PLACE_MIN_FRAC = 0.1
YAW_L1_WEIGHT = 1.0  # self-negating term -> POSITIVE weight

HOP_EVERY_S = (2.5, 5.0)  # a hop MAY start this often
HOP_PROB = 0.4
HOP_WINDOW_S = 0.8
HOP_WEIGHT = 150.0  # reward is x dt=0.02 -> <= 3.0 per hop (~1.5 s of walk tracking)
STAND_Z = 0.115  # measured standing trunk z (settle test + breakdance metric)
# Real flight: hop_flight pays <= 1 per hop -> x dt -> <= 6 per hop (2x hop_pop).
FLIGHT_WEIGHT = 300.0
FLIGHT_CAP_S = 0.10  # open-loop optimum was 0.12-0.13 s
NONFOOT_CONTACT_WEIGHT = -2.0  # cost (0/1) -> NEGATIVE weight
NONFOOT_BODIES = r"^(trunk_base|hip_l|hip_l_2|leg|leg_2|jaw_soft)$"

MAX_ITERATIONS = 6000


def make_microduck_athlete_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_velocity_env_cfg(play=play, rough=False)

    # groundcontact model: every part that can land collides (see docstring).
    cfg.scene.entities = {"robot": MICRODUCK_STANDUP_ROBOT_CFG}
    cfg.scene.sensors = tuple(cfg.scene.sensors) + (
        ContactSensorCfg(
            name="robot_ground_contact",
            primary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found",),
            reduce="netforce",
            num_slots=1,
        ),
        ContactSensorCfg(
            name="nonfoot_ground_contact",
            primary=ContactMatch(mode="body", pattern=NONFOOT_BODIES, entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found",),
            reduce="netforce",
            num_slots=1,
        ),
    )

    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = SPEED_STAGES[0][1]
    twist.ranges.lin_vel_y = LIN_VEL_Y
    twist.ranges.ang_vel_z = ANG_VEL_Z
    twist.turn_in_place_min_frac = TURN_IN_PLACE_MIN_FRAC
    cfg.rewards["yaw_rate_l1"] = RewardTermCfg(
        func=microduck_mdp.yaw_rate_tracking_l1,
        weight=YAW_L1_WEIGHT,
        params={"command_name": "twist", "cap": 1.5},
    )
    cfg.curriculum["forward_speed"] = CurriculumTermCfg(
        func=microduck_mdp.forward_speed_curriculum,
        params={
            "command_name": "twist",
            "stages": [
                {"step": it * NUM_STEPS_PER_ENV, "lin_vel_x": rng}
                for it, rng in SPEED_STAGES
            ],
        },
    )

    # Must come AFTER twist/body_pose: it overwrites the body z slot (and the
    # twist during hops) after they compute.
    cfg.commands["hop"] = microduck_mdp.HopCommandCfg(
        resampling_time_range=HOP_EVERY_S,
        hop_prob=HOP_PROB,
        hop_window_s=HOP_WINDOW_S,
    )

    cfg.rewards["hop_pop"] = RewardTermCfg(
        func=microduck_mdp.hop_pop,
        weight=HOP_WEIGHT,
        params={"command_name": "hop", "nominal_height": STAND_Z},
    )
    cfg.rewards["hop_flight"] = RewardTermCfg(
        func=microduck_mdp.hop_flight,
        weight=FLIGHT_WEIGHT,
        params={"command_name": "hop", "sensor_name": "robot_ground_contact",
                "flight_cap_s": FLIGHT_CAP_S},
    )
    cfg.rewards["nonfoot_ground_contact"] = RewardTermCfg(
        func=microduck_mdp.nonfoot_ground_contact,
        weight=NONFOOT_CONTACT_WEIGHT,
        params={"sensor_name": "nonfoot_ground_contact"},
    )
    for name in ("pose", "action_rate_l2"):
        term = cfg.rewards[name]
        term.params = {"inner_func": term.func, "hop_command_name": "hop", **term.params}
        term.func = microduck_mdp.hop_gated

    if play:
        # Show off: the top speed and frequent hops in the viewer.
        twist.ranges.lin_vel_x = SPEED_STAGES[-1][1]
        cfg.curriculum.pop("forward_speed", None)
        cfg.commands["hop"].hop_prob = 0.6
        if "push_robot" in cfg.events:
            cfg.events["push_robot"].interval_range_s = (4.0, 8.0)

    return cfg


MicroduckAthleteRlCfg = deepcopy(MicroduckRlCfg)
MicroduckAthleteRlCfg.experiment_name = "athlete"
MicroduckAthleteRlCfg.run_name = "athlete"
MicroduckAthleteRlCfg.max_iterations = MAX_ITERATIONS
MicroduckAthleteRlCfg.save_interval = 500
