"""Footstep-conditioned walking: place each foot on the target FootstepNet plans (Sigmaban footstep policies, 2024).

Built on the velocity recipe (robot, DR, obs noise/delays, gait regularizers) with the twist command replaced by a
FootstepCommand (mdp.py, contract in mjlab_microduck/footsteps.py): the 3-D twist obs slot carries the swing
foot's target landing pose (dx, dy, dθ) in the current support sole frame; the support foot follows the robot's
odometry rule, so the target switches exactly when the runtime would see the touchdown. Head/body command slots
keep the velocity semantics (head tracked, body zero-weighted).

Why not the velocity policy + a footstep→velocity map (the Sigmaban mapper path)? Measured 2026-10-27 on the
deployed velstand (scripts/footsteps_*): with a new command every step the foot lands 13-25 mm RMS (dx) away from
the mapped target — half of each step is set by the previous command (momentum lag) and the gait has
history-dependent attractors (e.g. the turn split between the two feet). The policy has to see the target itself.

Rewards: velocity tracking → footstep_placement (paid at each switch, exp(-25 pos - 5 yaw)) + potential-based
swing progress. The gait terms (air_time, clearance, swing height, slip, pose) gate on ‖command‖ > 0.01 and stay
always on (|dy| ≈ 95 mm): this policy always steps; standing is the walk policy's job at runtime.

Target range: starts at velstand's comfortable envelope, widened by step curriculum to the planner's step size plus a
margin (user 2026-10-28: 10 cm planner steps looked too long → FootstepNet dx ±5 cm, policy dx ±6 cm). The envelope
the trained policy actually tracks becomes FootstepNet's limits (footsteps.py MAX_*).

Run 2 (fs2_calm, 2026-12-13): fs1_final_cad picked objects up on the robot inside the fetch loop, but walked
"pretty violent", falling far more than velstand. Measured in the training sim at matched speeds
(scripts/gait_violence.py, no pushes): fs1 4.10 touchdowns/s vs velstand 2.58, action rate 0.19 vs 0.08 (x2.3),
trunk |a_z| mean 2.2 vs 0.32 m/s² (x7; p95 8.3 vs 0.8), trunk angular speed 0.99 vs 0.48 rad/s, touchdown force equal.
Cause: the placement pay's nominal step time (0.25 s) made 4 steps/s the argmax cadence, and the velocity recipe this
task builds on lacks velstand's anti-bounce cost. Fix: nominal step time 0.38 s (velstand's cadence), placement
weight raised so the per-second pay stays the same, velstand's trunk |a_z| (gentle_rise) and torque-rate costs
added; warm start from fs1_final_cad (the skill exists).

Run 3 (fs3_cadence, 2026-12-13): run 2 removed the bounce (trunk |a_z| 2.2 → 0.36 m/s², velstand 0.32), softened
touchdowns (18 → 13 N) and placed better (5.7 → 4.6 mm), but kept 3.6 steps/s and twice velstand's action rate, and
fell a third more under pushes (0.37 → 0.50/min). A flat per-second pay below the nominal step does not slow the
cadence, it only stops rewarding speed: credit_power 2 makes the nominal cadence the argmax. The anti-bounce cost is
capped at 3 m/s² so the spike of catching a push is not charged beyond a steady bounce. Warm start from run 2.

Run 4 (fs4_smooth, 2026-12-14): run 3 was WAY worse than run 1 on the robot ("super unstable", 16-17° heading
misses) although every sim measure rated it calmer; run 1 went back on the robot ("better, still not great": harsh,
unreliable steps, falls). Runs 2-3 chained warm starts and changed the step pay; neither is kept. Run 4 restarts
from velstand_prod like run 1, keeps run 2's linear credit at velstand's cadence (no pay for stepping faster than
0.38 s), drops the anti-bounce cost, and adds smoothness only AFTER the target ramp (the skill must exist first):
action_rate -1 → -2.5 and body_ang_vel -0.05 → -0.15 over iterations 3000-4500. Run 1 had twice velstand's action
rate under the SAME action_rate weight because its task pay is ~2x larger (placement + swing progress + air_time):
the smoothness tax was relatively half as strong. Velstand also has torque-rate (kept here).

Run 5 (fs5_calm, 2026-12-14): run 4 on the robot was "muuch better" than run 1 (fetch: 34/72 held, 80 % on
compact objects) but "still not amazing". Its remaining sim gaps: trunk bounce (|a_z| 1.9 vs velstand 0.3 m/s²) and
more falls under pushes than run 1 (0.57 vs 0.36/min). Run 5 continues run 4 (warm start, 3oavgw9a@5999) at run 4's
final smoothness, with the anti-bounce cost of run 2 at half weight (0.2, capped at 3 m/s²) and nothing else changed:
no new step pay (run 3's credit_power change is the prime suspect of its robot failure).

Kinematic reach (scripts/footsteps_reach.py: level trunk, sole flat within 5°, soles within -15/+5 mm of the HOME
depth, relative to the 95 mm neutral), re-measured 2026-12-11 on the final-CAD model:
    dx -85…+88 mm, dy -30…+3 mm, dθ -54…+42°
The October numbers (dx ±116 mm, dy -11…+23 mm, dθ -52…+44°) are not comparable: that script's "HOME" was the
all-zero pose (soles 12 mm higher, hence the longer dx) and the old *_foot site was rolled 5° relative to the sole,
so its "flat" foot was a sole tilted 5° outward (hence the wider dy). Same method on the old model: dx -92…+84 mm,
dy -12…+22 mm, dθ -52…+43°. The +3 mm outward bound is a level-trunk, flat-sole bound, not a walking one: the
production velstand lands its feet 73…118 mm apart (p1…p99) on this model by rolling the trunk, so the dy range
below (80…125 mm) is kept; watch placement_pos_err at the wide end once trained.
"""

import copy

from mjlab.managers import CurriculumTermCfg, RewardTermCfg

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    NUM_STEPS_PER_ENV,
    MicroduckRlCfg,
    make_microduck_velocity_env_cfg,
)
from mjlab_microduck.tasks.microduck_velstand_env_cfg import _collapse_curricula_to_final

# Warm start from a walker of the same recipe (same obs groups and networks; normalizer-compatible twist slot):
#   MICRODUCK_WARM_START=1 uv run train Mjlab-Footsteps-Flat-Backlash-MicroDuck \
#       --init-checkpoint hf://pollen-robotics/microduck-training/bundles/velstand/8l6w5drh_3998 ...
# velstand/8l6w5drh_3998 (pollen-robotics/velstand_prod) is the only walking checkpoint trained on the final-CAD
# model, the 65 -> 15 layout and the metal-gear servos. October's source, velocity2/441tzs6d_3750, is a legacy
# 61 -> 14 walker of the old model: it still loads (legacy_ckpt.py extends it) but has never seen this mass or the
# mouth command. Both pass a 5-iteration warm-start smoke test (2026-12-11).
# The source's curricula are pinned at their final stage (it was trained under them); the footstep target ramp
# lives in the command term and starts from scratch (MICRODUCK_WARM_START restarts the step counter).
WARM_START = True
# Run 2 warm-starts from fs1_final_cad instead (wveoh9zb@5999, coach2 logs/rsl_rl/footsteps/2026-12-11_10-50-29_fs1_final_cad).
# Run 3 from fs2_calm (ufaoezav@2999, coach2 logs/rsl_rl/footsteps/2026-12-13_13-38-53_fs2_calm).
# Run 4 from velstand_prod again (8l6w5drh_3998), like run 1.
# Run 5 from fs4_smooth (3oavgw9a@5999, coach2 logs/rsl_rl/footsteps/2026-12-14_11-49-58_fs4_smooth).

# Reward weights. footstep_placement returns value/dt: its weight is the reward PER STEP TAKEN. At ~4 steps/s,
# 1.0 → ≤ 4/s, the mass of the velocity tracking pair it replaces (2.0 + 2.0 per second).
FOOTSTEP_PLACEMENT_WEIGHT = 1.5  # run 1: 1.0 at a 0.25 s nominal step; x1.5 keeps the pay per second at 0.38 s
FOOTSTEP_PLACEMENT_POS_SCALE = 25.0  # 1 cm → 0.78, 4 cm → 0.37
FOOTSTEP_PLACEMENT_YAW_SCALE = 5.0  # 6° → 0.59
SWING_PROGRESS_WEIGHT = 2.0  # potential shaping, ≈ 2 x approach speed [m/s]: ~0.6/s while stepping

# Target ranges (FootstepNet neutral convention, right support: + dy outward, + dθ toe-out), rows dx / dy / dθ.
FOOTSTEP_RANGE_START = ((-0.05, 0.035), (-0.012, 0.015), (-0.17, 0.17))  # velstand's own envelope
FOOTSTEP_RANGE_END = ((-0.06, 0.06), (-0.015, 0.030), (-0.52, 0.52))  # planner dx ±5 cm + margin
FOOTSTEP_RAMP_ITERS = (0, 300)  # run 5 from run 4 (the full range is learned); runs 1 and 4: (500, 3000) from velstand
# Cadence: the placement pay scales with min(step duration / NOMINAL, 1), so stepping faster than NOMINAL earns nothing
# more per second and slower earns less: NOMINAL sets the cadence. Run 1: 0.25 s → 4.1 steps/s. Velstand: 2.6/s.
FOOTSTEP_NOMINAL_STEP_TIME = 0.38
FOOTSTEP_CREDIT_POWER = 1.0  # run 3: 2.0 (worse on the robot); 1.0 = no pay for stepping faster than nominal
# Velstand's anti-bounce and anti-jerk costs (the velocity recipe has neither). gentle_rise is SELF-NEGATING
# (trunk_vertical_accel_penalty returns -|a_z|) → POSITIVE weight. The reward manager multiplies by dt, so the cost is
# weight·|a_z| per SECOND: 0.4 → 0.9/s at run 1's 2.2 m/s² (placement ≈2.7/s), 0.12/s at velstand's 0.3 m/s².
# (Velstand's own 0.005 targets stand-up impacts of tens of m/s²; at walking levels it is ~1 % of the task pay.)
GENTLE_RISE_WEIGHT = 0.2  # runs 2-3: 0.4; run 4: 0 (term not added); run 5: half of run 2's
GENTLE_RISE_CAP = 3.0  # m/s²; run 2 uncapped. Run 2's p95 is 1.3, run 1's mean 2.2: the bounce stays fully charged
TORQUE_RATE_WEIGHT = -2e-3
# Smoothness after skill discovery (run 4): stages of (iteration, action_rate weight, body_ang_vel weight).
# Run 4: ((0, -1.0, -0.05), (3000, -1.5, -0.08), (3750, -2.0, -0.12), (4500, -2.5, -0.15)). Run 5 starts at run 4's end.
SMOOTHNESS_STAGES = ((0, -2.5, -0.15),)
FOOTSTEP_REPEAT_PROB = 0.4
FOOTSTEP_NEUTRAL_PROB = 0.1

COMMAND_NAME = "footstep"


def make_microduck_footsteps_env_cfg(play: bool = False, rough: bool = False):
    cfg = make_microduck_velocity_env_cfg(play=play, rough=rough)
    if WARM_START and not play:
        _collapse_curricula_to_final(cfg)

    # footstep command replaces twist, first in the manager (obs order: command, head_command, body_command)
    footstep = microduck_mdp.FootstepCommandCfg(
        range_start=FOOTSTEP_RANGE_START,
        range_end=FOOTSTEP_RANGE_END,
        ramp_steps=tuple(i * 24 for i in FOOTSTEP_RAMP_ITERS),
        repeat_prob=FOOTSTEP_REPEAT_PROB,
        neutral_prob=FOOTSTEP_NEUTRAL_PROB,
        nominal_step_time=FOOTSTEP_NOMINAL_STEP_TIME,
        credit_power=FOOTSTEP_CREDIT_POWER,
    )
    if play:
        footstep.ramp_steps = (0, 1)  # full range in play
    commands = {COMMAND_NAME: footstep}
    commands.update({k: v for k, v in cfg.commands.items() if k != "twist"})
    cfg.commands = commands

    for name in ("track_linear_velocity", "track_angular_velocity"):
        cfg.rewards.pop(name)
    cfg.curriculum.pop("standing_envs")  # twist-only (rel_standing_envs)

    # every remaining twist reader → footstep (gait terms only use ‖command‖ > threshold as a "moving" gate)
    for terms in (cfg.rewards, *(g.terms for g in cfg.observations.values())):
        for term in terms.values():
            if term.params.get("command_name") == "twist":
                term.params["command_name"] = COMMAND_NAME

    cfg.rewards["footstep_placement"] = RewardTermCfg(
        func=microduck_mdp.footstep_placement,
        weight=FOOTSTEP_PLACEMENT_WEIGHT,
        params={"command_name": COMMAND_NAME, "pos_scale": FOOTSTEP_PLACEMENT_POS_SCALE,
                "yaw_scale": FOOTSTEP_PLACEMENT_YAW_SCALE},
    )
    cfg.rewards["footstep_swing_progress"] = RewardTermCfg(
        func=microduck_mdp.footstep_swing_progress,
        weight=SWING_PROGRESS_WEIGHT,
        params={"command_name": COMMAND_NAME},
    )
    if GENTLE_RISE_WEIGHT:
        cfg.rewards["gentle_rise"] = RewardTermCfg(func=microduck_mdp.trunk_vertical_accel_penalty,
                                                   weight=GENTLE_RISE_WEIGHT, params={"cap": GENTLE_RISE_CAP})
    cfg.curriculum.pop("action_rate_weight", None)  # the velocity recipe's (pinned at -1.0): replaced below
    if not play:
        for i, (reward, col) in enumerate((("action_rate_l2", 1), ("body_ang_vel", 2))):
            cfg.curriculum[f"smooth_{reward}"] = CurriculumTermCfg(
                func=microduck_mdp.reward_weight,
                params={"reward_name": reward,
                        "weight_stages": [{"step": st[0] * NUM_STEPS_PER_ENV, "weight": st[col]} for st in SMOOTHNESS_STAGES]},
            )
            cfg.rewards[reward].weight = SMOOTHNESS_STAGES[0][col]
    else:
        cfg.rewards["action_rate_l2"].weight = SMOOTHNESS_STAGES[-1][1]
        cfg.rewards["body_ang_vel"].weight = SMOOTHNESS_STAGES[-1][2]
    cfg.rewards["joint_torque_rate_l2"] = RewardTermCfg(func=microduck_mdp.joint_torque_rate_l2, weight=TORQUE_RATE_WEIGHT)
    return cfg


MicroduckFootstepsRlCfg = copy.deepcopy(MicroduckRlCfg)
MicroduckFootstepsRlCfg.experiment_name = "footsteps"
MicroduckFootstepsRlCfg.run_name = "footsteps"
MicroduckFootstepsRlCfg.max_iterations = 2000  # run 5 from run 4; runs 1 and 4: 6000 from velstand; runs 2-3: 3000
