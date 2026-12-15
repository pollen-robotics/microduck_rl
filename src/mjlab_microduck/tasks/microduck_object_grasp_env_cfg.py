"""Microduck object grasp: pick a small object off the floor with the beak, end standing with it in the mouth.

Less explicit than the 2026-10 ground grasp (phase clock, scripted mouth, slewed approach target, blind policy):

  - the policy is TOLD where the object is: the twist slot carries the object's position in the robot's heading frame
    when the move starts, [x, y, 0], constant over the episode, with detection noise (GraspTargetCommand). The 65 -> 15
    layout is unchanged; on the robot the runtime measures the offset and triggers the move;
  - the policy OWNS the mouth (action 9; export with ``--mouth policy``). The mouth command slot stays in the obs
    (layout), random and unrewarded, so the network learns to ignore it;
  - no phase, no timeline: the reward is the outcome (object off the floor, between both pads, robot back in its
    standing pose) plus potential-based approach shaping and the physical costs (object pushed, head on the floor,
    targets past the joint ranges, joint overspeed);
  - episodes start standing with the head anywhere (it has been tracking the object).

v3 (2026-12-14, after 72 robot fetches with og7: compact objects 8/10, pens 2-4/10, screwdriver 1/10): the third
twist slot carries the object's long-axis angle (GraspTargetCommand: from the robot's lateral axis, 0 = across the
beak, +-pi/2 = pointing ahead, wrapped to [-pi/2, pi/2), compact objects 0), and the shapes include pens, markers, a
screwdriver, an XL330 and a roller wheel (robot/grasp.py). The runtime picks a standing place that makes the angle
small, so 75% of the episodes lie within +-35 deg; detection noise 10 deg, 90 deg flips on near-square footprints.
The x, y command stays the detector's box centre: on the screwdriver that point lies on the handle (bounding-box
centre), so the policy aims there; it cannot tell which end is the handle. Trained as a warm start from og7
(scripts/object_grasp_v3_seed.py makes the seed checkpoint: og7 never saw a non-zero angle, so its normaliser had
zero variance on that input) with every og7 curriculum at its final stage.

Model: robot/grasp.py (ground-contact robot with box beak collisions an object can enter). Built ON the ground-pick
env, so DR / obs noise / delays / BAM are the family's. Sticky friction (elliptic cone, impratio 10): with MuJoCo's
default cone a pinched block slides out of the beak (hold test, 2026-12-09: lost in < 3 s vs 1-4 mm of slip).
"""

import copy
import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs import mdp as mdp_base
from mjlab.managers import (
    TerminationTermCfg,
    CurriculumTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp

from mjlab_microduck import layout as _layout
from mjlab_microduck.robot.grasp import (
    GRASP_OBJECTS,
    grasp_object_cfgs,
    HEAD_BODY,
    JAW_BODY,
    MICRODUCK_GRASP_ROBOT_CFG,
    get_grasp_spec,
)
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velstand_env_cfg import _collapse_curricula_to_final
from mjlab_microduck.tasks.microduck_ground_pick_env_cfg import (
    MicroduckGroundPickRlCfg,
    make_microduck_ground_pick_env_cfg,
)

EPISODE_LENGTH_S = 6.0

# ── Object placement (robot heading frame, from the trunk origin) ──────────────
# The 2026-10 pose study put the lips 8-11.5 cm in front of the feet in a balanced crouch; start on that spot and
# widen once the grasp exists (steps = iterations x 24).
OBJECT_RANGE_STAGES = [
    {"step": 0, "x_range": (0.09, 0.11), "y_range": (-0.01, 0.01)},
    {"step": 1000 * 24, "x_range": (0.08, 0.12), "y_range": (-0.02, 0.02)},
    {"step": 2000 * 24, "x_range": (0.07, 0.13), "y_range": (-0.03, 0.03)},
]
OBJECT_MISS_PROB = 0.15                  # share of episodes told a position up to OBJECT_MISS_NOISE off
OBJECT_MISS_NOISE = 0.05
OBJECT_OBS_NOISE = 0.020                 # [m] uniform, per axis: what the policy is told vs where the object is
OBJECT_HALF_SCALE = {0: (0.7, 1.3), 1: (0.7, 1.3), 2: (0.6, 1.3)}   # x nominal 1.0 x 1.0 x 0.8 cm half-extents
OBJECT_MASS_SCALE = (0.4, 2.0)           # x 12 g
OBJECT_FRICTION = (0.8, 1.4)             # the pads' 1.5 wins on beak contacts (max rule); this is the floor's side

# ── Orientation (v3) ───────────────────────────────────────────────────────────
ANGLE_NEAR = math.radians(35.0)          # the runtime aims for a small angle ...
ANGLE_NEAR_PROB = 0.75                   # ... so most episodes lie within +-ANGLE_NEAR, the rest anywhere
ANGLE_NOISE_STD = math.radians(10.0)     # detection error on the told angle (Gaussian, clipped)
ANGLE_NOISE_MAX = math.radians(30.0)
COMPACT_ANGLE_PROB = 0.3                 # compact shapes are told 0, or (this share) a random angle that must not matter
FEET_CLEAR_X = 0.045                     # [m] ahead of the trunk origin: the toes reach x = 0.035 at HOME
# Warm start from og7 (MICRODUCK_WARM_START=1 restarts the step counter at 0): every curriculum of og7 is pinned at
# its final stage, the stage og7 was trained under (AGENTS.md "Warm start != resume").
WARM_START_FINAL_STAGES = True

# ── Start pose ─────────────────────────────────────────────────────────────────
RESET_JOINT_NOISE = 0.10                 # rad, all joints (the stand net settles up to 0.14 rad off HOME)
HEAD_RESET_RANGES = {                    # rad, offset from HOME: the head was tracking the object
    "neck_pitch": (-0.3, 0.5),
    "head_pitch": (-0.3, 0.6),
    "head_yaw": (-0.5, 0.5),
    "head_roll": (-0.2, 0.2),
}

# ── Rewards ────────────────────────────────────────────────────────────────────
HELD_STANDING_WEIGHT = 15.0              # per second held; x0.3 in a crouch, x1 standing
LIFT_WEIGHT = 6.0
# Lift pays up to this height: the beak pads are ~0.22 m up when standing, so the pay keeps rising all the way up
# (0.04 in og1-og3 saturated in the crouch).
LIFT_FULL_M = 0.15
PINCH_WEIGHT = 2.0
REACH_WEIGHT = 10.0                      # total over one approach (potential-based)
MOUTH_READY_WEIGHT = 1.0
# Self-negating: -mean |joint speed| while holding, upright. og5 oscillated at 0.8 rad/s after iteration 2250; at this
# weight that costs 2.4/s against 15/s for holding, a calm stand (0.03 rad/s) 0.1/s.
HELD_STILL_WEIGHT = 3.0
# Standing again after STAND_AFTER_S, object or not: 4/s against 15/s for holding, so a miss ends on its feet and
# not trying stays the worse deal (og7, after the first robot test).
STAND_AFTER_WEIGHT = 4.0
# v3c: the object centred between the pads when they first close on it. Paid once per episode: weight x Gaussian
# (std CENTRE_STD); 20 = 1.3 s of holding standing, against ~50 for a whole held episode.
CENTRE_WEIGHT = 20.0
CENTRE_STD = 0.008
# v3c: the trunk starts turned relative to the feet in half of the episodes (shared hip-yaw offset, rad).
HIP_YAW_BIAS_PROB = 0.5
HIP_YAW_BIAS_MAX = 0.14
STAND_AFTER_S = 2.5
FALL_WEIGHT = -500.0                     # x dt (0.02 s) = -10 per fall (og1 dived at the object for the reach pay)
OBJECT_PUSHED_WEIGHT = 3.0               # self-negating
HEAD_FLOOR_WEIGHT, HEAD_FLOOR_THRESHOLD_N = -1.5, 1.0
JAW_FLOOR_WEIGHT, JAW_FLOOR_THRESHOLD_N = -0.5, 3.0   # the jaw plate may brush the floor
# Overrun tax ramps up: at init std 1.0 the raw targets overrun on every step and -10 was 3/4 of the whole reward in
# the first iterations (smoke test, 2026-12-09). The hard clamp protects the sim meanwhile.
ACTION_OVERRUN_STAGES = [
    {"step": 0, "weight": -2.0},
    {"step": 500 * 24, "weight": -5.0},
    {"step": 1000 * 24, "weight": -10.0},
]
JOINT_OVERSPEED_WEIGHT = 0.15            # self-negating, free below 5 rad/s
TARGET_CLIP_MARGIN = 0.10                # rad: applied targets stay within the joint range + this
# Smoothness comes in after the skill exists (AGENTS: no attempt tax while a hard skill is being explored).
ACTION_RATE_STAGES = [
    {"step": 0, "weight": -0.3},
    {"step": 1000 * 24, "weight": -1.0},
    {"step": 2000 * 24, "weight": -2.0},
]
NECK_ACTION_RATE_WEIGHT = -0.3

_PHASE_TERMS = (
    "mouth_ground_proximity", "mouth_perpendicular_to_ground", "ground_pick_return_pose_legs",
    "ground_pick_return_pose_neck", "return_upright", "neck_vel_descent", "mouth_payload_force",
    "head_impact_penalty",
)


def grasp_joint_limits() -> dict:
    """{servo joint: (lo, hi)} on the grasp model, in layout order."""
    import mujoco

    m = get_grasp_spec().compile()
    return {n: tuple(float(v) for v in m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)])
            for n in _layout.JOINT_NAMES}


def make_microduck_object_grasp_env_cfg(play: bool = False, rough: bool = False) -> ManagerBasedRlEnvCfg:
    assert not rough, "object grasp is flat-floor only"
    cfg = make_microduck_ground_pick_env_cfg(play=play, rough=False)

    # ── Scene: grasp robot (MUST stay the first entity: the base reset writes qpos[:, 0:7]) + the object ──
    cfg.scene.entities = {"robot": MICRODUCK_GRASP_ROBOT_CFG, **grasp_object_cfgs()}
    feet_ground_cfg, self_collision_cfg, _old_head = cfg.scene.sensors

    def obj_contact(name, robot_geom, obj):
        return ContactSensorCfg(
            name=name,
            primary=ContactMatch(mode="geom", pattern=robot_geom, entity="robot"),
            secondary=ContactMatch(mode="body", pattern=obj, entity=obj),
            fields=("found", "force"), reduce="netforce", num_slots=1,
        )

    def floor_contact(name, body, entity, fields):
        return ContactSensorCfg(
            name=name,
            primary=ContactMatch(mode="body", pattern=body, entity=entity),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=fields, reduce="netforce", num_slots=1,
        )

    cfg.scene.sensors = (
        feet_ground_cfg, self_collision_cfg,
        floor_contact("head_floor_contact", HEAD_BODY, "robot", ("found", "force")),
        floor_contact("jaw_floor_contact", JAW_BODY, "robot", ("found", "force")),
        # per shape: <entity>_floor_contact / _jaw_contact / _upper_contact (mdp.grasp_state reads the active one)
        *[sensor for o in GRASP_OBJECTS for sensor in (
            floor_contact(f"{o}_floor_contact", o, o, ("found",)),
            obj_contact(f"{o}_jaw_contact", "jaw_plate_collision", o),
            obj_contact(f"{o}_upper_contact", "upper_beak_collision", o))],
    )
    cfg.sim.nconmax = 100          # the shapes an env does not use are parked in the air (grasp.PARK_Z)
    cfg.sim.mujoco.cone = "elliptic"
    cfg.sim.mujoco.impratio = 10.0
    cfg.episode_length_s = EPISODE_LENGTH_S

    # ── Actions: 15 servos, targets hard-clamped just outside the joint ranges ──
    limits = grasp_joint_limits()
    jp = cfg.actions["joint_pos"]
    assert isinstance(jp, JointPositionActionCfg)
    jp.clip = {f"^{n}$": (lo - TARGET_CLIP_MARGIN, hi + TARGET_CLIP_MARGIN) for n, (lo, hi) in limits.items()}

    # ── Command: the twist slot tells the policy where the object is ──
    cfg.commands["twist"] = microduck_mdp.GraspTargetCommandCfg()

    # ── Rewards ──
    for name in _PHASE_TERMS:
        cfg.rewards.pop(name)
    # The policy owns the mouth: the command slot stays in the obs (layout), unrewarded.
    cfg.rewards.pop("mouth_tracking")

    cfg.rewards["grasp_held_standing"] = RewardTermCfg(func=microduck_mdp.grasp_held_standing,
                                                       weight=HELD_STANDING_WEIGHT, params={"std": 0.3, "base": 0.3})
    cfg.rewards["grasp_lift"] = RewardTermCfg(func=microduck_mdp.grasp_lift, weight=LIFT_WEIGHT,
                                              params={"max_lift": LIFT_FULL_M})
    cfg.rewards["grasp_pinch"] = RewardTermCfg(func=microduck_mdp.grasp_pinch, weight=PINCH_WEIGHT)
    cfg.rewards["grasp_reach"] = RewardTermCfg(func=microduck_mdp.grasp_reach_progress, weight=REACH_WEIGHT,
                                               params={"max_step": 0.01})
    # A fall ends the episode and costs FALL_WEIGHT x dt once: as much as a whole approach pays.
    cfg.rewards["fall"] = RewardTermCfg(func=mdp.is_terminated, weight=FALL_WEIGHT)
    cfg.rewards["stand_after"] = RewardTermCfg(func=microduck_mdp.grasp_stand_after, weight=STAND_AFTER_WEIGHT,
                                               params={"t_after": STAND_AFTER_S, "std": 0.3})
    cfg.rewards["grasp_centred"] = RewardTermCfg(func=microduck_mdp.grasp_centred_at_closing, weight=CENTRE_WEIGHT,
                                                 params={"std": CENTRE_STD})
    cfg.rewards["held_still"] = RewardTermCfg(func=microduck_mdp.held_stillness_penalty, weight=HELD_STILL_WEIGHT)
    cfg.rewards["grasp_mouth_ready"] = RewardTermCfg(func=microduck_mdp.grasp_mouth_ready, weight=MOUTH_READY_WEIGHT,
                                                     params={"std": 0.05})
    cfg.rewards["object_pushed"] = RewardTermCfg(func=microduck_mdp.object_push_penalty, weight=OBJECT_PUSHED_WEIGHT,
                                                 params={"max_dist": 0.04})
    cfg.rewards["head_floor_impact"] = RewardTermCfg(
        func=microduck_mdp.body_impact_cost, weight=HEAD_FLOOR_WEIGHT,
        params={"sensor_name": "head_floor_contact", "threshold": HEAD_FLOOR_THRESHOLD_N})
    cfg.rewards["jaw_floor_impact"] = RewardTermCfg(
        func=microduck_mdp.body_impact_cost, weight=JAW_FLOOR_WEIGHT,
        params={"sensor_name": "jaw_floor_contact", "threshold": JAW_FLOOR_THRESHOLD_N})
    cfg.rewards["action_overrun"] = RewardTermCfg(
        func=microduck_mdp.action_target_overrun_l1, weight=ACTION_OVERRUN_STAGES[0]["weight"],
        params={"limits": [list(limits[n]) for n in _layout.JOINT_NAMES]})
    cfg.rewards["joint_overspeed"] = RewardTermCfg(func=microduck_mdp.joint_overspeed_penalty,
                                                   weight=JOINT_OVERSPEED_WEIGHT, params={"threshold": 5.0})
    cfg.rewards["action_rate_l2"].weight = ACTION_RATE_STAGES[0]["weight"]
    cfg.rewards["neck_action_rate_l2"].weight = NECK_ACTION_RATE_WEIGHT

    # ── Observations: actor = the family's 65-D (the "command" term now reads the object offset); critic sees more ──
    critic = cfg.observations["critic"].terms
    critic["object_pos"] = ObservationTermCfg(func=microduck_mdp.grasp_object_pos_in_base)
    critic["object_vel"] = ObservationTermCfg(func=microduck_mdp.grasp_object_vel_in_base)
    critic["object_rel_grasp"] = ObservationTermCfg(func=microduck_mdp.object_pos_rel_grasp_point)
    critic["object_size"] = ObservationTermCfg(func=microduck_mdp.object_size_obs)
    critic["grasp_contacts"] = ObservationTermCfg(func=microduck_mdp.grasp_contacts_obs)
    critic["object_axis"] = ObservationTermCfg(func=microduck_mdp.object_axis_obs)   # v3: LAST (seed appends it)

    # ── NaN guard: a diverging OBJECT (not covered by the robot-only nan_state) put NaN in the critic obs and killed
    # og_v3a at iteration 1388. Sanitize both obs groups (that step's NaN become 0) and reset any env whose physics
    # state (all bodies) holds NaN/Inf.
    for grp in ("actor", "critic"):
        cfg.observations[grp].nan_policy = "sanitize"
    cfg.terminations["physics_nan"] = TerminationTermCfg(func=mdp_base.nan_detection, time_out=False)

    # ── Events (run in insertion order: robot resets first, object size before its placement) ──
    cfg.events.pop("sample_mouth_payload")
    cfg.events["reset_robot_joints"].params["position_range"] = (-RESET_JOINT_NOISE, RESET_JOINT_NOISE)
    cfg.events["reset_hip_yaw_bias"] = EventTermCfg(
        func=microduck_mdp.reset_hip_yaw_bias, mode="reset",
        params={"prob": HIP_YAW_BIAS_PROB, "max_bias": HIP_YAW_BIAS_MAX})
    cfg.events["reset_head_pose"] = EventTermCfg(func=microduck_mdp.reset_head_pose_uniform, mode="reset",
                                                 params={"ranges": dict(HEAD_RESET_RANGES)})
    for o, spec in GRASP_OBJECTS.items():
        geom = SceneEntityCfg(o, geom_names=(f"{o}_geom",))
        all_geoms = SceneEntityCfg(o, geom_names=(f"{o}_geom", *[f"{o}_{k}" for k in spec.get("extra", {})]))
        cfg.events[f"{o}_size"] = EventTermCfg(
            func=dr.geom_size, mode="reset",
            params={"asset_cfg": geom, "operation": "scale", "ranges": dict(spec["scale"])})
        cfg.events[f"{o}_mass"] = EventTermCfg(          # mass and inertia scaled together (e^(2 alpha))
            func=dr.pseudo_inertia, mode="reset",
            params={"asset_cfg": SceneEntityCfg(o, body_names=(o,)),
                    "alpha_range": (math.log(OBJECT_MASS_SCALE[0]) / 2.0, math.log(OBJECT_MASS_SCALE[1]) / 2.0)})
        cfg.events[f"{o}_friction"] = EventTermCfg(
            func=dr.geom_friction, mode="reset",
            params={"asset_cfg": all_geoms, "operation": "abs", "axes": [0], "ranges": OBJECT_FRICTION})
    final = OBJECT_RANGE_STAGES[-1] if (play or WARM_START_FINAL_STAGES) else OBJECT_RANGE_STAGES[0]
    cfg.events["reset_object"] = EventTermCfg(
        func=microduck_mdp.reset_grasp_object, mode="reset",
        params={"x_range": final["x_range"], "y_range": final["y_range"], "obs_noise": OBJECT_OBS_NOISE,
                "miss_prob": 0.0 if play else OBJECT_MISS_PROB, "miss_noise": OBJECT_MISS_NOISE,
                "command_name": "twist",
                "angle_near": ANGLE_NEAR, "angle_near_prob": ANGLE_NEAR_PROB, "angle_noise_std": ANGLE_NOISE_STD,
                "angle_noise_max": ANGLE_NOISE_MAX, "compact_angle_prob": 0.0 if play else COMPACT_ANGLE_PROB,
                "feet_clear_x": FEET_CLEAR_X,
                "objects": {o: {"prob": v["prob"], "rest": v["rest"], "lying": v["lying"], "long": v["long"],
                                "flip": v.get("flip", 0.0)} for o, v in GRASP_OBJECTS.items()}})

    # ── Curriculum ──
    cfg.curriculum["action_rate_weight"].params["weight_stages"] = list(ACTION_RATE_STAGES)
    cfg.curriculum["action_overrun_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={"reward_name": "action_overrun", "weight_stages": list(ACTION_OVERRUN_STAGES)})
    if not play:
        cfg.curriculum["object_range"] = CurriculumTermCfg(
            func=microduck_mdp.grasp_object_range_curriculum,
            params={"event_name": "reset_object", "stages": OBJECT_RANGE_STAGES})
    if WARM_START_FINAL_STAGES:
        _collapse_curricula_to_final(cfg)
    return cfg


MicroduckObjectGraspRlCfg = copy.deepcopy(MicroduckGroundPickRlCfg)
MicroduckObjectGraspRlCfg.algorithm.symmetry_cfg = None
MicroduckObjectGraspRlCfg.experiment_name = "object_grasp"
MicroduckObjectGraspRlCfg.max_iterations = 3000
MicroduckObjectGraspRlCfg.run_name = "og_v3"
