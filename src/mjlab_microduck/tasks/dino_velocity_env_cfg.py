"""DINO feasibility study: can Feetech SCS0009 servos walk a lighter robot?

A stand-in until DINO has its own CAD: Microduck's geometry with every body's
mass and inertia scaled to a target total, SCS0009 servos on every joint, and
8 leg joints driven by the policy (the others held at HOME by MaskedGaussian).
One task per target mass, so train and play always agree on it. See DINO.md.

The servo parameters (robot/scs0009_estimate_m1.json) are NOT measured. They
reproduce the listed 6 V figures (0.226 N.m stall, 100 rpm no-load); friction
and armature are guesses. Good for feasibility, not for sim2real.
"""

from copy import deepcopy
from functools import partial
from pathlib import Path

import mujoco
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from mjlab_microduck import layout
from mjlab_microduck.actuator import FrictionDRBamActuatorCfg
from mjlab_microduck.robot.microduck_constants import FULL_COLLISION, HOME_FRAME, get_walk_spec
from mjlab_microduck.tasks.microduck_velocity_env_cfg import MicroduckRlCfg, make_microduck_velocity_env_cfg

DINO_MASSES_G = (350, 450, 550)

ACTIVE_JOINTS = tuple(f"{side}_{j}" for side in ("left", "right") for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee"))
FROZEN_JOINTS = tuple(n for n in layout.JOINT_NAMES if n not in ACTIVE_JOINTS)

SCS0009_JSON = Path(__file__).resolve().parents[1] / "robot" / "scs0009_estimate_m1.json"
SCS0009_STALL_NM = 0.226  # listed, 6 V
SCS0009_RATED_NM = 0.074  # listed continuous torque, 6 V

scs0009_actuators = FrictionDRBamActuatorCfg(
    json_path=str(SCS0009_JSON),
    target_names_expr=(r"^(?!passive_).*",),
    # In XL330 gain units (the control law is borrowed from it). Gives about the
    # same joint stiffness as Microduck's XL330s (~1.2 N.m/rad); the real SCS0009
    # gain scale is unknown.
    kp_fw=900.0,
    vin_range=(5.7, 6.1),  # regulated 6 V supply
    vin_drop_gain_range=(0.0, 0.2),
    vin_min=5.5,
    delay_min_lag=3,
    delay_max_lag=6,
)


def get_dino_spec(mass_kg: float) -> mujoco.MjSpec:
    """The walk model with all masses and inertias scaled to ``mass_kg`` in total."""
    spec = get_walk_spec()
    scale = mass_kg / sum(b.mass for b in spec.bodies)
    for body in spec.bodies:
        body.mass *= scale
        body.inertia = body.inertia * scale
        body.fullinertia = body.fullinertia * scale
    return spec


def make_dino_velocity_env_cfg(mass_g: int, play: bool = False):
    cfg = make_microduck_velocity_env_cfg(play=play)
    cfg.scene.entities = {
        "robot": EntityCfg(
            spec_fn=partial(get_dino_spec, mass_g / 1000.0),
            init_state=HOME_FRAME,
            collisions=(FULL_COLLISION,),
            articulation=EntityArticulationInfoCfg(
                actuators=(scs0009_actuators,), soft_joint_pos_limit_factor=0.9
            ),
        )
    }
    # Head and mouth are frozen: keep their command slots (obs layout) but do not
    # reward tracking, and keep the head commands at their small initial ranges.
    for name in ("head_pose_tracking", "head_pose_bias", "mouth_tracking"):
        cfg.rewards[name].weight = 0.0
    for name in ("head_pose_range", "head_pose_bias_weight"):
        del cfg.curriculum[name]
    return cfg


def make_dino_rl_cfg(mass_g: int):
    cfg = deepcopy(MicroduckRlCfg)
    cfg.actor.distribution_cfg = {
        "class_name": "mjlab_microduck.masked_gaussian:MaskedGaussian",
        "frozen": tuple(layout.JOINT_NAMES.index(n) for n in FROZEN_JOINTS),
        "init_std": 1.0,
        "std_type": "scalar",
    }
    cfg.experiment_name = f"dino_scs0009_{mass_g}g"
    cfg.run_name = cfg.experiment_name
    cfg.max_iterations = 4000
    return cfg
