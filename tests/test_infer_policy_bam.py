"""infer_policy.py drives the CPU MuJoCo rehearsal with the SAME BAM M6 actuator
the policies are trained against in warp (bam.mujoco.MujocoController on a
motor-converted model). These tests lock the two halves together:

* the script's hardcoded BAM constants mirror ``_BAM_ACTUATOR_KWARGS`` in
  microduck_constants (not imported there to keep the script torch/warp-free);
* the motor conversion matches what ``bam.mjlab.BamActuator.edit_spec`` does
  (torque motors, voltage-bounded forcerange, armature, zeroed XML friction,
  stiff friction constraint) and a step loop runs with a live friction budget;
* the BAM command delay (physics steps) matches training's;
* the metal-gear joints get the ``xl330m288t-MG`` model (with its 1 A supply
  current limit) and the others the plastic-gear ``xl330`` one.
"""

import importlib.util
from pathlib import Path

import mujoco
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def ip():
    spec = importlib.util.spec_from_file_location(
        "infer_policy", REPO / "scripts" / "infer_policy.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cpu_bam_constants_mirror_training_cfg(ip):
    from bam.mjlab import BamActuator
    from mjlab_microduck.robot.microduck_constants import (
        _BAM_ACTUATOR_KWARGS as k,
        METAL_GEAR_PER_JOINT_MOTORS,
    )

    assert ip.BAM_MOTOR_NAME == k["motor_name"]
    assert ip.BAM_MODEL == k["model"]
    assert ip.BAM_KP_FW == k["kp_fw"]
    assert ip.BAM_VIN_RANGE == k["vin_range"]
    assert ip.BAM_VIN_DROP_GAIN_RANGE == k["vin_drop_gain_range"]
    assert ip.BAM_VIN_MIN == k["vin_min"]
    assert ip.BAM_MAX_CURRENT == k.get("max_current")
    # The training default (metal gears; MICRODUCK_PLASTIC_GEARS=1 → () there,
    # --plastic-gears here).
    assert ip.BAM_PER_JOINT_MOTORS == METAL_GEAR_PER_JOINT_MOTORS
    assert ip.BAM_DELAY_MIN_LAG == k["delay_min_lag"]
    assert ip.BAM_DELAY_MAX_LAG == k["delay_max_lag"]
    assert ip.BAM_STIFF_SOLREF_FRICTION == BamActuator._STIFF_SOLREF_FRICTION
    assert ip.BAM_STIFF_SOLIMP_FRICTION == BamActuator._STIFF_SOLIMP_FRICTION


@pytest.fixture(scope="module")
def bam_sim(ip):
    bam_model = ip.load_bam_model(ip.BAM_KP_FW, 7.4, ip.BAM_MAX_CURRENT)
    model, data, ctrl, names = ip.load_mujoco_with_bam(
        str(REPO / ip.MICRODUCK_XML), bam_model, 0.005, 0.1, ip.BAM_VIN_MIN
    )
    return ip, bam_model, model, data, ctrl, names


def test_actuators_converted_like_warp(bam_sim):
    ip, bam_model, model, data, ctrl, names = bam_sim
    m = ctrl.model  # per-joint parameter arrays, in actuator order
    kt, R = np.asarray(m.kt.value), np.asarray(m.R.value)
    assert len(names) == 15 and model.nu == 15  # mouth included since 2026-12
    assert not any(n.startswith("passive_") for n in names)
    # Torque motors: ctrl is the BAM torque, no MuJoCo PD left over.
    assert (model.actuator_gaintype == mujoco.mjtGain.mjGAIN_FIXED).all()
    assert (model.actuator_biastype == mujoco.mjtBias.mjBIAS_NONE).all()
    assert np.allclose(model.actuator_gainprm[:, 0], 1.0)
    # (set_to_motor leaves the old PD biasprm bytes behind; inert under BIAS_NONE,
    # exactly as in warp's edit_spec.)
    assert (model.actuator_forcelimited == 1).all()
    assert np.allclose(model.actuator_forcerange[:, 1], (7.4 * kt / R).max())
    dofs = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    assert np.allclose(model.dof_armature[dofs], m.actuator.get_extra_inertia())
    assert np.allclose(model.dof_solref[dofs], ip.BAM_STIFF_SOLREF_FRICTION)
    assert np.allclose(model.dof_solimp[dofs], ip.BAM_STIFF_SOLIMP_FRICTION)
    assert m.actuator.kp == ip.BAM_KP_FW
    assert m.actuator.max_current is None  # no extra phase-current limiter


def test_metal_gear_joints_get_their_own_servo_model(bam_sim):
    from bam.model import load_model
    from mjlab_microduck.bam_servos import NO_CURRENT_LIMIT

    ip, bam_model, model, data, ctrl, names = bam_sim
    m = ctrl.model
    joints = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        for j in model.actuator_trnid[:, 0]
    ]
    metal = {"left_hip_pitch", "right_hip_pitch", "left_knee", "right_knee", "neck_pitch"}
    assert metal <= set(joints)
    mg = load_model(motor_name="xl330m288t-MG", model=ip.BAM_MODEL)
    pg = load_model(motor_name="xl330", model=ip.BAM_MODEL)
    for i, joint in enumerate(joints):
        ref = mg if joint in metal else pg
        for key in ("kt", "R", "armature", "friction_base", "load_friction_motor_stribeck"):
            assert np.isclose(m.get_parameters()[key].value[i], ref.get_parameters()[key].value), (joint, key)
        assert m.current_limit.value[i] == (1.0 if joint in metal else NO_CURRENT_LIMIT)

    # The limiter holds a metal-gear joint's supply current at 1 A and never
    # touches a plastic-gear one (same command, same state for every joint).
    act = m.actuator
    n = len(joints)
    # 3 rad of error asks for full duty, well past the 1 A limit at stall.
    act.compute_control(np.full(n, 3.0), np.zeros(n), np.zeros(n), 0.005)
    duty = act.duty_cycle
    supply = np.abs(duty) * (duty * act.vin) / np.asarray(m.R.value)
    for i, joint in enumerate(joints):
        if joint in metal:
            assert np.isclose(supply[i], 1.0)
        else:
            assert np.isclose(duty[i], min(1.0, 3.0 * act.kp * act.error_gain))


def test_bam_step_loop_runs_with_live_friction(bam_sim):
    ip, bam_model, model, data, ctrl, names = bam_sim
    fj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")
    qa = model.jnt_qposadr[fj]
    mujoco.mj_resetData(model, data)
    data.qpos[qa + 2] = 0.125
    data.qpos[qa + 3 : qa + 7] = [1, 0, 0, 0]
    jq = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    home = np.array([ip.DEFAULT_POSE_BY_NAME[n] for n in names])
    data.qpos[jq] = home
    ctrl.reset(data.qpos)
    ctrl.q_target[:] = home
    mujoco.mj_forward(model, data)
    dofs = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    for _ in range(100):
        ctrl.update()
        mujoco.mj_step(model, data)
    assert not np.isnan(data.qpos).any()
    limit = model.actuator_forcerange[0, 1]
    assert (np.abs(data.ctrl) <= limit + 1e-9).all()  # ctrl IS the motor torque
    assert (model.dof_frictionloss[dofs] > 0).all()  # BAM budget written every step
    assert np.allclose(model.dof_damping[dofs], ctrl.model.friction_viscous.value)


def test_bam_command_delay_matches_training_lag(ip):
    """Each physics step the controller gets the command from 3-6 steps earlier."""
    class Ctrl:
        q_target = np.zeros(1)

    delay = ip.BamCommandDelay(ip.BAM_DELAY_MIN_LAG, ip.BAM_DELAY_MAX_LAG, seed=0)
    delay.reset(np.zeros(1))
    ctrl, lags = Ctrl(), []
    for step in range(1, 400):
        delay.command = np.array([float(step)])
        delay.apply(ctrl)
        if step > ip.BAM_DELAY_MAX_LAG:
            lags.append(step - int(ctrl.q_target[0]))
    assert set(lags) == set(range(ip.BAM_DELAY_MIN_LAG, ip.BAM_DELAY_MAX_LAG + 1))


def test_metal_gears_on_exactly_the_five_production_joints(ip, bam_sim):
    from mjlab_microduck import bam_servos
    *_, names = bam_sim
    motors = dict(zip(names, bam_servos.joint_motor_names(
        names, ip.BAM_MOTOR_NAME, ip.BAM_PER_JOINT_MOTORS)))
    metal = sorted(j for j, m in motors.items() if m == "xl330m288t-MG")
    assert metal == sorted(["left_hip_pitch", "right_hip_pitch", "left_knee",
                            "right_knee", "neck_pitch"])
    assert all(m == "xl330" for j, m in motors.items() if j not in metal)


def test_plastic_gears_flag_uses_xl330_everywhere(ip):
    bam_model = ip.load_bam_model(ip.BAM_KP_FW, 7.4, ip.BAM_MAX_CURRENT)
    _, _, ctrl, names = ip.load_mujoco_with_bam(
        str(REPO / ip.MICRODUCK_XML), bam_model, 0.005, 0.1, ip.BAM_VIN_MIN,
        per_joint_motors=(),
    )
    assert len(names) == 15
    # Every per-joint parameter equals the plastic-gear xl330 value.
    for key, p in ctrl.model.get_parameters().items():
        ref = bam_model.get_parameters()[key].value
        assert np.allclose(np.asarray(p.value, dtype=float), ref), key
