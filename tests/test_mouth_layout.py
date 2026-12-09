"""The 2026-12 mouth layout: 15 servo joints (mouth at 9), 65-D obs -> 15 actions,
and the function-preserving extension of legacy 61 -> 14 checkpoints.

CPU only, no simulation. Locks in:
  - every robot model's servo joints are layout.JOINT_NAMES, in order;
  - the legacy <-> new obs/action index maps skip exactly the mouth columns;
  - legacy_ckpt extends a network without changing what it computes;
  - the critic term mapping (per obs term, mouth command dropped);
  - every microduck task puts the mouth command LAST in its actor obs, with a
    mouth command and a mouth tracking reward;
  - the symmetry tables mirror the 65-D layout (mouth sagittal).
"""

import mujoco
import pytest
import torch

import mjlab_microduck.tasks  # noqa: F401  (registers tasks)
from mjlab.tasks.registry import list_tasks, load_env_cfg
from mjlab_microduck import layout, legacy_ckpt
from mjlab_microduck.robot import microduck_constants as mc


@pytest.mark.parametrize("spec_fn", [
    mc.get_walk_spec, mc.get_standup_spec, mc.get_allcollisions_spec, mc.get_allcollisions_backlash_spec,
    mc.get_walk_rollers_spec,
])
def test_every_model_has_the_layout_servo_joints(spec_fn):
    m = spec_fn().compile()
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)]
    servo = [n for n in names if n != "trunk_base_freejoint" and not n.startswith("passive_")]
    assert tuple(servo) == layout.JOINT_NAMES
    acts = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
    assert tuple(acts) == layout.JOINT_NAMES  # action order = servo order


def test_layout_indices():
    assert layout.N_JOINTS == 15 and layout.MOUTH == 9 and layout.JOINT_NAMES[9] == "mouth"
    assert layout.LEGS == (0, 1, 2, 3, 4, 10, 11, 12, 13, 14) and layout.NECK == (5, 6, 7, 8)
    assert layout.OBS["twist"] == (51, 54) and layout.OBS["body_pose"] == (58, 64) and layout.OBS["mouth"] == (64, 65)
    assert layout.OBS_LEN == 65 and layout.LEGACY_OBS_LEN == 61
    # legacy map skips exactly the mouth's pos / vel / last action and the mouth command
    skipped = sorted(set(range(65)) - set(layout.legacy_obs_index()))
    assert skipped == [6 + 9, 21 + 9, 36 + 9, 64]
    assert layout.legacy_action_index() == [i for i in range(15) if i != 9]


def _legacy_net(in_dim=61, out_dim=14, seed=0):
    g = torch.Generator().manual_seed(seed)
    sd = {
        "obs_normalizer._mean": torch.randn(1, in_dim, generator=g),
        "obs_normalizer._var": torch.rand(1, in_dim, generator=g) + 0.5,
        "obs_normalizer.count": torch.tensor(1000),
        "mlp.0.weight": torch.randn(32, in_dim, generator=g), "mlp.0.bias": torch.randn(32, generator=g),
        "mlp.2.weight": torch.randn(16, 32, generator=g), "mlp.2.bias": torch.randn(16, generator=g),
        "mlp.4.weight": torch.randn(out_dim, 16, generator=g), "mlp.4.bias": torch.randn(out_dim, generator=g),
    }
    sd["obs_normalizer._std"] = sd["obs_normalizer._var"].sqrt()
    if out_dim == 14:
        sd["distribution.std_param"] = torch.rand(out_dim, generator=g)
    return sd


def _forward(sd, x):
    x = (x - sd["obs_normalizer._mean"]) / (sd["obs_normalizer._std"] + 1e-2)
    x = torch.nn.functional.elu(x @ sd["mlp.0.weight"].T + sd["mlp.0.bias"])
    x = torch.nn.functional.elu(x @ sd["mlp.2.weight"].T + sd["mlp.2.bias"])
    return x @ sd["mlp.4.weight"].T + sd["mlp.4.bias"]


def test_actor_extension_is_function_preserving():
    old = _legacy_net()
    assert legacy_ckpt.is_legacy_actor(old)
    new = legacy_ckpt.extend_actor(old)
    assert not legacy_ckpt.is_legacy_actor(new)
    x_new = torch.randn(128, 65) * 3          # mouth columns random too: they must not matter
    x_old = x_new[:, layout.legacy_obs_index()]
    y_old, y_new = _forward(old, x_old), _forward(new, x_new)
    assert torch.allclose(y_new[:, layout.legacy_action_index()], y_old, atol=1e-5)
    assert torch.all(y_new[:, layout.MOUTH] == 0)  # mouth action = HOME
    assert new["distribution.std_param"][layout.MOUTH] == old["distribution.std_param"].median()
    _, idx, _, oidx = legacy_ckpt.actor_maps()
    assert legacy_ckpt.verify_extension(old, new, idx, oidx) < 1e-5


def test_critic_term_mapping():
    # a critic group shaped like velstand's: per-joint terms grow by one, mouth_command is new
    names = ["base_lin_vel", "base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions",
             "command", "head_command", "body_command", "mouth_command", "foot_height"]
    dims = [3, 3, 3, 15, 15, 15, 3, 4, 6, 1, 2]
    new_dim, idx = legacy_ckpt.group_legacy_index(names, dims)
    assert new_dim == sum(dims) and len(idx) == sum(dims) - 4
    old = _legacy_net(in_dim=len(idx), out_dim=1)
    new = legacy_ckpt.extend_state_dict(old, new_dim, idx)
    x = torch.randn(64, new_dim)
    assert torch.allclose(_forward(new, x), _forward(old, x[:, idx]), atol=1e-5)


def test_a_new_layout_checkpoint_is_not_extended():
    assert not legacy_ckpt.is_legacy_actor(legacy_ckpt.extend_actor(_legacy_net()))
    assert not legacy_ckpt.is_legacy_actor({"something": torch.zeros(1)})


_MICRODUCK_TASKS = [t for t in list_tasks() if "MicroDuck" in t]
# Tasks whose policy drives the mouth itself (exported with `--mouth policy`): they keep the mouth command obs slot
# but do not track it.
_POLICY_OWNED_MOUTH_TASKS = {"Mjlab-ObjectGrasp-Flat-MicroDuck"}


@pytest.mark.parametrize("task", _MICRODUCK_TASKS)
def test_every_task_has_the_mouth_command_last(task):
    cfg = load_env_cfg(task)
    actor_terms = list(cfg.observations["actor"].terms)
    assert actor_terms[-2:] == ["body_command", "mouth_command"], actor_terms
    assert "mouth" in cfg.commands
    lo, hi = cfg.commands["mouth"].ranges[0]
    assert (lo, hi) == pytest.approx((layout.MOUTH_CLOSED, layout.MOUTH_OPEN))
    if task in _POLICY_OWNED_MOUTH_TASKS:
        assert "mouth_tracking" not in cfg.rewards   # the slot stays (layout), the policy decides when to bite
    else:
        assert cfg.rewards["mouth_tracking"].weight > 0


def test_symmetry_tables_mirror_the_65d_layout():
    from mjlab_microduck.tasks import symmetry as sym
    perm, sign = torch.tensor(sym._OBS_PERM), torch.tensor(sym._OBS_SIGN)
    x = torch.randn(8, layout.OBS_LEN)
    once = x[:, perm] * sign
    assert torch.allclose(once[:, perm] * sign, x)  # mirroring twice is the identity
    for block in ("joint_pos", "joint_vel", "last_action"):
        m = layout.OBS[block][0] + layout.MOUTH
        assert sym._OBS_PERM[m] == m and sym._OBS_SIGN[m] == 1.0  # mouth is sagittal
    assert sym._OBS_PERM[64] == 64 and sym._OBS_SIGN[64] == 1.0
    assert sym._JOINT_PERM[layout.LEFT_LEG[0]] == layout.RIGHT_LEG[0]


def test_mouth_frozen_switch_pins_the_command_at_home():
    import subprocess, sys, os
    probe = ("import mjlab_microduck.tasks\n"
             "from mjlab_microduck.tasks.microduck_velstand_env_cfg import make_microduck_velstand_env_cfg\n"
             "c = make_microduck_velstand_env_cfg().commands['mouth']\n"
             "print('RES', c.ranges, c.zero_command_prob)\n")
    env = {**os.environ, "MICRODUCK_MOUTH_FROZEN": "1"}
    out = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=True).stdout
    line = [l for l in out.splitlines() if l.startswith("RES")][-1]
    assert line == "RES ((0.0, 0.0),) 1.0"


def test_mouth_idle_bucket_is_closed():
    cfg = load_env_cfg("Mjlab-VelStand-Flat-MicroDuck")
    m = cfg.commands["mouth"]
    assert m.zero_command_prob > 0
    assert m.idle_value == pytest.approx((layout.MOUTH_CLOSED - layout.MOUTH_HOME,))
    # head / body keep the all-zero idle
    assert getattr(cfg.commands["head_pose"], "idle_value", None) is None


def test_head_yaw_is_commanded_over_its_full_range_and_left_out_of_the_limit_penalty():
    import re
    cfg = load_env_cfg("Mjlab-VelStand-Flat-MicroDuck")
    final = cfg.curriculum["head_pose_range"].params["range_stages"][-1]["ranges"]
    assert final[2] == pytest.approx((-2.96, 2.96))                    # head_yaw, ±170°
    pat = cfg.rewards["dof_pos_limits"].params["asset_cfg"].joint_names[0]
    assert not re.match(pat, "head_yaw") and not re.match(pat, "passive_head_yaw_backlash")
    assert all(re.match(pat, n) for n in layout.JOINT_NAMES if n != "head_yaw")
    m = mujoco.MjModel.from_xml_path(str(mc.MICRODUCK_ALLCOLLISIONS_XML))
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "head_yaw")
    assert m.jnt_range[j][1] >= 2.96                                  # the joint really reaches it


def test_mouth_tracking_has_a_fine_component():
    cfg = load_env_cfg("Mjlab-VelStand-Flat-MicroDuck")
    p = cfg.rewards["mouth_tracking"].params
    assert p["std"] == 0.15 and p["fine_std"] == pytest.approx(0.035)


def _joint_tables():
    from mjlab_microduck.tasks import microduck_roulade_env_cfg as ro
    from mjlab_microduck.tasks import microduck_sitstand_env_cfg as ss
    from mjlab_microduck.tasks import microduck_standup_env_cfg as su
    from mjlab_microduck.tasks import microduck_velstand_env_cfg as vs
    return {"sitstand SITTING_TARGET_OVERRIDES": ss.SITTING_TARGET_OVERRIDES,
            "standup SITTING_JOINT_OVERRIDES": su.SITTING_JOINT_OVERRIDES,
            "velstand SIT_JOINT_OVERRIDES": vs.SIT_JOINT_OVERRIDES,
            "roulade TUCK_OVERRIDES": ro.TUCK_OVERRIDES}


@pytest.mark.parametrize("name", list(_joint_tables()))
def test_joint_tables_mirror_left_and_right(name):
    """Every per-joint pose table names the same leg joints on both sides with mirrored values
    (HOME has mirrored signs). A raw index shifted by the mouth (2026-12: sitstand, standup and
    roulade put the right leg's targets one joint off) breaks the mirror."""
    table = {layout.JOINT_NAMES[i]: v for i, v in _joint_tables()[name].items()}
    assert "mouth" not in table
    left = {k.removeprefix("left_"): v for k, v in table.items() if k.startswith("left_")}
    right = {k.removeprefix("right_"): v for k, v in table.items() if k.startswith("right_")}
    assert left.keys() == right.keys(), (name, table)
    for joint, v in left.items():
        assert right[joint] == pytest.approx(-v), (name, joint)


def test_the_sit_tables_agree():
    t = _joint_tables()
    assert t["sitstand SITTING_TARGET_OVERRIDES"] == t["standup SITTING_JOINT_OVERRIDES"] == t["velstand SIT_JOINT_OVERRIDES"]
