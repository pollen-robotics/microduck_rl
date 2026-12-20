"""infer_policy.py rehearses the daemon's mouth ownership (ONNX metadata `mouth`): under "robot"
(the default, and every export before 2026-12-08) the policy's mouth action is replaced by the one
that puts the mouth at the command, both on the servo and in the fed-back last action; under
"policy" the network's own action 9 drives it."""

import importlib.util
from pathlib import Path

import mujoco
import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def ip():
    spec = importlib.util.spec_from_file_location("infer_policy", REPO / "scripts" / "infer_policy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _policy(path: Path, owner: str | None) -> str:
    """65 -> 15, action j = obs[j] — so the mouth action (9) reads gyro x, 0 at rest, not the
    mouth command: what the robot does with the mouth is then visible in action 9."""
    indices = numpy_helper.from_array(np.arange(15, dtype=np.int64), "indices")
    graph = helper.make_graph(
        [helper.make_node("Gather", ["obs", "indices"], ["actions"], axis=1)], "policy",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 65])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 15])],
        initializer=[indices],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    if owner is not None:
        model.metadata_props.add(key="mouth", value=owner)
    onnx.save(model, str(path))
    return str(path)


def _run(ip, onnx_path: str, override=None):
    model = mujoco.MjModel.from_xml_path(str(REPO / ip.MICRODUCK_XML))
    data = mujoco.MjData(model)
    p = ip.PolicyInference(model, data, walking_onnx_path=onnx_path, action_scale=0.5,
                           new_cmd_obs=True, mouth_owner=override)
    p.set_mouth(0.3)
    return p, p.infer()


@pytest.mark.parametrize("owner", [None, "robot"])
def test_a_robot_owned_mouth_follows_the_command(ip, tmp_path, owner):
    p, action = _run(ip, _policy(tmp_path / "p.onnx", owner))
    assert p.mouth_slot == 9
    assert action[9] * 0.5 == pytest.approx(0.3), "the servo gets the command"
    assert p.last_action[9] == pytest.approx(action[9]), "and it is what is fed back"


def test_a_policy_owned_mouth_is_the_networks(ip, tmp_path):
    _, action = _run(ip, _policy(tmp_path / "p.onnx", "policy"))
    assert action[9] * 0.5 != pytest.approx(0.3)
    _, action = _run(ip, _policy(tmp_path / "q.onnx", None), override="policy")
    assert action[9] * 0.5 != pytest.approx(0.3), "--mouth-owner policy overrides the file"


def test_an_unknown_owner_is_refused(ip, tmp_path):
    with pytest.raises(ValueError, match="mouth"):
        _run(ip, _policy(tmp_path / "p.onnx", "daemon"))
