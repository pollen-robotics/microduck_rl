"""`uv run publish` writes what the microduck daemon loads — schema 2, checked before upload.

The daemon (`pollen-robotics/microduck`) refuses a policy whose manifest disagrees with its
`duck_ipc_proto` constants, refuses at load a graph that is not 61 -> 14, and turns only a
constant-command `episodic` entry into a skill. These tests pin that this side writes exactly
that, on CPU, without mjlab.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from mjlab_microduck.publish import manifest as m

_ROOT = Path(__file__).resolve().parents[1]

# `RemiFabre/microduck-flamingo-cycle`'s manifest as published — the community convention this
# schema had to stay compatible with, verbatim except for trimmed prose.
FLAMINGO = {
    "schema_version": 2,
    "model_api": 1,
    "name": "flamingo-cycle",
    "kind": "perpetual",
    "obs_len": 61,
    "action_len": 14,
    "action_scale": 1.0,
    "entry_pose": "standing",
    "duration_s": None,
    "description": "Stand on one foot, either side, on command: twist = [flag, side, 0].",
    "command": {
        "twist": ["flag: 0 = two feet, 1 = one foot", "side: +1 right down, -1 left down", "unused"],
        "head": "unused (zeros)",
        "body": "unused (zeros)",
        "idle": [0, 0, 0],
    },
    "robot": {"model": "microduck", "hw_rev": 1, "servos": "xl330", "control_hz": 50},
    "training": {"task_id": "Mjlab-FlamingoCycleHard-Flat-MicroDuck"},
}

# The official set, as uploaded 2026-09-02 (schema 2).
OFFICIAL_SET = {
    "schema_version": 2,
    "model_api": 1,
    "obs_len": 61,
    "action_len": 14,
    "robot": {"model": "microduck", "hw_rev": 1, "servos": "xl330", "control_hz": 50},
    "policies": [
        {"file": "alpha_walking.onnx", "kind": "perpetual"},
        {"file": "alpha_sitstand.onnx", "name": "sitstand", "kind": "scripted",
         "command": {"encoding": "posture_flag", "sit": 1.0, "stand": 0.0, "idle": [0, 0, 0]},
         "ramp_s": 2.0, "unwind_s": 1.0},
        {"file": "alpha_ground_pick.onnx", "name": "ground_pick", "kind": "episodic",
         "duration_s": 2.8, "command": {"encoding": "phase", "period_s": 4.0, "end_phase": 0.7}},
        {"file": "roulade.onnx", "kind": "episodic", "duration_s": 1.0, "chain": True},
    ],
}


def _tiny_policy(path: Path, obs_len: int = m.OBS_LEN, action_len: int = m.ACTION_LEN) -> Path:
    """A one-layer 'policy' with the daemon's shape, so the ONNX checks run without torch."""
    rng = np.random.default_rng(0)
    w = numpy_helper.from_array(rng.normal(0, 0.1, (obs_len, action_len)).astype(np.float32), "W")
    node = helper.make_node("MatMul", ["obs", "W"], ["actions"])
    graph = helper.make_graph(
        [node], "policy",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, obs_len])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, action_len])],
        initializer=[w],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return path


# -- the numbers the daemon refuses on -------------------------------------------------------


def test_constants_are_the_daemons():
    """`duck_ipc_proto`: 65 -> 15 since the 2026-12 mouth (legacy 61 -> 14 still accepted),
    ROBOT_MODEL microduck. A drift here is a refusal on every robot, before the download."""
    from mjlab_microduck import layout
    assert (m.OBS_LEN, m.ACTION_LEN) == (layout.OBS_LEN, layout.ACTION_LEN) == (65, 15)
    assert (m.LEGACY_OBS_LEN, m.LEGACY_ACTION_LEN) == (layout.LEGACY_OBS_LEN, layout.LEGACY_ACTION_LEN) == (61, 14)
    assert m.ROBOT["model"] == "microduck"
    assert m.MODEL_API == m.MOUTH_MODEL_API == 3 and m.LEGACY_MODEL_API == 1  # robotd MODEL_API
    assert m.SCHEMA_VERSION == 2


def test_publish_is_a_declared_script():
    scripts = tomllib.loads((_ROOT / "pyproject.toml").read_text())["project"]["scripts"]
    assert scripts["publish"] == "mjlab_microduck.publish.cli:main"


# -- both shapes validate ----------------------------------------------------------------------


def test_the_flamingo_manifest_is_schema_2_and_valid():
    m.validate_manifest(FLAMINGO)


def test_the_official_set_validates_per_entry():
    m.validate_manifest(OFFICIAL_SET)
    broken = json.loads(json.dumps(OFFICIAL_SET))
    broken["policies"][3]["duration_s"] = None  # roulade: episodic constant with no length
    with pytest.raises(m.ManifestError, match="duration_s"):
        m.validate_manifest(broken)


@pytest.mark.parametrize(
    "bad, why",
    [
        ({"obs_len": 51}, "obs_len"),
        ({"action_len": 12}, "action_len"),
        ({"model_api": 4}, "model_api"),
        ({"obs_len": 65, "action_len": 15, "model_api": 1}, "model_api"),
        ({"robot": {"model": "reachy"}}, "robot.model"),
        ({"kind": "oneshot"}, "kind"),
        ({"command": {"encoding": "telepathy"}}, "encoding"),
    ],
)
def test_a_present_and_wrong_claim_is_refused(bad, why):
    with pytest.raises(m.ManifestError, match=why):
        m.validate_manifest(bad)


def test_absence_is_not_evidence():
    m.validate_manifest({})
    m.validate_manifest({"name": "something", "unknown_field": 3})


# -- what the builder writes ---------------------------------------------------------------------


def test_an_episodic_manifest_is_a_loadable_skill():
    built = m.build_manifest(
        name="polite-bow", kind="episodic", description="Bows.", duration_s=4.0,
        training={"task_id": "Mjlab-PoliteBow-Flat-MicroDuck", "commit": "abc"},
    )
    m.validate_manifest(built)
    assert built["schema_version"] == 2
    assert (built["obs_len"], built["action_len"], built["model_api"]) == (65, 15, 3)
    assert "mouth" in built["command"]
    assert built["robot"] == m.ROBOT
    assert built["command"]["encoding"] == "constant"
    assert built["command"]["idle"] == [0.0, 0.0, 0.0]
    assert built["duration_s"] == 4.0 and built["chain"] is False
    assert "unwind_s" not in built
    assert built["training"]["task_id"].startswith("Mjlab-")


def test_a_perpetual_manifest_says_how_to_come_back():
    built = m.build_manifest(
        name="flamingo", kind="perpetual", description="One foot.", unwind_s=1.5,
        idle=(0.0, 1.0, 0.0), command_help={"twist": "[flag, side, 0]"},
    )
    m.validate_manifest(built)
    assert built["duration_s"] is None
    assert built["unwind_s"] == 1.5
    assert built["command"]["idle"] == [0.0, 1.0, 0.0]
    assert built["command"]["twist"] == "[flag, side, 0]"


@pytest.mark.parametrize(
    "kwargs, why",
    [
        (dict(kind="episodic"), "duration_s"),
        (dict(kind="episodic", duration_s=0.0), "duration_s"),
        (dict(kind="episodic", duration_s=1.0, unwind_s=2.0), "unwind_s"),
        (dict(kind="perpetual", unwind_s=0.0), "unwind_s"),
        (dict(kind="perpetual", slot="jetpack"), "slot"),
        (dict(kind="perpetual", unwind_s=1.0, duration_s=3.0), "duration_s"),
        (dict(kind="perpetual", unwind_s=1.0, chain=True), "chain"),
        (dict(kind="scripted", duration_s=1.0), "kind"),
        (dict(kind="episodic", duration_s=1.0, action_scale=5.0), "action_scale"),
    ],
)
def test_the_builder_refuses_what_the_kind_cannot_mean(kwargs, why):
    with pytest.raises(m.ManifestError, match=why):
        m.build_manifest(name="x", description="d", **kwargs)


def test_a_name_is_a_bare_word():
    with pytest.raises(m.ManifestError, match="name"):
        m.build_manifest(name="user/thing", kind="episodic", description="d", duration_s=1.0)


def test_a_gait_is_perpetual_with_nothing_to_unwind():
    """A walking policy is perpetual too, and goes in a slot — no hold, no unwind, no skill."""
    gait = m.build_manifest(name="my-walk", kind="perpetual", description="Walks.", slot="walk")
    m.validate_manifest(gait)
    assert gait["duration_s"] is None and "unwind_s" not in gait and gait["slot"] == "walk"
    assert m.install_commands(gait, "u/microduck-my-walk") == "sudo robotctl policy load walk u/microduck-my-walk"
    no_slot = m.build_manifest(name="g", kind="perpetual", description="d")
    assert "policy load <slot>" in m.install_commands(no_slot, "u/g")


def test_the_readme_tells_the_owner_how_to_run_it():
    ep = m.build_manifest(name="bow", kind="episodic", description="Bows.", duration_s=4.0, chain=True)
    text = m.render_readme(ep, "someone/microduck-bow")
    assert "robotctl policy add bow someone/microduck-bow" in text
    assert "robot do bow" in text and "chains" in text
    pp = m.build_manifest(name="flamingo", kind="perpetual", description="d", unwind_s=1.5)
    assert "--hold <seconds>" in m.render_readme(pp, "someone/microduck-flamingo")


def test_the_readme_puts_the_repo_under_the_robotics_pipeline():
    ep = m.build_manifest(name="bow", kind="episodic", description="Bows.", duration_s=4.0)
    front = m.render_readme(ep, "someone/microduck-bow").split("---")[1]
    assert "pipeline_tag: robotics" in front.splitlines()
    assert "base_model" not in front, "an original policy declares no parent"


def test_a_gait_tags_its_slot_for_the_hub_snippet():
    gait = m.build_manifest(name="my-walk", kind="perpetual", description="d", slot="walk")
    front = m.render_readme(gait, "u/microduck-my-walk").split("---")[1].splitlines()
    assert "- microduck-slot:walk" in front
    no_slot = m.build_manifest(name="bow", kind="episodic", description="d", duration_s=4.0)
    assert "microduck-slot" not in m.render_readme(no_slot, "u/microduck-bow")


def test_a_remix_declares_its_base_model():
    ep = m.build_manifest(name="bow", kind="episodic", description="Bows.", duration_s=4.0)
    text = m.render_readme(ep, "someone/microduck-deep-bow", base_model="pollen/microduck-bow")
    front = text.split("---")[1].splitlines()
    assert "base_model: pollen/microduck-bow" in front
    assert "base_model_relation: finetune" in front
    assert "https://huggingface.co/pollen/microduck-bow" in text


@pytest.mark.parametrize("base", ["microduck-bow", "a/b/c", "", "someone/microduck-bow"])
def test_a_bad_base_model_is_refused(base):
    ep = m.build_manifest(name="bow", kind="episodic", description="Bows.", duration_s=4.0)
    with pytest.raises(m.ManifestError, match="base_model"):
        m.render_readme(ep, "someone/microduck-bow", base_model=base)


# -- the ONNX gate ------------------------------------------------------------------------------


def test_a_65_to_15_graph_passes_and_smoke_runs(tmp_path):
    path = _tiny_policy(tmp_path / "policy.onnx")
    shape = m.check_onnx(path)
    assert (shape.obs_len, shape.action_len) == (65, 15)
    m.smoke_run_onnx(path)


def test_a_legacy_61_to_14_graph_still_passes_and_gets_a_legacy_manifest(tmp_path):
    path = _tiny_policy(tmp_path / "legacy.onnx", obs_len=61, action_len=14)
    shape = m.check_onnx(path)
    assert (shape.obs_len, shape.action_len) == (61, 14)
    m.smoke_run_onnx(path)
    built = m.build_manifest(name="old-walk", kind="perpetual", description="Walks.", obs_len=61, action_len=14)
    m.validate_manifest(built)
    assert (built["obs_len"], built["action_len"]) == (61, 14) and "mouth" not in built["command"]
    assert built["model_api"] == 1  # legacy feed-forward: loads on every daemon


def _tag(path: Path, layout_name: str) -> Path:
    model = onnx.load(str(path))
    model.metadata_props.add(key="layout", value=layout_name)
    onnx.save(model, str(path))
    return path


def test_the_layout_tag_must_match_the_shape(tmp_path):
    """The export names the observation layout (metadata `layout`); the daemon refuses a name it
    does not know for the network's shape, so publish refuses it first. Untagged passes (width)."""
    from mjlab_microduck import layout
    m.check_onnx(_tag(_tiny_policy(tmp_path / "ok.onnx"), layout.LAYOUT_NAME))
    with pytest.raises(m.ManifestError, match="layout"):
        m.check_onnx(_tag(_tiny_policy(tmp_path / "v2.onnx"), "mouth-v2"))
    with pytest.raises(m.ManifestError, match="layout"):
        m.check_onnx(_tag(_tiny_policy(tmp_path / "old.onnx", obs_len=61, action_len=14), layout.LAYOUT_NAME))


def test_the_daemon_layout_name():
    """Must equal duck_control's `Family::Mouth.layout()` in the microduck repo."""
    from mjlab_microduck import layout
    assert layout.LAYOUT_NAME == "mouth-v1"


def test_mixed_shapes_are_refused():
    with pytest.raises(m.ManifestError):
        m.validate_manifest({"obs_len": 65, "action_len": 14})
    with pytest.raises(m.ManifestError):
        m.build_manifest(name="x", kind="perpetual", description="x", obs_len=61, action_len=15)


def test_a_legacy_51d_graph_is_refused_before_upload(tmp_path):
    path = _tiny_policy(tmp_path / "old.onnx", obs_len=51)
    with pytest.raises(m.ManifestError, match="51"):
        m.check_onnx(path)


def test_a_wrong_action_width_is_refused(tmp_path):
    path = _tiny_policy(tmp_path / "wide.onnx", action_len=16)
    with pytest.raises(m.ManifestError, match="-> 16"):
        m.check_onnx(path)


@pytest.mark.parametrize("bias", [np.zeros(m.ACTION_LEN), np.linspace(-0.5, 0.5, m.ACTION_LEN)])
def test_a_constant_network_fails_the_smoke_run(tmp_path, bias):
    """A graph that ignores its input is not a policy — the shape gate alone would pass it."""
    zero = numpy_helper.from_array(np.zeros((m.OBS_LEN, m.ACTION_LEN), np.float32), "W")
    graph = helper.make_graph(
        [helper.make_node("Gemm", ["obs", "W", "B"], ["actions"])], "dead",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, m.OBS_LEN])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, m.ACTION_LEN])],
        initializer=[zero, numpy_helper.from_array(bias.astype(np.float32), "B")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    path = tmp_path / "dead.onnx"
    onnx.save(model, str(path))
    with pytest.raises(m.ManifestError, match="never changes"):
        m.smoke_run_onnx(path)


def test_the_cli_dry_run_writes_a_repo(tmp_path, monkeypatch):
    """End to end without the Hub or a GPU: an ONNX in, the three repo files out."""
    from mjlab_microduck.publish.cli import PublishConfig, run

    policy = _tiny_policy(tmp_path / "out.onnx")
    monkeypatch.chdir(tmp_path)
    code = run(PublishConfig(
        repo="someone/microduck-bow", kind="episodic", onnx=str(policy),
        duration_s=4.0, description="Bows.", dry_run=True,
    ))
    assert code == 0
    out = tmp_path / "publish-bow"
    assert (out / "policy.onnx").exists()
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["name"] == "bow" and manifest["kind"] == "episodic"
    assert manifest["training"]["source_file"] == "out.onnx"
    assert "commit" in manifest["training"], "git provenance is filled from the checkout"
    assert "robotctl policy add bow someone/microduck-bow" in (out / "README.md").read_text()


def test_the_cli_ships_a_video_as_replay_mp4_and_nowhere_else(tmp_path, monkeypatch):
    """The Hub's replay widget finds `replay.mp4` by name; the manifest and README stay silent."""
    from mjlab_microduck.publish.cli import PublishConfig, run

    policy = _tiny_policy(tmp_path / "out.onnx")
    clip = tmp_path / "bow_take3.mp4"
    clip.write_bytes(b"not really an mp4")
    monkeypatch.chdir(tmp_path)
    code = run(PublishConfig(
        repo="someone/microduck-bow", kind="episodic", onnx=str(policy),
        duration_s=4.0, description="Bows.", video=str(clip), dry_run=True,
    ))
    assert code == 0
    out = tmp_path / "publish-bow"
    assert (out / m.REPLAY_FILE).read_bytes() == clip.read_bytes()
    for text in ((out / "manifest.json").read_text(), (out / "README.md").read_text()):
        assert "mp4" not in text and "bow_take3" not in text


def test_the_cli_refuses_a_missing_video(tmp_path):
    from mjlab_microduck.publish.cli import PublishConfig, run

    policy = _tiny_policy(tmp_path / "out.onnx")
    with pytest.raises(SystemExit):
        run(PublishConfig(
            repo="someone/microduck-bow", kind="episodic", onnx=str(policy),
            duration_s=4.0, video=str(tmp_path / "nope.mp4"), dry_run=True,
        ))


def test_a_one_shot_for_a_slot_is_loaded_into_it():
    ep = m.build_manifest(name="kick_right_prod", kind="episodic", description="Kicks.", duration_s=0.5,
                          slot="kick_right")
    run = m.install_commands(ep, "pollen-robotics/kick_right_prod")
    assert run.splitlines() == ["sudo robotctl policy load kick_right pollen-robotics/kick_right_prod",
                                "robotctl robot do kick_right"]


# -- who writes the mouth servo ----------------------------------------------------------------


def _owned(path: Path, owner: str) -> Path:
    model = onnx.load(str(path))
    model.metadata_props.add(key="mouth", value=owner)
    onnx.save(model, str(path))
    return path


def test_the_mouth_is_the_robots_unless_the_export_says_otherwise(tmp_path):
    """Metadata `mouth` (duck_control `MouthOwner`): absent or "robot" is the daemon writing the
    servo; "policy" hands it action 9. The daemon refuses any other value, and "policy" on a
    network with no mouth action — so publish refuses both first."""
    assert m.check_onnx(_tiny_policy(tmp_path / "plain.onnx")).mouth == "robot"
    assert m.check_onnx(_owned(_tiny_policy(tmp_path / "robot.onnx"), "robot")).mouth == "robot"
    assert m.check_onnx(_owned(_tiny_policy(tmp_path / "policy.onnx"), "policy")).mouth == "policy"
    with pytest.raises(m.ManifestError, match="mouth"):
        m.check_onnx(_owned(_tiny_policy(tmp_path / "daemon.onnx"), "daemon"))
    with pytest.raises(m.ManifestError, match="no mouth action"):
        m.check_onnx(_owned(_tiny_policy(tmp_path / "old.onnx", obs_len=61, action_len=14), "policy"))


def test_the_manifest_carries_the_mouth_owner():
    built = m.build_manifest(name="walk", kind="perpetual", description="Walks.")
    assert built["mouth"] == "robot"
    m.validate_manifest(built)
    owned = m.build_manifest(name="walk", kind="perpetual", description="Walks.", mouth="policy")
    assert owned["mouth"] == "policy"
    m.validate_manifest(owned)
    with pytest.raises(m.ManifestError, match="no mouth action"):
        m.build_manifest(name="x", kind="perpetual", description="x", obs_len=61, action_len=14, mouth="policy")
    with pytest.raises(m.ManifestError, match="mouth"):
        m.validate_manifest({"mouth": "daemon"})
    with pytest.raises(m.ManifestError, match="no mouth action"):
        m.validate_manifest({"obs_len": 61, "action_len": 14, "mouth": "policy"})


def test_the_export_writes_the_owner_into_the_onnx(monkeypatch):
    """Every export says who owns the mouth, the default included, and refuses an unknown owner."""
    from mjlab_microduck import export, layout

    monkeypatch.setattr("mjlab_microduck.publish.manifest.git_provenance", dict)
    assert export._provenance_metadata("Task", None)[layout.MOUTH_OWNER_KEY] == "robot"
    assert export._provenance_metadata("Task", None, "policy")["mouth"] == "policy"
    with pytest.raises(ValueError):
        export._provenance_metadata("Task", None, "daemon")
    assert export.ExportConfig().mouth == layout.DEFAULT_MOUTH_OWNER == "robot"
