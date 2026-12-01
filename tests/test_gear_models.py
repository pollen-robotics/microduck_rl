"""Servo-model selection: metal-gear XL330-M288-T on the hip pitches, knees and
neck pitch by default; MICRODUCK_PLASTIC_GEARS=1 trains with plastic-gear XL330
on every joint (the pre-metal-gear setup). The flag is read at import of
microduck_constants, so each case runs in a fresh interpreter."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = """
import json
from mjlab_microduck.robot import microduck_constants as c
print(json.dumps({
    "kwargs": c._BAM_ACTUATOR_KWARGS["per_joint_motors"],
    "actuators": c.actuators.per_joint_motors,
    "backlash": c.backlash_actuators.per_joint_motors,
    "metal": c.METAL_GEAR_PER_JOINT_MOTORS,
}))
"""


def _probe(env_value):
    env = {k: v for k, v in os.environ.items() if k != "MICRODUCK_PLASTIC_GEARS"}
    if env_value is not None:
        env["MICRODUCK_PLASTIC_GEARS"] = env_value
    out = subprocess.run(
        [sys.executable, "-c", _PROBE], env=env, capture_output=True, text=True, check=True
    ).stdout
    return json.loads(out.strip().splitlines()[-1])


def _tuples(x):
    return tuple(tuple(e) for e in x)


@pytest.mark.parametrize("value", [None, "", "0"])
def test_metal_gears_by_default(value):
    r = _probe(value)
    metal = _tuples(r["metal"])
    assert metal == ((r"(left|right)_hip_pitch|(left|right)_knee|neck_pitch", "xl330m288t-MG"),)
    for key in ("kwargs", "actuators", "backlash"):
        assert _tuples(r[key]) == metal


@pytest.mark.parametrize("value", ["1", "true"])
def test_plastic_gears_opt_out(value):
    r = _probe(value)
    for key in ("kwargs", "actuators", "backlash"):
        assert _tuples(r[key]) == ()


def test_plastic_gears_flag_reaches_hf_jobs():
    src = (_ROOT / "src/mjlab_microduck/hf_jobs.py").read_text()
    assert 'env["MICRODUCK_PLASTIC_GEARS"] = os.environ["MICRODUCK_PLASTIC_GEARS"]' in src
