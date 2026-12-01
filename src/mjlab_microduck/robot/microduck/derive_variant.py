#!/usr/bin/env python3
"""Derive every robot model variant from the Onshape exports.

Two models are exported from Onshape (see AGENTS.md "MJCF export"):

    robot_allcollisions.xml           the robot (every exposed part collides)
    robot_allcollisions_rollers.xml   the same robot on roller skates (separate
                                      Onshape assembly: feet -> roller_blade +
                                      4 passive wheels passive_{L,R}{F,R}_wheel)

Every other model differs from its source only in which parts collide (and
optionally in add_backlash.py's passive backlash hinges, 2 deg), so it is
generated here and identical to its source in everything else (bodies, masses,
inertias, joints, actuators, sites, visuals):

    from robot_allcollisions.xml:
      robot_walk.xml                  soles (+ legs / power_support vs the robot)
      robot_groundcontact.xml         soles + curated set of parts that meet the floor
      robot_{walk,groundcontact,allcollisions}_backlash.xml
    from robot_allcollisions_rollers.xml:
      robot_groundcontact_rollers.xml           groundcontact with tires instead of soles
      robot_groundcontact_rollers_backlash.xml

plus a scene per model, all with scene_allcollisions.xml's keyframes mapped BY
JOINT NAME (passive wheel / backlash joints at 0, ctrl unchanged).

Collision modes per part (part = the `<!-- Part name -->` comment of the export,
instance suffix `_<n>` ignored):
    "collide"   keep the collision geom (contype/conaffinity 1)
    "self"      class self_collision_only: collides with the robot, not the floor
    anything not listed: the collision geom is removed.

Checks (any failure aborts):
  - the rollers export equals the allcollisions export outside the feet (bodies,
    masses, inertias, servo joints, actuators, sites; 1e-9 tolerance: the two
    Onshape assemblies differ by float noise), its 4 wheels are unactuated and
    all spin about +y (the RR wheel's axis is flipped by a sed in its config);
  - every generated model has identical physics to its source, the colliding
    part set equals the spec, every spec entry matched a part (an unmatched name
    is an error, never a silent no-op), and its scene compiles with the keyframes.

Run from anywhere (needs mujoco):
    uv run python src/mjlab_microduck/robot/microduck/derive_variant.py
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCES = {
    "allcollisions": "robot_allcollisions.xml",
    "allcollisions_rollers": "robot_allcollisions_rollers.xml",
}
KEYFRAME_SCENE = "scene_allcollisions.xml"  # hand-maintained; keyframes for robot_allcollisions.xml
BACKLASH_DEG = 2.0
WHEELS = ("passive_LF_wheel", "passive_LR_wheel", "passive_RF_wheel", "passive_RR_wheel")

# Exactly what the previous (2026-09) export's variants collided with, mapped to
# the 2026-12 part names (the trained behaviour is the reference). The old
# groundcontact config also listed the upper legs and trunk shells, under names
# that matched nothing, so they never collided; they stay out on purpose.
_GROUNDCONTACT_BODY = {
    "power_support": "self",
    "np_f550_f570_3200mah": "collide",
    "hip_l": "collide",
    "leg_left": "collide",
    "leg_right": "collide",
    "top_head_shell": "collide",
    "bottom_head_shell": "collide",
    "jaw": "collide",
}
VARIANTS: dict[str, dict[str, str]] = {
    "walk": {
        "sole_left__insert_molding": "collide",
        "sole_right__insert_molding": "collide",
        "leg_left": "self",
        "leg_right": "self",
        "power_support": "self",
    },
    "groundcontact": {
        "sole_left__insert_molding": "collide",
        "sole_right__insert_molding": "collide",
        **_GROUNDCONTACT_BODY,
    },
    # the old robot_groundcontact_rollers.xml: groundcontact, tires instead of soles
    "groundcontact_rollers": {
        "tire": "collide",
        **_GROUNDCONTACT_BODY,
    },
}
# (model file or None = the source itself, source, variant or None, backlash, scene file)
OUTPUTS = [
    ("robot_walk.xml", "allcollisions", "walk", False, "scene_walk.xml"),
    ("robot_groundcontact.xml", "allcollisions", "groundcontact", False, "scene.xml"),
    ("robot_walk_backlash.xml", "allcollisions", "walk", True, "scene_walk_backlash.xml"),
    ("robot_groundcontact_backlash.xml", "allcollisions", "groundcontact", True, "scene_backlash.xml"),
    ("robot_allcollisions_backlash.xml", "allcollisions", None, True, "scene_allcollisions_backlash.xml"),
    (None, "allcollisions_rollers", None, False, "scene_allcollisions_rollers.xml"),
    ("robot_groundcontact_rollers.xml", "allcollisions_rollers", "groundcontact_rollers", False, "scene_rollers.xml"),
    ("robot_groundcontact_rollers_backlash.xml", "allcollisions_rollers", "groundcontact_rollers", True,
     "scene_rollers_backlash.xml"),
]

PART_RE = re.compile(r"<!-- Part (\S+) -->")
INSTANCE_RE = re.compile(r"_\d+$")
CONTACT_BLOCK_START = "<!-- allcollisions-only contact excludes"
GENERATED_NOTE = (
    "<!-- GENERATED by derive_variant.py from {src} ({what}). Do not edit: change the\n"
    "     export or derive_variant.py and regenerate. -->\n"
)
B, J, S, A, G = (mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_SITE,
                 mujoco.mjtObj.mjOBJ_ACTUATOR, mujoco.mjtObj.mjOBJ_GEOM)


def name(m, t, i):
    return mujoco.mj_id2name(m, t, i)


def part_base(n: str) -> str:
    return INSTANCE_RE.sub("", n)


def derive_collisions(src: str, spec: dict[str, str]) -> tuple[str, set[str]]:
    """Apply a collision spec to an export's text. Returns (xml, matched spec keys)."""
    out, matched, part = [], set(), None
    for line in src.split("\n"):
        m = PART_RE.search(line)
        if m:
            part = part_base(m.group(1))
        is_col = "<geom" in line and ('class="collision"' in line or 'class="self_collision_only"' in line)
        if part is not None and is_col:
            mode = spec.get(part)
            if mode is None:
                continue  # collision geom removed
            matched.add(part)
            if mode == "self":
                line = line.replace('class="collision"', 'class="self_collision_only"')
            elif mode == "collide":
                line = line.replace('class="self_collision_only"', 'class="collision"')
            else:
                raise ValueError(f"unknown mode {mode!r} for {part}")
        out.append(line)
    xml = "\n".join(out)
    # The allcollisions-only excludes name bodies whose geoms no longer collide here.
    i = xml.find(CONTACT_BLOCK_START)
    if i >= 0:
        j = xml.index("</contact>", i) + len("</contact>")
        xml = xml[:i] + "<!-- (allcollisions-only contact excludes dropped by derive_variant.py) -->" + xml[j:]
    return xml, matched


def add_note(xml: str, src: str, what: str) -> str:
    k = xml.index("<mujoco")
    return xml[:k] + GENERATED_NOTE.format(src=src, what=what) + xml[k:]


def colliding_parts(m: mujoco.MjModel, xml: str) -> dict[str, tuple[int, int]]:
    """part base name -> (contype, conaffinity) of its colliding geoms."""
    parts_in_order, part = [], None
    for line in xml.split("\n"):
        mm = PART_RE.search(line)
        if mm:
            part = part_base(mm.group(1))
        if "<geom" in line and 'mesh="' in line:
            parts_in_order.append(part)
    mesh_geoms = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
    assert len(mesh_geoms) == len(parts_in_order), (len(mesh_geoms), len(parts_in_order))
    out: dict[str, tuple[int, int]] = {}
    for g, p in zip(mesh_geoms, parts_in_order):
        if m.geom_contype[g] or m.geom_conaffinity[g]:
            ct = (int(m.geom_contype[g]), int(m.geom_conaffinity[g]))
            assert out.get(p, ct) == ct, f"{p}: instances with different collision classes"
            out[p] = ct
    return out


def check_wheels(m: mujoco.MjModel) -> None:
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    actuated = {int(m.actuator_trnid[i, 0]) for i in range(m.nu)}
    for w in WHEELS:
        j = mujoco.mj_name2id(m, J, w)
        assert j >= 0, f"wheel joint {w} missing"
        assert j not in actuated, f"{w} is actuated"
        assert d.xaxis[j] @ np.array([0.0, 1.0, 0.0]) > 0.999, f"{w} axis {d.xaxis[j]} is not +y"


def check_rollers_source(r: mujoco.MjModel, a: mujoco.MjModel) -> None:
    """The roller export is the allcollisions export with skates on: identical
    outside the ankles (float-noise tolerance between the two Onshape assemblies)."""
    close = lambda x, y: np.allclose(x, y, rtol=0, atol=1e-9)
    for b in range(a.nbody):
        n = name(a, B, b)
        if n.startswith("ankle_"):
            continue
        k = mujoco.mj_name2id(r, B, n)
        assert k >= 0, f"rollers: body {n} missing"
        for f in ("body_mass", "body_ipos", "body_inertia", "body_pos"):
            assert close(getattr(r, f)[k], getattr(a, f)[b]), f"rollers: {n}.{f} differs"
        for f in ("body_quat", "body_iquat"):  # q and -q are the same rotation
            x, y = getattr(r, f)[k], getattr(a, f)[b]
            assert close(x, y) or close(x, -y), f"rollers: {n}.{f} differs"
    for j in range(1, a.njnt):
        n = name(a, J, j)
        k = mujoco.mj_name2id(r, J, n)
        assert k >= 0, f"rollers: joint {n} missing"
        for f in ("jnt_axis", "jnt_pos", "jnt_range"):
            assert close(getattr(r, f)[k], getattr(a, f)[j]), f"rollers: {n}.{f} differs"
    assert [name(r, A, i) for i in range(r.nu)] == [name(a, A, i) for i in range(a.nu)], "rollers: actuators differ"
    for s in range(a.nsite):
        n = name(a, S, s)
        if n.endswith("_foot"):
            continue
        k = mujoco.mj_name2id(r, S, n)
        assert close(r.site_pos[k], a.site_pos[s]), f"rollers: site {n} differs"
    extra = sorted(name(r, J, j) for j in range(r.njnt) if mujoco.mj_name2id(a, J, name(r, J, j)) < 0)
    assert extra == sorted(WHEELS), f"rollers: unexpected joints {extra}"
    check_wheels(r)


def verify(path: Path, ref: mujoco.MjModel, spec: dict[str, str] | None, backlash: bool) -> str:
    m = mujoco.MjModel.from_xml_path(str(path))
    assert m.nbody == ref.nbody, "body count differs"
    for b in range(ref.nbody):
        n = name(ref, B, b)
        k = mujoco.mj_name2id(m, B, n)
        assert k >= 0, f"body {n} missing"
        for f in ("body_mass", "body_ipos", "body_iquat", "body_inertia", "body_pos", "body_quat"):
            assert np.array_equal(getattr(m, f)[k], getattr(ref, f)[b]), f"{n}.{f} differs"
    ref_joints = [name(ref, J, j) for j in range(ref.njnt)]
    joints = [name(m, J, j) for j in range(m.njnt)]
    if backlash:
        actuated = [name(ref, J, int(ref.actuator_trnid[i, 0])) for i in range(ref.nu)]
        assert [j for j in joints if not j.endswith("_backlash")] == ref_joints, "joints differ"
        assert [j for j in joints if j.endswith("_backlash")] == [f"passive_{j}_backlash" for j in actuated], \
            "backlash joints"
    else:
        assert joints == ref_joints, "joints differ"
    for j in ref_joints:
        a, b = mujoco.mj_name2id(ref, J, j), mujoco.mj_name2id(m, J, j)
        for f in ("jnt_axis", "jnt_pos", "jnt_range"):
            assert np.array_equal(getattr(m, f)[b], getattr(ref, f)[a]), f"{j}.{f} differs"
    assert [name(m, A, i) for i in range(m.nu)] == [name(ref, A, i) for i in range(ref.nu)], "actuators differ"
    for s in range(ref.nsite):
        k = mujoco.mj_name2id(m, S, name(ref, S, s))
        assert np.array_equal(m.site_pos[k], ref.site_pos[s]) and np.array_equal(m.site_quat[k], ref.site_quat[s])
    nvis = lambda mod: sum(1 for g in range(mod.ngeom) if mod.geom_group[g] == 2)
    assert nvis(m) == nvis(ref), "visual geoms differ"
    col = colliding_parts(m, path.read_text())
    if spec is not None:
        want = {p: ((2, 2) if mode == "self" else (1, 1)) for p, mode in spec.items()}
        assert col == want, f"colliding parts {col} != spec {want}"
    feet = lambda mod: sorted(n for g in range(mod.ngeom) if (n := name(mod, G, g)) and n.endswith("foot_collision"))
    if spec is None or any(p.startswith("sole_") for p in spec):
        assert feet(m) == feet(ref), (feet(m), feet(ref))
    else:
        assert feet(m) == [], feet(m)
    if mujoco.mj_name2id(ref, J, WHEELS[0]) >= 0:
        check_wheels(m)
    ncol = sum(1 for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g])
    return f"{m.njnt - 1} joints, {m.nu} actuators, {ncol} colliding geoms, mass {m.body_mass.sum() * 1000:.2f} g"


def parse_keyframes(scene: str, joint_names: list[str]) -> dict[str, dict[str, float]]:
    """{key name: {joint name: qpos value}} from the hand-maintained keyframe scene
    (free joint stored under its 7 values as '__free__')."""
    body = scene[scene.index("<keyframe>"):scene.index("</keyframe>")]
    keys = {}
    for m in re.finditer(r'(?<!<!-- )<key\s+name="([^"]+)"\s+qpos="([^"]*)"', body, flags=re.S):
        vals = [float(v) for v in m.group(2).split()]
        assert len(vals) == 7 + len(joint_names), (m.group(1), len(vals))
        keys[m.group(1)] = {"__free__": vals[:7], **dict(zip(joint_names, vals[7:]))}
    return keys


def scene_for(model_file: str, src_file: str, target: mujoco.MjModel, base_scene: str,
              base_joints: list[str]) -> str:
    """The keyframe scene with another robot include and every key's qpos rebuilt
    in `target`'s joint order: servo joints by name, extra (passive) joints 0."""
    keys = parse_keyframes(base_scene, base_joints)
    scene = base_scene.replace('<include file="robot_allcollisions.xml" />', f'<include file="{model_file}" />', 1)
    assert f'<include file="{model_file}" />' in scene
    tj = [name(target, J, j) for j in range(1, target.njnt)]
    extra = [j for j in tj if j not in base_joints]
    if extra:
        def rebuild(m):
            k = keys[m.group(1)]
            vals = [k.get(j, 0.0) for j in tj]
            rows = [" ".join(f"{v:.17g}" if v else "0" for v in vals[i:i + 10]) for i in range(0, len(vals), 10)]
            free = " ".join(f"{v:g}" for v in k["__free__"])
            return f'<key name="{m.group(1)}" qpos="\n        {free}\n        ' + "\n        ".join(rows) + '"'
        body = scene[scene.index("<keyframe>"):scene.index("</keyframe>")]
        new = re.sub(r'(?<!<!-- )<key\s+name="([^"]+)"\s+qpos="[^"]*"', rebuild, body, flags=re.S)
        new = new.replace("<keyframe>", "<keyframe>\n        <!-- qpos in this model's joint order: "
                          f"passive joints ({len(extra)}: wheels / backlash hinges) at 0; ctrl unchanged. "
                          "Generated by derive_variant.py. -->", 1)
        scene = scene.replace(body, new)
    return add_note(scene, src_file, f"scene for {model_file}")


def main() -> int:
    refs = {k: mujoco.MjModel.from_xml_path(str(HERE / f)) for k, f in SOURCES.items()}
    texts = {k: (HERE / f).read_text() for k, f in SOURCES.items()}
    check_rollers_source(refs["allcollisions_rollers"], refs["allcollisions"])
    print(f"{SOURCES['allcollisions_rollers']:40s} matches {SOURCES['allcollisions']} outside the feet; "
          "4 passive wheels, all +y")
    base_scene = (HERE / KEYFRAME_SCENE).read_text()
    base = refs["allcollisions"]
    base_joints = [name(base, J, j) for j in range(1, base.njnt)]
    for model_file, source, variant, backlash, scene_file in OUTPUTS:
        src_file, ref = SOURCES[source], refs[source]
        if model_file is None:
            model_file, summary = src_file, "(exported model)"
        else:
            spec = VARIANTS[variant] if variant else None
            if spec is not None:
                xml, matched = derive_collisions(texts[source], spec)
                missing = set(spec) - matched
                if missing:
                    print(f"ERROR {model_file}: spec parts not found in {src_file}: {sorted(missing)}")
                    return 1
                what = f"variant '{variant}'"
            else:
                xml, what = texts[source], source
            out_path = HERE / model_file
            out_path.write_text(add_note(xml, src_file, what + (", + backlash" if backlash else "")))
            if backlash:
                r = subprocess.run([sys.executable, str(HERE / "add_backlash.py"), str(out_path),
                                    "--backlash-deg", str(BACKLASH_DEG)], capture_output=True, text=True)
                if r.returncode != 0:
                    print(r.stdout, r.stderr)
                    return 1
            summary = verify(out_path, ref, spec, backlash)
        target = mujoco.MjModel.from_xml_path(str(HERE / model_file))
        (HERE / scene_file).write_text(scene_for(model_file, src_file, target, base_scene, base_joints))
        sm = mujoco.MjModel.from_xml_path(str(HERE / scene_file))  # keyframes must fit the model
        assert sm.nkey == len(parse_keyframes(base_scene, base_joints)), "keyframes lost"
        print(f"{model_file:40s} {summary}  | {scene_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
