#!/usr/bin/env python3
"""Replace the ice-skate blade COLLISION meshes with axis-aligned capsules.

Why a capsule and not the blade mesh: an ice skate needs ANISOTROPIC friction
(glides along the blade, bites across it), which requires a ``<contact><pair>``
with 5 friction coefficients AND a contact frame whose first tangent follows the
blade. MuJoCo builds the contact frame in the collision routine, and for a plane
contact it is world-locked for boxes / meshes / cylinders / ellipsoids — tan1
stays [0 1 0] however the blade is yawed, so the anisotropy would be frozen in
world axes and become nonsense as soon as the robot turns. The plane/capsule
routine is the exception: it builds the frame from the CAPSULE AXIS. Verified
|blade_axis . tan1| = 1.0000 across yaw/roll/pitch, on MuJoCo CPU *and* on
MuJoCo Warp (which is what training actually runs on).

So each named foot-collision blade mesh is swapped for a capsule laid along the
blade's contact edge. The exporter always emits a visual + collision pair for a
part, so the visual blade mesh survives untouched and nothing changes on screen.

Geometry is measured from the STL, not hardcoded, so a CAD revision that moves
or resizes the blade still yields a correct capsule:

  - the blade's LONGEST extent in the parent body frame is the blade axis,
  - its SHORTEST extent is the thickness (a sharpened blade is a knife edge),
  - the remaining axis is the height; the contact edge is the far end of it
    from the body origin (the ankle joint sits at the origin, blade hangs below).

The capsule bottom is placed exactly on the measured edge line, so the standing
height is unchanged, and its radius defaults to the blade's half-thickness so it
stays hidden inside the visual mesh.

Stdlib-only (like add_backlash.py) so it runs under the bare ``python3`` that
onshape-to-robot's post_import_commands get. Meant to run as the LAST
post_import_command of config_mjcf_groundcontact_ice_skate.json, but works
standalone on any already-exported robot xml:

    python3 add_blade_capsules.py robot_groundcontact_ice_skate.xml

The anisotropic friction itself is NOT set here — it lives in a
``<contact><pair>`` between these capsules and the terrain, declared by the env
cfg's ``SceneCfg.spec_fn`` (and in scene_ice_skate.xml for standalone viewing).
"""

import argparse
import os
import re
import struct
import sys

DEFAULT_GEOMS = ("left_foot_collision", "right_foot_collision")
ATTR_RE = re.compile(r'(\w+)="([^"]*)"')
# MuJoCo capsules run along their local +z, so rotate z onto the wanted axis.
# Emitted as a QUATERNION on purpose: `euler` is interpreted in the units of the
# model's <compiler angle="...">, and these exports use angle="radian", where a
# literal "0 90 0" means 90 RADIANS and silently mis-aims the blade by 27 deg.
QUAT_FOR_AXIS = {
    0: "0.70710678 0 0.70710678 0",   # +90 deg about y: z -> x
    1: "0.70710678 -0.70710678 0 0",  # -90 deg about x: z -> y
    2: "1 0 0 0",                     # already +z
}


def read_binary_stl(path: str) -> list[tuple[float, float, float]]:
    """Return every vertex of a binary STL. Raises on ASCII STL."""
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:5].lstrip().lower().startswith(b"solid") and b"facet" in data[:512]:
        raise SystemExit(f"ERROR: {path} looks like an ASCII STL; only binary is supported")
    (count,) = struct.unpack("<I", data[80:84])
    if len(data) < 84 + count * 50:
        raise SystemExit(f"ERROR: {path} is truncated ({count} triangles announced)")
    verts = []
    for i in range(count):
        base = 84 + i * 50 + 12  # skip the per-facet normal
        verts.extend(struct.unpack("<9f", data[base : base + 36])[j : j + 3] for j in (0, 3, 6))
    return verts


def quat_to_mat(quat: tuple[float, float, float, float]):
    """MuJoCo quaternion (w, x, y, z) -> 3x3 rotation matrix as nested tuples."""
    w, x, y, z = quat
    n = (w * w + x * x + y * y + z * z) ** 0.5
    if n == 0.0:
        raise SystemExit("ERROR: zero-length quaternion on a blade geom")
    w, x, y, z = w / n, x / n, y / n, z / n
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )


def find_geom_line(text: str, name: str):
    """Locate the single-line ``<geom .../>`` carrying this name."""
    pattern = re.compile(
        rf'^([ \t]*)<geom\b[^>]*\bname="{re.escape(name)}"[^>]*/>[ \t]*$', re.MULTILINE
    )
    match = pattern.search(text)
    if match is None:
        raise SystemExit(f"ERROR: no single-line geom named '{name}' found")
    return match


def mesh_file_for(text: str, mesh_name: str, meshdir: str, xml_dir: str) -> str:
    """Resolve a geom's ``mesh=`` reference to an STL path on disk."""
    for m in re.finditer(r"<mesh\b([^>]*)/>", text):
        attrs = dict(ATTR_RE.findall(m.group(1)))
        if "scale" in attrs and attrs["scale"].split() != ["1", "1", "1"]:
            continue  # scaled meshes would need the scale applied; none here
        file = attrs.get("file", "")
        name = attrs.get("name") or os.path.splitext(os.path.basename(file))[0]
        if name == mesh_name:
            return os.path.join(xml_dir, meshdir, file)
    raise SystemExit(f"ERROR: no <mesh> asset named '{mesh_name}'")


def measure_blade(verts, pos, rot, edge_tol: float):
    """Measure the blade's contact edge in the PARENT BODY frame."""
    pts = []
    for v in verts:
        pts.append(tuple(sum(rot[i][k] * v[k] for k in range(3)) + pos[i] for i in range(3)))

    lo = [min(p[i] for p in pts) for i in range(3)]
    hi = [max(p[i] for p in pts) for i in range(3)]
    extent = [hi[i] - lo[i] for i in range(3)]
    axis = extent.index(max(extent))       # blade length
    thick = extent.index(min(extent))      # blade thickness (knife edge)
    height = 3 - axis - thick              # the remaining one
    if len({axis, thick, height}) != 3:
        raise SystemExit(f"ERROR: degenerate blade extents {extent} — cannot pick an axis")

    # The contact edge is the end of the height axis furthest from the body
    # origin: the ankle joint is at the origin and the blade hangs below it.
    far_lo = abs(lo[height]) > abs(hi[height])
    edge = lo[height] if far_lo else hi[height]
    sign = -1.0 if far_lo else 1.0

    on_edge = [p for p in pts if abs(p[height] - edge) < edge_tol]
    if len(on_edge) < 2:
        raise SystemExit(
            f"ERROR: only {len(on_edge)} vertices within {edge_tol * 1000:g} mm of the "
            "blade edge — raise --edge-tol"
        )

    a_lo = min(p[axis] for p in on_edge)
    a_hi = max(p[axis] for p in on_edge)
    centre = [0.0, 0.0, 0.0]
    centre[axis] = (a_lo + a_hi) / 2.0
    centre[thick] = sum(p[thick] for p in on_edge) / len(on_edge)
    centre[height] = edge
    return centre, axis, height, sign, (a_hi - a_lo) / 2.0, extent[thick] / 2.0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("xml", help="robot MJCF to rewrite in place")
    ap.add_argument("--geoms", nargs="+", default=list(DEFAULT_GEOMS),
                    help="named blade collision geoms to convert")
    ap.add_argument("--radius", type=float, default=None,
                    help="capsule radius in m (default: the blade's half-thickness)")
    ap.add_argument("--edge-tol", type=float, default=2e-4,
                    help="vertices this close to the lowest edge define the contact line")
    args = ap.parse_args()

    xml_dir = os.path.dirname(os.path.abspath(args.xml))
    with open(args.xml, encoding="utf8") as fh:
        text = fh.read()

    compiler = re.search(r"<compiler\b([^>]*)>", text)
    meshdir = dict(ATTR_RE.findall(compiler.group(1))).get("meshdir", "") if compiler else ""

    for name in args.geoms:
        match = find_geom_line(text, name)
        attrs = dict(ATTR_RE.findall(match.group(0)))
        if attrs.get("type") != "mesh":
            raise SystemExit(f"ERROR: geom '{name}' is not a mesh (already converted?)")

        pos = [float(v) for v in attrs.get("pos", "0 0 0").split()]
        rot = quat_to_mat(tuple(float(v) for v in attrs.get("quat", "1 0 0 0").split()))
        stl = mesh_file_for(text, attrs["mesh"], meshdir, xml_dir)

        centre, axis, height, sign, half_len, half_thick = measure_blade(
            read_binary_stl(stl), pos, rot, args.edge_tol
        )
        radius = args.radius if args.radius is not None else half_thick
        # Lift the capsule so its bottom sits exactly on the measured edge line:
        # the standing height is then identical to the blade mesh's.
        centre[height] -= sign * radius

        capsule = (
            f'{match.group(1)}<geom name="{name}" type="capsule" '
            f'class="{attrs.get("class", "collision")}" '
            f'size="{radius:.6g} {half_len:.6g}" '
            f'pos="{" ".join(f"{v:.6g}" for v in centre)}" '
            f'quat="{QUAT_FOR_AXIS[axis]}"/>'
        )
        text = text[: match.start()] + capsule + text[match.end():]
        print(
            f"* {name}: capsule r={radius * 1000:.2f} mm, contact line "
            f"{half_len * 2000:.1f} mm along body axis {'xyz'[axis]}, "
            f"centre ({', '.join(f'{v * 1000:.2f}' for v in centre)}) mm"
        )

    with open(args.xml, "w", encoding="utf8") as fh:
        fh.write(text)
    print(f"* {args.xml} rewritten")

    # Re-compile when mujoco happens to be importable, so a malformed rewrite
    # fails here rather than at training time. Skipped under a bare python3.
    try:
        import mujoco
    except ImportError:
        return 0
    model = mujoco.MjModel.from_xml_path(args.xml)
    for name in args.geoms:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_CAPSULE:
            raise SystemExit(f"ERROR: '{name}' did not become a capsule")
    print("* re-compiled OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
