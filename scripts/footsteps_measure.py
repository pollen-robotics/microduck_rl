"""Measure, on an MJCF, every foot constant of the footstep contract (src/mjlab_microduck/footsteps.py).

  uv run python scripts/footsteps_measure.py [--scene .../scene_walk.xml] [--anchors scripts/odom_anchor_sets.json]

Pure kinematics, CPU. The robot is put at HOME (microduck_constants.HOME_FRAME) with the trunk level, then:

  site frame   which way each *_foot site's axes point (trunk frame), its tilt from the floor, its heading
  sole         the sole collision mesh (*_foot_collision) in the site frame: the footprint (all vertices projected
               on the floor) and the flat contact patch (vertices within --patch-mm of the lowest one), with their
               centres and sizes along the site's planar x / y
  spacing      lateral distance between the two sole centres at HOME (the STANDING spacing)
  anchors      for each odometry anchor point of every set: vertical distance to the sole's bottom surface (ray
               along the site's z through the point) and whether the ray hits the mesh at all

Rerun after any MJCF re-export and update footsteps.py if a number moved.
"""

import argparse
import json
import os
import re

import mujoco
import numpy as np

import mjlab_microduck.tasks  # noqa: F401  (loads the task package first: importing the constants alone is circular)
from mjlab_microduck.robot.microduck_constants import HOME_FRAME

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--scene", default=os.path.join(REPO, "src/mjlab_microduck/robot/microduck/scene_walk.xml"))
ap.add_argument("--anchors", default=os.path.join(REPO, "scripts/odom_anchor_sets.json"))
ap.add_argument("--patch-mm", type=float, default=0.3, help="contact patch = vertices this close to the lowest one")
A = ap.parse_args()

m = mujoco.MjModel.from_xml_path(A.scene)
d = mujoco.MjData(m)
mujoco.mj_resetData(m, d)
for j in range(m.njnt):
    name, adr = m.joint(j).name, m.jnt_qposadr[j]
    if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
        d.qpos[adr:adr + 7] = (0, 0, 0, 1, 0, 0, 0)
        continue
    d.qpos[adr] = 0.0
    if name.startswith("passive_"):
        continue
    for pat, q in HOME_FRAME.joint_pos.items():
        if re.fullmatch(pat, name):
            d.qpos[adr] = q
            break
mujoco.mj_kinematics(m, d)
print(f"scene {A.scene}\ntotal mass {m.body_subtreemass[1] * 1000:.1f} g, {m.nu} actuators")


def sole_triangles(side):
    """Sole collision mesh triangles (F, 3, 3) and vertices (V, 3) in the foot-site frame."""
    sid, gid = m.site(f"{side}_foot").id, m.geom(f"{side}_foot_collision").id
    mid = m.geom_dataid[gid]
    v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
    f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
    Rg, pg = d.geom_xmat[gid].reshape(3, 3), d.geom_xpos[gid]
    Rs, ps = d.site_xmat[sid].reshape(3, 3), d.site_xpos[sid]
    vs = ((v @ Rg.T + pg) - ps) @ Rs  # world → site frame
    return vs[f], vs, Rs, ps


def ray_down(tris, x, y):
    """Lowest z where the vertical (site z) line through (x, y) meets the mesh, or None."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    v0, v1, p = (b - a)[:, :2], (c - a)[:, :2], np.array([x, y]) - a[:, :2]
    den = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    ok = np.abs(den) > 1e-14
    u = np.where(ok, (p[:, 0] * v1[:, 1] - p[:, 1] * v1[:, 0]) / np.where(ok, den, 1), -1)
    w = np.where(ok, (v0[:, 0] * p[:, 1] - v0[:, 1] * p[:, 0]) / np.where(ok, den, 1), -1)
    hit = ok & (u >= -1e-9) & (w >= -1e-9) & (u + w <= 1 + 1e-9)
    if not hit.any():
        return None
    z = a[:, 2] + u * (b - a)[:, 2] + w * (c - a)[:, 2]
    return float(z[hit].min())


anchors = json.load(open(A.anchors))["sets"] if os.path.exists(A.anchors) else {}
centres, mm = {}, 1000.0
for i, side in enumerate(("left", "right")):
    tris, v, Rs, ps = sole_triangles(side)
    print(f"\n── {side}_foot ──")
    print("site axes in the level trunk frame (rows x, y, z):")
    for n, ax in zip("xyz", Rs.T):
        print(f"   {n}: [{ax[0]:+.4f} {ax[1]:+.4f} {ax[2]:+.4f}]")
    tilt = np.degrees(np.arccos(np.clip(Rs[2, 2], -1, 1)))
    yaw = np.degrees(np.arctan2(Rs[1, 0], Rs[0, 0]))
    print(f"site z tilt from vertical {tilt:.2f}°, heading of site x vs trunk x {yaw:+.2f}°, "
          f"site origin in trunk [{ps[0] * mm:+.1f} {ps[1] * mm:+.1f} {ps[2] * mm:+.1f}] mm")
    zw = v @ Rs[2] + ps[2]  # world z of every sole vertex (trunk level)
    lo = zw.min()
    patch = v[zw <= lo + A.patch_mm / mm]
    for label, pts in (("footprint (all vertices)", v), (f"contact patch (≤ {A.patch_mm} mm above lowest)", patch)):
        mn, mx = pts.min(0), pts.max(0)
        c = (mn + mx) / 2
        print(f"{label}: x {mn[0] * mm:+.2f}…{mx[0] * mm:+.2f}  y {mn[1] * mm:+.2f}…{mx[1] * mm:+.2f} mm → "
              f"{(mx[0] - mn[0]) * mm:.1f} x {(mx[1] - mn[1]) * mm:.1f} mm, centre ({c[0] * mm:+.2f}, {c[1] * mm:+.2f}) mm"
              f"  [{len(pts)} vertices]")
    print(f"lowest sole point {lo * mm:+.2f} mm in trunk z; site origin {(ps[2] - lo) * mm:+.2f} mm above it; "
          f"sole z in site frame {v[:, 2].min() * mm:+.2f}…{v[:, 2].max() * mm:+.2f} mm")
    mn, mx = v.min(0), v.max(0)
    c_site = np.array([(mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2, 0.0])
    centres[side] = ps + Rs @ c_site
    for name, s in anchors.items():
        pts = np.array(s[side])
        gaps = [None if (z := ray_down(tris, p[0], p[1])) is None else (p[2] - z) * mm for p in pts]
        miss = sum(g is None for g in gaps)
        hit = np.array([g for g in gaps if g is not None])
        inside = ((pts[:, 0] >= mn[0]) & (pts[:, 0] <= mx[0]) & (pts[:, 1] >= mn[1]) & (pts[:, 1] <= mx[1])).sum()
        stat = f"|gap| mean {np.abs(hit).mean():.2f} max {np.abs(hit).max():.2f} mm" if len(hit) else "no hit"
        print(f"anchors {name:8s}: {len(pts) - miss}/{len(pts)} rays hit the sole, {inside}/{len(pts)} inside the "
              f"footprint bbox, {stat}; x {pts[:, 0].min() * mm:+.1f}…{pts[:, 0].max() * mm:+.1f} "
              f"y {pts[:, 1].min() * mm:+.1f}…{pts[:, 1].max() * mm:+.1f} mm")

dl = centres["left"] - centres["right"]
print(f"\nHOME (standing) sole-centre spacing: lateral {dl[1] * mm:.1f} mm (dx {dl[0] * mm:+.2f}, dz {dl[2] * mm:+.2f}); "
      f"site-origin spacing {(d.site_xpos[m.site('left_foot').id] - d.site_xpos[m.site('right_foot').id])[1] * mm:.1f} mm")
