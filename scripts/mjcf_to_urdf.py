"""Generate microduck.urdf and microduck.xacro from the MuJoCo (MJCF) model.

    uv run python scripts/mjcf_to_urdf.py            # writes robot/microduck/urdf/
    uv run python scripts/mjcf_to_urdf.py --check    # also verifies the URDF against the MJCF

The MJCF (exported from Onshape by onshape-to-robot) stays the source of truth for
training. This script converts it so the robot can be used by URDF tooling (ROS,
RViz, Pinocchio, Isaac, papers). Re-run it whenever robot_walk.xml changes; never
hand-edit the generated files.

Mapping:
  MJCF body           -> URDF link (same name, one-to-one)
  hinge joint         -> revolute joint (origin = child body pose in parent frame,
                         axis in child frame, limits = MJCF range)
  <inertial>          -> <inertial> (mass, CoM, full inertia tensor in link frame)
  geom class visual   -> <visual>; class collision / self_collision_only -> <collision>
  free joint          -> dropped: trunk_base is the floating-base root link
"""

from __future__ import annotations

import argparse
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ROBOT_DIR = REPO / "src" / "mjlab_microduck" / "robot" / "microduck"
MJCF = ROBOT_DIR / "robot_walk.xml"
OUT_DIR = ROBOT_DIR / "urdf"
MESH_DIR = "../assets"  # relative to OUT_DIR, so the files load without ROS

# Dynamixel XL330-M288-T datasheet values at 5 V: stall torque 0.52 N·m, no-load
# speed 103 rpm (10.8 rad/s). The MJCF position actuator clamps at 0.96 N·m, but the
# BAM actuator model used in training computes torque from voltage, not from this.
SERVO_EFFORT = 0.52
SERVO_VELOCITY = 10.8

VISUAL_CLASSES = {"visual"}
COLLISION_CLASSES = {"collision", "self_collision_only"}


# ---------------------------------------------------------------- math helpers
def fmt(x: float) -> str:
    """Compact float with enough digits for sub-micrometre round trips."""
    if abs(x) < 1e-15:
        return "0"
    return f"{x:.12g}"


def vec(v) -> str:
    return " ".join(fmt(float(x)) for x in v)


def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def mat_to_rpy(r: np.ndarray) -> tuple[float, float, float]:
    """URDF rpy: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    sp = -r[2, 0]
    if abs(sp) > 1 - 1e-12:  # gimbal lock: pitch = ±90°, put everything in yaw
        pitch = math.copysign(math.pi / 2, sp)
        roll = 0.0
        yaw = math.atan2(-r[0, 1], r[1, 1])
    else:
        pitch = math.asin(sp)
        roll = math.atan2(r[2, 1], r[2, 2])
        yaw = math.atan2(r[1, 0], r[0, 0])
    return roll, pitch, yaw


def quat_to_rpy(q) -> tuple[float, float, float]:
    return mat_to_rpy(quat_to_mat(q))


def floats(s: str | None, default):
    return [float(x) for x in s.split()] if s else list(default)


# ---------------------------------------------------------------- model
@dataclass
class Geom:
    mesh_file: str  # file name inside assets/
    xyz: list[float]
    rpy: tuple[float, float, float]
    material: str | None
    name: str | None


@dataclass
class Link:
    name: str
    mass: float
    com: list[float]
    inertia: dict[str, float]  # ixx iyy izz ixy ixz iyz
    visuals: list[Geom] = field(default_factory=list)
    collisions: list[Geom] = field(default_factory=list)


@dataclass
class Joint:
    name: str
    parent: str
    child: str
    xyz: list[float]
    rpy: tuple[float, float, float]
    axis: list[float]
    lower: float
    upper: float
    damping: float
    friction: float


@dataclass
class Robot:
    name: str
    links: list[Link]
    joints: list[Joint]
    materials: dict[str, list[float]]
    mesh_files: dict[str, str]


def load_robot(mjcf: Path) -> Robot:
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(mjcf))
    root = ET.parse(mjcf).getroot()

    mesh_files = {}
    for m in root.iter("mesh"):
        f = m.get("file")
        mesh_files[m.get("name") or Path(f).stem] = Path(f).name
    materials = {
        m.get("name"): floats(m.get("rgba"), (0.5, 0.5, 0.5, 1))
        for m in root.iter("material")
    }

    links: list[Link] = []
    joints: list[Joint] = []

    def walk(body: ET.Element, parent: str | None):
        name = body.get("name")
        bid = model.body(name).id

        inert = body.find("inertial")
        if inert is None:
            raise ValueError(f"body {name} has no <inertial>")
        ixx, iyy, izz, ixy, ixz, iyz = floats(inert.get("fullinertia"), [0] * 6)
        link = Link(
            name=name,
            mass=float(inert.get("mass")),
            com=floats(inert.get("pos"), (0, 0, 0)),
            inertia=dict(ixx=ixx, iyy=iyy, izz=izz, ixy=ixy, ixz=ixz, iyz=iyz),
        )
        for g in body.findall("geom"):
            if g.get("type") != "mesh":
                raise ValueError(f"non-mesh geom in {name}: not handled")
            geom = Geom(
                mesh_file=mesh_files[g.get("mesh")],
                xyz=floats(g.get("pos"), (0, 0, 0)),
                rpy=quat_to_rpy(floats(g.get("quat"), (1, 0, 0, 0))),
                material=g.get("material"),
                name=g.get("name"),
            )
            cls = g.get("class")
            if cls in VISUAL_CLASSES:
                link.visuals.append(geom)
            elif cls in COLLISION_CLASSES:
                link.collisions.append(geom)
            else:
                raise ValueError(f"geom class {cls!r} in {name}: not handled")
        links.append(link)

        hinges = [j for j in body.findall("joint") if j.get("type", "hinge") == "hinge"]
        if parent is not None:
            if len(hinges) != 1:
                raise ValueError(f"body {name}: expected 1 hinge, found {len(hinges)}")
            jname = hinges[0].get("name")
            if jname.startswith("passive_"):
                raise ValueError(f"passive joint {jname}: use a model without them")
            j = model.joint(jname)
            dof = model.jnt_dofadr[j.id]
            if np.any(np.abs(model.jnt_pos[j.id]) > 1e-12):
                raise ValueError(f"joint {jname} is offset from its body origin")
            joints.append(
                Joint(
                    name=jname,
                    parent=parent,
                    child=name,
                    xyz=list(model.body_pos[bid]),
                    rpy=quat_to_rpy(model.body_quat[bid]),
                    axis=list(model.jnt_axis[j.id]),
                    lower=float(model.jnt_range[j.id][0]),
                    upper=float(model.jnt_range[j.id][1]),
                    damping=float(model.dof_damping[dof]),
                    friction=float(model.dof_frictionloss[dof]),
                )
            )
        for child in body.findall("body"):
            walk(child, name)

    world = root.find("worldbody")
    bodies = world.findall("body")
    if len(bodies) != 1:
        raise ValueError("expected a single root body")
    walk(bodies[0], None)
    return Robot(root.get("model"), links, joints, materials, mesh_files)


# ---------------------------------------------------------------- writers
HEADER = """<!-- Generated by scripts/mjcf_to_urdf.py from {src}. Do not edit by hand: re-run the script. -->
<!-- Floating base: trunk_base is the root link. The MJCF free joint has no URDF equivalent;
     add a floating/world joint in your own tooling if it needs one. -->
<!-- Servo limits: Dynamixel XL330-M288-T at 5 V (stall 0.52 N·m, no-load 10.8 rad/s).
     Joint damping/friction come from the MJCF "chosen_actuator" class (identified on hardware);
     in training the BAM actuator model replaces them. -->
<!-- Mesh paths are relative to this file so it loads without ROS. For ROS, change them to
     package://<your_pkg>/... (in the xacro: the mesh_dir property). -->
"""

MUJOCO_EXT = (
    '  <!-- MuJoCo-only block (ignored by ROS tools): lets mujoco.MjModel.from_xml_path load this file. -->\n'
    '  <mujoco>\n'
    '    <compiler meshdir="{mesh_dir}" strippath="true" discardvisual="false" fusestatic="false"/>\n'
    "  </mujoco>\n"
)


def _material_lines(robot: Robot, indent: str) -> list[str]:
    used = sorted(
        {g.material for l in robot.links for g in l.visuals if g.material}
    )
    return [
        f'{indent}<material name="{m}"><color rgba="{vec(robot.materials[m])}"/></material>'
        for m in used
    ]


def write_urdf(robot: Robot, path: Path, src: str):
    L = ['<?xml version="1.0"?>', HEADER.format(src=src).rstrip(), f'<robot name="{robot.name}">']
    L.append(MUJOCO_EXT.format(mesh_dir=MESH_DIR).rstrip("\n"))
    L += _material_lines(robot, "  ")
    for link in robot.links:
        L.append(f'  <link name="{link.name}">')
        i = link.inertia
        L += [
            "    <inertial>",
            f'      <origin xyz="{vec(link.com)}" rpy="0 0 0"/>',
            f'      <mass value="{fmt(link.mass)}"/>',
            f'      <inertia ixx="{fmt(i["ixx"])}" ixy="{fmt(i["ixy"])}" ixz="{fmt(i["ixz"])}" '
            f'iyy="{fmt(i["iyy"])}" iyz="{fmt(i["iyz"])}" izz="{fmt(i["izz"])}"/>',
            "    </inertial>",
        ]
        for tag, geoms in (("visual", link.visuals), ("collision", link.collisions)):
            for k, g in enumerate(geoms):
                gname = g.name or (f"{link.name}_collision_{k}" if tag == "collision" else None)
                name = f' name="{gname}"' if gname else ""
                L.append(f"    <{tag}{name}>")
                L.append(f'      <origin xyz="{vec(g.xyz)}" rpy="{vec(g.rpy)}"/>')
                L.append(f'      <geometry><mesh filename="{MESH_DIR}/{g.mesh_file}"/></geometry>')
                if tag == "visual" and g.material:
                    L.append(f'      <material name="{g.material}"/>')
                L.append(f"    </{tag}>")
        L.append("  </link>")
    for j in robot.joints:
        L += [
            f'  <joint name="{j.name}" type="revolute">',
            f'    <parent link="{j.parent}"/>',
            f'    <child link="{j.child}"/>',
            f'    <origin xyz="{vec(j.xyz)}" rpy="{vec(j.rpy)}"/>',
            f'    <axis xyz="{vec(j.axis)}"/>',
            f'    <limit lower="{fmt(j.lower)}" upper="{fmt(j.upper)}" '
            f'effort="{fmt(SERVO_EFFORT)}" velocity="{fmt(SERVO_VELOCITY)}"/>',
            f'    <dynamics damping="{fmt(j.damping)}" friction="{fmt(j.friction)}"/>',
            "  </joint>",
        ]
    L.append("</robot>")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def write_xacro(robot: Robot, path: Path, src: str):
    damping = {j.damping for j in robot.joints}
    friction = {j.friction for j in robot.joints}
    if len(damping) != 1 or len(friction) != 1:
        raise ValueError("joints have different dynamics; extend the servo_joint macro")
    L = [
        '<?xml version="1.0"?>',
        HEADER.format(src=src).rstrip(),
        "<!-- Left and right legs are not exact mirrors in the CAD export (different frame",
        "     conventions per side), so there is no single leg macro: the repeated pieces",
        "     (servo joint, mesh visual/collision, inertial) are macros instead. -->",
        f'<robot name="{robot.name}" xmlns:xacro="http://www.ros.org/wiki/xacro">',
        f'  <xacro:property name="mesh_dir" value="{MESH_DIR}"/>',
        f'  <xacro:property name="servo_effort" value="{fmt(SERVO_EFFORT)}"/>',
        f'  <xacro:property name="servo_velocity" value="{fmt(SERVO_VELOCITY)}"/>',
        f'  <xacro:property name="servo_damping" value="{fmt(damping.pop())}"/>',
        f'  <xacro:property name="servo_friction" value="{fmt(friction.pop())}"/>',
        "",
        '  <xacro:macro name="servo_joint" params="name parent child xyz rpy lower upper axis:=\'0 0 1\'">',
        '    <joint name="${name}" type="revolute">',
        '      <parent link="${parent}"/>',
        '      <child link="${child}"/>',
        '      <origin xyz="${xyz}" rpy="${rpy}"/>',
        '      <axis xyz="${axis}"/>',
        '      <limit lower="${lower}" upper="${upper}" effort="${servo_effort}" velocity="${servo_velocity}"/>',
        '      <dynamics damping="${servo_damping}" friction="${servo_friction}"/>',
        "    </joint>",
        "  </xacro:macro>",
        "",
        '  <xacro:macro name="link_inertial" params="mass xyz ixx iyy izz ixy ixz iyz">',
        "    <inertial>",
        '      <origin xyz="${xyz}" rpy="0 0 0"/>',
        '      <mass value="${mass}"/>',
        '      <inertia ixx="${ixx}" ixy="${ixy}" ixz="${ixz}" iyy="${iyy}" iyz="${iyz}" izz="${izz}"/>',
        "    </inertial>",
        "  </xacro:macro>",
        "",
        '  <xacro:macro name="mesh_visual" params="mesh xyz rpy material">',
        "    <visual>",
        '      <origin xyz="${xyz}" rpy="${rpy}"/>',
        '      <geometry><mesh filename="${mesh_dir}/${mesh}"/></geometry>',
        '      <material name="${material}"/>',
        "    </visual>",
        "  </xacro:macro>",
        "",
        '  <xacro:macro name="mesh_collision" params="mesh xyz rpy name">',
        '    <collision name="${name}">',
        '      <origin xyz="${xyz}" rpy="${rpy}"/>',
        '      <geometry><mesh filename="${mesh_dir}/${mesh}"/></geometry>',
        "    </collision>",
        "  </xacro:macro>",
        "",
        "  <!-- MuJoCo-only block (ignored by ROS tools). -->",
        "  <mujoco>",
        '    <compiler meshdir="${mesh_dir}" strippath="true" discardvisual="false" fusestatic="false"/>',
        "  </mujoco>",
    ]
    L += _material_lines(robot, "  ")
    for link in robot.links:
        i = link.inertia
        L.append("")
        L.append(f'  <link name="{link.name}">')
        L.append(
            f'    <xacro:link_inertial mass="{fmt(link.mass)}" xyz="{vec(link.com)}" '
            f'ixx="{fmt(i["ixx"])}" iyy="{fmt(i["iyy"])}" izz="{fmt(i["izz"])}" '
            f'ixy="{fmt(i["ixy"])}" ixz="{fmt(i["ixz"])}" iyz="{fmt(i["iyz"])}"/>'
        )
        for g in link.visuals:
            if g.name or not g.material:
                raise ValueError("named or material-less visual: extend mesh_visual")
            L.append(
                f'    <xacro:mesh_visual mesh="{g.mesh_file}" xyz="{vec(g.xyz)}" '
                f'rpy="{vec(g.rpy)}" material="{g.material}"/>'
            )
        for k, g in enumerate(link.collisions):
            name = g.name or f"{link.name}_collision_{k}"
            L.append(
                f'    <xacro:mesh_collision mesh="{g.mesh_file}" xyz="{vec(g.xyz)}" '
                f'rpy="{vec(g.rpy)}" name="{name}"/>'
            )
        L.append("  </link>")
    L.append("")
    for j in robot.joints:
        axis = "" if np.allclose(j.axis, (0, 0, 1)) else f' axis="{vec(j.axis)}"'
        L.append(
            f'  <xacro:servo_joint name="{j.name}" parent="{j.parent}" child="{j.child}" '
            f'xyz="{vec(j.xyz)}" rpy="{vec(j.rpy)}" lower="{fmt(j.lower)}" upper="{fmt(j.upper)}"{axis}/>'
        )
    L.append("</robot>")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- verification
def check(urdf: Path, mjcf: Path, n_random: int = 20, seed: int = 0) -> float:
    """Compare the URDF (loaded by MuJoCo) against the MJCF. Returns max FK error [m]."""
    import mujoco

    a = mujoco.MjModel.from_xml_path(str(mjcf))
    b = mujoco.MjModel.from_xml_path(str(urdf))
    da, db = mujoco.MjData(a), mujoco.MjData(b)

    names_a = [a.body(i).name for i in range(1, a.nbody)]
    names_b = [b.body(i).name for i in range(1, b.nbody)]
    hinges_a = [a.joint(i).name for i in range(a.njnt) if a.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
    hinges_b = [b.joint(i).name for i in range(b.njnt)]
    print(f"bodies  MJCF {len(names_a)}  URDF {len(names_b)}  same names: {sorted(names_a) == sorted(names_b)}")
    print(f"hinges  MJCF {len(hinges_a)}  URDF {len(hinges_b)}  same names: {sorted(hinges_a) == sorted(hinges_b)}")
    print(f"mass    MJCF {a.body_mass.sum():.6f} kg  URDF {b.body_mass.sum():.6f} kg")
    assert sorted(names_a) == sorted(names_b) and sorted(hinges_a) == sorted(hinges_b)

    rng_err = max(
        np.abs(a.jnt_range[a.joint(n).id] - b.jnt_range[b.joint(n).id]).max() for n in hinges_a
    )
    print(f"max joint range diff: {rng_err:.2e} rad")
    inert_err = max(
        np.abs(a.body_mass[a.body(n).id] - b.body_mass[b.body(n).id]) for n in names_a
    )
    ipos_err = max(
        np.linalg.norm(a.body_ipos[a.body(n).id] - b.body_ipos[b.body(n).id]) for n in names_a
    )
    iner_err = max(
        np.abs(a.body_inertia[a.body(n).id] - b.body_inertia[b.body(n).id]).max() for n in names_a
    )
    print(f"max per-body mass diff {inert_err:.2e} kg, CoM diff {ipos_err:.2e} m, principal inertia diff {iner_err:.2e} kg m^2")

    def geoms_by_body(m, d):
        out = {}
        for g in range(m.ngeom):
            bname = m.body(m.geom_bodyid[g]).name
            out.setdefault(bname, []).append(
                np.concatenate([d.geom_xpos[g], d.geom_xmat[g]])
            )
        return {k: np.array(sorted(v, key=lambda r: tuple(np.round(r, 6)))) for k, v in out.items()}

    def rot_err(ra, rb):  # angle of ra^T rb, via chord length (no acos precision loss)
        return 2 * math.asin(min(1.0, np.linalg.norm(ra - rb) / (2 * math.sqrt(2))))

    print(f"geoms   MJCF {a.ngeom}  URDF {b.ngeom}")
    rng = np.random.default_rng(seed)
    worst_pos, worst_rot, worst_geom = 0.0, 0.0, 0.0
    poses = [None] + [rng.uniform(0, 1, len(hinges_a)) for _ in range(n_random)]
    for p in poses:
        da.qpos[:] = 0
        da.qpos[3] = 1.0  # MJCF free joint: trunk at origin, identity orientation
        db.qpos[:] = 0
        for k, n in enumerate(hinges_a):
            ja, jb = a.joint(n).id, b.joint(n).id
            lo, hi = a.jnt_range[ja]
            q = 0.0 if p is None else lo + p[k] * (hi - lo)
            da.qpos[a.jnt_qposadr[ja]] = q
            db.qpos[b.jnt_qposadr[jb]] = q
        mujoco.mj_kinematics(a, da)
        mujoco.mj_kinematics(b, db)
        for n in names_a:
            ia, ib = a.body(n).id, b.body(n).id
            worst_pos = max(worst_pos, np.linalg.norm(da.xpos[ia] - db.xpos[ib]))
            worst_rot = max(
                worst_rot, rot_err(da.xmat[ia].reshape(3, 3), db.xmat[ib].reshape(3, 3))
            )
        ga, gb = geoms_by_body(a, da), geoms_by_body(b, db)
        assert ga.keys() == gb.keys() and all(ga[k].shape == gb[k].shape for k in ga)
        worst_geom = max(worst_geom, max(np.abs(ga[k] - gb[k]).max() for k in ga))
    print(
        f"FK over {len(poses)} poses (zero + {n_random} random in range): "
        f"max body position error {worst_pos:.2e} m, max orientation error {worst_rot:.2e} rad, "
        f"max geom pose error {worst_geom:.2e}"
    )
    return worst_pos


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mjcf", type=Path, default=MJCF)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--check", action="store_true", help="verify the URDF against the MJCF")
    args = ap.parse_args()

    robot = load_robot(args.mjcf)
    args.out.mkdir(parents=True, exist_ok=True)
    src = args.mjcf.name
    write_urdf(robot, args.out / "microduck.urdf", src)
    write_xacro(robot, args.out / "microduck.xacro", src)
    print(f"wrote {args.out / 'microduck.urdf'} and microduck.xacro: "
          f"{len(robot.links)} links, {len(robot.joints)} revolute joints, "
          f"{sum(l.mass for l in robot.links):.4f} kg")
    if args.check:
        check(args.out / "microduck.urdf", args.mjcf)


if __name__ == "__main__":
    main()
