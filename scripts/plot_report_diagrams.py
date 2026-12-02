"""Draw the report diagrams: paper roadmap, BAM actuator chain, policy I/O loop.

    uv run python scripts/plot_report_diagrams.py   # -> docs/report/fig0, fig11, fig12

fig10_methodology.png is a headless-Edge screenshot of the methodology web diagram.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "report"
INK, INK2, LINE, SURF = "#0b0b0b", "#52514e", "#8a948e", "#fcfcfb"
ACCENT = "#c2570c"
LANES = {"design": "#e9eef2", "train": "#eaf1ea", "deploy": "#f3eee8"}
plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]


def arrow(ax, p, q, color=LINE, dashed=False, rad=0.0, lw=1.2):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, color=color, lw=lw,
                                 linestyle=(0, (4, 3)) if dashed else "-",
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def roadmap():
    fig, ax = plt.subplots(figsize=(11, 4.3))
    ax.set_xlim(0, 25.6)
    ax.set_ylim(0, 11.2)
    ax.axis("off")
    stages = [
        ("1  Robot description", "design", [
            "Onshape CAD export", "MJCF: training model", "URDF / Xacro: ROS, tools",
            "~25 cm · 0.74 kg", "14 × XL330 servos", "IMU · foot contacts"]),
        ("2  Physics & sim", "design", [
            "MuJoCo Warp (GPU), mjlab", "BAM actuator model", "voltage limits · friction",
            "domain randomization", "noise · delays · IMU tilt", "4096 robots in parallel"]),
        ("3  RL training", "train", [
            "walk · dance · random steps", "rewards · commands", "curricula",
            "PPO (rsl_rl) actor-critic", "MLP 512-256-128", "61-D obs → 14 targets"]),
        ("4  ONNX export", "train", [
            "scripts/export.py", "normalizer baked in", "sim-to-sim check",
            "CPU MuJoCo + BAM", "50 Hz, unfiltered", "Hub manifest"]),
        ("5  Jetson (on robot)", "deploy", [
            "ONNX Runtime / TensorRT", "50 Hz control loop", "IMU + encoders in",
            "14 position targets out", "staged hardware tests"]),
    ]
    w, h, gap, y = 4.5, 6.0, 0.7, 3.4
    xs = [0.2 + i * (w + gap) for i in range(len(stages))]
    for x, (title, lane, lines) in zip(xs, stages):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.18",
                                    fc=LANES[lane], ec="none"))
        ax.text(x + 0.25, y + h - 0.55, title, ha="left", va="center", fontsize=9.5,
                fontweight="bold", color=INK)
        for j, ln in enumerate(lines):
            ax.text(x + 0.25, y + h - 1.4 - j * 0.74, ln, ha="left", va="center",
                    fontsize=7.6, color=INK2)
    for a, b in zip(xs, xs[1:]):
        arrow(ax, (a + w + 0.06, y + h / 2), (b - 0.06, y + h / 2), color=INK2, lw=1.5)
    ax.text(0.2, 10.6, "Paper roadmap: from robot description to a policy running on the robot",
            fontsize=11.5, fontweight="bold", color=INK)
    ax.add_patch(FancyArrowPatch((xs[4] + w / 2, y - 0.1), (xs[1] + w / 2, y - 0.1),
                                 arrowstyle="-|>", mutation_scale=10, color=ACCENT, lw=1.3,
                                 linestyle=(0, (4, 3)), connectionstyle="arc3,rad=-0.18"))
    ax.text((xs[1] + xs[4] + w) / 2, 0.55,
            "sim-to-real gap → refine the model, domain randomization and rewards",
            ha="center", fontsize=8.5, color=ACCENT)
    fig.savefig(OUT / "fig0_roadmap.png", dpi=220, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)


def card(ax, x, y, w, h, title, lines, fc="#ffffff", ec="#c4cbc6", title_fs=8.6, line_fs=7.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.15",
                                fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h - 0.45, title, ha="center", va="center", fontsize=title_fs,
            fontweight="bold", color=INK)
    for j, ln in enumerate(lines):
        ax.text(x + w / 2, y + h - 1.05 - j * 0.5, ln, ha="center", va="center",
                fontsize=line_fs, color=INK2)


def bam_chain():
    fig, ax = plt.subplots(figsize=(11, 3.0))
    ax.set_xlim(0, 30.4)
    ax.set_ylim(0, 8.0)
    ax.axis("off")
    ax.text(0.2, 7.6, "BAM actuator model: how one policy action becomes joint torque in simulation",
            fontsize=11, fontweight="bold", color=INK, va="center")
    blocks = [
        ("Policy action", ["14 offsets (rad)", "every 20 ms"], "#eaf1ea"),
        ("Target angle", ["q* = home + action", "delay 15–30 ms"], "#ffffff"),
        ("Firmware P loop", ["as in the XL330", "kp = 200", "error q* − q"], "#ffffff"),
        ("Voltage drive", ["PWM duty × battery", "6.5–8.2 V", "sags under load"], "#ffffff"),
        ("DC motor", ["resistance", "back-EMF", "torque constant"], "#ffffff"),
        ("Gearbox friction", ["model M6: Coulomb,", "Stribeck, viscous,", "load-dependent"], "#f3eee8"),
        ("MuJoCo joint", ["torque τ applied", "physics at 200 Hz"], "#e9eef2"),
    ]
    w, h, gap, y = 3.7, 2.7, 0.45, 2.6
    xs = [0.2 + i * (w + gap) for i in range(len(blocks))]
    for x, (t, lines, fc) in zip(xs, blocks):
        card(ax, x, y, w, h, t, lines, fc=fc)
    for a, b in zip(xs, xs[1:]):
        arrow(ax, (a + w + 0.04, y + h / 2), (b - 0.04, y + h / 2), color=INK2, lw=1.3)
    # encoder feedback: joint angle back to the firmware loop
    ax.add_patch(FancyArrowPatch((xs[6] + w / 2, y - 0.05), (xs[2] + w / 2, y - 0.05),
                                 arrowstyle="-|>", mutation_scale=9, color=LINE, lw=1.2,
                                 linestyle=(0, (4, 3)), connectionstyle="arc3,rad=-0.12"))
    ax.text((xs[2] + xs[6] + w) / 2, 0.75, "encoder: measured joint angle q fed back to the firmware loop",
            ha="center", fontsize=8, color=INK2)
    ax.text(xs[5] + w / 2, y + h + 0.35, "friction × 0.9–1.1 per episode", ha="center",
            fontsize=7.4, color=ACCENT)
    ax.text(xs[3] + w / 2, y + h + 0.35, "voltage randomized per robot", ha="center",
            fontsize=7.4, color=ACCENT)
    fig.savefig(OUT / "fig11_bam_chain.png", dpi=220, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)


def io_loop():
    fig, ax = plt.subplots(figsize=(11, 4.9))
    ax.set_xlim(0, 30.4)
    ax.set_ylim(0, 13.4)
    ax.axis("off")
    ax.text(0.2, 13.0, "Policy input/output: one 50 Hz control step", fontsize=11,
            fontweight="bold", color=INK, va="center")
    # inputs
    card(ax, 0.2, 6.3, 5.6, 4.6, "Robot sensors", ["IMU gyro (3)", "IMU gravity direction (3)",
         "14 joint angles", "14 joint velocities", "from the servo encoders"], fc="#e9eef2")
    card(ax, 0.2, 1.4, 5.6, 4.2, "Commands", ["twist: vx, vy, wz (3)", "head pose (4)",
         "body pose (6)", "from joystick or task"], fc="#f3eee8")
    card(ax, 7.4, 3.6, 5.0, 5.0, "Observation", ["61 values, float32", "48 proprioception",
         "+ 13 command", "(incl. last action 14)"])
    card(ax, 14.0, 3.6, 5.0, 5.0, "ONNX policy", ["input  obs [1, 61]", "normalizer (baked in)",
         "MLP 512-256-128, ELU", "output actions [1, 14]"], fc="#eaf1ea")
    card(ax, 20.6, 3.6, 4.4, 5.0, "Servo targets", ["q* = home pose", "+ action (rad)",
         "14 joints", "no filtering"])
    card(ax, 26.4, 3.6, 3.8, 5.0, "14 × XL330", ["position mode", "(BAM model", "in simulation)"],
         fc="#e9eef2")
    arrow(ax, (5.9, 8.6), (7.3, 7.0), color=INK2, lw=1.3)
    arrow(ax, (5.9, 3.5), (7.3, 5.2), color=INK2, lw=1.3)
    for a, b in ((12.5, 14.0), (19.1, 20.6), (25.1, 26.4)):
        arrow(ax, (a, 6.1), (b - 0.05, 6.1), color=INK2, lw=1.3)
    # last action fed back into the next observation
    ax.add_patch(FancyArrowPatch((22.8, 8.7), (9.9, 8.7), arrowstyle="-|>", mutation_scale=9,
                                 color=LINE, lw=1.1, linestyle=(0, (4, 3)),
                                 connectionstyle="arc3,rad=0.25"))
    ax.text(16.5, 10.75, "last action → next observation", ha="center", fontsize=7.6, color=INK2)
    # physical loop back to the sensors, routed over the top
    ax.plot([28.3, 28.3, 3.0], [8.7, 11.7, 11.7], color=ACCENT, lw=1.2, linestyle=(0, (4, 3)))
    arrow(ax, (3.0, 11.7), (3.0, 10.95), color=ACCENT, lw=1.2)
    ax.text(17.0, 12.1, "the robot moves; sensors are read again 20 ms later", ha="center",
            fontsize=8, color=ACCENT)
    fig.savefig(OUT / "fig12_io_loop.png", dpi=220, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    roadmap()
    bam_chain()
    io_loop()
    print("wrote fig0_roadmap.png, fig11_bam_chain.png, fig12_io_loop.png "
          "(fig10_methodology.png is a screenshot of the web diagram)")
