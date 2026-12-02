"""PPO vs FastTD3 on Mjlab-Velocity-Flat-MicroDuck, against real elapsed time.

    uv run python scripts/plot_ppo_vs_fasttd3.py [--ppo DIR] [--td3 DIR] [--out PNG]

Reads the two runs' TensorBoard event files (pull them from the HPC first, e.g.
logs/hpc_live/{ppo,td3}). The x-axis is each event's own wall-clock time minus the
run's first event, so both algorithms are compared on the budget they were given
(same GPU type, same 4096 envs, same 8 h). Four small multiples, one y-axis each.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STEP_DT = 0.02  # s per env step (50 Hz policy)
# mjlab's twist error metrics are accumulated per episode and divided by the step count
# of the LONGEST command window (velocity_command.py: err / max_command_step), not by the
# episode length. Velocity-Flat resamples the twist every 3-8 s -> 400 steps. Mean error
# per step = logged value * MAX_CMD_STEPS / episode length in steps.
MAX_CMD_STEPS = 8.0 / STEP_DT

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
RUNS = (("ppo", "PPO (rsl_rl)", "#2a78d6"), ("td3", "FastTD3", "#eb6834"))  # categorical slots 1, 2
# (tag, title, hint, transform): transform is None, a scale factor, or "per_step"
PANELS = (
    ("Train/mean_reward", "Mean episode reward", "higher is better", None),
    ("Train/mean_episode_length", "Episode length (s)", "20 s = never falls", STEP_DT),
    ("Metrics/twist/error_vel_xy", "Speed tracking error (m/s)", "mean per step · lower is better", "per_step"),
    ("Metrics/twist/error_vel_yaw", "Turn-rate tracking error (rad/s)", "mean per step · lower is better", "per_step"),
)


def per_step(run: dict, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Logged episode-accumulated error -> mean error per step (see MAX_CMD_STEPS)."""
    ex, ey = run["Train/mean_episode_length"]
    ep_steps = np.interp(x, ex, ey)  # align on wall time; both are logged once per update
    return y * MAX_CMD_STEPS / np.maximum(ep_steps, 1.0)


def load(d: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    ea = EventAccumulator(str(d), size_guidance={"scalars": 0})
    ea.Reload()
    out, t0 = {}, None
    for tag in ea.Tags()["scalars"]:
        ev = ea.Scalars(tag)
        if ev:
            t0 = min(t0, ev[0].wall_time) if t0 is not None else ev[0].wall_time
    for tag in ea.Tags()["scalars"]:
        ev = ea.Scalars(tag)
        out[tag] = (np.array([e.wall_time - t0 for e in ev]) / 3600.0, np.array([e.value for e in ev]))
    return out


def ema(y: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    o = np.empty_like(y, dtype=float)
    acc = y[0]
    for i, v in enumerate(y):
        acc = alpha * v + (1 - alpha) * acc
        o[i] = acc
    return o


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppo", default=str(ROOT / "logs/hpc_live/ppo"))
    ap.add_argument("--td3", default=str(ROOT / "logs/hpc_live/td3"))
    ap.add_argument("--out", default=str(ROOT / "docs/report/live_ppo_vs_fasttd3.png"))
    a = ap.parse_args()
    data = {"ppo": load(Path(a.ppo)), "td3": load(Path(a.td3))}
    hours = max(data[k]["Train/mean_reward"][0][-1] for k in data)

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.facecolor": SURF, "figure.facecolor": SURF, "savefig.facecolor": SURF,
    })
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharex=True)
    for ax, (tag, title, hint, scale) in zip(axes.flat, PANELS):
        ends = []
        for key, label, color in RUNS:
            if tag not in data[key]:
                continue
            x, y = data[key][tag]
            if scale == "per_step":
                y = per_step(data[key], x, y)
            elif scale:
                y = y * scale
            ax.plot(x, y, color=color, lw=1.0, alpha=0.25, solid_capstyle="round")
            ys = ema(y)
            ax.plot(x, ys, color=color, lw=2.0, solid_capstyle="round", label=label)
            ends.append((ys[-1], x[-1], label, color))
        # direct end labels (2 series), nudged apart if they collide
        ends.sort()
        span = np.diff(ax.get_ylim())[0]
        last = None
        for v, xe, label, color in ends:
            yv = v if last is None or v - last > 0.07 * span else last + 0.07 * span
            ax.annotate(f"{label}  {v:.2f}" if abs(v) < 10 else f"{label}  {v:.0f}",
                        (xe, yv), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=INK2)
            last = yv
        ax.set_title(title, loc="left", fontsize=11, color=INK, pad=14)
        ax.text(0, 1.015, hint, transform=ax.transAxes, fontsize=8.5, color=INK2, va="bottom")
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlim(0, hours * 1.22)  # room for end labels
    for ax in axes[1]:
        ax.set_xlabel("Elapsed training time (hours)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
    span = f"full {hours:.0f} h" if hours >= 7.9 else f"first {hours * 60:.0f} min"
    fig.suptitle(
        f"Walking (Velocity-Flat): PPO vs FastTD3, {span} "
        "— same V100, 4096 robots each", x=0.01, ha="left", fontsize=12.5, color=INK, y=0.995)
    note = "Faint = raw log points, solid = smoothed (EMA). Tracking errors are mean per step."
    if hours < 7.9:
        note += " Live snapshot; runs end at 8 h."
    fig.text(0.01, 0.955, note, fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=160, bbox_inches="tight")
    print("wrote", a.out)
    for key, label, _ in RUNS:
        x, y = data[key]["Train/mean_reward"]
        _, L = data[key]["Train/mean_episode_length"]
        print(f"{label:13s} t={x[-1] * 60:5.1f} min  reward {ema(y)[-1]:6.1f}  episode {L[-1] * STEP_DT:4.1f} s")


if __name__ == "__main__":
    main()
