"""Plot the training-dashboard figures for the report from local TensorBoard logs.

    uv run python scripts/plot_training_report.py

Reads the event files of the three finished runs (no wandb needed), writes
PNG figures + summary.json + scalars.json into docs/report/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import (  # noqa: E402
    EventAccumulator,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "report"

# name -> (log dir, label, color, max twist resampling time [s])
RUNS = {
    "athlete": (
        "logs/rsl_rl/athlete/2026-11-22_21-31-39_athlete",
        "Walking (Athlete)",
        "#2a78d6",
        8.0,
    ),
    "breakdance": (
        "logs/rsl_rl/breakdance/2026-11-21_20-32-22_breakdance",
        "Dancing (Breakdance)",
        "#eb6834",
        8.0,
    ),
    "crazy": (
        "logs/rsl_rl/crazy/2026-11-21_17-12-58_crazy",
        "Random steps (Crazy)",
        "#1baf7a",
        2.0,
    ),
}
STEP_DT = 0.02  # 50 Hz policy
POS, NEG = "#2a78d6", "#e34948"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update(
    {
        "font.family": ["Segoe UI", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK2,
        "axes.titlesize": 10.5,
        "axes.titleweight": "semibold",
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "legend.frameon": False,
        "figure.facecolor": SURF,
        "axes.facecolor": SURF,
        "savefig.facecolor": SURF,
        "lines.linewidth": 1.6,
    }
)


def load(logdir: str) -> dict[str, np.ndarray]:
    ea = EventAccumulator(str(ROOT / logdir), size_guidance={"scalars": 0})
    ea.Reload()
    return {
        t: np.array([(e.step, e.value, e.wall_time) for e in ea.Scalars(t)])
        for t in ea.Tags()["scalars"]
    }


def ema(y: np.ndarray, alpha: float = 0.04) -> np.ndarray:
    out, acc, w = np.empty_like(y, dtype=float), 0.0, 0.0
    for i, v in enumerate(y):
        acc = (1 - alpha) * acc + alpha * v
        w = (1 - alpha) * w + alpha
        out[i] = acc / w
    return out


def tail_mean(y: np.ndarray, n: int = 100) -> float:
    return float(np.mean(y[-n:]))


def save(fig, name: str) -> None:
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def bottom_legend(fig, ax) -> None:
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), bbox_to_anchor=(0.5, 0.0))


def line_panel(ax, data, key, transform=None, raw=True, end_labels=True):
    for name, (_, label, color, _) in RUNS.items():
        if key not in data[name]:
            continue
        a = data[name][key]
        x, y = a[:, 0], a[:, 1]
        if transform:
            y = transform(name, y)
        if raw:
            ax.plot(x, y, color=color, alpha=0.18, linewidth=0.8)
        ys = ema(y)
        ax.plot(x, ys, color=color, label=label)
        if end_labels:
            ax.annotate(
                f"{ys[-1]:.3g}",
                (x[-1], ys[-1]),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=8.5,
                color=INK2,
            )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = {n: load(d) for n, (d, *_rest) in RUNS.items()}
    json.dump(
        {n: {k: v[:, :2].tolist() for k, v in d.items()} for n, d in data.items()},
        open(OUT / "scalars.json", "w"),
    )

    # 1. Mean reward vs iteration
    fig, ax = plt.subplots(figsize=(7, 3.4))
    line_panel(ax, data, "Train/mean_reward")
    ax.set_title("Mean episode reward")
    ax.set_xlabel("PPO iteration")
    ax.set_ylabel("reward per episode")
    ax.legend(loc="lower right")
    save(fig, "fig1_reward_iteration.png")

    # 2. Mean reward vs wall-clock time
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for name, (_, label, color, _) in RUNS.items():
        a = data[name]["Train/mean_reward"]
        hours = (a[:, 2] - a[0, 2]) / 3600
        ax.plot(hours, a[:, 1], color=color, alpha=0.18, linewidth=0.8)
        ax.plot(hours, ema(a[:, 1]), color=color, label=label)
    ax.set_title("Mean episode reward vs wall-clock time (RTX 4050, 4096 envs)")
    ax.set_xlabel("hours since start")
    ax.set_ylabel("reward per episode")
    ax.legend(loc="lower right")
    save(fig, "fig2_reward_time.png")

    # 3. Episode length in seconds
    fig, ax = plt.subplots(figsize=(7, 3.2))
    line_panel(ax, data, "Train/mean_episode_length", lambda n, y: y * STEP_DT)
    ax.axhline(20, color=INK2, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.text(0, 20.4, "episode limit 20 s", color=INK2, fontsize=8.5)
    ax.set_ylim(0, 22)
    ax.set_title("Mean episode length")
    ax.set_xlabel("PPO iteration")
    ax.set_ylabel("seconds")
    ax.legend(loc="lower right")
    save(fig, "fig3_episode_length.png")

    # 4. Share of finished episodes that ended in a fall
    def fall_share(name):
        f = data[name]["Episode_Termination/fell_over"][:, 1]
        t = data[name]["Episode_Termination/time_out"][:, 1]
        return 100 * f / np.maximum(f + t, 1e-9)

    fig, ax = plt.subplots(figsize=(7, 3.2))
    for name, (_, label, color, _) in RUNS.items():
        x = data[name]["Episode_Termination/fell_over"][:, 0]
        ys = ema(fall_share(name))
        ax.plot(x, ys, color=color, label=label)
        ax.annotate(f"{ys[-1]:.0f}%", (x[-1], ys[-1]), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=INK2)
    ax.set_ylim(0, 100)
    ax.set_title("Episodes ending in a fall")
    ax.set_xlabel("PPO iteration")
    ax.set_ylabel("% of finished episodes")
    ax.legend(loc="upper right")
    save(fig, "fig4_fall_share.png")

    # 5. Velocity tracking error (per-step mean, de-normalized from mjlab's metric)
    def per_step(key):
        def f(name, y):
            max_cmd_steps = RUNS[name][3] / STEP_DT
            ep = data[name]["Train/mean_episode_length"][:, 1]
            return y * max_cmd_steps / np.maximum(ep, 1.0)
        return f

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    line_panel(axes[0], data, "Metrics/twist/error_vel_xy", per_step("xy"), raw=False)
    axes[0].set_title("Linear velocity error")
    axes[0].set_ylabel("m/s (mean over episode)")
    line_panel(axes[1], data, "Metrics/twist/error_vel_yaw", per_step("yaw"), raw=False)
    axes[1].set_title("Yaw rate error")
    axes[1].set_ylabel("rad/s (mean over episode)")
    for ax in axes:
        ax.set_xlabel("PPO iteration")
        ax.set_ylim(bottom=0)
    bottom_legend(fig, axes[0])
    save(fig, "fig5_tracking_error.png")

    # 6. PPO internals
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.2))
    panels = [
        ("Policy/mean_std", "Action noise std (exploration)", None, False),
        ("Loss/learning_rate", "Learning rate (adaptive KL)", None, True),
        ("Loss/value", "Value-function loss", None, True),
        ("Loss/surrogate", "Surrogate (policy) loss", None, False),
    ]
    for ax, (key, title, tf, logy) in zip(axes.flat, panels):
        line_panel(ax, data, key, tf, raw=key != "Policy/mean_std", end_labels=False)
        ax.set_title(title)
        ax.set_xlabel("PPO iteration")
        if logy:
            ax.set_yscale("log")
    bottom_legend(fig, axes[0, 0])
    save(fig, "fig6_ppo_internals.png")

    # 7. Reward-term breakdown at the end of training
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.6), sharex=False)
    for ax, (name, (_, label, _c, _)) in zip(axes, RUNS.items()):
        terms = {
            k.split("/", 1)[1]: tail_mean(v[:, 1])
            for k, v in data[name].items()
            if k.startswith("Episode_Reward/")
        }
        terms = {k: v for k, v in terms.items() if abs(v) > 1e-3}
        items = sorted(terms.items(), key=lambda kv: kv[1])
        names = [k for k, _ in items]
        vals = [v for _, v in items]
        ax.barh(names, vals, color=[POS if v > 0 else NEG for v in vals], height=0.62,
                edgecolor=SURF, linewidth=1)
        ax.axvline(0, color=INK2, linewidth=0.8)
        for i, v in enumerate(vals):
            ax.text(v, i, f" {v:.2f} " if v > 0 else f" {v:.2f} ",
                    ha="left" if v > 0 else "right", va="center", fontsize=7.5, color=INK2)
        lo, hi = min(vals + [0]), max(vals + [0])
        pad = 0.3 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_title(label)
        ax.tick_params(axis="y", labelsize=7.5)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Reward terms at the end of training, per second of episode (blue = reward, red = penalty)",
                 x=0.01, ha="left", fontsize=10.5, fontweight="semibold", color=INK)
    fig.tight_layout()
    save(fig, "fig7_reward_terms.png")

    # 8. Curricula
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    line_panel(axes[0], data, "Curriculum/action_rate_weight", raw=False, end_labels=False)
    axes[0].set_title("Action-rate penalty weight")
    line_panel(axes[1], data, "Curriculum/head_pose_range", raw=False, end_labels=False)
    axes[1].set_title("Head-pose command range")
    for ax in axes:
        ax.set_xlabel("PPO iteration")
    bottom_legend(fig, axes[0])
    save(fig, "fig8_curricula.png")

    # 9. Task-specific metrics
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    a = data["athlete"]["Metrics/hop/peak_dz"]
    axes[0].plot(a[:, 0], 100 * a[:, 1], color=RUNS["athlete"][2], alpha=0.18, linewidth=0.8)
    axes[0].plot(a[:, 0], 100 * ema(a[:, 1]), color=RUNS["athlete"][2])
    axes[0].set_title("Athlete: hop peak height")
    axes[0].set_ylabel("cm above stance")
    b = data["breakdance"]["Metrics/dance/trunk_z"]
    axes[1].plot(b[:, 0], 100 * b[:, 1], color=RUNS["breakdance"][2], alpha=0.18, linewidth=0.8)
    axes[1].plot(b[:, 0], 100 * ema(b[:, 1]), color=RUNS["breakdance"][2])
    axes[1].set_title("Breakdance: trunk height")
    axes[1].set_ylabel("cm")
    for ax in axes:
        ax.set_xlabel("PPO iteration")
    fig.tight_layout()
    save(fig, "fig9_task_metrics.png")

    # Summary table
    summary = {}
    for name, (_, label, _c, cmd_t) in RUNS.items():
        d = data[name]
        r = d["Train/mean_reward"]
        ep = d["Train/mean_episode_length"][:, 1]
        f = d["Episode_Termination/fell_over"][:, 1]
        t = d["Episode_Termination/time_out"][:, 1]
        mcs = cmd_t / STEP_DT
        summary[name] = {
            "label": label,
            "iterations": int(r[-1, 0]) + 1,
            "wall_hours": round((r[-1, 2] - r[0, 2]) / 3600, 2),
            "env_steps_millions": round((int(r[-1, 0]) + 1) * 24 * 4096 / 1e6, 1),
            "final_reward": round(tail_mean(r[:, 1]), 1),
            "peak_reward": round(float(r[:, 1].max()), 1),
            "final_episode_s": round(tail_mean(ep) * STEP_DT, 1),
            "final_fall_pct": round(100 * float(f[-100:].sum() / max((f[-100:] + t[-100:]).sum(), 1e-9)), 1),
            "final_lin_err_mps": round(tail_mean(d["Metrics/twist/error_vel_xy"][:, 1] * mcs / np.maximum(ep, 1)), 3),
            "final_yaw_err_radps": round(tail_mean(d["Metrics/twist/error_vel_yaw"][:, 1] * mcs / np.maximum(ep, 1)), 3),
            "mean_fps": int(np.mean(d["Perf/total_fps"][:, 1])),
            "final_action_std": round(tail_mean(d["Policy/mean_std"][:, 1]), 3),
            "penalties_all_nonpositive": all(
                tail_mean(v[:, 1]) <= 1e-6
                for k, v in d.items()
                if k.startswith("Episode_Reward/")
                and any(s in k for s in ("penalty", "_l1", "_l2", "slip", "limits", "collision", "ang_vel", "momentum", "clearance", "swing"))
            ),
        }
    json.dump(summary, open(OUT / "summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
