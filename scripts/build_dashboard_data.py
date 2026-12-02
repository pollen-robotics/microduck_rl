"""Build the CSVs behind the Microduck Training Board dashboard.

    uv run python scripts/build_dashboard_data.py

Reads TensorBoard logs pulled from the isu HPC into logs/hpc_pull/ (PPO + FastTD3
walking comparison) and writes docs/report/dashboard_data/*.csv. The static
tables (turn sweep, jump search, dance moves) are measurements made with
scripts/dance_mujoco.py-based batteries and the CEM jump search on 2026-11-24.
"""

import csv
import glob
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "report" / "dashboard_data"
PULL = ROOT / "logs" / "hpc_pull" / "logs"
ENVS = 4096
STEPS_PER_ITER = 24
N_POINTS = 240


def scalars(run_dir):
    ea = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    ea.Reload()
    return {k: ea.Scalars(k) for k in ea.Tags()["scalars"]}


def series(s, tag):
    ev = s[tag]
    return np.array([e.step for e in ev]), np.array([e.wall_time for e in ev]), np.array([e.value for e in ev])


def curves(algo, run_dir, env_steps_fn):
    s = scalars(run_dir)
    step, wall, rew = series(s, "Train/mean_reward")
    _, _, ep = series(s, "Train/mean_episode_length")
    _, _, exy = series(s, "Metrics/twist/error_vel_xy")
    _, _, eyaw = series(s, "Metrics/twist/error_vel_yaw")
    _, _, fell = series(s, "Episode_Termination/fell_over")
    _, _, tout = series(s, "Episode_Termination/time_out")
    _, _, fps = series(s, "Perf/total_fps")
    wall_min = (wall - wall[0]) / 60.0
    env_m = env_steps_fn(s, step) / 1e6
    fell_share = fell / np.maximum(fell + tout, 1e-9)
    idx = np.unique(np.linspace(0, len(step) - 1, N_POINTS).round().astype(int))
    rows = []
    for i in idx:
        lo = max(0, i - 5)
        rows.append({
            "algo": algo, "wall_min": round(float(wall_min[i]), 2),
            "env_steps_m": round(float(env_m[i]), 2),
            "reward": round(float(rew[lo:i + 1].mean()), 2),
            "episode_len": round(float(ep[lo:i + 1].mean()), 1),
            "err_xy": round(float(exy[lo:i + 1].mean()), 3),
            "err_yaw": round(float(eyaw[lo:i + 1].mean()), 3),
            "fall_share": round(float(fell_share[lo:i + 1].mean()), 3),
            "steps_per_s": round(float(fps[lo:i + 1].mean())),
        })
    return rows


def write(name, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(name, len(rows), "rows")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ppo_dir = sorted(p for p in glob.glob(str(PULL / "rsl_rl" / "velocity" / "*_velocity")))[-1]
    td3_dir = sorted(p for p in glob.glob(str(PULL / "fasttd3" / "*_velocity-flat"))
                     if Path(p, "params").exists() and glob.glob(str(Path(p) / "events*")))[-1]
    ppo = curves("PPO", ppo_dir, lambda s, it: (it + 1) * STEPS_PER_ITER * ENVS)
    td3_steps = dict((e.step, e.value) for e in scalars(td3_dir)["Perf/env_steps_total"])
    td3 = curves("FastTD3", td3_dir, lambda s, st: np.array([td3_steps.get(int(x), np.nan) for x in st]))
    write("algo_curves.csv", ppo + td3)

    # Turning sweep of the OLD exported policies (exports/*.onnx), 2026-11-24:
    # constant wz command, zero lin vel, 4 x 4 s per rate, CPU MuJoCo + BAM.
    old = {
        "breakdance": (0.03, -0.03, -0.01, -0.02, -0.00),
        "crazy": (0.07, 0.13, 0.26, 0.41, 0.52),
        "athlete": (0.00, 0.00, 0.79, 1.11, 1.41),
    }
    rates = (0.3, 0.6, 1.0, 1.5, 2.0)
    write("turn_sweep_old.csv", [
        {"policy": p, "cmd_rad_s": r, "achieved_rad_s": a, "falls_of_4": 0}
        for p, vals in old.items() for r, a in zip(rates, vals)
    ])

    # Breakdance per-move battery, OLD policy (6 x 3 s per move, forced move).
    write("dance_moves_old.csv", [
        {"move": m, "falls_of_6": 0, "yaw_cmd_mean": c, "yaw_gain": g, "yaw_drift": d}
        for m, c, g, d in (
            ("bounce", 0, None, 0.01), ("sway", 0, None, 0.04), ("rock", 0, None, 0.02),
            ("headbang", 0, None, 0.01), ("spin", 1.67, 0.08, None), ("shuffle", 0, None, 0.04),
            ("wiggle", 0.56, 1.06, None), ("freeze", 0, None, 0.01))
    ])

    # CEM jump-feasibility search, free robot, allcollisions model, BAM M6.
    write("jump_search.csv", [
        {"test": "Rail-mounted, no leg tuck (2026-11-22)", "battery_v": 7.4, "flight_ms": 0, "trunk_rise_cm": 0.9, "fell": "no"},
        {"test": "Feet-only model (false positive: trunk sank through floor)", "battery_v": 8.2, "flight_ms": 160, "trunk_rise_cm": 0.0, "fell": "yes"},
        {"test": "Full collisions, upright only", "battery_v": 8.2, "flight_ms": 120, "trunk_rise_cm": 0.4, "fell": "no"},
        {"test": "Full collisions, upright only", "battery_v": 7.4, "flight_ms": 130, "trunk_rise_cm": 1.3, "fell": "no"},
    ])

    # Run plan on the isu HPC as of the last queue check.
    write("run_plan.csv", [
        {"order": i, "run": r, "skill": k, "algo": a, "ducks": n, "length": L, "job": j, "status": s}
        for i, (r, k, a, n, L, j, s) in enumerate((
            ("ppo-vel", "Walk", "PPO", 4096, "8 h", "65293", "Running"),
            ("td3-vel", "Walk", "FastTD3", 4096, "8 h", "65294", "Running"),
            ("athlete", "Walk, run, jump", "PPO", 8192, "15,000 it", "pack", "Queued"),
            ("crazy", "Crazy zoomies", "PPO", 8192, "15,000 it", "pack", "Queued"),
            ("breakdance", "Dance", "PPO", 8192, "15,000 it", "pack", "Queued"),
            ("getbackup", "Get back up", "PPO", 4096, "20,000 it", "pack", "Queued"),
            ("rollers", "Roller skating", "PPO", 4096, "20,000 it", "pack", "Queued"),
            ("sitstand", "Sit & stand", "PPO", 4096, "20,000 it", "pack", "Queued"),
            ("grab", "Grab", "PPO", 4096, "20,000 it", "pack", "Queued"),
            ("kick", "Kick", "PPO", 4096, "20,000 it", "pack", "Queued"),
        ), start=1)
    ])


if __name__ == "__main__":
    main()
