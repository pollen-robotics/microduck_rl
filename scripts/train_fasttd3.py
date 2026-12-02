"""Train any registered mjlab task with FastTD3 (off-policy counterpart of `uv run train`).

  uv run scripts/train_fasttd3.py Mjlab-Velocity-Flat-MicroDuck --num-envs 4096 --max-wall-hours 2
  uv run scripts/train_fasttd3.py Mjlab-Velocity-Flat-MicroDuck --num-envs 128 --total-env-steps 400000   # smoke
  uv run scripts/train_fasttd3.py Mjlab-Velocity-Flat-MicroDuck --resume logs/fasttd3/<run>/model_N.pt

All FastTD3Config fields are flags (`--help`). Logs + checkpoints + ONNX land in
logs/fasttd3/<YYYY-mm-dd_HH-MM-SS>_<task-short>/ (TensorBoard tfevents with rsl_rl-compatible keys).
V100 (sm_70): keep the default fp32 or use `--amp fp16`; bf16 is refused on sm < 80.
For 4096 envs on a 16/32 GB card add e.g. `--buffer-max-gb 10` (and/or `--buffer-obs-dtype float16`).
"""

from __future__ import annotations

import sys


def main() -> int:
    import tyro

    import mjlab.tasks  # noqa: F401  (registry; also loads the mjlab_microduck plugin + mdp patches)
    from mjlab.tasks.registry import list_tasks

    from mjlab_microduck.fasttd3.config import FastTD3Config
    from mjlab_microduck.fasttd3.trainer import FastTD3Trainer

    tasks = list_tasks()
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        if any(a in ("-h", "--help") for a in sys.argv[1:]):
            tyro.cli(FastTD3Config, args=["--help"], prog="train_fasttd3.py <TASK_ID>")
        print("usage: train_fasttd3.py <TASK_ID> [flags]\n  tasks: " + ", ".join(sorted(tasks)))
        return 2
    task_id = sys.argv[1]
    if task_id not in tasks:
        print(f"unknown task {task_id!r}; registered: {', '.join(sorted(tasks))}")
        return 2
    cfg = tyro.cli(FastTD3Config, args=sys.argv[2:], prog=f"train_fasttd3.py {task_id}")
    if cfg.total_env_steps is None and cfg.max_wall_hours is None and cfg.max_iterations is None:
        print("[fasttd3] no stopping criterion given: set --total-env-steps, --max-wall-hours or --max-iterations")
        return 2

    trainer = FastTD3Trainer(task_id, cfg)
    try:
        trainer.train()
    finally:
        trainer.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
