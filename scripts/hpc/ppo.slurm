#!/bin/bash
#SBATCH -p gpu --qos=ai --gres=gpu:1 -c 4 --mem=32G -t 3-00:00:00
#SBATCH -o logs/slurm/%x-%j.out
# PPO (rsl_rl). Env: TASK, ENVS, ITERS, optional WALL_H (hard wall-clock cap,
# for the PPO-vs-FastTD3 comparison) and SAVE (checkpoint interval).
source scripts/hpc/common.sh
args=(Mjlab-$TASK-Flat-MicroDuck --env.scene.num-envs "$ENVS" --agent.max-iterations "$ITERS"
      --agent.logger tensorboard --agent.save-interval "${SAVE:-250}" --agent.seed "${SEED:-42}")
if [ -n "${WALL_H:-}" ]; then
  timeout --signal=INT "${WALL_H}h" .venv/bin/train "${args[@]}" || [ $? -eq 124 ]
else
  .venv/bin/train "${args[@]}"
fi
