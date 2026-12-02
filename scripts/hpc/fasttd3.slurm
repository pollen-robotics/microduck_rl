#!/bin/bash
#SBATCH -p gpu --qos=ai --gres=gpu:1 -c 4 --mem=48G -t 1-00:00:00
#SBATCH -o logs/slurm/%x-%j.out
# FastTD3 (src/mjlab_microduck/fasttd3). Env: TASK, ENVS, WALL_H, optional SEED.
# V100 has no bf16 -> fp16 autocast. A full 10240-per-env buffer at 4096 envs
# is ~25 GB, so cap it and store obs as fp16 to fit next to the sim.
source scripts/hpc/common.sh
.venv/bin/python scripts/train_fasttd3.py Mjlab-$TASK-Flat-MicroDuck \
  --num-envs "$ENVS" --max-wall-hours "$WALL_H" --seed "${SEED:-42}" \
  --amp fp16 --buffer-max-gb 8 --buffer-obs-dtype float16
