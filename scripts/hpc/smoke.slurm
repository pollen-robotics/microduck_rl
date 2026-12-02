#!/bin/bash
#SBATCH -p gpu --qos=ai --gres=gpu:1 -c 4 --mem=24G -t 01:00:00
#SBATCH -J md-smoke -o logs/slurm/%x-%j.out
# AGENTS.md: 5-iteration smoke test at 64 envs before any long run. Every other
# job depends on this one (afterok) so a broken env never burns a GPU for days.
source scripts/hpc/common.sh
for t in Velocity Breakdance Crazy Athlete; do
  .venv/bin/train Mjlab-$t-Flat-MicroDuck --env.scene.num-envs 64 \
    --agent.max-iterations 5 --agent.logger tensorboard --agent.run-name smoke
done
.venv/bin/python scripts/train_fasttd3.py Mjlab-Velocity-Flat-MicroDuck --num-envs 64 \
  --total-env-steps 20000 --run-name smoke --amp fp16 --buffer-max-gb 2 --buffer-obs-dtype float16
echo SMOKE_OK
