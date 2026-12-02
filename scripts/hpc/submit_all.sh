#!/bin/bash
# Submit the 2026-11-25 batch on isu (gpu01). Normal priority: these queue
# behind whatever is already waiting (the user's own pav2 jobs included) —
# never hold or requeue other jobs to jump the queue.
#
#   smoke  ─afterok─┬─ ppo-vel      PPO,     Velocity, 4096 envs, 8 h wall cap  ┐ same task, envs,
#                   ├─ td3-vel      FastTD3, Velocity, 4096 envs, 8 h wall cap  ┘ and wall clock
#                   ├─ breakdance   PPO, 8192 envs, 6000 iters (spin fix)
#                   ├─ crazy        PPO, 8192 envs, 5000 iters (turn fix)
#                   └─ athlete      PPO, 8192 envs, 6000 iters (turn fix + real jump, groundcontact)
set -euo pipefail
cd ~/microduck_rl/projects/microduck
mkdir -p logs/slurm
S=$(sbatch --parsable scripts/hpc/smoke.slurm)
D="--dependency=afterok:$S"
sbatch $D -J md-ppo-vel   --export=ALL,TASK=Velocity,ENVS=4096,ITERS=50000,WALL_H=8,SAVE=100 scripts/hpc/ppo.slurm
sbatch $D -J md-td3-vel   --export=ALL,TASK=Velocity,ENVS=4096,WALL_H=8 scripts/hpc/fasttd3.slurm
sbatch $D -J md-breakdance --export=ALL,TASK=Breakdance,ENVS=8192,ITERS=6000 scripts/hpc/ppo.slurm
sbatch $D -J md-crazy     --export=ALL,TASK=Crazy,ENVS=8192,ITERS=5000 scripts/hpc/ppo.slurm
sbatch $D -J md-athlete   --export=ALL,TASK=Athlete,ENVS=8192,ITERS=6000 scripts/hpc/ppo.slurm
squeue -u "$USER" -o "%.8i %.14j %.3t %.10M %.20R"
