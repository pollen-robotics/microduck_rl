#!/bin/bash
#SBATCH -p gpu --qos=ai --gres=gpu:1 -c 4 --mem=24G -t 01:00:00
#SBATCH -J md-driver -o logs/slurm/%x-%j.out
# 1) find an environment where warp AND torch share the GPU in one process
#    (2026-11-25: every job died: warp-first -> torch cudaGetDeviceCount 304,
#    torch-first -> warp "Invalid device identifier: cuda:0"),
# 2) smoke-test PPO + FastTD3 with it,
# 3) only then submit the long runs and move the user's paused jobs (PAUSED)
#    behind them (dependency=after:<all RL ids> = once every RL job STARTED).
# Any failure: exit 1 -> PAUSED jobs (afterany:<this job>) resume on their own.
set -uo pipefail
cd ~/microduck_rl/projects/microduck
export PATH="$HOME/.local/bin:$HOME/microduck_rl/gitenv/bin:$PATH" WANDB_MODE=disabled PYTHONUNBUFFERED=1
PY=.venv/bin/python
echo "== node"; nvidia-smi --query-gpu=name,driver_version,compute_mode --format=csv
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"; echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}"
ORIG_LD="${LD_LIBRARY_PATH:-}"
CHOSEN=""
for mode in keep clean; do
  if [ $mode = clean ]; then export LD_LIBRARY_PATH=""; else export LD_LIBRARY_PATH="$ORIG_LD"; fi
  for order in torch warp warp,torch torch,warp; do
    out=$(timeout 300 $PY scripts/hpc/cuda_diag.py $order 2>&1); rc=$?
    echo "-- LD=$mode order=$order rc=$rc :: $(echo "$out" | grep -E "ok|Error|error" | tail -2 | tr '\n' ' ')"
    [ $rc -eq 0 ] && [ $order = warp,torch ] && [ -z "$CHOSEN" ] && CHOSEN=$mode
  done
done
[ -n "$CHOSEN" ] || { echo "NO WORKING CUDA SETUP — not submitting; paused jobs resume"; exit 1; }
echo "== chosen LD mode: $CHOSEN"
if [ $CHOSEN = clean ]; then echo 'export LD_LIBRARY_PATH=""' > scripts/hpc/fix.env; else : > scripts/hpc/fix.env; fi
source scripts/hpc/fix.env

echo "== smoke"
.venv/bin/train Mjlab-Velocity-Flat-MicroDuck --env.scene.num-envs 64 --agent.max-iterations 3 \
  --agent.logger tensorboard --agent.run-name smoke || { echo "PPO SMOKE FAILED"; exit 1; }
.venv/bin/train Mjlab-Athlete-Flat-MicroDuck --env.scene.num-envs 64 --agent.max-iterations 3 \
  --agent.logger tensorboard --agent.run-name smoke || { echo "ATHLETE SMOKE FAILED"; exit 1; }
$PY scripts/train_fasttd3.py Mjlab-Velocity-Flat-MicroDuck --num-envs 64 --max-iterations 30 \
  --run-name smoke --amp fp16 --buffer-max-gb 2 --buffer-obs-dtype float16 || { echo "TD3 SMOKE FAILED"; exit 1; }
echo SMOKE_OK

echo "== submit"
ids=()
sub() { ids+=("$(sbatch --parsable "$@")"); }
sub -J md-ppo-vel    --export=ALL,TASK=Velocity,ENVS=4096,ITERS=50000,WALL_H=8,SAVE=100 scripts/hpc/ppo.slurm
sub -J md-td3-vel    --export=ALL,TASK=Velocity,ENVS=4096,WALL_H=8 scripts/hpc/fasttd3.slurm
sub -J md-breakdance --export=ALL,TASK=Breakdance,ENVS=8192,ITERS=6000 scripts/hpc/ppo.slurm
sub -J md-crazy      --export=ALL,TASK=Crazy,ENVS=8192,ITERS=5000 scripts/hpc/ppo.slurm
sub -J md-athlete    --export=ALL,TASK=Athlete,ENVS=8192,ITERS=6000 scripts/hpc/ppo.slurm
echo "submitted: ${ids[*]}"
dep="after:$(IFS=:; echo "${ids[*]}")"
for j in ${PAUSED:-}; do scontrol update jobid=$j dependency=$dep && echo "job $j -> $dep"; done
squeue -u "$USER" -o "%.8i %.14j %.3t %.40R"
