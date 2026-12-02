#!/bin/bash
#SBATCH -p gpu --qos=ai --gres=gpu:1 -c 8 --mem=72G -t 7-00:00:00
#SBATCH -o logs/slurm/%x-%j.out
# GPU-sharing pack: several PPO runs at once on ONE GPU, pulled from a queue
# shared by every pack job (logs/queue/{todo,running,done,failed}; claiming =
# atomic mv). A task starts only while fewer than MAXPAR run here and the GPU
# has NEED_GB (+1.5 GB margin) free. Queue files: "<task> <envs> <iters> <need_gb>",
# named NN_label so `sort` gives longest-first order.
source scripts/hpc/common.sh
# common.sh sets -euo pipefail. -e would kill the scheduler on any failed check, and
# -u makes the cluster's bash treat the empty PIDS array as unbound on the first
# ${#PIDS[@]} (jobs 65299/65300 died after 10 s with "PIDS: unbound variable").
set +eu
# gpu01 CUDA quirk: with the default CUDA 13 toolkit on LD_LIBRARY_PATH, training died
# at startup with torch "Error 304" (runs in jobs 65301/65302, 2026-11-26) although the
# job's own torch check passed. LD_LIBRARY_PATH="" works in every init order (driver
# diagnosis 2026-11-25), so the training children get an empty one.
export LD_LIBRARY_PATH=""
Q=logs/queue; MAXPAR=${MAXPAR:-4}
FAST_FAIL_S=${FAST_FAIL_S:-600}  # a run dying sooner than this is an environment error
declare -A PIDS STARTED
while true; do
  for n in "${!PIDS[@]}"; do
    if ! kill -0 "${PIDS[$n]}" 2>/dev/null; then
      wait "${PIDS[$n]}"; rc=$?
      age=$(( $(date +%s) - STARTED[$n] ))
      if [ $rc -ne 0 ] && [ $age -lt "$FAST_FAIL_S" ]; then
        # Crashed at startup: don't burn the queue. Put it back and stop this pack;
        # the other runs here keep going, and the GPU is freed when they finish.
        mv "$Q/running/$n" "$Q/todo/$n"
        echo "$(date +%F_%T) $n crashed after ${age}s (rc=$rc): returned to todo, pack stops taking new tasks"
        unset "PIDS[$n]"; STOP=1
        continue
      fi
      dest=$([ $rc -eq 0 ] && echo done || echo failed)
      mv "$Q/running/$n" "$Q/$dest/$n"; echo "$(date +%F_%T) $n -> $dest (rc=$rc, ${age}s)"; unset "PIDS[$n]"
    fi
  done
  if [ -n "${STOP:-}" ]; then
    [ ${#PIDS[@]} -eq 0 ] && { echo "$(date +%F_%T) stopped after a startup crash"; exit 1; }
    sleep 60; continue
  fi
  next=$(ls "$Q/todo" 2>/dev/null | sort | head -1)
  [ -z "$next" ] && [ ${#PIDS[@]} -eq 0 ] && { echo "$(date +%F_%T) queue empty, pack done"; break; }
  if [ -n "$next" ] && [ ${#PIDS[@]} -lt "$MAXPAR" ]; then
    read -r task envs iters need < "$Q/todo/$next"
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if [ "$free" -gt $(( need * 1024 + 1536 )) ] && mv "$Q/todo/$next" "$Q/running/$next" 2>/dev/null; then
      echo "$(date +%F_%T) start $next ($task, $envs envs, $iters iters, free ${free} MiB)"
      .venv/bin/train "$task" --env.scene.num-envs "$envs" --agent.max-iterations "$iters" \
        --agent.logger tensorboard --agent.save-interval 500 --agent.run-name "$next" \
        > "logs/slurm/run-$next-$SLURM_JOB_ID.log" 2>&1 &
      PIDS[$next]=$!; STARTED[$next]=$(date +%s)
      sleep 240   # let it allocate its GPU memory before measuring again
      continue
    fi
  fi
  sleep 60
done
