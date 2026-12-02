# Sourced by every job script.
set -euo pipefail
cd ~/microduck_rl/projects/microduck
export PATH="$HOME/.local/bin:$HOME/microduck_rl/gitenv/bin:$PATH"
export WANDB_MODE=disabled PYTHONUNBUFFERED=1
mkdir -p logs/slurm
[ -f scripts/hpc/fix.env ] && source scripts/hpc/fix.env
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
.venv/bin/python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
