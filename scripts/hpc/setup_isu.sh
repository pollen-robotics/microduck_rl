#!/bin/bash
# One-time env setup on the isu HPC login node (no GPU there, internet OK).
# Layout mirrors the laptop so pyproject's mjlab path source resolves:
#   ~/microduck_rl/projects/microduck            (this repo)
#   ~/microduck_rl/mjlab-1.6.1/mjlab-1.6.1       (local mjlab 1.6.1 copy)
set -euo pipefail
ROOT=~/microduck_rl
cd "$ROOT/projects/microduck"

# uv (user-local) and git (bam is a git dependency; the node has no git).
[ -x ~/.local/bin/uv ] || curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
if [ ! -x "$ROOT/gitenv/bin/git" ]; then
  source /opt/ohpc/pub/compiler/miniconda/latest/etc/profile.d/conda.sh
  conda create -y -q -p "$ROOT/gitenv" -c conda-forge --override-channels git
fi
export PATH="$HOME/.local/bin:$ROOT/gitenv/bin:$PATH"

uv sync --frozen
# gpu01 = Tesla V100 (sm_70). PyPI torch 2.9.1 is the cu128 build, which has
# no sm_70 kernels; the cu126 build of the SAME version still ships them.
uv pip install --python .venv/bin/python --reinstall-package torch \
  "torch==2.9.1" --index-url https://download.pytorch.org/whl/cu126
.venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'archs', torch.cuda.get_arch_list() if torch.cuda.is_available() else 'n/a (login node)')"
.venv/bin/python -c "import mjlab, mujoco_warp, warp, bam, mjlab_microduck.tasks; print('imports OK')"
