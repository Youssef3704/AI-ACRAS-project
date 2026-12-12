#!/bin/bash -l
# Run ON THE CLUSTER (login node), once per cluster, and again only when
# pyproject.toml changes. Creates the Python environment the jobs use.
#
#   cd ~/acras/code && bash cluster/setup.sh
set -eo pipefail
cd "$(dirname "$0")/.."
source cluster/env.sh

[ -d "$venv" ] || virtualenv --system-site-packages "$venv"
source "$venv/bin/activate"
# Kuma's GPU driver stops at CUDA 12.6, and PyPI's default torch needs a newer
# one: the job would then see no GPU. Install the 12.6 build first.
if [ "$cluster" = kuma ]; then
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu126
fi
pip install --no-cache-dir -e ".[training]"
python -c "import torch; print('ready:', '$venv', 'torch', torch.__version__)"
