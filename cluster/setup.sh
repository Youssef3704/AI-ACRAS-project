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
pip install --no-cache-dir -e ".[training]"
python -c "import torch; print('ready:', '$venv', 'torch', torch.__version__)"
