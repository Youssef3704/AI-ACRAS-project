#!/bin/bash
# Run on YOUR LAPTOP, on the EPFL network or VPN.
# Copies the code, and optionally a built dataset, to a SCITAS cluster.
#
#   bash cluster/push.sh <gaspar>@kuma.hpc.epfl.ch
#   bash cluster/push.sh <gaspar>@kuma.hpc.epfl.ch data/datasets/detection-acras2-8-v1
#
# Safe to repeat: only what changed is sent. .env (the API key) is never sent;
# training needs neither the API nor the database.
set -euo pipefail

if [ $# -lt 1 ] || [ $# -gt 2 ]; then
    echo "usage: bash cluster/push.sh <gaspar>@<cluster>.hpc.epfl.ch [dataset-directory]" >&2
    exit 2
fi
host=$1
dataset=""
if [ $# -eq 2 ]; then
    if [ ! -f "$2/manifest.json" ]; then
        echo "$2 has no manifest.json: wrong folder, or a build that did not finish." >&2
        exit 2
    fi
    dataset=$(cd "$2" && pwd)
fi
cd "$(dirname "$0")/.."

# Log in once: the later commands reuse that connection instead of asking again.
# It is closed when the script ends, whether it succeeded or not.
socket_dir=$(mktemp -d)
reuse="-o ControlPath=$socket_dir/%C"
trap 'ssh $reuse -O exit "$host" 2>/dev/null || true; rm -rf "$socket_dir"' EXIT
export RSYNC_RSH="ssh $reuse"

# ~/acras is closed to other users: the ACRAS data is not public.
# logs/ must exist before a job starts, or Slurm drops the job's output.
version=$(git describe --always --dirty)
echo
echo "== 1. log in to $host"
echo ">> If a password is asked, type your EPFL (Gaspar) password and press Enter."
echo ">> Nothing appears while you type: this is normal."
ssh $reuse -o ControlMaster=auto -o ControlPersist=yes "$host" \
    "mkdir -p ~/acras/code/logs ~/acras/datasets ~/acras/runs && chmod 700 ~/acras && echo '$version' > ~/acras/code/CODE_VERSION"
echo "logged in: no more password needed"

echo
echo "== 2. send the code ($version)"
rsync -az \
    --exclude '/.git/' --exclude '.env' --exclude '.env.*' --exclude '/.venv*' \
    --exclude '/data/' --exclude '/analysis/' --exclude '/checkpoints/' --exclude '/logs/' \
    --exclude '__pycache__/' --exclude '*.egg-info/' --exclude '.pytest_cache/' --exclude '*.log' \
    ./ "$host:acras/code/"
echo "code sent"

echo
if [ -n "$dataset" ]; then
    echo "== 3. send the dataset $(basename "$dataset") ($(du -sh "$dataset" | cut -f1))"
    echo "This can take a long time. If it stops, run the same command again."
    rsync -azP "$dataset" "$host:acras/datasets/"
else
    echo "== 3. no dataset given: skipped"
fi
echo
echo "done"
