# Sourced by setup.sh and job.sh, so both use the same modules and folders.
# A script started with plain `bash` may not have the module command yet.
type module >/dev/null 2>&1 || source /etc/profile
module purge
module load gcc python py-virtualenv

# /home is shared between clusters but a virtualenv is not portable, so the
# name carries the cluster's: one environment each for Jed and Kuma.
cluster=$(scontrol show config | awk '$1 == "ClusterName" {print $3}')
venv=$HOME/venvs/acras-$cluster

# Set these before sbatch to use a folder shared by the team instead.
datasets=${ACRAS_DATASETS:-$HOME/acras/datasets}
runs=${ACRAS_RUNS:-$HOME/acras/runs}
scratch=${ACRAS_SCRATCH:-/scratch/$USER}
