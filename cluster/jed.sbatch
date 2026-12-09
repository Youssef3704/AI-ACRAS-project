#!/bin/bash -l
# CPU only: a small test of the whole chain, not for full training.
# Submit on Jed, from ~/acras/code:
#
#   sbatch cluster/jed.sbatch detection-acras2-8-v1 \
#       --epochs 1 --max-train-rows 5000 --max-eval-rows 2000
#
#SBATCH --job-name=acras-test
#SBATCH --partition=academic
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
need_gpu=0
source cluster/job.sh "$@"
