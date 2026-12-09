#!/bin/bash -l
# Real training, on one GPU. Submit on Kuma, from ~/acras/code:
#
#   sbatch cluster/kuma.sbatch detection-acras2-8-v1
#   sbatch --qos=debug --time=00:30:00 cluster/kuma.sbatch detection-acras2-8-v1 \
#       --epochs 1 --max-train-rows 5000 --max-eval-rows 2000      # quick test first
#
#SBATCH --job-name=acras-train
#SBATCH --partition=l40s
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
need_gpu=1
source cluster/job.sh "$@"
