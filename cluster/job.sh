# The job itself, shared by kuma.sbatch and jed.sbatch. Not run directly.
set -eo pipefail
if [ ! -f cluster/env.sh ]; then
    echo "Submit from the code folder: cd ~/acras/code" >&2
    exit 2
fi
if [ $# -lt 1 ]; then
    echo "usage: sbatch cluster/<cluster>.sbatch <dataset-name> [train.py options]" >&2
    exit 2
fi
name=$1
shift

source cluster/env.sh
source_dir=$datasets/$name
if [ ! -f "$venv/bin/activate" ]; then
    echo "No Python environment for this cluster yet: run bash cluster/setup.sh first" >&2
    exit 2
fi
if [ ! -f "$source_dir/manifest.json" ]; then
    echo "No dataset at $source_dir. Available: $(ls "$datasets")" >&2
    exit 2
fi
source "$venv/bin/activate"
out=$runs/$SLURM_JOB_NAME-$SLURM_JOB_ID
echo "job $SLURM_JOB_ID on $(hostname), code $(cat CODE_VERSION), dataset $name, options: $*"

if [ "$need_gpu" = 1 ]; then
    # Without this a CUDA problem would train on the CPU, on paid GPU time.
    python -c "import torch, sys; ok = torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name() if ok else 'NOT AVAILABLE'); sys.exit(not ok)"
fi

# Train from /scratch: training reads the audio at random positions all the
# time, and SCITAS asks for heavy reading to stay off /home and /work.
stage=$scratch/acras-$SLURM_JOB_ID
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage"
chmod 700 "$stage"
cp "$source_dir"/* "$stage"/

# Also proves that the transfer from the laptop was complete.
python scripts/check_dataset.py "$stage"

# The split is decided once and then kept beside the dataset, so every later
# run is scored on the same days.
if [ ! -f "$stage/split.json" ] || [ ! -f "$stage/normalization.npz" ]; then
    python scripts/prepare_training.py "$stage"
    cp "$stage/split.json" "$stage/normalization.npz" "$source_dir"/
fi

mkdir -p "$out"
cp "$stage/split.json" "$stage/manifest.json" CODE_VERSION "$out"/
python -u scripts/train.py "$stage" --workers $((SLURM_CPUS_PER_TASK - 1)) --out "$out" "$@"
echo "results in $out"
