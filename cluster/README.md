# Training on the SCITAS clusters

Sends the code and a built dataset to a cluster, then runs `scripts/train.py`
there as a job. Training needs only the dataset folder: no database, no API key.

You need your EPFL username (written `GASPAR` below), the EPFL network or VPN,
and the dataset folder, here `data/datasets/detection-acras2-8-v1`.
Your computer also needs `rsync` (`sudo apt install rsync` on Ubuntu/Debian).

## First time

**1. On your computer**, from the root of the repository, send the code and the dataset:

```bash
bash cluster/push.sh GASPAR@kuma.hpc.epfl.ch data/datasets/detection-acras2-8-v1
```

It asks for your password once, at step 1; nothing appears while you type it.
It must end with `done`. If the connection drops, run it again.

**2. Connect to Kuma.** Every command from here to step 5 runs there, in this folder:

```bash
ssh GASPAR@kuma.hpc.epfl.ch
cd ~/acras/code
```

**3. Install the Python environment.** It takes several minutes and must end with a line starting `ready:`.

```bash
bash cluster/setup.sh
```

**4. Run the quick test** (one epoch on a few rows, 30 minutes at most):

```bash
sbatch --time=00:30:00 cluster/kuma.sbatch detection-acras2-8-v1 \
    --epochs 1 --max-train-rows 5000 --max-eval-rows 2000
```

`sbatch` prints a job number. Use it to follow the job:

```bash
squeue --me                           # PD = waiting, R = running, not listed = ended
tail -F logs/acras-train-NUMBER.out   # the file appears only once the job starts
```

The test passed if the output shows a `GPU:` line with a card name and ends with
`results in ...`. Its scores mean nothing, because it saw only a few rows.

**5. Run the real training:**

```bash
sbatch cluster/kuma.sbatch detection-acras2-8-v1
```

You can disconnect: the job keeps running. Any `scripts/train.py` option can be
added at the end of the line, for example `--lr 1e-4 --epochs 40`.

**6. Back on your computer**, fetch the results:

```bash
rsync -azP GASPAR@kuma.hpc.epfl.ch:acras/runs/ data/runs/
```

Each job has its own folder, `acras-train-NUMBER`, with `best.pt`,
`test_metrics.json`, and the split, dataset manifest and code version it used.

## After changing the code

Push again without the dataset, then submit from `~/acras/code` on the cluster.
Wait until no job is waiting or running: a job reads the code when it starts.

```bash
bash cluster/push.sh GASPAR@kuma.hpc.epfl.ch
```

Run `setup.sh` again only if `pyproject.toml` changed.

## Good to know

- **Split.** If the dataset has no `split.json` or `normalization.npz`, the first
  job runs `prepare_training.py` with its default options and saves both beside
  the dataset on the cluster. To use other options, run it yourself before step 1.
- **Cost.** Kuma is billed: about CHF 0.21 per hour for the GPU used here (L40S).
- **Time limit.** The job stops after 12 hours, which is a guess, not a
  measurement. `best.pt` is saved at each improvement, so it survives, but the
  test scores are then missing. Change it with `sbatch --time=24:00:00 ...`.
- **Privacy.** `~/acras` on the cluster is readable only by its owner.
- **Jed** has no GPU. `cluster/jed.sbatch` is only for testing the chain there:
  `sbatch cluster/jed.sbatch DATASET --epochs 1 --max-train-rows 5000 --max-eval-rows 2000`.

## If something goes wrong

| Message | Meaning |
|---|---|
| `Could not resolve hostname`, or the connection times out | The VPN is off |
| `No such file or directory: .../acras/code` | You are still on your computer: do step 2 |
| `sbatch: error: ... account` or `Invalid qos specification` | Your account is not allowed that account or queue. List what it can use: `sacctmgr show assoc user=$USER format=account%15,partition%15,qos%60` |
| `tail: cannot open 'logs/...'` | The job has not started, or you are not in `~/acras/code` |
| `GPU: NOT AVAILABLE` | The job stopped on purpose, rather than train on the CPU |
| `No dataset at ...` | Wrong name: use the folder's name, not its path |

To cancel a job: `scancel NUMBER`.
