# Validation guide for Experiment 001

These commands describe the [planned interface](contracts/cli.md) after
implementation. Run from the repository root with Git, GNU Make and Python
3.12. The deployment commands require a configured Alliance Canada allocation.

## Offline CPU checks

```sh
make setup EXP=expert_baselines
make check EXP=expert_baselines
make check
. .venv/bin/activate
```

Setup installs dependencies. The checks themselves must pass offline without
data, accelerators or pretrained files. Expect [metric fixtures](contracts/scoring.md#required-public-fixtures),
all four [architecture comparisons](research.md#architecture-parity), paired
start verification, negative-only batches, split rejection and selection
replay. A failed check blocks real runs.

## Prepare controlled inputs

Set `EVIDENCE_ROOT` to a new controlled directory accessible to the jobs.
Stage `Train.json`, `Valid.json` and `frames.zip` from the
[release](research.md#split-reconstruction) and the
[standard initialization](research.md#initialization) at the locations in
the command contract. Record source hashes. With the environment activated
on a compatible staging host, run

```sh
export PYTHONPATH=src
python -m experiments.expert_baselines prepare
```

Compare all four membership digests and split counts with the reconstruction.
Confirm that the test package is separate and both start digests are recorded.

## Validate Alliance offline and run

Provide a compatible hashed Linux wheelhouse in `WHEELHOUSE` and local
Slurm account and resource settings. The launcher must create a clean venv,
install the frozen runtime closure with `--no-index --find-links "$WHEELHOUSE"
--only-binary=:all: --require-hashes`, run `pip check` and record the package
inventory. Set `YOLO_OFFLINE=true`, `YOLO_AUTOINSTALL=false` and a writable
job-local `YOLO_CONFIG_DIR` before import.

```sh
job=deployment/alliance/expert_baselines.slurm
sbatch --wait "$job" smoke
```

Proceed only after image decoding, CUDA NMS, forward/backward, AMP checks,
validation, checkpoint reload and durable copy pass offline. No test package
is needed for this check. Run the following from the same submission shell.
Each stage waits for the preceding jobs to succeed.

```sh
for stage in train export; do
  for id in standard_detection standard_presence compact_detection compact_presence; do
    sbatch --wait "$job" "$stage" --expert "$id" || exit 1
  done
done
```

## Replay and review

In the activated CPU environment with the same evidence root, run

```sh
python -m experiments.expert_baselines score --out scores
python -m experiments.expert_baselines score --out replay
python -m experiments.expert_baselines report --scores scores --replay replay
```

Require four validation-selected checkpoints, five complete exports and
identical displayed scores and differences. Check the diagram, settings,
split and results tables against the [report criteria](plan.md). Keep the
unverified historical membership and any protocol deviations visible.
