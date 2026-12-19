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

## Recreate the Alliance runtime (T044)

Start in a fresh shell at the repository root on a connected Linux x86-64
staging host. On Narval, use the Python module below. The locked wheels
provide OpenCV and the CUDA runtime libraries. The build needs no dataset,
weights, GPU, development dependencies or active virtual environment.

```bash
module load StdEnv/2023 python/3.12.4
export WHEELHOUSE="$(realpath ..)/wheelhouse"
export ENV_ROOT="$(realpath ..)/environment"
mkdir -p "$ENV_ROOT"
set -o pipefail
bash deployment/alliance/prepare_wheelhouse.sh 2>&1 | tee "$ENV_ROOT/prepare.log"
```

The [preparation script](../../deployment/alliance/prepare_wheelhouse.sh)
requires a **new** external wheelhouse directory. If the T044 wheelhouse
already exists, skip preparation and verify it directly. The script downloads
the [locked Linux wheels](../../deployment/alliance/expert_baselines.lock)
from PyPI and checks the [font hashes](../../deployment/alliance/fonts.sha256).
Keep the binaries and logs outside Git. Use a new directory for a rebuild.
Stop on any mismatch and review proposed pin changes before updating the lock.

Run the [CPU verifier](../../deployment/alliance/verify_runtime.sh) with
`WHEELHOUSE` and `ENV_ROOT` exported. Choose one of these commands. The first
uses a temporary staging directory with space for a full installation.
The second uses node-local storage in a CPU allocation.

```bash
TMPDIR="$ENV_ROOT" bash deployment/alliance/verify_runtime.sh 2>&1 | tee "$ENV_ROOT/verify.log"
# Alternatively, with your Slurm account settings:
sbatch --wait --output="$ENV_ROOT/verify-%j.log" deployment/alliance/verify_runtime.sh
```

Require a zero exit and `T044 offline CPU checks passed`. The verifier records
the revision, modules, installed versions, import locations and CUDA builds.
It checks the NumPy ABI, OpenCV image round trip, Polars and CPU NMS.
See the [Narval evidence](research.md#narval-staging-verification-t044).
The verifier deletes its temporary environment on exit. Keep the wheelhouse
for subsequent jobs. GPU validation remains a separate gate.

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

Use the verified wheelhouse and the same Python module in the submission
shell. Export `EVIDENCE_ROOT` pointing at the prepared evidence directory.
Supply account and resource settings locally. The [launcher](../../deployment/alliance/expert_baselines.slurm)
and CPU verifier share the [offline installer](../../deployment/alliance/runtime.sh).
It checks the external lock and fonts against the checkout, creates a fresh
venv, installs only hashed binary wheels with `--no-index`, runs `pip check`
and sets writable, offline Ultralytics configuration before import.

```sh
job=deployment/alliance/expert_baselines.slurm
sbatch --wait "$job" smoke
```

Proceed only after image decoding, CUDA NMS, forward/backward, [AMP checks](research.md#amp-smoke-test),
validation, checkpoint reload and durable copy pass offline. Finite AMP
deviations above tolerance produce warnings in the job log and per-expert
`checks.json`. The pass record lists affected experts under `amp_warnings`.
No test package
is needed for this check. Train all four experts from the same submission
shell with the test package inaccessible.

```sh
for id in standard_detection standard_presence compact_detection compact_presence; do
  sbatch --wait "$job" train --expert "$id" || exit 1
done
```

## Verify and freeze checkpoint selections

For each expert, check the [run and selection records](data-model.md#evidence-chain)
against the Slurm outcomes, completed epochs and stop reason. Confirm that
both initial backbone digests in each pair match the saved start.

Replay [selection](research.md#training-and-selection) from validation history
alone. Use mAP50–95 for detection and balanced accuracy at 0.5 for presence.
Keep the earliest epoch attaining the highest finite score at full precision.
Record the metric and value, tie rule, selected epoch, total epochs trained,
history digest and selected FP32 EMA checkpoint key and SHA-256. Verify the
hash, reload the checkpoint and record whether replay matched the selection.

If any check fails, mark the run incomplete and stop. Freeze all four
verified selections before making the test package available for export.

## Export held-out predictions

```sh
for id in standard_detection standard_presence compact_detection compact_presence; do
  sbatch --wait "$job" export --expert "$id" || exit 1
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
