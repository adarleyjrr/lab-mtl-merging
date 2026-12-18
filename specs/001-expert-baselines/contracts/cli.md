# Planned command interface

From the repository root, use `PYTHONPATH=src` and
`python -m experiments.expert_baselines COMMAND`. Read
`experiments/expert_baselines/config.yaml` by default. Resolve all storage
keys under the required external `EVIDENCE_ROOT`. The configuration pins the
four [expert IDs](../data-model.md), split recipe, architecture paths,
training settings and [scoring protocols](scoring.md). Reject unknown keys,
digest mismatches or attempted overwrites. A changed configuration requires
a new evidence directory.

| Command | Inputs and outputs |
|---|---|
| `prepare` | Read verified release files from `inputs/ltdv2/data/` and the standard source from `inputs/yolov8n.pt`. Write disjoint split packages under `splits/`, paired initializations under `starts/` and a hash inventory. |
| `smoke` | Exercise all four models on staged train and validation samples. Write hardware and reload checks under `smoke/`. Never emit a selectable run. |
| `train --expert ID` | Require successful preflight. Stage only train, validation and the appropriate start. Write `runs/ID/` with [run, epoch and selection records](../data-model.md#evidence-chain). |
| `export --expert ID` | Verify frozen selection and complete test manifest. Write square predictions under `exports/ID/square/`. Also write `exports/standard_detection/rectangular/` for the standard detector. |
| `score --out KEY` | Read exports and test labels. Verify coverage and write score records under the new relative key. No model or network access. |
| `report --scores KEY --replay KEY` | Reconcile histories, selections and two score sets. Write a sanitized Markdown report and evidence index under `report/`. |

Each export directory holds `manifest.json` and `predictions.jsonl`. A
nonzero exit identifies the failed stage and preserves diagnostics. Report
partial evidence as incomplete and fail the comparison when a required
record is missing or replay differs.

The proposed `deployment/alliance/expert_baselines.slurm` launcher accepts
`smoke`, `train` or `export` with the same arguments. Stage verified inputs
in job-local scratch and copy outputs atomically to durable storage with
checksums. Report success only after verifying the copy.

## Optional prepared YOLO archive import

Use a separate, empty external evidence root for an archive-based run. Keep
the original TAR read-only. From the repository root in a CPU allocation,
with `archive` set to the source TAR and `EVIDENCE_ROOT` exported, run

```sh
python3.12 -m experiments.expert_baselines.yolo_archive "$archive"
```

This step needs only the Python standard library. It writes
`archives/{train,validation,test}.tar` and a sealed `archives/index.json`.
Allow space for another copy of the data. It preserves image and label bytes,
routes only the train and val directories from the sampled root and the test
directory from the full test root, and ignores macOS sidecars, label caches
and the two YAML descriptors. The test descriptor aliases all roles to test.
Review reported counts and investigate any discrepancies before proceeding.

Once the pinned environment and the official `inputs/yolov8n.pt` are ready,
use the same evidence root and run

```sh
python -m experiments.expert_baselines prepare --from-yolo
```

This checks the expected frame and class counts, decodes every image, checks
hashes and creates the split manifests, paired starts and inventory. Keep
the archives in place. The launcher copies the required TARs to job-local
storage and unpacks them there. Smoke reads only selected members into
scratch. Training and smoke never stage the test package.

The archive recipe fingerprints sorted filename stems with one LF per stem.
These keys preserve archived membership. They cannot establish the original
numeric release IDs, pre-filter annotation counts, source boxes or remaining
pool. Historical provenance remains unverified until reconciled against
source annotations and run evidence. Keep T045's independent public release
audit separate. Use ordinary `prepare` in a fresh root for reconstruction.
