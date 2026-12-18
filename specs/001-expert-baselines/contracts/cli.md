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
