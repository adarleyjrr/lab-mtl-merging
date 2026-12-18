# Implementation plan — LTDv2 single-task experts

**Spec Kit feature** `001-expert-baselines` · 2026-12-17 · [Specification](spec.md) · [Question](handoff.md)

## Summary

Train one detector and one vehicle-presence classifier independently per
profile. Standard targets *Self-Expert Distillation for Realigning Merged
Object Detection and Presence*. Compact extends its smaller architecture to
LTDv2. Compare both profiles on square inputs. Also evaluate the selected
standard detector with reconstructed native batch geometry for the paper
comparison. Keep both evaluations visible even if they disagree.

## Technical context

- **Runtime** — Python 3.12, GNU Make, PyTorch 2.6.0, torchvision 0.21.0,
  NumPy 1.26.4, Ultralytics 8.4.82 from PyPI, OpenCV 4.10.0.84 and
  Polars 0.20.19. Use the [YOLO requirements](../../requirements/models/yolo.txt)
  and pin direct YAML and profiling dependencies in the experiment.
- **Platform** — Offline CPU unit tests with synthetic inputs. Separate
  single-GPU Slurm runs on Alliance Canada. Cluster compatibility is unverified.
- **Scope** — Four seed-0 runs, one frozen [LTDv2 revision](https://huggingface.co/datasets/vapaau/LTDv2/tree/4431e6229f60e934843f2780b4829ec6939f3b9b/data),
  full validation and test coverage. Preserve immutable run records, tensors
  and per-frame outputs in controlled storage. No joint training or merging.

## Constitution check

| [Principle](../../.specify/memory/constitution.md) | Before research | After design |
|---|---|---|
| I. Traceability | Pass. The handoff fixes the question and the spec identifies baselines and metrics. | Pass. Each score resolves to a split, initialization, run, selected checkpoint and protocol. Report gaps and limitations even for incomplete runs. Reserve disposition and handoff updates for closeout after convergence. |
| II. Controlled storage | Pass. Public sources and synthetic checks suffice for design. | Pass. Keep data, weights, raw evidence and credentials outside Git. Publish procedures, safe references, hashes and aggregate tables only. |

## Project structure

[Research](research.md) records evidence and proposed reconstructions.
The [data model](data-model.md), [scoring contract](contracts/scoring.md),
[command contract](contracts/cli.md) and [quickstart](quickstart.md) define
the planned interfaces. Proposed repository paths follow the
[repository layout](../../README.md#repository-layout).

```text
experiments/expert_baselines/
  __main__.py  config.yaml  requirements.txt
  scoring.py  splits.py  train.py  evaluate.py  report.py
  models/                       # four architecture YAMLs and task-specific modules
src/lab_mtl_merging/models/yolo/  # only necessary package integration
deployment/alliance/              # offline environment and Slurm launcher
tests/experiments/test_expert_baselines.py
tests/experiments/fixtures/expert_baselines/
specs/001-expert-baselines/results.md   # future evidence report
```

Keep behavior in Python and settings in YAML. Include
`-r ../../requirements/models/yolo.txt` from the experiment requirements.
Use the root Makefile. Preserve applicable attribution and licenses for
adapted material, including [Ultralytics](https://pypi.org/project/ultralytics/8.4.82/).

## Execution order and acceptance gates

### 1. Common scoring and parity fixtures (FR-005, SC-001)

Prove the [scoring contract](contracts/scoring.md) from saved predictions
before building experts. Require absolute error ≤ 0.000001 on unit-scale
metrics, exact confusion counts and rejection of invalid frame sets. Verify
geometry against the pinned validation loader. Keep training validation,
matched test and paper comparison settings separately versioned.

### 2. Expert architectures and paired starts (FR-003, SC-002)

Each path below is a separate model. The two copies of layers 0–9 start
identically within a profile and train independently.

```mermaid
flowchart LR
  D["Detector backbone"] --> DP["P3 / P4 / P5"] --> DN["Align and fuse at P4"] --> DH["One class + 4 × 16 box logits per cell"]
  P["Presence backbone"] --> PP["P3 / P4 / P5"] --> PN["Align and fuse at P4"] --> PH["Global mean → MLP → one logit"]
```

| Profile | Nominal square | Depth / width | P3 / P4 / P5 channels | Activation | Fusion mixer | Detector / classifier parameters |
|---|---:|---|---|---|---|---:|
| Standard | 256 | 0.33 / 0.25 | 64 / 128 / 256 | SiLU | Dense 3×3 | 2,072,353 / 1,925,265 |
| Compact | 160 | 0.15 / 0.05 | 16 / 32 / 56 | ReLU | Depthwise 3×3 then 1×1 | 142,593 / 81,041 |

Counts are unfused design expectations. Standard also has recorded counts.
Require exact totals, [fixed-weight forward comparisons](research.md#architecture-parity)
and matching pre-update backbone state, including buffers. Use only the
[public pretrained backbone or saved random start](research.md#initialization)
assigned to the profile. A mismatch blocks training.

### 3. Split provenance (FR-001–002, SC-003)

Apply the [split recipe](research.md#split-reconstruction) once. Compare
reconstructed ID hashes, class counts and disjointness independently before
any run. Freeze the same manifests for all four experts.

| Paper reference | Frames | Vehicle | Other annotations only |
|---|---:|---:|---:|
| Sampled train | 18,501 | 8,032 | 10,469 |
| Validation | 43,850 | 20,457 | 23,393 |
| Test | 33,268 | 13,449 | 19,819 |

Investigate and record deviations before freezing. Exact historical training
membership remains unverified even if every count agrees.

### 4. Training and validation (FR-004)

| Setting | Both profiles unless specified |
|---|---|
| Budget | Seed 0, deterministic mode, batch 16, ≤300 epochs, patience 100, no backbone freeze |
| Optimizer | Nesterov SGD, linear LR 0.01 to fraction 0.01, momentum 0.937, weight decay 0.0005, nominal batch 64 |
| Warmup | 3 epochs, initial momentum 0.8 and bias LR 0.1, accumulation ramps to 4 |
| Augmentation | Square training, HSV 0.015/0.7/0.4, translation 0.1, scale 0.5, horizontal flip 0.5. Zero rotation, shear, perspective, vertical flip, mosaic, mixup, cutmix and copy-paste |
| Detection | Pinned YOLOv8 box/class/distribution losses weighted 7.5/0.5/1.5. Select by validation mAP50–95 |
| Presence | Batch-weighted binary cross-entropy on logits. Select by validation BA at 0.5 |
| Validation | Full rectangular batches of up to 32, no augmentation, exponential moving average (EMA) weights. Detector confidence >0.001, NMS IoU 0.7, cap 300 |

Use [training and selection rules](research.md#training-and-selection) to
replay every selection from epoch histories. Keep test inputs inaccessible
until selection is frozen. Carry the standard training recipe to compact
with its own architecture, initialization and resolution.

### 5. Offline deployment and execution (FR-004, FR-006)

Verify an offline install and GPU smoke run on Alliance before launching
four independent jobs. Require matching environment and input hashes,
successful checkpoint reload and durable evidence copy. Reconcile attempts
and actual epochs with scheduler outcomes. After freezing selections, export
test predictions and score them again without loading weights. Reject any
missing, extra or duplicate frame, including on the separate rectangular pass.

### 6. Paper-facing report (FR-006–007, SC-003–005)

- Publish a diagram for each profile showing both independent paths, taps,
  strides, channel widths, fusion and heads. Cross-check with traced tensors.
  Tabulate resolved model and training settings above, initialization hashes,
  measured parameters and FLOPs at batch one and nominal size. State profiler,
  precision, exclusions and two FLOPs per multiply-add.
- Tabulate paper and observed split counts, positives, negatives, membership
  hashes and provenance. Require 100% coverage against the frozen test IDs.
- Tabulate matched mAP, BA at 0.5, ROC-AUC and separate post-hoc grid BA
  with winning threshold. Give standard, compact and compact minus standard
  from unrounded values. Separately compare standard rectangular mAP with
  **0.565** and standard square grid BA with **0.9233**. No compact paper
  target exists. Never tune to these references.
- Reproduce all displayed scores and differences from retained labels and
  predictions. Identify incomplete rows and explain discrepancies. Limit
  conclusions to whole profiles at one seed. Record the finding, limitations
  and explicit disposition at closeout, including an inconclusive outcome.

## Approved protocol decisions

- Use the [stratified reconstruction](research.md#split-reconstruction) to
  sample 6.25% of the remaining training pool by vehicle presence.
- Use [square inputs](contracts/scoring.md#geometry) for matched comparisons
  and a separate rectangular pass for the standard detector paper comparison.
- Select the [earliest epoch](research.md#training-and-selection) attaining
  the highest finite validation score at full precision.

These choices define the new runs. The original split manifest, exact
evaluation environment and per-batch shapes remain unavailable. Cluster
compatibility, model parity and results still require implementation evidence.
