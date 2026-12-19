# Feature Specification — Single-task expert baselines on LTDv2

**Feature directory** `specs/001-expert-baselines`

**Created** 2026-12-17

**Status** Draft

**Input** [Experiment handoff](handoff.md)

How well do the standard and compact experts detect vehicles and classify
vehicle presence when trained independently on single-class LTDv2?

| Profile | Input | Initial backbone | Detection expert | Presence expert |
|---|---|---|---|---|
| Standard | 256 × 256 | COCO-pretrained YOLOv8n | `standard_detection` | `standard_presence` |
| Compact | 160 × 160 | Shared random initialization | `compact_detection` | `compact_presence` |

The standard pair targets the LTDv2 expert results in *Self-Expert Distillation
for Realigning Merged Object Detection and Presence*. The compact pair extends
the paper's compact architecture to LTDv2. Only the standard pair has published
LTDv2 reference scores.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Verify common scoring (Priority: P1)

As a researcher, I want to check scoring on known predictions before training.

**Why this priority** — Both profiles need the same scoring rules.

**Independent Test** — Score fixed examples with documented expected outcomes
without loading any trained model.

**Acceptance Scenarios**

1. **Given** matching boxes, duplicates, misses and false alarms, **when**
   scored, **then** detection precision agrees with the reference cases.
2. **Given** positive and negative frames, **when** presence scores are
   evaluated, **then** fixed-threshold and best-threshold results are
   reported separately, including a case where they differ.

### User Story 2 - Train paired experts (Priority: P2)

As a researcher, I want a detector and a presence classifier per profile
that I can reuse in a later merging experiment.

**Why this priority** — Each pair must share a starting backbone.

**Independent Test** — Check the architecture, initial weights, training
history and checkpoint selection for either pair.

**Acceptance Scenarios**

1. **Given** a profile, **when** training starts, **then** the two backbones
   have identical weights and each expert trains only on its own task.
2. **Given** completed runs, **when** checkpoints are selected, **then** each
   selection is reproducible from validation results alone.

### User Story 3 - Compare held-out results (Priority: P3)

As a reader, I want to see what changed between profiles and how each scored.

**Why this priority** — Readers need to distinguish reproduction from extension.

**Independent Test** — Recompute the results from saved predictions and test
labels, then trace each score to its checkpoint and settings.

**Acceptance Scenarios**

1. **Given** four evaluated checkpoints, **when** reviewing the report, **then**
   a reader can compare like-for-like metrics and identify deviations from the
   paper's LTDv2 protocol.

### Edge Cases

- Frames annotated only for other classes are valid vehicle negatives.
  Exclude unannotated frames. Preserve the distinction when filtering labels.
- Reject duplicate or missing frame IDs and split overlap. A frame with zero
  detections still counts toward coverage.
- Report undefined metrics with their cause. Missing runs or checkpoints
  leave the affected baselines incomplete.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001** — Use only [LTDv2](https://huggingface.co/datasets/vapaau/LTDv2)
  for training, validation and testing. Use one vehicle class. A frame is
  positive if it contains at least one annotated vehicle.
- **FR-002** — Retain the original validation split. Reserve 10% of original
  training clips for test, then sample 6.25% of the remaining training pool.
  Use identical split membership across experts and evaluate validation and
  test in full. Verify membership independently of counts.
- **FR-003** — Use depth and width multipliers of 0.33 and 0.25 for standard,
  0.15 and 0.05 for compact. Verify parameter counts and outputs for fixed
  inputs and weights against publicly reproducible reference cases.
- **FR-004** — Train the four experts independently on Alliance Canada. Match
  the starting backbone within each pair. Use seed 0, SGD, batch size 16, a
  300-epoch cap and patience of 100 epochs. Disable mosaic, mixup and
  copy-paste. Retain color, geometric and flip augmentations. Record actual epochs and select
  each checkpoint by its task's validation metric. Keep test data out of
  training, tuning and selection. During GPU smoke testing, record finite
  AMP versus FP32 tolerance exceedances as warnings and continue through
  validation, checkpoint reload and the remaining experts. Fail on shape
  mismatches, nonfinite values, missing gradients or skipped updates.
- **FR-005** — Score detections using mAP over IoU 0.50–0.95 in steps of 0.05,
  with confidence filter 0.2 and non-maximum suppression IoU 0.3. Report
  presence balanced accuracy (BA) at 0.5 and ROC-AUC for both classifiers.
  Report maximum test-set BA separately as a post-hoc paper comparison.
- **FR-006** — Retain per-frame predictions, starting weights and selected
  checkpoints in controlled storage. Link each score to its run, data split,
  checkpoint and scoring protocol.
- **FR-007** — Include an architecture diagram showing the backbone, multiscale
  fusion neck and task heads. Compare model settings, training settings,
  split counts and held-out results in tables. Report compact minus standard
  differences for matched metrics, limitations, conclusion and disposition.

### Key Entities

- **Expert pair** — Two independently trained single-task models with the same
  initial backbone weights.
- **Baseline record** — A selected checkpoint, its training and evaluation
  conditions, predictions and held-out scores.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001** — The common evaluator matches expected detection and presence
  metrics on fixed examples within 0.000001 on a 0–1 scale.
- **SC-002** — All four experts match their reference parameter counts and
  pass output comparisons within tolerances declared before testing.
- **SC-003** — Each selected checkpoint covers 100% of the same test frames.
  Compare split counts against the paper's 18,501 training, 43,850 validation
  and 33,268 test images. Document any difference or unverified membership.
- **SC-004** — A reader can reproduce each score and difference to the reported
  precision and compare the standard pair with the paper's 0.565 detection
  mAP and 0.9233 maximum test BA. Report discrepancies without tuning to them.
- **SC-005** — The diagram and tables identify both task paths and show
  depth, width, channels, activation, fusion, input size, parameter counts,
  FLOPs, initialization, augmentation, training budget and selection rules.

## Assumptions

- The standard pair uses pretrained weights only for initialization. No
  pretraining dataset is required.
- One seed describes one run per expert. Architecture, resolution and
  initialization change together, so differences apply to whole profiles.
- Joint training, merging, counting and other datasets are out of scope.
