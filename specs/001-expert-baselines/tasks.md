---
description: "Implementation and evidence checklist for the four LTDv2 single-task experts"
---

# Tasks — Single-task expert baselines on LTDv2

Use the [question](handoff.md), [specification](spec.md) and six gates in
the [approved plan](plan.md#execution-order-and-acceptance-gates). Consult the
[protocol decisions](research.md), [record definitions](data-model.md),
[scoring contract](contracts/scoring.md), [command contract](contracts/cli.md)
and [validation guide](quickstart.md). Checked items record completed work.

Paths start at the repository root. Evidence keys in the command contract
resolve under an external `EVIDENCE_ROOT`. Keep credentials, locations, raw
records, data and weights out of Git. In field citations, the name before
the dot is the record or heading in [data-model.md](data-model.md). Descriptive
field names refer to the table wording. Preserve literal JSON keys.

| Evidence | How to use it |
|---|---|
| Published | Compare only the standard pair with the paper's LTDv2 scores. Use the published split counts as checks. |
| Recorded | Use the standard parameter totals, training settings and five-threshold sweep as references. A training revision cannot establish evaluation geometry, precision or the winning epochs. |
| Reconstructed | Identify the clip holdout, proposed stratified training sample, regenerated compact start, batch geometry and full-precision tie rule in every comparison. Matching counts cannot establish historical membership or initial state equality. |
| New measurements | Require retained evidence from this workflow. Compact on LTDv2 is an extension. No compact paper target exists. |

## Phase 1 — Setup

- [X] T001 Include `-r ../../requirements/models/yolo.txt` and pin PyYAML 6.0.5 and ultralytics-thop 2.2.6 in `experiments/expert_baselines/requirements.txt`. Check the [runtime pins](plan.md#technical-context) and run `make setup EXP=expert_baselines` from the root.
- [X] T002 [P] Enable scoped unittest discovery with `tests/experiments/__init__.py` and `tests/experiments/test_expert_baselines.py`. Use synthetic inputs and temporary evidence roots for all automated checks.
- [X] T003 [P] Define the four expert IDs, literal model paths, frozen LTDv2 source, recipe versions and distinct validation, matched test and paper comparison settings in `experiments/expert_baselines/config.yaml`. Keep local paths and account settings external.

## Phase 2 — Foundational prerequisites

- [X] T004 Add failing command and storage checks to `tests/experiments/test_expert_baselines.py` for unknown options, absent roots, escaping keys, changed configuration, overwrite, schema and digest failures. Require stage-specific nonzero exits and retained diagnostics.
- [X] T005 Implement strict YAML loading and dispatch in `experiments/expert_baselines/__main__.py` per [contracts/cli.md](contracts/cli.md). Require a new evidence directory on configuration changes and isolate imports so scoring can run without a model.
- [X] T006 Implement versioned, immutable reads and writes in `experiments/expert_baselines/records.py` using [data-model.md](data-model.md#experiment-records) `All records.schema version`, `File references.stable relative key` and `File references.SHA-256`. Verify containment, content and version on read, separate access instructions from published metadata and pass T004.

**Checkpoint** — Only configuration, storage and test infrastructure are
ready. Finish gate 1 before writing architecture code or model YAMLs.

## Phase 3 — US1 · Verify common scoring (P1, MVP)

**Goal** — Score saved synthetic predictions on CPU without constructing an expert.

**Independent test** — Run `make check EXP=expert_baselines` with no network,
weights or dataset. Compare every fixture with its frozen expectation and
independent native checks. A changed decision, count or frame set fails.

### Gate 1 · Scoring and geometry parity (FR-005, FR-006, SC-001)

- [X] T007 [P] [US1] Freeze the six detection cases from [contracts/scoring.md](contracts/scoring.md#required-public-fixtures) in `tests/experiments/fixtures/expert_baselines/detection.json` with ordered labels, candidates, expected decisions and AP. Include exact and adjacent FP32 cutoffs, NMS ties, the 300 cap, empty predictions, absent labels and the matching-only matrix.
- [X] T008 [P] [US1] Freeze the three presence cases in `tests/experiments/fixtures/expert_baselines/presence.json` with expected confusion counts, grid scores, winning threshold, fixed BA and AUC. Add tied maxima, equality at each threshold and either class absent. Include the case where an unrestricted sweep wins spuriously.
- [X] T009 [P] [US1] Define synthetic images and boxes for nominal square and rectangular loader comparisons in `tests/experiments/fixtures/expert_baselines/geometry.json`. Cover the 288×384 example, both profiles, landscape, portrait, odd padding, mixed aspects, partial batches and label round trips.
- [X] T010 [US1] Write failing fixture and `score --out KEY` tests in `tests/experiments/test_expert_baselines.py`. Independently cross-check native matching and AP with the pinned routines. Reject invalid payloads, changed digests and missing, duplicate or foreign IDs, including empty detections.
- [X] T011 [US1] Implement ordered JSONL validation and exact label joins in `experiments/expert_baselines/scoring.py` per [data-model.md](data-model.md#prediction-rows) `Prediction rows.frame_id`, `Prediction rows.detections` and `Prediction rows.presence`. Check class, probability, XYXY validity, task exclusivity and FP32 round trips. Keep valid out-of-bounds candidates and empty rows.
- [X] T012 [US1] Implement the transform and geometry audit in `experiments/expert_baselines/evaluate.py` per [contracts/scoring.md](contracts/scoring.md#geometry) and [data-model.md](data-model.md#prediction-rows) `Prediction rows.batch and row indices`, `Prediction rows.original, resized and padded height/width`, `Prediction rows.per-axis gains` and `Prediction rows.four integer pad widths`. Compare pixels and padded labels against the pinned loader, including actual batch order and stride rounding.
- [X] T013 [US1] Implement detection scoring in `experiments/expert_baselines/scoring.py` per [test rules 1–3](contracts/scoring.md#test-rules). Apply the strict FP32 >0.2 filter before AP, stable single NMS at IoU >0.3 and cap. Match in padded coordinates at ten inclusive cutoffs with native unique-index order, rank pooled scores as pinned and integrate the 101-point precision envelope by trapezoids. Distinguish no hits from no labels.
- [X] T014 [US1] Implement dedicated presence scoring in `experiments/expert_baselines/scoring.py` per [test rule 4](contracts/scoring.md#test-rules). Use strict FP32 comparisons, BA at 0.5 and continuous ROC-AUC with half credit for ties. Report the five-point 0.3–0.7 grid and smallest maximizing threshold separately, including undefined cases.
- [X] T015 [US1] Wire the model-free CPU command in `experiments/expert_baselines/__main__.py` to write [data-model.md](data-model.md#evidence-chain) `Score.Export and label digests`, `Score.scoring revision`, `Score.coverage`, `Score.metric values or null with reason`, `Score.thresholds`, `Score.confusion counts` and `Score.per-IoU AP`. Require a fresh output key and verify the supplied export references.
- [X] T016 [US1] Run the independent test against `tests/experiments/test_expert_baselines.py`. Require exact decisions and counts, absolute error ≤1e-6 on every unit-scale metric, loader parity and rejection of corrupt inputs. Block gate 2 on any discrepancy.

## Phase 4 — US2 · Train paired experts (P2)

**Goal** — Retain two independent, validation-selected experts per profile
with provably identical starting backbones within each pair.

**Independent test** — For either profile, compare the two architecture
traces and pre-forward state digests with their references. Replay both
selections from validation histories alone and reload the selected states.
No test labels, predictions or paper scores are needed.

### Gate 2 · Architectures and paired starts (FR-003, FR-004, FR-006, SC-002)

- [X] T017 [US2] Publish an independent explicit assembly of pinned blocks in `tests/experiments/fixtures/expert_baselines/reference.py` and freeze samples in `tests/experiments/fixtures/expert_baselines/expected.json` before candidate comparisons. Follow [architecture parity](research.md#architecture-parity) for the CPU FP32 input ramp, kernels, biases, normalization and fixed distribution projection. Declare atol and rtol of 1e-5 each.
- [X] T018 [US2] Write failing four-model tests in `tests/experiments/test_expert_baselines.py` for the full reference tensors, exact component counts, literal YAML selection, both construction orders, stock model isolation, reload and inference fusion on a copy. Test strict paired loads with synthetic states, including buffer drift, missing keys, branch transfer and attempted downloads.
- [X] T019 [P] [US2] Define `experiments/expert_baselines/models/standard_detection.yaml` and `experiments/expert_baselines/models/standard_presence.yaml` with 256 inputs, depth/width 0.33/0.25, SiLU, 64/128/256 taps, dense fusion and separate heads.
- [X] T020 [P] [US2] Define `experiments/expert_baselines/models/compact_detection.yaml` and `experiments/expert_baselines/models/compact_presence.yaml` with 160 inputs, depth/width 0.15/0.05, ReLU, 16/32/56 taps, depthwise then pointwise mixing and separate heads.
- [X] T021 [US2] Build layers 0–9 and the P4 neck in `experiments/expert_baselines/models/experts.py`. Load exact YAML mappings, pass widths explicitly, project taps 4/6/9, downsample P3, bilinearly align and concatenate in order. Match repeats, normalization and mixers in [research.md](research.md#architecture-parity).
- [X] T022 [US2] Implement single-map stride-16 Detect and pooled 32-unit presence MLP paths in `experiments/expert_baselines/models/experts.py`. Set nonlegacy, non-end-to-end detection, 16 bins and stride before bias initialization. Scope activation and head settings locally. Isolate any demonstrated workaround in `src/lab_mtl_merging/models/yolo/integration.py` with rationale and an independent regression in `tests/experiments/test_expert_baselines.py`.
- [X] T023 [US2] Trace and profile unfused models at nominal size and batch one in `experiments/expert_baselines/models/experts.py`. Enforce the four expert IDs and record fields from [data-model.md](data-model.md#inputs) `Expert.Profile`, `Expert.task`, `Expert.architecture digest`, `Expert.input size`, `Expert.parameter count`, `Expert.FLOPs` and `Expert.profiler version`. Record precision, exclusions and two FLOPs per multiply-add.
- [X] T024 [US2] Compare all taps, fused maps, raw box and class logits, decoded boxes and presence logits in `tests/experiments/test_expert_baselines.py` against T017. Require finite, shape-identical outputs within both declared tolerances and exact unfused totals including fixed parameters and excluding buffers. Require 2,072,353 and 1,925,265 for standard, 142,593 and 81,041 for compact, detection first. Record discrepancies before changing a reference.
- [X] T025 [US2] Implement [data-model.md](data-model.md#inputs) `State digest.key`, `State digest.dtype` and `State digest.shape` serialization in `experiments/expert_baselines/records.py`. Hash normalized keys, parameters and persistent buffers in the specified order and byte format. Check integer buffers and distinguish file and tensor hashes.
- [X] T026 [US2] Create paired starts in `experiments/expert_baselines/models/starts.py` per [data-model.md](data-model.md#inputs) `Pair start.Profile`, `Pair start.source or generator and version`, `Pair start.seed where applicable`, `Pair start.backbone file and state digest` and `Pair start.separate initial model states`. Verify the [public weight digest](research.md#initialization) before extracting only layers 0–9. Generate compact once from the detector in an isolated CPU seed-0 context.
- [X] T027 [US2] Implement strict fresh loads and a pre-forward guard in `experiments/expert_baselines/models/starts.py`. Save complete, separate initial states, prove no shared mutable tensors and compare each loaded backbone with source and peer. Pass T018 and T024 before split work. Repeat the guard after trainer construction in T037.

### Gate 3 · Split provenance (FR-001, FR-002, SC-003)

- [X] T028 [US2] Add failing synthetic split tests to `tests/experiments/test_expert_baselines.py` for IDs above 2⁵³, other-class negatives, unannotated frames, invalid bounds, identical and overlapping boxes, missing versus empty files, duplicate or unknown IDs, clip or frame overlap and a count-preserving substitution.
- [X] T029 [US2] Verify hashes for the [pinned LTDv2 release](research.md#split-reconstruction) and join images to annotations before filtering in `experiments/expert_baselines/splits.py`. Implement [data-model.md](data-model.md#inputs) `Source frame.LTDv2 revision`, `Source frame.decimal-string image ID`, `Source frame.full relative filename`, `Source frame.parent clip`, `Source frame.source partition`, `Source frame.width`, `Source frame.height` and `Source frame.annotation count before filtering`. Exclude unannotated images and the unlabeled partition.
- [X] T030 [US2] Implement [data-model.md](data-model.md#inputs) `Source frame.vehicle boxes` and `Source frame.presence` in `experiments/expert_baselines/splits.py`. Validate source coordinates, map category 4 to class 0, retain original boxes and export normalized center XYWH or explicit empty labels. Collapse only exact normalized FP32 duplicate rows in loader order. Record removals per split and verify effective labels agree across training, validation and replay on the same fixtures.
- [X] T031 [US2] Implement [data-model.md](data-model.md#inputs) `Split.Role`, `Split.recipe version and seeds`, `Split.source hashes` and `Split.ordered frame manifest` in `experiments/expert_baselines/splits.py`. Preserve validation, sample 296 of 2,965 sorted full parent clips for test with CPython 3.12 seed 42, then use a fresh seed-42 generator for positive then negative numeric ID samples of floor(n/16) without reseeding.
- [X] T032 [US2] Independently re-read exported IDs and labels in `experiments/expert_baselines/splits.py` for [data-model.md](data-model.md#inputs) `Split.membership and label digests`, `Split.frame/clip counts`, `Split.positive/negative totals` and `Split.historical verification status`. Check role disjointness, source and effective hashes, all four [membership fingerprints](research.md#split-reconstruction) including the remaining pool and [paper counts](plan.md#3-split-provenance-fr-001002-sc-003). Record and investigate deviations before freeze.
- [X] T033 [US2] Wire `prepare` in `experiments/expert_baselines/__main__.py` to produce disjoint packages, both starts and a verified hash inventory once per evidence root. Pass T028 and verify all four experts resolve the same frozen split manifests. Keep historical training membership unverified unless an original manifest permits an exact set comparison. Prepare real inputs only after the full CPU checks in T043.

### Gate 4 · Training and validation (FR-004, FR-006)

- [X] T034 [US2] Add failing training tests in `tests/experiments/test_expert_baselines.py` for task isolation, boxes removed by augmentation, single-label and mixed batches, nonfinite loss, trainer-induced state drift, full validation coverage, tied and rounded scores, zero fitness, patience, epoch cap, interruption, resume and denied test access.
- [X] T035 [US2] Resolve the [training table](plan.md#4-training-and-validation-fr-004) in `experiments/expert_baselines/config.yaml` and apply it in `experiments/expert_baselines/train.py`. Use deterministic seed 0, batch 16, unfrozen backbones, Nesterov SGD, linear schedule, warmup and accumulation. Verify actual optimizer groups and square HSV, geometric and flip settings, including every disabled transform.
- [X] T036 [US2] Implement independent losses in `experiments/expert_baselines/train.py` per [training and selection](research.md#training-and-selection). Use pinned box/class/distribution losses, preserve mixed negatives and return graph-connected zero for all-negative detection batches. Derive presence after transforms and use mean BCE with the capped batch weight or unit fallback. Abort on nonfinite loss.
- [X] T037 [US2] Integrate the T027 guard after trainer setup and before any training forward in `experiments/expert_baselines/train.py`. Refuse a changed start or peer mismatch. Persist [data-model.md](data-model.md#evidence-chain) `Run.Unique ID`, `Run.expert`, `Run.start and observed initial digest`, `Run.train and validation digests`, `Run.resolved YAML`, `Run.code revision`, `Run.environment`, `Run.seeds`, `Run.job attempts`, `Run.timings`, `Run.precision` and `Run.stop reason`.
- [X] T038 [US2] Validate EMA weights on the full rectangular validation split without augmentation in `experiments/expert_baselines/train.py` using batches up to 32. Select by detector mAP50–95 (>0.001, NMS 0.7, cap 300) or presence BA at 0.5. Log [data-model.md](data-model.md#evidence-chain) `Epoch.Run ID`, `Epoch.one-based epoch`, `Epoch.losses`, `Epoch.LR`, `Epoch.EMA updates`, `Epoch.validation protocol and coverage`, `Epoch.unrounded fitness`, `Epoch.best epoch` and `Epoch.patience counter`.
- [X] T039 [US2] Implement validation-only replay in `experiments/expert_baselines/train.py` per [data-model.md](data-model.md#evidence-chain) `Selection.Run ID`, `Selection.history digest`, `Selection.metric and tie rule`, `Selection.completed epochs`, `Selection.selected epoch`, `Selection.EMA checkpoint reference` and `Selection.validation score`. Keep the earliest strictly best finite full-precision score and FP32 EMA. Permit selection only at 300 epochs or 100 consecutive non-improvements. Exclude all test metrics.
- [X] T040 [US2] Implement [run lifecycle](data-model.md#lifecycle) and `train --expert ID` in `experiments/expert_baselines/train.py` and `experiments/expert_baselines/__main__.py`. Require matching preflight, restrict inputs to train, validation and the assigned start, and mark interruptions incomplete. Restore only matching model, optimizer, scheduler, scaler, EMA, RNG and patience snapshots. Reject gaps, duplicate epochs or unreplayable selections. Pass T034.

### Gate 5a · Offline Alliance Canada deployment and training (FR-004, FR-006)

- [X] T041 [US2] Test launcher and smoke failures with synthetic files and mocked commands in `tests/experiments/test_expert_baselines.py`. Cover stale preflight, forbidden test staging, failed installation or reload, incomplete copies and smoke artifacts offered for selection.
- [X] T042 [US2] Implement a non-selectable four-expert `smoke` run in `experiments/expert_baselines/__main__.py` and offline environment setup in `deployment/alliance/expert_baselines.slurm` per [quickstart.md](quickstart.md#validate-alliance-offline-and-run). Create a fresh job-local venv, use only hashed binary wheels, run `pip check`, set offline flags and writable config before imports, stage fonts and replace download-dependent AMP probes with a tested local comparison to FP32. Set the [AMP smoke test tolerances](research.md#amp-smoke-test) in `experiments/expert_baselines/config.yaml` and record the resolved values.
- [X] T043 [US2] Add single-GPU smoke, train and export dispatch in `deployment/alliance/expert_baselines.slurm`. Verify environment and input hashes, stage only permitted files in scratch, preserve diagnostics and atomically copy results to durable storage with checksum verification before success. Run `make format`, `make check EXP=expert_baselines` and full `make check` offline. Block real preparation and jobs on failures.
- [X] T044 [US2] On a compatible staging host, resolve `experiments/expert_baselines/requirements.txt` into a controlled Linux Python 3.12 wheelhouse and hash-locked transitive inventory. Verify pinned distribution builds, a single OpenCV provider, NumPy ABI, Polars and matched CUDA packages. Record wheel and module versions. Stop on incompatibility and document proposed pin or precision changes for review. [Narval staging evidence](research.md#narval-staging-verification-t044).
- [ ] T045 [US2] Stage verified release files and the official initialization per [contracts/cli.md](contracts/cli.md). Run `prepare` via `experiments/expert_baselines/__main__.py` once. Independently audit T027 and T032 on real inputs, reconcile discrepancies and freeze both paired starts and split packages. Isolate the test package from smoke and training.
- [X] T046 [US2] Run `deployment/alliance/expert_baselines.slurm` with `sbatch --wait` in smoke mode offline on Alliance for all four experts using train and validation samples only. Record imports, builds, hardware, driver, precision and hashes. Require decoding, CUDA NMS, finite forward/backward, local AMP comparison to FP32 before enabling AMP, validation, checkpoint reload and verified durable copy. Record finite tolerance exceedances as warnings and continue all four experts. Never select smoke outputs.
- [ ] T047 [US2] After T046 passes, run four independent `train --expert ID` jobs through `deployment/alliance/expert_baselines.slurm` in [quickstart order](quickstart.md#validate-alliance-offline-and-run) for `standard_detection`, `standard_presence`, `compact_detection` and `compact_presence`. Retain complete starting models, job records, validation histories, snapshots and selected checkpoints in controlled storage.
- [ ] T048 [US2] Reconcile scheduler outcomes, attempts, stop reasons and actual epoch totals using `experiments/expert_baselines/train.py`. Verify both pairs' observed initial hashes, replay each selection from its history and reload each selected EMA checkpoint. Mark failures incomplete and withhold test access until all four selections are frozen.

## Phase 5 — US3 · Compare held-out results (P3)

**Goal** — Reproduce each displayed metric and matched difference from
retained predictions and labels, with a trace back to each selected run.

**Independent test** — Without models or network access, replay five saved
exports into a fresh score directory. Regenerate the report and compare
every displayed value. A missing row, changed digest or incompatible
protocol must prevent the affected comparison.

### Gate 5b · Test exports and replay (FR-002, FR-005, FR-006, SC-003, SC-004)

- [ ] T049 [US3] Add failing export and replay tests in `tests/experiments/test_expert_baselines.py`. Use synthetic selections and five exports. Exercise premature access, missing checkpoints, empty rows, failed joins on either geometry, changed digests and undefined scores.
- [ ] T050 [US3] Implement `export --expert ID` in `experiments/expert_baselines/evaluate.py` and `experiments/expert_baselines/__main__.py`. Verify frozen selections, load FP32 EMA and write `manifest.json` and `predictions.jsonl` per [data-model.md](data-model.md#evidence-chain) `Export.Selection`, `Export.split`, `Export.preprocessing and scoring identifiers and hashes`, `Export.code revision`, `Export.device`, `Export.dtype`, `Export.actual batch shapes` and `Export.ordered prediction file and digest`. Reuse T011–T012 for per-frame transforms and unfiltered decoded candidates or dedicated sigmoid probabilities.
- [ ] T051 [US3] Verify export and score paths with the relevant T049 cases and rerun scoped and full CPU checks. Use `deployment/alliance/expert_baselines.slurm` to export each selected expert on the same complete test set. Require four nominal square passes (detection batch 16, presence 1) and one separate standard detection rectangular pass (nominal 256, batch 16). Verify durable copies, one row per ID and 100% set coverage on **each** pass.
- [ ] T052 [US3] Run `score --out scores` and independent `score --out replay` through `experiments/expert_baselines/__main__.py` in fresh CPU processes with only saved exports, labels and verification metadata. Check all five score records, including per-IoU AP, thresholds, confusion counts and undefined reasons. Retain both sets and flag any disagreement.

### Gate 6 · Paper-facing deliverables (FR-006, FR-007, SC-003–005)

- [ ] T053 [P] [US3] Write failing report tests in `tests/experiments/test_expert_baselines.py` for incompatible comparisons, missing records, replay drift, rounding and disclosure of unsafe metadata. Implement reconciliation in `experiments/expert_baselines/report.py` per [data-model.md](data-model.md#evidence-chain) `Comparison.Matched score IDs`, `Comparison.unrounded differences`, `Comparison.paper references`, `Comparison.deviations` and `Comparison.evidence index for the report`. Resolve scores to labels, exports, protocols, selections, runs and starts. Suppress incompatible or undefined differences. Fail missing evidence or replay mismatch with a partial report and explicit causes.
- [ ] T054 [P] [US3] Draw one diagram per profile in `specs/001-expert-baselines/results.md` from T023 traces. Show both independent backbone paths, taps, strides, channels, P4 alignment, fusion and task heads. Verify shapes and distinguish shared initialization from parameter sharing during training.
- [ ] T055 [US3] Generate architecture, training and split tables in `experiments/expert_baselines/report.py` per [plan.md](plan.md#6-paper-facing-report-fr-006007-sc-003005). Include depth, width, channels, activation, mixer, size, measured parameters and FLOPs with counting convention, initialization hashes, resolved training settings, augmentation, budget, actual epochs and selection rules. Compare observed and paper totals, positives, negatives, membership hashes, provenance and coverage.
- [ ] T056 [US3] Render matched square mAP, BA at 0.5, ROC-AUC and separate post-hoc grid BA with winning thresholds in `experiments/expert_baselines/report.py`. Compute compact minus standard before rounding. Separately compare standard rectangular mAP to 0.565 and standard square grid BA to 0.9233. Keep both detector geometries visible, explain discrepancies and never tune to paper values.
- [ ] T057 [US3] Wire `report --scores scores --replay replay` in `experiments/expert_baselines/__main__.py`, pass T049 and T053 and generate the sanitized Markdown and evidence index under the controlled report key. Verify all displayed scores and deltas at reported precision against both replays. Transfer verified tables and safe references to `specs/001-expert-baselines/results.md` alongside T054.
- [ ] T058 [US3] Document limitations and protocol differences in `specs/001-expert-baselines/results.md`, including unverified membership and historical initialization, inferred geometry, selection precision and tie handling. Interpret one seed and whole profiles only. Identify incomplete rows and preserve evidence for an inconclusive outcome if necessary.

## Phase 6 — Polish and cross-cutting checks

- [ ] T059 Validate [quickstart.md](quickstart.md) against the executed commands, link the implementation, configuration and results from `specs/001-expert-baselines/quickstart.md`, and verify public source links, attribution and applicable licenses for LTDv2, Ultralytics and any adapted material.
- [ ] T060 Audit `specs/001-expert-baselines/results.md` against the retained evidence index. Verify authorized resolution and hashes, paper-facing diagrams, tables and disclosure boundaries. Run `make format`, scoped checks and full `make check` from the root after final Python changes. Record failures and leave incomplete baselines explicit.

**Closeout boundary** — After implementation, review convergence separately.
Reserve the evidence-backed conclusion, limitations, explicit disposition
(including inconclusive) and [handoff](handoff.md) status update for
closeout after clean convergence. No implementation task closes the experiment.

## Dependencies and execution order

```text
Setup → records and CLI → US1 scoring (1)
  → US2 parity and starts (2) → split provenance (3) → validation logic (4)
  → offline smoke → four training jobs → freeze all selections (5a)
  → US3 five exports → two CPU score sets (5b) → paper report (6)
  → final checks → separate convergence and closeout
```

Within each phase, follow task order. Write the specified tests before the
corresponding implementation and confirm they expose the missing behavior.
Only tasks marked `[P]` in the same group can run together. Join each group
before continuing. Never bypass a failed gate to produce a comparison.

| Parallel example | After | Independent work |
|---|---|---|
| Setup | T001 | T002 test discovery and T003 configuration |
| US1 | T006 | T007 detection, T008 presence and T009 geometry fixtures |
| US2 | T018 | T019 standard and T020 compact YAML pairs |
| US3 | T052 | T053 report reconciliation and T054 traced diagrams |

## Implementation strategy

Deliver US1 through T016 first as the independently reviewable MVP. Next
verify US2 locally through T043 before staging inputs or requesting GPUs.
Review paired evidence at T048 before releasing the test package. Finish
US3 with replay and publication checks. Keep real executions separate from
the offline CPU suite throughout.
