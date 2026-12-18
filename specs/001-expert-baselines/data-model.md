# Experiment records

All records carry a schema version. File references pair a stable relative
key with SHA-256. Resolve keys under a controlled storage root supplied at
runtime. Keep its access instructions with the evidence. Publish only safe
identifiers and digests. Never embed credentials or host paths in metadata.

## Inputs

| Record | Required fields and invariants |
|---|---|
| Source frame | LTDv2 revision, decimal-string image ID, full relative filename, parent clip, source partition, width, height, annotation count before filtering, vehicle boxes and presence. Preserve integer precision for IDs larger than 2⁵³. |
| Split | Role, recipe version and seeds, source hashes, ordered frame manifest, membership and label digests, frame/clip counts, positive/negative totals and historical verification status. |
| Expert | One of `standard_detection`, `standard_presence`, `compact_detection`, `compact_presence`. Profile, task, architecture digest, input size, parameter count, FLOPs and profiler version. |
| Pair start | Profile, source or generator and version, seed where applicable, backbone file and state digest. Both experts reference the same immutable start and separate initial model states. |

Reject unknown or duplicate IDs, missing files, invalid annotations and
frame or clip overlap between roles. Verify the [recipe fingerprints](research.md#split-reconstruction)
and re-read exported labels. Map source vehicle category 4 to class 0.
Convert pixel top-left XYWH to normalized center XYWH for training. Preserve
original coordinates for audit. Require finite, positive-area labels and
consistent image bounds. Exclude frames with no annotations before conversion.
An explicit empty label file represents a verified negative. A missing label
is an error. Presence equals at least one vehicle box.

Retain source and effective label hashes. Within each frame collapse exact
duplicate class and normalized FP32 box rows in pinned loader order. Record
removed counts by split. Test that training, validation and offline AP read
the same effective labels and keep distinct overlapping boxes.

**State digest.** For layers 0–9 include all parameters and persistent buffers.
In sorted key order hash each compact UTF-8 JSON array
`[key,dtype,shape]` followed by LF and contiguous little-endian CPU tensor
bytes. Normalize wrapper prefixes and use the loaded FP32 model state while
preserving integer buffers. Record file hashes separately.

## Evidence chain

| Record | Contents |
|---|---|
| Run | Unique ID, expert, start and observed initial digest, train and validation digests, resolved YAML, code revision, environment, seeds, job attempts, timings, precision and stop reason |
| Epoch | Run ID, one-based epoch, losses, LR, EMA updates, validation protocol and coverage, unrounded fitness, best epoch and patience counter |
| Selection | Run ID, history digest, metric and tie rule, completed epochs, selected epoch, EMA checkpoint reference and validation score |
| Export | Selection, split, preprocessing and scoring identifiers and hashes, code revision, device, dtype, actual batch shapes, ordered prediction file and digest |
| Score | Export and label digests, scoring revision, coverage, metric values or null with reason, thresholds, confusion counts and per-IoU AP |
| Comparison | Matched score IDs, unrounded differences, paper references, deviations and evidence index for the report |

### Prediction rows

Store one JSON object per frame in `predictions.jsonl`, joined by string
`frame_id`. Include batch and row indices, original, resized and padded
height/width, per-axis gains and four integer pad widths. Preserve FP32
values through serialization. Require exactly one task payload.

- `detections` is an ordered list of decoded candidates before filtering
  or NMS. Each contains class 0, probability and finite pixel XYXY corners
  in padded input space. Allow predictions beyond the image edges. Preserve
  empty rows, including when all candidates are removed during scoring.
- `presence` is the scalar sigmoid probability of the dedicated logit.

Reject nonfinite or out-of-range probabilities, incompatible versions,
mixed payloads, malformed boxes, a changed digest or an unequal frame set.
A score must resolve through the export and selection to one run and pair.

## Lifecycle

Freeze splits and starts before training. A run moves from prepared to
running to stopped. Only budget completion or validated early stopping
permits selection. Track interruptions as incomplete. Resume only from a
matching snapshot with optimizer, scheduler, scaler, EMA, RNG and patience
state. Reconcile epoch sequences without gaps or duplicates.

Freeze selections before test export. Each export is scored and independently
replayed. Missing evidence leaves the affected baseline incomplete.
Suppress differences across incompatible protocols, memberships or missing
values. Keep the handoff in progress until convergence and closeout.
