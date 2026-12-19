# Protocol decisions and evidence

The reference is *Self-Expert Distillation for Realigning Merged Object
Detection and Presence*, especially the sections on expert architecture,
LTDv2 splits, training, evaluation and the compact ablation. Published
numbers are comparison points. Recorded settings below come from model
definitions, training arguments and evaluation summaries. Reconstructions
are explicit choices for this experiment. None of the four runs has been
executed here.

## Scoring and preprocessing

**Decision.** Share one [offline scorer](contracts/scoring.md) across
profiles. Match the native AP definition and use the five recorded presence
thresholds. Use square inputs for matched results, plus a standard detector
pass with rectangular batching. Use the same square presence pass for both
comparisons.

**Evidence.** The paper specifies a 0.2 confidence filter and 0.3 NMS IoU.
The recorded classifier sweep tested 0.3 through 0.7 in steps of 0.1.
The native classifier used strict comparisons on sigmoid probabilities.
Contemporaneous validation code implies rectangular training validation
(batch 32), rectangular standalone detection (batch 16) and square standalone
presence (batch 1). The standard reports establish 256 as the nominal size.
They do not establish an evaluation revision, actual shapes, precision or
device. The compact paper protocol used square 160 inputs.

**Alternatives.** A 0.001 score floor with NMS at 0.6 and a 0.2 operating
point admits extra predictions to AP. Score-first matching and the mean of
101 sampled precisions can change AP again. Searching unique scores can
raise maximum BA. Exclude all three substitutions. A square-only replay
would leave the detector geometry difference unmeasured.

## Architecture parity

**Decision.** Build the [YOLOv8 backbone](https://github.com/ultralytics/ultralytics/blob/v8.4.82/ultralytics/cfg/models/v8/yolov8.yaml)
through SPPF at layer 9. Scale channels up to multiples of eight. The five
stage widths are 16/32/64/128/256 or 8/8/16/32/56. C2f repeat counts are
1/2/2/1 or 1/1/1/1. Tap layers 4/6/9 at strides 8/16/32.

- Project each tap with a 1×1 convolution to P4 width. Downsample P3 with
  a dense 3×3 stride-2 convolution. Bilinearly align to P4 with
  `align_corners=False`. Concatenate in tap order and use the profile mixer
  from the [plan](plan.md). Each neck convolution uses no bias, then batch
  normalization and the profile activation. Square maps end at 16×16 or 10×10.
- Feed one map to [Detect](https://github.com/ultralytics/ultralytics/blob/v8.4.82/ultralytics/nn/modules/head.py)
  with stride 16, one class, 16 bins, `legacy=False` and `end2end=False`.
  Initialize detection biases after establishing stride. For presence use
  global average pooling, linear to 32, profile activation, dropout 0.2 and
  linear to one logit.

**Evidence.** Count all parameters including fixed distribution weights,
excluding buffers. The arithmetic below is independent of model construction.
The standard totals match the recorded model summaries.

| Profile | Backbone | One neck | Detector head | Presence head |
|---|---:|---:|---:|---:|
| Standard | 1,272,656 | 648,448 | 151,249 | 4,161 |
| Compact | 62,960 | 16,992 | 62,641 | 1,089 |

**Public parity test.** Before implementation comparisons, freeze a synthetic
reference from an independent explicit assembly of pinned blocks and the
operators above. Use CPU FP32 in evaluation mode, one RGB CHW ramp
`(index % 251) / 250` in row-major order. In each convolution or linear
kernel use flattened values `((index % 17) - 8) / (8 * sqrt(fan_in))`,
bias 0.01, identity batch normalization state (epsilon 0.001), and preserve
the fixed 0–15 distribution projection. Publish the generator and expected
samples. Compare full taps, fused maps, raw class and box logits, decoded
boxes and presence logits against that assembly with absolute and relative
tolerances of 1e-5 each. Check both build orders, literal YAML selection,
reload and inference fusion on a copy. Require identical shapes and finite
outputs. Record discrepancies before changing any reference.

**Alternatives.** The stock three-scale head and legacy classifier change
the counts. Load exact YAML files as mappings, pass tap widths explicitly
and scope activation and head settings to construction. Test for leakage
into a subsequent stock model. Avoid global parser replacements and special
non-affine normalization handling. Isolate any demonstrated integration
workaround in the YOLO package with its own regression test.

## Initialization

**Decision.** Extract only layers 0–9 from the official COCO-pretrained
[YOLOv8n weights](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt)
for standard. The [release digest](https://api.github.com/repos/ultralytics/assets/releases/tags/v8.4.0)
matches the reference file, SHA-256
`f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`.
For compact, seed the CPU generator with 0 in an isolated RNG context,
construct the compact detector once without pretrained weights, and save
its backbone before training. This is a regenerated start.

**Rationale and alternatives.** A requested seed or source filename cannot
prove equality after trainer construction. Load each saved state strictly
into both fresh backbones. Check the [state digest](data-model.md) after
trainer setup, before the first training forward, against the source and
its peer. Retain both complete starting models. Reject missing or mismatched
keys, branch transfers and automatic weight downloads. Historical equality
at that point cannot be independently verified.

## Split reconstruction

**Decision.** Use the [LTDv2 release](https://huggingface.co/datasets/vapaau/LTDv2/tree/4431e6229f60e934843f2780b4829ec6939f3b9b/data)
by Parola et al. (2025), CC BY-NC 4.0. Verify release hashes. Join
annotations to images before class filtering. Preserve annotated frames
without vehicles as negatives. Exclude unannotated images and the official
unlabeled test partition.

1. Preserve all eligible `Valid.json` IDs. Group eligible `Train.json` images
   by the complete POSIX parent directory of `file_name`. The recovered
   conversion rule uses CPython 3.12
   `random.Random(42).sample(sorted(clips), len(clips) // 10)`.
   Reserve every frame of those 296 of 2,965 clips for test.
2. **Proposed training reconstruction.** Partition the remaining 296,031
   images by vehicle presence (128,523 positive and 167,508 negative).
   Start a fresh `random.Random(42)`. In positive then negative order, call
   `sample(sorted(ids), len(ids) // 16)` on numeric IDs without reseeding.
   Combine the two samples. Training seed 0 is independent of split sampling.

**Evidence.** The release annotations reproduce the labeled population
of 373,149 and all [reference counts](plan.md)
under this recipe. These SHA-256 values describe the reconstruction.
Hash numerically sorted decimal image IDs, one ASCII ID per line with a
final LF. Recompute from the exported split independently of the sampler.

| Membership | SHA-256 |
|---|---|
| Remaining pool | `20b3d5243f8fdcdb4295ca0e96c274130863d58c319c29687910c66e1ac6fb1d` |
| Proposed train | `32250ef8fc707f4dfe864b0c996c74fabe5e61432ecaca95b1fc0e03fa240c1b` |
| Validation | `b9149bd9f49159095d5809a28d1cb5016f66565fb873eb703fd4655b402d78d4` |
| Reconstructed test | `e45c36c8cc4d8d3e5e082cb48784acdcb0eeb69018cdf86fcd8d15709c2b2476` |

The original training and validation partitions contain respectively 2,263
and 354 redundant vehicle rows with identical frame ID and box coordinates.
The [pinned label reader](https://github.com/ultralytics/ultralytics/blob/v8.4.82/ultralytics/data/utils.py)
removes duplicate labels. Mirror this when scoring so that replay uses the
same number of ground-truth objects. Frame membership is unaffected.

**Alternatives.** Holding out frames independently could leak clips.
Stratification preserves the published class balance at 1/16 sampling.
The original training sampling method and seed are unknown. Without original
ID manifests, matching counts cannot certify historical membership. If a
manifest becomes available, compare exact sets and publish discrepancies
before changing the recipe.

## Training and selection

**Decision.** Follow the [training table](plan.md). Derive training
presence from surviving vehicle boxes after transforms. Use mean
binary cross-entropy with logits and positive weight
`min(100, negatives / positives)` when both labels occur, otherwise 1.
Use the pinned detection loss on batches containing boxes and a
graph-connected zero for a wholly negative detection batch. Keep negative
images in mixed batches and all evaluation. Fail on non-finite losses.

**Evidence.** Saved settings show square training, requested mixed
precision and the listed augmentations. Validation used the task metric
on EMA weights. The detector's unset validation confidence resolves to
0.001 in the pinned validator. The saved validation NMS IoU is 0.7.
Historical records cannot prove the exact winning epoch for every model.

**Proposed tie rule.** Keep the earliest strictly highest finite validation
score at full precision. Stop after 100 consecutive epochs without improvement
or 300 total. Save the selected FP32 EMA state with a one-based epoch.
Verify a replay with ties and an interrupted run. This prevents later tied
saves or stripped epoch fields from changing the selection. Report this
change from five-decimal detector validation returns and half-precision
checkpoint storage. Test scores and grid maxima never enter that decision.

## Offline Alliance environment

**Decision.** Resolve the complete Linux Python 3.12 wheel set on a compatible
staging host. Pin direct additions PyYAML 6.0.5 and ultralytics-thop 2.2.6.
Freeze transitive builds and hashes. Use the distribution wheel, a fresh
job-local environment and a single OpenCV provider. Record module versions,
import paths, CUDA build, driver, GPU and precision.

### Narval staging verification (T044)

On 2026-12-18 the staging check passed on Narval with StdEnv/2023,
GCC 12.3 and CPython 3.12.4 on Linux x86-64. The experiment checkout was
`3c1ba8b0ad14feebb1bd1adf11250fd993905000`. The default module Python
search path excluded manylinux tags. Even with a reachable PyPI index,
pip rejected the torch 2.6.0 wheel. The native index offered placeholder
OpenCV packages without the required 4.10.0.84 distribution.

Using the launcher's `PYTHONPATH=src` restored compatible manylinux tags.
The scripts scope this setting and `PIP_CONFIG_FILE=/dev/null` to their
own processes. Keep the module's original pip configuration for
`avail_wheels`. All eight direct pins resolved unchanged. The 48 binary
wheels matched PyPI's SHA-256 digests. The [Linux lock](../../deployment/alliance/expert_baselines.lock)
has SHA-256 `d30e85c1d5eb5a1356fc49b53b8f8cf35df5dd7431e7fcc5c445c9b458b1449b`.

A fresh scratch venv installed offline with hash checking and passed
`pip check`, exact version and import checks, NumPy interchange, OpenCV
PNG decoding and resizing, Polars and CPU NMS. Only opencv-python was
present. Torch 2.6.0 and torchvision 0.21.0 both reported CUDA 12.4 builds.
The staging check used one CPU thread and skipped bytecode compilation.
The separate CPU Slurm job was cancelled while queued. Compute-node
installation, the NVIDIA driver, CUDA NMS, AMP and GPU execution remain
unverified until the cluster checks. Use the [reproduction steps](quickstart.md#recreate-the-alliance-runtime-t044)
with a fresh venv and staged fonts.

Controlled evidence keys are relative to the original `ENV_ROOT`. Keep
the raw logs and host-specific access instructions in controlled storage.

| Evidence key | SHA-256 |
|---|---|
| `t044/modules.txt` | `876108c492c561d90dd194a8e5cb6fd78b112528f8753ce8d41f6f4dddf8e7cb` |
| `t044/wheels.sha256` | `aa0937cc660e11b85a68c6fd77e371c46970e6436a651e94d1564f5321b0bb32` |
| `t044/pypi-verification.txt` | `49b433654e6cac11af9110a58ccd2ce3a8751809d04e050a777201b4acaeca7c` |
| `t044/installed-staging.txt` | `ad4999d5af18e92012b91f74c09c295175a9fa4a56eb662bc3af6b2cb5dc2cab` |
| `t044/staging.log` | `e090b10e207a37661ce32f91c8cddb74f42a8dd00c6fec9c4bbd4da734a3f7b7` |

### AMP smoke test

These are engineering tolerances for the new Alliance runs. For each expert,
compare FP16 automatic mixed precision (AMP) with FP32 on the same GPU.
Restore identical starting weights, buffers, optimizer and RNG state for
each pass. Reuse the same transformed training batch. Compare raw logits
before thresholding or NMS and losses before gradient scaling.

| Quantity | Relative tolerance | Absolute tolerance |
|---|---:|---:|
| Raw logits and total training loss | 0.01 | 0.001 |
| Each loss component | 0.02 | 0.001 |

For each tensor, warn when any finite element satisfies
`abs(AMP - FP32) > atol + rtol * abs(FP32)`. Record the expert, affected
tensor, count, worst index, both values, absolute error, allowance and excess.
Continue validation, reload and subsequent experts. A run with only these
warnings passes the AMP check. Require matching shapes and finite outputs,
losses, unscaled gradients and updated parameters in both passes. Missing
gradients and skipped updates fail the check. CPU FP32 architecture parity
still requires the original tolerances.

### Narval archive preparation (T045)

The historical YOLO archive conversion on Narval reported 18,501 training
frames (8,032 vehicle-positive), 43,850 validation frames (20,457 positive)
and 33,268 test frames (13,449 positive). Each split matched the expected
positive and negative counts. The converter skipped 0, 2 and 9 metadata
files respectively and wrote three split TARs and an archive index.

The operator's CPU preparation transcript reports a passing dependency check,
runtime SHA-256 `0a84f42301d90173012974bd26a839cb4f4fcebb1754c2b5249a5699b4a2bd4f`
and 2m05.941s elapsed for `prepare --from-yolo`. The operator verified the
published inventory, all three manifest membership digests against the archive
index, and the referenced backbone and initial checkpoint files. The recorded
detection and presence backbone state digests agreed within each profile.

| Profile | Initial backbone state SHA-256 |
|---|---|
| Standard | `2ac3de6b9e084823679ad350b1535ea9ae923199dab740d5946d8ee3f0637e2f` |
| Compact | `86806f9966108c53f2bddb8de86b19eaad0e396dabe53e102dee69d2af98a8d2` |

Archive-based preparation is complete. T045's independent public-release
audit remains open. It uses numeric frame IDs for the remaining pool and
three splits. Comparing these with archive membership requires mapping the
archived filename stems to release IDs.

### Narval GPU smoke attempts (T046)

The first attempt exhausted its 256 MiB host-memory allocation during input
staging. The retry reached the FP32 versus FP16 AMP comparison using the
verified T044 runtime. Its largest raw-logit absolute error exceeded the
elementwise allowance by 0.00887820404022932. The emitted message omitted
the expert, tensor location and number of failing elements. That attempt used the
original hard threshold. After reviewing the failure, the researcher
approved reporting finite deviations as warnings.

On 2026-12-18 the operator reported a successful offline Narval run under
the revised rule. Slurm recorded `COMPLETED` with exit code `0:0` in 1m51s
with 16 GiB requested and 7,649,252 KiB peak batch RSS. The durable
`smoke/pass.json` reported `passed: true` and all four expert checks passed.
The run used only training and validation samples from the historical
archives. It passed image decoding, CUDA NMS, finite forward and backward
passes, validation, checkpoint reload and verified publication. Smoke
outputs are ineligible for model selection.

The training batch produced these finite FP16 AMP deviations from FP32.
Standard presence had no warnings. Counts refer to tensor elements.

| Expert | Tensor | Outside tolerance | Largest excess |
|---|---|---:|---:|
| Standard detection | Box logits | 47 / 262,144 | 0.008878 |
| Compact detection | Box logits | 16,785 / 102,400 | 0.085036 |
| Compact detection | Class logits | 13 / 1,600 | 0.029250 |
| Compact presence | Presence logits | 1 / 16 | 0.000666 |

The run used Python 3.12.4, CUDA 12.4 and the verified T044 build.
The controlled `smoke/environment.json` records the GPU, driver, module
locations and precision. Each expert's `checks.json` retains warning details.
The pass record links all four experts to the same training and validation
manifests and each pair to its shared start.

| Evidence | SHA-256 |
|---|---|
| Pass record (`record_sha256`) | `2f0da0c8eb3d62912bd8fbc7ab6c62ddad1f53a52622fbb6e51ffbf8edd640fc` |
| Hardware and environment file | `70b08e8a5f45a2412f2e67787d10d5f0a55ef99efd981a82bb033afb92fa803d` |
| Code | `41c75f101e251a709d8e55ad9d07c7fda8e6c955bb62fe5392f949a50e1ca423` |
| Configuration | `1cdcc18efad762675ff7055aa8485ff3649be404257773958a9a212ee84310b6` |
| Runtime build | `0a84f42301d90173012974bd26a839cb4f4fcebb1754c2b5249a5699b4a2bd4f` |

### Training AMP recovery (T047)

All four initial Narval training jobs passed staging, then stopped during
gradient clipping with a non-finite norm. None produced a selected checkpoint.
The smoke run uses an initial AMP loss scale of 128, while training uses
PyTorch's default of 65,536. Overflow at the higher scale is consistent with
the failure. The logs did not capture the gradients or the affected batch.

The historical trainer inherited Ultralytics' optimizer step. During AMP
training, clipping allows GradScaler to use the non-finite gradient flag
recorded by unscaling, skip the affected optimizer update and lower the loss
scale. The reimplementation now follows that behavior and keeps strict
gradient clipping for FP32 training. The one-batch smoke test still requires a
successful optimizer step. A fresh smoke run is required for the changed code
hash before training can resume.

After the revised smoke run passed, four independent training jobs completed
on Narval. The controlled archives `detection-results.tar` and
`presence-results.tar` retain the complete starting models, job records,
validation histories, epoch snapshots and selected EMA checkpoints. See the
[four-expert verification](#four-expert-selection-freeze-t048) for the epoch
totals, scheduler outcomes and selection evidence.

### Presence checkpoint verification (T048, partial)

On 2026-12-19, replaying all 533 saved epoch records with the training
code reproduced both selections exactly. The metric is validation balanced
accuracy at a probability threshold of 0.5. The earliest full-precision
maximum wins. Replay used recorded scores without rerunning inference.

| Expert | Selected epoch | Epochs trained | Validation BA | Stop reason | Slurm elapsed |
|---|---:|---:|---:|---|---|
| Standard presence | 133 | 233 | 0.9442520886103746 | 100 epochs without improvement | 07:17:28 |
| Compact presence | 238 | 300 | 0.9166751720368229 | Epoch budget | 07:37:47 |

Both successful retries have matching running and stopped attempt records
and Slurm outcomes of `COMPLETED` with exit code `0:0`. Each epoch covered
43,850 validation frames. The history digests and links, smoke inputs, run
configuration and recorded initial backbone hashes matched the prepared
evidence. Both selected FP32 EMA checkpoints matched their winning epoch
snapshots and loaded strictly into fresh CPU models.

| Expert | Selected checkpoint SHA-256 |
|---|---|
| Standard presence | `3efd0fd03966c05176ae84b066a709811bef061595f2c2751439aa76ca9628cf` |
| Compact presence | `845ef61e98bc0a96eede62233bf1a9998f51e5557512ec41df9d4c9991b97711` |

The controlled archive `presence-results.tar` has recorded SHA-256
`41a8dacbb2eb5cb7e46faecf78b55643f511c6d262828483b152e063c6309521`.
Each `runs/<expert>/selection.json` references its run and checkpoint.
T048 remains open for detection replay, cross-task verification of observed
starts and the four-selection freeze before held-out evaluation.

### Four-expert selection freeze (T048)

All four training retries completed with Slurm exit code `0:0`. Each original
attempt had an incomplete attempt record and exit code `1:0`. The retry
records reconcile with the scheduler and the epoch histories. The table gives
validation mAP50–95 for detection and balanced accuracy at 0.5 for presence.

| Expert | Selected epoch | Epochs trained | Validation score | Stop reason | Elapsed |
|---|---:|---:|---:|---|---|
| Standard detection | 178 | 278 | 0.6422039279441168 | Patience (100 epochs) | 10:59:26 |
| Standard presence | 133 | 233 | 0.9442520886103746 | Patience (100 epochs) | 07:17:28 |
| Compact detection | 263 | 300 | 0.4239674724539003 | Epoch budget | 10:37:01 |
| Compact presence | 238 | 300 | 0.9166751720368229 | Epoch budget | 07:37:47 |

Validation-only replay verified all 1,111 epoch records, including history
links, run identity, protocol and coverage of 43,850 frames per epoch. Each
selected checkpoint passed its SHA-256 check, loaded strictly on CPU and
matched the EMA state in its winning snapshot. Within both profiles, the
two training runs recorded the same initial backbone digest as the prepared
start. These checks used the archived training evidence.

| Detection expert | Selected checkpoint SHA-256 |
|---|---|
| Standard | `52b80de3096b6991f5d5ae634a0eea07e26eeb809c0df5e57f8e8eac9e6c4381` |
| Compact | `cffc356548fb1c75f394a8b78f8a76938a3569176b19c40588882c1bada5a7fa` |

The controlled `frozen.json` binds all four selection file hashes. Its file
SHA-256 is `167e4217361daee84978a17c53923f0ff486089076617789713ef9fab25d6fcb`.
The full `detection-results.tar` archive was verified after transfer against
the Narval SHA-256 of `01f888e0ac8721f599ffdecb1bb17a490e983e9e22acb95ed593b67e48a8e365`.
