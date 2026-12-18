# Inference and scoring contract

## Geometry

Use the pinned validation dataset path with no augmentation. Decode three
channels with OpenCV. Resize the long side to the profile size with linear
interpolation, rounding the short side up. Center letterbox with fill 114
and no further upscaling. Convert BGR to RGB, CHW and divide by 255.
Record the [actual transform](../data-model.md#prediction-rows) for every
frame. Apply it to labels and match in padded input coordinates without
clipping predictions. Use inverse mapping for visualization only.

| Purpose | Geometry | Batch limit | Scoring |
|---|---|---:|---|
| Epoch selection | Rectangular for both tasks | 32 | Detector >0.001, NMS 0.7 or classifier BA at 0.5 |
| Matched test | Square 256 or 160 | Detection 16, presence 1 | Test rules below |
| Standard detector paper comparison | Rectangular, nominal 256 | 16 | Same test rules |

Rectangular mode sorts by height/width and batches in loader order. For an
all-landscape batch use shape factors (maximum ratio, 1), for all-portrait
(1, reciprocal minimum ratio), otherwise (1, 1). Each dimension is
`32 * ceil(factor * size / 32 + 0.5)`. A uniform 288×384 batch at nominal
256 yields 192×256 pixels padded to 224×288 rectangular or 256×256 square.
Test odd padding, mixed aspects, last partial batches and label round-trips.
Compare pixels and transformed labels with the pinned loader. Record test
inference in FP32 and keep the paper comparison separate from profile deltas.

## Test rules

The CPU scorer takes [saved candidates](../data-model.md#prediction-rows)
and frozen labels. It requires neither a checkpoint nor image inference.

1. Retain FP32 class scores **strictly greater than 0.2** in FP32 before AP. Apply
   descending-score single-class NMS once, suppressing IoU >0.3. Cap at
   300 per frame. Use input order for equal-score NMS ties.
2. For each frame and IoU 0.50 through 0.95 by 0.05, use the pinned
   [native matching order](https://github.com/ultralytics/ultralytics/blob/v8.4.82/ultralytics/engine/validator.py).
   Sort eligible label/prediction pairs by descending IoU (inclusive cutoff).
   Take first occurrences by prediction index, then by label index, using
   NumPy unique-index order without re-sorting by IoU. No reassignment.
3. Pool frames in recorded order. Rank by descending confidence with the
   pinned NumPy `argsort(-conf)`. Accumulate precision and recall against
   **all** vehicle labels. Use the [pinned AP routine](https://github.com/ultralytics/ultralytics/blob/v8.4.82/ultralytics/utils/metrics.py)
   with the precision envelope, a drop to zero at final recall, linear
   interpolation at 101 recall points and trapezoidal integration. Average
   the ten APs. With labels but no hits, AP is zero. Without labels, AP is
   undefined.
4. Predict presence when FP32 probability **exceeds** the FP32 threshold.
   BA is half the sum of sensitivity and specificity. Report BA at 0.5
   and ROC-AUC from continuous probabilities (half credit for ties).
   Separately report test BA at 0.3, 0.4, 0.5, 0.6 and 0.7, the maximum and
   smallest maximizing threshold. This is post-hoc only. With either class
   absent, return null and explain why BA and AUC are undefined.

## Required public fixtures

Use synthetic frames. Compare exact decisions and counts, with ≤1e-6
absolute error per metric. Cross-check the detector cases against pinned
native routines independently of the common scorer.

| Case | Expected outcome |
|---|---|
| One vehicle, exact boxes at 0.9 and 0.8 | One retained TP, precision 1, mAP 0.995 |
| Two labeled frames, one exact hit and one empty row | Recall 0.5, mAP 0.495 |
| Higher-scored false alarm on a negative frame before one exact hit | Precision 0.5, mAP 0.4975 |
| Only exact hit scores 0.2, then repeat at 0.201 | mAP 0 then 0.995 |
| One prediction with IoU 0.625 | Three passing cutoffs, mAP 0.2985 |
| Matching only, label-by-prediction IoUs `[[0.9,0.8],[0.1,0.7]]` at 0.5 | First TP, second FP |
| Positive probabilities 0.35/0.8, negative 0.25/0.1 | BA 0.75 at 0.5, grid maximum 1 at 0.3, AUC 1 |
| Raise 0.25 to 0.32 above | Grid maximum 0.75, an unrestricted search could reach 1 |
| Positive and negative both 0.5 | Both negative at 0.5, BA 0.5, AUC 0.5 |

Also check NMS overlaps on both sides of 0.3, equal scores, the cap,
absent classes and rejection of duplicate, missing or foreign IDs.
