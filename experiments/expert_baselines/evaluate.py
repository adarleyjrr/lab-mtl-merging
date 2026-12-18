"""Reproduce pinned validation loader geometry without constructing a model."""

import math

import numpy as np


def layout(frames, size, limit, rectangular):
    ratios = np.array([f["height"] / f["width"] for f in frames])
    order = ratios.argsort() if rectangular else np.arange(len(frames))
    for batch, start in enumerate(range(0, len(order), limit)):
        indices = order[start : start + limit]
        h = w = size
        if rectangular:
            ar = ratios[indices]
            h, w = [
                32 * math.ceil(x * size / 32 + 0.5)
                for x in (min(1, max(ar)), min(1, 1 / min(ar)))
            ]
        for row, index in enumerate(indices):
            frame = frames[index]
            oh, ow = frame["height"], frame["width"]
            scale = size / max(oh, ow)
            rh, rw = [min(size, math.ceil(d * scale)) for d in (oh, ow)]
            left, top = (w - rw) // 2, (h - rh) // 2
            yield (
                frame,
                {
                    "batch": batch,
                    "row": row,
                    "original": [oh, ow],
                    "resized": [rh, rw],
                    "padded": [h, w],
                    "gains": [rw / ow, rh / oh],
                    "pad": [left, top, w - rw - left, h - rh - top],
                },
            )


def pixels(image, geo):
    import cv2

    if image is None or list(image.shape[:2]) != geo["original"]:
        raise ValueError("invalid image dimensions")
    image = cv2.resize(
        image, tuple(geo["resized"][::-1]), interpolation=cv2.INTER_LINEAR
    )
    lft, top, right, bottom = geo["pad"]
    padded = cv2.copyMakeBorder(
        image, top, bottom, lft, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return (
        np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)
        / 255
    )


def corners(boxes):
    center = boxes[:, :2]
    half = boxes[:, 2:] / 2
    return np.concatenate([center - half, center + half], 1)


def targets(frame, geo):
    # Preserve Format's FP32 XYXY -> normalized XYWH -> validator round trip.
    boxes = corners(np.asarray(frame["labels"], np.float32).reshape(-1, 4))
    boxes *= geo["resized"][::-1] * 2
    boxes += geo["pad"][:2] * 2
    extent = boxes[:, 2:] - boxes[:, :2]
    center = (boxes[:, 2:] + boxes[:, :2]) / 2
    size = np.array(geo["padded"][::-1] * 2, np.float32)
    normalized = np.concatenate([center, extent], 1) / size
    return corners(normalized) * size
