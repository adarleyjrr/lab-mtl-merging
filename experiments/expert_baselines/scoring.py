"""Model-free, ordered CPU replay of saved FP32 predictions."""

import json
import math

import numpy as np

from .records import digest, selectable, versioned


def number(value, probability=False):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or abs(value) > float(np.finfo(np.float32).max)
        or (probability and not 0 <= value <= 1)
    ):
        raise ValueError("invalid FP32 value")
    return np.float32(value)


def rows(lines, plan, task):
    seen = set()
    field = {"detection": "detections", "presence": "presence"}[task]
    for line, (frame, geometry) in zip(lines, plan, strict=True):
        obj = versioned(json.loads(line))
        fid = obj.pop("frame_id")
        if not isinstance(fid, str) or fid in seen or frame["frame_id"] != fid:
            raise ValueError("frame order or coverage mismatch")
        seen.add(fid)
        if field not in obj:
            raise ValueError("missing payload")
        payload = obj.pop(field)
        if obj != {"schema": 1, **geometry}:
            raise ValueError("unexpected fields or geometry")
        if task == "presence":
            yield frame, geometry, number(payload, True)
            continue
        if not isinstance(payload, list):
            raise TypeError("expected detection list")
        candidates = []
        for box in payload:
            if (
                not isinstance(box, dict)
                or box.keys() != {"class", "probability", "xyxy"}
                or type(box["class"]) is not int
                or box["class"] != 0
                or not isinstance(box["xyxy"], list)
            ):
                raise ValueError("invalid detection")
            x, y, r, b = map(number, box["xyxy"])
            if x >= r or y >= b:
                raise ValueError("invalid XYXY")
            candidates.append([number(box["probability"], True), x, y, r, b])
        yield frame, geometry, candidates


IOU = np.linspace(0.5, 0.95, 10, dtype=np.float32)


def overlaps(a, b, eps=0.0):
    lo = np.maximum(a[:, None, :2], b[:, :2])
    hi = np.minimum(a[:, None, 2:], b[:, 2:])
    inter = np.maximum(0, hi - lo).prod(2)
    area_a = (a[:, 2:] - a[:, :2]).prod(1)
    area_b = (b[:, 2:] - b[:, :2]).prod(1)
    return inter / (area_a[:, None] + area_b - inter + eps)


def match(iou):
    """Ultralytics 8.4.82 BaseValidator unique-index order (AGPL-3.0)."""
    hits = np.zeros((iou.shape[1], 10), bool)
    for j, threshold in enumerate(IOU):
        labels, preds = np.where(iou >= threshold)
        order = iou[labels, preds].argsort()[::-1]
        first = order[np.unique(preds[order], return_index=True)[1]]
        chosen = first[np.unique(labels[first], return_index=True)[1]]
        hits[preds[chosen], j] = True
    return hits


def integrate(recall, precision):
    if not precision.any():
        return 0.0
    x = np.r_[0.0, recall, recall[-1], 1.0]
    y = np.r_[1.0, precision, 0.0, 0.0]
    envelope = np.maximum.accumulate(y[::-1])[::-1]
    grid = np.linspace(0, 1, 101)
    return float(np.trapz(np.interp(grid, x, envelope), grid))


class Detection:
    def __init__(self, protocol):
        self.protocol = protocol
        self.total = 0
        self.scores = []
        self.hits = []

    def add(self, labels, candidates):
        arr = np.asarray(candidates, np.float32).reshape(-1, 5)
        scores, boxes = arr[:, 0], arr[:, 1:]
        eligible = np.flatnonzero(scores > np.float32(self.protocol["confidence"]))
        order = eligible[np.argsort(-scores[eligible], kind="stable")]
        keep = []
        while len(order) and len(keep) < self.protocol["cap"]:
            i = order[0]
            keep.append(int(i))
            rest = order[1:]
            order = rest[
                overlaps(boxes[i : i + 1], boxes[rest])[0]
                <= np.float32(self.protocol["nms"])
            ]
        target = np.asarray(labels, np.float32).reshape(-1, 4)
        self.total += len(target)
        hits = match(overlaps(target, boxes[keep], 1e-7))
        self.scores.append(scores[keep])
        self.hits.append(hits)
        return keep, hits

    def result(self) -> dict:
        result = {
            "iou": IOU.tolist(),
            "labels": self.total,
            "confidence": self.protocol["confidence"],
            "nms": self.protocol["nms"],
            "cap": self.protocol["cap"],
        }
        if not self.total:
            return dict(result, map=None, ap=[None] * 10, reason="no vehicle labels")
        scores = np.concatenate(self.scores)
        tp = np.concatenate(self.hits)[np.argsort(-scores)].cumsum(0)
        ap = [
            integrate(col / self.total, col / np.arange(1, len(col) + 1))
            for col in tp.T
        ]
        hits = int(tp[-1, 0]) if len(tp) else 0
        return dict(
            result,
            ap=ap,
            map=float(np.mean(ap)),
            precision=hits / max(1, len(tp)),
            recall=hits / self.total,
            tp=hits,
            fp=len(tp) - hits,
            fn=self.total - hits,
        )


def presence(labels, scores, protocol) -> dict:
    truth = np.asarray(labels, bool)
    probs = np.asarray(scores, np.float32)
    positives = probs[truth]
    negatives = np.sort(probs[~truth])
    p, n = len(positives), len(negatives)
    grid = protocol.get("grid", [protocol["threshold"]])
    counts = []
    values = []
    for t in grid:
        tp = int((positives > np.float32(t)).sum())
        fp = int((negatives > np.float32(t)).sum())
        counts.append([tp, fp, n - fp, p - tp])
        values.append((tp / p + (n - fp) / n) / 2 if p and n else None)
    result = {
        "thresholds": grid,
        "counts": counts,
        "ba": values,
        "fixed": values[grid.index(protocol["threshold"])],
    }
    if not p or not n:
        return dict(
            result,
            reason="positive or negative class absent",
            auc=None,
            maximum=None,
            winning_threshold=None,
        )
    ranks = np.searchsorted(negatives, positives, "left") + np.searchsorted(
        negatives, positives, "right"
    )
    best = max(values)
    return dict(
        result,
        auc=float(ranks.mean() / (2 * n)),
        maximum=best,
        winning_threshold=grid[values.index(best)],
    )


def score(store, cfg, out):
    from .evaluate import layout, targets

    split_ref = store.ref("splits/test/manifest.json")
    split = store.read(split_ref)
    frames = split["frames"]
    labels = digest([frame["labels"] for frame in frames])
    if not frames or split["role"] != "test" or labels != split["label_digest"]:
        raise ValueError("test labels mismatch")
    for expert in cfg["experts"]:
        profile, task = expert.split("_")
        size = 256 if profile == "standard" else 160
        passes = ["matched"]
        if expert == cfg["paper"]["expert"]:
            passes.append("paper")
        for name in passes:
            protocol = cfg[name]
            geometry = protocol["geometry"]
            prefix = f"exports/{expert}/{geometry}"
            ref = store.ref(f"{prefix}/manifest.json")
            export = store.read(ref)
            if (
                export["expert"] != expert
                or export["split"] != split_ref
                or export["protocol"] != digest(protocol)
                or any(export[k] != digest(cfg[k]) for k in ("geometry", "scoring"))
            ):
                raise ValueError("incompatible export")
            store.verify(export["selection"], f"runs/{expert}/selection.json")
            selection = store.read(export["selection"])
            selectable(selection, expert)
            store.verify(selection["run"], f"runs/{expert}/run.json")
            run = store.read(selection["run"])
            if (
                run["expert"] != expert
                or selection["run_id"] != run["run_id"]
                or run["start"]["key"] != f"starts/{profile}/pair.json"
                or run["stop"] != selection["stop"]
                or not selection["checkpoint"]
            ):
                raise ValueError("incompatible selection")
            path = store.verify(export["predictions"], f"{prefix}/predictions.jsonl")
            plan = layout(
                frames, size, protocol.get("batch", protocol.get(task)), name == "paper"
            )
            detector = Detection(cfg["scoring"])
            truth = []
            values = []
            with path.open() as stream:
                for frame, geo, payload in rows(stream, plan, task):
                    if task == "detection":
                        detector.add(targets(frame, geo), payload)
                    else:
                        truth.append(bool(frame["labels"]))
                        values.append(payload)
            metrics = (
                detector.result()
                if task == "detection"
                else presence(truth, values, cfg["scoring"])
            )
            store.write(
                f"{out}/{expert}_{geometry}.json",
                {
                    "export": ref,
                    "split": split_ref,
                    "label_digest": labels,
                    "scoring": cfg["scoring"],
                    "coverage": len(frames),
                    "metrics": metrics,
                },
            )
