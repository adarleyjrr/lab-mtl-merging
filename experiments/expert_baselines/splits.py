"""LTDv2 (Parola et al., CC BY-NC 4.0) conversion and independent readback."""

import hashlib
import json
import math
import random
import sys
from pathlib import PurePosixPath
from zipfile import ZipFile

import numpy as np

from .records import digest, encode, versioned


def identifier(value):
    if type(value) is int and value >= 0:
        return str(value)
    if (
        isinstance(value, str)
        and value.isascii()
        and value.isdecimal()
        and str(int(value)) == value
    ):
        return value
    raise ValueError("invalid integer identifier")


def effective(boxes, w, h):
    rows = np.asarray(
        [
            [(x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h]
            for x, y, bw, bh in boxes
        ],
        np.float32,
    ).reshape(-1, 4)
    if len(rows) > 1:
        _, indices = np.unique(rows, axis=0, return_index=True)
        if len(indices) < len(rows):
            rows = rows[indices]
    if (rows[:, 2:] <= 0).any():
        raise ValueError("degenerate normalized box")
    return rows.tolist()


def join(data, partition_name, revision):
    if partition_name not in ("train", "validation"):
        raise ValueError("unlabeled partition")
    frames = {}
    names = set()
    for image in data["images"]:
        fid = identifier(image["id"])
        name = image["file_name"]
        path = PurePosixPath(name)
        w, h = image["width"], image["height"]
        if (
            fid in frames
            or name in names
            or path.is_absolute()
            or ".." in path.parts
            or len(path.parts) < 2
            or str(path) != name
            or "\\" in name
            or type(w) is not int
            or type(h) is not int
            or min(w, h) <= 0
        ):
            raise ValueError("invalid or duplicate source frame")
        names.add(name)
        frames[fid] = {
            "schema": 1,
            "revision": revision,
            "frame_id": fid,
            "filename": name,
            "clip": str(path.parent),
            "partition": partition_name,
            "width": w,
            "height": h,
            "annotation_count": 0,
            "boxes": [],
        }
    seen = set()
    for annotation in data["annotations"]:
        fid = identifier(annotation["image_id"])
        aid = identifier(annotation["id"])
        if fid not in frames or aid in seen:
            raise ValueError("unknown frame or duplicate annotation")
        seen.add(aid)
        frame = frames[fid]
        box = annotation["bbox"]
        x, y, w, h = box
        if (
            not all(type(v) in (float, int) and math.isfinite(v) for v in box)
            or min(x, y) < 0
            or min(w, h) <= 0
            or x + w > frame["width"]
            or y + h > frame["height"]
        ):
            raise ValueError(f"invalid source box for {fid}")
        frame["annotation_count"] += 1
        if identifier(annotation["category_id"]) == "4":
            frame["boxes"].append(box)
    eligible = []
    for frame in frames.values():
        if frame["annotation_count"]:
            frame["labels"] = effective(frame["boxes"], frame["width"], frame["height"])
            frame["presence"] = bool(frame["labels"])
            eligible.append(frame)
    return eligible


def partition(train, validation, recipe):
    if sys.version_info[:2] != (3, 12) or sys.implementation.name != "cpython":
        raise RuntimeError("split reconstruction requires CPython 3.12")
    clips = sorted({f["clip"] for f in train})
    if len(clips) != recipe["clips"]:
        raise ValueError(f"source clip count {len(clips)}")
    held = set(
        random.Random(recipe["clip_seed"]).sample(
            clips, len(clips) // recipe["clip_divisor"]
        )
    )
    pool = [f for f in train if f["clip"] not in held]
    test = [f for f in train if f["clip"] in held]
    rng = random.Random(recipe["sample_seed"])
    selected = set()
    for positive in (True, False):
        ids = sorted(int(f["frame_id"]) for f in pool if f["presence"] == positive)
        selected.update(rng.sample(ids, len(ids) // recipe["sample_divisor"]))
    roles = {
        "train": [f for f in pool if int(f["frame_id"]) in selected],
        "validation": validation,
        "test": test,
        "pool": pool,
    }
    return {
        role: sorted(frames, key=lambda f: int(f["frame_id"]))
        for role, frames in roles.items()
    }


def summary(frames):
    ids = sorted(int(identifier(f["frame_id"])) for f in frames)
    positives = sum(f["presence"] for f in frames)
    fingerprint = hashlib.sha256(
        "".join(f"{i}\n" for i in ids).encode("ascii")
    ).hexdigest()
    return [len(ids), positives, len(ids) - positives, fingerprint]


def audit(roles, expected):
    ids = set()
    clips = set()
    for role in ("train", "validation", "test", "pool"):
        frames = roles[role]
        members = {f["frame_id"] for f in frames}
        parents = {f["clip"] for f in frames}
        if len(members) != len(frames):
            raise ValueError("duplicate frame")
        if role == "pool":
            if not {f["frame_id"] for f in roles["train"]} <= members:
                raise ValueError("sample outside pool")
            for other in ("test", "validation"):
                if any(
                    f["frame_id"] in members or f["clip"] in parents
                    for f in roles[other]
                ):
                    raise ValueError("pool overlap")
        elif ids & members or clips & parents:
            raise ValueError("split overlap")
        ids.update(members)
        clips.update(parents)
        actual = summary(frames)
        if actual != expected[role]:
            raise ValueError(f"{role} reconstruction mismatch: {actual}")


def package(store, archive, role, frames, cfg):
    import cv2

    prefix = f"splits/{role}"
    for frame in frames:
        name = frame["filename"]
        matches = [n for n in (name, "frames/" + name) if n in archive.NameToInfo]
        if len(matches) != 1:
            raise ValueError("missing or ambiguous archive member")
        raw = archive.read(matches[0])
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (frame["height"], frame["width"]):
            raise ValueError("invalid release image")
        fid = frame["frame_id"]
        image_key = f"{prefix}/images/{fid}{PurePosixPath(name).suffix}"
        label_key = f"{prefix}/labels/{fid}.txt"
        with store.writer(image_key) as out:
            out.write(raw)
        with store.writer(label_key) as out:
            for row in frame["labels"]:
                out.write(("0 " + " ".join(map(str, row)) + "\n").encode())
        frame["image"] = store.ref(image_key)
        frame["label"] = store.ref(label_key)
    count, pos, neg, membership = summary(frames)
    return store.write(
        f"{prefix}/manifest.json",
        {
            "role": role,
            "recipe": cfg["split"],
            "source": cfg["source"],
            "frames": frames,
            "membership": membership,
            "count": count,
            "clips": len({f["clip"] for f in frames}),
            "positive": pos,
            "negative": neg,
            "historical_membership": "unverified",
            "removed": sum(len(f["boxes"]) - len(f["labels"]) for f in frames),
            "source_digest": digest([f["boxes"] for f in frames]),
            "label_digest": digest([f["labels"] for f in frames]),
        },
    )


def verify_package(store, ref, role):
    store.verify(ref, f"splits/{role}/manifest.json")
    manifest = store.read(ref)
    frames = manifest["frames"]
    if manifest["role"] != role or not frames:
        raise ValueError("invalid split role")
    if "archive" in manifest:
        from .yolo_archive import verify_frames

        verify_frames(store, role, manifest)
        return frames
    for frame in frames:
        fid = identifier(versioned(frame)["frame_id"])
        prefix = f"splits/{role}"
        suffix = PurePosixPath(frame["filename"]).suffix
        store.verify(frame["image"], f"{prefix}/images/{fid}{suffix}")
        label = store.verify(frame["label"], f"{prefix}/labels/{fid}.txt")
        labels = []
        for line in label.read_text().splitlines():
            cls, *coords = line.split()
            if cls != "0" or len(coords) != 4:
                raise ValueError("malformed label")
            labels.append(np.asarray(coords, np.float32).tolist())
        if (
            labels != frame["labels"]
            or bool(labels) != frame["presence"]
            or labels != effective(frame["boxes"], frame["width"], frame["height"])
        ):
            raise ValueError("effective labels changed")
    if (
        manifest["source_digest"] != digest([f["boxes"] for f in frames])
        or manifest["label_digest"] != digest([f["labels"] for f in frames])
        or summary(frames)
        != [manifest[k] for k in ("count", "positive", "negative", "membership")]
    ):
        raise ValueError("split digest mismatch")
    return frames


def inputs(inventory, expert):
    kind = expert.split("_")[0]
    return {
        "start": inventory["starts"][kind],
        **{k: inventory["splits"][k] for k in ("train", "validation")},
    }


def prepare(store, cfg):
    from .models import starts

    if store.path("inventory.json").exists():
        raise FileExistsError("already prepared")
    source = cfg["source"]
    files = {
        name: store.verify({"key": f"inputs/ltdv2/data/{name}", "sha256": value})
        for name, value in source["files"].items()
    }

    def read(name, role):
        with files[name].open() as stream:
            return join(json.load(stream), role, source["revision"])

    roles = partition(
        read("Train.json", "train"), read("Valid.json", "validation"), cfg["split"]
    )
    audit(roles, cfg["split"]["expected"])
    store.fresh("splits")
    exported = {}
    with ZipFile(files["frames.zip"]) as archive:
        if len(archive.infolist()) != len(archive.NameToInfo):
            raise ValueError("duplicate archive entries")
        for role in ("train", "validation", "test"):
            exported[role] = package(store, archive, role, roles[role], cfg)
    with store.writer("splits/pool.jsonl") as f:
        for frame in roles["pool"]:
            f.write(
                encode(
                    {k: frame[k] for k in ("schema", "frame_id", "clip", "presence")}
                )
                + b"\n"
            )
    pool = store.ref("splits/pool.jsonl")
    reloaded = {
        role: verify_package(store, ref, role) for role, ref in exported.items()
    }
    with store.verify(pool).open() as stream:
        reloaded["pool"] = [versioned(json.loads(line)) for line in stream]
    audit(reloaded, cfg["split"]["expected"])
    pairs = {p: starts.create(store, cfg, p) for p in ("standard", "compact")}
    store.write(
        "inventory.json",
        {
            "splits": exported,
            "pool": pool,
            "starts": pairs,
            "configuration": digest(cfg),
        },
    )
