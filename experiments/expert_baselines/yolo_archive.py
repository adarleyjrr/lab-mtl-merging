"""Import a prepared single-class LTDv2 archive without resampling its splits."""

import argparse
import hashlib
import io
import math
import os
import re
import shutil
import tarfile
from contextlib import ExitStack
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from .records import Store, digest, sha, versioned

TRAIN_ROOT = "ltdv2_vehicle_6p25_yolo_train_val"
TEST_ROOT = "ltdv2_vehicle_full_yolo_test"
ROOTS = {
    (TRAIN_ROOT, "train"): "train",
    (TRAIN_ROOT, "val"): "validation",
    (TEST_ROOT, "test"): "test",
}
FRAME = re.compile(r"(frames_[0-9]{8}_clip_[0-9]+_[0-9]+)_image_[0-9]+")
RECIPE = "yolo-archive-v1"


def label_rows(raw):
    rows = []
    for line in raw.decode("ascii").splitlines():
        if not line.strip():
            continue
        cls, x, y, w, h = map(float, line.split())
        if (
            cls != 0
            or not all(math.isfinite(v) for v in (x, y, w, h))
            or not (0 < w <= 1 and 0 < h <= 1)
            or min(x - w / 2, y - h / 2, 1 - x - w / 2, 1 - y - h / 2) < -1e-6
        ):
            raise ValueError("invalid single-class YOLO box")
        rows.append([x, y, w, h])
    return rows


def member_data(tar, member):
    stream = tar.extractfile(member)
    if stream is None:
        raise ValueError("unreadable archive member")
    with stream:
        return stream.read()


def parse_member(member):
    path = PurePosixPath(member.name)
    if path.is_absolute() or ".." in path.parts or "\\" in member.name:
        raise ValueError("unsafe archive path")
    if member.isdir():
        return None
    if not member.isfile():
        raise ValueError("expected regular files only")
    if (
        path.name in (".DS_Store", "labels.cache")
        or path.name.startswith("._")
        or str(path) in (TRAIN_ROOT + ".yaml", TEST_ROOT + ".yaml")
    ):
        return None
    if len(path.parts) != 4:
        raise ValueError("unexpected archive layout")
    root, split, kind, name = path.parts
    role = ROOTS.get((root, split))
    match = FRAME.fullmatch(path.stem)
    suffixes = {"images": {".jpg", ".jpeg", ".png"}, "labels": {".txt"}}
    if not role or not match or path.suffix.lower() not in suffixes.get(kind, set()):
        raise ValueError(f"unexpected dataset member: {name}")
    return role, kind, path.stem, match[1], name


def convert(source, store):
    """Stream regular data members into new TARs. Never extract input paths."""
    target = store.path("archives")
    if target.exists():
        raise FileExistsError("archives already exist")
    seen = {role: {} for role in ROOTS.values()}
    clips = {}
    positives = dict.fromkeys(seen, 0)
    ignored = dict.fromkeys(seen, 0)
    with TemporaryDirectory(dir=store.root) as tmp:
        pending = Store(Path(tmp))
        directory = pending.fresh("archives")
        with ExitStack() as stack:
            outputs = {
                role: stack.enter_context(tarfile.open(directory / f"{role}.tar", "w"))
                for role in seen
            }
            with tarfile.open(source, "r|*") as archive:
                for member in archive:
                    parsed = parse_member(member)
                    if parsed is None:
                        parts = PurePosixPath(member.name).parts
                        if (
                            member.isfile()
                            and len(parts) >= 2
                            and (parts[0], parts[1]) in ROOTS
                        ):
                            ignored[ROOTS[parts[0], parts[1]]] += 1
                        continue
                    role, kind, stem, clip, name = parsed
                    if clips.setdefault(clip, role) != role:
                        raise ValueError(f"clip overlap: {clip}")
                    kinds = seen[role].setdefault(stem, set())
                    if kind in kinds:
                        raise ValueError(f"duplicate {kind} for {stem}")
                    kinds.add(kind)
                    raw = member_data(archive, member)
                    if kind == "labels":
                        try:
                            positives[role] += int(bool(label_rows(raw)))
                        except ValueError as exc:
                            raise ValueError(f"{role}: invalid label {name}") from exc
                    elif not raw:
                        raise ValueError("empty image")
                    info = tarfile.TarInfo(f"splits/{role}/{kind}/{name}")
                    info.size = len(raw)
                    outputs[role].addfile(info, io.BytesIO(raw))
        roles = {}
        for role, entries in seen.items():
            if not entries or any(
                kinds != {"images", "labels"} for kinds in entries.values()
            ):
                raise ValueError(f"{role}: missing image or label")
            roles[role] = {
                "archive": pending.ref(f"archives/{role}.tar"),
                "count": len(entries),
                "ignored_metadata": ignored[role],
                "positive": positives[role],
                "negative": len(entries) - positives[role],
                "membership": membership(entries),
            }
        pending.write(
            "archives/index.json",
            {"recipe": RECIPE, "source_sha256": sha(source), "roles": roles},
        )
        directory.rename(target)
    return roles


def membership(stems):
    return hashlib.sha256(
        "".join(f"{stem}\n" for stem in sorted(stems)).encode("ascii")
    ).hexdigest()


def read_labels(raw):
    import numpy as np

    rows = np.asarray(label_rows(raw), dtype=np.float32).reshape(-1, 4)
    _, indices = np.unique(rows, axis=0, return_index=True)
    effective = rows[indices] if len(indices) < len(rows) else rows
    return rows.tolist(), effective.tolist()


def inspect_split(store, role, ref):
    import cv2
    import numpy as np

    frames = {}
    path = store.verify(ref, f"archives/{role}.tar")
    with tarfile.open(path, "r|") as archive:
        for member in archive:
            key = PurePosixPath(member.name)
            kind = key.parent.name
            stem = key.stem
            match = FRAME.fullmatch(stem)
            if (
                not member.isfile()
                or not match
                or kind not in ("images", "labels")
                or member.name != f"splits/{role}/{kind}/{key.name}"
            ):
                raise ValueError("invalid split member")
            frame = frames.setdefault(
                stem, {"schema": 1, "frame_id": stem, "clip": match[1]}
            )
            raw = member_data(archive, member)
            field = "image" if kind == "images" else "label"
            if field in frame:
                raise ValueError("duplicate split member")
            frame[field] = {
                "key": member.name,
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
            if field == "image":
                image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f"invalid image {stem}")
                frame.update(
                    filename=key.name, height=image.shape[0], width=image.shape[1]
                )
            else:
                original, labels = read_labels(raw)
                frame.update(
                    archive_xywh=original, labels=labels, presence=bool(labels)
                )
    return [frames[k] for k in sorted(frames)]


def prepare(store, cfg):
    """Bind this archive to its own evidence root, never to release ID hashes."""
    from .models import starts

    index = store.read("archives/index.json")
    if index["recipe"] != RECIPE or store.path("inventory.json").exists():
        raise ValueError("incompatible or already prepared archive")
    for key in ("splits", "starts"):
        if store.path(key).exists():
            raise FileExistsError(f"{key} already exists")
    for role in ROOTS.values():
        info = index["roles"][role]
        counts = [info[k] for k in ("count", "positive", "negative")]
        expected = cfg["split"]["expected"][role][:3]
        if counts != expected:
            raise ValueError(
                f"{role} frames/positive/negative: {counts}, expected {expected}"
            )
    weight = "inputs/yolov8n.pt"
    pretrained = store.verify({"key": weight, "sha256": cfg["source"]["yolov8n"]})
    records = {}
    for role in ROOTS.values():
        info = index["roles"][role]
        frames = inspect_split(store, role, info["archive"])
        positive = sum(f["presence"] for f in frames)
        counts = [len(frames), positive, len(frames) - positive]
        if (
            counts != cfg["split"]["expected"][role][:3]
            or counts != [info[k] for k in ("count", "positive", "negative")]
            or membership(f["frame_id"] for f in frames) != info["membership"]
            or any("image" not in f for f in frames)
        ):
            raise ValueError(f"{role} archive mismatch, observed counts {counts}")
        records[role] = {
            **info,
            "role": role,
            "recipe": {"version": RECIPE},
            "source": {"archive_sha256": index["source_sha256"]},
            "identity": "flattened filename stem",
            "historical_membership": "unverified",
            "frames": frames,
            "clips": len({f["clip"] for f in frames}),
            "removed": sum(len(f["archive_xywh"]) - len(f["labels"]) for f in frames),
            "source_digest": digest([f["archive_xywh"] for f in frames]),
            "label_digest": digest([f["labels"] for f in frames]),
        }
    # Keep expensive split conversion reusable if initialization fails.
    with TemporaryDirectory(dir=store.root) as tmp:
        pending = Store(Path(tmp))
        pending.fresh("inputs")
        shutil.copyfile(pretrained, pending.path(weight))
        refs = {
            role: pending.write(f"splits/{role}/manifest.json", record)
            for role, record in records.items()
        }
        pairs = {p: starts.create(pending, cfg, p) for p in ("standard", "compact")}
        for key in ("starts", "splits"):
            pending.path(key).rename(store.path(key))
        store.write(
            "inventory.json",
            {
                "configuration": digest(cfg),
                "splits": refs,
                "starts": pairs,
                "archive_index": store.ref("archives/index.json"),
            },
        )


def verify_frames(store, role, manifest):
    frames = manifest["frames"]
    stems = set()
    for frame in frames:
        stem = versioned(frame)["frame_id"]
        match = FRAME.fullmatch(stem)
        if (
            not match
            or stem in stems
            or frame["clip"] != match[1]
            or PurePosixPath(frame["filename"]).stem != stem
        ):
            raise ValueError("invalid archive identity")
        stems.add(stem)
        store.verify(frame["image"], f"splits/{role}/images/{frame['filename']}")
        label = store.verify(frame["label"], f"splits/{role}/labels/{stem}.txt")
        original, labels = read_labels(label.read_bytes())
        if (
            original != frame["archive_xywh"]
            or labels != frame["labels"]
            or bool(labels) != frame["presence"]
        ):
            raise ValueError("changed archive labels")
    pos = sum(f["presence"] for f in frames)
    if (
        manifest["recipe"]["version"] != RECIPE
        or membership(stems) != manifest["membership"]
        or [len(stems), pos, len(stems) - pos]
        != [manifest[k] for k in ("count", "positive", "negative")]
        or manifest["source_digest"] != digest([f["archive_xywh"] for f in frames])
        or manifest["label_digest"] != digest([f["labels"] for f in frames])
    ):
        raise ValueError("archive manifest mismatch")


def unpack(src, dest, role, manifest, frames, *, sample=False):
    """Verify the local TAR and materialize only requested, manifest-bound files."""
    from .alliance import copy_verified

    ref = manifest["archive"]
    if ref["key"] != f"archives/{role}.tar" or manifest["role"] != role:
        raise ValueError("unexpected archive role")
    if sample:
        # Only the requested sample may enter smoke scratch.
        path_tar = src.verify(ref)
    else:
        copy_verified(src, dest, ref)
        path_tar = dest.path(ref["key"])
    wanted = {f[k]["key"]: f[k] for f in frames for k in ("image", "label")}
    if len(wanted) != 2 * len(frames) or any(
        not key.startswith(f"splits/{role}/") for key in wanted
    ):
        raise ValueError("invalid package paths")
    with tarfile.open(path_tar, "r|") as archive:
        for member in archive:
            if member.name not in wanted:
                continue
            if not member.isfile():
                raise ValueError("invalid member type")
            raw = member_data(archive, member)
            if hashlib.sha256(raw).hexdigest() != wanted.pop(member.name)["sha256"]:
                raise ValueError("member digest mismatch")
            path = dest.path(member.name)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(raw)
    if wanted:
        raise ValueError("incomplete archive")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    result = convert(args.archive, Store(Path(os.environ["EVIDENCE_ROOT"])))
    for role, info in result.items():
        print(
            role,
            info["count"],
            "frames,",
            info["positive"],
            "positive,",
            info["negative"],
            "negative,",
            info["ignored_metadata"],
            "metadata files ignored",
        )
