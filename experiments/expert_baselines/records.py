"""Content-addressed references within an externally managed evidence directory."""

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

SCHEMA = 1


def encode(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def versioned(record):
    if type(record.get("schema")) is not int or record["schema"] != SCHEMA:
        raise ValueError("incompatible schema")
    return record


class Store:
    def __init__(self, root: Path):
        self.root = root.resolve(strict=True)
        if not self.root.is_dir() or self.root.is_relative_to(
            Path(__file__).resolve().parents[2]
        ):
            raise ValueError("external evidence directory required")

    def path(self, key: str):
        if (
            not isinstance(key, str)
            or not key
            or key.startswith("/")
            or "\\" in key
            or any(part in ("", ".", "..") for part in key.split("/"))
        ):
            raise ValueError("invalid evidence key")
        path = self.root / key
        if path.resolve() != path:
            raise ValueError("symlink in evidence key")
        return path

    def fresh(self, key):
        path = self.path(key)
        path.mkdir(parents=True)
        return path

    def ref(self, key):
        return {"key": key, "sha256": sha(self.path(key))}

    def verify(self, ref, key=None):
        if (key is not None and ref["key"] != key) or self.ref(ref["key"]) != ref:
            raise ValueError("file reference mismatch")
        return self.path(ref["key"])

    @contextmanager
    def writer(self, key):
        dest = self.path(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=dest.parent) as temp:
            yield temp
            temp.flush()
            os.fsync(temp.fileno())
            os.link(temp.name, dest)

    def write(self, key, record):
        # Entry points such as the inventory are addressed by key alone.
        # Seal their canonical payload too, so accidental edits fail on read.
        payload = versioned({"schema": SCHEMA, **record})
        with self.writer(key) as f:
            f.write(encode({**payload, "record_sha256": digest(payload)}) + b"\n")
        return self.ref(key)

    def read(self, source):
        path = self.path(source) if isinstance(source, str) else self.verify(source)
        payload = versioned(json.loads(path.read_bytes()))
        if payload.pop("record_sha256", None) != digest(payload):
            raise ValueError("record digest mismatch")
        return payload

    def bind(self, cfg):
        key = "configuration.json"
        if not self.path(key).exists():
            self.write(key, {"digest": digest(cfg)})
        if self.read(key)["digest"] != digest(cfg):
            raise ValueError("configuration changed, use a new evidence directory")


def state_digest(state):
    """Canonical tensor content, independent of checkpoint container and host endian."""
    normalized = {}
    for key, value in state.items():
        while key.startswith(("module.", "model.", "backbone.", "_orig_mod.")):
            key = key.split(".", 1)[1]
        if key in normalized:
            raise ValueError("duplicate normalized tensor key")
        normalized[key] = value
    h = hashlib.sha256()
    for key, tensor in sorted(normalized.items()):
        cpu = tensor.detach().cpu().contiguous()
        if cpu.is_floating_point():
            cpu = cpu.float()
        h.update(encode([key, str(cpu.dtype), list(cpu.shape)]) + b"\n")
        array = cpu.numpy()
        h.update(array.astype(array.dtype.newbyteorder("<"), copy=False).tobytes())
    return h.hexdigest()


def selectable(selection, expert):
    key = selection["checkpoint"]["key"]
    if not key.startswith(f"runs/{expert}/states/") or selection.get("stop") not in (
        "budget",
        "patience",
    ):
        raise ValueError("non-selectable checkpoint")
