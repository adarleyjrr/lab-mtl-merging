"""Job-local staging and verified publication for the single-GPU launcher."""

import os
import shutil
import sys
from importlib.metadata import distributions, version
from pathlib import Path
from tempfile import TemporaryDirectory

from .__main__ import CONFIG, IDS, config
from .records import Store, digest, selectable


def check_runtime():
    import torch

    from .train import environment

    if (
        sys.version_info[:2] != (3, 12)
        or torch.cuda.device_count() != 1
        or not os.environ.get("RUNTIME_DIGEST")
    ):
        raise RuntimeError("invalid job environment")
    requirements = CONFIG.parents[2] / "requirements"
    for path in (
        requirements / "base.txt",
        requirements / "models/yolo.txt",
        CONFIG.parent / "requirements.txt",
    ):
        for line in path.read_text().splitlines():
            if "==" in line:
                package, pin = line.split("==")
                if version(package).split("+")[0] != pin:
                    raise RuntimeError(f"wrong {package} build")
    if [d.name for d in distributions() if d.name.lower().startswith("opencv-")] != [
        "opencv-python"
    ]:
        raise RuntimeError("expected one OpenCV provider")
    print(environment())


def allowed(stage, expert, key):
    if stage == "export":
        return (
            key.startswith(("splits/test/", f"runs/{expert}/states/"))
            or key == "frozen.json"
            or key in {f"runs/{i}/selection.json" for i in IDS}
        )
    if stage not in ("smoke", "train"):
        return False
    if key.startswith(("splits/train/", "splits/validation/")):
        return True
    if stage == "train" and key == "smoke/pass.json":
        return True
    for name in IDS if stage == "smoke" else (expert,):
        prefix = f"starts/{name.split('_')[0]}/"
        if key in (prefix + "pair.json", prefix + "backbone.pt", prefix + name + ".pt"):
            return True
    return False


def copy_verified(src, dest, ref):
    key = ref["key"]
    path = src.verify(ref)
    output = dest.path(key)
    if not output.exists():
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, output)
    dest.verify(ref)


def stage_file(src, dest, ref, stage, expert):
    if not allowed(stage, expert, ref["key"]):
        raise ValueError("forbidden staging key")
    copy_verified(src, dest, ref)


def files(store, prefix):
    for path in store.path(prefix).rglob("*"):
        if path.is_symlink():
            raise ValueError("links prohibited")
        if path.is_file():
            yield str(path.relative_to(store.root))


def stage(src, dest, mode, expert):
    from .smoke import samples
    from .train import preflight

    check_runtime()
    cfg = config()
    src.bind(cfg)
    dest.bind(cfg)
    inventory = src.read("inventory.json")
    if inventory["configuration"] != digest(cfg):
        raise ValueError("configuration mismatch")

    def send(ref):
        stage_file(src, dest, ref, mode, expert)

    roles = ("train", "validation")
    starts = {}
    if mode == "export":
        # T048 supplies this release marker after all selections are reconciled.
        frozen = src.read("frozen.json")
        if set(frozen["selections"]) != set(IDS):
            raise ValueError("incomplete freeze")
        for name, ref in frozen["selections"].items():
            src.verify(ref, f"runs/{name}/selection.json")
            selection = src.read(ref)
            selectable(selection, name)
            send(ref)
            if name == expert:
                send(selection["checkpoint"])
        send(src.ref("frozen.json"))
        roles = ("test",)
    else:
        if mode == "train":
            preflight(src, cfg, expert)
            send(src.ref("smoke/pass.json"))
            prefix = f"runs/{expert}"
            if src.path(prefix + "/selection.json").exists():
                raise FileExistsError("already selected")
            for key in files(src, prefix):
                if (
                    not key.startswith(
                        tuple(
                            prefix + "/" + k
                            for k in ("epochs/", "states/", "attempts/")
                        )
                    )
                    and key != prefix + "/prepared.json"
                ):
                    raise ValueError("unexpected resume input")
                copy_verified(src, dest, src.ref(key))
        for name in IDS if mode == "smoke" else (expert,):
            kind = name.split("_")[0]
            ref = inventory["starts"][kind]
            pair = src.read(ref)
            send(ref)
            send(pair["backbone"])
            send(pair["models"][name]["initial"])
            starts[kind] = ref
    splits = {}
    for role in roles:
        ref = inventory["splits"][role]
        src.verify(ref, f"splits/{role}/manifest.json")
        send(ref)
        splits[role] = ref
        manifest = src.read(ref)
        frames = (
            samples(manifest, cfg["training" if role == "train" else role]["batch"])
            if mode == "smoke"
            else manifest["frames"]
        )
        if "archive" in manifest:
            from .yolo_archive import unpack

            unpack(src, dest, role, manifest, frames, sample=mode == "smoke")
            continue
        for frame in frames:
            send(frame["image"])
            send(frame["label"])
    dest.write(
        "inventory.json",
        {"splits": splits, "starts": starts, "configuration": digest(cfg)},
    )


def publish(src, dest, prefix):
    """Verify a complete private copy before rename. Resume appends immutable files."""
    target = dest.path(prefix)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        pending = Store(Path(tmp))
        refs = []
        for key in files(src, prefix):
            ref = src.ref(key)
            if dest.path(key).exists():
                dest.verify(ref)
            else:
                copy_verified(src, pending, ref)
            refs.append(ref)
        if not refs:
            raise ValueError("no output to publish")
        if not target.exists():
            pending.path(prefix).rename(target)
        else:
            # An interrupted run may already contain earlier epochs. Commit
            # each new epoch after its state, and the selection last.
            def priority(ref):
                key = ref["key"]
                return (
                    key.endswith("selection.json"),
                    key.endswith("run.json"),
                    "/epochs/" in key,
                    key,
                )

            for ref in sorted(refs, key=priority):
                key = ref["key"]
                path = dest.path(key)
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    os.link(pending.verify(ref), path)
        for ref in refs:
            dest.verify(ref)


def finish(local, durable, mode, expert, status):
    if local.path("diagnostics").exists():
        publish(local, durable, "diagnostics")
    prefix = {
        "smoke": "smoke",
        "train": f"runs/{expert}",
        "export": f"exports/{expert}",
    }[mode]
    if status:
        if mode == "train" and local.path(prefix + "/prepared.json").exists():
            publish(local, durable, prefix)
        elif local.path(prefix).exists():
            failed = Store(
                durable.fresh(f"diagnostics/failed-{os.environ['SLURM_JOB_ID']}")
            )
            publish(local, failed, prefix)
        return
    if mode == "smoke":
        if local.read("smoke/pass.json")["passed"] is not True:
            raise ValueError("smoke failed")
    elif mode == "train":
        selection = local.read(prefix + "/selection.json")
        selectable(selection, expert)
        local.verify(selection["checkpoint"])
    else:
        for geometry in (
            ("square", "rectangular") if expert == "standard_detection" else ("square",)
        ):
            manifest = local.read(f"{prefix}/{geometry}/manifest.json")
            local.verify(
                manifest["predictions"], f"{prefix}/{geometry}/predictions.jsonl"
            )
    publish(local, durable, prefix)


if __name__ == "__main__":
    action, root, scratch, mode, expert, *rest = sys.argv[1:]
    durable = Store(Path(root))
    local = Store(Path(scratch))
    if action == "stage":
        stage(durable, local, mode, expert)
    elif action == "finish":
        finish(local, durable, mode, expert, int(rest[0]))
    else:
        raise ValueError("unknown operation")
