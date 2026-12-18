"""Experiment CLI. Keep model imports inside the stages that need them."""

import argparse
import os
import signal
import sys
from pathlib import Path
from uuid import uuid4

import yaml

from .records import Store

CONFIG = Path(__file__).with_name("config.yaml")
IDS = tuple(
    f"{p}_{t}" for p in ("standard", "compact") for t in ("detection", "presence")
)
FIELDS = {
    "amp_check": "atol rtol component_atol component_rtol",
    "training": "seed deterministic batch epochs patience freeze optimizer nesterov lr0 lrf momentum weight_decay nominal_batch warmup_epochs warmup_momentum warmup_bias_lr box cls dfl positive_cap amp",
    "augmentation": "hsv_h hsv_s hsv_v translate scale fliplr degrees shear perspective flipud mosaic mixup cutmix copy_paste",
    "version": "",
    "experts": " ".join(IDS),
    "source": "dataset revision files yolov8n",
    "split": "version clip_seed sample_seed clip_divisor sample_divisor clips expected",
    "start": "version seed",
    "geometry": "version stride fill",
    "validation": "version geometry batch confidence nms cap threshold",
    "matched": "version geometry detection presence",
    "paper": "version geometry expert batch",
    "scoring": "version confidence nms cap threshold grid",
}


class StrictLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep)
        if len(result) != len(node.value):
            raise ValueError("duplicate YAML key")
        return result


def mapping(path):
    with path.open() as stream:
        obj = yaml.load(stream, Loader=StrictLoader)
    if not isinstance(obj, dict):
        raise TypeError("expected YAML mapping")
    return obj


def config(path=CONFIG):
    cfg = mapping(path)
    if cfg.keys() != FIELDS.keys() or cfg["version"] != 1:
        raise ValueError("invalid configuration")
    for section, fields in FIELDS.items():
        if fields and set(cfg[section]) != set(fields.split()):
            raise ValueError(f"invalid {section} keys")
    if set(cfg["source"]["files"]) != {"Train.json", "Valid.json", "frames.zip"} or set(
        cfg["split"]["expected"]
    ) != {"pool", "train", "validation", "test"}:
        raise ValueError("invalid release or split keys")
    if cfg["experts"] != {i: f"models/{i}.yaml" for i in IDS}:
        raise ValueError("invalid expert mapping")
    return cfg


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def dispatch(args, store, cfg):
    if args.stage == "smoke":
        from .smoke import run as smoke

        return smoke(store, cfg)
    if args.stage == "train":
        from .train import run

        return run(store, cfg, args.expert)
    if args.stage == "prepare":
        if args.from_yolo:
            from .yolo_archive import prepare
        else:
            from .splits import prepare

        return prepare(store, cfg)
    if args.stage == "score":
        store.fresh(args.out)
        from .scoring import score

        return score(store, cfg, args.out)
    raise ValueError("stage unavailable")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    commands = ("prepare", "smoke", "train", "export", "score", "report")
    stage = argv[0] if argv and argv[0] in commands else "cli"
    store = None
    try:
        store = Store(Path(os.environ["EVIDENCE_ROOT"]))
        parser = Parser()
        sub = parser.add_subparsers(dest="stage", required=True)
        for name in commands:
            p = sub.add_parser(name, allow_abbrev=False)
            if name in ("train", "export"):
                p.add_argument("--expert", choices=IDS, required=True)
            elif name == "prepare":
                p.add_argument("--from-yolo", action="store_true")
            elif name == "score":
                p.add_argument("--out", required=True)
            elif name == "report":
                p.add_argument("--scores", required=True)
                p.add_argument("--replay", required=True)
        args = parser.parse_args(argv)
        cfg = config()
        store.bind(cfg)
        dispatch(args, store, cfg)
        return 0
    except Exception as exc:  # noqa: BLE001 - CLI boundary retains stage diagnostics
        # Keep local diagnostics separate from evidence metadata.
        reason = f"{type(exc).__name__}: {exc}"
        if store:
            reason = reason.replace(str(store.root), "<root>")
            try:
                store.write(
                    f"diagnostics/{uuid4().hex}.json", {"stage": stage, "error": reason}
                )
            except (ValueError, OSError):
                pass
        print(f"{stage} failed: {reason}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    sys.exit(main())
