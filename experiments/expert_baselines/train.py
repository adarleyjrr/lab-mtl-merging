"""Validation-only training, resumable at immutable epoch boundaries."""

import math
import os
import random
import sys
import time
from importlib.metadata import version
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import cv2
import numpy as np
import torch
from torch import GradScaler, nn
from torch.version import cuda
from ultralytics.data.augment import (
    Compose,
    Format,
    RandomFlip,
    RandomHSV,
    RandomPerspective,
)
from ultralytics.utils.instance import Instances
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.torch_utils import ModelEMA

from .evaluate import layout, pixels, targets
from .models import starts
from .models.experts import build
from .records import digest, sha, state_digest
from .scoring import Detection, presence
from .splits import inputs, verify_package


def seed(recipe):
    value = recipe["seed"]
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.use_deterministic_algorithms(recipe["deterministic"])
    torch.backends.cudnn.benchmark = False


def augment(image, labels, size, settings):
    """Use only the configured transforms. No optional augmentation packages."""
    if any(
        settings[k]
        for k in (
            "mosaic",
            "mixup",
            "cutmix",
            "copy_paste",
            "flipud",
            "degrees",
            "shear",
            "perspective",
        )
    ):
        raise ValueError("disabled augmentation requested")
    h, w = image.shape[:2]
    scale = size / max(h, w)
    resized = cv2.resize(
        image,
        (min(size, math.ceil(w * scale)), min(size, math.ceil(h * scale))),
        interpolation=cv2.INTER_LINEAR,
    )
    pipeline = Compose(
        [
            RandomPerspective(
                size=(size, size),
                **{
                    k: settings[k]
                    for k in ("degrees", "translate", "scale", "shear", "perspective")
                },
            ),
            RandomHSV(settings["hsv_h"], settings["hsv_s"], settings["hsv_v"]),
            RandomFlip(p=settings["fliplr"], direction="horizontal"),
            Format(bbox_format="xywh", normalize=True, batch_idx=True, bgr=0.0),
        ]
    )
    boxes = np.array(labels, np.float32).reshape(-1, 4)
    return pipeline(
        {
            "img": resized,
            "cls": np.zeros((len(labels), 1), np.float32),
            "instances": Instances(boxes, np.zeros((0, 0, 2), np.float32)),
        }
    )


def read_image(store, frame):
    image = cv2.imread(str(store.path(frame["image"]["key"])), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (frame["height"], frame["width"]):
        raise ValueError("image decode failure")
    return image


def batch_for(store, frames, size, cfg, device):
    samples = [
        augment(read_image(store, f), f["labels"], size, cfg["augmentation"])
        for f in frames
    ]
    boxes = torch.cat([s["bboxes"] for s in samples])
    return {
        "img": torch.stack([s["img"] for s in samples]).to(device).float() / 255,
        "cls": torch.zeros((len(boxes), 1), device=device),
        "bboxes": boxes.to(device),
        "batch_idx": torch.cat(
            [torch.full((len(s["bboxes"]),), i) for i, s in enumerate(samples)]
        ).to(device),
    }


def optimizer(model, recipe):
    if (
        recipe["optimizer"] != "SGD"
        or recipe["freeze"]
        or not all(p.requires_grad for p in model.backbone.parameters())
    ):
        raise ValueError("expected SGD and unfrozen backbone")
    groups = [[], [], []]
    for module in model.modules():
        for name, param in module.named_parameters(recurse=False):
            if param.requires_grad:
                index = (
                    0
                    if name == "bias"
                    else 2
                    if isinstance(module, nn.BatchNorm2d)
                    else 1
                )
                groups[index].append(param)
    decay = recipe["weight_decay"]
    opt = torch.optim.SGD(
        [
            {"params": params, "weight_decay": decay if i == 1 else 0.0}
            for i, params in enumerate(groups)
        ],
        lr=recipe["lr0"],
        momentum=recipe["momentum"],
        nesterov=recipe["nesterov"],
    )
    if {id(p) for g in opt.param_groups for p in g["params"]} != {
        id(p) for p in model.parameters() if p.requires_grad
    }:
        raise ValueError("incomplete optimizer")
    return opt


def loss(model, output, batch, recipe):
    indices = batch["batch_idx"].long()
    if model.task == "presence":
        target = torch.zeros_like(output, dtype=torch.float32)
        target[indices] = 1
        positives = int(target.sum().item())
        negatives = target.numel() - positives
        weight = (
            min(recipe["positive_cap"], negatives / positives)
            if positives and negatives
            else 1.0
        )
        total = nn.functional.binary_cross_entropy_with_logits(
            output, target, pos_weight=target.new_tensor(weight)
        )
        parts = total.detach().reshape(1)
    elif len(indices):
        model.args = SimpleNamespace(**recipe)
        weighted, parts = v8DetectionLoss(model)(output, batch)
        total = weighted.sum()
    else:
        total = (output["boxes"].float().sum() + output["scores"].float().sum()) * 0
        parts = total.detach().repeat(3)
    if not torch.isfinite(total) or not torch.isfinite(parts).all():
        raise FloatingPointError("nonfinite training loss")
    return total, parts


class Trainer:
    def __init__(self, model, pair, cfg, device):
        self.model = model.to(device).train()
        self.cfg = cfg
        self.recipe = cfg["training"]
        self.device = device
        self.optimizer = optimizer(model, self.recipe)
        self.ema = ModelEMA(model)
        self.scaler = GradScaler(
            "cuda", enabled=device == "cuda" and self.recipe["amp"]
        )
        self.scheduler = {"step": 0, "last_update": -1}
        self.observed = starts.guard(model, pair)

    def schedule(self, step, batches):
        r = self.recipe
        fraction = (step // batches) / max(1, r["epochs"] - 1)
        lr = r["lr0"] * (1 - fraction * (1 - r["lrf"]))
        warm = min(1.0, step / max(1, r["warmup_epochs"] * batches))
        for i, g in enumerate(self.optimizer.param_groups):
            start = r["warmup_bias_lr"] if i == 0 else 0.0
            g["lr"] = warm * lr + (1 - warm) * start
            g["momentum"] = warm * r["momentum"] + (1 - warm) * r["warmup_momentum"]
        return round(1 + warm * (r["nominal_batch"] / r["batch"] - 1))

    def epoch(self, store, frames):
        batch_size = self.recipe["batch"]
        order = random.sample(frames, len(frames))
        batches = math.ceil(len(frames) / batch_size)
        losses = []
        self.optimizer.zero_grad(set_to_none=True)
        for first in range(0, len(order), batch_size):
            step = self.scheduler["step"]
            accumulate = self.schedule(step, batches)
            batch = batch_for(
                store,
                order[first : first + batch_size],
                self.model.spec["size"],
                self.cfg,
                self.device,
            )
            with torch.autocast(self.device, enabled=self.scaler.is_enabled()):
                total, parts = loss(
                    self.model, self.model(batch["img"]), batch, self.recipe
                )
            self.scaler.scale(total).backward()
            if step - self.scheduler[
                "last_update"
            ] >= accumulate or first + batch_size >= len(order):
                self.scaler.unscale_(self.optimizer)
                # Let GradScaler skip overflowing AMP updates and lower its scale.
                nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    10.0,
                    error_if_nonfinite=not self.scaler.is_enabled(),
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.ema.update(self.model)
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler["last_update"] = step
            self.scheduler["step"] += 1
            losses.append(parts.float())
        return torch.stack(losses).mean(0).tolist()


def environment():
    root = Path(__file__).resolve().parent
    files = [f for f in root.rglob("*") if f.suffix in (".py", ".yaml", ".txt")]
    return {
        "code": digest({str(f.relative_to(root)): sha(f) for f in files}),
        "python": sys.version.split()[0],
        "build": os.environ.get("RUNTIME_DIGEST", "local"),
        "cuda": cuda,
        "packages": {
            k: version(k)
            for k in (
                "torch",
                "torchvision",
                "ultralytics",
                "numpy",
                "opencv-python",
                "polars",
                "PyYAML",
                "ultralytics-thop",
            )
        },
    }


def preflight(store, cfg, expert):
    inventory = store.read("inventory.json")
    refs = inputs(inventory, expert)
    smoke = store.read("smoke/pass.json")
    if (
        inventory["configuration"] != digest(cfg)
        or smoke.get("config") != digest(cfg)
        or smoke["environment"] != environment()
        or smoke["inputs"][expert] != refs
        or smoke["passed"] is not True
        or smoke["checks"] != dict.fromkeys(cfg["experts"], True)
    ):
        raise ValueError("missing or stale preflight")
    return refs


def setup(store, cfg, expert, device):
    refs = preflight(store, cfg, expert)
    seed(cfg["training"])
    train = verify_package(store, refs["train"], "train")
    val = verify_package(store, refs["validation"], "validation")
    pair = store.read(refs["start"])
    model = starts.load(store, cfg, pair, expert)
    trainer = Trainer(model, pair, cfg, device)
    metadata = {
        "expert": expert,
        **refs,
        "source_digest": pair["digest"],
        "observed": trainer.observed,
        "config": cfg,
        "environment": environment(),
        "seed": cfg["training"]["seed"],
        "precision": "AMP FP16" if trainer.scaler.is_enabled() else "FP32",
        "device": device,
        "preflight": store.ref("smoke/pass.json"),
    }
    return trainer, train, val, metadata


@torch.no_grad()
def validate(model, store, frames, cfg, device):
    protocol = cfg["validation"]
    detector = Detection(protocol)
    values = []
    truth = []
    seen = set()
    model.eval()
    plan = layout(frames, model.spec["size"], protocol["batch"], True)
    for _, group in groupby(plan, key=lambda item: item[1]["batch"]):
        items = list(group)
        images = np.stack([pixels(read_image(store, f), geo) for f, geo in items])
        out = model(torch.from_numpy(images).to(device))
        if model.task == "detection":
            predictions = out[0].transpose(1, 2)
        else:
            predictions = out.sigmoid().flatten()
        if not torch.isfinite(predictions).all():
            raise FloatingPointError("nonfinite validation")
        for (frame, geo), pred in zip(items, predictions.cpu().numpy(), strict=True):
            seen.add(frame["frame_id"])
            if model.task == "detection":
                detector.add(targets(frame, geo), pred[:, [4, 0, 1, 2, 3]])
            else:
                truth.append(frame["presence"])
                values.append(pred)
    if not seen or len(seen) != len(frames):
        raise ValueError("validation coverage")
    score = (
        detector.result()["map"]
        if model.task == "detection"
        else presence(truth, values, protocol)["fixed"]
    )
    if score is None or not math.isfinite(score):
        raise ValueError("undefined validation fitness")
    return score, len(seen)


def replay(history, recipe, *, complete=True):
    """Use only ordered validation fitness. A zero first score is a best."""
    best = -math.inf
    selected = 0
    stop = None
    for i, row in enumerate(history, 1):
        if (
            stop
            or row["epoch"] != i
            or row["run_id"] != history[0]["run_id"]
            or not math.isfinite(row["fitness"])
        ):
            raise ValueError("invalid validation sequence")
        if row["fitness"] > best:
            best = row["fitness"]
            selected = i
        if (
            row.get("best_epoch", selected) != selected
            or row.get("patience", i - selected) != i - selected
        ):
            raise ValueError("unreplayable selection")
        if i == recipe["epochs"]:
            stop = "budget"
        elif i - selected == recipe["patience"]:
            stop = "patience"
    if complete and not stop:
        raise ValueError("training incomplete")
    return {
        "selected_epoch": selected,
        "score": best,
        "completed_epochs": len(history),
        "patience": len(history) - selected,
        "stop": stop,
        "tie_rule": "earliest strict full-precision maximum",
    }


def rng_state(device):
    algorithm, keys, pos, gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (algorithm, np.asarray(keys).tolist(), pos, gauss, cached),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if device == "cuda" else None,
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])


def snapshot(trainer, context, decision):
    return {
        "schema": 1,
        "context": context,
        "decision": decision,
        "model": trainer.model.state_dict(),
        "optimizer": trainer.optimizer.state_dict(),
        "scheduler": trainer.scheduler,
        "scaler": trainer.scaler.state_dict(),
        "ema": trainer.ema.ema.state_dict(),
        "updates": trainer.ema.updates,
        "rng": rng_state(trainer.device),
    }


def snapshot_context(context, row):
    return digest([context, {k: v for k, v in row.items() if k != "snapshot"}])


def resume(store, trainer, history, context):
    decision = replay(history, trainer.recipe, complete=False)
    if history:
        state = starts.read_state(store, history[-1]["snapshot"])
        if (
            state["schema"] != 1
            or state["context"] != snapshot_context(context, history[-1])
            or state["decision"] != decision
            or state["updates"] != history[-1]["ema_updates"]
        ):
            raise ValueError("snapshot does not match history")
        starts.strict(trainer.model, state["model"])
        trainer.optimizer.load_state_dict(state["optimizer"])
        trainer.scheduler = state["scheduler"]
        trainer.scaler.load_state_dict(state["scaler"])
        starts.strict(trainer.ema.ema, state["ema"])
        trainer.ema.updates = state["updates"]
        restore_rng(state["rng"])
    return decision


def train_epochs(store, prefix, trainer, train, val, run_id, context):
    history = []
    for file in sorted(store.path(f"{prefix}/epochs").glob("*.json")):
        row = store.read(f"{prefix}/epochs/{file.name}")
        if (
            file.name != f"{len(history) + 1:03}.json"
            or row["run_id"] != run_id
            or row["coverage"] != len(val)
            or row["validation"] != trainer.cfg["validation"]
            or row["previous"] != digest(history)
        ):
            raise ValueError("invalid epoch record")
        history.append(row)
    decision = resume(store, trainer, history, context)
    while not decision["stop"]:
        epoch = len(history) + 1
        losses = trainer.epoch(store, train)
        fitness, coverage = validate(
            trainer.ema.ema, store, val, trainer.cfg, trainer.device
        )
        if coverage != len(val):
            raise ValueError("incomplete validation")
        row = {
            "schema": 1,
            "epoch": epoch,
            "run_id": run_id,
            "losses": losses,
            "lr": [g["lr"] for g in trainer.optimizer.param_groups],
            "ema_updates": trainer.ema.updates,
            "fitness": fitness,
            "coverage": coverage,
            "validation": trainer.cfg["validation"],
            "previous": digest(history),
        }
        history.append(row)
        decision = replay(history, trainer.recipe, complete=False)
        row.update(best_epoch=decision["selected_epoch"], patience=decision["patience"])
        key = f"{prefix}/states/{uuid4().hex}"
        if row["best_epoch"] == epoch:
            row["checkpoint"] = starts.save(
                store, f"{key}/ema.pt", trainer.ema.ema.state_dict()
            )
        row["snapshot"] = starts.save(
            store,
            f"{key}/snapshot.pt",
            snapshot(trainer, snapshot_context(context, row), decision),
        )
        store.write(f"{prefix}/epochs/{epoch:03}.json", row)
    result = replay(history, trainer.recipe)
    winner = history[result["selected_epoch"] - 1]
    checkpoint = winner["checkpoint"]
    if not checkpoint["key"].startswith(prefix + "/states/"):
        raise ValueError("invalid checkpoint origin")
    state = starts.read_state(store, winner["snapshot"])
    if state["context"] != snapshot_context(context, winner) or state_digest(
        state["ema"]
    ) != state_digest(starts.read_state(store, checkpoint)):
        raise ValueError("checkpoint differs from selected EMA")
    fresh = build(trainer.model.expert, trainer.cfg)
    starts.strict(fresh, starts.read_state(store, checkpoint))
    metric = "map50_95" if fresh.task == "detection" else "ba_0.5"
    return {
        **result,
        "run_id": run_id,
        "history": digest(history),
        "metric": metric,
        "checkpoint": checkpoint,
    }


def run(store, cfg, expert, device="cuda"):
    prefix = f"runs/{expert}"
    if store.path(f"{prefix}/selection.json").exists():
        raise FileExistsError("selection already exists")
    trainer, train, val, metadata = setup(store, cfg, expert, device)
    key = f"{prefix}/prepared.json"
    if not store.path(key).exists():
        store.write(
            key, {"run_id": uuid4().hex, "metadata": metadata, "status": "prepared"}
        )
    prepared = store.read(key)
    if prepared["metadata"] != metadata:
        raise ValueError("incompatible run")
    run_id = prepared["run_id"]
    job = {
        "run_id": run_id,
        "job": os.getenv("SLURM_JOB_ID", "local"),
        "started": time.time(),
    }
    attempt = f"{prefix}/attempts/{uuid4().hex}"
    store.write(attempt + "-running.json", dict(job, status="running"))
    try:
        result = train_epochs(
            store, prefix, trainer, train, val, run_id, digest(prepared)
        )
        store.write(
            attempt + "-stopped.json", dict(job, status="stopped", ended=time.time())
        )
        attempts = [
            store.ref(f"{prefix}/attempts/{p.name}")
            for p in sorted(store.path(f"{prefix}/attempts").glob("*.json"))
        ]
        run_key = f"{prefix}/run.json"
        record = {
            **metadata,
            "run_id": run_id,
            "status": "stopped",
            "attempts": attempts,
            "stop": result["stop"],
            "completed_epochs": result["completed_epochs"],
        }
        run_ref = store.write(run_key, record)
        store.write(f"{prefix}/selection.json", dict(result, run=run_ref))
    except BaseException:
        store.write(
            attempt + "-incomplete.json",
            dict(job, status="incomplete", ended=time.time()),
        )
        raise
