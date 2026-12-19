"""Local AMP probe. Smoke outputs never enter an expert's run directory."""

import copy
import logging
import subprocess
import sys
from pathlib import Path

import torch
import torchvision

from . import train
from .models import starts
from .models.experts import build
from .records import digest, state_digest
from .splits import inputs


def compare(fp32, amp, tolerance, *, expert="smoke"):
    warnings = {}
    errors = {}
    for key, base in fp32.items():
        prefix = "component_" if key == "components" else ""
        value = amp[key]
        if (
            base.shape != value.shape
            or not torch.isfinite(base).all()
            or not torch.isfinite(value).all()
        ):
            raise FloatingPointError(f"{expert}: invalid {key}")
        delta = (value - base).abs()
        limit = tolerance[prefix + "atol"] + tolerance[prefix + "rtol"] * base.abs()
        if (delta > limit).any():
            excess = delta - limit
            index = (
                tuple(
                    int(i) for i in torch.unravel_index(excess.argmax(), excess.shape)
                )
                if excess.ndim
                else ()
            )
            warnings[key] = {
                "count": int((excess > 0).sum()),
                "total": base.numel(),
                "index": list(index),
                "fp32": float(base[index]),
                "amp": float(value[index]),
                "abs_error": float(delta[index]),
                "allowed": float(limit[index]),
                "excess": float(excess[index]),
            }
            logging.getLogger(__name__).warning(
                "%s AMP %s outside tolerance on smoke training batch: %s",
                expert,
                key,
                warnings[key],
            )
        errors[key] = float(delta.max())
    return errors, warnings


def step(model, batch, cfg, amp):
    model.train()
    optimizer = train.optimizer(model, cfg["training"])
    scaler = torch.GradScaler("cuda", enabled=amp, init_scale=128.0)
    before = state_digest(dict(model.named_parameters()))
    with torch.autocast(batch["img"].device.type, enabled=amp):
        output = model(batch["img"])
        loss, parts = train.loss(model, output, batch, cfg["training"])
        logits = (
            {"box_logits": output["boxes"], "class_logits": output["scores"]}
            if model.task == "detection"
            else {"presence_logits": output}
        )
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    for p in model.parameters():
        if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all()):
            raise FloatingPointError("invalid gradient")
    scaler.step(optimizer)
    scaler.update()
    if before == state_digest(dict(model.named_parameters())) or not all(
        torch.isfinite(p).all() for p in model.parameters()
    ):
        raise FloatingPointError("skipped or invalid optimizer step")
    return {
        **{key: value.detach().float() for key, value in logits.items()},
        "loss": loss.detach().float(),
        "components": parts.detach().float(),
    }


def reload(store, model, cfg):
    ref = starts.save(store, f"smoke/{model.expert}/reload.pt", model.state_dict())
    fresh = build(model.expert, cfg)
    starts.strict(fresh, starts.read_state(store, ref))
    if state_digest(fresh.state_dict()) != state_digest(model.state_dict()):
        raise ValueError("smoke reload mismatch")
    return ref


def samples(manifest, limit):
    frames = manifest["frames"]
    both = [next(f for f in frames if f["presence"] == p) for p in (True, False)]
    return (both + [f for f in frames[:limit] if f not in both])[:limit]


def run(store, cfg):
    import cv2
    import numpy
    import polars
    import ultralytics

    if torch.cuda.device_count() != 1:
        raise RuntimeError("one visible CUDA device required")
    indices = torchvision.ops.nms(
        torch.tensor([[0.0, 0.0, 1.0, 1.0]] * 2, device="cuda"),
        torch.tensor([0.9, 0.8], device="cuda"),
        0.3,
    )
    if indices.tolist() != [0]:
        raise RuntimeError("CUDA NMS failed")
    inventory = store.read("inventory.json")
    if inventory["configuration"] != digest(cfg):
        raise ValueError("incompatible preparation")
    environment = train.environment()
    details = {
        "environment": environment,
        "gpu": torch.cuda.get_device_name(),
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        ).strip(),
        "precision": ["FP32", "FP16 AMP"],
        "tolerance": cfg["amp_check"],
        "cuda_nms": True,
        "modules": {
            m.__name__: str(Path(str(m.__file__)).relative_to(Path(sys.prefix)))
            for m in (torch, torchvision, ultralytics, numpy, polars, cv2)
        },
    }
    hardware = store.write("smoke/environment.json", details)
    refs = {name: inputs(inventory, name) for name in cfg["experts"]}
    checks = {}
    amp_warnings = {}
    for expert, ref in refs.items():
        train.seed(cfg["training"])
        pair = store.read(ref["start"])
        model = starts.load(store, cfg, pair, expert).cuda()
        starts.guard(model, pair)
        frames = samples(store.read(ref["train"]), cfg["training"]["batch"])
        val = samples(store.read(ref["validation"]), cfg["validation"]["batch"])
        for frame in frames + val:
            store.verify(frame["image"])
            store.verify(frame["label"])
        batch = train.batch_for(store, frames, model.spec["size"], cfg, "cuda")
        if not len(batch["batch_idx"]):
            raise ValueError("no surviving smoke boxes")
        rng = train.rng_state("cuda")
        baseline = step(copy.deepcopy(model), batch, cfg, False)
        train.restore_rng(rng)
        amp = step(model, batch, cfg, True)
        errors, warnings = compare(baseline, amp, cfg["amp_check"], expert=expert)
        if warnings:
            amp_warnings[expert] = list(warnings)
        score, count = train.validate(model, store, val, cfg, "cuda")
        ref_reload = reload(store, model, cfg)
        store.write(
            f"smoke/{expert}/checks.json",
            {
                "status": "smoke",
                "max_absolute_errors": errors,
                "amp_warnings": warnings,
                "validation": score,
                "coverage": count,
                "reload": ref_reload,
                "initial": pair["digest"],
            },
        )
        checks[expert] = True
    store.write(
        "smoke/pass.json",
        {
            "config": digest(cfg),
            "environment": environment,
            "hardware": hardware,
            "inputs": refs,
            "checks": checks,
            "amp_warnings": amp_warnings,
            "passed": True,
        },
    )
