"""Independent pinned-block reference. Run directly to regenerate expected.json."""

import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.modules import SPPF, C2f, Conv, Detect

ATOL = RTOL = 1e-5
COUNTS = {
    "standard": (1272656, 648448, 151249, 4161),
    "compact": (62960, 16992, 62641, 1089),
}


class Detector(Detect):
    legacy = False
    xyxy = True


def ramp(size):
    return (torch.arange(3 * size**2).reshape(1, 3, size, size) % 251).float() / 250


@torch.no_grad()
def fixed(model):
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Linear, nn.Conv2d)) and m.weight.requires_grad:
            index = torch.arange(m.weight.numel()).view_as(m.weight)
            m.weight.copy_(((index % 17) - 8) / (8 * math.sqrt(m.weight[0].numel())))
            if m.bias is not None:
                m.bias.fill_(0.01)
        elif isinstance(m, nn.BatchNorm2d):
            m.reset_parameters()
            m.eps = 0.001
    return model


@torch.no_grad()
def reference(expert):
    small = expert.startswith("compact")
    a, b, c, d, e, repeats = (
        (8, 8, 16, 32, 56, 1) if small else (16, 32, 64, 128, 256, 2)
    )
    act = nn.ReLU if small else nn.SiLU

    def apply(module, x):
        for layer in module.modules():
            if isinstance(layer, Conv) and not isinstance(layer.act, nn.Identity):
                layer.add_module("act", act())
        return fixed(module)(x)

    def block(i, o, k=1, stride=1, groups=1):
        return nn.Sequential(
            nn.Conv2d(i, o, k, stride, k // 2, groups=groups, bias=False),
            nn.BatchNorm2d(o),
            act(),
        )

    p3 = apply(
        nn.Sequential(
            Conv(3, a, 3, 2),
            Conv(a, b, 3, 2),
            C2f(b, b, 1, True),
            Conv(b, c, 3, 2),
            C2f(c, c, repeats, True),
        ),
        ramp(160 if small else 256),
    )
    p4 = apply(nn.Sequential(Conv(c, d, 3, 2), C2f(d, d, repeats, True)), p3)
    p5 = apply(nn.Sequential(Conv(d, e, 3, 2), C2f(e, e, 1, True), SPPF(e, e, 5)), p4)
    aligned = [
        apply(nn.Sequential(block(c, d), block(d, d, 3, 2)), p3),
        apply(block(d, d), p4),
        F.interpolate(
            apply(block(e, d), p5),
            size=p4.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ),
    ]
    mixer = (
        nn.Sequential(block(3 * d, 3 * d, 3, groups=3 * d), block(3 * d, d))
        if small
        else block(3 * d, d, 3)
    )
    fused = apply(mixer, torch.cat(aligned, 1))
    trace = {"p3": p3, "p4": p4, "p5": p5, "fused": fused}
    if expert.endswith("presence"):
        trace["presence"] = apply(
            nn.Sequential(nn.Linear(d, 32), act(), nn.Dropout(0.2), nn.Linear(32, 1)),
            fused.mean((2, 3)),
        )
    else:
        head = Detector(nc=1, ch=(d,))
        head.stride.fill_(16)
        decoded, raw = apply(head, [fused])
        trace.update(boxes=raw["boxes"], scores=raw["scores"], decoded=decoded[:, :4])
    return trace


def sample(trace):
    return {
        key: {
            "shape": list(t.shape),
            "values": t.flatten()[torch.linspace(0, t.numel() - 1, 7).long()].tolist(),
        }
        for key, t in trace.items()
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    samples = {
        name: sample(reference(name))
        for name in (
            "standard_detection",
            "standard_presence",
            "compact_detection",
            "compact_presence",
        )
    }
    Path(__file__).with_name("expected.json").write_text(
        json.dumps(samples, indent=2, allow_nan=False) + "\n"
    )
