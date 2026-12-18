"""Single-task paths built from Ultralytics 8.4.82 YOLOv8 blocks (AGPL-3.0)."""

import copy
import math
from importlib.metadata import version

import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.modules import SPPF, C2f, Conv, Detect

from ..__main__ import CONFIG, IDS, mapping
from ..records import sha


class Fusion(nn.Module):
    def __init__(self, taps, mixer):
        super().__init__()
        width = taps[1]
        self.project = nn.ModuleList(Conv(c, width, 1) for c in taps)
        self.down = Conv(width, width, 3, 2)
        channels = 3 * width
        if mixer == "depthwise":
            self.mix = nn.Sequential(
                Conv(channels, channels, 3, g=channels), Conv(channels, width, 1)
            )
        elif mixer == "dense":
            self.mix = Conv(channels, width, 3)
        else:
            raise ValueError("unknown mixer")

    def forward(self, taps):
        p3, p4, p5 = [proj(x) for proj, x in zip(self.project, taps, strict=True)]

        def align(x):
            return F.interpolate(
                x, size=p4.shape[-2:], mode="bilinear", align_corners=False
            )

        return self.mix(torch.cat((align(self.down(p3)), p4, align(p5)), dim=1))


class SingleMap(Detect):
    # Shield construction from stock YAML parsing, which sets Detect.legacy.
    legacy = False
    xyxy = True


class Expert(nn.Module):
    def __init__(self, expert, spec, architecture):
        super().__init__()
        self.expert = expert
        self.spec = spec
        self.architecture = architecture
        self.task = spec["task"]
        activation = {"SiLU": nn.SiLU, "ReLU": nn.ReLU}[spec["activation"]]
        widths = [
            math.ceil(c * spec["width"] / 8) * 8 for c in (64, 128, 256, 512, 1024)
        ]
        if widths[2:] != spec["taps"]:
            raise ValueError("inconsistent tap widths")
        layers: list[nn.Module] = [Conv(3, widths[0], 3, 2)]
        for i, n in enumerate([3, 6, 6, 3]):
            out = widths[i + 1]
            layers.extend(
                [
                    Conv(widths[i], out, 3, 2),
                    C2f(out, out, max(1, round(n * spec["depth"])), True),
                ]
            )
        layers.append(SPPF(widths[-1], widths[-1], 5))
        self.backbone = nn.Sequential(*layers)
        self.neck = Fusion(spec["taps"], spec["mixer"])
        width = widths[3]
        head = spec["head"]
        if self.task == "detection":
            self.head = SingleMap(
                nc=head["classes"], reg_max=head["bins"], end2end=False, ch=(width,)
            )
            self.head.stride.fill_(head["stride"])
            self.head.bias_init()
        else:
            hidden = head["hidden"]
            self.head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(width, hidden),
                activation(),
                nn.Dropout(head["dropout"]),
                nn.Linear(hidden, 1),
            )
        for m in self.modules():
            if isinstance(m, Conv) and not isinstance(m.act, nn.Identity):
                m.act = activation()
            if isinstance(m, nn.BatchNorm2d):
                m.eps = 0.001
                m.momentum = 0.03

    @property
    def model(self):
        """The pinned loss reads the final head through model[-1]."""
        return (self.backbone, self.neck, self.head)

    def features(self, x):
        taps = []
        for index, layer in enumerate(self.backbone):
            x = layer(x)
            if index in (4, 6, 9):
                taps.append(x)
        return taps, self.neck(taps)

    def forward(self, x):
        _, fused = self.features(x)
        return self.head([fused] if self.task == "detection" else fused)

    def trace(self, x):
        taps, fused = self.features(x)
        trace = {"p3": taps[0], "p4": taps[1], "p5": taps[2], "fused": fused}
        if self.task == "detection":
            decoded, raw = self.head([fused])
            trace.update(
                boxes=raw["boxes"], scores=raw["scores"], decoded=decoded[:, :4]
            )
        else:
            trace["presence"] = self.head(fused)
        return trace

    def fused_copy(self):
        model = copy.deepcopy(self).eval()
        for layer in model.modules():
            if isinstance(layer, Conv):
                layer.conv = torch.nn.utils.fusion.fuse_conv_bn_eval(
                    layer.conv, layer.bn
                )
                layer.add_module("bn", nn.Identity())
        return model


def build(expert, cfg):
    if expert not in IDS or cfg["experts"][expert] != f"models/{expert}.yaml":
        raise ValueError("unknown expert or substituted architecture")
    path = CONFIG.parent / cfg["experts"][expert]
    spec = mapping(path)
    if (
        set(spec)
        != {
            "profile",
            "task",
            "size",
            "depth",
            "width",
            "activation",
            "taps",
            "mixer",
            "head",
        }
        or f"{spec['profile']}_{spec['task']}" != expert
    ):
        raise ValueError("invalid architecture")
    keys = "classes bins stride" if spec["task"] == "detection" else "hidden dropout"
    if set(spec["head"]) != set(keys.split()):
        raise ValueError("invalid head")
    return Expert(expert, spec, sha(path))


@torch.no_grad()
def profile(model):
    import thop

    probe = copy.deepcopy(model).cpu().float().eval()
    size = probe.spec["size"]
    image = torch.zeros(1, 3, size, size)
    trace = probe.trace(image)
    macs = thop.profile(probe, inputs=(image,), verbose=False)[0]
    return {
        **model.spec,
        "expert": model.expert,
        "architecture": model.architecture,
        "parameters": sum(p.numel() for p in model.parameters()),
        "precision": "FP32",
        "batch": 1,
        "shapes": {k: list(t.shape) for k, t in trace.items()},
        "flops": int(macs * 2),
        "profiler": "ultralytics-thop " + version("ultralytics-thop"),
        "convention": "unfused, two FLOPs per MAC, THOP registered operators only. Excludes functional interpolation, concatenation, decoding arithmetic and NMS.",
    }
