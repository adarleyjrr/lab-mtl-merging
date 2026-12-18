"""Prepare once, then verify each independent model before its first update."""

import torch

from ..records import state_digest
from .experts import build, profile


def pretrained(store, cfg):
    key = "inputs/yolov8n.pt"
    path = store.verify({"key": key, "sha256": cfg["source"]["yolov8n"]})
    # Only the SHA-pinned official checkpoint contains a pickled module.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return checkpoint["model"].float().model[:10].state_dict()


def strict(module, state):
    expected = module.state_dict()
    if state.keys() != expected.keys() or any(
        v.dtype != expected[k].dtype or v.shape != expected[k].shape
        for k, v in state.items()
    ):
        raise ValueError("incompatible state")
    module.load_state_dict(state, strict=True)


def save(store, key, state):
    with store.writer(key) as f:
        torch.save(state, f)
    return store.ref(key)


def read_state(store, ref):
    return torch.load(store.verify(ref), map_location="cpu", weights_only=True)


def guard(model, pair):
    actual = state_digest(model.backbone.state_dict())
    names = {f"{pair['profile']}_{task}" for task in ("detection", "presence")}
    if (
        model.expert not in names
        or set(pair["observed"]) != names
        or set(pair["observed"].values()) != {actual}
        or actual != pair["digest"]
    ):
        raise ValueError("backbone differs from source or peer")
    return actual


def load(store, cfg, pair, expert):
    model = build(expert, cfg)
    entry = pair["models"][expert]
    if model.architecture != entry["profile"]["architecture"]:
        raise ValueError("changed architecture")
    backbone = read_state(store, pair["backbone"])
    if state_digest(backbone) != pair["digest"]:
        raise ValueError("changed source state")
    strict(model.backbone, backbone)
    strict(model, read_state(store, entry["initial"]))
    guard(model, pair)
    return model


def create(store, cfg, kind):
    prefix = f"starts/{kind}"
    seed = cfg["start"]["seed"]
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())
        det = build(f"{kind}_detection", cfg)
        cls = build(f"{kind}_presence", cfg)
        if kind == "standard":
            source = pretrained(store, cfg)
            origin = {"source": "yolov8n-v8.4.0", "sha256": cfg["source"]["yolov8n"]}
        else:
            source = det.backbone.state_dict()
            origin = {
                "source": "CPU detector",
                "torch": str(torch.__version__),
                "seed": seed,
            }
        pair = {
            "profile": kind,
            "recipe": cfg["start"],
            "origin": origin,
            "digest": state_digest(source),
            "backbone": save(store, f"{prefix}/backbone.pt", source),
            "models": {},
            "observed": {},
        }
        for model in (det, cls):
            strict(model.backbone, source)
            name = model.expert
            pair["observed"][name] = state_digest(model.backbone.state_dict())
            pair["models"][name] = {
                "profile": profile(model),
                "initial": save(store, f"{prefix}/{name}.pt", model.state_dict()),
            }
        left, right = [load(store, cfg, pair, m.expert) for m in (det, cls)]
        ptrs = {v.data_ptr() for v in left.state_dict().values()}
        if any(v.data_ptr() in ptrs for v in right.state_dict().values()):
            raise ValueError("shared storage")
        return store.write(f"{prefix}/pair.json", pair)
