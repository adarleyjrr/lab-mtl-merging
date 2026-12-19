"""Offline regression checks for the LTDv2 experts."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

_config = tempfile.TemporaryDirectory()
os.environ.update(
    YOLO_CONFIG_DIR=_config.name, YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false"
)
FIXTURES = Path(__file__).parent / "fixtures/expert_baselines"


class EvidenceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.enterContext(patch.dict(os.environ, EVIDENCE_ROOT=str(self.root)))


class Storage(EvidenceTest):
    def test_cli(self):
        import io
        from contextlib import redirect_stderr

        from experiments.expert_baselines.__main__ import main

        for args in [
            ["score", "--out", "../escape"],
            ["score", "--out", "ok", "--other"],
            ["train", "--expert", "other"],
            ["score", "--out", "ok"],
        ]:
            msg = io.StringIO()
            with redirect_stderr(msg):
                self.assertNotEqual(main(args), 0)
            self.assertIn(args[0], msg.getvalue())
        self.assertEqual(len(list((self.root / "diagnostics").glob("*.json"))), 4)
        del os.environ["EVIDENCE_ROOT"]
        with redirect_stderr(io.StringIO()):
            self.assertNotEqual(main(["prepare"]), 0)

    def test_immutable(self):
        from experiments.expert_baselines.records import Store

        store = Store(self.root)
        store.bind({"a": 1})
        store.bind({"a": 1})
        with self.assertRaises(ValueError):
            store.bind({"a": 2})
        (self.root / "link").symlink_to(self.root.parent)
        for key in ["", "../bad", "/absolute", "link/file", "foo/../file", "a//b"]:
            with self.assertRaises(ValueError):
                store.path(key)
        ref = store.write("ok", {"test": 1})
        self.assertEqual(store.read(ref)["test"], 1)
        with self.assertRaises(FileExistsError):
            store.write("ok", {})
        path = self.root / "ok"
        path.write_text(path.read_text().replace('"test":1', '"test":2'))
        with self.assertRaises(ValueError):
            store.read("ok")
        path.write_text('{"schema":2}')
        for source in [ref, store.ref("ok")]:
            with self.assertRaises(ValueError):
                store.read(source)

    def test_yaml(self):
        from experiments.expert_baselines.__main__ import CONFIG, config

        path = self.root / "config.yaml"
        for extra in ["unknown: 1", "version: 1", "scoring: {bad: true}"]:
            path.write_text(CONFIG.read_text() + extra)
            with self.assertRaises(ValueError):
                config(path)


def fixture(name):
    return json.loads((FIXTURES / f"{name}.json").read_text())


class Scoring(EvidenceTest):
    def test_detection(self):

        import torch
        from ultralytics.engine.validator import BaseValidator
        from ultralytics.utils.metrics import box_iou, compute_ap

        from experiments.expert_baselines import scoring as s
        from experiments.expert_baselines.__main__ import config

        protocol = config()["scoring"]
        data = fixture("detection")
        native = object.__new__(BaseValidator)
        native.__dict__["iouv"] = torch.linspace(0.5, 0.95, 10)

        def match(mat):
            return BaseValidator.match_predictions(
                native, torch.zeros(mat.shape[1]), torch.zeros(mat.shape[0]), mat
            ).numpy()

        mat = torch.tensor(data["matrix"])
        self.assertEqual(s.match(mat.numpy())[:, 0].tolist(), data["matched"])
        np.testing.assert_array_equal(s.match(mat.numpy()), match(mat))
        for case in data["cases"]:
            acc = s.Detection(protocol)
            hits = []
            scores = []
            total = 0
            for labels, preds, keep, passing in case["frames"]:
                kept, decisions = acc.add(labels, preds)
                self.assertEqual(kept, keep, case["name"])
                self.assertEqual(decisions.sum(1).tolist(), passing)
                boxes = torch.tensor([preds[i][1:] for i in keep]).reshape(-1, 4)
                target = torch.tensor(labels).reshape(-1, 4)
                ref = match(box_iou(target, boxes))
                np.testing.assert_array_equal(decisions, ref)
                hits.extend(ref)
                scores.extend(preds[i][0] for i in keep)
                total += len(labels)
            result = acc.result()
            if not total:
                self.assertIsNone(result["map"])
                self.assertTrue(result["reason"])
                continue
            self.assertAlmostEqual(result["map"], case["map"], delta=1e-6)
            for metric in ("precision", "recall"):
                if metric in case:
                    self.assertAlmostEqual(result[metric], case[metric], delta=1e-6)
            if scores:
                tp = np.array(hits)[
                    np.argsort(-np.array(scores, dtype=np.float32))
                ].cumsum(0)
                for col, ap in zip(tp.T, result["ap"], strict=True):
                    expected = compute_ap(
                        (col / total).tolist(),
                        (col / np.arange(1, len(col) + 1)).tolist(),
                    )[0]
                    self.assertAlmostEqual(ap, expected, delta=1e-6)
        cap = data["cap"]
        preds = [
            np.array(cap["candidate"]) + np.array([0, 1, 0, 1, 0]) * i * cap["x_step"]
            for i in range(cap["count"])
        ]
        self.assertEqual(
            s.Detection(protocol).add([], preds)[0], list(range(cap["keep_first"]))
        )

    def test_presence(self):
        from experiments.expert_baselines.__main__ import config
        from experiments.expert_baselines.scoring import presence

        for pos, neg, counts, grid, threshold, fixed, auc in fixture("presence")[
            "cases"
        ]:
            result = presence(
                [True] * len(pos) + [False] * len(neg), pos + neg, config()["scoring"]
            )
            self.assertEqual(result["counts"], counts)
            self.assertEqual(result["winning_threshold"], threshold)
            for actual, expected in zip(
                [*result["ba"], result["fixed"], result["auc"], result["maximum"]],
                [*grid, fixed, auc, max(grid) if pos and neg else None],
                strict=True,
            ):
                if expected is None:
                    self.assertIsNone(actual)
                    self.assertTrue(result["reason"])
                else:
                    self.assertAlmostEqual(actual, expected, delta=1e-6)

    def test_geometry(self):
        import cv2
        from ultralytics.data.dataset import YOLODataset
        from ultralytics.utils.ops import xywh2xyxy

        from experiments.expert_baselines.evaluate import layout, pixels, targets

        data = fixture("geometry")
        for idx, case in enumerate(data["batches"]):
            folder = self.root / str(idx)
            folder.mkdir()
            frames = []
            for i, (h, w) in enumerate(case["hw"]):
                frames.append(
                    {
                        "frame_id": str(i),
                        "height": h,
                        "width": w,
                        "labels": [data["normalized_xywh"]],
                    }
                )
                cv2.imwrite(
                    str(folder / f"{i}.png"),
                    np.arange(h * w * 3, dtype=np.uint8).reshape(h, w, 3),
                )
                (folder / f"{i}.txt").write_text(
                    "0 " + " ".join(map(str, data["normalized_xywh"]))
                )
            for size in data["sizes"]:
                for rect in [False, True]:
                    loader = YOLODataset(
                        img_path=str(folder),
                        data={"names": ["vehicle"], "channels": 3},
                        imgsz=size,
                        batch_size=case["limit"],
                        augment=False,
                        rect=rect,
                        stride=32,
                        pad=0.5,
                    )
                    for j, (frame, geo) in enumerate(
                        layout(frames, size, case["limit"], rect)
                    ):
                        native = loader[j]
                        self.assertEqual(
                            Path(native["im_file"]).stem, frame["frame_id"]
                        )
                        self.assertEqual(
                            (geo["batch"], geo["row"]), divmod(j, case["limit"])
                        )
                        if idx == 0 and size == 256:
                            self.assertEqual(
                                geo["padded"], case["rect256" if rect else "square256"]
                            )
                        image = cv2.imread(native["im_file"])
                        np.testing.assert_array_equal(
                            pixels(image, geo),
                            native["img"].numpy().astype(np.float32) / 255,
                        )
                        xy = xywh2xyxy(native["bboxes"]).numpy() * np.array(
                            geo["padded"][::-1] * 2, dtype=np.float32
                        )
                        np.testing.assert_allclose(
                            targets(frame, geo), xy, rtol=0, atol=1e-6
                        )
                        x, y, w, h = data["normalized_xywh"]
                        orig = np.array(
                            [x - w / 2, y - h / 2, x + w / 2, y + h / 2]
                        ) * np.array(geo["original"][::-1] * 2)
                        np.testing.assert_allclose(
                            (xy[0] - geo["pad"][:2] * 2) / (geo["gains"] * 2),
                            orig,
                            atol=5e-5,
                        )

    def test_rows(self):
        from experiments.expert_baselines.evaluate import layout
        from experiments.expert_baselines.scoring import rows

        frame = {"frame_id": "9", "height": 10, "width": 10, "labels": []}
        plan = list(layout([frame], 160, 16, False))
        base = dict(schema=1, frame_id="9", **plan[0][1], detections=[])
        candidate = {
            "class": 0,
            "probability": float(np.float32(0.2)),
            "xyxy": [-2, 0, 2, 4],
        }

        def check(items):
            return list(rows([json.dumps(o) for o in items], plan, "detection"))

        self.assertEqual(len(check([base])), 1)
        self.assertEqual(len(check([dict(base, detections=[candidate])])), 1)
        bad = [
            [],
            [base, base],
            [dict(base, frame_id="7")],
            [dict(base, schema=2)],
            [dict(base, presence=0.1)],
            [dict(base, row=9)],
        ]
        for change in [
            {"class": 1},
            {"probability": 2},
            {"probability": float("nan")},
            {"xyxy": [1, 0, 0, 3]},
            {"xyxy": [1, 0, 2, 1e100]},
        ]:
            bad.append([dict(base, detections=[candidate | change])])
        for items in bad:
            with self.assertRaises(ValueError):
                check(items)

    def test_score_cli(self):
        from experiments.expert_baselines.__main__ import config, main
        from experiments.expert_baselines.evaluate import layout
        from experiments.expert_baselines.records import Store, digest

        store = Store(self.root)
        cfg = config()
        frames = [
            {
                "frame_id": str(i),
                "height": 10,
                "width": 10,
                "labels": [] if i else [[0.5, 0.5, 0.5, 0.5]],
            }
            for i in range(2)
        ]
        split = store.write(
            "splits/test/manifest.json",
            {
                "role": "test",
                "frames": frames,
                "label_digest": digest([f["labels"] for f in frames]),
            },
        )
        for expert in cfg["experts"]:
            task = expert.split("_")[1]
            run = store.write(
                f"runs/{expert}/run.json",
                {
                    "expert": expert,
                    "run_id": expert,
                    "stop": "budget",
                    "start": {
                        "key": f"starts/{expert.split('_')[0]}/pair.json",
                        "sha256": "a" * 64,
                    },
                },
            )
            selection = store.write(
                f"runs/{expert}/selection.json",
                {
                    "run": run,
                    "run_id": expert,
                    "stop": "budget",
                    "checkpoint": {
                        "key": f"runs/{expert}/states/selected/ema.pt",
                        "sha256": "b" * 64,
                    },
                },
            )
            for rect in [False, True] if expert == "standard_detection" else [False]:
                protocol = cfg["paper" if rect else "matched"]
                prefix = f"exports/{expert}/{protocol['geometry']}"
                key = f"{prefix}/predictions.jsonl"
                with store.writer(key) as f:
                    for frame, geo in layout(
                        frames,
                        256 if expert.startswith("standard") else 160,
                        protocol.get("batch", protocol.get(task)),
                        rect,
                    ):
                        payload = (
                            {"detections": []}
                            if task == "detection"
                            else {"presence": float(bool(frame["labels"]))}
                        )
                        f.write(
                            (
                                json.dumps(
                                    dict(
                                        schema=1,
                                        frame_id=frame["frame_id"],
                                        **geo,
                                        **payload,
                                    )
                                )
                                + "\n"
                            ).encode()
                        )
                store.write(
                    f"{prefix}/manifest.json",
                    {
                        "expert": expert,
                        "split": split,
                        "selection": selection,
                        "predictions": store.ref(key),
                        "protocol": digest(protocol),
                        "scoring": digest(cfg["scoring"]),
                        "geometry": digest(cfg["geometry"]),
                    },
                )
        self.assertEqual(main(["score", "--out", "scores"]), 0)
        self.assertEqual(len(list((self.root / "scores").glob("*.json"))), 5)
        self.assertNotEqual(main(["score", "--out", "scores"]), 0)
        store.path("exports/standard_detection/square/predictions.jsonl").write_bytes(
            b""
        )
        self.assertNotEqual(main(["score", "--out", "replay"]), 0)


class Architecture(EvidenceTest):
    def test_reference_and_isolation(self):
        import torch
        from ultralytics import YOLO
        from ultralytics.nn.modules import Conv, Detect

        from experiments.expert_baselines.__main__ import config
        from experiments.expert_baselines.models.experts import build, profile

        from .fixtures.expert_baselines import reference as ref

        torch.set_num_threads(1)
        cfg = config()
        expected = fixture("expected")
        stock = YOLO("yolov8n.yaml", task="detect", verbose=False)
        before = (Conv.default_act, Detect.legacy)
        for order in (list(expected), list(reversed(expected))):
            for name in order:
                model = build(name, cfg)
                kind, task = name.split("_")
                counts = ref.COUNTS[kind]
                self.assertEqual(
                    [
                        sum(t.numel() for t in m.parameters())
                        for m in (model.backbone, model.neck, model.head)
                    ],
                    [*counts[:2], counts[2 if task == "detection" else 3]],
                )
                info = profile(model)
                self.assertEqual(
                    info["parameters"],
                    {
                        "standard_detection": 2072353,
                        "standard_presence": 1925265,
                        "compact_detection": 142593,
                        "compact_presence": 81041,
                    }[name],
                )
                self.assertGreater(info["flops"], 0)
                trace = ref.reference(name)
                for key, vals in ref.sample(trace).items():
                    self.assertEqual(vals["shape"], expected[name][key]["shape"])
                    np.testing.assert_allclose(
                        vals["values"],
                        expected[name][key]["values"],
                        atol=ref.ATOL,
                        rtol=ref.RTOL,
                    )
                ref.fixed(model)
                fresh = build(name, cfg).eval()
                fresh.load_state_dict(model.state_dict(), strict=True)
                for variant in (model, fresh, model.fused_copy()):
                    with torch.no_grad():
                        result = variant.trace(ref.ramp(info["size"]))
                    self.assertEqual(result.keys(), trace.keys())
                    for key, t in result.items():
                        self.assertTrue(torch.isfinite(t).all())
                        torch.testing.assert_close(
                            t, trace[key], atol=ref.ATOL, rtol=ref.RTOL
                        )
                self.assertTrue(
                    any(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules())
                )
                self.assertEqual((Conv.default_act, Detect.legacy), before)
        other = YOLO("yolov8n.yaml", task="detect", verbose=False)
        self.assertEqual(str(stock.model), str(other.model))
        cfg["experts"]["compact_detection"] = cfg["experts"]["standard_detection"]
        with self.assertRaises(ValueError):
            build("compact_detection", cfg)

    def test_starts(self):
        import torch

        from experiments.expert_baselines.__main__ import config
        from experiments.expert_baselines.models import starts
        from experiments.expert_baselines.models.experts import build
        from experiments.expert_baselines.records import Store, state_digest

        store = Store(self.root)
        cfg = config()
        with patch("torch.hub.download_url_to_file", side_effect=AssertionError):
            with self.assertRaises(FileNotFoundError):
                starts.create(store, cfg, "standard")
            (self.root / "inputs").mkdir()
            (self.root / "inputs/yolov8n.pt").write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                starts.create(store, cfg, "standard")
        source = build("standard_detection", cfg).backbone.state_dict()
        for kind in ("standard", "compact"):
            initial = torch.get_rng_state()
            with patch.object(starts, "pretrained", return_value=source):
                pair = store.read(starts.create(store, cfg, kind))
            self.assertTrue(torch.equal(initial, torch.get_rng_state()))
            a, b = [
                starts.load(store, cfg, pair, f"{kind}_{t}")
                for t in ("detection", "presence")
            ]
            self.assertTrue(
                {t.data_ptr() for t in a.state_dict().values()}.isdisjoint(
                    t.data_ptr() for t in b.state_dict().values()
                )
            )
            self.assertNotEqual(pair["backbone"]["sha256"], pair["digest"])
            self.assertEqual(starts.guard(a, pair), starts.guard(b, pair))
            state = a.backbone.state_dict()
            self.assertEqual(
                state_digest({"module." + k: v for k, v in state.items()}),
                pair["digest"],
            )
            state["0.bn.num_batches_tracked"].add_(1)
            with self.assertRaises(ValueError):
                starts.guard(a, pair)
            state.pop("0.conv.weight")
            with self.assertRaises((ValueError, RuntimeError)):
                starts.strict(a.backbone, state)
            with self.assertRaises((ValueError, RuntimeError)):
                starts.strict(a.backbone, b.state_dict())
            with self.assertRaises(ValueError):
                starts.guard(b, dict(pair, observed={a.expert: "bad"}))


class Splits(EvidenceTest):
    def example(self):
        first = 2**53 + 7
        images = [
            {
                "id": first + i,
                "file_name": f"root/{i // 2}/clip/{i}.png",
                "height": 32,
                "width": 64,
            }
            for i in range(41)
        ]
        annotations = [
            {
                "id": i,
                "image_id": first + i,
                "category_id": 4 if i % 2 == 0 else 2,
                "bbox": [1, 2, 10, 12],
            }
            for i in range(40)
        ]
        annotations.extend(
            [
                dict(annotations[0], id=50),
                dict(annotations[0], id=51, bbox=[1, 2, 11, 12]),
            ]
        )
        return {"images": images, "annotations": annotations}

    def test_source(self):
        from experiments.expert_baselines.splits import join

        example = self.example()
        data = join(example, "train", "revision")
        self.assertEqual(len(data), 40)
        first, second = data[:2]
        self.assertEqual(first["frame_id"], str(2**53 + 7))
        self.assertEqual(first["clip"], "root/0/clip")
        self.assertEqual(first["annotation_count"], 3)
        self.assertEqual(len(first["boxes"]), 3)
        self.assertEqual(len(first["labels"]), 2)
        self.assertEqual(first["labels"][0], [6 / 64, 8 / 32, 10 / 64, 12 / 32])
        self.assertFalse(second["presence"])
        self.assertEqual(second["labels"], [])
        for change in [
            {"image_id": 9},
            {"image_id": float(2**53)},
            {"bbox": [-1, 2, 3, 4]},
            {"bbox": [0, 0, 0, 8]},
            {"bbox": [0, 0, 65, 1]},
            {"bbox": [1, 2, 3, np.nan]},
            {"category_id": 0, "bbox": [0, 0, -1, 2]},
        ]:
            bad = self.example()
            bad["annotations"][0].update(change)
            with self.assertRaises(ValueError):
                join(bad, "train", "revision")
        for field in ("images", "annotations"):
            bad = self.example()
            bad[field].append(bad[field][0])
            with self.assertRaises(ValueError):
                join(bad, "train", "revision")

    def test_split(self):
        from experiments.expert_baselines.__main__ import config
        from experiments.expert_baselines.splits import audit, join, partition, summary

        recipe = config()["split"]
        recipe["clips"] = 20
        data = join(self.example(), "train", "rev")
        val = [dict(data[0], frame_id="1", clip="independent")]
        roles = partition(data, val, recipe)
        self.assertEqual(
            [len(roles[k]) for k in ["train", "validation", "test", "pool"]],
            [2, 1, 4, 36],
        )
        self.assertEqual([f["presence"] for f in roles["train"]].count(True), 1)
        expected = {k: summary(v) for k, v in roles.items()}
        audit(roles, expected)
        for field in ("frame_id", "clip"):
            with self.assertRaises(ValueError):
                audit(
                    dict(
                        roles,
                        validation=[dict(val[0], **{field: roles["train"][0][field]})],
                    ),
                    expected,
                )
        roles["train"][0] = dict(roles["train"][0], frame_id="42")
        with self.assertRaises(ValueError):
            audit(roles, expected)

    def test_prepare(self):
        import zipfile

        import cv2

        from experiments.expert_baselines import splits
        from experiments.expert_baselines.__main__ import config
        from experiments.expert_baselines.models import starts
        from experiments.expert_baselines.records import Store, sha

        store = Store(self.root)
        cfg = config()
        train = self.example()
        valid = {
            "images": [dict(train["images"][0], id=1, file_name="other/1.png")],
            "annotations": [dict(train["annotations"][0], image_id=1)],
        }
        folder = store.fresh("inputs/ltdv2/data")
        for name, data in [("Train", train), ("Valid", valid)]:
            (folder / f"{name}.json").write_text(json.dumps(data))
        with zipfile.ZipFile(folder / "frames.zip", "w") as archive:
            for image in train["images"] + valid["images"]:
                archive.writestr(
                    "frames/" + image["file_name"],
                    cv2.imencode(".png", np.zeros((32, 64, 3), np.uint8))[1].tobytes(),
                )
        with self.assertRaises(ValueError):
            splits.prepare(store, cfg)
        cfg["source"]["files"] = {p.name: sha(p) for p in folder.iterdir()}
        cfg["split"]["clips"] = 20
        roles = splits.partition(
            splits.join(train, "train", "r"),
            splits.join(valid, "validation", "r"),
            cfg["split"],
        )
        cfg["split"]["expected"] = {k: splits.summary(v) for k, v in roles.items()}
        with patch.object(
            starts,
            "create",
            side_effect=lambda s, c, k: s.write(f"starts/{k}/pair.json", {}),
        ):
            splits.prepare(store, cfg)
            with self.assertRaises(FileExistsError):
                splits.prepare(store, cfg)
        inventory = store.read("inventory.json")
        for expert in cfg["experts"]:
            self.assertEqual(
                splits.inputs(inventory, expert)["train"], inventory["splits"]["train"]
            )
        train_ref = inventory["splits"]["train"]
        frames = splits.verify_package(store, train_ref, "train")
        from ultralytics.data.utils import verify_image_label

        from experiments.expert_baselines.evaluate import layout, targets

        for frame, geo in layout(frames, 160, 32, True):
            result = verify_image_label(
                (
                    str(store.verify(frame["image"])),
                    str(store.verify(frame["label"])),
                    "",
                    False,
                    1,
                    0,
                    0,
                    False,
                )
            )
            self.assertEqual(result[1][:, 1:].tolist(), frame["labels"])
            self.assertEqual(len(targets(frame, geo)), len(result[1]))
        self.assertEqual(store.read(inventory["splits"]["validation"])["removed"], 0)
        negative = next(f for f in frames if not f["presence"])
        path = store.verify(negative["label"])
        self.assertEqual(path.read_bytes(), b"")
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            splits.verify_package(store, train_ref, "train")


class Training(EvidenceTest):
    def setUp(self):
        super().setUp()
        import torch

        from experiments.expert_baselines.__main__ import config
        from experiments.expert_baselines.records import Store

        torch.set_num_threads(1)
        self.cfg = config()
        self.store = Store(self.root)

    def test_loss(self):
        import torch

        from experiments.expert_baselines.models.experts import build
        from experiments.expert_baselines.train import augment, loss

        recipe = self.cfg["training"]
        tiny = augment(
            np.zeros((64, 64, 3), np.uint8),
            [[0.5, 0.5, 0.0001, 0.0001]],
            160,
            self.cfg["augmentation"],
        )
        self.assertEqual(len(tiny["bboxes"]), 0)
        for task in ("detection", "presence"):
            model = build("compact_" + task, self.cfg)
            for ids in [[], [0], [0, 1, 2]]:
                batch = {
                    "img": torch.rand(3, 3, 160, 160),
                    "cls": torch.zeros(len(ids), 1),
                    "batch_idx": torch.tensor(ids),
                    "bboxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]] * len(ids)).reshape(
                        -1, 4
                    ),
                }
                output = model(batch["img"])
                total, parts = loss(model, output, batch, recipe)
                total.backward()
                self.assertEqual(len(parts), 3 if task == "detection" else 1)
                if task == "presence":
                    expected = torch.nn.functional.binary_cross_entropy_with_logits(
                        output.flatten(),
                        torch.tensor([float(i in ids) for i in range(3)]),
                        pos_weight=torch.tensor(2.0 if ids == [0] else 1.0),
                    )
                    torch.testing.assert_close(total, expected)
                elif not ids:
                    self.assertEqual(total.item(), 0.0)
                    self.assertTrue(
                        all(
                            p.grad is not None
                            for p in model.parameters()
                            if p.requires_grad
                        )
                    )
                else:
                    self.assertGreater(total.item(), 0)
            corrupt = (
                output * float("nan")
                if task == "presence"
                else dict(output, scores=output["scores"] * float("nan"))
            )
            with self.assertRaises(FloatingPointError):
                loss(model, corrupt, batch, recipe)

    def test_selection(self):
        from experiments.expert_baselines.train import replay

        def history(scores):
            return [
                {"run_id": "run", "epoch": i + 1, "fitness": v, "test": 1 - i}
                for i, v in enumerate(scores)
            ]

        for scores, epoch in [
            ([0.0] * 101, 1),
            ([0.5, 0.50000001] + [0.50000001] * 100, 2),
            ([i / 300 for i in range(300)], 300),
        ]:
            result = replay(history(scores), self.cfg["training"])
            self.assertEqual(result["selected_epoch"], epoch)
            self.assertEqual(result["score"], scores[epoch - 1])
        for scores in [[], [0.0] * 100, [0.0] * 102, [float("nan")] * 101]:
            with self.assertRaises(ValueError):
                replay(history(scores), self.cfg["training"])
        for patch_row in [{"epoch": 1}, {"epoch": 3}, {"run_id": "other"}]:
            rows = history([0.1] * 101)
            rows[1].update(patch_row)
            with self.assertRaises(ValueError):
                replay(rows, self.cfg["training"])

    def staged(self):
        import cv2

        from experiments.expert_baselines import train
        from experiments.expert_baselines.models import starts
        from experiments.expert_baselines.records import digest
        from experiments.expert_baselines.splits import inputs

        self.cfg["training"]["epochs"] = 2
        start = starts.create(self.store, self.cfg, "compact")
        splits = {}
        for role in ("train", "validation"):
            frames = []
            for i in range(3):
                name = f"splits/{role}/images/{i}.png"
                label = f"splits/{role}/labels/{i}.txt"
                with self.store.writer(name) as f:
                    f.write(
                        cv2.imencode(".png", np.full((32, 64, 3), 60 * i, np.uint8))[
                            1
                        ].tobytes()
                    )
                with self.store.writer(label) as f:
                    f.write(b"0 0.5 0.5 0.25 0.25\n" if i else b"")
                frames.append(
                    {
                        "schema": 1,
                        "frame_id": str(i),
                        "image": self.store.ref(name),
                        "filename": name,
                        "label": self.store.ref(label),
                        "labels": [[0.5, 0.5, 0.25, 0.25]] if i else [],
                        "presence": bool(i),
                        "height": 32,
                        "width": 64,
                        "boxes": [[24, 12, 16, 8]] if i else [],
                    }
                )
            from experiments.expert_baselines.splits import summary

            splits[role] = self.store.write(
                f"splits/{role}/manifest.json",
                {
                    "frames": frames,
                    "role": role,
                    "positive": 2,
                    "negative": 1,
                    "count": 3,
                    "membership": summary(frames)[-1],
                    "label_digest": digest([f["labels"] for f in frames]),
                    "source_digest": digest([f["boxes"] for f in frames]),
                },
            )
        inventory = {
            "splits": splits,
            "starts": {"compact": start},
            "configuration": digest(self.cfg),
        }
        self.store.write("inventory.json", inventory)
        expert = "compact_presence"
        with self.assertRaises(FileNotFoundError):
            train.run(self.store, self.cfg, expert, "cpu")
        self.store.write(
            "smoke/pass.json",
            {
                "passed": True,
                "environment": train.environment(),
                "config": digest(self.cfg),
                "inputs": {i: inputs(inventory, expert) for i in self.cfg["experts"]},
                "checks": dict.fromkeys(self.cfg["experts"], True),
            },
        )
        return expert

    def test_resume(self):
        from experiments.expert_baselines import train
        from experiments.expert_baselines.models import starts

        expert = self.staged()
        original = self.store.path

        def restrict(key):
            if "test" in key or "detection.pt" in key:
                raise AssertionError("forbidden access")
            return original(key)

        self.enterContext(patch.object(self.store, "path", side_effect=restrict))
        validate = train.validate
        calls = []

        def interrupt(*args):
            calls.append(1)
            if len(calls) > 1:
                raise KeyboardInterrupt
            return validate(*args)

        with (
            patch.object(train, "validate", side_effect=interrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            train.run(self.store, self.cfg, expert, "cpu")
        folder = f"runs/{expert}"
        self.assertFalse(original(folder + "/selection.json").exists())
        self.assertTrue(list(original(folder + "/attempts").glob("*incomplete.json")))
        train.run(self.store, self.cfg, expert, "cpu")
        selected = self.store.read(folder + "/selection.json")
        self.assertEqual(selected["completed_epochs"], 2)
        self.assertEqual(len(list(original(folder + "/epochs").glob("*.json"))), 2)
        self.assertEqual(self.store.read(folder + "/epochs/001.json")["coverage"], 3)
        self.assertTrue(starts.read_state(self.store, selected["checkpoint"]))
        with self.assertRaises(FileExistsError):
            train.run(self.store, self.cfg, expert, "cpu")

    def test_staged_detection_recovery(self):
        from experiments.expert_baselines import alliance, train
        from experiments.expert_baselines.records import Store

        self.staged()
        expert = "compact_detection"
        self.enterContext(patch.object(alliance, "config", return_value=self.cfg))
        self.enterContext(patch.object(alliance, "check_runtime"))
        scratch = Store(self.store.fresh("first"))
        alliance.stage(self.store, scratch, "train", expert)
        self.assertFalse(scratch.path("splits/test").exists())
        self.assertFalse(scratch.path("starts/compact/compact_presence.pt").exists())
        original = train.validate

        def validate(*args):
            if scratch.path("runs/compact_detection/epochs/001.json").exists():
                raise KeyboardInterrupt
            return original(*args)

        with (
            patch.object(train, "validate", side_effect=validate),
            self.assertRaises(KeyboardInterrupt),
        ):
            train.run(scratch, self.cfg, expert, "cpu")
        alliance.finish(scratch, self.store, "train", expert, 1)
        retry = Store(self.store.fresh("retry"))
        alliance.stage(self.store, retry, "train", expert)
        train.run(retry, self.cfg, expert, "cpu")
        alliance.finish(retry, self.store, "train", expert, 0)
        selection = self.store.read("runs/compact_detection/selection.json")
        self.assertEqual(selection["completed_epochs"], 2)
        self.store.verify(selection["checkpoint"])
        with self.assertRaises(FileNotFoundError):
            alliance.stage(
                self.store, Store(self.store.fresh("denied")), "export", expert
            )

    def test_setup_guard_and_optimizer(self):
        from experiments.expert_baselines import train
        from experiments.expert_baselines.models import starts

        self.staged()
        pair = self.store.read("starts/compact/pair.json")
        model = starts.load(self.store, self.cfg, pair, "compact_detection")
        trainer = train.Trainer(model, pair, self.cfg, "cpu")
        groups = trainer.optimizer.param_groups
        self.assertEqual([g["weight_decay"] for g in groups], [0.0, 0.0005, 0.0])
        self.assertTrue(all(g["nesterov"] and g["momentum"] == 0.937 for g in groups))
        self.assertEqual(trainer.schedule(0, 100), 1)
        self.assertEqual(groups[0]["lr"], 0.1)
        self.assertEqual(trainer.schedule(300, 100), 4)
        model.backbone.state_dict()["0.bn.running_var"].add_(1)
        with self.assertRaises(ValueError):
            train.Trainer(model, pair, self.cfg, "cpu")


class Deployment(EvidenceTest):
    def test_runtime_lock(self):
        import subprocess

        folder = Path("deployment/alliance")
        for script in folder.glob("*.sh"):
            subprocess.run(["bash", "-n", str(script)], check=True)
        packages = {}
        for line in (folder / "expert_baselines.lock").read_text().splitlines():
            self.assertRegex(
                line, r"^[a-z0-9.-]+==[a-z0-9.+-]+ --hash=sha256:[a-f0-9]{64}$"
            )
            name, pin = line.split()[0].split("==")
            self.assertNotIn(name, packages)
            packages[name] = pin
        for path in (
            "requirements/base.txt",
            "requirements/models/yolo.txt",
            "experiments/expert_baselines/requirements.txt",
        ):
            for line in Path(path).read_text().splitlines():
                if "==" in line:
                    name, pin = line.split("==")
                    self.assertEqual(packages[name.lower()], pin)
        self.assertEqual(
            [p for p in packages if p.startswith("opencv-")], ["opencv-python"]
        )
        (self.root / "requirements.lock").write_text("changed\n")
        result = subprocess.run(
            ["bash", str(folder / "verify_runtime.sh")],
            env={
                **os.environ,
                "WHEELHOUSE": str(self.root),
                "SLURM_TMPDIR": str(self.root),
            },
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("differ", result.stdout + result.stderr)
        self.assertEqual(list(self.root.iterdir()), [self.root / "requirements.lock"])

    def test_launcher_failure(self):
        import subprocess

        job = Path("deployment/alliance/expert_baselines.slurm")
        subprocess.run(["bash", "-n", str(job)], check=True)
        wheels = self.root / "wheels"
        wheels.mkdir()
        env = {
            **os.environ,
            "SLURM_TMPDIR": str(self.root),
            "WHEELHOUSE": str(wheels),
            "SLURM_JOB_ID": "17",
        }
        (wheels / "requirements.lock").write_bytes(
            job.with_suffix(".lock").read_bytes()
        )
        stub = self.root / "python3.12"
        stub.write_text("""#!/bin/bash
if [[ $1 == -m && $2 == venv ]]; then
    mkdir -p "$3/bin"
    cp "$0" "$3/bin/python"
    exit 0
fi
if [[ $1 == -m && $2 == pip && $3 == install ]]; then
    echo "simulated installation failure"
    exit 19
fi
exit 27
""")
        stub.chmod(0o755)
        env["PATH"] = str(self.root) + os.pathsep + env["PATH"]
        result = subprocess.run(
            ["bash", str(job), "smoke"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue(
            any(
                "simulated installation failure" in p.read_text()
                for p in (self.root / "diagnostics").rglob("*.log")
            )
        )
        self.assertFalse((self.root / "smoke/pass.json").exists())

    def test_stage_and_publish(self):
        from experiments.expert_baselines import alliance
        from experiments.expert_baselines.records import Store

        src = Store(self.root)
        dest = Store(src.fresh("scratch"))
        for key in (
            "splits/test/manifest.json",
            "starts/compact/compact_detection.pt",
            "runs/compact_presence/selection.json",
            "smoke/weights.pt",
        ):
            ref = src.write(key, {})
            with self.assertRaises(ValueError):
                alliance.stage_file(src, dest, ref, "train", "compact_presence")
        ref = src.write("splits/train/manifest.json", {})
        alliance.stage_file(src, dest, ref, "train", "compact_presence")
        dest.verify(ref)
        with self.assertRaises(ValueError):
            alliance.stage_file(src, dest, ref, "export", "compact_presence")
        dest.write("smoke/pass.json", {"passed": True})
        with (
            patch("shutil.copyfile", return_value=None),
            self.assertRaises((OSError, ValueError)),
        ):
            alliance.publish(dest, src, "smoke")
        self.assertFalse(src.path("smoke/pass.json").exists())
        alliance.publish(dest, src, "smoke")
        src.verify(dest.ref("smoke/pass.json"))

    def test_smoke(self):
        import torch

        from experiments.expert_baselines import smoke, train
        from experiments.expert_baselines.__main__ import config
        from experiments.expert_baselines.models import starts
        from experiments.expert_baselines.models.experts import build
        from experiments.expert_baselines.records import Store

        torch.set_num_threads(1)
        cfg = config()
        store = Store(self.root)
        store.write(
            "inventory.json",
            {
                "configuration": "changed",
                "starts": {"compact": {}},
                "splits": {"train": {}, "validation": {}},
            },
        )
        store.write("smoke/pass.json", {"passed": True})
        with self.assertRaises(ValueError):
            train.preflight(store, cfg, "compact_presence")
        baseline = {
            "logits": torch.ones(2),
            "loss": torch.ones(1),
            "components": torch.ones(3),
        }
        _, warnings = smoke.compare(
            baseline,
            dict(baseline, components=torch.full((3,), 1.015)),
            cfg["amp_check"],
        )
        self.assertEqual(warnings, {})
        for key, value in (
            ("logits", torch.ones(1)),
            ("loss", torch.tensor([float("nan")])),
            ("components", torch.full((3,), float("inf"))),
        ):
            with self.assertRaises(FloatingPointError):
                smoke.compare(
                    baseline, dict(baseline, **{key: value}), cfg["amp_check"]
                )
        with self.assertLogs(smoke.__name__, level="WARNING") as log:
            errors, warnings = smoke.compare(
                {
                    "presence_logits": torch.ones(2),
                    "loss": torch.tensor(1.0),
                    "components": torch.ones(3),
                },
                {
                    "presence_logits": torch.tensor([1.0, 1.5]),
                    "loss": torch.tensor(2.0),
                    "components": torch.full((3,), 1.022),
                },
                cfg["amp_check"],
                expert="compact_presence",
            )
        self.assertIn("compact_presence", log.output[0])
        self.assertEqual(errors["presence_logits"], 0.5)
        self.assertEqual(warnings["presence_logits"]["count"], 1)
        self.assertEqual(warnings["presence_logits"]["index"], [1])
        self.assertEqual(warnings["loss"]["index"], [])
        self.assertEqual(warnings["components"]["count"], 3)
        model = build("compact_presence", cfg)
        batch = {"img": torch.rand(2, 3, 160, 160), "batch_idx": torch.tensor([0])}
        original = train.rng_state("cpu")
        result = smoke.step(model, batch, cfg, False)
        self.assertTrue(torch.isfinite(result["loss"]).all())
        train.restore_rng(original)
        with (
            patch.object(torch.optim.SGD, "step", return_value=None),
            self.assertRaises(FloatingPointError),
        ):
            smoke.step(model, batch, cfg, False)
        with (
            patch.object(starts, "read_state", return_value={}),
            self.assertRaises(ValueError),
        ):
            smoke.reload(store, model, cfg)
        with self.assertRaises(ValueError):
            from experiments.expert_baselines.records import selectable

            selectable(
                {"status": "smoke", "checkpoint": {"key": "smoke/check.pt"}},
                "compact_presence",
            )


class ArchiveImport(EvidenceTest):
    def archive(self, extra=None):
        import io
        import tarfile

        import cv2

        from experiments.expert_baselines.yolo_archive import ROOTS

        source = self.root / "source.tar"
        with tarfile.open(source, "w") as tar:

            def add(name, raw):
                info = tarfile.TarInfo("./" + name)
                info.size = len(raw)
                tar.addfile(info, io.BytesIO(raw))

            for i, ((root, split), role) in enumerate(ROOTS.items()):
                for j in range(2):
                    stem = f"frames_20200101_clip_{i}_1234_image_{j:04}"
                    prefix = f"{root}/{split}"
                    add(
                        f"{prefix}/labels/{stem}.txt",
                        b"0 0.5 0.5 0.25 0.25\n" * 2 if j else b"",
                    )
                    add(
                        f"{prefix}/images/{stem}.jpg",
                        cv2.imencode(".jpg", np.zeros((32, 64, 3), np.uint8))[
                            1
                        ].tobytes(),
                    )
                add(f"{prefix}/labels.cache", b"ignored")
                add(f"{prefix}/images/._{stem}.jpg", b"ignored")
                add(f"{prefix}/.DS_Store", b"ignored")
            if extra:
                add(*extra)
        return source

    def test_import_and_stage(self):
        from experiments.expert_baselines import alliance, splits
        from experiments.expert_baselines import yolo_archive as adapter
        from experiments.expert_baselines.__main__ import config
        from experiments.expert_baselines.models import starts
        from experiments.expert_baselines.records import Store

        store = Store(self.root)
        cfg = config()
        for role in ("train", "validation", "test"):
            cfg["split"]["expected"][role][:3] = [2, 1, 1]
        source = self.archive()
        adapter.convert(source, store)
        with self.assertRaises(FileExistsError):
            adapter.convert(source, store)

        with self.assertRaisesRegex(ValueError, "frames/positive/negative"):
            adapter.prepare(store, config())
        with self.assertRaises(FileNotFoundError):
            adapter.prepare(store, cfg)
        self.assertFalse(store.path("splits").exists())
        cfg["source"]["yolov8n"] = store.write("inputs/yolov8n.pt", {})["sha256"]

        def fake_start(store, cfg, kind):
            prefix = f"starts/{kind}"
            return store.write(
                prefix + "/pair.json",
                {
                    "backbone": store.write(prefix + "/backbone.pt", {}),
                    "models": {
                        name: {"initial": store.write(prefix + "/" + name + ".pt", {})}
                        for name in cfg["experts"]
                        if name.startswith(kind)
                    },
                },
            )

        with patch.object(starts, "create", side_effect=fake_start):
            adapter.prepare(store, cfg)
        inventory = store.read("inventory.json")
        store.write("smoke/pass.json", {"passed": True})
        local = Store(store.fresh("scratch"))
        with (
            patch.object(alliance, "check_runtime"),
            patch.object(alliance, "config", return_value=cfg),
            patch("experiments.expert_baselines.train.preflight"),
        ):
            alliance.stage(store, local, "train", "compact_presence")
        self.assertFalse(local.path("splits/test").exists())
        self.assertFalse(local.path("archives/test.tar").exists())
        for role in ("train", "validation"):
            ref = inventory["splits"][role]
            self.assertEqual(store.read(ref)["removed"], 1)
            frames = splits.verify_package(local, ref, role)
            self.assertEqual([len(f["labels"]) for f in frames], [0, 1])
            self.assertEqual(
                local.verify(frames[1]["label"]).read_bytes(),
                b"0 0.5 0.5 0.25 0.25\n" * 2,
            )
        smoke = Store(store.fresh("smoke-scratch"))
        with (
            patch.object(alliance, "check_runtime"),
            patch.object(alliance, "config", return_value=cfg),
        ):
            alliance.stage(store, smoke, "smoke", None)
        self.assertFalse(smoke.path("archives").exists())
        self.assertFalse(smoke.path("splits/test").exists())
        self.assertEqual(len(list(smoke.path("splits/train/images").iterdir())), 2)
        store.path("archives/train.tar").write_bytes(b"bad")
        with self.assertRaises(ValueError):
            adapter.unpack(
                store,
                Store(store.fresh("retry")),
                "train",
                store.read(inventory["splits"]["train"]),
                frames,
            )

    def test_invalid_archives(self):
        from experiments.expert_baselines import yolo_archive as adapter
        from experiments.expert_baselines.records import Store

        store = Store(self.root)
        root = "ltdv2_vehicle_6p25_yolo_train_val"
        for name in [
            "../bad",
            f"{root}/train/images/frames_20200101_clip_0_1234_image_0001.jpg",
            f"{root}/val/labels/frames_20200101_clip_0_1234_image_0009.txt",
            f"{root}/train/labels/frames_20200101_clip_0_1234_image_0005.txt",
        ]:
            with self.assertRaises(ValueError):
                adapter.convert(self.archive((name, b"")), store)
            self.assertFalse(store.path("archives").exists())
