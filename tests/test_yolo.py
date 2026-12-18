import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np


class TestYolo(unittest.TestCase):
    def test_yolov8n_cpu_prediction(self):
        # Ultralytics reads these settings on first import.
        with (
            TemporaryDirectory() as config,
            patch.dict(
                "os.environ",
                YOLO_CONFIG_DIR=config,
                YOLO_OFFLINE="true",
                YOLO_AUTOINSTALL="false",
            ),
        ):
            from ultralytics import YOLO

            model = YOLO("yolov8n.yaml", task="detect")
            image = np.zeros((64, 96, 3), dtype=np.uint8)
            (result,) = model.predict(image, device="cpu", imgsz=96, verbose=False)

        self.assertEqual(result.orig_shape, image.shape[:2])
        self.assertIsNotNone(result.boxes)
