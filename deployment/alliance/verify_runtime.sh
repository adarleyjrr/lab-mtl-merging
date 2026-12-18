#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:15:00
# Run from the repository root on the staging host or with sbatch.
set -euo pipefail
umask 077
source deployment/alliance/runtime.sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
work=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/expert-check.XXXXXXXX")
trap 'python3.12 -c "import shutil,sys; shutil.rmtree(sys.argv[1])" "$work"' EXIT
git rev-parse HEAD
if type module >/dev/null 2>&1; then module -t list 2>&1; fi
install_expert_runtime "$work"
"$work/venv/bin/python" - <<'PY'
import sys
from importlib.metadata import distributions, version
from pathlib import Path

import cv2
import numpy as np
import polars
import thop
import torch
import torchvision
import ultralytics
import yaml
from experiments.expert_baselines import smoke, train

print(sys.version)
for module in (torch, torchvision, np, cv2, polars, ultralytics, yaml, thop):
    print(module.__name__, Path(module.__file__).relative_to(sys.prefix))
for line in Path("deployment/alliance/expert_baselines.lock").read_text().splitlines():
    package, pin = line.split()[0].split("==")
    if version(package) != pin:
        sys.exit(f"Unexpected version of {package}")
providers = [d.name.lower() for d in distributions() if d.name.lower().startswith("opencv-")]
if providers != ["opencv-python"]:
    sys.exit(f"Unexpected OpenCV providers: {providers}")
print(train.environment())
print("CUDA builds", torch.version.cuda, torchvision.version.cuda)
if torch.version.cuda != "12.4" or torchvision.version.cuda != 12040:
    sys.exit("Expected matching CUDA 12.4 builds")
if not torch.backends.cudnn.is_available():
    sys.exit("Missing cuDNN support")
image = np.arange(64 * 64 * 3, dtype=np.uint8).reshape(64, 64, 3)
np.testing.assert_array_equal(torch.from_numpy(image).numpy(), image)
np.testing.assert_array_equal(cv2.imdecode(cv2.imencode(".png", image)[1], 1), image)
if cv2.resize(image, (32, 32)).shape != (32, 32, 3) or polars.DataFrame({"x": [1, 2]}).height != 2:
    sys.exit("OpenCV or Polars check failed")
boxes = torch.tensor([[0., 0., 1., 1.]] * 2)
if torchvision.ops.nms(boxes, torch.tensor([.9, .8]), .3).tolist() != [0]:
    sys.exit("CPU NMS check failed")
print("T044 offline CPU checks passed")
PY
