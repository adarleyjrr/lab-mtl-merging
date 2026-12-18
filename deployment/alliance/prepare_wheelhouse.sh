#!/bin/bash
# Rebuild the frozen Linux wheelhouse from the repository root on a connected host.
set -euo pipefail
umask 077
: "${WHEELHOUSE:?Set WHEELHOUSE to a new external directory}"
export PYTHONPATH=src PYTHONNOUSERSITE=1 PIP_CONFIG_FILE=/dev/null
python3.12 - <<'PY'
import os, platform, sys
from pathlib import Path

root = Path(os.environ["WHEELHOUSE"]).resolve()
if root.is_relative_to(Path.cwd()):
    sys.exit("Keep the wheelhouse outside the checkout")
if (sys.platform, platform.machine(), sys.version_info[:2]) != ("linux", "x86_64", (3, 12)):
    sys.exit("Requires Linux x86-64 and Python 3.12")
PY

mkdir "$WHEELHOUSE"
mkdir "$WHEELHOUSE/fonts"
lock=deployment/alliance/expert_baselines.lock
python3.12 -m pip download --isolated --no-cache-dir --index-url https://pypi.org/simple \
    --only-binary=:all: --require-hashes --dest "$WHEELHOUSE" -r "$lock"
for font in Arial.ttf Arial.Unicode.ttf; do
    curl -fsSL --retry 2 "https://ultralytics.com/assets/$font" -o "$WHEELHOUSE/fonts/$font"
done
cp deployment/alliance/fonts.sha256 "$WHEELHOUSE/fonts/SHA256SUMS"
(cd "$WHEELHOUSE/fonts" && sha256sum -c SHA256SUMS)
# Publish the lock last. A partial download cannot pass the offline installer.
cp "$lock" "$WHEELHOUSE/requirements.lock"
