# Sourced from the repository root by CPU verification and single-GPU jobs.
install_expert_runtime() {
    local work=$1 lock=deployment/alliance/expert_baselines.lock
    : "${WHEELHOUSE:?}"
    cmp "$lock" "$WHEELHOUSE/requirements.lock"
    export YOLO_OFFLINE=true YOLO_AUTOINSTALL=false YOLO_CONFIG_DIR="$work/config"
    export PYTHONNOUSERSITE=1 PYTHONPATH=src PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1
    export PIP_CONFIG_FILE=/dev/null MPLCONFIGDIR="$work/matplotlib" CUBLAS_WORKSPACE_CONFIG=:4096:8
    export PYTHONHASHSEED=0
    mkdir "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"
    python3.12 -m venv "$work/venv"
    local python="$work/venv/bin/python"
    "$python" -m pip install --isolated --no-index --find-links "$WHEELHOUSE" \
        --only-binary=:all: --require-hashes -r "$lock"
    "$python" -m pip check
    "$python" -m pip list --format=freeze
    cmp deployment/alliance/fonts.sha256 "$WHEELHOUSE/fonts/SHA256SUMS"
    cp "$WHEELHOUSE/fonts/Arial.ttf" "$WHEELHOUSE/fonts/Arial.Unicode.ttf" "$YOLO_CONFIG_DIR/"
    (cd "$YOLO_CONFIG_DIR" && sha256sum Arial.ttf Arial.Unicode.ttf) | cmp - deployment/alliance/fonts.sha256
    RUNTIME_DIGEST=$(cat "$lock" deployment/alliance/fonts.sha256 | sha256sum | cut -d' ' -f1)
    export RUNTIME_DIGEST
    echo "Runtime SHA-256 $RUNTIME_DIGEST"
}
