#!/bin/bash
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --signal=B:TERM@180
set -euo pipefail
umask 077
: "${SLURM_TMPDIR:?}" "${SLURM_JOB_ID:?}" "${WHEELHOUSE:?}" "${EVIDENCE_ROOT:?}"
case "${1:-}" in
  smoke) [[ $# == 1 ]] || exit 2 ;;
  train|export)
    [[ $# == 3 && $2 == --expert ]] || exit 2
    case "$3" in
      standard_detection|standard_presence|compact_detection|compact_presence) ;;
      *) exit 2 ;;
    esac ;;
  *) exit 2 ;;
esac

durable=$EVIDENCE_ROOT
job=$(mktemp -d "$SLURM_TMPDIR/experts.XXXXXXXX")
mkdir -p "$durable/diagnostics"
log=$(mktemp "$durable/diagnostics/job-$SLURM_JOB_ID.XXXXXXXX")
mv "$log" "$log.log"
exec >>"$log.log" 2>&1
export YOLO_OFFLINE=true YOLO_AUTOINSTALL=false YOLO_CONFIG_DIR="$job/config"
export PYTHONNOUSERSITE=1 PYTHONPATH=src PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_CONFIG_FILE=/dev/null MPLCONFIGDIR="$job/matplotlib" CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=0
mkdir "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR" "$job/evidence"
python3.12 -m venv "$job/venv"
python="$job/venv/bin/python"
lock="$WHEELHOUSE/requirements.lock"
# One pinned distribution per line, with one or more SHA-256 wheel hashes.
if grep -Eqv '^[[:alnum:]_.-]+==[[:alnum:]_.+-]+( --hash=sha256:[a-fA-F0-9]{64})+$' "$lock"; then
    echo "invalid wheel lock"
    exit 1
fi
test -s "$lock"
"$python" -m pip install --isolated --no-index --find-links "$WHEELHOUSE" --only-binary=:all: --require-hashes -r "$lock"
"$python" -m pip check
"$python" -m pip list --format=freeze
for font in Arial.ttf Arial.Unicode.ttf; do
    cp "$WHEELHOUSE/fonts/$font" "$YOLO_CONFIG_DIR/$font"
done
(cd "$YOLO_CONFIG_DIR" && sha256sum Arial.ttf Arial.Unicode.ttf) | cmp - "$WHEELHOUSE/fonts/SHA256SUMS"
RUNTIME_DIGEST=$(cat "$lock" "$WHEELHOUSE/fonts/SHA256SUMS" | sha256sum | cut -d' ' -f1)
export RUNTIME_DIGEST
export EVIDENCE_ROOT="$job/evidence"
transfer=("$durable" "$EVIDENCE_ROOT" "$1" "${3:-}")
"$python" -m experiments.expert_baselines.alliance stage "${transfer[@]}"
# Forward the warning signal as an interrupt so the trainer can journal it.
trap 'kill -TERM "$child" 2>/dev/null || true' TERM
"$python" -m experiments.expert_baselines "$@" &
child=$!
status=0
wait "$child" || status=$?
if kill -0 "$child" 2>/dev/null; then
    wait "$child" || status=$?
fi
trap - TERM
"$python" -m experiments.expert_baselines.alliance finish "${transfer[@]}" "$status"
exit "$status"
