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
source deployment/alliance/runtime.sh
install_expert_runtime "$job"
mkdir "$job/evidence"
python="$job/venv/bin/python"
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
