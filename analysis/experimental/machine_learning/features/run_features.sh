#!/bin/bash
# =============================================================================
# run_features.sh (analysis/experimental/machine_learning/features)
# Wrapper HTCondor para ana_zjets_features_worker.py.
# Preserva TANTO partial_prd_*.npz QUANTO ntuple_features_*.npz.
# =============================================================================
set -e

MPI_LABEL="$1"
HEPMC_EOS="$2"
PROCESS_ID="$3"
CLUSTER_ID="$4"

if [ -z "$MPI_LABEL" ] || [ -z "$HEPMC_EOS" ] || [ -z "$PROCESS_ID" ] || [ -z "$CLUSTER_ID" ]; then
    echo "Uso: $0 <on|off> <hepmc_eos_path> <process_id> <cluster_id>"
    exit 1
fi

JOB_TAG="${CLUSTER_ID}_${PROCESS_ID}"

if [ -f "worker_bootstrap.sh" ]; then
    # shellcheck disable=SC1091
    source "worker_bootstrap.sh"
elif [ -f "batch/scripts/worker_bootstrap.sh" ]; then
    # shellcheck disable=SC1091
    source "batch/scripts/worker_bootstrap.sh"
fi

OUT_DIR="${ML_FEATURES_DIR:-${OUTPUT_BASE:-./output}/ml_features}"
HEPMC_LOCAL="input.hepmc.gz"
xrdcp -f "root://eoscms.cern.ch/${HEPMC_EOS}" "$HEPMC_LOCAL"

python3 -m analysis.experimental.machine_learning.features.ana_zjets_features_worker \
    "$HEPMC_LOCAL" "$MPI_LABEL" "$JOB_TAG"

PARTIAL_PRD="partial_prd_${MPI_LABEL}_${JOB_TAG}.npz"
NTUPLE_FEAT="ntuple_features_${MPI_LABEL}_${JOB_TAG}.npz"

mkdir -p "$OUT_DIR"
[ -f "$PARTIAL_PRD" ] && cp "$PARTIAL_PRD" "$OUT_DIR/$PARTIAL_PRD"
[ -f "$NTUPLE_FEAT" ] && cp "$NTUPLE_FEAT" "$OUT_DIR/$NTUPLE_FEAT"

rm -f "$HEPMC_LOCAL" "$PARTIAL_PRD" "$NTUPLE_FEAT"
