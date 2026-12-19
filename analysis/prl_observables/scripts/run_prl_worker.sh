#!/bin/bash
# =============================================================================
# run_prl_worker.sh (analysis/prl_observables)
# Wrapper HTCondor para ana_zjets_PRL_worker.py usando job_package.tar.gz.
# Uso: run_prl_worker.sh <on|off|mix> <hepmc_eos_path> <process_id> <cluster_id>
# =============================================================================
set -e

MPI_LABEL="$1"
HEPMC_EOS="$2"
PROCESS_ID="$3"
CLUSTER_ID="$4"

if [ -z "$MPI_LABEL" ] || [ -z "$HEPMC_EOS" ] || [ -z "$PROCESS_ID" ] || [ -z "$CLUSTER_ID" ]; then
    echo "ERRO: argumentos insuficientes."
    echo "Uso: $0 <on|off|mix> <hepmc_eos_path> <process_id> <cluster_id>"
    exit 1
fi

JOB_TAG="${CLUSTER_ID}_${PROCESS_ID}"
OUT_PREFIX="partial_prl_${MPI_LABEL}_${JOB_TAG}.npz"

if [ -f "worker_bootstrap.sh" ]; then
    # shellcheck disable=SC1091
    source "worker_bootstrap.sh"
elif [ -f "batch/scripts/worker_bootstrap.sh" ]; then
    # shellcheck disable=SC1091
    source "batch/scripts/worker_bootstrap.sh"
fi

python3 -c "import pyhepmc, fastjet, numpy; print('imports OK')"

OUT_DIR="${PRL_PARTIAL_DIR:-${OUTPUT_BASE:-./output}/partial_PRL}"
HEPMC_LOCAL="input.hepmc.gz"
xrdcp -f "root://eoscms.cern.ch/${HEPMC_EOS}" "$HEPMC_LOCAL"

python3 -m analysis.prl_observables.src.ana_zjets_PRL_worker "$HEPMC_LOCAL" "$MPI_LABEL" "$JOB_TAG"

[ -f "$OUT_PREFIX" ] || { echo "ERRO: $OUT_PREFIX nao gerado"; exit 1; }
mkdir -p "$OUT_DIR"
cp "$OUT_PREFIX" "$OUT_DIR/$OUT_PREFIX"
echo "Salvo em $OUT_DIR/$OUT_PREFIX"

rm -f "$HEPMC_LOCAL" "$OUT_PREFIX"
