#!/bin/bash
# =============================================================================
# run_prd_worker.sh (analysis/prd_observables)
# Wrapper HTCondor para workers PRD (mpi | cplots) usando job_package.tar.gz.
# Uso: run_prd_worker.sh <mpi|cplots> <on|off> <hepmc_eos_path> <process_id> <cluster_id>
# =============================================================================
set -e

MODE="$1"
MPI_LABEL="$2"
HEPMC_EOS="$3"
PROCESS_ID="$4"
CLUSTER_ID="$5"

if [ -z "$MODE" ] || [ -z "$MPI_LABEL" ] || [ -z "$HEPMC_EOS" ] || [ -z "$PROCESS_ID" ] || [ -z "$CLUSTER_ID" ]; then
    echo "ERRO: argumentos insuficientes."
    echo "Uso: $0 <mpi|cplots> <on|off> <hepmc_eos_path> <process_id> <cluster_id>"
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

python3 -c "import pyhepmc, fastjet, numpy; print('imports OK')"

OUT_BASE="${OUTPUT_BASE:-./output}"
case "$MODE" in
    mpi)
        WORKER_MOD="analysis.prd_observables.src.ana_zjets_MPIobs_prd_worker"
        OUT_PREFIX="partial_prd_${MPI_LABEL}_${JOB_TAG}.npz"
        OUT_DIR="${PRD_PARTIAL_DIR:-${OUT_BASE}/partial_prd}"
        ;;
    cplots)
        WORKER_MOD="analysis.prd_observables.src.ctrl_plots_worker"
        OUT_PREFIX="ctrl_${MPI_LABEL}_${JOB_TAG}.npz"
        OUT_DIR="${CPLOT_PARTIAL_DIR:-${OUT_BASE}/ctrl_partial}"
        ;;
    *)
        echo "ERRO: MODE invalido '$MODE' (use mpi ou cplots)."
        exit 1
        ;;
esac

HEPMC_LOCAL="input.hepmc.gz"
xrdcp -f "root://eoscms.cern.ch/${HEPMC_EOS}" "$HEPMC_LOCAL"

python3 -m "$WORKER_MOD" "$HEPMC_LOCAL" "$MPI_LABEL" "$JOB_TAG"

[ -f "$OUT_PREFIX" ] || { echo "ERRO: $OUT_PREFIX nao gerado"; exit 1; }
mkdir -p "$OUT_DIR"
cp "$OUT_PREFIX" "$OUT_DIR/$OUT_PREFIX"
echo "Salvo em $OUT_DIR/$OUT_PREFIX"

rm -f "$HEPMC_LOCAL" "$OUT_PREFIX"
