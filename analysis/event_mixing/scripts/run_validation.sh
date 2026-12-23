#!/bin/bash
# =============================================================================
# run_validation.sh (analysis/event_mixing)
# Wrapper HTCondor para os workers de validacao (zside|dijet|combined|mixcheck).
#
# Uso:
#   run_validation.sh <zside|dijet|combined|mixcheck> <label> <hepmc_path> <process_id> <cluster_id>
# =============================================================================
set -e

WORKER="$1"
LABEL="$2"
HEPMC_EOS="$3"
PROCESS_ID="$4"
CLUSTER_ID="$5"

if [ -z "$WORKER" ] || [ -z "$LABEL" ] || [ -z "$HEPMC_EOS" ] || [ -z "$PROCESS_ID" ] || [ -z "$CLUSTER_ID" ]; then
    echo "ERRO: argumentos insuficientes."
    echo "Uso: $0 <zside|dijet|combined|mixcheck> <label> <hepmc_path> <process_id> <cluster_id>"
    exit 1
fi

case "$WORKER" in
    zside|dijet|combined|mixcheck) ;;
    *) echo "ERRO: worker desconhecido '$WORKER'. Use zside, dijet, combined ou mixcheck."; exit 1 ;;
esac

JOB_TAG="${CLUSTER_ID}_${PROCESS_ID}"
OUT_PREFIX="partial_val_${WORKER}_${LABEL}_${JOB_TAG}.npz"

echo "===== VALIDATION WORKER START ====="
echo "Worker: $WORKER | Label: $LABEL | File: $HEPMC_EOS | Job: $JOB_TAG"
date

if [ -f "worker_bootstrap.sh" ]; then
    # shellcheck disable=SC1091
    source "worker_bootstrap.sh"
elif [ -f "batch/scripts/worker_bootstrap.sh" ]; then
    # shellcheck disable=SC1091
    source "batch/scripts/worker_bootstrap.sh"
fi

python3 -c "import pyhepmc, fastjet, numpy; print('imports OK')"

OUT_BASE="${OUTPUT_BASE:-./output}/event_mixing"
OUT_PARTIAL="${OUT_BASE}/partial_val_${WORKER}"

HEPMC_LOCAL="input.hepmc.gz"
xrdcp -f "root://eoscms.cern.ch/${HEPMC_EOS}" "$HEPMC_LOCAL"

if [ "$WORKER" = "dijet" ] && [ "$LABEL" = "dijet" ]; then
    xrdcp -f "root://eoscms.cern.ch/${HEPMC_EOS}.xsec.json" "${HEPMC_LOCAL}.xsec.json"
fi
if [ "$LABEL" = "mix" ]; then
    if [ "$WORKER" = "dijet" ] || [ "$WORKER" = "mixcheck" ]; then
        xrdcp -f "root://eoscms.cern.ch/${HEPMC_EOS}.mix.json" "${HEPMC_LOCAL}.mix.json"
    else
        xrdcp -f "root://eoscms.cern.ch/${HEPMC_EOS}.mix.json" "${HEPMC_LOCAL}.mix.json" || true
    fi
fi

echo "--- Rodando val_${WORKER}_worker ---"
python3 -m "analysis.event_mixing.src.val_${WORKER}_worker" "$HEPMC_LOCAL" "$LABEL" "$JOB_TAG"

if [ ! -f "$OUT_PREFIX" ]; then
    echo "ERRO: $OUT_PREFIX nao gerado"
    exit 1
fi
mkdir -p "$OUT_PARTIAL"
cp "$OUT_PREFIX" "$OUT_PARTIAL/$OUT_PREFIX"
echo "Salvo em $OUT_PARTIAL/$OUT_PREFIX"

rm -f "$HEPMC_LOCAL" "${HEPMC_LOCAL}.xsec.json" "${HEPMC_LOCAL}.mix.json" "$OUT_PREFIX"
echo "========== JOB CONCLUIDO =========="
date
