#!/bin/bash
# =============================================================================
# run_onoffmix.sh (analysis/dps_template_fit)
# Wrapper HTCondor para ana_onoffmix_worker_v2.py usando job_package.tar.gz.
# Uso: run_onoffmix.sh <on|off|mix> <hepmc_path> <process_id> <cluster_id>
# =============================================================================
set -e

LABEL="$1"
HEPMC_EOS="$2"
PROCESS_ID="$3"
CLUSTER_ID="$4"

if [ -z "$LABEL" ] || [ -z "$HEPMC_EOS" ] || [ -z "$PROCESS_ID" ] || [ -z "$CLUSTER_ID" ]; then
    echo "ERRO: argumentos insuficientes."
    echo "Uso: $0 <on|off|mix> <hepmc_path> <process_id> <cluster_id>"
    exit 1
fi
if [ "$LABEL" != "on" ] && [ "$LABEL" != "off" ] && [ "$LABEL" != "mix" ]; then
    echo "ERRO: label invalido ('$LABEL'). Use on, off ou mix."
    exit 1
fi

JOB_TAG="${CLUSTER_ID}_${PROCESS_ID}"
OUT_PREFIX="partial_onoffmix_${LABEL}_${JOB_TAG}.npz"

echo "===== ON x OFF x MIX WORKER START ====="
echo "Label: $LABEL | Arquivo: $HEPMC_EOS | Job: $JOB_TAG"
date

if [ -f "worker_bootstrap.sh" ]; then
    # shellcheck disable=SC1091
    source "worker_bootstrap.sh"
elif [ -f "batch/scripts/worker_bootstrap.sh" ]; then
    # shellcheck disable=SC1091
    source "batch/scripts/worker_bootstrap.sh"
fi

python3 -c "import pyhepmc, fastjet, numpy; print('imports OK')"

OUT_DIR="${ONOFFMIX_PARTIAL_DIR:-${OUTPUT_BASE:-./output}/partial_onoffmix}"
HEPMC_XROOTD="root://eoscms.cern.ch/${HEPMC_EOS}"
HEPMC_LOCAL="input.hepmc.gz"

xrdcp -f "$HEPMC_XROOTD" "$HEPMC_LOCAL"

if [ "$LABEL" = "mix" ]; then
    xrdcp -f "${HEPMC_XROOTD}.mix.json" "${HEPMC_LOCAL}.mix.json"
    if [ ! -s "${HEPMC_LOCAL}.mix.json" ]; then
        echo "ERRO: JSON ausente ou vazio: ${HEPMC_LOCAL}.mix.json"
        exit 1
    fi
fi

echo "--- Rodando ana_onoffmix_worker_v2 ---"
python3 -m analysis.dps_template_fit.src.ana_onoffmix_worker_v2 "$HEPMC_LOCAL" "$LABEL" "$JOB_TAG"

if [ ! -f "$OUT_PREFIX" ]; then
    echo "ERRO: $OUT_PREFIX nao gerado"
    exit 1
fi
mkdir -p "$OUT_DIR"
cp "$OUT_PREFIX" "$OUT_DIR/$OUT_PREFIX"
echo "Salvo em $OUT_DIR/$OUT_PREFIX"

rm -f "$HEPMC_LOCAL" "${HEPMC_LOCAL}.mix.json" "$OUT_PREFIX"
echo "========== JOB CONCLUIDO =========="
date
