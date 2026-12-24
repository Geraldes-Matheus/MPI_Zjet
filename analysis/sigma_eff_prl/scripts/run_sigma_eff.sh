#!/bin/bash
# =============================================================================
# run_sigma_eff.sh (analysis/sigma_eff_prl)
# Wrapper HTCondor para ana_sigma_eff_worker.py usando job_package.tar.gz.
#
# Uso:
#   run_sigma_eff.sh <on|off> <hepmc_eos_path> <process_id> <cluster_id>
# =============================================================================
set -e

LABEL="$1"
HEPMC_EOS="$2"
PROCESS_ID="$3"
CLUSTER_ID="$4"

if [ -z "$LABEL" ] || [ -z "$HEPMC_EOS" ] || [ -z "$PROCESS_ID" ] || [ -z "$CLUSTER_ID" ]; then
    echo "ERRO: argumentos insuficientes"
    echo "Uso: $0 <on|off> <hepmc_eos_path> <process_id> <cluster_id>"
    exit 1
fi
if [ "$LABEL" != "on" ] && [ "$LABEL" != "off" ]; then
    echo "ERRO: label deve ser 'on' ou 'off', recebido: '$LABEL'"
    exit 1
fi

JOB_TAG="${CLUSTER_ID}_${PROCESS_ID}"
OUT_PREFIX="partial_sigeff_${LABEL}_${JOB_TAG}.npz"

echo "===== SIGMA_EFF WORKER START ====="
echo "Label: $LABEL | File: $HEPMC_EOS | Job: $JOB_TAG"
date

if [ -f "worker_bootstrap.sh" ]; then
    # shellcheck disable=SC1091
    source "worker_bootstrap.sh"
elif [ -f "batch/scripts/worker_bootstrap.sh" ]; then
    # shellcheck disable=SC1091
    source "batch/scripts/worker_bootstrap.sh"
fi

python3 -c "import pyhepmc, fastjet, numpy; print('imports OK')"

OUT_DIR="${SIGMA_EFF_PARTIAL_DIR:-${OUTPUT_BASE:-./output}/partial_sigeff}"
HEPMC_XROOTD="root://eoscms.cern.ch/${HEPMC_EOS}"
HEPMC_LOCAL="input.hepmc.gz"
export SOURCE_HEPMC_PATH="$HEPMC_EOS"

echo "Copiando $HEPMC_XROOTD"
xrdcp -f "$HEPMC_XROOTD" "$HEPMC_LOCAL"
echo "Tamanho: $(ls -lh "$HEPMC_LOCAL")"

# --- Cortes e grade (iguais em todos os jobs) ---
export NJ_ABOVE_GRID="${NJ_ABOVE_GRID:-15 18 20 25 30 35 40 45 50 60}"
export JET_R="${JET_R:-0.4}"
export JET_Y_MAX="${JET_Y_MAX:-2.0}"
export USE_RAP="${USE_RAP:-1}"
export AREA_SUB="${AREA_SUB:-1}"
export RAW_MARGIN="${RAW_MARGIN:-5.0}"

echo "--- Rodando ana_sigma_eff_worker ---"
python3 -m analysis.sigma_eff_prl.src.ana_sigma_eff_worker "$HEPMC_LOCAL" "$LABEL" "$JOB_TAG"

if [ ! -f "$OUT_PREFIX" ]; then
    echo "ERRO: $OUT_PREFIX nao gerado"
    exit 1
fi
mkdir -p "$OUT_DIR"
cp "$OUT_PREFIX" "$OUT_DIR/$OUT_PREFIX"
echo "Salvo em $OUT_DIR/$OUT_PREFIX"

rm -f "$HEPMC_LOCAL" "$OUT_PREFIX"
echo "========== JOB CONCLUIDO =========="
date
