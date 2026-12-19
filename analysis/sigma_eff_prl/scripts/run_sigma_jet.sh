#!/bin/bash
# =============================================================================
# run_sigma_jet.sh (analysis/sigma_eff_prl)
# Wrapper HTCondor para sigma_jet_worker.py usando job_package.tar.gz.
#
# Uso:
#   run_sigma_jet.sh <hepmc_path> <process_id> <cluster_id>
# =============================================================================
set -e

HEPMC_EOS="$1"
PROCESS_ID="$2"
CLUSTER_ID="$3"

if [ -z "$HEPMC_EOS" ] || [ -z "$PROCESS_ID" ] || [ -z "$CLUSTER_ID" ]; then
    echo "ERRO: argumentos insuficientes."
    echo "Uso: $0 <hepmc_path> <process_id> <cluster_id>"
    exit 1
fi

JOB_TAG="${CLUSTER_ID}_${PROCESS_ID}"
ORIG_NAME=$(basename "$HEPMC_EOS")
STEM="${ORIG_NAME%.hepmc.gz}"
STEM="${STEM%.hepmc}"
OUT_PREFIX="partial_sjet_${STEM}.npz"

echo "===== SIGMA_JET WORKER START ====="
echo "Arquivo: $HEPMC_EOS | Job: $JOB_TAG"
date

if [ -f "worker_bootstrap.sh" ]; then
    # shellcheck disable=SC1091
    source "worker_bootstrap.sh"
elif [ -f "batch/scripts/worker_bootstrap.sh" ]; then
    # shellcheck disable=SC1091
    source "batch/scripts/worker_bootstrap.sh"
fi

python3 -c "import pyhepmc, fastjet, numpy; print('imports OK')"

OUT_DIR="${SIGMA_JET_PARTIAL_DIR:-${OUTPUT_BASE:-./output}/partial_sjet}"
HEPMC_XROOTD="root://eoscms.cern.ch/${HEPMC_EOS}"
HEPMC_LOCAL="input.hepmc.gz"

echo "Copiando $HEPMC_XROOTD"
xrdcp -f "$HEPMC_XROOTD" "$HEPMC_LOCAL"
echo "Tamanho: $(ls -lh "$HEPMC_LOCAL")"

echo "--- Rodando sigma_jet_worker ---"
python3 -m analysis.sigma_eff_prl.src.sigma_jet_worker "$HEPMC_LOCAL" \
    --name "$ORIG_NAME" \
    --jet-r "${JET_R:-0.4}" \
    --jet-y-max "${JET_Y_MAX:-2.0}" \
    --track-pt-min "${TRACK_PT_MIN:-0.5}" \
    --track-eta-max "${TRACK_ETA_MAX:-2.4}" \
    --area-sub \
    --pt-min-grid ${NJ_ABOVE_GRID:-15 18 20 25 30 35 40 45 50 60} \
    --outdir .

if [ ! -f "$OUT_PREFIX" ]; then
    echo "ERRO: $OUT_PREFIX nao gerado"
    ls -la
    exit 1
fi
mkdir -p "$OUT_DIR"
cp "$OUT_PREFIX" "$OUT_DIR/$OUT_PREFIX"
echo "Salvo em $OUT_DIR/$OUT_PREFIX"

rm -f "$HEPMC_LOCAL" "$OUT_PREFIX"
echo "========== JOB CONCLUIDO =========="
date
