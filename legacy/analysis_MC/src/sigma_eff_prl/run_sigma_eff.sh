#!/bin/bash
# =============================================================================
# run_sigma_eff.sh
# Wrapper HTCondor para o ana_sigma_eff_worker.py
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
WORKER_SCRIPT="ana_sigma_eff_worker.py"
AFS_PARTIAL="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/MC/output/partial_sigeff"
OUT_PREFIX="partial_sigeff_${LABEL}_${JOB_TAG}.npz"

echo "===== SIGMA_EFF WORKER START ====="
echo "Label: $LABEL | File: $HEPMC_EOS | Job: $JOB_TAG"
date

echo "--- Setup LCG ---"
source /cvmfs/sft.cern.ch/lcg/views/LCG_106/x86_64-el9-gcc13-opt/setup.sh
export PYTHONPATH=$PYTHONPATH:/eos/user/m/mgeralde/python_libs
python3 -c "import pyhepmc, fastjet, numpy; print('imports OK')"

HEPMC_XROOTD="root://eoscms.cern.ch/${HEPMC_EOS}"
HEPMC_LOCAL="input.hepmc.gz"

echo "Copiando $HEPMC_XROOTD"
xrdcp -f "$HEPMC_XROOTD" "$HEPMC_LOCAL"
echo "Tamanho: $(ls -lh $HEPMC_LOCAL)"

# --- Cortes e grade (iguais em todos os jobs) ---
export NJ_ABOVE_GRID="15 18 20 25 30 35 40 45 50 60"
export JET_R=0.4
export JET_Y_MAX=2.0
export USE_RAP=1
export AREA_SUB=1        # <-- ativa subtracao de area
export RAW_MARGIN=5.0    # <-- mesma margem nos dois lados


echo "--- Rodando $WORKER_SCRIPT ---"
python3 "$WORKER_SCRIPT" "$HEPMC_LOCAL" "$LABEL" "$JOB_TAG"

if [ ! -f "$OUT_PREFIX" ]; then
    echo "ERRO: $OUT_PREFIX nao gerado"
    exit 1
fi
mkdir -p "$AFS_PARTIAL"
cp "$OUT_PREFIX" "$AFS_PARTIAL/$OUT_PREFIX"
echo "Salvo em $AFS_PARTIAL/$OUT_PREFIX"

rm -f "$HEPMC_LOCAL" "$OUT_PREFIX"
echo "========== JOB CONCLUIDO =========="
date
