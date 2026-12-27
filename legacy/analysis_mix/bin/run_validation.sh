#!/bin/bash
# run_validation.sh   (v2)
# Wrapper HTCondor para os workers de validacao do event mixing.
# Uso: run_validation.sh <zside|dijet|combined|mixcheck> <label> <hepmc_path> <process_id> <cluster_id>
#   zside:    label = zonly|mix
#   dijet:    label = dijet|mix
#   combined: label = on|off|mix
#   mixcheck: label = mix
#
# Opcoes de validacao (devem espelhar as do mixer) vem do ambiente; o .sub as define:
#   VAL_PTZ_PRE, VAL_MUVETO, VAL_PRE_PT, VAL_PRE_NJ, VAL_ZJET_VETO_PT, VAL_PTZ_CUTS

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

JOB_TAG="${CLUSTER_ID}_${PROCESS_ID}"
AFS_OUT=/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/mix/output

case "$WORKER" in
    zside)    SCRIPT="val_zside_worker.py";    AFS_PARTIAL="$AFS_OUT/partial_val_zside" ;;
    dijet)    SCRIPT="val_dijet_worker.py";    AFS_PARTIAL="$AFS_OUT/partial_val_dijet" ;;
    combined) SCRIPT="val_combined_worker.py"; AFS_PARTIAL="$AFS_OUT/partial_val_combined" ;;
    mixcheck) SCRIPT="val_mixcheck_worker.py"; AFS_PARTIAL="$AFS_OUT/partial_val_mixcheck" ;;
    *) echo "ERRO: worker desconhecido '$WORKER'. Use zside, dijet, combined ou mixcheck."; exit 1 ;;
esac
OUT_PREFIX="partial_val_${WORKER}_${LABEL}_${JOB_TAG}.npz"

echo "===== VALIDATION WORKER START ====="
echo "Worker: $WORKER | Label: $LABEL | File: $HEPMC_EOS | Job: $JOB_TAG"
echo "Opcoes: PTZ_PRE=${VAL_PTZ_PRE:-15} MUVETO=${VAL_MUVETO:-20} PRE=${VAL_PRE_PT:-0}/${VAL_PRE_NJ:-0} PTZ_CUTS=${VAL_PTZ_CUTS:-15,2}"
date

# =============================================================================
# AMBIENTE LCG
# =============================================================================
echo "--- Setup LCG ---"
source /cvmfs/sft.cern.ch/lcg/views/LCG_106/x86_64-el9-gcc13-opt/setup.sh
export PYTHONPATH=$PYTHONPATH:/eos/user/m/mgeralde/python_libs
# os workers v2 so usam numpy, pyhepmc e fastjet (nao usam mais 'vector')
python3 -c "import pyhepmc, fastjet, numpy; print('imports OK')"

# =============================================================================
# COPIA HepMC (e sidecars) DO EOS
# =============================================================================
HEPMC_LOCAL="input.hepmc.gz"
echo "Copiando root://eoscms.cern.ch/${HEPMC_EOS}"
xrdcp -f "root://eoscms.cern.ch/${HEPMC_EOS}" "$HEPMC_LOCAL"
echo "Tamanho: $(ls -lh $HEPMC_LOCAL)"

# sidecar de secao de choque: OBRIGATORIO para dijet-only (pesos sigma/N)
if [ "$WORKER" = "dijet" ] && [ "$LABEL" = "dijet" ]; then
    xrdcp -f "root://eoscms.cern.ch/${HEPMC_EOS}.xsec.json" "${HEPMC_LOCAL}.xsec.json"
fi
# sidecar de normalizacao do mix: obrigatorio para dijet/mixcheck, opcional nos demais
if [ "$LABEL" = "mix" ]; then
    if [ "$WORKER" = "dijet" ] || [ "$WORKER" = "mixcheck" ]; then
        xrdcp -f "root://eoscms.cern.ch/${HEPMC_EOS}.mix.json" "${HEPMC_LOCAL}.mix.json"
    else
        xrdcp -f "root://eoscms.cern.ch/${HEPMC_EOS}.mix.json" "${HEPMC_LOCAL}.mix.json" || true
    fi
fi

# =============================================================================
# EXECUTA O WORKER
# =============================================================================
echo "--- Rodando $SCRIPT ---"
python3 "$SCRIPT" "$HEPMC_LOCAL" "$LABEL" "$JOB_TAG"

# =============================================================================
# SALVA RESULTADO PARCIAL NO AFS
# =============================================================================
if [ ! -f "$OUT_PREFIX" ]; then
    echo "ERRO: $OUT_PREFIX nao gerado"
    exit 1
fi
mkdir -p "$AFS_PARTIAL"
cp "$OUT_PREFIX" "$AFS_PARTIAL/$OUT_PREFIX"
echo "Salvo em $AFS_PARTIAL/$OUT_PREFIX"

rm -f "$HEPMC_LOCAL" "${HEPMC_LOCAL}.xsec.json" "${HEPMC_LOCAL}.mix.json" "$OUT_PREFIX"

echo "========== JOB CONCLUIDO =========="
date