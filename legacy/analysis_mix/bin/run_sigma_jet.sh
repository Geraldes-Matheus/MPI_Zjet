#!/bin/bash
# run_sigma_jet.sh
# Wrapper HTCondor para o worker de sigma_jet (Eq. 5 do PRL): conta jatos acima de cada
# limiar de pT em UM arquivo HardQCD e salva o parcial no AFS.
# Uso: run_sigma_jet.sh <hepmc_path> <process_id> <cluster_id>
# Opcional (environment do .sub): SJ_ARGS = argumentos de jato do worker
#   (DEVEM ser os mesmos do lado Z e do extract_sigma_eff.py)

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
WORKER_SCRIPT="sigma_jet_worker.py"
AFS_PARTIAL="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/mix/output/partial_sjet"

# O parcial tem que carregar o nome ORIGINAL do arquivo (o extract_sigma_eff.py
# casa parcial <-> sidecar por esse nome), e nao "input.hepmc.gz".
ORIG_NAME=$(basename "$HEPMC_EOS")
STEM="${ORIG_NAME%.hepmc.gz}"
STEM="${STEM%.hepmc}"
OUT_PREFIX="partial_sjet_${STEM}.npz"

echo "===== SIGMA_JET WORKER START ====="
echo "Arquivo: $HEPMC_EOS | Job: $JOB_TAG"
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

echo "--- Rodando $WORKER_SCRIPT ---"
python3 "$WORKER_SCRIPT" "$HEPMC_LOCAL" --name "$ORIG_NAME" --outdir . ${SJ_ARGS:-}

if [ ! -f "$OUT_PREFIX" ]; then
echo "ERRO: $OUT_PREFIX não gerado"
exit 1
fi
mkdir -p "$AFS_PARTIAL"
cp "$OUT_PREFIX" "$AFS_PARTIAL/$OUT_PREFIX"
echo "Salvo em $AFS_PARTIAL/$OUT_PREFIX"

rm -f "$HEPMC_LOCAL" "$OUT_PREFIX"

echo "========== JOB CONCLUÍDO =========="
date