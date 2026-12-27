#!/bin/bash
# run_onoffmix.sh
# Wrapper HTCondor para o worker on x off x mix.
# Uso: run_onoffmix.sh <on|off|mix> <hepmc_path> <process_id> <cluster_id>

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
WORKER_SCRIPT="ana_onoffmix_worker_v2.py"
AFS_PARTIAL="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/MC/output/partial_onoffmix"
OUT_PREFIX="partial_onoffmix_${LABEL}_${JOB_TAG}.npz"

echo "===== ON x OFF x MIX WORKER START ====="
echo "Label: $LABEL | Arquivo: $HEPMC_EOS | Job: $JOB_TAG"
date

echo "--- Setup LCG ---"
source /cvmfs/sft.cern.ch/lcg/views/LCG_106/x86_64-el9-gcc13-opt/setup.sh
export PYTHONPATH=$PYTHONPATH:/eos/user/m/mgeralde/python_libs
python3 -c "import pyhepmc, fastjet, vector, numpy; print('imports OK')"

HEPMC_XROOTD="root://eoscms.cern.ch/${HEPMC_EOS}"
HEPMC_LOCAL="input.hepmc.gz"

echo "Copiando $HEPMC_XROOTD"
xrdcp -f "$HEPMC_XROOTD" "$HEPMC_LOCAL"
echo "Tamanho: $(ls -lh "$HEPMC_LOCAL")"

if [ "$LABEL" = "mix" ]; then
    MIX_JSON_XROOTD="${HEPMC_XROOTD}.mix.json"
    MIX_JSON_LOCAL="${HEPMC_LOCAL}.mix.json"

    echo "Copiando metadados: $MIX_JSON_XROOTD"
    xrdcp -f "$MIX_JSON_XROOTD" "$MIX_JSON_LOCAL"

    if [ ! -s "$MIX_JSON_LOCAL" ]; then
        echo "ERRO: JSON ausente ou vazio: $MIX_JSON_LOCAL"
        exit 1
    fi

    echo "Metadados copiados:"
    cat "$MIX_JSON_LOCAL"
fi

echo "--- Rodando $WORKER_SCRIPT ---"
python3 "$WORKER_SCRIPT" "$HEPMC_LOCAL" "$LABEL" "$JOB_TAG"

if [ ! -f "$OUT_PREFIX" ]; then
    echo "ERRO: $OUT_PREFIX não gerado"
    exit 1
fi
mkdir -p "$AFS_PARTIAL"
cp "$OUT_PREFIX" "$AFS_PARTIAL/$OUT_PREFIX"
echo "Salvo em $AFS_PARTIAL/$OUT_PREFIX"

rm -f "$HEPMC_LOCAL" "$OUT_PREFIX"
if [ "$LABEL" = "mix" ]; then
    rm -f "${HEPMC_LOCAL}.mix.json"
fi

echo "========== JOB CONCLUÍDO =========="
date
