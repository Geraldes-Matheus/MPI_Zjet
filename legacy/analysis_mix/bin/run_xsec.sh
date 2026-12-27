#!/bin/bash
# run_xsec.sh
# Wrapper HTCondor para o worker de cross section.
# Uso: run_xsec.sh LABEL HEPMC_EOS PROCESS_ID CLUSTER_ID

set -e

LABEL="$1"
HEPMC_EOS="$2"
PROCESS_ID="$3"
CLUSTER_ID="$4"

# ------------------------------------------------------------
# Verificação dos argumentos
# ------------------------------------------------------------

if [ -z "$LABEL" ] || [ -z "$HEPMC_EOS" ] || [ -z "$PROCESS_ID" ] || [ -z "$CLUSTER_ID" ]; then
    echo "ERRO: argumentos insuficientes."
    echo "Uso: $0 LABEL HEPMC_EOS PROCESS_ID CLUSTER_ID"
    exit 1
fi

# ------------------------------------------------------------
# Verificação do LABEL
# ------------------------------------------------------------

if [ "$LABEL" != "zonly" ] && \
   [ "$LABEL" != "dijetonly" ] && \
   [ "$LABEL" != "on" ]; then

    echo "ERRO: label invalido."
    echo "Use: zonly, dijetonly ou on."
    exit 1
fi

# ------------------------------------------------------------
# Configuração dos nomes
# ------------------------------------------------------------

JOB_TAG="${CLUSTER_ID}_${PROCESS_ID}"

WORKER_SCRIPT="extract_xsec_worker.py"

AFS_PARTIAL="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/mix/output/partial_xsec"

OUT_PREFIX="partial_xsec_${LABEL}_${JOB_TAG}.json"

HEPMC_XROOTD="root://eoscms.cern.ch/${HEPMC_EOS}"
HEPMC_LOCAL="input.hepmc.gz"

# ------------------------------------------------------------
# Informações do job
# ------------------------------------------------------------

echo "===== CROSS SECTION WORKER START ====="
echo "Label:   $LABEL"
echo "Arquivo: $HEPMC_EOS"
echo "Process: $PROCESS_ID"
echo "Cluster: $CLUSTER_ID"
echo "Job:     $JOB_TAG"
echo "Output:  $OUT_PREFIX"
date

# ------------------------------------------------------------
# Setup LCG
# ------------------------------------------------------------

echo "--- Setup LCG ---"

source /cvmfs/sft.cern.ch/lcg/views/LCG_106/x86_64-el9-gcc13-opt/setup.sh

export PYTHONPATH="${PYTHONPATH}:/eos/user/m/mgeralde/python_libs"

# ------------------------------------------------------------
# Copiar arquivo HEPMC do EOS
# ------------------------------------------------------------

echo "--- Copiando arquivo de entrada ---"
echo "Origem:  $HEPMC_XROOTD"
echo "Destino: $HEPMC_LOCAL"

xrdcp -f "$HEPMC_XROOTD" "$HEPMC_LOCAL"

# Verifica se o arquivo foi copiado
if [ ! -f "$HEPMC_LOCAL" ]; then
    echo "ERRO: não foi possível copiar $HEPMC_XROOTD"
    exit 1
fi

echo "Arquivo copiado com sucesso."

# ------------------------------------------------------------
# Rodar worker
# ------------------------------------------------------------

echo "--- Rodando $WORKER_SCRIPT ---"

python3 "$WORKER_SCRIPT" "$HEPMC_LOCAL" "$LABEL" "$JOB_TAG"

# ------------------------------------------------------------
# Verificar output
# ------------------------------------------------------------

if [ ! -f "$OUT_PREFIX" ]; then
    echo "ERRO: $OUT_PREFIX não foi gerado pelo worker."
    exit 1
fi

echo "Output gerado: $OUT_PREFIX"

# ------------------------------------------------------------
# Copiar resultado para AFS
# ------------------------------------------------------------

mkdir -p "$AFS_PARTIAL"

cp "$OUT_PREFIX" "$AFS_PARTIAL/$OUT_PREFIX"

echo "Resultado salvo em:"
echo "$AFS_PARTIAL/$OUT_PREFIX"

# ------------------------------------------------------------
# Limpeza
# ------------------------------------------------------------

rm -f "$HEPMC_LOCAL"
rm -f "$OUT_PREFIX"

echo "========== JOB CONCLUÍDO =========="
