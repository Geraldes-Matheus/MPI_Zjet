#!/bin/bash

# run_sim.sh
#
# Uso:
#   ./run_sim.sh on|off INPUT_FILE JOB_ID

set -eo pipefail

MPI_TYPE=$1
INPUT_FILE=$2
JOB_ID=$3

OUTPUT_DIR="/eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_MPI/Pythia8/simulation/UL2017/miniAOD/${MPI_TYPE}"

echo "=== Iniciando Job ==="
echo "Hostname   : $(hostname)"
echo "PWD        : $(pwd)"
echo "MPI Tipo   : ${MPI_TYPE}"
echo "Arquivo IN : ${INPUT_FILE}"
echo "Job ID     : ${JOB_ID}"

# ============================================================
# 1. Configuração do ambiente
# ============================================================

export SCRAM_ARCH=slc7_amd64_gcc700

# Necessário para o ambiente CMS/site.
# O cmsset_local.sh pode acessar CVS_RSH diretamente.
export CVS_RSH=ssh

# Configuração XRootD
export XRD_NETWORKSTACK=IPv4
export XRD_CONNECTIONWINDOW=30
export XRD_CONNECTIONRETRY=5
export XRD_REQUESTTIMEOUT=1800

echo "=== Carregando CMS environment ==="

source /cvmfs/cms.cern.ch/cmsset_default.sh

# Agora podemos habilitar nounset, depois que o ambiente CMS
# já foi inicializado.
set -u

# ============================================================
# 2. Criar área CMSSW no scratch
# ============================================================

echo "=== Criando CMSSW_10_6_48_patch1 ==="

scramv1 project CMSSW CMSSW_10_6_48_patch1

cd CMSSW_10_6_48_patch1/src

eval "$(scramv1 runtime -sh)"

echo "CMSSW_BASE = ${CMSSW_BASE}"
echo "SCRAM_ARCH = ${SCRAM_ARCH}"

# ============================================================
# 3. Copiar configurações transferidas pelo Condor
# ============================================================

echo "=== Copiando cfgs ==="

mv ../../step*_cfg.py .

ls -lh step*_cfg.py

# ============================================================
# 4. Baixar e descomprimir HepMC
# ============================================================

echo "=== Baixando input HepMC ==="

xrdcp \
    "root://eoscms.cern.ch/${INPUT_FILE}" \
    local_input.hepmc.gz

echo "=== Input baixado ==="
ls -lh local_input.hepmc.gz

echo "=== Criando FIFO ==="

mkfifo input_stream.hepmc

gunzip -c local_input.hepmc.gz > input_stream.hepmc &
GUNZIP_PID=$!

# Se o script terminar por erro, tenta matar o gunzip.
cleanup_gunzip() {
    kill "${GUNZIP_PID}" 2>/dev/null || true
}
trap cleanup_gunzip EXIT

# ============================================================
# 5. Rodar os steps
# ============================================================

echo "=== STEP 0: GEN ==="
cmsRun  step0_GEN_cfg.py

echo "=== STEP 1: SIM ==="
cmsRun  step1_SIM_cfg.py
rm -f step0_GEN.root          # <-- movido para cá (antes: nunca era removido)

echo "=== STEP 2: DIGI/RAW ==="
cmsRun  step2_DIGI_RAW_cfg.py
rm -f step1_SIM.root          # <-- movido para cá (antes: só depois do step3)

echo "=== STEP 3: RECO ==="
cmsRun  step3_RECO_cfg.py
rm -f step2_DIGI_RAW.root     # <-- movido para cá (antes: só depois do step4)

echo "=== STEP 4: MINIAOD ==="
cmsRun  step4_MINIAODSIM_cfg.py
rm -f step3_AODSIM.root       # já estava certo

# ============================================================
# 6. Stage-out
# ============================================================

NOME_ARQUIVO_FINAL="miniaod_${MPI_TYPE}_${JOB_ID}.root"

echo "=== Stage-out ==="
echo "Arquivo final: ${NOME_ARQUIVO_FINAL}"

xrdcp \
    step4_MINIAODSIM.root \
    "root://eoscms.cern.ch/${OUTPUT_DIR}/${NOME_ARQUIVO_FINAL}"

echo "=== Stage-out concluído ==="

# ============================================================
# 7. Limpeza
# ============================================================

rm -f input_stream.hepmc
rm -f local_input.hepmc.gz
rm -f step*.root
rm -f step*_cfg.py

echo "=== Processamento concluído ==="
