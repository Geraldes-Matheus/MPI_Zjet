#!/bin/bash
# =============================================================================
# run_minnlo_pythia_cp5.sh
# Opcao A: Gera 1 LHE MiNNLO (Zj) no scratch local do worker, executa Pythia8
# CMS CP5 + PowhegHooks em MPI ON e MPI OFF sobre o mesmo LHE, envia apenas
# .hepmc.gz + .xsec.json para o EOS e apaga todo arquivo temporario (0 MB no AFS).
#
# Uso (piloto ou HTCondor):
#   bash run_minnlo_pythia_cp5.sh <process_id> [nevents=2000] [cluster_id=0] [job_offset=0]
# =============================================================================
set -e
set -o pipefail

PROCESS_ID="${1:-0}"
NEVENTS="${2:-2000}"
CLUSTER_ID="${3:-0}"
JOB_OFFSET="${4:-0}"
GLOBAL_ID=$((JOB_OFFSET + PROCESS_ID))

# Desempacota job_package.tar.gz se estiver rodando no Condor
if [ -f "job_package.tar.gz" ]; then
    tar -xzf "job_package.tar.gz"
fi

if [ -f "config/cern.env" ]; then
    set -a
    # shellcheck disable=SC1091
    source "config/cern.env"
    set +a
fi

DISABLE_RWL="${DISABLE_RWL:-1}"
KEEP_LHE_EOS="${KEEP_LHE_EOS:-0}"
GRIDPACK_EOS="${MINNLO_GRIDPACK_EOS:-root://eoscms.cern.ch/${EOS_BASE}/Data/MC_POWHEG/Zjets/prd/gridpack/Zj_toMUMU_13Tev_official_CMS_MiNNLO_massfix.tgz}"
EOS_OUT_BASE="${MINNLO_EOS_OUT_BASE:-root://eoscms.cern.ch/${EOS_BASE}/Data/MC_POWHEG/Zjets/minnlo/hepmc}"
EOS_LHE_DIR="${MINNLO_EOS_LHE_DIR:-root://eoscms.cern.ch/${EOS_BASE}/Data/MC_POWHEG/Zjets/minnlo/lhe}"
PILOT_DIR="${MINNLO_PILOT_DIR:-}"

# Localiza fonte e compilador Pythia8 (no Condor sao transferidos no CWD; local usam PROJECT_BASE)
if [ -f "shower_minnlo_cp5_hepmc.cc" ]; then
    SHOWER_SRC="${PWD}/shower_minnlo_cp5_hepmc.cc"
    COMPILE_SH="${PWD}/compile_shower_minnlo_cp5.sh"
else
    SHOWER_SRC="${PROJECT_BASE}/mc_generation/pythia8/src/shower_minnlo_cp5_hepmc.cc"
    COMPILE_SH="${PROJECT_BASE}/mc_generation/pythia8/scripts/compile_shower_minnlo_cp5.sh"
fi

# Scratch temporario local (NUNCA no AFS)
SCRATCH_ROOT="${_CONDOR_SCRATCH_DIR:-/tmp/${USER}}/minnlo_cp5_g${GLOBAL_ID}_c${CLUSTER_ID}_$$"
mkdir -p "$SCRATCH_ROOT"

cleanup() {
    rm -rf "$SCRATCH_ROOT"
}
trap cleanup EXIT

LHE_SEED=$((10000 + GLOBAL_ID))
SEED_ON=$((200000 + 2 * GLOBAL_ID))
SEED_OFF=$((200000 + 2 * GLOBAL_ID + 1))

echo "============================================================"
echo "MiNNLO + Pythia8 CP5 (Opcao A: LHE -> ON & OFF)"
echo "Host       : $(hostname)"
echo "Date       : $(date)"
echo "Process/Cl : $PROCESS_ID / $CLUSTER_ID (JOB_OFFSET=$JOB_OFFSET -> GLOBAL_ID=$GLOBAL_ID)"
echo "Seeds      : LHE=$LHE_SEED | ON=$SEED_ON | OFF=$SEED_OFF"
echo "NEVENTS    : $NEVENTS"
echo "DISABLE_RWL: $DISABLE_RWL"
echo "Gridpack   : $GRIDPACK_EOS"
echo "Scratch    : $SCRATCH_ROOT"
echo "============================================================"

# =============================================================================
# PASSO 1: Gerar LHE MiNNLO no scratch (em el7 se necessario)
# =============================================================================
T0=$(date +%s)
LHE_WORK="${SCRATCH_ROOT}/lhe_work"
mkdir -p "$LHE_WORK"
cd "$LHE_WORK"

xrdcp -f "$GRIDPACK_EOS" gridpack.tgz
tar -xzf gridpack.tgz
rm -f gridpack.tgz

if [ "$DISABLE_RWL" -eq 1 ]; then
    echo "Desativando reweighting extra (rwl_file e bloco extra weights do runcmsgrid.sh)..."
    sed -i -E '/^(rwl_file|rwl_group_events|rwl_format_rwgt|lhapdf6maxsets|storeinfo_rwgt|compute_rwgt)\b/d' powheg.input
    sed -i 's/MINNLO="true"/MINNLO="false"/g' runcmsgrid.sh
fi

RUN_LHE_CMD="unset PYTHONHOME PYTHONPATH; ./runcmsgrid.sh ${NEVENTS} ${LHE_SEED} 1"
if command -v cmssw-el7 > /dev/null 2>&1; then
    echo "Executando runcmsgrid.sh dentro de cmssw-el7..."
    cmssw-el7 --command-to-run bash -c "$RUN_LHE_CMD"
else
    echo "Executando runcmsgrid.sh diretamente..."
    bash -c "$RUN_LHE_CMD"
fi

LHE_FILE="${LHE_WORK}/cmsgrid_final.lhe"
if [ ! -f "$LHE_FILE" ]; then
    echo "ERRO: cmsgrid_final.lhe nao foi gerado!"
    exit 1
fi
N_LHE_EV=$(grep -c "</event>" "$LHE_FILE" || true)
echo "LHE gerado: $LHE_FILE ($N_LHE_EV eventos)"
T1=$(date +%s)

if [ "$KEEP_LHE_EOS" -eq 1 ]; then
    LHE_OUT_NAME="Zj_MiNNLO_13TeV_${NEVENTS}evts_p${GLOBAL_ID}.lhe"
    xrdcp -f "$LHE_FILE" "${EOS_LHE_DIR}/${LHE_OUT_NAME}"
fi

# =============================================================================
# PASSO 2: Compilar e rodar Pythia8 CMS CP5 (MPI ON e MPI OFF) sobre o mesmo LHE
# =============================================================================
unset PYTHONHOME PYTHONPATH
source /cvmfs/cms.cern.ch/cmsset_default.sh
export SCRAM_ARCH="${SCRAM_ARCH:-el9_amd64_gcc12}"
cd "${CMSSW_BASE}"
eval "$(scramv1 runtime -sh)"

SHOWER_BIN="${SCRATCH_ROOT}/shower_minnlo_cp5_hepmc"
bash "$COMPILE_SH" "$SHOWER_SRC" "$SHOWER_BIN"

cd "$SCRATCH_ROOT"

run_one_mpi() {
    local MODE="$1"
    local SEED="$2"
    local OUT_NAME="gen_zj_mumu_13TeV_minnlo_cp5_mpi${MODE}_seed${SEED}_p${GLOBAL_ID}.hepmc.gz"
    local OUT_LOCAL="${SCRATCH_ROOT}/${OUT_NAME}"

    echo ""
    echo "--- Pythia8 CP5 (MPI=${MODE}, seed=${SEED}) ---"
    "$SHOWER_BIN" "$LHE_FILE" "$MODE" "$OUT_LOCAL" "$SEED"

    local BYTES
    BYTES=$(stat -c%s "$OUT_LOCAL")
    echo "Tamanho local ${MODE}: ${BYTES} bytes"

    if [ -n "$PILOT_DIR" ]; then
        mkdir -p "${PILOT_DIR}/${MODE}"
        cp -f "$OUT_LOCAL" "${PILOT_DIR}/${MODE}/${OUT_NAME}"
        cp -f "${OUT_LOCAL}.xsec.json" "${PILOT_DIR}/${MODE}/${OUT_NAME}.xsec.json"
    else
        xrdcp -f "$OUT_LOCAL" "${EOS_OUT_BASE}/${MODE}/${OUT_NAME}"
        xrdcp -f "${OUT_LOCAL}.xsec.json" "${EOS_OUT_BASE}/${MODE}/${OUT_NAME}.xsec.json"
    fi

    rm -f "$OUT_LOCAL" "${OUT_LOCAL}.xsec.json"
}

run_one_mpi "on" "$SEED_ON"
T2=$(date +%s)
run_one_mpi "off" "$SEED_OFF"
T3=$(date +%s)

# Remove o LHE e arquivos pesados de trabalho imediatamente
rm -rf "$LHE_WORK"

DT_LHE=$((T1 - T0))
DT_ON=$((T2 - T1))
DT_OFF=$((T3 - T2))
DT_TOT=$((T3 - T0))

echo ""
echo "==================== BENCHMARK RESUMO ===================="
echo "Eventos LHE          : ${N_LHE_EV}"
echo "Tempo LHE (MiNNLO)   : ${DT_LHE} s"
echo "Tempo Pythia8 MPI ON : ${DT_ON} s"
echo "Tempo Pythia8 MPI OFF: ${DT_OFF} s"
echo "Tempo Total          : ${DT_TOT} s"
echo "=========================================================="
