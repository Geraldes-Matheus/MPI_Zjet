#!/bin/bash
# =============================================================================
# run_gen_j_hardqcd_cp5.sh
# Wrapper HTCondor para gen_j_hardqcd_cp5.cc (HardQCD:all, CMS CP5).
# Compila e executa no scratch local, testa gzip -t, envia apenas
# .hepmc.gz + .xsec.json para o EOS e apaga o scratch (0 MB no AFS).
#
# Uso:
#   bash run_gen_j_hardqcd_cp5.sh <on|off> <nevents> <process_id> <cluster_id> <pTHatMin> <pTHatMax> <bin_idx> [job_offset=0]
# =============================================================================
set -e
set -o pipefail

MPI_LABEL="${1:-off}"
NEVENTS="${2:-100000}"
PROCESS_ID="${3:-0}"
CLUSTER_ID="${4:-0}"
PTHAT_MIN="${5:?Informe PTHAT_MIN}"
PTHAT_MAX="${6:?Informe PTHAT_MAX}"
BIN_IDX="${7:-0}"
JOB_OFFSET="${8:-0}"
GLOBAL_PID=$((JOB_OFFSET + PROCESS_ID))

if [ "$MPI_LABEL" != "on" ] && [ "$MPI_LABEL" != "off" ]; then
    echo "ERRO: MPI_LABEL deve ser 'on' ou 'off', recebido: $MPI_LABEL"
    exit 1
fi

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

# Localiza fonte e compilador Pythia8 (Condor CWD ou PROJECT_BASE)
if [ -f "gen_j_hardqcd_cp5.cc" ]; then
    GEN_SRC="${PWD}/gen_j_hardqcd_cp5.cc"
    COMPILE_SH="${PWD}/compile_shower_minnlo_cp5.sh"
else
    GEN_SRC="${PROJECT_BASE}/mc_generation/pythia8/src/gen_j_hardqcd_cp5.cc"
    COMPILE_SH="${PROJECT_BASE}/mc_generation/pythia8/scripts/compile_shower_minnlo_cp5.sh"
fi

# Seed deterministica e unica por (MPI_LABEL, BIN_IDX, GLOBAL_PID), independente de Cluster
MPI_SEED_OFF=0
if [ "$MPI_LABEL" = "on" ]; then
    MPI_SEED_OFF=400000000
fi
SEED=$(( (MPI_SEED_OFF + BIN_IDX * 10000 + GLOBAL_PID * 13 + 300001) % 899999999 + 1 ))

if [ "$(awk -v a="$PTHAT_MAX" -v b="$PTHAT_MIN" 'BEGIN{print (a <= b) ? 1 : 0}')" = "1" ]; then
    PTHAT_TAG="${PTHAT_MIN}_inf"
else
    PTHAT_TAG="${PTHAT_MIN}_${PTHAT_MAX}"
fi

EOS_OUT_DIR="${HARDQCD_CP5_EOS_DIR:-root://eoscms.cern.ch/${EOS_BASE}/Data/MC_MPI/Pythia8/hardqcd_cp5/mpi${MPI_LABEL}}"

SCRATCH_ROOT="${_CONDOR_SCRATCH_DIR:-/tmp/${USER}}/hardqcd_cp5_${MPI_LABEL}_b${BIN_IDX}_p${GLOBAL_PID}_c${CLUSTER_ID}_$$"
mkdir -p "$SCRATCH_ROOT"

cleanup() {
    rm -rf "$SCRATCH_ROOT"
}
trap cleanup EXIT

echo "============================================================"
echo "Pythia8 HardQCD CMS CP5"
echo "Host       : $(hostname)"
echo "Date       : $(date)"
echo "MPI        : $MPI_LABEL"
echo "pTHat bin  : $PTHAT_TAG (bin_idx=$BIN_IDX)"
echo "nEvents    : $NEVENTS"
echo "Seed       : $SEED"
echo "EOS dest   : $EOS_OUT_DIR"
echo "============================================================"

T_START=$(date +%s)

# 1. Compilar no scratch local usando o ambiente CMSSW (LHAPDF6 + NNPDF31 CP5)
GEN_BIN="${SCRATCH_ROOT}/gen_j_hardqcd_cp5"
bash "$COMPILE_SH" "$GEN_SRC" "$GEN_BIN"

T_COMP=$(date +%s)

# 2. Carregar runtime CMSSW para executar o binario
unset PYTHONHOME PYTHONPATH
# shellcheck disable=SC1091
source /cvmfs/cms.cern.ch/cmsset_default.sh
export SCRAM_ARCH="${SCRAM_ARCH:-el9_amd64_gcc12}"
pushd "$CMSSW_BASE" > /dev/null
eval "$(scramv1 runtime -sh)"
popd > /dev/null

if [ -z "${PYTHIA8DATA:-}" ]; then
    PYTHIA8_XML="$(pythia8-config --xmldoc 2>/dev/null || true)"
    if [ -n "$PYTHIA8_XML" ]; then
        export PYTHIA8DATA="$PYTHIA8_XML"
    fi
fi

OUT_BASE="gen_j_hardqcd_13TeV_cp5_mpi${MPI_LABEL}_pthat${PTHAT_TAG}_seed${SEED}_p${GLOBAL_PID}.hepmc.gz"
LOCAL_GZ="${SCRATCH_ROOT}/${OUT_BASE}"
LOCAL_JSON="${LOCAL_GZ}.xsec.json"

"$GEN_BIN" "$MPI_LABEL" "$LOCAL_GZ" "$SEED" "$NEVENTS" "$PTHAT_MIN" "$PTHAT_MAX"

T_RUN=$(date +%s)

# 3. Validar gzip e sidecar antes de enviar
gzip -t "$LOCAL_GZ"
if [ ! -f "$LOCAL_JSON" ]; then
    echo "ERRO: sidecar nao encontrado: $LOCAL_JSON"
    exit 1
fi

EOS_DIR_PATH="${EOS_BASE}/Data/MC_MPI/Pythia8/hardqcd_cp5/mpi${MPI_LABEL}"
xrdfs eoscms.cern.ch mkdir -p "$EOS_DIR_PATH" || true
xrdcp -f "$LOCAL_GZ"   "${EOS_OUT_DIR}/${OUT_BASE}"
xrdcp -f "$LOCAL_JSON" "${EOS_OUT_DIR}/${OUT_BASE}.xsec.json"

T_END=$(date +%s)

SZ_MB=$(awk -v b="$(wc -c < "$LOCAL_GZ")" 'BEGIN{printf "%.1f", b/1e6}')
echo ""
echo "==================== BENCHMARK RESUMO ===================="
echo "pTHat bin      : $PTHAT_TAG (MPI=$MPI_LABEL)"
echo "Eventos        : $NEVENTS | Tamanho: ${SZ_MB} MB"
echo "Tempo Compil.  : $((T_COMP - T_START)) s"
echo "Tempo Geracao  : $((T_RUN - T_COMP)) s"
echo "Tempo Upload   : $((T_END - T_RUN)) s"
echo "Tempo Total    : $((T_END - T_START)) s"
echo "=========================================================="
