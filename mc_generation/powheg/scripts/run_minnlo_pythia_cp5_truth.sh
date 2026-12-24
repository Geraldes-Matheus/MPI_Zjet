#!/bin/bash
# =============================================================================
# run_minnlo_pythia_cp5_truth.sh
# Subamostra dedicada de Truth Tagging (SPS / sDPS / cDPS) em MiNNLO + CP5:
# gera LHE MiNNLO no scratch local, roda Pythia8 CP5 preservando status 21-39
# e envia apenas .cat.txt + .truth.json para o EOS (0 MB no AFS).
#
# Uso:
#   bash run_minnlo_pythia_cp5_truth.sh <process_id> [nevents=20000] [cluster_id=0] [job_offset=5000]
# =============================================================================
set -e
set -o pipefail

PROCESS_ID="${1:-0}"
NEVENTS="${2:-20000}"
CLUSTER_ID="${3:-0}"
JOB_OFFSET="${4:-5000}"
GLOBAL_ID=$((JOB_OFFSET + PROCESS_ID))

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
GRIDPACK_EOS="${MINNLO_GRIDPACK_EOS:-root://eoscms.cern.ch/${EOS_BASE}/Data/MC_POWHEG/Zjets/prd/gridpack/Zj_toMUMU_13Tev_official_CMS_MiNNLO_massfix.tgz}"
EOS_OUT_BASE="${MINNLO_TRUTH_EOS_OUT:-root://eoscms.cern.ch/${EOS_BASE}/Data/MC_POWHEG/Zjets/minnlo/truth}"

if [ -f "shower_minnlo_cp5_truth.cc" ]; then
    TRUTH_SRC="${PWD}/shower_minnlo_cp5_truth.cc"
    COMPILE_SH="${PWD}/compile_shower_minnlo_cp5.sh"
else
    TRUTH_SRC="${PROJECT_BASE}/mc_generation/pythia8/src/shower_minnlo_cp5_truth.cc"
    COMPILE_SH="${PROJECT_BASE}/mc_generation/pythia8/scripts/compile_shower_minnlo_cp5.sh"
fi

SCRATCH_ROOT="${_CONDOR_SCRATCH_DIR:-/tmp/${USER}}/minnlo_cp5_truth_g${GLOBAL_ID}_c${CLUSTER_ID}_$$"
mkdir -p "$SCRATCH_ROOT"

cleanup() {
    rm -rf "$SCRATCH_ROOT"
}
trap cleanup EXIT

LHE_SEED=$((10000 + GLOBAL_ID))
PYTHIA_SEED=$((400000 + GLOBAL_ID))

echo "============================================================"
echo "MiNNLO + Pythia8 CP5 Truth Tagging (SPS / sDPS / cDPS)"
echo "Host       : $(hostname)"
echo "Date       : $(date)"
echo "GLOBAL_ID  : $GLOBAL_ID (Process=$PROCESS_ID, Offset=$JOB_OFFSET)"
echo "Seeds      : LHE=$LHE_SEED | Pythia=$PYTHIA_SEED"
echo "NEVENTS    : $NEVENTS"
echo "EOS dest   : $EOS_OUT_BASE"
echo "============================================================"

LHE_WORK="${SCRATCH_ROOT}/lhe_work"
mkdir -p "$LHE_WORK"
cd "$LHE_WORK"

xrdcp -f "$GRIDPACK_EOS" gridpack.tgz
tar -xzf gridpack.tgz
rm -f gridpack.tgz

if [ "$DISABLE_RWL" -eq 1 ]; then
    sed -i -E '/^(rwl_file|rwl_group_events|rwl_format_rwgt|lhapdf6maxsets|storeinfo_rwgt|compute_rwgt)\b/d' powheg.input
    sed -i 's/MINNLO="true"/MINNLO="false"/g' runcmsgrid.sh
fi

RUN_LHE_CMD="unset PYTHONHOME PYTHONPATH; ./runcmsgrid.sh ${NEVENTS} ${LHE_SEED} 1"
if command -v cmssw-el7 > /dev/null 2>&1; then
    cmssw-el7 --command-to-run bash -c "$RUN_LHE_CMD"
else
    bash -c "$RUN_LHE_CMD"
fi

LHE_FILE="${LHE_WORK}/cmsgrid_final.lhe"
[ -f "$LHE_FILE" ] || { echo "ERRO: cmsgrid_final.lhe nao gerado!"; exit 1; }

unset PYTHONHOME PYTHONPATH
source /cvmfs/cms.cern.ch/cmsset_default.sh
export SCRAM_ARCH="${SCRAM_ARCH:-el9_amd64_gcc12}"
cd "${CMSSW_BASE}"
eval "$(scramv1 runtime -sh)"

TRUTH_BIN="${SCRATCH_ROOT}/shower_minnlo_cp5_truth"
LINK_FASTJET=1 bash "$COMPILE_SH" "$TRUTH_SRC" "$TRUTH_BIN"

cd "$SCRATCH_ROOT"
OUT_PREFIX="minnlo_cp5_truth_seed${PYTHIA_SEED}_p${GLOBAL_ID}"
"$TRUTH_BIN" "$LHE_FILE" "$OUT_PREFIX" "$PYTHIA_SEED"

[ -f "${OUT_PREFIX}.cat.txt" ] || { echo "ERRO: ${OUT_PREFIX}.cat.txt nao gerado"; exit 1; }
[ -f "${OUT_PREFIX}.truth.json" ] || { echo "ERRO: ${OUT_PREFIX}.truth.json nao gerado"; exit 1; }

xrdcp -f "${OUT_PREFIX}.cat.txt" "${EOS_OUT_BASE}/${OUT_PREFIX}.cat.txt"
xrdcp -f "${OUT_PREFIX}.truth.json" "${EOS_OUT_BASE}/${OUT_PREFIX}.truth.json"

rm -rf "$LHE_WORK" "${OUT_PREFIX}.cat.txt" "${OUT_PREFIX}.truth.json"
echo "========== TRUTH JOB CONCLUIDO =========="
date
