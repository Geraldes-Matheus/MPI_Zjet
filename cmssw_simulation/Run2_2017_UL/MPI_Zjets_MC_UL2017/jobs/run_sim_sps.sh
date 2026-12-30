#!/bin/bash
# =============================================================================
# run_sim_sps.sh
# Executa a cadeia CMSSW 106X FullSim (step0..step4 -> MINIAODSIM) para
# eventos HepMC2 pre-filtrados (MiNNLO+Pythia8 CP5 MPI-OFF / template SPS),
# preservando pesos NLO via HepMC2GenInfo EDProducer.
#
# Uso:
#   bash run_sim_sps.sh --input <hepmc_ou_gz> [--job-id 0] [--out-dir <dir>]
#                       [--max-events -1] [--pu-file-list <txt>]
#                       [--cmssw-release CMSSW_10_6_48_patch1] [--keep-scratch]
# =============================================================================
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." 2>/dev/null && pwd || true)"

if [ -f "config/cern.env" ]; then
    set -a
    # shellcheck disable=SC1091
    source "config/cern.env"
    set +a
elif [ -n "${REPO_ROOT}" ] && [ -f "${REPO_ROOT}/config/cern.env" ]; then
    set -a
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/config/cern.env"
    set +a
fi

JOB_ID="0"
INPUT_FILE=""
OUT_DIR=""
MAX_EVENTS="-1"
PU_FILE_LIST=""
CMSSW_REL="CMSSW_10_6_48_patch1"
KEEP_SCRATCH=0

while [ $# -gt 0 ]; do
    case "$1" in
        --job-id)
            JOB_ID="$2"
            shift 2
            ;;
        --input)
            INPUT_FILE="$2"
            shift 2
            ;;
        --out-dir)
            OUT_DIR="$2"
            shift 2
            ;;
        --max-events)
            MAX_EVENTS="$2"
            shift 2
            ;;
        --pu-file-list)
            PU_FILE_LIST="$2"
            shift 2
            ;;
        --cmssw-release)
            CMSSW_REL="$2"
            shift 2
            ;;
        --keep-scratch)
            KEEP_SCRATCH=1
            shift
            ;;
        *)
            echo "ERRO: argumento desconhecido: $1" >&2
            exit 2
            ;;
    esac
done

if [ -z "${INPUT_FILE}" ]; then
    echo "ERRO: --input e obrigatorio." >&2
    exit 2
fi

if [ -z "${OUT_DIR}" ]; then
    if [ -n "${RESULTS_EOS_BASE:-}" ]; then
        OUT_DIR="${RESULTS_EOS_BASE}/sps_fullsim_ul17/miniaod"
    else
        echo "ERRO: --out-dir nao informado e RESULTS_EOS_BASE nao definido." >&2
        exit 2
    fi
fi

echo "=== Iniciando Job SPS FullSim ==="
echo "Hostname      : $(hostname)"
echo "Date          : $(date)"
echo "Job ID        : ${JOB_ID}"
echo "Input         : ${INPUT_FILE}"
echo "Out Dir       : ${OUT_DIR}"
echo "Max Events    : ${MAX_EVENTS}"
echo "CMSSW Release : ${CMSSW_REL}"

export SCRAM_ARCH=slc7_amd64_gcc700
export CVS_RSH=ssh
export XRD_NETWORKSTACK=IPv4
export XRD_CONNECTIONWINDOW=30
export XRD_CONNECTIONRETRY=5
export XRD_REQUESTTIMEOUT=1800

unset PYTHONHOME PYTHONPATH ROOTSYS LD_LIBRARY_PATH
for _v in $(env | awk -F= '/^(G4|GEANT4|LCG_)/{print $1}'); do
    unset "${_v}"
done
# shellcheck disable=SC1091
source /cvmfs/cms.cern.ch/cmsset_default.sh
set -u

WORK_PARENT="${_CONDOR_SCRATCH_DIR:-/tmp/${USER}}/sps_sim_job${JOB_ID}_$$"
mkdir -p "${WORK_PARENT}"

cleanup() {
    if [ "${KEEP_SCRATCH}" -eq 0 ]; then
        rm -rf "${WORK_PARENT}"
    else
        echo "Scratch mantido em: ${WORK_PARENT}"
    fi
}
trap cleanup EXIT

cd "${WORK_PARENT}"
echo "=== Criando ${CMSSW_REL} em ${WORK_PARENT} ==="
scramv1 project CMSSW "${CMSSW_REL}"
cd "${CMSSW_REL}/src"
eval "$(scramv1 runtime -sh)"

# Copia configs e plugin (de CWD Condor ou do repositorio)
CFG_SRC_DIR="${SCRIPT_DIR}/../configs"
PLG_SRC_DIR="${SCRIPT_DIR}/../plugins/HepMC2GenInfo/plugins"
if [ -f "${WORK_PARENT}/../step0_GEN_sps_cfg.py" ]; then
    CFG_SRC_DIR="${WORK_PARENT}/.."
    PLG_SRC_DIR="${WORK_PARENT}/.."
elif [ -f "${OLDPWD}/step0_GEN_sps_cfg.py" ]; then
    CFG_SRC_DIR="${OLDPWD}"
    PLG_SRC_DIR="${OLDPWD}"
fi

mkdir -p UserCode/HepMC2GenInfo/plugins
cp -f "${PLG_SRC_DIR}/HepMC2GenInfo.cc" UserCode/HepMC2GenInfo/plugins/
cp -f "${PLG_SRC_DIR}/BuildFile.xml" UserCode/HepMC2GenInfo/plugins/
echo "=== Compilando HepMC2GenInfo EDProducer ==="
scram b -j4

for cfg in step0_GEN_sps_cfg.py step1_SIM_cfg.py step2_DIGI_RAW_cfg.py step3_RECO_cfg.py step4_MINIAODSIM_cfg.py; do
    cp -f "${CFG_SRC_DIR}/${cfg}" .
done

PU_EOS_BASE="/eos/cms/store/mc/RunIISummer20UL17SIM/MinBias_TuneCP5_13TeV-pythia8/GEN-SIM/106X_mc2017_realistic_v6-v2"
if [ -n "${PU_FILE_LIST}" ] && [ -f "${PU_FILE_LIST}" ]; then
    cp -f "${PU_FILE_LIST}" pu_files_local.txt
elif [ -f "${WORK_PARENT}/../pu_cern_eos.txt" ]; then
    cp -f "${WORK_PARENT}/../pu_cern_eos.txt" pu_files_local.txt
elif [ -f "${OLDPWD}/pu_cern_eos.txt" ]; then
    cp -f "${OLDPWD}/pu_cern_eos.txt" pu_files_local.txt
elif [ -d "${PU_EOS_BASE}" ]; then
    find "${PU_EOS_BASE}" -maxdepth 2 -name "*.root" 2>/dev/null | sort > pu_files_local.txt || true
fi

echo "=== Preparando entrada HepMC2 ==="
if [[ "${INPUT_FILE}" == root://* ]]; then
    xrdcp -f "${INPUT_FILE}" local_in.hepmc.tmp
elif [[ "${INPUT_FILE}" == /eos/cms/* ]]; then
    xrdcp -f "root://eoscms.cern.ch/${INPUT_FILE}" local_in.hepmc.tmp
elif [[ "${INPUT_FILE}" == /eos/user/* ]]; then
    xrdcp -f "root://eosuser.cern.ch/${INPUT_FILE}" local_in.hepmc.tmp
else
    cp -f "${INPUT_FILE}" local_in.hepmc.tmp
fi

if [[ "${INPUT_FILE}" == *.gz ]]; then
    gunzip -c local_in.hepmc.tmp > input_stream.hepmc
    rm -f local_in.hepmc.tmp
else
    mv -f local_in.hepmc.tmp input_stream.hepmc
fi
ls -lh input_stream.hepmc

# Wrappers com seeds deterministicas por jobId para SIM e DIGI/PU
SEED_STEP1=$((100000 + JOB_ID))
SEED_STEP2=$((200000 + JOB_ID))

cat > run_step1_seeded.py << EOF
from IOMC.RandomEngine.RandomServiceHelper import RandomNumberServiceHelper
from step1_SIM_cfg import process
RandomNumberServiceHelper(process.RandomNumberGeneratorService).resetSeeds(${SEED_STEP1})
EOF

cat > run_step2_seeded.py << EOF
import os
import random
import FWCore.ParameterSet.Config as cms
from IOMC.RandomEngine.RandomServiceHelper import RandomNumberServiceHelper
from step2_DIGI_RAW_cfg import process

RandomNumberServiceHelper(process.RandomNumberGeneratorService).resetSeeds(${SEED_STEP2})
EOF

if [ -s pu_files_local.txt ]; then
cat >> run_step2_seeded.py << EOF
with open("pu_files_local.txt") as fpu:
    pu_raw = [ln.strip() for ln in fpu if ln.strip()]
pu_urls = [("root://eoscms.cern.ch/" + p) if p.startswith("/eos/cms/") else p for p in pu_raw]
random.Random(${SEED_STEP2}).shuffle(pu_urls)
selected_pu = pu_urls[:200]
process.mix.input.fileNames = cms.untracked.vstring(selected_pu)
print("Loaded %d local CERN EOS MinBias pileup files (seed=%d)" % (len(selected_pu), ${SEED_STEP2}))
EOF
fi

echo "=== STEP 0: GEN (HepMC2GenInfo + VtxSmeared + genParticles) ==="
cmsRun step0_GEN_sps_cfg.py jobId="${JOB_ID}" inputFile="file:input_stream.hepmc" outputFile="step0_GEN.root" maxEvents="${MAX_EVENTS}"
rm -f input_stream.hepmc

echo "=== STEP 1: SIM ==="
cmsRun run_step1_seeded.py
rm -f step0_GEN.root

echo "=== STEP 2: DIGI/RAW (Low-PU N=3) ==="
cmsRun run_step2_seeded.py
rm -f step1_SIM.root

echo "=== STEP 3: RECO ==="
cmsRun step3_RECO_cfg.py
rm -f step2_DIGI_RAW.root

echo "=== STEP 4: MINIAODSIM ==="
cmsRun step4_MINIAODSIM_cfg.py
rm -f step3_AODSIM.root

OUT_ROOT="MINIAODSIM_UL17_sps_job${JOB_ID}.root"
META_JSON="seed_metadata_step0_job${JOB_ID}.json"

echo "=== Stage-out para ${OUT_DIR} ==="
if [[ "${OUT_DIR}" == root://* ]]; then
    xrdcp -f step4_MINIAODSIM.root "${OUT_DIR}/${OUT_ROOT}"
    xrdcp -f "${META_JSON}" "${OUT_DIR}/${META_JSON}"
elif [[ "${OUT_DIR}" == /eos/cms/* ]]; then
    eos root://eoscms.cern.ch mkdir -p "${OUT_DIR}" >/dev/null 2>&1 || true
    xrdcp -f step4_MINIAODSIM.root "root://eoscms.cern.ch/${OUT_DIR}/${OUT_ROOT}"
    xrdcp -f "${META_JSON}" "root://eoscms.cern.ch/${OUT_DIR}/${META_JSON}"
elif [[ "${OUT_DIR}" == /eos/user/* ]]; then
    eos root://eosuser.cern.ch mkdir -p "${OUT_DIR}" >/dev/null 2>&1 || true
    xrdcp -f step4_MINIAODSIM.root "root://eosuser.cern.ch/${OUT_DIR}/${OUT_ROOT}"
    xrdcp -f "${META_JSON}" "root://eosuser.cern.ch/${OUT_DIR}/${META_JSON}"
else
    mkdir -p "${OUT_DIR}"
    cp -f step4_MINIAODSIM.root "${OUT_DIR}/${OUT_ROOT}"
    cp -f "${META_JSON}" "${OUT_DIR}/${META_JSON}"
fi

rm -f step4_MINIAODSIM.root
echo "=== Concluido: ${OUT_DIR}/${OUT_ROOT} ==="
