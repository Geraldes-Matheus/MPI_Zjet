#!/bin/bash
# =============================================================================
# run_sps_das_calibration.sh
# Converte os MINIAODSIM_UL17_sps_job*.root (MPI-OFF) para ntuples DAS e aplica
# exatamente a mesma cadeia de calibracao MC do M6_jer:
#   Ntupliser -> mergeNtuples -> applyRochesterCorr -> applyJEScorrections
#   -> applyMuonSelection (TightID + TightRelIso) -> applyDPSskim -> applyJERsmearing
#
# Uso:
#   bash run_sps_das_calibration.sh --stream sps_2j|sps_1j [--n-jobs 8]
#                                   [--miniaod-dir <dir>] [--meta-dir <dir>]
#                                   [--work-dir <dir>] [--keep-intermediate] [--dry-run]
# =============================================================================
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"

if [ -f "${REPO_ROOT}/config/cern.env" ]; then
    set -a
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/config/cern.env"
    set +a
fi

STREAM=""
MINIAOD_DIR=""
META_DIR=""
WORK_DIR=""
DAS_BASE="${DAS_BASE:-${HOME}/DasAnalysisSystem}"
N_JOBS=8
KEEP_INTERMEDIATE=0
DRY_RUN=0

while [ $# -gt 0 ]; do
    case "$1" in
        --stream) STREAM="$2"; shift 2 ;;
        --miniaod-dir) MINIAOD_DIR="$2"; shift 2 ;;
        --meta-dir) META_DIR="$2"; shift 2 ;;
        --work-dir) WORK_DIR="$2"; shift 2 ;;
        --das-base) DAS_BASE="$2"; shift 2 ;;
        --n-jobs) N_JOBS="$2"; shift 2 ;;
        --keep-intermediate) KEEP_INTERMEDIATE=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        *) echo "ERRO: argumento desconhecido: $1" >&2; exit 2 ;;
    esac
done

if [ "${STREAM}" != "sps_2j" ] && [ "${STREAM}" != "sps_1j" ]; then
    echo "ERRO: --stream deve ser 'sps_2j' ou 'sps_1j'." >&2
    exit 2
fi

MINIAOD_DIR="${MINIAOD_DIR:-${EOS_BASE}/sps_fullsim_ul17/miniaod/${STREAM}}"
META_DIR="${META_DIR:-${EOS_BASE}/sps_fullsim_ul17/filtered/${STREAM}}"
WORK_DIR="${WORK_DIR:-${RESULTS_EOS_BASE}/das_2017H_work/SPS_${STREAM}}"

JEC_JSON_MC="${DAS_BASE}/tables/jsonpog-integration/POG/JME/2017_UL/jet_jerc.json.gz"
JEC_CAMP_MC="Summer19UL17_V5_MC"
JER_CAMP_MC="Summer19UL17_JRV2_MC"
ROCCO_TXT="${DAS_BASE}/tables/Rochester/RoccoR2017UL.txt"
MUON_ID_MC="${DAS_BASE}/tables/jsonpog-integration/POG/MUO/2017_UL/muon_Z.json.gz:NUM_TightID_DEN_TrackerMuons"
MUON_ISO_MC="${DAS_BASE}/tables/jsonpog-integration/POG/MUO/2017_UL/muon_Z.json.gz:NUM_TightRelIso_DEN_TightIDandIPCut"

run_das() {
    local cmd="$1"
    if [ "${DRY_RUN}" -eq 1 ]; then
        echo "[DRY-RUN DAS] ${cmd}"
    else
        env -i HOME="${HOME}" USER="${USER}" PATH="/usr/local/bin:/usr/bin:/bin" \
            TERM="${TERM:-xterm}" KRB5CCNAME="${KRB5CCNAME:-}" \
            bash -lc "cd '${DAS_BASE}' && source tools/setup.sh >/dev/null 2>&1 || true; set -eo pipefail; ${cmd}"
    fi
}

cleanup_dir() {
    local target="$1"
    if [ "${KEEP_INTERMEDIATE}" -eq 1 ]; then
        return 0
    fi
    if [ "${DRY_RUN}" -eq 1 ]; then
        echo "[DRY-RUN CLEAN] rm -rf '${target}'"
    else
        rm -rf "${target}"
    fi
}

echo "=== Calibracao DAS SPS (${STREAM}) ==="
echo "MINIAOD_DIR : ${MINIAOD_DIR}"
echo "META_DIR    : ${META_DIR}"
echo "WORK_DIR    : ${WORK_DIR}"
echo "N_JOBS      : ${N_JOBS}"

mkdir -p "${WORK_DIR}/S0_raw" "${WORK_DIR}/S1_merged" "${WORK_DIR}/S2_roch" \
         "${WORK_DIR}/S3_jec" "${WORK_DIR}/S4_muid" "${WORK_DIR}/S5_muiso" \
         "${WORK_DIR}/S6_z_all" "${WORK_DIR}/S7_jer"

if [ "${DRY_RUN}" -eq 0 ]; then
    echo "=== 1) Agregando denominadores fiduciais .meta.json (casados com MINIAODSIM) ==="
    python3 "${SCRIPT_DIR}/../scripts/prepare_sps_production.py" \
        --aggregate-meta-dir "${META_DIR}" \
        --match-miniaod-dir "${MINIAOD_DIR}" \
        --out-json "${WORK_DIR}/sps_prefilter_totals_matched.json"

    CORE_COMMIT="$(git -C "${DAS_BASE}/Core" rev-parse --short=15 HEAD 2>/dev/null || echo "000000000000000")"
    CFG_JSON="${WORK_DIR}/sps_ntuplise.json"
    cat > "${CFG_JSON}" << EOF
{
  "name": "DPS_MC_SPS_${STREAM}_UL17_LowPU",
  "flags": {
    "R": 4,
    "labels": ["AK", "CHS"],
    "options": ["jets", "muons", "genParticles"],
    "isMC": true,
    "year": 2017
  },
  "preseed": 1798482630,
  "git": {
    "commit": "${CORE_COMMIT}",
    "repo": "${DAS_BASE}/Core",
    "reproducible": true,
    "complete": false
  }
}
EOF

    SLICE_DIR="${WORK_DIR}/S0_slices"
    rm -rf "${SLICE_DIR}"
    mkdir -p "${SLICE_DIR}"
    find "${MINIAOD_DIR}" -maxdepth 1 -name "MINIAODSIM_UL17_sps_job*.root" | sort > "${SLICE_DIR}/all_files.txt"
    N_FILES=$(wc -l < "${SLICE_DIR}/all_files.txt")
    if [ "${N_FILES}" -eq 0 ]; then
        echo "ERRO: nenhum MINIAODSIM_UL17_sps_job*.root encontrado em ${MINIAOD_DIR}" >&2
        exit 1
    fi
    echo "=== 2) Rodando DAS Ntupliser em ${N_FILES} arquivos (${N_JOBS} fatias) ==="
    split -d -n "l/${N_JOBS}" "${SLICE_DIR}/all_files.txt" "${SLICE_DIR}/slice_"

    NODUP_CFG="${WORK_DIR}/run_ntupliser_nodup.py"
    cat > "${NODUP_CFG}" << EOF
import FWCore.ParameterSet.Config as cms
exec(compile(open("${DAS_BASE}/Core/Ntupliser/python/Ntupliser_cfg.py", encoding="utf-8").read(), "${DAS_BASE}/Core/Ntupliser/python/Ntupliser_cfg.py", "exec"))
process.source.duplicateCheckMode = cms.untracked.string("noDuplicateCheck")
EOF

    pids=()
    for sf in "${SLICE_DIR}"/slice_*; do
        sname="$(basename "${sf}")"
        in_csv="$(awk '{printf "%sfile:%s", (NR>1?",":""), $0}' "${sf}")"
        run_das "das-cmssw el8 cmsRun \"${NODUP_CFG}\" inputFiles=\"${in_csv}\" outputFile=\"${WORK_DIR}/S0_raw/${sname}.root\" configFile=\"${CFG_JSON}\"" &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do
        wait "${pid}"
    done
    rm -rf "${SLICE_DIR}"
else
    echo "[DRY-RUN] Agregaria .meta.json e rodaria Ntupliser_cfg.py em ${N_JOBS} fatias"
fi

echo "=== 3) Rodando cadeia de calibracao MC identica ao M6_jer ==="
run_das "parallel -j${N_JOBS} mergeNtuples '${WORK_DIR}/S0_raw' '${WORK_DIR}/S1_merged' /dev/null /dev/null -f"
cleanup_dir "${WORK_DIR}/S0_raw"

run_das "parallel -j${N_JOBS} applyRochesterCorr '${WORK_DIR}/S1_merged' '${WORK_DIR}/S2_roch' '${ROCCO_TXT}' 0 -f"
cleanup_dir "${WORK_DIR}/S1_merged"

run_das "parallel -j${N_JOBS} applyJEScorrections '${WORK_DIR}/S2_roch' '${WORK_DIR}/S3_jec' '${JEC_JSON_MC}' '${JEC_CAMP_MC}' -f"
cleanup_dir "${WORK_DIR}/S2_roch"

run_das "parallel -j${N_JOBS} applyMuonSelection '${WORK_DIR}/S3_jec' '${WORK_DIR}/S4_muid' '${MUON_ID_MC}' -f"
cleanup_dir "${WORK_DIR}/S3_jec"

run_das "parallel -j${N_JOBS} applyMuonSelection '${WORK_DIR}/S4_muid' '${WORK_DIR}/S5_muiso' '${MUON_ISO_MC}' -f"
cleanup_dir "${WORK_DIR}/S4_muid"

run_das "parallel -j${N_JOBS} applyDPSskim '${WORK_DIR}/S5_muiso' '${WORK_DIR}/S6_z_all' Muoncut Zcut CleanJets -f"
cleanup_dir "${WORK_DIR}/S5_muiso"

run_das "parallel -j${N_JOBS} applyJERsmearing '${WORK_DIR}/S6_z_all' '${WORK_DIR}/S7_jer' '${JEC_JSON_MC}' '${JER_CAMP_MC}' 3 /dev/null -f"
cleanup_dir "${WORK_DIR}/S6_z_all"

run_das "echo \"Entradas finais ${WORK_DIR}/S7_jer: \$(printEntries '${WORK_DIR}/S7_jer')\""
echo "=== Concluido: ${WORK_DIR}/S7_jer ==="
