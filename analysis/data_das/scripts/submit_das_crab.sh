#!/usr/bin/env bash
set -euo pipefail

# submit_das_crab.sh -- Render JSON configs from templates and run mkNtuples
# (pilot, dryrun, or CRAB3 submission) for CMS Run 2017H Low-PU Data & 106X MC.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
CFG_DIR="${REPO_ROOT}/analysis/data_das/configs"

TARGET="all"
MODE="pilot"
WORK_DIR="${HOME}/das_2017H_ntuples"
DAS_BASE="${DAS_BASE:-${HOME}/DasAnalysisSystem}"
OUT_LFN=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target) TARGET="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --work-dir) WORK_DIR="$2"; shift 2 ;;
    --das-base) DAS_BASE="$2"; shift 2 ;;
    --out-lfn) OUT_LFN="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--target data|zerobias|mc|all] [--mode pilot|dryrun|submit] [--work-dir DIR] [--das-base DIR] [--out-lfn LFN]"
      exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "${OUT_LFN}" ]]; then
  if [[ -n "${EOS_BASE:-}" ]]; then
    OUT_LFN="${EOS_BASE#/eos/cms}/das_ntuples_2017H"
  else
    OUT_LFN="/store/group/phys_smp/ec/${USER}/MPI/das_ntuples_2017H"
  fi
fi

if ! voms-proxy-info >/dev/null 2>&1; then
  echo "ERROR: No valid VOMS proxy found. Run: voms-proxy-init --rfc --voms cms -valid 192:00" >&2
  exit 1
fi

mkdir -p "${WORK_DIR}/pilots" "${WORK_DIR}/prod_data" "${WORK_DIR}/prod_mc"

render_json() {
  local tmpl="$1"
  local dest="$2"
  local is_pilot="$3"
  python3 -c '
import json, sys
from pathlib import Path
tmpl, dest, out_lfn, is_pilot = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] == "1"
txt = Path(tmpl).read_text(encoding="utf-8").replace("${CRAB_OUT_LFN_BASE}", out_lfn)
data = json.loads(txt)
is_pilot and data.update({"maxEvents": 100, "name": "pilot_" + data["name"], "datasets": {k: {} for k in data.get("datasets", {})}})
Path(dest).write_text(json.dumps(data, indent=4) + "\n", encoding="utf-8")
' "$tmpl" "$dest" "$OUT_LFN" "$is_pilot"
}

run_mkntuples() {
  local img="$1"
  local subdir="$2"
  local json_path="$3"
  local flag="$4"
  env -i HOME="$HOME" USER="$USER" PATH="/usr/local/bin:/usr/bin:/bin" \
    TERM="${TERM:-xterm}" KRB5CCNAME="${KRB5CCNAME:-}" \
    X509_USER_PROXY="${X509_USER_PROXY:-/tmp/x509up_u$(id -u)}" \
    bash -lc "cd '${DAS_BASE}' && source tools/setup.sh >/dev/null 2>&1 && cd '${WORK_DIR}/${subdir}' && mkNtuples -i '${img}' ${flag} '${json_path}'"
}

IS_PILOT=0
MK_FLAG="-c"
SUB_DATA="prod_data"
SUB_MC="prod_mc"
if [[ "${MODE}" == "pilot" ]]; then
  IS_PILOT=1
  MK_FLAG="-t"
  SUB_DATA="pilots"
  SUB_MC="pilots"
elif [[ "${MODE}" == "dryrun" ]]; then
  MK_FLAG="-c -d"
fi

if [[ "${TARGET}" == "data" || "${TARGET}" == "all" ]]; then
  DATA_JSON="${WORK_DIR}/${SUB_DATA}/Data_Run2017H_LowPU.json"
  render_json "${CFG_DIR}/data_run2017h_lowpu.json.tmpl" "${DATA_JSON}" "${IS_PILOT}"
  run_mkntuples "el8" "${SUB_DATA}" "${DATA_JSON}" "${MK_FLAG}"
fi

if [[ "${TARGET}" == "zerobias" || "${TARGET}" == "all" ]]; then
  ZB_JSON="${WORK_DIR}/${SUB_DATA}/ZeroBias_Run2017H_LowPU.json"
  render_json "${CFG_DIR}/zerobias_run2017h_lowpu.json.tmpl" "${ZB_JSON}" "${IS_PILOT}"
  run_mkntuples "el8" "${SUB_DATA}" "${ZB_JSON}" "${MK_FLAG}"
fi

if [[ "${TARGET}" == "mc" || "${TARGET}" == "all" ]]; then
  MC_JSON="${WORK_DIR}/${SUB_MC}/MC_DYJets_MiNNLO_UL17_LowPU.json"
  render_json "${CFG_DIR}/mc_dyjets_minnlo_ul17_lowpu.json.tmpl" "${MC_JSON}" "${IS_PILOT}"
  run_mkntuples "el9" "${SUB_MC}" "${MC_JSON}" "${MK_FLAG}"
fi
