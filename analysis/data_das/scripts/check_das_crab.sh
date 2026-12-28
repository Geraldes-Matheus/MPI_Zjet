#!/usr/bin/env bash
set -euo pipefail

# check_das_crab.sh -- Check status, resubmit, or report CRAB3 tasks for Run 2017H Data & MC.

ACTION="status"
WORK_DIR="${HOME}/das_2017H_ntuples"
DAS_BASE="${DAS_BASE:-${HOME}/DasAnalysisSystem}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --action) ACTION="$2"; shift 2 ;;
    --work-dir) WORK_DIR="$2"; shift 2 ;;
    --das-base) DAS_BASE="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--action status|resubmit|report] [--work-dir DIR] [--das-base DIR]"
      exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

env -i HOME="$HOME" USER="$USER" PATH="/usr/local/bin:/usr/bin:/bin" \
  TERM="${TERM:-xterm}" KRB5CCNAME="${KRB5CCNAME:-}" \
  X509_USER_PROXY="${X509_USER_PROXY:-/tmp/x509up_u$(id -u)}" \
  bash -lc "
    cd '${DAS_BASE}' && source tools/setup.sh >/dev/null 2>&1
    for d in '${WORK_DIR}'/prod_data/*/crab_* '${WORK_DIR}'/prod_mc/*/crab_*; do
      [ -d \"\$d\" ] || continue
      echo \"=== \$(basename \"\$(dirname \"\$d\")\") ===\"
      if [[ \"\$d\" == *prod_mc* ]]; then
        IMG=el9
      else
        IMG=el8
      fi
      das-cmssw \"\$IMG\" crab '${ACTION}' -d \"\$d\" | grep -E 'Status on the|Jobs status|Probe Jobs|Output dataset|Task name' || true
    done
  "
