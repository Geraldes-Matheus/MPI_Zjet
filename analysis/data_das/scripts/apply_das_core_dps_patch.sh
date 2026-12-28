#!/usr/bin/env bash
set -euo pipefail

# apply_das_core_dps_patch.sh -- Apply Etapa 3A C++ fixes to DasAnalysisSystem/Core
# on branch feature/DPS-v2 and rebuild DAS tools in LCG_109.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
DAS_BASE="${DAS_BASE:-${HOME}/DasAnalysisSystem}"
BRANCH="feature/DPS-v2"
NO_BUILD=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --das-base) DAS_BASE="$2"; shift 2 ;;
    --branch) BRANCH="$2"; shift 2 ;;
    --no-build) NO_BUILD=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--das-base DIR] [--branch NAME] [--no-build]"
      exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

CORE_DIR="${DAS_BASE}/Core"
if [[ ! -d "${CORE_DIR}" ]]; then
  echo "ERROR: DAS Core directory not found: ${CORE_DIR}" >&2
  exit 1
fi

git -C "${CORE_DIR}" checkout -B "${BRANCH}"
PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" python3 -m analysis.data_das.patches.patch_das_core_dps --core-dir "${CORE_DIR}"
git -C "${CORE_DIR}" diff --stat

if [[ "${NO_BUILD}" -eq 0 ]]; then
  env -i HOME="$HOME" USER="$USER" PATH="/usr/local/bin:/usr/bin:/bin" \
    TERM="${TERM:-xterm}" KRB5CCNAME="${KRB5CCNAME:-}" \
    bash -lc "
      cd '${DAS_BASE}'
      source /cvmfs/sft.cern.ch/lcg/views/LCG_109/x86_64-el9-gcc15-opt/setup.sh
      cmake --build build/Core --target install -j\$(nproc)
      source tools/setup.sh >/dev/null 2>&1
      applyDPSskim -h | grep -q jetveto
      echo 'Verified: applyDPSskim installed with jetveto'
    "
fi
