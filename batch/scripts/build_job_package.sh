#!/bin/bash
# =============================================================================
# build_job_package.sh
# Empacota analysis/ e config/ em job_package.tar.gz para submissao HTCondor.
# Uso:
#   bash batch/scripts/build_job_package.sh [--include-local-env]
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUT_PKG="${REPO_ROOT}/job_package.tar.gz"

INCLUDE_LOCAL_ENV=0
if [ "${1:-}" = "--include-local-env" ]; then
    INCLUDE_LOCAL_ENV=1
fi

EXCLUDES=(
    --exclude='__pycache__'
    --exclude='*.pyc'
    --exclude='output'
    --exclude='plots'
    --exclude='*.npz'
    --exclude='*.png'
    --exclude='*.pdf'
    --exclude='*.hepmc*'
    --exclude='*.root'
    --exclude='config/condor_paths.inc'
)

if [ "$INCLUDE_LOCAL_ENV" -eq 0 ]; then
    EXCLUDES+=(--exclude='config/cern.env')
fi

cd "$REPO_ROOT"
tar "${EXCLUDES[@]}" -czf "$OUT_PKG" analysis config batch/scripts/worker_bootstrap.sh

echo "Pacote Condor gerado: $OUT_PKG"
ls -lh "$OUT_PKG"
