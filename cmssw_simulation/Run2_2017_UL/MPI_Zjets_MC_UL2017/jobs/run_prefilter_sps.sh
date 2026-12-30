#!/bin/bash
# =============================================================================
# run_prefilter_sps.sh
# Wrapper HTCondor (el9 / LCG_106) para rodar hepmc_prefilter_sps.py --batch-json.
# Uso: run_prefilter_sps.sh <batch_json>
# =============================================================================
set -eo pipefail

BATCH_JSON="${1:-}"
if [ -z "${BATCH_JSON}" ] || [ ! -f "${BATCH_JSON}" ]; then
    echo "ERRO: arquivo batch JSON ausente: '${BATCH_JSON}'" >&2
    exit 2
fi

if [ -f "worker_bootstrap.sh" ]; then
    # shellcheck disable=SC1091
    source "worker_bootstrap.sh"
elif [ -f "batch/scripts/worker_bootstrap.sh" ]; then
    # shellcheck disable=SC1091
    source "batch/scripts/worker_bootstrap.sh"
fi

PREFILTER_PY="hepmc_prefilter_sps.py"
if [ ! -f "${PREFILTER_PY}" ]; then
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    PREFILTER_PY="${SCRIPT_DIR}/../scripts/hepmc_prefilter_sps.py"
fi

SCRATCH_DIR="${_CONDOR_SCRATCH_DIR:-/tmp/${USER}}/sps_prefilter_$$"
mkdir -p "${SCRATCH_DIR}"
cleanup() {
    rm -rf "${SCRATCH_DIR}"
}
trap cleanup EXIT

echo "=== Iniciando pre-filtro SPS em lote ==="
echo "Hostname   : $(hostname)"
echo "Batch JSON : ${BATCH_JSON}"
echo "Scratch    : ${SCRATCH_DIR}"

python3 "${PREFILTER_PY}" --batch-json "${BATCH_JSON}" --scratch-dir "${SCRATCH_DIR}"

echo "=== Pre-filtro SPS em lote concluido ==="
