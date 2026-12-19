#!/bin/bash
# =============================================================================
# run_prl_merge.sh (analysis/prl_observables)
# Runner local/Condor para merge PRL (onoff | mix).
# Corrige a pasta duplicada mix/mix do script antigo.
# Uso: bash run_prl_merge.sh <onoff|mix> [PARTIAL_DIR] [PLOT_DIR]
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

if [ -f "${REPO_ROOT}/config/cern.env" ]; then
    set -a
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/config/cern.env"
    set +a
fi

LCG_SETUP="${LCG_SETUP:-/cvmfs/sft.cern.ch/lcg/views/LCG_106/x86_64-el9-gcc13-opt/setup.sh}"
if [ -r "$LCG_SETUP" ] && [ -z "${LCG_VIEW_LOADED:-}" ]; then
    # shellcheck disable=SC1090
    source "$LCG_SETUP"
    export LCG_VIEW_LOADED=1
fi
export PYTHONPATH="${REPO_ROOT}${PYTHON_LIBS:+:${PYTHON_LIBS}}${PYTHONPATH:+:${PYTHONPATH}}"

MODE="${1:-onoff}"
OUT_BASE="${OUTPUT_BASE:-${REPO_ROOT}/output}"
RES_BASE="${REPO_ROOT}/results/figures"

case "$MODE" in
    onoff)
        PDIR="${2:-${OUT_BASE}/partial_PRL}"
        ODIR="${3:-${RES_BASE}/prl}"
        mkdir -p "$ODIR"
        python3 -m analysis.prl_observables.src.ana_zjets_PRL_merge "$PDIR" "$ODIR"
        ;;
    mix)
        PDIR="${2:-${OUT_BASE}/partial_PRL}"
        ODIR="${3:-${RES_BASE}/prl_mix}"
        mkdir -p "$ODIR"
        python3 -m analysis.prl_observables.src.ana_zjets_PRL_merge_mix "$PDIR" "$ODIR"
        ;;
    *)
        echo "ERRO: MODE invalido '$MODE' (use onoff ou mix)."
        exit 1
        ;;
esac
