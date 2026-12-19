#!/bin/bash
# =============================================================================
# run_prd_merge.sh (analysis/prd_observables)
# Runner local/Condor para merge e estatisticas PRD (mpi | mix | cplots | stats).
# Corrige o check inexistente de mix_template_fit.txt e a pasta duplicada mix/mix.
# Uso: bash run_prd_merge.sh <mpi|mix|cplots|stats> [PARTIAL_DIR] [PLOT_DIR]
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
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}${PYTHON_LIBS:+:${PYTHON_LIBS}}"

MODE="${1:-mpi}"
OUT_BASE="${OUTPUT_BASE:-${REPO_ROOT}/output}"
RES_BASE="${REPO_ROOT}/results/figures"

case "$MODE" in
    mpi)
        PDIR="${2:-${OUT_BASE}/partial_prd}"
        ODIR="${3:-${RES_BASE}/prd}"
        mkdir -p "$ODIR"
        python3 -m analysis.prd_observables.src.ana_zjets_MPIobs_prd_merge "$PDIR" "$ODIR"
        ;;
    mix)
        PDIR="${2:-${OUT_BASE}/partial_prd_mix}"
        ODIR="${3:-${RES_BASE}/prd_mix}"
        mkdir -p "$ODIR"
        python3 -m analysis.prd_observables.src.ana_zjets_MPIobs_prd_merge_mix "$PDIR" "$ODIR"
        ;;
    cplots)
        PDIR="${2:-${OUT_BASE}/ctrl_partial}"
        ODIR="${3:-${RES_BASE}/control_plots}"
        mkdir -p "$ODIR"
        python3 -m analysis.prd_observables.src.ctrl_plots_merge "$PDIR" "$ODIR"
        ;;
    stats)
        PDIR="${2:-${OUT_BASE}/partial_prd}"
        python3 -m analysis.prd_observables.src.stats_prd "$PDIR"
        ;;
    *)
        echo "ERRO: MODE invalido '$MODE' (use mpi, mix, cplots ou stats)."
        exit 1
        ;;
esac
