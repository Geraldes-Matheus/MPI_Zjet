#!/bin/bash
# =============================================================================
# worker_bootstrap.sh
# Bootstrap padrao para workers HTCondor: desempacota job_package.tar.gz,
# carrega config/cern.env (se existir), configura LCG e PYTHONPATH.
# =============================================================================

if [ -f "job_package.tar.gz" ]; then
    tar -xzf "job_package.tar.gz"
fi

if [ -f "config/cern.env" ]; then
    set -a
    # shellcheck disable=SC1091
    source "config/cern.env"
    set +a
elif [ -f "config/paths.example.env" ]; then
    echo "[AVISO] config/cern.env ausente no worker; usando variaveis do ambiente."
fi

LCG_SETUP="${LCG_SETUP:-/cvmfs/sft.cern.ch/lcg/views/LCG_106/x86_64-el9-gcc13-opt/setup.sh}"
if [ -r "$LCG_SETUP" ] && [ -z "${LCG_VIEW_LOADED:-}" ]; then
    # shellcheck disable=SC1090
    source "$LCG_SETUP"
    export LCG_VIEW_LOADED=1
fi

export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}${PYTHON_LIBS:+:${PYTHON_LIBS}}"
