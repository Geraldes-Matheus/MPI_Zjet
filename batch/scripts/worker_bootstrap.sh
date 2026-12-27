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

# Copia arquivo local ($1) para diretorio de saida ($2), usando xrdcp quando destino e' EOS.
save_output_file() {
    local src="$1"
    local dest_dir="$2"
    local base
    base="$(basename "$src")"
    if [[ "$dest_dir" == /eos/user/* ]]; then
        eos root://eosuser.cern.ch mkdir -p "$dest_dir" >/dev/null 2>&1 || true
        xrdcp -f "$src" "root://eosuser.cern.ch/${dest_dir}/${base}"
    elif [[ "$dest_dir" == /eos/cms/* ]]; then
        eos root://eoscms.cern.ch mkdir -p "$dest_dir" >/dev/null 2>&1 || true
        xrdcp -f "$src" "root://eoscms.cern.ch/${dest_dir}/${base}"
    else
        mkdir -p "$dest_dir"
        cp -f "$src" "${dest_dir}/${base}"
    fi
}
