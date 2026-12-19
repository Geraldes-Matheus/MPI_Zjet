#!/bin/bash
# =============================================================================
# run_hooks_comparison.sh
# Compila e executa o teste comparativo hooks=off vs hooks=on em 1 arquivo LHE.
# Uso:
#   bash tests/physics/powheg_hooks_validation/run_hooks_comparison.sh <lhe_file> [max_events] [seed]
# =============================================================================
set -e

LHE_FILE="$1"
MAX_EVENTS="${2:-20000}"
SEED="${3:-12345}"

if [ -z "$LHE_FILE" ] || [ ! -f "$LHE_FILE" ]; then
    echo "Uso: $0 <lhe_file> [max_events] [seed]"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

if [ -f "${REPO_ROOT}/config/cern.env" ]; then
    set -a
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/config/cern.env"
    set +a
fi

LCG_SETUP="${LCG_SETUP:-/cvmfs/sft.cern.ch/lcg/views/LCG_106/x86_64-el9-gcc13-opt/setup.sh}"
[ -r "$LCG_SETUP" ] && source "$LCG_SETUP"

OUT_DIR="${SCRIPT_DIR}/out"
mkdir -p "$OUT_DIR"

BIN="${OUT_DIR}/shower_powheg_validation"
g++ -O2 "${SCRIPT_DIR}/shower_powheg_validation.cc" -o "$BIN" \
    -I"${PYTHIA8_DIR}/include" -I"${HEPMC_DIR}/include" \
    -L"${PYTHIA8_DIR}/lib" -lpythia8 \
    -L"${HEPMC_DIR}/lib" -lHepMC -lHepMCfio \
    -Wl,-rpath,"${PYTHIA8_DIR}/lib" -Wl,-rpath,"${HEPMC_DIR}/lib" \
    -lz -ldl

echo "--- Rodando baseline (hooks=off, MPI=off) ---"
"$BIN" "$LHE_FILE" off off 2 0 "${OUT_DIR}/val_hooks_off.hepmc.gz" "$SEED" "$MAX_EVENTS"

echo "--- Rodando PowhegHooks (hooks=on, nFinal=2, MPIveto=0, MPI=off) ---"
"$BIN" "$LHE_FILE" off on 2 0 "${OUT_DIR}/val_hooks_on.hepmc.gz" "$SEED" "$MAX_EVENTS"

echo "--- Rodando workers PRL/PRD para comparacao ---"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
python3 -m analysis.prl_observables.src.ana_zjets_PRL_worker "${OUT_DIR}/val_hooks_off.hepmc.gz" off hooks_off
python3 -m analysis.prl_observables.src.ana_zjets_PRL_worker "${OUT_DIR}/val_hooks_on.hepmc.gz" off hooks_on

echo "Concluido! Compare <pT,lead> vs pT(Z) entre hooks_off e hooks_on em ${OUT_DIR}."
