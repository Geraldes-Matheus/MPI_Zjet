#!/bin/bash
# =============================================================================
# compile_shower_minnlo_cp5.sh
# Compila shower_minnlo_cp5_hepmc.cc usando CMSSW (preferencial, com LHAPDF6 +
# NNPDF31_nnlo_as_0118 para CP5) ou variaveis PYTHIA8_DIR/HEPMC_DIR.
#
# Uso:
#   bash mc_generation/pythia8/scripts/compile_shower_minnlo_cp5.sh [src.cc] [out_bin]
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

SRC="${1:-${REPO_ROOT}/mc_generation/pythia8/src/shower_minnlo_cp5_hepmc.cc}"
OUT="${2:-${REPO_ROOT}/mc_generation/pythia8/bin/shower_minnlo_cp5_hepmc}"

if [ ! -f "$SRC" ]; then
    echo "ERRO: fonte C++ nao encontrado: $SRC"
    exit 1
fi

mkdir -p "$(dirname "$OUT")"

# Carrega config/cern.env se existir (sem LCG para nao conflitar com CMSSW)
if [ -f "${REPO_ROOT}/config/cern.env" ]; then
    set -a
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/config/cern.env"
    set +a
fi

if [ -n "${CMSSW_BASE:-}" ] && [ -d "${CMSSW_BASE}" ]; then
    unset PYTHONHOME PYTHONPATH
    # shellcheck disable=SC1091
    source /cvmfs/cms.cern.ch/cmsset_default.sh
    export SCRAM_ARCH="${SCRAM_ARCH:-el9_amd64_gcc12}"
    pushd "$CMSSW_BASE" > /dev/null
    eval "$(scramv1 runtime -sh)"
    PYTHIA_INC="$(scram tool tag pythia8 INCLUDE)"
    PYTHIA_LIB="$(scram tool tag pythia8 LIBDIR)"
    HEPMC_INC="$(scram tool tag hepmc INCLUDE)"
    HEPMC_LIB="$(scram tool tag hepmc LIBDIR)"
    popd > /dev/null
else
    PYTHIA_INC="${PYTHIA8_DIR}/include"
    PYTHIA_LIB="${PYTHIA8_DIR}/lib"
    HEPMC_INC="${HEPMC_DIR}/include"
    HEPMC_LIB="${HEPMC_DIR}/lib"
fi

echo "Compilando $SRC -> $OUT"
g++ -O2 -std=c++17 "$SRC" -o "$OUT" \
    -I"${PYTHIA_INC}" -I"${HEPMC_INC}" \
    -L"${PYTHIA_LIB}" -Wl,-rpath,"${PYTHIA_LIB}" -lpythia8 \
    -L"${HEPMC_LIB}"  -Wl,-rpath,"${HEPMC_LIB}"  -lHepMC -lHepMCfio \
    -lz -ldl

echo "Compilacao OK: $OUT"
