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

PYTHIA_INC=""
PYTHIA_LIB=""
HEPMC_INC=""
HEPMC_LIB=""
FASTJET_INC=""
FASTJET_LIB=""
LINK_FASTJET="${LINK_FASTJET:-0}"

if [ -n "${CMSSW_BASE:-}" ] && [ -d "${CMSSW_BASE}" ]; then
    unset PYTHONHOME PYTHONPATH
    # shellcheck disable=SC1091
    source /cvmfs/cms.cern.ch/cmsset_default.sh
    export SCRAM_ARCH="${SCRAM_ARCH:-el9_amd64_gcc12}"
    pushd "$CMSSW_BASE" > /dev/null
    eval "$(scramv1 runtime -sh)"

    if command -v pythia8-config > /dev/null 2>&1; then
        PYTHIA_INC="$(pythia8-config --includedir)"
        PYTHIA_LIB="$(pythia8-config --libdir)"
    else
        PYTHIA_BASE="$(scram tool tag pythia8 PYTHIA8_BASE 2>/dev/null || scram tool info pythia8 | awk -F= '/PYTHIA8_BASE=/{print $2; exit}')"
        PYTHIA_INC="${PYTHIA_BASE}/include"
        PYTHIA_LIB="${PYTHIA_BASE}/lib"
    fi

    HEPMC_BASE="$(scram tool tag hepmc HEPMC_BASE 2>/dev/null || scram tool info hepmc | awk -F= '/HEPMC_BASE=/{print $2; exit}')"
    HEPMC_INC="${HEPMC_BASE}/include"
    HEPMC_LIB="${HEPMC_BASE}/lib"
    if [ ! -f "${HEPMC_INC}/HepMC/GenEvent.h" ]; then
        HEPMC_INC="$(scram tool info hepmc_headers 2>/dev/null | awk -F= '/INCLUDE=/{print $2; exit}')"
    fi

    if [ "$LINK_FASTJET" -eq 1 ]; then
        if command -v fastjet-config > /dev/null 2>&1; then
            FJ_PREFIX="$(fastjet-config --prefix)"
            FASTJET_INC="${FJ_PREFIX}/include"
            FASTJET_LIB="${FJ_PREFIX}/lib"
        else
            FJ_BASE="$(scram tool tag fastjet FASTJET_BASE 2>/dev/null || scram tool info fastjet | awk -F= '/FASTJET_BASE=/{print $2; exit}')"
            FASTJET_INC="${FJ_BASE}/include"
            FASTJET_LIB="${FJ_BASE}/lib"
        fi
    fi

    popd > /dev/null
fi

if [ -z "$PYTHIA_INC" ] || [ ! -d "$PYTHIA_INC" ]; then
    PYTHIA_INC="${PYTHIA8_DIR}/include"
    PYTHIA_LIB="${PYTHIA8_DIR}/lib"
fi
if [ -z "$HEPMC_INC" ] || [ ! -d "$HEPMC_INC" ]; then
    HEPMC_INC="${HEPMC_DIR}/include"
    HEPMC_LIB="${HEPMC_DIR}/lib"
fi

echo "PYTHIA_INC : $PYTHIA_INC"
echo "PYTHIA_LIB : $PYTHIA_LIB"
echo "HEPMC_INC  : $HEPMC_INC"
echo "HEPMC_LIB  : $HEPMC_LIB"
[ "$LINK_FASTJET" -eq 1 ] && echo "FASTJET    : $FASTJET_INC | $FASTJET_LIB"
echo "Compilando $SRC -> $OUT"

FJ_FLAGS=""
if [ "$LINK_FASTJET" -eq 1 ]; then
    FJ_FLAGS="-I${FASTJET_INC} -L${FASTJET_LIB} -Wl,-rpath,${FASTJET_LIB} -lfastjettools -lfastjet"
fi

g++ -O2 -std=c++17 -Wno-deprecated-declarations "$SRC" -o "$OUT" \
    -I"${PYTHIA_INC}" -I"${HEPMC_INC}" \
    -L"${PYTHIA_LIB}" -Wl,-rpath,"${PYTHIA_LIB}" -lpythia8 \
    -L"${HEPMC_LIB}"  -Wl,-rpath,"${HEPMC_LIB}"  -lHepMC -lHepMCfio \
    ${FJ_FLAGS} -lz -ldl

echo "Compilacao OK: $OUT"
