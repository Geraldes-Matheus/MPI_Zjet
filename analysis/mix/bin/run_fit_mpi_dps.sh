#!/bin/bash
set -euo pipefail

BASE="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/mix"
MERGED="${BASE}/output/partial_onoffmix/merged_onoffmix.npz"
OUTDIR="${BASE}/plots/fit_mpi_dps"
SCRIPT="${BASE}/src/fit_mpi_dps.py"

if [[ ! -f "${MERGED}" ]]; then
    echo "ERROR: nao encontrado: ${MERGED}"; exit 1
fi
if [[ ! -f "${SCRIPT}" ]]; then
    echo "ERROR: nao encontrado: ${SCRIPT}"; exit 1
fi

mkdir -p "${OUTDIR}"

echo "============================================================"
echo " Fit MPI completo (ON-OFF) com template DPS"
echo "   R_MPI(x) = A_DPS * T_DPS(x)"
echo "============================================================"
echo "Input : ${MERGED}"
echo "Output: ${OUTDIR}"
echo ""

python3 "${SCRIPT}" "${MERGED}" "${OUTDIR}" --vif-z 3.0 --vif-p 1.24

echo ""
echo "============================================================"
echo "Concluido."
echo "============================================================"
