#!/bin/bash

set -euo pipefail

# =============================================================================

# CONFIGURACAO

# =============================================================================

BASE="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/mix"

MERGED="${BASE}/output/partial_onoffmix/merged_onoffmix.npz"

OUTDIR="${BASE}/plots/mpi_vs_dps"

PYTHON="python3"

SCRIPT="${BASE}/src/compare_mpi_dps.py"

# =============================================================================

# CHECKS

# =============================================================================

if [[ ! -f "${MERGED}" ]]; then

```
echo "ERROR:"
echo "Arquivo nao encontrado:"
echo "${MERGED}"

exit 1
```

fi

if [[ ! -f "${SCRIPT}" ]]; then

```
echo "ERROR:"
echo "Script nao encontrado:"
echo "${SCRIPT}"

exit 1
```

fi

mkdir -p "${OUTDIR}"

# =============================================================================

# RUN

# =============================================================================

echo "============================================================"
echo " MPI completo ON-OFF  vs  DPS MIX"
echo "============================================================"

echo "Input:"
echo "  ${MERGED}"

echo "Output:"
echo "  ${OUTDIR}"

echo ""

python3 "${SCRIPT}" "${MERGED}" "${OUTDIR}"

echo ""
echo "============================================================"
echo "Concluido."
echo "============================================================"

