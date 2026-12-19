#!/bin/bash
# =============================================================================
# prepare_hepmc_list.sh
# Gera lista de arquivos HEPMC ON e OFF do EOS usando config/cern.env.
#
# Uso:
#   bash batch/scripts/prepare_hepmc_list.sh [N_FILES] [EOS_ON_DIR] [EOS_OFF_DIR] [OUTPUT_FILE]
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

if [ -f "${REPO_ROOT}/config/cern.env" ]; then
    set -a
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/config/cern.env"
    set +a
fi

N_FILES="${1:-100}"
EOS_HEPMC_ON="${2:-${EOS_BASE}/Data/MC_MPI/Pythia8/prd/on}"
EOS_HEPMC_OFF="${3:-${EOS_BASE}/Data/MC_MPI/Pythia8/prd/off}"
OUTPUT="${4:-file_list_all.txt}"

if [ -z "${EOS_HEPMC_ON}" ] || [ "${EOS_HEPMC_ON}" = "/Data/MC_MPI/Pythia8/prd/on" ]; then
    echo "ERRO: EOS_BASE nao configurado. Configure config/cern.env ou passe EOS_ON_DIR e EOS_OFF_DIR."
    exit 1
fi

echo "=== Preparando lista de HEPMC ==="
echo "ON path    : $EOS_HEPMC_ON"
echo "OFF path   : $EOS_HEPMC_OFF"
echo "N arquivos : $N_FILES (on + off)"

TMP_ON=$(mktemp)
TMP_OFF=$(mktemp)
trap 'rm -f "$TMP_ON" "$TMP_OFF"' EXIT

xrdfs eoscms.cern.ch ls "$EOS_HEPMC_ON" \
    | grep -E '\.hepmc(\.gz)?$' \
    | sort \
    | head -n "$N_FILES" \
    > "$TMP_ON"

N_ON=$(wc -l < "$TMP_ON")
if [ "$N_ON" -eq 0 ]; then
    echo "ERRO: nenhum HEPMC ON encontrado em $EOS_HEPMC_ON"
    exit 1
fi

xrdfs eoscms.cern.ch ls "$EOS_HEPMC_OFF" \
    | grep -E '\.hepmc(\.gz)?$' \
    | sort \
    | head -n "$N_FILES" \
    > "$TMP_OFF"

N_OFF=$(wc -l < "$TMP_OFF")
if [ "$N_OFF" -eq 0 ]; then
    echo "ERRO: nenhum HEPMC OFF encontrado em $EOS_HEPMC_OFF"
    exit 1
fi

sed 's/^/on /' "$TMP_ON" > "$OUTPUT"
sed 's/^/off /' "$TMP_OFF" >> "$OUTPUT"

TOTAL=$(wc -l < "$OUTPUT")
echo "Arquivos ON : $N_ON | OFF : $N_OFF | Total : $TOTAL"
echo "Pronto: $OUTPUT"
