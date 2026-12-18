#!/bin/bash
# =============================================================================
# prepare_hepmc_list.sh
# Gera file_list_all.txt com arquivos HEPMC ON e OFF do EOS
#
# Uso:
#   bash prepare_hepmc_list.sh         # usa os primeiros 100 arquivos (default)
#   bash prepare_hepmc_list.sh 200     # usa os primeiros 200 arquivos
# =============================================================================

set -e

EOS_HEPMC_ON="/eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_MPI/Pythia8/prd/on"
EOS_HEPMC_OFF="/eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_MPI/Pythia8/prd/off"
OUTPUT="file_list_all.txt"
N_FILES=${1:-100}

echo "=== Preparando lista de HEPMC ==="
echo "ON path    : $EOS_HEPMC_ON"
echo "OFF path   : $EOS_HEPMC_OFF"
echo "N arquivos : $N_FILES (on + off)"

# ---------- ON ----------
xrdfs eoscms.cern.ch ls "$EOS_HEPMC_ON" \
    | grep -E '\.hepmc(\.gz)?$' \
    | sort \
    | head -n "$N_FILES" \
    > on_raw.txt

N_ON=$(wc -l < on_raw.txt)
if [ "$N_ON" -eq 0 ]; then
    echo "ERRO: nenhum HEPMC ON encontrado"
    exit 1
fi

# ---------- OFF ----------
xrdfs eoscms.cern.ch ls "$EOS_HEPMC_OFF" \
    | grep -E '\.hepmc(\.gz)?$' \
    | sort \
    | head -n $N_FILES \
    > off_raw.txt

N_OFF=$(wc -l < off_raw.txt)
if [ "$N_OFF" -eq 0 ]; then
    echo "ERRO: nenhum HEPMC OFF encontrado"
    exit 1
fi

# ---------- Combinar ----------
sed 's/^/on /'  on_raw.txt  >  "$OUTPUT"
sed 's/^/off /' off_raw.txt >> "$OUTPUT"

rm on_raw.txt off_raw.txt

TOTAL=$(wc -l < "$OUTPUT")

echo "Arquivos ON : $N_ON"
echo "Arquivos OFF: $N_OFF"
echo "Total       : $TOTAL"
echo ""
echo "Primeiras 4 linhas:"
head -4 "$OUTPUT"
echo "..."
echo "Ultimas 4 linhas:"
tail -4 "$OUTPUT"
echo ""
echo "Pronto: $OUTPUT"