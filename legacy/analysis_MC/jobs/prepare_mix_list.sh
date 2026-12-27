#!/bin/bash
# =============================================================================
# prepare_mix_list.sh
# Gera list_mix.txt com arquivos HEPMC MIX do EOS
#
# Uso:
#   bash prepare_mix_list.sh         # usa os primeiros 100 arquivos (default)
#   bash prepare_mix_list.sh 200     # usa os primeiros 200 arquivos
# =============================================================================

set -e

EOS_HEPMC_MIX="/eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_MPI/Pythia8/mixing/Mixed"
OUTPUT="list_mix.txt"
N_FILES=${1:-100}

echo "=== Preparando lista de HEPMC MIX ==="
echo "MIX path   : $EOS_HEPMC_MIX"
echo "N arquivos : $N_FILES"

# ---------- MIX ----------
xrdfs eoscms.cern.ch ls "$EOS_HEPMC_MIX" \
    | grep -E '\.hepmc(\.gz)?$' \
    | sort \
    | head -n "$N_FILES" \
    > mix_raw.txt

N_MIX=$(wc -l < mix_raw.txt)

if [ "$N_MIX" -eq 0 ]; then
    echo "ERRO: nenhum arquivo HEPMC MIX encontrado"
    rm -f mix_raw.txt
    exit 1
fi

# ---------- Gerar lista ----------
sed 's/^/mix /' mix_raw.txt > "$OUTPUT"

rm mix_raw.txt

TOTAL=$(wc -l < "$OUTPUT")

echo "Arquivos MIX: $N_MIX"
echo "Total       : $TOTAL"
echo ""
echo "Primeiras 4 linhas:"
head -4 "$OUTPUT"
echo "..."
echo "Últimas 4 linhas:"
tail -4 "$OUTPUT"
echo ""
echo "Pronto: $OUTPUT"
