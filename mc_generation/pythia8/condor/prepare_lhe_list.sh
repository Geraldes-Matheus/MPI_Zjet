#!/bin/bash
# =============================================================================
# prepare_lhe_list.sh
# Gera file_list_lhe_all.txt com os primeiros N arquivos LHE do EOS.
# Deve ser rodado ANTES de condor_submit submit_shower_prd.sub
#
# Uso:
#   bash prepare_lhe_list.sh         # usa os primeiros 100 arquivos (default)
#   bash prepare_lhe_list.sh 200     # usa os primeiros 200 arquivos
# =============================================================================

set -e

EOS_LHE="/eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_POWHEG/Zjets/prd/lhe"
OUTPUT="file_list_lhe_all.txt"
N_FILES=${1:-100}   # quantos arquivos usar (default: 100)

echo "=== Preparando lista de LHE ==="
echo "EOS path   : $EOS_LHE"
echo "N arquivos : $N_FILES (on + $N_FILES off = $((N_FILES*2)) jobs total)"

# Listar e ordenar
xrdfs eoscms.cern.ch ls "$EOS_LHE" \
    | grep "\.lhe$" \
    | sort \
    | head -n $N_FILES \
    > lhe_raw.txt

N=$(wc -l < lhe_raw.txt)
if [ "$N" -eq 0 ]; then
    echo "ERRO: nenhum LHE encontrado em $EOS_LHE"
    exit 1
fi
echo "Arquivos encontrados: $N"

# Gerar lista combinada on + off
sed 's/^/on /'  lhe_raw.txt >  "$OUTPUT"
sed 's/^/off /' lhe_raw.txt >> "$OUTPUT"
rm lhe_raw.txt

TOTAL=$(wc -l < "$OUTPUT")
echo "Lista gerada: $OUTPUT ($TOTAL linhas)"
echo ""
echo "Primeiras 4 linhas:"
head -4 "$OUTPUT"
echo "..."
echo "Ultimas 4 linhas:"
tail -4 "$OUTPUT"
echo ""
echo "Agora submeta: condor_submit submit_shower_prd.sub"