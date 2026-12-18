#!/bin/bash
# generate_file_list_xsec.sh
# Cria o arquivo file_list_xsec.txt para o submit_xsec.sub

OUTPUT="file_list_xsec.txt"
BASE_DIR="/eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_MPI/Pythia8"

# Limpa ou cria o arquivo de saída
> "$OUTPUT"

echo "Mapeando arquivos Z-only..."
for file in "${BASE_DIR}"/mixing/Zonly/off/*.hepmc.gz; do
    # Verifica se o arquivo realmente existe para evitar wildcards vazios
    if [ -f "$file" ]; then
        echo "zonly $file" >> "$OUTPUT"
    fi
done

echo "Mapeando arquivos Dijet-only..."
for file in "${BASE_DIR}"/mixing/DijetOnly/off/*.hepmc.gz; do
    if [ -f "$file" ]; then
        echo "dijetonly $file" >> "$OUTPUT"
    fi
done

echo "Mapeando arquivos Z+jets (ON)..."
for file in "${BASE_DIR}"/prd/on/*.hepmc.gz; do
    if [ -f "$file" ]; then
        echo "on $file" >> "$OUTPUT"
    fi
done

NFILES=$(wc -l < "$OUTPUT")

echo "Concluído! $NFILES arquivos mapeados em $OUTPUT."
