#!/bin/bash
# run_rivet.sh - processa uma única linha do arquivo de lista
# Uso: ./run_rivet.sh <numero_da_linha>

LINE_NUM=$1
LIST_FILE="file_list_all.txt"

# Extrai a linha
LINE=$(sed -n "${LINE_NUM}p" "$LIST_FILE")
if [ -z "$LINE" ]; then
    echo "Linha $LINE_NUM vazia"
    exit 1
fi

# Lê rótulo (on/off) e caminho do hepmc
LABEL=$(echo $LINE | awk '{print $1}')
HEPMC=$(echo $LINE | awk '{print $2}')

# Nome do arquivo de saída
OUTPUT="${LABEL}_${LINE_NUM}.yoda"

echo "Processando $LABEL: $HEPMC -> $OUTPUT"
rivet -a MyZJetsAnalysis "$HEPMC" -o "$OUTPUT"
