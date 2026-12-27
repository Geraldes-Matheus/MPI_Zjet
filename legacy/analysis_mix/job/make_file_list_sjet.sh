#!/bin/bash
# make_file_list_sjet.sh <dir_dos_hepmc_HardQCD> [saida.txt]
# Gera a lista (1 arquivo por linha) para o queue do HTCondor. Exige o sidecar .xsec.json ao lado.
DIR="${1:?uso: $0 <dir> [saida.txt]}"; OUT="${2:-files_sjet.txt}"
: > "$OUT"; n=0; nosc=0
for f in "$DIR"/*.hepmc.gz; do
    [ -e "$f" ] || continue
    if [ -e "$f.xsec.json" ]; then echo "$f" >> "$OUT"; n=$((n+1)); else nosc=$((nosc+1)); fi
done
echo "$n arquivos em $OUT ($nosc sem sidecar, ignorados)"
