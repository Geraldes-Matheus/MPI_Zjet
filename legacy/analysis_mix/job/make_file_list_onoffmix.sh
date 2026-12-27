#!/bin/bash

ON_DIR="/eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_MPI/Pythia8/prd/on"
OFF_DIR="/eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_MPI/Pythia8/prd/off"
MIX_DIR="/eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_MPI/Pythia8/mixing/Mixed"

OUT="file_list_onoffmix.txt"

rm -f "$OUT"

echo "# LABEL,HEPMC_PATH" > "$OUT"

echo "Listando ON..."
find "$ON_DIR" -type f -name "*.hepmc.gz" | sort | while read -r f; do
    echo "on,$f" >> "$OUT"
done

echo "Listando OFF..."
find "$OFF_DIR" -type f -name "*.hepmc.gz" | sort | while read -r f; do
    echo "off,$f" >> "$OUT"
done

echo "Listando MIX..."
find "$MIX_DIR" -type f -name "*.hepmc.gz" | sort | while read -r f; do
    echo "mix,$f" >> "$OUT"
done

echo
echo "Arquivo criado: $OUT"
echo
echo "Número de arquivos por label:"
grep '^on,'  "$OUT" | wc -l | xargs echo "  ON :"
grep '^off,' "$OUT" | wc -l | xargs echo "  OFF:"
grep '^mix,' "$OUT" | wc -l | xargs echo "  MIX:"
echo
echo "Total:"
grep -v '^#' "$OUT" | grep -v '^$' | wc -l
