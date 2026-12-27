#!/bin/bash
# make_file_list_validation.sh   (v2)
# Gera file_list_validation.txt (WORKER,LABEL,HEPMC_PATH) para o submit_validation.sub.
#
# Variaveis opcionais:
#   BASE          raiz dos dados (default: o seu EOS)
#   NMAX_Z        max de arquivos Z-only validados          (default 60)
#   NJ_PER_BIN    max de arquivos dijet por bin de pTHat    (default 10)
#   NMAX_PRD      max de arquivos por amostra prd on/off    (default 60)
#
# Regras:
#   - dijet: le o diretorio HardQCD (v2, com sidecar .xsec.json); arquivo sem
#     sidecar e' ignorado. O limite e' POR BIN, nao global: o val_merge pesa cada
#     arquivo por sigma/N e divide pelo numero de arquivos do bin, entao todo bin
#     precisa aparecer (com qualquer numero >= 1 de arquivos).
#   - mix: so entram arquivos com .mix.json ao lado; cada arquivo gera 4 jobs
#     (zside, dijet, combined, mixcheck).
set -u
BASE=${BASE:-/eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_MPI/Pythia8}
NMAX_Z=${NMAX_Z:-60}
NJ_PER_BIN=${NJ_PER_BIN:-10}
NMAX_PRD=${NMAX_PRD:-60}
OUT=${OUT:-file_list_validation.txt}
> "$OUT"

n=0
for f in "$BASE"/mixing/Zonly/off/*.hepmc.gz; do
    [ -e "$f" ] || continue
    [ "$n" -ge "$NMAX_Z" ] && break
    echo "zside,zonly,$f" >> "$OUT"; n=$((n+1))
done

declare -A perbin
skipped=0
for f in "$BASE"/mixing/HardQCD/*.hepmc.gz; do
    [ -e "$f" ] || continue
    if [ ! -f "$f.xsec.json" ]; then skipped=$((skipped+1)); continue; fi
    bn=$(basename "$f")
    if [[ "$bn" =~ pthat([0-9.]+)_([0-9.]+) ]]; then key="${BASH_REMATCH[1]}_${BASH_REMATCH[2]}"; else key="unknown"; fi
    c=${perbin[$key]:-0}
    [ "$c" -ge "$NJ_PER_BIN" ] && continue
    perbin[$key]=$((c+1))
    echo "dijet,dijet,$f" >> "$OUT"
done

nm=0; nm_skip=0
for f in "$BASE"/mixing/Mixed/*.hepmc.gz; do
    [ -e "$f" ] || continue
    if [ ! -f "$f.mix.json" ]; then nm_skip=$((nm_skip+1)); continue; fi
    {
      echo "zside,mix,$f"
      echo "dijet,mix,$f"
      echo "combined,mix,$f"
      echo "mixcheck,mix,$f"
    } >> "$OUT"
    nm=$((nm+1))
done

for lab in on off; do
    n=0
    for f in "$BASE"/prd/$lab/*.hepmc.gz; do
        [ -e "$f" ] || continue
        [ "$n" -ge "$NMAX_PRD" ] && break
        echo "combined,$lab,$f" >> "$OUT"; n=$((n+1))
    done
done

echo "Linhas geradas      : $(wc -l < "$OUT")"
echo "Arquivos mix        : $nm (sem .mix.json, ignorados: $nm_skip)"
echo "Dijet sem sidecar   : $skipped (ignorados)"
echo "Dijet por bin       :"
for k in $(printf '%s\n' "${!perbin[@]}" | sort -t_ -k1,1n); do echo "    pTHat $k : ${perbin[$k]}"; done
echo "Por worker/label    :"
cut -d, -f1,2 "$OUT" | sort | uniq -c | sed 's/^/    /'