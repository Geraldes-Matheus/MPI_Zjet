#!/bin/bash
# =============================================================================
# run_mixing.sh
# Wrapper HTCondor para o event mixing (Z-only x dijet-only -> HepMC misto).
#
# Argumentos:
#   $1 = Z_PATH       : caminho do HepMC.gz Z-only no EOS
#   $2 = DIJET_PATHS  : um ou mais caminhos dijet-only, separados por ';'
#   $3 = PROCESS_ID   : $(Process) do Condor
#   $4 = CLUSTER_ID   : $(Cluster) do Condor
# =============================================================================

set -e

Z_PATH=$1
DIJET_PATHS_STR=$2
PROCESS_ID=$3
CLUSTER_ID=$4

if [ -z "$Z_PATH" ] || [ -z "$DIJET_PATHS_STR" ] || [ -z "$PROCESS_ID" ] || [ -z "$CLUSTER_ID" ]; then
    echo "ERRO: argumentos faltando"
    echo "Uso: $0 <z_eos_path> <dijet_eos_paths_semicolon_sep> <process_id> <cluster_id>"
    exit 1
fi

SEED=$(( (CLUSTER_ID * 100003 + PROCESS_ID * 7919) % 899999999 + 1 ))

EOS_OUT_BASE="/eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_MPI/Pythia8/mixing/Mixed"
WORKER_SCRIPT="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/MC/src/eventmixing/mix_events_worker.py"

echo "===== EVENT MIXING WORKER START ====="
echo "Z path       : $Z_PATH"
echo "Dijet paths  : $DIJET_PATHS_STR"
echo "Seed         : $SEED"
echo "Process ID   : $PROCESS_ID"
echo "Cluster ID   : $CLUSTER_ID"
echo "Host         : $(hostname)"
echo "Date         : $(date)"

# =============================================================================
# SETUP LCG ENVIRONMENT (mesmo padrao do run_ana_mc_prd.sh)
# =============================================================================
echo "--- Setup LCG ---"
source /cvmfs/sft.cern.ch/lcg/views/LCG_106/x86_64-el9-gcc13-opt/setup.sh

# Bibliotecas Python customizadas, se houver
export PYTHONPATH=/eos/user/m/mgeralde/python_libs:$PYTHONPATH

# Verifica imports necessarios para o mix_events_worker.py
python3 -c "import pyhepmc, fastjet, vector; print('imports OK')"

# =============================================================================
# PASSO 1: copiar inputs do EOS para o scratch local
# =============================================================================
echo "--- Copiando inputs do EOS ---"

Z_LOCAL="z_input.hepmc.gz"
xrdcp -f "root://eoscms.cern.ch/${Z_PATH}" "$Z_LOCAL"
echo "Z copiado: $(ls -lh $Z_LOCAL)"

DIJET_LOCAL_ARGS=""
IFS=';' read -ra DIJET_ARR <<< "$DIJET_PATHS_STR"
i=0
for DPATH in "${DIJET_ARR[@]}"; do
    [ -z "$DPATH" ] && continue
    DLOCAL="dijet_input_${i}.hepmc.gz"
    xrdcp -f "root://eoscms.cern.ch/${DPATH}" "$DLOCAL"
    DIJET_LOCAL_ARGS="$DIJET_LOCAL_ARGS $DLOCAL"
    i=$((i+1))
done
echo "Dijet copiados: $i arquivo(s)"

# =============================================================================
# PASSO 2: rodar o mixing
# =============================================================================
echo "--- Rodando mix_events_worker.py ---"
echo "Inicio: $(date)"

OUTPUT_LOCAL="mixed_seed${SEED}.hepmc.gz"

python3 "$WORKER_SCRIPT" \
    --z-file "$Z_LOCAL" \
    --dijet-files $DIJET_LOCAL_ARGS \
    --output "$OUTPUT_LOCAL" \
    --seed "$SEED"

echo "Fim: $(date)"

[ -f "$OUTPUT_LOCAL" ] || { echo "ERRO: mixed.hepmc.gz nao gerado!"; exit 1; }
echo "Output local: $(ls -lh $OUTPUT_LOCAL)"

# =============================================================================
# PASSO 3: enviar para EOS
# =============================================================================
echo "--- Enviando para EOS ---"

OUTPUT_NAME="mixed_zdijet_seed${SEED}_${PROCESS_ID}.hepmc.gz"
EOS_DEST="root://eoscms.cern.ch//${EOS_OUT_BASE}/${OUTPUT_NAME}"
EOS_DEST_FS="${EOS_OUT_BASE}/${OUTPUT_NAME}"

xrdcp -f "$OUTPUT_LOCAL" "$EOS_DEST"

EOS_SIZE=$(xrdfs eoscms.cern.ch stat "$EOS_DEST_FS" 2>/dev/null \
    | grep "Size:" | awk '{print $2}' || echo "0")
LOCAL_SIZE=$(wc -c < "$OUTPUT_LOCAL")
echo "Local : $LOCAL_SIZE bytes"
echo "EOS   : $EOS_SIZE bytes"
if [ "$EOS_SIZE" != "$LOCAL_SIZE" ]; then
    echo "AVISO: tamanho local ($LOCAL_SIZE) != EOS ($EOS_SIZE)"
fi

# =============================================================================
# LIMPEZA
# =============================================================================
rm -f "$Z_LOCAL" $DIJET_LOCAL_ARGS "$OUTPUT_LOCAL"

echo ""
echo "========== JOB DONE (mixing) =========="
echo "Seed   : $SEED"
echo "Output : ${EOS_OUT_BASE}/${OUTPUT_NAME}"
echo "Date   : $(date)"
