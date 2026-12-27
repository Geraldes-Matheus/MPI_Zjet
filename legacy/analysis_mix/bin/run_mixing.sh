#!/bin/bash
# =============================================================================
# run_mixing.sh  (v2)
# Wrapper HTCondor para o event mixing (Z-only x dijet-only -> HepMC misto).
#
# Argumentos:
#   $1 = Z_PATH       : caminho do HepMC.gz Z-only no EOS
#   $2 = DIJET_PATHS  : caminhos dijet-only (TODOS os bins), separados por ';'
#   $3 = PROCESS_ID   : $(Process) do Condor
#   $4 = CLUSTER_ID   : $(Cluster) do Condor
#
# Opcoes do mixing por variavel de ambiente (defaults abaixo; o .sub pode
# sobrescrever com "environment = ..."):
#   MIX_K          eventos misturados por Z                 (--partners-per-z)
#   MIX_N          parceiros de jato por evento, 1 ou 2     (--n-partners)
#   MIX_PTZMAX     pre-corte em pT(Z) [GeV]; vazio = sem corte
#   MIX_PRE_PT     limiar de jato (anti-kt 0.4, todas as particulas) do
#                  prefiltro lado-jato; 0 = desligado
#   MIX_PRE_NJ     numero minimo de jatos acima de MIX_PRE_PT
#   MIX_SIGMA_EFF  sigma_eff em mb; vazio = NAO incluir (recomendado p/ templates)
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

MIX_K=${MIX_K:-3}
MIX_N=${MIX_N:-1}
MIX_PTZMAX=${MIX_PTZMAX-}      # sem ':' => MIX_PTZMAX= (vazio) desliga o pre-corte
MIX_PRE_PT=${MIX_PRE_PT:-0}
MIX_PRE_NJ=${MIX_PRE_NJ:-0}
MIX_SIGMA_EFF=${MIX_SIGMA_EFF:-}

SEED=$(( (CLUSTER_ID * 100003 + PROCESS_ID * 7919) % 899999999 + 1 ))

EOS_OUT_BASE="/eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_MPI/Pythia8/mixing/Mixed"
# O worker e' transferido pelo Condor (ver transfer_input_files no .sub):
# nao depende do AFS estar acessivel no no de execucao.
WORKER_SCRIPT="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/mix/src/mix_events_worker.py"

echo "===== EVENT MIXING WORKER START ====="
echo "Z path       : $Z_PATH"
echo "Dijet paths  : $DIJET_PATHS_STR"
echo "Seed         : $SEED"
echo "Process ID   : $PROCESS_ID"
echo "Cluster ID   : $CLUSTER_ID"
echo "Opcoes       : K=$MIX_K N=$MIX_N ptZmax=${MIX_PTZMAX:-none} pre=${MIX_PRE_PT}/${MIX_PRE_NJ} sigma_eff=${MIX_SIGMA_EFF:-none}"
echo "Host         : $(hostname)"
echo "Date         : $(date)"

# =============================================================================
# SETUP LCG ENVIRONMENT (mesmo padrao do run_ana_mc_prd.sh)
# =============================================================================
echo "--- Setup LCG ---"
source /cvmfs/sft.cern.ch/lcg/views/LCG_106/x86_64-el9-gcc13-opt/setup.sh

# Bibliotecas Python customizadas, se houver
export PYTHONPATH=/eos/user/m/mgeralde/python_libs:$PYTHONPATH

# O worker v2 usa numpy, pyhepmc e fastjet (nao usa mais 'vector')
python3 -c "import numpy, pyhepmc, fastjet; print('imports OK')"

# =============================================================================
# PASSO 1: copiar inputs (e sidecars .xsec.json dos jatos) do EOS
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
    # sidecar com sigma_gen e bin de pTHat: obrigatorio (set -e aborta se faltar)
    xrdcp -f "root://eoscms.cern.ch/${DPATH}.xsec.json" "${DLOCAL}.xsec.json"
    DIJET_LOCAL_ARGS="$DIJET_LOCAL_ARGS $DLOCAL"
    i=$((i+1))
done
echo "Dijet copiados: $i arquivo(s) (+ sidecars)"

# =============================================================================
# PASSO 2: rodar o mixing
# =============================================================================
echo "--- Rodando mix_events_worker.py ---"
echo "Inicio: $(date)"

OUTPUT_LOCAL="mixed_seed${SEED}.hepmc.gz"

EXTRA_OPTS=""
[ -n "$MIX_PTZMAX" ]    && EXTRA_OPTS="$EXTRA_OPTS --z-ptz-max $MIX_PTZMAX"
[ -n "$MIX_SIGMA_EFF" ] && EXTRA_OPTS="$EXTRA_OPTS --sigma-eff-mb $MIX_SIGMA_EFF"
if [ "$MIX_PRE_NJ" -gt 0 ]; then
    EXTRA_OPTS="$EXTRA_OPTS --dijet-min-jet-pt $MIX_PRE_PT --dijet-min-njets $MIX_PRE_NJ"
fi

python3 "$WORKER_SCRIPT" \
    --z-file "$Z_LOCAL" \
    --dijet-files $DIJET_LOCAL_ARGS \
    --output "$OUTPUT_LOCAL" \
    --seed "$SEED" \
    --partners-per-z "$MIX_K" \
    --n-partners "$MIX_N" \
    $EXTRA_OPTS

echo "Fim: $(date)"

[ -f "$OUTPUT_LOCAL" ] || { echo "ERRO: mixed.hepmc.gz nao gerado!"; exit 1; }
[ -f "${OUTPUT_LOCAL}.mix.json" ] || { echo "ERRO: ${OUTPUT_LOCAL}.mix.json nao gerado!"; exit 1; }
echo "Output local: $(ls -lh $OUTPUT_LOCAL)"

# =============================================================================
# PASSO 3: enviar para EOS (HepMC + sidecar de normalizacao .mix.json)
# =============================================================================
echo "--- Enviando para EOS ---"

OUTPUT_NAME="mixed_zdijet_seed${SEED}_${PROCESS_ID}.hepmc.gz"
EOS_DEST="root://eoscms.cern.ch//${EOS_OUT_BASE}/${OUTPUT_NAME}"
EOS_DEST_FS="${EOS_OUT_BASE}/${OUTPUT_NAME}"

xrdcp -f "$OUTPUT_LOCAL" "$EOS_DEST"
# Sem o .mix.json (z_weight_sum, sigma_sel) a normalizacao do mixing e' perdida.
xrdcp -f "${OUTPUT_LOCAL}.mix.json" "${EOS_DEST}.mix.json"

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
rm -f "$Z_LOCAL" $DIJET_LOCAL_ARGS dijet_input_*.xsec.json "$OUTPUT_LOCAL" "${OUTPUT_LOCAL}.mix.json"

echo ""
echo "========== JOB DONE (mixing) =========="
echo "Seed   : $SEED"
echo "Output : ${EOS_OUT_BASE}/${OUTPUT_NAME}  (+ .mix.json)"
echo "Date   : $(date)"
